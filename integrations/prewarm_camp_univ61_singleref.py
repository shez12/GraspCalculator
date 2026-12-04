#!/usr/bin/env python3
"""Prewarm a Strict Self-Ref 61D pure-geometry cAMP discriminator on Seen 10 cats x 4 intents
(REAL OakInk objects ONLY — zero virtual objects, zero mean-averaged prototypes!).

Training pairs per batch:
  - Positive: (3D physical cross-hand/cross-object positive of real grasp i, single-frame ref_61d[i])
  - Negative (50%): (filtered 3D synthetic hard negative of grasp i, single-frame ref_61d[i])
  - Negative (50%): (other REAL grasp k with d_manifold(k, i) > cross_min_dist, single-frame ref_61d[i])
    prioritizing same-category cross-intent / distinct-pose real grasps!
  - Tiny symmetric manifold-preserving sensor jitter on BOTH positives and negatives.

Outputs a drop-in OnlineCAMPRunner bank (`camp_expert_bank_univ61_singleref_4intent.pt`) with:
  - `single_ref_mode = True`
  - `expert_ref_61d`: real single-frame 61D references per RL mode (zero averaging!)
  - `mode_ref_61d`: exact curated single-frame anchor per mode (NOT a smeared mean!)
"""

from __future__ import annotations

import argparse
import collections
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/szc/work/graspcalculator")

from graspcalc.object_centric_amp import (
    GEOM_SUM_DIM,
    POINT_FIELD_DIM_UNIV,
    REF_GEOM_DIM,
    ObjectCentricCAMPDiscriminator,
    _orthonormalize_palm_flat,
    apply_symmetric_camp_jitter,
    compute_camp_disc_loss,
    extract_surface_normal_signature,
    paired_grasp_manifold_distance,
)


def _jitter_ref_61d(ref_61: torch.Tensor) -> torch.Tensor:
    """Tiny manifold-preserving sensor jitter on single-frame 61D ref (prevents memorizing discrete rows)."""
    r = ref_61.clone()
    bsz = r.shape[0]
    dev = r.device
    r[:, :18] += torch.randn_like(r[:, :18]) * 0.008
    r[:, 18:24] = (r[:, 18:24] * torch.empty(bsz, 6, device=dev).uniform_(0.95, 1.05)).clamp(0.0, 1.0)
    r[:, 24:33] = _orthonormalize_palm_flat(r[:, 24:33] + torch.randn_like(r[:, 24:33]) * 0.010)
    r[:, 33:34] = (r[:, 33:34] + torch.randn_like(r[:, 33:34]) * 0.008).clamp(0.0, 1.0)
    r[:, 34:37] += torch.randn_like(r[:, 34:37]) * 0.008
    # Surface-normal signature (24D = 6 groups x [nrm(3), dot(1)] or similar)
    r[:, 37:] += torch.randn_like(r[:, 37:]) * 0.012
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cache",
        default="/home/szc/work/graspcalculator/refs_camp_by_cat/singleref_4intent_real_cache.pt",
    )
    ap.add_argument(
        "--out",
        default="/home/szc/work/graspcalculator/refs_camp_by_cat/camp_expert_bank_univ61_singleref_4intent.pt",
    )
    ap.add_argument("--steps", type=int, default=2200)
    ap.add_argument("--batch_size", type=int, default=320)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--w_gp", type=float, default=5.0)
    ap.add_argument("--cross_min_dist", type=float, default=0.58)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)

    ref_f = cache["ref_fields"].to(dev, dtype=torch.float32)       # (Nr, 128, 20)
    ref_s = cache["ref_summaries"].to(dev, dtype=torch.float32)    # (Nr, 39)
    ref_61 = cache["ref_61d"].to(dev, dtype=torch.float32)         # (Nr, 61)
    ref_cat = cache["ref_cat_ids"].to(dev, dtype=torch.long)       # (Nr,)
    ref_int = cache["ref_intent_ids"].to(dev, dtype=torch.long)    # (Nr,)
    Nr = int(ref_f.shape[0])

    pos_f = cache["pos_fields"].to(dev, dtype=torch.float32)       # (Np, 128, 20)
    pos_s = cache["pos_summaries"].to(dev, dtype=torch.float32)    # (Np, 39)
    pos_src = cache["pos_src_idx"].to(dev, dtype=torch.long)       # (Np,)

    neg_f = cache["neg_fields"].to(dev, dtype=torch.float32)       # (Nn, 128, 20)
    neg_s = cache["neg_summaries"].to(dev, dtype=torch.float32)    # (Nn, 39)
    neg_src = cache["neg_src_idx"].to(dev, dtype=torch.long)       # (Nn,)

    # Build vectorized padded lookup tables on GPU (zero per-item CUDA syncs in training loop!)
    max_pos_k = max(int((pos_src == i).sum().item()) for i in range(Nr))
    max_neg_k = max(int((neg_src == i).sum().item()) for i in range(Nr))
    pos_table = torch.zeros(Nr, max_pos_k, device=dev, dtype=torch.long)
    pos_counts = torch.zeros(Nr, device=dev, dtype=torch.long)
    neg_table = torch.zeros(Nr, max_neg_k, device=dev, dtype=torch.long)
    neg_counts = torch.zeros(Nr, device=dev, dtype=torch.long)
    for i in range(Nr):
        pp = (pos_src == i).nonzero(as_tuple=False).squeeze(-1)
        npool = (neg_src == i).nonzero(as_tuple=False).squeeze(-1)
        pos_counts[i] = pp.numel()
        pos_table[i, :pp.numel()] = pp
        neg_counts[i] = npool.numel()
        neg_table[i, :npool.numel()] = npool

    # Precompute pairwise manifold distance among all Nr real grasps for clean cross-grasp real negatives
    with torch.no_grad():
        ref_surf = ref_61[:, GEOM_SUM_DIM:]
        ref_s37 = ref_61[:, :GEOM_SUM_DIM]
        d_mat = torch.zeros(Nr, Nr, device=dev, dtype=torch.float32)
        for i in range(Nr):
            d_mat[i] = paired_grasp_manifold_distance(
                ref_s, ref_surf,
                ref_s37[i:i+1].expand(Nr, -1),
                ref_surf[i:i+1].expand(Nr, -1),
            )
    sc_lists, all_lists = [], []
    for i in range(Nr):
        far = d_mat[i] >= args.cross_min_dist
        far[i] = False
        sc_far = (far & (ref_cat == ref_cat[i])).nonzero(as_tuple=False).squeeze(-1)
        all_far = far.nonzero(as_tuple=False).squeeze(-1)
        sc_lists.append(sc_far if sc_far.numel() > 0 else all_far)
        all_lists.append(all_far)
    max_sc = max(int(t.numel()) for t in sc_lists)
    max_all = max(int(t.numel()) for t in all_lists)
    sc_neg_table = torch.zeros(Nr, max_sc, device=dev, dtype=torch.long)
    sc_neg_counts = torch.zeros(Nr, device=dev, dtype=torch.long)
    all_neg_table = torch.zeros(Nr, max_all, device=dev, dtype=torch.long)
    all_neg_counts = torch.zeros(Nr, device=dev, dtype=torch.long)
    for i in range(Nr):
        sc_neg_counts[i] = sc_lists[i].numel()
        sc_neg_table[i, :sc_lists[i].numel()] = sc_lists[i]
        all_neg_counts[i] = all_lists[i].numel()
        all_neg_table[i, :all_lists[i].numel()] = all_lists[i]

    # Balanced sampling across (category, intent) buckets so wrench/liftup/hold aren't drowned out by trigger_sprayer
    bucket_map: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
    for i in range(Nr):
        bucket_map[(int(ref_cat[i].item()), int(ref_int[i].item()))].append(i)
    buckets_list = [v for v in bucket_map.values() if v]
    n_buckets = len(buckets_list)
    max_bk = max(len(v) for v in buckets_list)
    bucket_table = torch.zeros(n_buckets, max_bk, device=dev, dtype=torch.long)
    bucket_counts = torch.zeros(n_buckets, device=dev, dtype=torch.long)
    for bi, v in enumerate(buckets_list):
        bucket_counts[bi] = len(v)
        bucket_table[bi, :len(v)] = torch.tensor(v, device=dev, dtype=torch.long)

    disc_cfg = {
        "point_dim": POINT_FIELD_DIM_UNIV,
        "cond_dim": REF_GEOM_DIM,
        "d_model": 128,
        "pure_geom_61d": True,
    }
    disc = ObjectCentricCAMPDiscriminator(**disc_cfg).to(dev)
    opt = torch.optim.AdamW(disc.parameters(), lr=args.lr, weight_decay=1e-4)

    print(
        f"[prewarm_singleref] Training Strict Self-Ref 61D disc on {dev}: "
        f"Nr={Nr} real single-refs ({n_buckets} cat-intent buckets), "
        f"Np={len(pos_f)} 3D-phys positives, Nn={len(neg_f)} synth negs, steps={args.steps}",
        flush=True,
    )

    disc.train()
    bsz = args.batch_size
    n_synth = bsz // 2
    n_cross = bsz - n_synth
    use_same_cat_mask = (torch.arange(n_cross, device=dev) % 4) != 0

    for step in range(1, args.steps + 1):
        # Pure GPU vectorized sampling (zero CPU-GPU syncs!)
        b_picks = torch.randint(0, n_buckets, (bsz,), device=dev)
        b_off = (torch.rand(bsz, device=dev) * bucket_counts[b_picks].float()).long()
        src_ids = bucket_table[b_picks, b_off]

        p_off = (torch.rand(bsz, device=dev) * pos_counts[src_ids].float()).long()
        pos_ids = pos_table[src_ids, p_off]

        syn_src = src_ids[:n_synth]
        ns_off = (torch.rand(n_synth, device=dev) * neg_counts[syn_src].float()).long()
        neg_synth_ids = neg_table[syn_src, ns_off]

        cr_src = src_ids[n_synth:]
        sc_off = (torch.rand(n_cross, device=dev) * sc_neg_counts[cr_src].float()).long()
        al_off = (torch.rand(n_cross, device=dev) * all_neg_counts[cr_src].float()).long()
        neg_cross_ids = torch.where(
            use_same_cat_mask,
            sc_neg_table[cr_src, sc_off],
            all_neg_table[cr_src, al_off],
        )

        # Construct positive & negative batches with symmetric sensor jitter
        pf_b, ps_b = apply_symmetric_camp_jitter(pos_f[pos_ids], pos_s[pos_ids], include_normals=True)
        nf_raw = torch.cat([neg_f[neg_synth_ids], ref_f[neg_cross_ids]], dim=0)
        ns_raw = torch.cat([neg_s[neg_synth_ids], ref_s[neg_cross_ids]], dim=0)
        nf_b, ns_b = apply_symmetric_camp_jitter(nf_raw, ns_raw, include_normals=True)

        # Single-frame ref condition (lightly jittered identically for pos & neg!)
        rc_b = _jitter_ref_61d(ref_61[src_ids])

        loss, stats = compute_camp_disc_loss(disc, pf_b, ps_b, rc_b, nf_b, ns_b, rc_b, w_gp=args.w_gp)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
        opt.step()

        if step in (1, 400, 800, 1400, args.steps):
            print(
                f"  step {step:4d}/{args.steps} | loss={stats['camp_disc_loss']:.4f} "
                f"| d_pos={stats['camp_d_expert']:+.3f} | d_neg={stats['camp_d_policy']:+.3f} "
                f"| gp={stats['camp_gp']:.4f} | acc={stats['camp_acc']*100:.1f}%",
                flush=True,
            )

    # Diagnostics
    disc.eval()
    with torch.no_grad():
        s_self = disc.predict_amp_score(ref_f, ref_s, ref_61).mean().item()
        s_pos3d = disc.predict_amp_score(pos_f, pos_s, ref_61[pos_src]).mean().item()
        s_neg_syn = disc.predict_amp_score(neg_f, neg_s, ref_61[neg_src]).mean().item()

        # Cross-intent real negatives on same category
        ci_f, ci_s, ci_r = [], [], []
        for i in range(Nr):
            diff_int = ((ref_cat == ref_cat[i]) & (ref_int != ref_int[i]) & (d_mat[i] >= args.cross_min_dist)).nonzero(as_tuple=False).squeeze(-1)
            if diff_int.numel() > 0:
                j = diff_int[0].item()
                ci_f.append(ref_f[j]); ci_s.append(ref_s[j]); ci_r.append(ref_61[i])
        s_neg_ci = disc.predict_amp_score(
            torch.stack(ci_f), torch.stack(ci_s), torch.stack(ci_r)
        ).mean().item() if ci_f else 0.0

        # Same-cat same-intent peer check (split by close d<=0.55 vs far d>=0.85)
        pc_f, pc_s, pc_r = [], [], []
        pfar_f, pfar_s, pfar_r = [], [], []
        for i in range(Nr):
            same = (ref_cat == ref_cat[i]) & (ref_int == ref_int[i])
            same[i] = False
            cl = (same & (d_mat[i] <= 0.55)).nonzero(as_tuple=False).squeeze(-1)
            if cl.numel() > 0:
                j = cl[0].item()
                pc_f.append(ref_f[j]); pc_s.append(ref_s[j]); pc_r.append(ref_61[i])
            fr = (same & (d_mat[i] >= 0.85)).nonzero(as_tuple=False).squeeze(-1)
            if fr.numel() > 0:
                j = fr[0].item()
                pfar_f.append(ref_f[j]); pfar_s.append(ref_s[j]); pfar_r.append(ref_61[i])
        s_peer_close = disc.predict_amp_score(torch.stack(pc_f), torch.stack(pc_s), torch.stack(pc_r)).mean().item() if pc_f else 0.0
        s_peer_far = disc.predict_amp_score(torch.stack(pfar_f), torch.stack(pfar_s), torch.stack(pfar_r)).mean().item() if pfar_f else 0.0

        # Check all 4 intents individually on 3D physical positives
        intent_names = cache["intents"]
        intent_pos = {}
        for iid, iname in enumerate(intent_names):
            m = ref_int[pos_src] == iid
            if m.any():
                intent_pos[iname] = disc.predict_amp_score(pos_f[m], pos_s[m], ref_61[pos_src[m]]).mean().item()

    print(
        f"\n[prewarm_singleref] Diagnostics ({time.time()-t0:.1f}s):\n"
        f"  Self exact ref      : {s_self:.3f}\n"
        f"  3D phys pos (cross) : {s_pos3d:.3f}  | by intent: { {k: round(v, 3) for k, v in intent_pos.items()} }\n"
        f"  Peer close (d<=0.55): {s_peer_close:.3f} (n={len(pc_f)})\n"
        f"  Peer far   (d>=0.85): {s_peer_far:.3f} (n={len(pfar_f)})\n"
        f"  Cross-intent real   : {s_neg_ci:.3f} (n={len(ci_f)})\n"
        f"  Synth hard negs     : {s_neg_syn:.3f}",
        flush=True,
    )

    # Save drop-in OnlineCAMPRunner bank (strictly real single-frame refs, zero averaging!)
    # Also map synthetic hard negs for the 20 RL modes so OnlineCAMPRunner always has a valid neg pool
    rl_exp_f = cache["rl_exp_fields"]
    rl_exp_s = cache["rl_exp_summaries"]
    rl_exp_r61 = cache["rl_exp_ref_61d"]
    rl_exp_mids = cache["rl_exp_mode_ids"]

    # Map hard_neg_mode_ids from ref_cat -> corresponding use/handover mode_id for OnlineCAMPRunner compatibility
    neg_mids = []
    for si in neg_src.cpu().tolist():
        c = int(ref_cat[si].item())
        it = int(ref_int[si].item())
        neg_mids.append(c * 2 + (0 if it == 0 else 1))

    out_payload = {
        "categories": cache["categories"],
        "modes": cache["rl_modes"],
        "single_ref_mode": True,
        "geom_weight": 0.5,
        "disc_cfg": disc_cfg,
        "disc_state_dict": {k: v.cpu() for k, v in disc.state_dict().items()},
        # RL per-mode real single-frame expert pool (no mean averaging!)
        "expert_fields": rl_exp_f,
        "expert_summaries": rl_exp_s,
        "expert_ref_61d": rl_exp_r61,
        "expert_mode_ids": rl_exp_mids,
        # Exact curated single-frame anchor per mode (NOT a smeared mean!)
        "mode_prototypes": cache["rl_anchor_proto39"],
        "mode_ref_61d": cache["rl_anchor_ref61"],
        # Hard negatives pool
        "hard_neg_fields": cache["neg_fields"],
        "hard_neg_summaries": cache["neg_summaries"],
        "hard_neg_mode_ids": torch.tensor(neg_mids, dtype=torch.long),
        # Also retain full 4-intent single-ref pool metadata for easy expansion
        "all4_ref_61d": cache["ref_61d"],
        "all4_ref_meta": cache["ref_meta"],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_payload, out_path)
    print(f"[prewarm_singleref] Saved -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
