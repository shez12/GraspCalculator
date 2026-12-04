#!/usr/bin/env python3
"""Train Energy V3: Zero-Leakage, 4-Intent, Strict Single-Ref Residual Metric Energy Grasp Scorer.

3-Track Zero-Leakage Design (ONLY 318 real single-frame grasps across Seen 10 cats x 4 intents):
  - Track 0 (37.5%): Strict Self-Ref + tight rigid micro-jitter L1a (0.2-0.6cm/2-6deg)
                     -> anchors razor-sharp 0.5cm->0cm & 6deg->0deg monotonic ramp (E0->0, E1a->0.13).
  - Track 1 (37.5%): Strict Self-Ref + true 3D physical cross-hand/cross-object positive L1b
                     (MANO beta + hand scale 0.90-1.15 + anisotropic object stretch 0.84-1.18)
                     -> drives neural residual r1 -> 0 on cross-hand/cross-object shape shifts.
  - Track 2 (25.0%): Tight REAL-only cross-object same-intent peer (d < 0.62, zero virtuals!)
                     -> drives neural residual r0 -> 0, r1 <= 0.08 so changing object mesh NEVER
                     triggers a spurious neural residual spike, while keeping pose specificity crisp!
  - Residual Metric Energy E_theta(x | r) = 0.78 * Charbonnier(d_m) + E_res(x | r), S = exp(-E_theta),
    geom_weight=0.0, GPU Haar SO(3) rotation (so3_prob=0.80), safe cross-grasp negs (d > 0.95).
"""

from __future__ import annotations

import argparse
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
    extract_surface_normal_signature,
    paired_grasp_manifold_distance,
    rotate_camp_batch_so3,
    sample_random_so3,
)


def compute_energy_v3_loss(
    energies: torch.Tensor,  # (B, 6) total non-negative energies [L0..L5]
    e_res: torch.Tensor,     # (B, 6) neural residual >= 0
    track: torch.Tensor,     # (B,) long: 0=rigid_self, 1=phys3d_self, 2=tight_real_peer
) -> tuple[torch.Tensor, dict[str, float]]:
    e0, e1, e2, e3, e4, e5 = energies.unbind(dim=1)
    r0, r1 = e_res[:, 0], e_res[:, 1]

    m0 = (track == 0).float()
    m1 = (track == 1).float()
    m2 = (track == 2).float()
    self_m = (track != 2).float()
    n0 = m0.sum().clamp(min=1.0)
    n1 = m1.sum().clamp(min=1.0)
    n2 = m2.sum().clamp(min=1.0)
    n_self = self_m.sum().clamp(min=1.0)

    # 1. Positive basin anchor:
    #    - Track 0 (rigid self): E0 -> 0.0, E1a -> 0.13 (razor-sharp 0.5cm -> 0cm ramp)
    #    - Track 1 (3D phys self): E0 -> 0.0, neural residual r1 -> 0.0 (cross-hand/cross-obj invariance)
    #    - Track 2 (tight real cross-obj peer): neural residual r0 -> 0.0, r1 <= 0.08 (kills mesh-diff shortcut!)
    loss_self_l0 = (F.smooth_l1_loss(e0, torch.zeros_like(e0), beta=0.04, reduction="none") * self_m).sum() / n_self
    loss_t0_l1 = (F.smooth_l1_loss(e1, torch.full_like(e1, 0.13), beta=0.06, reduction="none") * m0).sum() / n0
    loss_t1_l1 = ((F.smooth_l1_loss(r1, torch.zeros_like(r1), beta=0.04, reduction="none") + 0.15 * r1.pow(2)) * m1).sum() / n1
    loss_t2_peer = (
        (F.smooth_l1_loss(r0, torch.zeros_like(r0), beta=0.04, reduction="none") + F.relu(r1 - 0.08).pow(2)) * m2
    ).sum() / n2
    loss_pos = loss_self_l0 + loss_t0_l1 + loss_t1_l1 + loss_t2_peer + 0.03 * (r0.pow(2).mean() + r1.pow(2).mean())

    # 2. Mid-funnel smooth calibration (uniform slope 12cm -> 0cm & 90deg -> 0deg, identical scale to V2!)
    shift = 0.12 * m2 + 0.08 * m1
    loss_cal = 0.22 * (
        F.smooth_l1_loss(e2, 0.45 + shift, beta=0.20)
        + F.smooth_l1_loss(e3, 1.05 + 0.12 * m2, beta=0.20)
        + F.smooth_l1_loss(e4, 1.85 + 0.12 * m2, beta=0.20)
    )

    # 3. Semantic hard negative floor + anti-underflow ceiling (drives high PartGap & IntentGap SNR)
    loss_neg = F.relu(3.0 - e5).pow(2).mean() + 0.15 * F.relu(e5 - 4.8).pow(2).mean()

    # 4. Ordered pairwise margin ranking across all pairs a < b
    rank_terms = []
    pair_accs = []
    for a in range(6):
        for b in range(a + 1, 6):
            ea, eb = energies[:, a], energies[:, b]
            if a == 0 and b == 1:
                # Strict L0 < L1 slope on self-ref ladders (tracks 0 & 1)
                if self_m.sum().item() > 0.5:
                    m_01 = torch.where(track == 1, torch.full_like(ea, 0.03), torch.full_like(ea, 0.06))
                    t_01 = (F.softplus(6.0 * (ea - eb + m_01)) / 6.0 * self_m).sum() / n_self
                    rank_terms.append(t_01)
                    pair_accs.append(((eb > ea).float() * self_m).sum() / n_self)
                continue
            if a == 1 and b == 2:
                margin = torch.where(track == 0, torch.full_like(ea, 0.24), torch.full_like(ea, 0.18))
            elif a == 0 and b == 2:
                margin = torch.where(track == 2, torch.full_like(ea, 0.24), torch.full_like(ea, 0.34))
            else:
                margin = torch.full_like(ea, 0.34 * (b - a))
            rank_terms.append(F.softplus(4.0 * (ea - eb + margin)).mean() / 4.0)
            pair_accs.append((eb > ea).float().mean())
    loss_rank = torch.stack(rank_terms).mean()

    total = 1.6 * loss_pos + loss_cal + 1.0 * loss_neg + 1.6 * loss_rank

    with torch.no_grad():
        strict_mono = ((e1 < e2) & (e2 < e3) & (e3 < e4) & (e4 < e5)).float().mean().item()
        rigid_mono = (
            (((e0 < e1) & (e1 < e2) & (e2 < e3) & (e3 < e4) & (e4 < e5)).float() * m0).sum() / n0
        ).item()
        stats = {
            "loss": float(total.item()),
            "loss_rank": float(loss_rank.item()),
            "pair_acc": float(torch.stack(pair_accs).mean().item()),
            "strict_mono": float(strict_mono),
            "rigid_mono": float(rigid_mono),
            "E0_self": float((e0 * self_m).sum().item() / n_self.item()),
            "E1a": float((e1 * m0).sum().item() / n0.item()),
            "R1b": float((r1 * m1).sum().item() / n1.item()),
            "R0_peer": float((r0 * m2).sum().item() / n2.item()),
            "E2": float(e2.mean().item()),
            "E3": float(e3.mean().item()),
            "E4": float(e4.mean().item()),
            "E5": float(e5.mean().item()),
        }
    return total, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        default="/home/szc/work/graspcalculator/refs_camp_by_cat/grasp_energy_v3_singleref_4intent_ladders.pt",
    )
    ap.add_argument(
        "--sr4_bank",
        default="/home/szc/work/graspcalculator/refs_camp_by_cat/camp_expert_bank_univ61_singleref_4intent.pt",
        help="Supplies compact real-only hard_neg_fields metadata for drop-in OnlineCAMPRunner compatibility.",
    )
    ap.add_argument(
        "--out",
        default="/home/szc/work/graspcalculator/refs_camp_by_cat/grasp_energy_61d_v3_singleref_4intent.pt",
    )
    ap.add_argument("--steps", type=int, default=2600)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--weight_decay", type=float, default=5e-4)
    ap.add_argument("--prior_weight", type=float, default=0.78)
    ap.add_argument("--prior_eps", type=float, default=0.02)
    ap.add_argument("--so3_prob", type=float, default=0.80)
    ap.add_argument("--xgrasp_weight", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = torch.load(args.dataset, map_location="cpu", weights_only=False)
    assert ds.get("zero_virtual_leakage", False), "Dataset must be zero_virtual_leakage=True!"

    fields_all = ds["fields"]      # (N, 6, 128, 20) fp16
    sums_all = ds["sums"]          # (N, 6, 39) fp32
    refs_all = ds["refs_61"]       # (N, 61) fp32
    buckets_all = ds["bucket_ids"] # (N,) cat*4 + intent
    is_val = ds["is_val"]          # (N,) bool
    track_all = ds["track"]        # (N,) long: 0, 1, 2

    tr_idx = (~is_val).nonzero(as_tuple=False).squeeze(-1)
    va_idx = is_val.nonzero(as_tuple=False).squeeze(-1)

    tr_f = fields_all[tr_idx].to(dev, dtype=torch.float32)
    tr_s = sums_all[tr_idx].to(dev, dtype=torch.float32)
    tr_r = refs_all[tr_idx].to(dev, dtype=torch.float32)
    tr_b = buckets_all[tr_idx].to(dev)
    tr_t = track_all[tr_idx].to(dev, dtype=torch.long)

    va_f = fields_all[va_idx].to(dev, dtype=torch.float32)
    va_s = sums_all[va_idx].to(dev, dtype=torch.float32)
    va_r = refs_all[va_idx].to(dev, dtype=torch.float32)
    va_t = track_all[va_idx].to(dev, dtype=torch.long)

    # Vectorized (cat, intent) bucket-balanced GPU lookup table (ZERO .item() CUDA syncs!)
    unique_buckets = torch.unique(tr_b).tolist()
    bucket_pools = [(tr_b == b).nonzero(as_tuple=False).squeeze(-1) for b in unique_buckets]
    n_buckets = len(bucket_pools)
    max_blen = max(int(p.numel()) for p in bucket_pools)
    bucket_table = torch.zeros(n_buckets, max_blen, device=dev, dtype=torch.long)
    bucket_lens = torch.zeros(n_buckets, device=dev, dtype=torch.long)
    for bi, p in enumerate(bucket_pools):
        bucket_table[bi, : p.numel()] = p
        bucket_lens[bi] = p.numel()

    disc_cfg = {
        "point_dim": POINT_FIELD_DIM_UNIV,
        "cond_dim": REF_GEOM_DIM,
        "d_model": 128,
        "pure_geom_61d": True,
        "energy_mode": True,
        "energy_prior_weight": float(args.prior_weight),
        "energy_prior_eps": float(args.prior_eps),
    }
    model = ObjectCentricCAMPDiscriminator(**disc_cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=2e-5)

    t_cnts = [int((tr_t == k).sum().item()) for k in (0, 1, 2)]
    print(
        f"[train_energy_v3] Training on {dev}: train={len(tr_idx)} (t0={t_cnts[0]}, t1={t_cnts[1]}, t2={t_cnts[2]}), "
        f"val={len(va_idx)} (unseen real objs!), buckets={n_buckets}, "
        f"prior_w={args.prior_weight}, so3_prob={args.so3_prob}, xgrasp_w={args.xgrasp_weight}, steps={args.steps}",
        flush=True,
    )

    @torch.no_grad()
    def eval_val() -> dict[str, float]:
        model.eval()
        nv = va_f.shape[0]
        es_out, rs_out = [], []
        for s0 in range(0, nv, 128):
            s1 = min(nv, s0 + 128)
            b = s1 - s0
            pf_b = va_f[s0:s1].reshape(b * 6, 128, POINT_FIELD_DIM_UNIV)
            cs_b = va_s[s0:s1].reshape(b * 6, 39)
            r_b = va_r[s0:s1].unsqueeze(1).expand(b, 6, REF_GEOM_DIM).reshape(b * 6, REF_GEOM_DIM)
            e_b, res_b, _ = model.forward_energy_components(pf_b, cs_b, r_b)
            es_out.append(e_b.view(b, 6))
            rs_out.append(res_b.view(b, 6))
        _, st = compute_energy_v3_loss(torch.cat(es_out, dim=0), torch.cat(rs_out, dim=0), va_t)
        return st

    best_val_loss = float("inf")
    best_state = None
    bsz = int(args.batch_size)
    j_blend_f = torch.tensor([0.15, 0.30, 0.30, 0.30, 0.30, 0.30], device=dev).view(1, 6, 1, 1)
    j_blend_s = torch.tensor([0.15, 0.30, 0.30, 0.30, 0.30, 0.30], device=dev).view(1, 6, 1)
    arange_b = torch.arange(bsz, device=dev)

    for step in range(1, args.steps + 1):
        model.train()
        b_pick = torch.randint(0, n_buckets, (bsz,), device=dev)
        u = torch.rand(bsz, device=dev)
        off = (u * bucket_lens[b_pick].float()).long().clamp(max=max_blen - 1)
        picks = bucket_table[b_pick, off]

        pf_b = tr_f[picks].reshape(bsz * 6, 128, POINT_FIELD_DIM_UNIV)
        cs_b = tr_s[picks].reshape(bsz * 6, 39)
        r_b = tr_r[picks].unsqueeze(1).expand(bsz, 6, REF_GEOM_DIM).reshape(bsz * 6, REF_GEOM_DIM)
        t_b = tr_t[picks]

        if args.so3_prob > 0.0:
            rot_mask = torch.rand(bsz, device=dev) < args.so3_prob
            R_lad = sample_random_so3(bsz, dev)
            eye3 = torch.eye(3, device=dev).unsqueeze(0).expand(bsz, -1, -1)
            R_lad = torch.where(rot_mask[:, None, None], R_lad, eye3)
            R_rep = R_lad.unsqueeze(1).expand(bsz, 6, 3, 3).reshape(bsz * 6, 3, 3)
            pf_b, cs_b, r_b = rotate_camp_batch_so3(pf_b, cs_b, r_b, R_rep)

        pf_j, cs_j = apply_symmetric_camp_jitter(pf_b, cs_b, include_normals=True)
        bf = j_blend_f.expand(bsz, -1, -1, -1).reshape(bsz * 6, 1, 1)
        bs = j_blend_s.expand(bsz, -1, -1).reshape(bsz * 6, 1)
        pf_in = (1.0 - bf) * pf_b + bf * pf_j
        pf_in[:, :, 3:6] = F.normalize(pf_in[:, :, 3:6], dim=-1)
        cs_in = (1.0 - bs) * cs_b + bs * cs_j
        cs_in[:, 24:33] = _orthonormalize_palm_flat(cs_in[:, 24:33])

        e_tot, e_res, _ = model.forward_energy_components(pf_in, cs_in, r_b)
        loss, tr_st = compute_energy_v3_loss(e_tot.view(bsz, 6), e_res.view(bsz, 6), t_b)

        # Safe out-of-distribution cross-grasp negative regularizer (ONLY clearly incompatible pairs d > 0.98
        # so valid cross-object / cross-embodiment Sharpa grasps at d = 0.50..0.85 are NEVER over-penalized!)
        if args.xgrasp_weight > 0.0:
            pf_0 = pf_in.view(bsz, 6, 128, POINT_FIELD_DIM_UNIV)[:, 0]
            cs_0 = cs_in.view(bsz, 6, 39)[:, 0]
            r_0 = r_b.view(bsz, 6, REF_GEOM_DIM)[:, 0]
            shift = int(torch.randint(1, bsz, (1,)).item())
            r_shuf = r_0[torch.roll(arange_b, shifts=shift)]
            with torch.no_grad():
                sf_0 = extract_surface_normal_signature(pf_0)
                d_xm = paired_grasp_manifold_distance(
                    cs_0[:, :GEOM_SUM_DIM], sf_0, r_shuf[:, :GEOM_SUM_DIM], r_shuf[:, GEOM_SUM_DIM:]
                )
                xm_mask = d_xm > 0.98
            if xm_mask.any():
                e_xm = model(pf_0[xm_mask], cs_0[xm_mask], r_shuf[xm_mask])
                loss = loss + args.xgrasp_weight * F.relu(2.3 - e_xm).pow(2).mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step in (1, 300, 700, 1200, 1700, 2200, args.steps):
            va_st = eval_val()
            if va_st["loss"] < best_val_loss:
                best_val_loss = va_st["loss"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"  step {step:4d}/{args.steps} | tr={tr_st['loss']:.3f} va={va_st['loss']:.3f} "
                f"| pair={va_st['pair_acc']*100:.1f}% mono={va_st['strict_mono']*100:.1f}% (rigid={va_st['rigid_mono']*100:.1f}%) "
                f"| R1b={va_st['R1b']:.3f} R0p={va_st['R0_peer']:.3f} "
                f"| E=[{va_st['E0_self']:.2f}, {va_st['E1a']:.2f}, {va_st['E2']:.2f}, "
                f"{va_st['E3']:.2f}, {va_st['E4']:.2f}, {va_st['E5']:.2f}] ({time.time()-t0:.1f}s)",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    va_final = eval_val()
    print(
        f"[train_energy_v3] Done in {time.time()-t0:.1f}s | best_va_loss={best_val_loss:.3f} "
        f"| pair_acc={va_final['pair_acc']*100:.2f}% | rigid_mono={va_final['rigid_mono']*100:.1f}% "
        f"| R1b={va_final['R1b']:.3f} R0p={va_final['R0_peer']:.3f}",
        flush=True,
    )

    sr4_bank = torch.load(args.sr4_bank, map_location="cpu", weights_only=False)
    out_payload = {
        "categories": list(ds["categories"]),
        "intents": list(ds["intents"]),
        "modes": ds["rl_modes"],
        "mode_prototypes": ds["rl_anchor_proto39"].float().cpu(),
        "mode_ref_61d": ds["rl_anchor_ref61"].float().cpu(),
        "mode_multi_refs_61d": None,  # Strictly Single-Ref default!
        "mode_real_kmedoids_61d": ds["rl_real_kmedoids_61d"].float().cpu(),  # Real-only optional ablation
        "expert_fields": ds["rl_exp_fields"].half().cpu(),
        "expert_summaries": ds["rl_exp_summaries"].float().cpu(),
        "expert_ref_61d": ds["rl_exp_ref_61d"].float().cpu(),
        "expert_mode_ids": ds["rl_exp_mode_ids"].long().cpu(),
        "hard_neg_fields": sr4_bank["hard_neg_fields"].half().cpu(),
        "hard_neg_summaries": sr4_bank["hard_neg_summaries"].float().cpu(),
        "hard_neg_mode_ids": sr4_bank["hard_neg_mode_ids"].long().cpu(),
        "disc_cfg": disc_cfg,
        "disc_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "geom_weight": 0.0,
        "single_ref_mode": True,
        "softmin_tau": 0.15,
        "zero_virtual_leakage": True,
        "energy_version": "v3.1_singleref_4intent_3track",
        "energy_val_stats": va_final,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_payload, out_path)
    print(f"[train_energy_v3] Saved drop-in Energy V3 bank -> {out_path} ({out_path.stat().st_size/1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
