#!/usr/bin/env python3
"""Train the unified single-scalar 3D Multi-Scale Contrastive Energy Grasp Scorer E_theta(x | r).

Replaces the dual-branch `0.5 * s_geom + 0.5 * frozen_LSGAN` heuristic with ONE single scalar
energy network E_theta(x | r) >= 0 trained over physically consistent 3D L0-L5 ladders:
  - L0: exact / cross-instance positive (E -> 0.0, S -> 1.0)
  - L1: cross-embodiment tolerance ball <= 1.1cm / 11deg (hinge E <= 0.18, S >= 0.84)
  - L2..L4: progressive 3D misalignment funnel (near -> mid -> far, strictly monotonic gradient!)
  - L5: semantic hard negatives (wrong part, 180deg flip, finger perm, cross-intent; E in [3.2, 5.0])

Saves a drop-in OnlineCAMPRunner-compatible bank (`grasp_energy_61d.pt`, `energy_mode=True`,
`geom_weight=0.0`) so eval_all_oakink_61d_scorer.py, eval_ckpt_with_camp.py, and SimToolReal RL
can load and A/B benchmark it directly.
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


def compute_energy_ladder_loss(
    energies: torch.Tensor,      # (B, 6) total non-negative energies for [L0..L5]
    e_res: torch.Tensor,         # (B, 6) neural residual component >= 0
    is_peer: torch.Tensor,       # (B,) bool: True if conditioned on cross-instance peer ref
) -> tuple[torch.Tensor, dict[str, float]]:
    """Calibrated multi-scale residual energy anchor + ordered pairwise margin ranking loss."""
    e0, e1, e2, e3, e4, e5 = energies.unbind(dim=1)
    r0, r1 = e_res[:, 0], e_res[:, 1]
    self_m = (~is_peer).float()
    peer_m = is_peer.float()
    n_self = self_m.sum().clamp(min=1.0)
    n_peer = peer_m.sum().clamp(min=1.0)

    # 1. Anchor positives cleanly:
    #    - Self-ref: exact E0 -> 0.0 and crisp near-field L1 (0.2-0.6cm/2-6deg) -> 0.14
    #    - Cross-instance peer-ref: keep neural residual r0 -> 0.0, r1 <= 0.12 so zero-shot
    #      novel shapes are ranked smoothly by the SO(3)-invariant manifold prior without collapse!
    loss_self_pos = (
        (F.smooth_l1_loss(e0, torch.zeros_like(e0), beta=0.05, reduction="none") * self_m).sum() / n_self
        + (F.smooth_l1_loss(e1, torch.full_like(e1, 0.14), beta=0.08, reduction="none") * self_m).sum() / n_self
    )
    loss_peer_pos = (
        (F.smooth_l1_loss(r0, torch.zeros_like(r0), beta=0.05, reduction="none") * peer_m).sum() / n_peer
        + (F.relu(r1 - 0.12).pow(2) * peer_m).sum() / n_peer
    )
    loss_pos = loss_self_pos + loss_peer_pos + 0.03 * (r0.pow(2).mean() + r1.pow(2).mean())

    # 2. Mild mid-funnel calibration anchors (uniform monotonic slope from 12cm -> 0cm across categories)
    peer_shift = 0.15 * peer_m
    loss_cal = 0.22 * (
        F.smooth_l1_loss(e2, 0.45 + peer_shift, beta=0.2)
        + F.smooth_l1_loss(e3, 1.05 + peer_shift, beta=0.2)
        + F.smooth_l1_loss(e4, 1.85 + peer_shift, beta=0.2)
    )

    # 3. Semantic hard negative floor + anti-explosion ceiling (prevents exp(-E) underflow)
    loss_neg = F.relu(3.0 - e5).pow(2).mean() + 0.15 * F.relu(e5 - 4.8).pow(2).mean()

    # 4. Ordered pairwise margin ranking across all pairs a < b
    rank_terms = []
    pair_accs = []
    for a in range(6):
        for b in range(a + 1, 6):
            ea, eb = energies[:, a], energies[:, b]
            if a == 0 and b == 1:
                # Strict L0 < L1 slope on self-ref ladders (guarantees 0.5cm -> 0cm monotonicity!)
                if self_m.sum().item() > 0.5:
                    t_01 = (F.softplus(6.0 * (ea - eb + 0.06)) / 6.0 * self_m).sum() / n_self
                    rank_terms.append(t_01)
                    pair_accs.append(((eb > ea).float() * self_m).sum() / n_self)
                continue
            if a == 1 and b == 2:
                margin = torch.where(is_peer, torch.full_like(ea, 0.18), torch.full_like(ea, 0.24))
            elif a == 0 and b == 2:
                margin = torch.where(is_peer, torch.full_like(ea, 0.24), torch.full_like(ea, 0.34))
            else:
                margin = torch.full_like(ea, 0.34 * (b - a))
            rank_terms.append(F.softplus(4.0 * (ea - eb + margin)).mean() / 4.0)
            pair_accs.append((eb > ea).float().mean())
    loss_rank = torch.stack(rank_terms).mean()

    total = 1.6 * loss_pos + loss_cal + 1.0 * loss_neg + 1.6 * loss_rank

    with torch.no_grad():
        strict_mono = ((e1 < e2) & (e2 < e3) & (e3 < e4) & (e4 < e5)).float().mean().item()
        self_mono_01 = (
            (((e0 < e1) & (e1 < e2)).float() * self_m).sum() / n_self
        ).item()
        stats = {
            "loss": float(total.item()),
            "loss_rank": float(loss_rank.item()),
            "pair_acc": float(torch.stack(pair_accs).mean().item()),
            "strict_mono": float(strict_mono),
            "self_mono_012": float(self_mono_01),
            "E0": float(e0.mean().item()),
            "E1": float(e1.mean().item()),
            "E2": float(e2.mean().item()),
            "E3": float(e3.mean().item()),
            "E4": float(e4.mean().item()),
            "E5": float(e5.mean().item()),
            "R0_peer": float((r0 * peer_m).sum().item() / n_peer.item()),
        }
    return total, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        default="/home/szc/work/graspcalculator/refs_camp_by_cat/grasp_energy_ladder_dataset_v2.pt",
    )
    ap.add_argument(
        "--base_bank",
        default="/home/szc/work/graspcalculator/refs_camp_by_cat/camp_expert_bank_univ61.pt",
        help="Optional existing bank to carry over expert/hard_neg metadata fields for drop-in compatibility.",
    )
    ap.add_argument(
        "--out",
        default="/home/szc/work/graspcalculator/refs_camp_by_cat/grasp_energy_61d_v2.pt",
    )
    ap.add_argument("--steps", type=int, default=2200)
    ap.add_argument("--batch_size", type=int, default=96)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--weight_decay", type=float, default=5e-4)
    ap.add_argument("--prior_weight", type=float, default=0.85)
    ap.add_argument("--prior_eps", type=float, default=0.02)
    ap.add_argument("--so3_prob", type=float, default=0.80)
    ap.add_argument("--xmode_weight", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = torch.load(args.dataset, map_location="cpu", weights_only=False)
    fields_all = ds["fields"]          # (N, 6, 128, 20) fp16
    sums_all = ds["sums"]              # (N, 6, 39) fp32
    refs_all = ds["refs_61"]           # (N, 61) fp32
    mids_all = ds["mode_ids"]          # (N,)
    is_val = ds["is_val"]              # (N,)
    is_peer_all = ds["is_peer"]        # (N,)

    tr_idx = (~is_val).nonzero(as_tuple=False).squeeze(-1)
    va_idx = is_val.nonzero(as_tuple=False).squeeze(-1)

    tr_f = fields_all[tr_idx].to(dev, dtype=torch.float32)
    tr_s = sums_all[tr_idx].to(dev, dtype=torch.float32)
    tr_r = refs_all[tr_idx].to(dev, dtype=torch.float32)
    tr_m = mids_all[tr_idx].to(dev)
    tr_p = is_peer_all[tr_idx].to(dev, dtype=torch.bool)

    va_f = fields_all[va_idx].to(dev, dtype=torch.float32)
    va_s = sums_all[va_idx].to(dev, dtype=torch.float32)
    va_r = refs_all[va_idx].to(dev, dtype=torch.float32)
    va_p = is_peer_all[va_idx].to(dev, dtype=torch.bool)

    num_modes = len(ds["modes"])
    mode_tr_pools = {m: (tr_m == m).nonzero(as_tuple=False).squeeze(-1) for m in range(num_modes)}
    active_modes = [m for m, p in mode_tr_pools.items() if p.numel() > 0]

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

    print(
        f"[train_energy61] Training V2 on {dev}: train_ladders={len(tr_idx)} (peer={int(tr_p.sum().item())}), "
        f"val_ladders={len(va_idx)} (peer={int(va_p.sum().item())}), prior_w={args.prior_weight}, "
        f"so3_prob={args.so3_prob}, steps={args.steps}",
        flush=True,
    )

    best_val_loss = float("inf")
    best_state = None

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
        e_val = torch.cat(es_out, dim=0)
        r_val = torch.cat(rs_out, dim=0)
        _, st = compute_energy_ladder_loss(e_val, r_val, va_p)
        return st

    for step in range(1, args.steps + 1):
        model.train()
        # Mode-balanced sampling of ladders
        bsz = args.batch_size
        picks = torch.empty(bsz, device=dev, dtype=torch.long)
        for i in range(bsz):
            m = active_modes[i % len(active_modes)]
            pool = mode_tr_pools[m]
            picks[i] = pool[int(torch.randint(0, pool.numel(), (1,), device=dev).item())]

        pf_b = tr_f[picks].reshape(bsz * 6, 128, POINT_FIELD_DIM_UNIV)
        cs_b = tr_s[picks].reshape(bsz * 6, 39)
        r_b = tr_r[picks].unsqueeze(1).expand(bsz, 6, REF_GEOM_DIM).reshape(bsz * 6, REF_GEOM_DIM)
        p_b = tr_p[picks]

        # On-the-fly Haar-uniform SO(3) global frame rotation for BOTH self-ref AND cross-instance peer-ref!
        if args.so3_prob > 0.0:
            rot_mask = torch.rand(bsz, device=dev) < args.so3_prob
            if rot_mask.any():
                R_lad = sample_random_so3(bsz, dev)
                eye3 = torch.eye(3, device=dev).unsqueeze(0).expand(bsz, -1, -1)
                R_lad = torch.where(rot_mask[:, None, None], R_lad, eye3)
                R_rep = R_lad.unsqueeze(1).expand(bsz, 6, 3, 3).reshape(bsz * 6, 3, 3)
                pf_b, cs_b, r_b = rotate_camp_batch_so3(pf_b, cs_b, r_b, R_rep)

        # Mild symmetric manifold-preserving jitter (gentle 0.35 blend so L0/L1 precision stays sharp)
        pf_j, cs_j = apply_symmetric_camp_jitter(pf_b, cs_b, include_normals=True)
        pf_in = 0.65 * pf_b + 0.35 * pf_j
        pf_in[:, :, 3:6] = F.normalize(pf_in[:, :, 3:6], dim=-1)
        cs_in = 0.65 * cs_b + 0.35 * cs_j
        cs_in[:, 24:33] = _orthonormalize_palm_flat(cs_in[:, 24:33])

        e_tot, e_res, _ = model.forward_energy_components(pf_in, cs_in, r_b)
        loss, tr_st = compute_energy_ladder_loss(e_tot.view(bsz, 6), e_res.view(bsz, 6), p_b)

        # Cross-mode / cross-object out-of-distribution negative regularizer on clearly incompatible pairs
        if args.xmode_weight > 0.0:
            pf_0 = pf_in.view(bsz, 6, 128, POINT_FIELD_DIM_UNIV)[:, 0]
            cs_0 = cs_in.view(bsz, 6, 39)[:, 0]
            r_0 = r_b.view(bsz, 6, REF_GEOM_DIM)[:, 0]
            perm = torch.roll(torch.arange(bsz, device=dev), shifts=int(torch.randint(1, bsz, (1,)).item()))
            r_shuf = r_0[perm]
            with torch.no_grad():
                sf_0 = extract_surface_normal_signature(pf_0)
                d_xm = paired_grasp_manifold_distance(
                    cs_0[:, :GEOM_SUM_DIM], sf_0, r_shuf[:, :GEOM_SUM_DIM], r_shuf[:, GEOM_SUM_DIM:]
                )
                xm_mask = d_xm > 1.05
            if xm_mask.any():
                e_xm = model(pf_0[xm_mask], cs_0[xm_mask], r_shuf[xm_mask])
                loss = loss + args.xmode_weight * F.relu(2.3 - e_xm).pow(2).mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step in (1, 300, 600, 1000, 1500, 1900, args.steps):
            va_st = eval_val()
            if va_st["loss"] < best_val_loss:
                best_val_loss = va_st["loss"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"  step {step:4d}/{args.steps} | tr_loss={tr_st['loss']:.3f} va_loss={va_st['loss']:.3f} "
                f"| va_pair={va_st['pair_acc']*100:.1f}% va_mono={va_st['strict_mono']*100:.1f}% "
                f"| R0p={va_st['R0_peer']:.2f} "
                f"| va_E=[{va_st['E0']:.2f}, {va_st['E1']:.2f}, {va_st['E2']:.2f}, "
                f"{va_st['E3']:.2f}, {va_st['E4']:.2f}, {va_st['E5']:.2f}]",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    va_final = eval_val()
    scores_lvl = [float(torch.exp(torch.tensor(-va_final[f"E{k}"])).item()) for k in range(6)]
    print(
        f"[train_energy61] Best val in {time.time()-t0:.1f}s | pair_acc={va_final['pair_acc']*100:.2f}% "
        f"| strict_mono={va_final['strict_mono']*100:.1f}% "
        f"| exp(-E) L0..L5={[round(s, 3) for s in scores_lvl]}",
        flush=True,
    )

    # Package as drop-in OnlineCAMPRunner bank (energy_mode=True, geom_weight=0.0!)
    base_payload = torch.load(args.base_bank, map_location="cpu", weights_only=False)
    out_payload = dict(base_payload)
    out_payload["disc_cfg"] = disc_cfg
    out_payload["disc_state_dict"] = {k: v.cpu() for k, v in model.state_dict().items()}
    out_payload["geom_weight"] = 0.0
    out_payload["softmin_tau"] = 0.15
    # Replace blurred averaged prototype with real un-averaged anchor medoid + K-medoid multimodal bank
    out_payload["mode_ref_61d"] = ds["mode_ref_61d"].cpu()
    out_payload["mode_multi_refs_61d"] = ds["mode_multi_refs_61d"].cpu()
    out_payload["energy_val_stats"] = va_final

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_payload, out_path)
    print(f"[train_energy61] Saved unified energy bank -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
