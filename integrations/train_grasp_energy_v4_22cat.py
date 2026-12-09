#!/usr/bin/env python3
"""Train Energy V4: 22-Cat Intent-Agnostic, Dual-Track-Mask (50% geo patch / 50% semantic part),
Zero-Virtual-Leakage, Strict Single-Ref Residual Metric Energy Grasp Scorer.

Strictly held-out 11 unseen categories (ZERO leakage!):
  mug, teapot, cameras, squeezable, cylinder_bottle, wineglass,
  eyeglasses, headphones, binoculars, lightbulb, banana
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
from integrations.train_grasp_energy_v3_singleref import compute_energy_v3_loss


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        default="/home/szc/work/graspcalculator/refs_camp_by_cat/grasp_energy_v4_22cat_agnostic_ladders.pt",
    )
    ap.add_argument(
        "--out",
        default="/home/szc/work/graspcalculator/refs_camp_by_cat/grasp_energy_61d_v4_22cat_agnostic.pt",
    )
    ap.add_argument("--steps", type=int, default=3200)
    ap.add_argument("--batch_size", type=int, default=160)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--prior_weight", type=float, default=0.78)
    ap.add_argument("--so3_prob", type=float, default=0.80)
    ap.add_argument("--xgrasp_weight", type=float, default=0.35)
    ap.add_argument("--xgrasp_min_d", type=float, default=0.88)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = torch.load(args.dataset, map_location="cpu", weights_only=False)
    fields = ds["fields"].float()  # (N, 6, 128, 20)
    sums = ds["sums"].float()      # (N, 6, 39)
    refs = ds["refs_61"].float()   # (N, 61)
    cat_ids = ds["cat_ids"].long()
    is_val = ds["is_val"].bool()
    track = ds["track"].long()
    mask_type = ds["mask_type"].long()

    tr_m = ~is_val
    va_m = is_val
    tr_f, tr_s, tr_r, tr_c, tr_t = fields[tr_m].to(dev), sums[tr_m].to(dev), refs[tr_m].to(dev), cat_ids[tr_m].to(dev), track[tr_m].to(dev)
    va_f, va_s, va_r, va_t, va_mt = fields[va_m].to(dev), sums[va_m].to(dev), refs[va_m].to(dev), track[va_m].to(dev), mask_type[va_m].to(dev)

    # Category-balanced sampling weights so smaller categories (wrench, apple, donut, cup, stapler)
    # get equal gradient share alongside larger ones (trigger_sprayer, lotion_pump)!
    uniq_c, cnt_c = torch.unique(tr_c, return_counts=True)
    w_by_c = torch.ones(int(cat_ids.max().item()) + 1, device=dev)
    for uc, cnt in zip(uniq_c.tolist(), cnt_c.tolist()):
        w_by_c[uc] = 1.0 / max(float(cnt), 1.0) ** 0.65
    sample_weights = w_by_c[tr_c]
    sample_weights = sample_weights / sample_weights.sum()

    disc_cfg = {
        "point_dim": POINT_FIELD_DIM_UNIV,
        "cond_dim": REF_GEOM_DIM,
        "d_model": 128,
        "pure_geom_61d": True,
        "energy_mode": True,
        "energy_prior_weight": float(args.prior_weight),
        "energy_prior_eps": 0.08,
    }
    model = ObjectCentricCAMPDiscriminator(**disc_cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)

    print(
        f"[train_energy_v4] Train={tr_f.shape[0]} ladders, Val={va_f.shape[0]} ladders across "
        f"{len(ds['categories'])} cats (ZERO virtuals, ZERO 11 held-out cats, 50/50 dual mask) | "
        f"steps={args.steps} bsz={args.batch_size} prior_w={args.prior_weight}",
        flush=True,
    )

    @torch.no_grad()
    def eval_val() -> dict[str, float]:
        model.eval()
        N_v = va_f.shape[0]
        e_list, r_list = [], []
        for s in range(0, N_v, 128):
            e = min(s + 128, N_v)
            b = e - s
            et, er, _ = model.forward_energy_components(
                va_f[s:e].reshape(b * 6, 128, POINT_FIELD_DIM_UNIV),
                va_s[s:e].reshape(b * 6, 39),
                va_r[s:e].unsqueeze(1).expand(b, 6, REF_GEOM_DIM).reshape(b * 6, REF_GEOM_DIM),
            )
            e_list.append(et.view(b, 6))
            r_list.append(er.view(b, 6))
        e_all = torch.cat(e_list, dim=0)
        r_all = torch.cat(r_list, dim=0)
        _, st = compute_energy_v3_loss(e_all, r_all, va_t)
        # Also log separate geo-mask vs sem-mask pair accuracy
        for m_id, m_name in ((0, "geo"), (1, "sem")):
            mm = va_mt == m_id
            if mm.any():
                _, stm = compute_energy_v3_loss(e_all[mm], r_all[mm], va_t[mm])
                st[f"pair_{m_name}"] = stm["pair_acc"]
        model.train()
        return st

    j_blend_f = torch.tensor([0.15, 0.35, 0.70, 0.70, 0.70, 0.70], device=dev).view(1, 6, 1, 1)
    j_blend_s = torch.tensor([0.15, 0.35, 0.70, 0.70, 0.70, 0.70], device=dev).view(1, 6, 1)
    arange_b = torch.arange(args.batch_size, device=dev)

    best_val_loss = float("inf")
    best_state = None
    model.train()

    for step in range(1, args.steps + 1):
        bsz = args.batch_size
        picks = torch.multinomial(sample_weights, bsz, replacement=True)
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
                xm_mask = d_xm > float(args.xgrasp_min_d)
            if xm_mask.any():
                e_xm = model(pf_0[xm_mask], cs_0[xm_mask], r_shuf[xm_mask])
                loss = loss + args.xgrasp_weight * F.relu(2.6 - e_xm).pow(2).mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step in (1, 400, 1000, 1600, 2200, 2800, args.steps):
            va_st = eval_val()
            if va_st["loss"] < best_val_loss:
                best_val_loss = va_st["loss"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"  step {step:4d}/{args.steps} | tr={tr_st['loss']:.3f} va={va_st['loss']:.3f} "
                f"| pair={va_st['pair_acc']*100:.1f}% (geo={va_st.get('pair_geo',0)*100:.1f}% sem={va_st.get('pair_sem',0)*100:.1f}%) "
                f"rigid={va_st['rigid_mono']*100:.1f}% | R1b={va_st['R1b']:.3f} R0p={va_st['R0_peer']:.3f} "
                f"| E=[{va_st['E0_self']:.2f}, {va_st['E1a']:.2f}, {va_st['E2']:.2f}, "
                f"{va_st['E3']:.2f}, {va_st['E4']:.2f}, {va_st['E5']:.2f}] ({time.time()-t0:.1f}s)",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    va_final = eval_val()

    # Empty dummy hard_neg tensors (frozen Energy V4 never trains online replay)
    dummy_hn_f = torch.zeros((0, 128, POINT_FIELD_DIM_UNIV), dtype=torch.float16)
    dummy_hn_s = torch.zeros((0, 39), dtype=torch.float32)
    dummy_hn_m = torch.zeros((0,), dtype=torch.long)

    out_payload = {
        "categories": list(ds["categories"]),
        "held_out_categories": list(ds["held_out_categories"]),
        "intents": ["agnostic"],
        "modes": ds["rl_modes"],
        "mode_prototypes": ds["rl_anchor_proto39"].float().cpu(),
        "mode_ref_61d": ds["rl_anchor_ref61"].float().cpu(),
        "mode_multi_refs_61d": None,
        "expert_fields": ds["rl_exp_fields"].half().cpu(),
        "expert_summaries": ds["rl_exp_summaries"].float().cpu(),
        "expert_ref_61d": ds["rl_exp_ref_61d"].float().cpu(),
        "expert_mode_ids": ds["rl_exp_mode_ids"].long().cpu(),
        "hard_neg_fields": dummy_hn_f,
        "hard_neg_summaries": dummy_hn_s,
        "hard_neg_mode_ids": dummy_hn_m,
        "disc_cfg": disc_cfg,
        "disc_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "geom_weight": 0.0,
        "single_ref_mode": True,
        "softmin_tau": 0.15,
        "zero_virtual_leakage": True,
        "intent_agnostic": True,
        "dual_track_mask": True,
        "energy_version": "v4_22cat_agnostic_dualmask",
        "energy_val_stats": va_final,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_payload, out_path)
    print(
        f"[train_energy_v4] Done in {time.time()-t0:.1f}s | best_va_loss={best_val_loss:.3f} "
        f"| pair={va_final['pair_acc']*100:.2f}% (geo={va_final.get('pair_geo',0)*100:.2f}% sem={va_final.get('pair_sem',0)*100:.2f}%) "
        f"| rigid={va_final['rigid_mono']*100:.1f}% | R1b={va_final['R1b']:.3f} R0p={va_final['R0_peer']:.3f}\n"
        f"  -> Saved Energy V4 bank: {out_path} ({out_path.stat().st_size/1e6:.1f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
