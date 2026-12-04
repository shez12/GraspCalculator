#!/usr/bin/env python3
"""Prewarm a 61D pure-geometry, lookup-table-free cAMP discriminator from an existing universal bank.

Reuses all extracted 20D point fields and 39D summaries from `camp_expert_bank_univ.pt`
without re-running OakInk mesh/grasp extraction. Saves to `camp_expert_bank_univ61.pt`.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, "/home/szc/work/graspcalculator")

from graspcalc.object_centric_amp import (
    GEOM_SUM_DIM,
    POINT_FIELD_DIM_UNIV,
    REF_GEOM_DIM,
    SURF_SIG_DIM,
    ObjectCentricCAMPDiscriminator,
    apply_symmetric_camp_jitter,
    compute_camp_disc_loss,
    extract_surface_normal_signature,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--src",
        default="/home/szc/work/graspcalculator/refs_camp_by_cat/camp_expert_bank_univ.pt",
    )
    ap.add_argument(
        "--out",
        default="/home/szc/work/graspcalculator/refs_camp_by_cat/camp_expert_bank_univ61.pt",
    )
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch_size", type=int, default=320)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--w_gp", type=float, default=5.0)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.src, map_location="cpu", weights_only=False)

    ef_gpu = payload["expert_fields"].to(dev, dtype=torch.float32)
    es_gpu = payload["expert_summaries"].to(dev, dtype=torch.float32)
    em_gpu = payload["expert_mode_ids"].to(dev, dtype=torch.long)

    nf_gpu = payload["hard_neg_fields"].to(dev, dtype=torch.float32)
    ns_gpu = payload["hard_neg_summaries"].to(dev, dtype=torch.float32)
    nm_gpu = payload["hard_neg_mode_ids"].to(dev, dtype=torch.long)

    mode_protos_39 = payload["mode_prototypes"].to(dev, dtype=torch.float32)
    num_modes = int(mode_protos_39.shape[0])

    # Build 61D pure-geometry ref prototypes: [ref_summary_37d, mean_expert_surf_sig_24d]
    ref_surfs = torch.zeros(num_modes, SURF_SIG_DIM, device=dev, dtype=torch.float32)
    exp_pools: dict[int, torch.Tensor] = {}
    neg_pools: dict[int, torch.Tensor] = {}
    for m in range(num_modes):
        eidx = (em_gpu == m).nonzero(as_tuple=False).squeeze(-1)
        nidx = (nm_gpu == m).nonzero(as_tuple=False).squeeze(-1)
        exp_pools[m] = eidx
        neg_pools[m] = nidx
        if eidx.numel() > 0:
            ref_surfs[m] = extract_surface_normal_signature(ef_gpu[eidx]).mean(dim=0)

    mode_ref_61d = torch.cat([mode_protos_39[:, :GEOM_SUM_DIM], ref_surfs], dim=-1)  # (R, 61)
    assert mode_ref_61d.shape == (num_modes, REF_GEOM_DIM)

    disc_cfg = {
        "point_dim": POINT_FIELD_DIM_UNIV,
        "cond_dim": REF_GEOM_DIM,
        "d_model": 128,
        "pure_geom_61d": True,
    }
    disc = ObjectCentricCAMPDiscriminator(**disc_cfg).to(dev)
    opt = torch.optim.AdamW(disc.parameters(), lr=args.lr, weight_decay=1e-4)

    print(
        f"[prewarm_univ61] Prewarming 61D pure-geometry disc (modes={num_modes}, "
        f"experts={len(ef_gpu)}, hard_negs={len(nf_gpu)}, steps={args.steps})...",
        flush=True,
    )
    disc.train()
    bsz = args.batch_size
    for step in range(1, args.steps + 1):
        pm = torch.tensor([m % num_modes for m in range(bsz)], device=dev, dtype=torch.long)
        pi = torch.empty(bsz, device=dev, dtype=torch.long)
        ni = torch.empty(bsz, device=dev, dtype=torch.long)
        for m in range(num_modes):
            mm = pm == m
            cnt = int(mm.sum().item())
            if cnt == 0:
                continue
            ep = exp_pools[m]
            npool = neg_pools[m]
            pi[mm] = ep[torch.randint(0, ep.numel(), (cnt,), device=dev)]
            ni[mm] = npool[torch.randint(0, npool.numel(), (cnt,), device=dev)]

        ef_b, es_b = apply_symmetric_camp_jitter(ef_gpu[pi], es_gpu[pi], include_normals=True)
        nf_b, ns_b = apply_symmetric_camp_jitter(nf_gpu[ni], ns_gpu[ni], include_normals=True)
        rc_b = mode_ref_61d[pm]

        loss, stats = compute_camp_disc_loss(disc, ef_b, es_b, rc_b, nf_b, ns_b, rc_b, w_gp=args.w_gp)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
        opt.step()

        if step in (1, 300, 600, args.steps):
            print(
                f"  step {step:4d}/{args.steps} | loss={stats['camp_disc_loss']:.4f} "
                f"| d_exp={stats['camp_d_expert']:+.3f} | d_neg={stats['camp_d_policy']:+.3f} "
                f"| gp={stats['camp_gp']:.4f} | acc={stats['camp_acc']*100:.1f}%",
                flush=True,
            )

    disc.eval()
    with torch.no_grad():
        s_pos = disc.predict_amp_score(ef_gpu, es_gpu, mode_ref_61d[em_gpu]).mean().item()
        s_neg = disc.predict_amp_score(nf_gpu, ns_gpu, mode_ref_61d[nm_gpu]).mean().item()
        # Per-mode expert score floor check (ensure zero handover experts are misclassified)
        min_m_score, min_m_name = 1.0, ""
        for m in range(num_modes):
            idx = exp_pools[m]
            sm = disc.predict_amp_score(ef_gpu[idx], es_gpu[idx], mode_ref_61d[em_gpu[idx]]).mean().item()
            if sm < min_m_score:
                min_m_score = sm
                min_m_name = payload["modes"][m]["name"]
    print(
        f"[prewarm_univ61] Done in {time.time()-t0:.1f}s | Expert_Pos={s_pos:.3f} vs Hard_Neg={s_neg:.3f} "
        f"| worst_mode_exp={min_m_name} ({min_m_score:.3f})",
        flush=True,
    )

    out_payload = dict(payload)
    out_payload["disc_cfg"] = disc_cfg
    out_payload["disc_state_dict"] = {k: v.cpu() for k, v in disc.state_dict().items()}
    out_payload["mode_ref_61d"] = mode_ref_61d.cpu()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_payload, out_path)
    print(f"[prewarm_univ61] Saved -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
