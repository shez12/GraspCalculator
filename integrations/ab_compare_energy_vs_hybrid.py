#!/usr/bin/env python3
"""Strict A/B comparison of the new unified single-scalar 3D Multi-Scale Energy Scorer (E_theta)
against the baseline 61D Hybrid Scorer (0.5 s_geom + 0.5 LSGAN), LSGAN-only, and s_geom-only.

Produces:
  1. 12cm -> 0cm approach & 90deg -> 0deg rotation monotonicity curves (raw score & with phys_valid),
     verifying far-field gradient smoothness, L1 cross-embodiment flat-top basin, and zero dead zones.
  2. Side-by-side 33-category OakInk summary table (Seen 10 use / Seen 10 handover / Unseen 23 zero-shot)
     comparing all_summaries.json from both runs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, "/home/szc/work/graspcalculator")

from graspcalc.object_centric_amp import (
    GEOM_SUM_DIM,
    OnlineCAMPRunner,
    extract_surface_normal_signature,
    paired_grasp_manifold_distance,
)


def eval_sweep(
    sweep: dict,
    hybrid_runner: OnlineCAMPRunner,
    energy_runner: OnlineCAMPRunner,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Evaluate 4 scorers across (M_modes, K_steps) deterministic approach/rotation sweeps."""
    pf_all = sweep["fields"].to(device, dtype=torch.float32)  # (M, K, 128, 20)
    cs_all = sweep["sums"].to(device, dtype=torch.float32)    # (M, K, 39)
    ph_all = sweep["phys"].to(device, dtype=torch.float32)    # (M, K)
    rf_all = sweep["refs_61"].to(device, dtype=torch.float32) # (M, 61)
    M, K = pf_all.shape[:2]

    pf_f = pf_all.reshape(M * K, 128, 20)
    cs_f = cs_all.reshape(M * K, 39)
    rf_f = rf_all.unsqueeze(1).expand(M, K, 61).reshape(M * K, 61)

    with torch.no_grad():
        sf_f = extract_surface_normal_signature(pf_f)
        d_g = paired_grasp_manifold_distance(
            cs_f, sf_f, rf_f[:, :GEOM_SUM_DIM], rf_f[:, GEOM_SUM_DIM:]
        )
        s_geom = torch.exp(-d_g / hybrid_runner.geom_sigma).view(M, K)
        amp_lsgan = hybrid_runner.disc.predict_amp_score(pf_f, cs_f, rf_f).view(M, K)
        s_hybrid = 0.5 * s_geom + 0.5 * amp_lsgan
        e_val = energy_runner.disc(pf_f, cs_f, rf_f).view(M, K)
        s_energy = torch.exp(-e_val.clamp(min=0.0, max=20.0))

    return {
        "phys": ph_all.cpu().numpy(),
        "s_geom_raw": s_geom.cpu().numpy(),
        "amp_raw": amp_lsgan.cpu().numpy(),
        "hybrid_raw": s_hybrid.cpu().numpy(),
        "energy_raw": s_energy.cpu().numpy(),
        "energy_E": e_val.cpu().numpy(),
        "s_geom_tot": (s_geom * ph_all).cpu().numpy(),
        "amp_tot": (amp_lsgan * ph_all).cpu().numpy(),
        "hybrid_tot": (s_hybrid * ph_all).cpu().numpy(),
        "energy_tot": (s_energy * ph_all).cpu().numpy(),
    }


def mono_rate(arr: np.ndarray) -> float:
    """Fraction of adjacent steps along axis=1 that strictly increase (far -> 0)."""
    diffs = arr[:, 1:] - arr[:, :-1]
    return float((diffs > 0).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="/home/szc/work/graspcalculator/refs_camp_by_cat/grasp_energy_ladder_dataset.pt")
    ap.add_argument("--hybrid_bank", default="/home/szc/work/graspcalculator/refs_camp_by_cat/camp_expert_bank_univ61.pt")
    ap.add_argument("--energy_bank", default="/home/szc/work/graspcalculator/refs_camp_by_cat/grasp_energy_61d.pt")
    ap.add_argument("--hybrid_eval", default="/home/szc/work/graspcalculator/reports/eval_all_oakink_61d_hybrid/all_summaries.json")
    ap.add_argument("--energy_eval", default="/home/szc/work/graspcalculator/reports/eval_all_oakink_61d_energy/all_summaries.json")
    ap.add_argument("--out_png", default="/home/szc/work/graspcalculator/reports/ab_monotonicity_energy_vs_hybrid.png")
    ap.add_argument("--out_json", default="/home/szc/work/graspcalculator/reports/ab_energy_vs_hybrid_summary.json")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = torch.load(args.dataset, map_location="cpu", weights_only=False)
    hybrid_runner = OnlineCAMPRunner(args.hybrid_bank, device=dev)
    energy_runner = OnlineCAMPRunner(args.energy_bank, device=dev)

    res_t = eval_sweep(ds["sweep_trans"], hybrid_runner, energy_runner, dev)
    res_r = eval_sweep(ds["sweep_rot"], hybrid_runner, energy_runner, dev)
    dists_cm = [d * 100.0 for d in ds["sweep_trans"]["dists_m"]]
    angles_deg = list(ds["sweep_rot"]["angles_deg"])

    print("=== 12cm -> 0cm APPROACH SWEEP (20 modes mean, RAW score before phys_valid) ===")
    print(f"  {'dist(cm)':>8} | {'Energy E_th':>11} | {'Hybrid 0.5+0.5':>14} | {'LSGAN only':>10} | {'s_geom only':>11} | {'phys_valid':>10}")
    for i, dc in enumerate(dists_cm):
        print(
            f"  {dc:8.1f} | {res_t['energy_raw'][:, i].mean():11.3f} | "
            f"{res_t['hybrid_raw'][:, i].mean():14.3f} | {res_t['amp_raw'][:, i].mean():10.3f} | "
            f"{res_t['s_geom_raw'][:, i].mean():11.3f} | {res_t['phys'][:, i].mean():10.3f}"
        )

    print("\n=== 12cm -> 0cm APPROACH SWEEP (20 modes mean, TOTAL score = phys_valid * score) ===")
    print(f"  {'dist(cm)':>8} | {'Energy tot':>10} | {'Hybrid tot':>10} | {'LSGAN tot':>10} | {'s_geom tot':>10}")
    for i, dc in enumerate(dists_cm):
        print(
            f"  {dc:8.1f} | {res_t['energy_tot'][:, i].mean():10.3f} | "
            f"{res_t['hybrid_tot'][:, i].mean():10.3f} | {res_t['amp_tot'][:, i].mean():10.3f} | "
            f"{res_t['s_geom_tot'][:, i].mean():10.3f}"
        )

    print("\n=== 90deg -> 0deg ROTATION SWEEP (20 modes mean, RAW / TOTAL) ===")
    print(f"  {'ang(deg)':>8} | {'Energy raw':>10} | {'Hybrid raw':>10} | {'LSGAN raw':>10} | {'s_geom raw':>10}")
    for i, ang in enumerate(angles_deg):
        print(
            f"  {ang:8.1f} | {res_r['energy_raw'][:, i].mean():10.3f} | "
            f"{res_r['hybrid_raw'][:, i].mean():10.3f} | {res_r['amp_raw'][:, i].mean():10.3f} | "
            f"{res_r['s_geom_raw'][:, i].mean():10.3f}"
        )

    mono_stats = {
        "trans_raw_mono": {k: round(mono_rate(res_t[k]), 4) for k in ("energy_raw", "hybrid_raw", "amp_raw", "s_geom_raw")},
        "trans_tot_mono": {k: round(mono_rate(res_t[k]), 4) for k in ("energy_tot", "hybrid_tot", "amp_tot", "s_geom_tot")},
        "rot_raw_mono": {k: round(mono_rate(res_r[k]), 4) for k in ("energy_raw", "hybrid_raw", "amp_raw", "s_geom_raw")},
        "rot_tot_mono": {k: round(mono_rate(res_r[k]), 4) for k in ("energy_tot", "hybrid_tot", "amp_tot", "s_geom_tot")},
    }
    print("\n=== MONOTONIC STEP FRACTION (higher = smoother zero-dead-zone funnel) ===")
    for grp, d in mono_stats.items():
        print(f"  {grp:16s}: {d}")

    # Plot 2x2 publication-grade A/B figure
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    curves = [
        ("energy", "Unified Energy exp(-E_theta) [NEW]", "#e63946", "-", 2.8, "o"),
        ("hybrid", "Hybrid (0.5 s_geom + 0.5 LSGAN) [BASE]", "#1d3557", "--", 2.2, "s"),
        ("amp",    "Frozen LSGAN only (no s_geom)", "#8d99ae", ":", 2.0, "^"),
        ("s_geom", "Hand-crafted s_geom only", "#2a9d8f", "-.", 1.8, "d"),
    ]

    panels = [
        (axes[0, 0], dists_cm, res_t, "raw", "Approach Distance to Reference (cm)", "Raw Score (before phys_valid)", "A. 12cm -> 0cm Approach (Raw Manifold Signal)"),
        (axes[0, 1], dists_cm, res_t, "tot", "Approach Distance to Reference (cm)", "Total Score (phys_valid * score)", "B. 12cm -> 0cm Approach (Final RL Reward)"),
        (axes[1, 0], angles_deg, res_r, "raw", "Rotation Misalignment at Pivot (deg)", "Raw Score (before phys_valid)", "C. 90deg -> 0deg Rotation (Raw Manifold Signal)"),
        (axes[1, 1], angles_deg, res_r, "tot", "Rotation Misalignment at Pivot (deg)", "Total Score (phys_valid * score)", "D. 90deg -> 0deg Rotation (Final RL Reward)"),
    ]
    for ax, xs, res_d, sfx, xlabel, ylabel, title in panels:
        for key, lab, col, ls, lw, mk in curves:
            y_mat = res_d[f"{key}_{sfx}"]
            ym = y_mat.mean(axis=0)
            ys = y_mat.std(axis=0) / np.sqrt(y_mat.shape[0])
            ax.plot(xs, ym, label=lab, color=col, linestyle=ls, linewidth=lw, marker=mk, markersize=5)
            ax.fill_between(xs, np.clip(ym - ys, 0, 1), np.clip(ym + ys, 0, 1), color=col, alpha=0.12)
        ax.invert_xaxis()  # Left = far (12cm / 90deg), Right = target (0cm / 0deg)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylim(-0.02, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5, loc="upper left")

    fig.suptitle("Unified 3D Multi-Scale Contrastive Energy E_theta vs. 61D Hybrid / LSGAN / s_geom (20 Modes)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    Path(args.out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png, dpi=150)
    plt.close(fig)
    print(f"\n[ab] Saved monotonicity curves -> {args.out_png}")

    # Side-by-side 33-cat OakInk comparison if both all_summaries.json exist
    oakink_ab = {}
    if Path(args.hybrid_eval).is_file() and Path(args.energy_eval).is_file():
        h_list = json.loads(Path(args.hybrid_eval).read_text())
        e_list = json.loads(Path(args.energy_eval).read_text())
        h_map = {r["run_name"]: r for r in h_list}
        e_map = {r["run_name"]: r for r in e_list}
        common = [r["run_name"] for r in h_list if r["run_name"] in e_map]

        def agg_group(names: list[str], src: dict[str, dict]) -> dict[str, float]:
            rows = [src[n] for n in names]
            def m_valid(k):
                vs = [r[k] for r in rows if r.get(k) is not None and not np.isnan(r[k])]
                return round(float(np.mean(vs)), 4) if vs else float("nan")
            sp = m_valid("same_part_mean")
            dp = m_valid("diff_part_mean")
            si = m_valid("same_intent_mean")
            di = m_valid("diff_intent_mean")
            return {
                "n_runs": len(rows),
                "same_part": sp,
                "diff_part": dp,
                "part_gap": round(sp - dp, 4) if not (np.isnan(sp) or np.isnan(dp)) else float("nan"),
                "same_intent": si,
                "diff_intent": di,
                "intent_gap": round(si - di, 4) if not (np.isnan(si) or np.isnan(di)) else float("nan"),
                "top1_pct": round(m_valid("retr_top1") * 100.0, 2),
                "top3_pct": round(m_valid("retr_top3") * 100.0, 2),
            }

        groups = {
            "seen_use": [n for n in common if h_map[n]["is_seen"] and n.endswith("__use")],
            "seen_handover": [n for n in common if h_map[n]["is_seen"] and not n.endswith("__use")],
            "unseen_23_zeroshot": [n for n in common if not h_map[n]["is_seen"]],
            "all_43": common,
        }
        print("\n=== 33-CATEGORY OAKINK BENCHMARK A/B (Hybrid 0.5+0.5 vs. Unified Energy E_theta) ===")
        for gname, gnames in groups.items():
            hg = agg_group(gnames, h_map)
            eg = agg_group(gnames, e_map)
            oakink_ab[gname] = {"hybrid": hg, "energy": eg}
            print(f"\n[{gname}] (n={len(gnames)} runs)")
            print(f"  Hybrid : same_part={hg['same_part']:.3f} vs diff={hg['diff_part']:.3f} (gap={hg['part_gap']:+.3f}) | same_int={hg['same_intent']:.3f} vs diff={hg['diff_intent']:.3f} (gap={hg['intent_gap']:+.3f}) | Top1={hg['top1_pct']:.1f}% Top3={hg['top3_pct']:.1f}%")
            print(f"  Energy : same_part={eg['same_part']:.3f} vs diff={eg['diff_part']:.3f} (gap={eg['part_gap']:+.3f}) | same_int={eg['same_intent']:.3f} vs diff={eg['diff_intent']:.3f} (gap={eg['intent_gap']:+.3f}) | Top1={eg['top1_pct']:.1f}% Top3={eg['top3_pct']:.1f}%")

        # Per-category Top1 win/loss tally on unseen 23
        wins, losses, ties = 0, 0, 0
        print("\n  [Per-Run Unseen 23 Top-1 & Part Gap A/B]")
        for n in groups["unseen_23_zeroshot"]:
            ht1 = h_map[n]["retr_top1"] * 100.0
            et1 = e_map[n]["retr_top1"] * 100.0
            if et1 > ht1 + 0.5: wins += 1
            elif et1 < ht1 - 0.5: losses += 1
            else: ties += 1
            hpg = (h_map[n]["same_part_mean"] - h_map[n]["diff_part_mean"]) if (h_map[n].get("same_part_mean") is not None and h_map[n].get("diff_part_mean") is not None) else float("nan")
            epg = (e_map[n]["same_part_mean"] - e_map[n]["diff_part_mean"]) if (e_map[n].get("same_part_mean") is not None and e_map[n].get("diff_part_mean") is not None) else float("nan")
            print(f"    {n:28s}: Top1 {ht1:5.1f}% -> {et1:5.1f}% ({et1-ht1:+5.1f}%) | part_gap {hpg:+.3f} -> {epg:+.3f}")
        print(f"  Unseen Top-1 W/T/L (Energy vs Hybrid): {wins}W / {ties}T / {losses}L")
        oakink_ab["unseen_wtl"] = {"wins": wins, "ties": ties, "losses": losses}

    summary_out = {
        "mono_stats": mono_stats,
        "dists_cm": dists_cm,
        "angles_deg": angles_deg,
        "trans_mean_raw": {k: [round(float(x), 4) for x in res_t[k].mean(0)] for k in ("energy_raw", "hybrid_raw", "amp_raw", "s_geom_raw")},
        "trans_mean_tot": {k: [round(float(x), 4) for x in res_t[k].mean(0)] for k in ("energy_tot", "hybrid_tot", "amp_tot", "s_geom_tot")},
        "rot_mean_raw": {k: [round(float(x), 4) for x in res_r[k].mean(0)] for k in ("energy_raw", "hybrid_raw", "amp_raw", "s_geom_raw")},
        "oakink_ab": oakink_ab,
    }
    Path(args.out_json).write_text(json.dumps(summary_out, indent=2))
    print(f"[ab] Saved summary JSON -> {args.out_json}")


if __name__ == "__main__":
    main()
