#!/usr/bin/env python3
"""Step 2 (`oakink` conda env): Build side-by-side PNG & multi-page PDF report
pairing Simulation Best Grasp Screenshot (LEFT) with Shaded 3D Mirrored MANO
Reference Hand + Affordance/Non-Affordance Object Point Cloud (RIGHT), using
exact RSS paper terminology (PoE Score S, F_pose, F_aff, F_dist, F_loc).

Run with `oakink` env (which provides chumpy for MANO_RIGHT.pkl):
    /data4t/szc/conda/envs/oakink/bin/python \
      /home/szc/work/graspcalculator/integrations/build_sim_vs_mano_ref_report.py
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import torch


def render_mano_ref_ax(ax, ref_pt_path: Path, mano_faces: np.ndarray) -> str:
    r = torch.load(ref_pt_path, map_location="cpu")
    v = r["points"][0].numpy()  # (778, 3) mirrored left MANO hand
    o = r["obj"].numpy()        # (2048, 3)
    lab = r["lab"].numpy()      # (2048,) 0=affordance, 1=non-affordance

    # Affordance (warm orange-red) vs Non-affordance (cool steel-blue)
    ocol = np.where(
        (lab == 0)[:, None],
        np.array([[0.85, 0.35, 0.15]]),
        np.array([[0.35, 0.50, 0.68]]),
    )
    ax.scatter(*o.T, c=ocol, s=4.5, alpha=0.88, edgecolors="none", depthshade=True)

    f = mano_faces[:, [0, 2, 1]]  # mirrored left-hand winding
    tris = v[f]
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    nrm = np.cross(e1, e2)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-8
    light = np.array([0.4, -0.5, 0.77])
    light /= np.linalg.norm(light)
    shade = 0.42 + 0.58 * np.clip(np.abs(nrm @ light), 0.0, 1.0)
    base_skin = np.array([0.92, 0.75, 0.64])
    fcols = np.clip(shade[:, None] * base_skin[None, :], 0.0, 1.0)
    fcols_rgba = np.concatenate([fcols, np.full((len(fcols), 1), 0.92)], axis=1)

    poly = Poly3DCollection(tris, facecolors=fcols_rgba, edgecolors="none", linewidths=0.0)
    ax.add_collection3d(poly)

    allp = np.concatenate([o, v], axis=0)
    c = (allp.max(0) + allp.min(0)) / 2.0
    rad = max((allp.max(0) - allp.min(0)).max() / 2.0, 0.05)
    ax.set_xlim(c[0] - rad, c[0] + rad)
    ax.set_ylim(c[1] - rad, c[1] + rad)
    ax.set_zlim(c[2] - rad, c[2] + rad)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=22, azim=-55)
    ax.set_facecolor("#f3f5f8")
    ax.set_axis_off()
    return r.get("ref", "")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--sim_dir",
        default="/home/szc/work/graspcalculator/reports/stage3_all30_sim_best_grasps",
    )
    p.add_argument(
        "--ref_dir",
        default="/home/szc/work/graspcalculator/refs_by_cat",
    )
    p.add_argument(
        "--mano_pkl",
        default="/home/szc/work/OakInk/assets/mano_v1_2/models/MANO_RIGHT.pkl",
    )
    p.add_argument(
        "--out_prefix",
        default="/home/szc/work/graspcalculator/reports/stage3_all30_det_sim_vs_mano_ref",
    )
    p.add_argument(
        "--title_mode",
        default="Use Mode",
        help="Mode label for figure suptitle",
    )
    args = p.parse_args()

    sim_dir = Path(args.sim_dir)
    ref_dir = Path(args.ref_dir)
    rows = json.loads((sim_dir / "summary.json").read_text())

    with open(args.mano_pkl, "rb") as f:
        mano_data = pickle.load(f, encoding="latin1")
    mano_faces = np.asarray(mano_data["f"], dtype=np.int64)

    ordered = sorted(rows, key=lambda x: (x["category"], x["obj_id"]))
    n = len(ordered)

    def draw_pair(fig, nrows: int, slot_idx: int, item: dict):
        r_i = slot_idx // 2
        c_pair = slot_idx % 2
        # LEFT: Simulation Best Grasp Screenshot (GoalViz hidden)
        ax_sim = fig.add_subplot(nrows, 4, r_i * 4 + c_pair * 2 + 1)
        img = plt.imread(str(sim_dir / item["image_file"]))
        ax_sim.imshow(img)
        ax_sim.axis("off")
        ax_sim.set_title(
            f"{item['category']} ({item['obj_id']}) — Sim Sharpa  |  S = {item['max_S']:.3f}\n"
            f"F_pose={item['F_pose']:.2f}  F_aff={item['F_aff']:.2f}  "
            f"F_dist={item['F_dist']:.2f}  F_loc={item['F_loc']:.2f}",
            fontsize=9.2,
            fontweight="bold",
            pad=4,
        )

        # RIGHT: 3D Mirrored Left MANO Ref + Affordance/Non-Affordance Object Cloud
        ax_ref = fig.add_subplot(nrows, 4, r_i * 4 + c_pair * 2 + 2, projection="3d")
        rname = item.get("ref_name", item["category"])
        cand_pt = ref_dir / f"{rname}.pt"
        if not cand_pt.exists():
            cand_pt = ref_dir / f"{item['category']}.pt"
        ref_id = render_mano_ref_ax(ax_ref, cand_pt, mano_faces)
        ax_ref.set_title(
            f"Human MANO Ref [{rname}] ({ref_id})\n[Orange: Affordance P_aff  |  Blue: Non-Afford P_oth]",
            fontsize=8.5,
            fontweight="bold",
            pad=2,
        )

    # 1) Full overview PNG (all 30 objects: 15 rows x 2 pairs)
    nrows_all = (n + 1) // 2
    fig = plt.figure(figsize=(19.0, 4.1 * nrows_all))
    for idx, item in enumerate(ordered):
        draw_pair(fig, nrows_all, idx, item)
    fig.suptitle(
        f"Grasp2Use Deterministic Evaluation [{args.title_mode}] (30 Objects x 4 Trials x 580 Steps, tol=0.04m, tau=0.60): "
        "Sim Sharpa Grasp (Left) vs. Human MANO Reference (Right)",
        fontsize=13.0,
        fontweight="bold",
        y=0.996,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.991])
    out_png = Path(f"{args.out_prefix}.png")
    fig.savefig(out_png, dpi=135)
    plt.close(fig)

    # 2) Clean multi-page PDF (6 objects = 3 rows x 2 pairs per page -> 5 crisp pages)
    out_pdf = Path(f"{args.out_prefix}.pdf")
    per_page = 6
    total_pages = (n + per_page - 1) // per_page
    with PdfPages(out_pdf) as pdf:
        for p_idx, start in enumerate(range(0, n, per_page), start=1):
            chunk = ordered[start : start + per_page]
            pr = (len(chunk) + 1) // 2
            fig = plt.figure(figsize=(18.0, 4.4 * pr))
            for idx, item in enumerate(chunk):
                draw_pair(fig, pr, idx, item)
            fig.suptitle(
                f"Grasp2Use Deterministic Evaluation [{args.title_mode}] (Sim Left vs. MANO Ref Right) — Page {p_idx}/{total_pages}",
                fontsize=13,
                fontweight="bold",
                y=0.99,
            )
            plt.tight_layout(rect=[0, 0, 1, 0.965])
            pdf.savefig(fig, dpi=150)
            plt.close(fig)

    print(f"[done] Wrote side-by-side PNG: {out_png}")
    print(f"[done] Wrote multi-page PDF:   {out_pdf}")


if __name__ == "__main__":
    main()
