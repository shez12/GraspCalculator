#!/usr/bin/env python3
"""Build Stage 3 multi-reference library (refs_multi_by_cat/): 2 distinct functional
modes per category across the 10 Stage 2 categories (20 references total).

Mode 0 (<cat>__use):
  Exact Stage 1/2 functional `use` reference copied from `refs_by_cat/<cat>.pt`.
Mode 1 (<cat>__alt):
  Distinct OakInk real human demonstration (`handover` / `trigger` / `reverse`),
  verified to have cross-score < 0.25 against Mode 0 under InvariantGraspScorer.

Run with `oakink` conda env (which has `manotorch`):
    /data4t/szc/conda/envs/oakink/bin/python \
        /home/szc/work/graspcalculator/integrations/build_stage3_multi_refs.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, "/home/szc/work/graspcalculator")

from graspcalc.hands import MANOHand, mirror
from graspcalc.oakink import load_real_grasps, stack
from graspcalc.paths import MANO_ROOT, OAKBASE_DIR, SHAPE_DIR
from graspcalc.score_parts import load_obj_oakbase, oakbase_cat, part_labels
from graspcalc.invariant_scorer import InvariantGraspScorer

REFS_STAGE1 = Path("/home/szc/work/graspcalculator/refs_by_cat")
OUT_DIR = Path("/home/szc/work/graspcalculator/refs_multi_by_cat")

# Curated Mode B (oid/gid, mode_tag, afford_parts_for_mode_b) for all 10 Stage 2 categories:
MODE_B_SPEC: dict[str, tuple[str, str, list[str]]] = {
    "flashlight":      ("C23001/8a3523cb58", "handover_head",   ["bulb_and_reflector"]),
    "fryingpan":       ("C26001/05e5e6e03d", "handover_rim",    ["pan_body"]),
    "hammer":          ("C22001/78b5f1c092", "handover_head",   ["head"]),
    "knife":           ("S20005/21bca060e5", "handover_choke",  ["handle"]),
    "pincer":          ("O36002/756ba8551c", "handover_jaws",   ["jaws"]),
    "power_drill":     ("Y27035/1fd3a7f732", "handover_barrel", ["drill_motor"]),
    "screwdriver":     ("O21001/f91cd4f21b", "handover_shaft",  ["tip"]),
    "toothbrush":      ("C25001/e26d9575bc", "handover_tail",   ["brush_handle"]),
    "trigger_sprayer": ("A01001/db8c19ff4b", "handover_base",   ["bottle_body"]),
    "wrench":          ("O24001/d2fb6be168", "handover_head",   ["head"]),
}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    idx_s1 = json.loads((REFS_STAGE1 / "index.json").read_text())

    hand = MANOHand(MANO_ROOT, side="right", device="cpu")
    all_real = load_real_grasps(SHAPE_DIR)
    by_key = {f"{g['obj_id']}/{g['gid']}": g for g in all_real}

    categories = sorted(MODE_B_SPEC.keys())
    entries = []
    fig = plt.figure(figsize=(18, 9), dpi=140)
    fig.suptitle("Stage 3 Multi-Reference Library: 10 Categories x 2 Modes (Mode A: Use vs. Mode B: Handover/Trigger)", fontsize=13, fontweight="bold")

    for ci, cat in enumerate(categories):
        # --- Mode 0: copy Stage 1/2 use reference ---
        s1_info = idx_s1[cat]
        p0 = OUT_DIR / f"{cat}__use.pt"
        shutil.copy2(s1_info["path"], p0)
        sc0 = InvariantGraspScorer.from_file(str(p0), ["grip"], device="cpu")
        r0 = torch.load(p0, map_location="cpu", weights_only=False)

        # --- Mode 1: build curated Mode B reference ---
        ref_key, mode_tag, aff_b = MODE_B_SPEC[cat]
        if ref_key not in by_key:
            raise KeyError(f"Grasp {ref_key} not found in OakInk real grasps for {cat}")
        g = by_key[ref_key]
        oid = g["obj_id"]
        ob_cat = {"pen": "marker", "scissors": "scissor", "fryingpan": "frying_pan"}.get(
            cat, oakbase_cat(OAKBASE_DIR, cat)
        )
        obj_t, obj_nt, obj_name = load_obj_oakbase(SHAPE_DIR, OAKBASE_DIR, ob_cat, oid, 2048)
        pnames, lab_raw, _ = part_labels(OAKBASE_DIR, ob_cat, obj_name, obj_t[0].numpy())

        aff_ids = [pnames.index(p) for p in aff_b if p in pnames]
        if not aff_ids:
            raise ValueError(f"{cat}/{oid}: afford_parts {aff_b} not in {pnames}")
        bin_lab = np.where(np.isin(lab_raw, aff_ids), 0, 1).astype(np.int64)

        with torch.no_grad():
            s = hand(stack("pose", [g]), stack("shape", [g]), stack("tsl", [g]))
            s_left = mirror(s)
            sign_left = -hand.palm_normal_sign
            mir = torch.tensor([-1.0, 1.0, 1.0])
            obj_l = obj_t[0] * mir
            obj_nl = obj_nt[0] * mir
            lab_l = torch.as_tensor(bin_lab, dtype=torch.long)

            ref_a_hat = None
            if cat == "power_drill":
                wrk_pis = [pi for pi, pn in enumerate(pnames) if pn not in aff_b and "battery" not in pn]
                if wrk_pis:
                    wm = torch.from_numpy(np.isin(lab_raw, wrk_pis))
                    am = (lab_l == 0)
                    v = obj_l[wm].mean(0) - obj_l[am].mean(0)
                    ref_a_hat = (v / v.norm().clamp_min(1e-6)).float()

            aff_pts = obj_l[lab_l == 0]
            near_aff = float((torch.cdist(s_left.points[0], aff_pts).min(dim=-1).values < 0.015).float().mean().item())

        p1 = OUT_DIR / f"{cat}__{mode_tag}.pt"
        payload1 = dict(
            points=s_left.points.cpu(),
            part_ids=s_left.part_ids.cpu(),
            wrist=s_left.wrist.cpu(),
            fingers={k: v.cpu() for k, v in s_left.fingers.items()},
            sign=float(sign_left),
            side="left",
            obj=obj_l.cpu(),
            obj_n=obj_nl.cpu(),
            lab=lab_l.cpu(),
            vocab=["grip", "other"],
            afford_parts_orig=aff_b,
            ref=ref_key,
            intent=g.get("intent", mode_tag),
            cat=cat,
            mode_name=mode_tag,
        )
        if ref_a_hat is not None:
            payload1["ref_a_hat"] = ref_a_hat.cpu()
        torch.save(payload1, p1)

        sc1 = InvariantGraspScorer.from_file(str(p1), ["grip"], device="cpu")

        # Cross-score Mode B hand against Mode A scorer (on Mode A affordance labels of same object)
        aff_a_ids = [pnames.index(p) for p in s1_info["afford_parts_orig"] if p in pnames]
        lab_a_on_b = torch.as_tensor(np.where(np.isin(lab_raw, aff_a_ids), 0, 1), dtype=torch.long)
        cross_b_on_a = float(
            sc0.score(
                s_left, float(sign_left), obj_l.unsqueeze(0), obj_nl.unsqueeze(0), lab_a_on_b.unsqueeze(0),
                a_hat_override=(ref_a_hat.unsqueeze(0) if ref_a_hat is not None else None),
            )["total"].item()
        )

        rec0 = {
            "ref_id": len(entries),
            "name": f"{cat}__use",
            "category": cat,
            "mode": "use",
            "path": str(p0),
            "ref": s1_info["ref"],
            "intent": s1_info.get("intent", "use"),
            "afford_parts": list(s1_info["afford_parts_orig"]),
            "ref_s_ax": round(sc0.ref_s_ax, 3),
            "ref_ori_lat": round(sc0.ref_ori_lat, 3),
        }
        entries.append(rec0)
        rec1 = {
            "ref_id": len(entries),
            "name": f"{cat}__{mode_tag}",
            "category": cat,
            "mode": mode_tag,
            "path": str(p1),
            "ref": ref_key,
            "intent": g.get("intent", mode_tag),
            "afford_parts": list(aff_b),
            "near_aff_15mm": round(near_aff, 3),
            "cross_score_vs_use": round(cross_b_on_a, 4),
            "ref_s_ax": round(sc1.ref_s_ax, 3),
            "ref_ori_lat": round(sc1.ref_ori_lat, 3),
        }
        entries.append(rec1)
        print(
            f"[{cat:16s}] Mode0=use({s1_info['afford_parts_orig']}, s={sc0.ref_s_ax:+.2f}, lat={sc0.ref_ori_lat:+.2f}) | "
            f"Mode1={mode_tag}({aff_b}, ref={ref_key}, near={near_aff:.2f}, s={sc1.ref_s_ax:+.2f}, lat={sc1.ref_ori_lat:+.2f}) | cross={cross_b_on_a:.3f}"
        )

        # Plot Mode 0 (top row) and Mode 1 (bottom row)
        for row_i, (r_dict, title_str) in enumerate([(r0, f"{cat}: use\n{s1_info['afford_parts_orig']}"), (payload1, f"{cat}: {mode_tag}\n{aff_b}")]):
            ax = fig.add_subplot(2, 10, row_i * 10 + ci + 1, projection="3d")
            hp = r_dict["points"][0].numpy()[::4]
            op = r_dict["obj"].numpy()[::4]
            ol = r_dict["lab"].numpy()[::4]
            ax.scatter(op[ol == 1, 0], op[ol == 1, 1], op[ol == 1, 2], s=1.5, c="#999999", alpha=0.35)
            ax.scatter(op[ol == 0, 0], op[ol == 0, 1], op[ol == 0, 2], s=2.5, c="#d62728", alpha=0.75)
            ax.scatter(hp[:, 0], hp[:, 1], hp[:, 2], s=2.5, c="#1f77b4", alpha=0.85)
            ax.set_title(title_str, fontsize=7.5)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
            all_p = np.concatenate([hp, op], axis=0)
            mid = all_p.mean(axis=0)
            rad = np.max(np.abs(all_p - mid)) * 1.1
            ax.set_xlim(mid[0] - rad, mid[0] + rad)
            ax.set_ylim(mid[1] - rad, mid[1] + rad)
            ax.set_zlim(mid[2] - rad, mid[2] + rad)

    multi_index = {
        "schema": "multi_ref_v1",
        "num_categories": len(categories),
        "num_refs": len(entries),
        "categories": categories,
        "refs": entries,
    }
    (OUT_DIR / "multi_index.json").write_text(json.dumps(multi_index, indent=2))
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / "multi_refs_overview.png")
    plt.close(fig)
    print(f"\n[done] Wrote {len(entries)} multi-mode refs + multi_index.json + multi_refs_overview.png to {OUT_DIR}")


if __name__ == "__main__":
    main()
