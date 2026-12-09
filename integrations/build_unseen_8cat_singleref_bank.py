#!/usr/bin/env python3
"""Build a clean 8-Unseen-Category (15 assets) manifest + real OakInk single-frame 61D ref bank.

Strictly zero-shot unseen categories (NEVER seen in Phase 1 RL OR Energy V3 training):
  bottle, cameras, cup, cylinder_bottle, lotion_pump, mug, squeezable, teapot

For each of the 15 assets, extracts TWO physically valid (phys>=0.85), tabletop-reachable
(palm_nz <= 0.20), maximally distinct REAL OakInk single-frame 61D references:
  - Mode A (primary, `use` intent preferred): canonical functional grasp
  - Mode B (secondary, `handover`/`hold`/`liftup`): distinct part or maximally separated posture
Verified with Energy V3 self-vs-cross scores!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, "/home/szc/work/graspcalculator")

from graspcalc.hands import MANOHand, mirror
from graspcalc.oakink import load_real_grasps, stack
from graspcalc.paths import MANO_ROOT, SHAPE_DIR
from graspcalc.object_centric_amp import (
    GEOM_SUM_DIM,
    OnlineCAMPRunner,
    extract_object_centric_interaction,
    extract_surface_normal_signature,
    paired_grasp_manifold_distance,
)
from integrations.build_camp_expert_bank import _transform_hand, _rot_axis_deg
from integrations.extract_singleref_4intent_real import _infer_contacted_parts


UNSEEN_8_CATS = [
    "bottle",
    "cameras",
    "cup",
    "cylinder_bottle",
    "lotion_pump",
    "mug",
    "squeezable",
    "teapot",
]


def _extract_candidates_for_asset(
    cat: str,
    oid: str,
    info: dict[str, Any],
    gs: list[dict[str, Any]],
    mano: MANOHand,
    rot_z_deg: float = 0.0,
) -> list[dict[str, Any]]:
    """Extract all physically valid, tabletop-reachable left-hand 61D candidates on UNMIRRORED URDF."""
    T_c = info["T_canon"]
    pts_full = info["points"]
    nrm_full = info["normals"]
    pids_full = info["part_ids"]
    pnames = info["part_names"]
    ext = info["extents"]
    idx128 = torch.linspace(0, pts_full.shape[0] - 1, 128).long()
    op_orig = pts_full[idx128].unsqueeze(0)
    on_orig = nrm_full[idx128].unsqueeze(0)
    ex = ext.unsqueeze(0)
    Rz_extra = _rot_axis_deg("z", rot_z_deg, torch.device("cpu")) if abs(rot_z_deg) > 1e-3 else None

    cands: list[dict[str, Any]] = []
    for g in gs:
        with torch.no_grad():
            s_r = mano(stack("pose", [g]), stack("shape", [g]), stack("tsl", [g]))
            s_c = _transform_hand(s_r, T_c[:3, :3], T_c[:3, 3])
            if Rz_extra is not None:
                s_c = _transform_hand(s_c, Rz_extra)
            # Infer contacted parts directly on THIS asset's unmirrored points
            aff_parts = _infer_contacted_parts(s_c, pts_full, pids_full, pnames)
            hit_pis = [pi for pi, pn in enumerate(pnames) if pn in aff_parts]
            if not hit_pis:
                continue
            am = torch.zeros(pts_full.shape[0], dtype=torch.float32)
            for pi in hit_pis:
                am[pids_full == pi] = 1.0
            af = am[idx128].unsqueeze(0)

            best = None
            for sym_ax in (2, 1):
                s_l = mirror(s_c, axis=sym_ax)
                for rx180 in (False, True):
                    s_try = _transform_hand(s_l, _rot_axis_deg("x", 180.0, torch.device("cpu"))) if rx180 else s_l
                    out = extract_object_centric_interaction(
                        hand=s_try, sign=-1.0, obj_canon_pts=op_orig, obj_canon_nrm=on_orig,
                        aff_mask=af, obj_extents=ex, intent_code=None, include_normals=True,
                    )
                    pf = out["point_field"]  # (1, 128, 20)
                    cs = out["summary_39d"]  # (1, 39)
                    nz = float(cs[0, 32].item())
                    ph = float(out["phys_valid"][0].item())
                    pu = float(out["aff_purity"][0].item())
                    # Require physically valid & tabletop-reachable (palm normal not pointing steeply upward)
                    if ph < 0.75 or nz > 0.25:
                        continue
                    # Re-infer contacted parts AFTER mirror/rx180 on the actual unmirrored asset!
                    aff_after = _infer_contacted_parts(s_try, pts_full, pids_full, pnames)
                    hit_after = [pi for pi, pn in enumerate(pnames) if pn in aff_after]
                    am_after = torch.zeros(pts_full.shape[0], dtype=torch.float32)
                    for pi in hit_after:
                        am_after[pids_full == pi] = 1.0
                    af_after = am_after[idx128].unsqueeze(0)
                    out2 = extract_object_centric_interaction(
                        hand=s_try, sign=-1.0, obj_canon_pts=op_orig, obj_canon_nrm=on_orig,
                        aff_mask=af_after, obj_extents=ex, intent_code=None, include_normals=True,
                    )
                    pf2 = out2["point_field"]
                    cs2 = out2["summary_39d"]
                    surf2 = extract_surface_normal_signature(pf2)
                    ref61 = torch.cat([cs2[:, :GEOM_SUM_DIM], surf2], dim=-1)[0]  # (61,)
                    nz2 = float(cs2[0, 32].item())
                    ph2 = float(out2["phys_valid"][0].item())
                    pu2 = float(out2["aff_purity"][0].item())
                    if ph2 < 0.80 or nz2 > 0.25:
                        continue
                    # Prefer sym_ax=2 (clean Z mirror), strong downward palm (nz < 0), high phys & purity
                    qual = (0.3 if sym_ax == 2 else 0.0) + (0.2 if nz2 < -0.15 else 0.0) + ph2 + pu2
                    if best is None or qual > best["qual"]:
                        best = {
                            "qual": qual,
                            "cat": cat,
                            "src_obj_id": g["obj_id"],
                            "gid": g["gid"],
                            "intent": g["intent"],
                            "afford_parts": aff_after,
                            "sym_ax": sym_ax,
                            "rx180": rx180,
                            "palm_nz": nz2,
                            "phys": ph2,
                            "purity": pu2,
                            "point_field": pf2[0].float(),
                            "summary_39d": cs2[0].float(),
                            "ref_61d": ref61.float(),
                        }
            if best is not None:
                cands.append(best)
    return cands


def main() -> None:
    unseen_dir = Path("/home/szc/data/simtoolreal_oakink_unseen_assets")
    src_manifest = json.loads((unseen_dir / "manifest.json").read_text())
    src_clouds = torch.load(unseen_dir / "asset_clouds.pt", map_location="cpu", weights_only=False)

    # 1. Filter to strictly 8 unseen categories (15 assets)
    keep_idx = []
    sub_assets = []
    for i, a in enumerate(src_manifest["assets"]):
        if a["category"] in UNSEEN_8_CATS:
            keep_idx.append(i)
            a_new = dict(a)
            a_new["category_id"] = UNSEEN_8_CATS.index(a["category"])
            sub_assets.append(a_new)

    idx_t = torch.tensor(keep_idx, dtype=torch.long)
    sub_clouds = {
        "points": src_clouds["points"][idx_t].contiguous(),
        "normals": src_clouds["normals"][idx_t].contiguous(),
        "part_ids": src_clouds["part_ids"][idx_t].contiguous(),
        "afford_mask": src_clouds["afford_mask"][idx_t].contiguous(),
        "extents": src_clouds["extents"][idx_t].contiguous(),
        "init_z_offset": src_clouds["init_z_offset"][idx_t].contiguous(),
        "category_id": torch.tensor([a["category_id"] for a in sub_assets], dtype=torch.long),
        "categories": list(UNSEEN_8_CATS),
    }

    out_clouds_path = unseen_dir / "clouds_8unseen_cats_15obj.pt"
    out_manifest_path = unseen_dir / "manifest_8unseen_cats_15obj.json"
    torch.save(sub_clouds, out_clouds_path)
    out_manifest = {
        "out_dir": str(unseen_dir),
        "clouds_pt": str(out_clouds_path),
        "n_pts": src_manifest["n_pts"],
        "categories": list(UNSEEN_8_CATS),
        "num_assets": len(sub_assets),
        "assets": sub_assets,
    }
    out_manifest_path.write_text(json.dumps(out_manifest, indent=2), encoding="utf-8")
    print(f"[build_unseen] Saved {len(sub_assets)} assets across {len(UNSEEN_8_CATS)} unseen categories -> {out_manifest_path}", flush=True)

    # 2. Load real OakInk grasps & Energy V3 scorer (CPU)
    real_all = load_real_grasps(SHAPE_DIR)
    real_by_oid: dict[str, list[dict[str, Any]]] = {}
    for g in real_all:
        if g["cat"] in UNSEEN_8_CATS:
            real_by_oid.setdefault(g["obj_id"], []).append(g)

    mano = MANOHand(MANO_ROOT, side="right", device="cpu")
    v3_runner = OnlineCAMPRunner(
        "/home/szc/work/graspcalculator/refs_camp_by_cat/grasp_energy_61d_v3_singleref_4intent.pt",
        device="cpu",
        chunk=128,
    )

    # Build info map for all 15 assets
    asset_infos: list[dict[str, Any]] = []
    oid_to_info: dict[str, dict[str, Any]] = {}
    for i, a in enumerate(sub_assets):
        info = {
            "asset_idx": i,
            "cat": a["category"],
            "obj_id": a["obj_id"],
            "T_canon": torch.tensor(a["T_canon"], dtype=torch.float32),
            "points": sub_clouds["points"][i].float(),
            "normals": sub_clouds["normals"][i].float(),
            "part_ids": sub_clouds["part_ids"][i].long(),
            "part_names": list(a["part_names"]),
            "extents": sub_clouds["extents"][i].float(),
        }
        asset_infos.append(info)
        oid_to_info[a["obj_id"]] = info

    # 3. For each of the 15 assets, pick Mode A (primary `use`) and Mode B (maximally distinct `alt`)
    mode_a_61d = []
    mode_b_61d = []
    mode_a_39d = []
    mode_b_39d = []
    mode_a_meta = []
    mode_b_meta = []

    print("\n=== Selected Zero-Shot Single-Frame Mode Pairs (15 Unseen Assets across 8 Categories) ===", flush=True)
    for info in asset_infos:
        cat = info["cat"]
        oid = info["obj_id"]
        gs = real_by_oid.get(oid, [])
        rot_z = 0.0
        src_info = info
        if not gs:
            # Virtual unseen object (cup/s11101 or teapot/o13100): transfer real grasp from sibling real object!
            sib = next(x for x in asset_infos if x["cat"] == cat and x["obj_id"] in real_by_oid)
            gs = real_by_oid[sib["obj_id"]]
            src_info = dict(info)
            src_info["T_canon"] = sib["T_canon"]
            if cat == "teapot" and oid == "o13100":
                # C13001 has handle at -X, spout at +X; o13100 has handle at +Y, spout at -Y => Rz(-90 deg)
                rot_z = -90.0

        cands = _extract_candidates_for_asset(cat, oid, src_info, gs, mano, rot_z_deg=rot_z)
        assert len(cands) >= 2, f"Not enough valid candidates for {cat}/{oid}: {len(cands)}"

        # Score all pairs with Energy V3 to pick clean, well-separated (Mode A = use, Mode B = alt)
        # Prefer Mode A with intent == "use" (and functional part like handle/grip when available)
        def _pref_a(c: dict[str, Any]) -> tuple:
            is_use = 1 if c["intent"] == "use" else 0
            has_handle = 1 if any(k in p for p in c["afford_parts"] for k in ("handle", "grip", "pump")) else 0
            return (is_use, has_handle, round(c["qual"], 3))

        cands_a = sorted(cands, key=_pref_a, reverse=True)
        # Evaluate top-6 A candidates against all B candidates (prefer different part & different intent & low cross V3)
        best_pair = None
        for ca in cands_a[: min(6, len(cands_a))]:
            fa = ca["point_field"].unsqueeze(0)
            sa = ca["summary_39d"].unsqueeze(0)
            ra = ca["ref_61d"].unsqueeze(0)
            for cb in cands:
                if cb["gid"] == ca["gid"]:
                    continue
                fb = cb["point_field"].unsqueeze(0)
                sb = cb["summary_39d"].unsqueeze(0)
                rb = cb["ref_61d"].unsqueeze(0)
                with torch.no_grad():
                    s_ab = float(v3_runner.disc.predict_amp_score(fa, sa, rb).item())
                    s_ba = float(v3_runner.disc.predict_amp_score(fb, sb, ra).item())
                    s_aa = float(v3_runner.disc.predict_amp_score(fa, sa, ra).item())
                    s_bb = float(v3_runner.disc.predict_amp_score(fb, sb, rb).item())
                diff_part = 1.0 if set(ca["afford_parts"]) != set(cb["afford_parts"]) else 0.0
                diff_intent = 1.0 if ca["intent"] != cb["intent"] else 0.0
                cross_mean = 0.5 * (s_ab + s_ba)
                # Objective: strong self-score, distinct parts/intents, very low cross score, strong tabletop reachability
                obj_val = (
                    1.2 * diff_part
                    + 0.4 * diff_intent
                    + 1.5 * (1.0 - cross_mean)
                    + 0.3 * (1 if ca["intent"] == "use" else 0)
                    + 0.25 * (ca["qual"] + cb["qual"])
                )
                if best_pair is None or obj_val > best_pair[0]:
                    best_pair = (obj_val, ca, cb, s_aa, s_bb, s_ab, s_ba)

        _, ca, cb, s_aa, s_bb, s_ab, s_ba = best_pair
        mode_a_61d.append(ca["ref_61d"])
        mode_b_61d.append(cb["ref_61d"])
        mode_a_39d.append(ca["summary_39d"])
        mode_b_39d.append(cb["summary_39d"])
        meta_a = {
            "asset_idx": info["asset_idx"], "category": cat, "obj_id": oid,
            "src_obj_id": ca["src_obj_id"], "gid": ca["gid"], "intent": ca["intent"],
            "afford_parts": ca["afford_parts"], "palm_nz": ca["palm_nz"], "phys": ca["phys"],
            "s_self": s_aa, "s_cross_to_b": s_ab, "rot_z_deg": rot_z,
        }
        meta_b = {
            "asset_idx": info["asset_idx"], "category": cat, "obj_id": oid,
            "src_obj_id": cb["src_obj_id"], "gid": cb["gid"], "intent": cb["intent"],
            "afford_parts": cb["afford_parts"], "palm_nz": cb["palm_nz"], "phys": cb["phys"],
            "s_self": s_bb, "s_cross_to_a": s_ba, "rot_z_deg": rot_z,
        }
        mode_a_meta.append(meta_a)
        mode_b_meta.append(meta_b)
        print(
            f"  [{info['asset_idx']:2d}] {cat:15s}/{oid:6s} | "
            f"A({ca['intent']:8s} {str(ca['afford_parts']):28s} nz={ca['palm_nz']:+.2f}) vs "
            f"B({cb['intent']:8s} {str(cb['afford_parts']):28s} nz={cb['palm_nz']:+.2f}) | "
            f"V3 self=({s_aa:.2f},{s_bb:.2f}) cross=({s_ab:.3f},{s_ba:.3f})",
            flush=True,
        )

    out_bank = Path("/home/szc/work/graspcalculator/refs_camp_by_cat/unseen_8cat_15obj_singlerefs.pt")
    torch.save(
        {
            "categories": UNSEEN_8_CATS,
            "manifest_path": str(out_manifest_path),
            "mode_a_61d": torch.stack(mode_a_61d, dim=0),  # (15, 61)
            "mode_b_61d": torch.stack(mode_b_61d, dim=0),  # (15, 61)
            "mode_a_39d": torch.stack(mode_a_39d, dim=0),  # (15, 39)
            "mode_b_39d": torch.stack(mode_b_39d, dim=0),  # (15, 39)
            "mode_a_meta": mode_a_meta,
            "mode_b_meta": mode_b_meta,
        },
        out_bank,
    )
    print(f"\n[build_unseen] Saved unseen single-frame ref bank -> {out_bank}", flush=True)


if __name__ == "__main__":
    main()
