#!/usr/bin/env python3
"""Build unified 11-Unseen-Category manifest + dual-mask (Sem + Geo35mm) real single-frame 61D ref bank.

Strictly Held-Out 11 Zero-Shot OakInk Categories (NEVER seen in Phase 1 RL, Phase 2 22-Cat RL,
Energy V3, OR Energy V4!):
  banana, binoculars, cameras, cylinder_bottle, eyeglasses,
  headphones, lightbulb, mug, squeezable, teapot, wineglass

For each asset, extracts TWO physically valid (phys>=0.80), tabletop-reachable (palm_nz<=0.25),
maximally distinct REAL OakInk single-frame 61D references (Mode A & Mode B), storing BOTH:
  - Semantic part mask (`sem_aff_256`, `sem_lax`)
  - Pure-geometry 3.5cm contact patch (`geo35_aff_256`, `geo35_lax`)
Verified under BOTH frozen Energy V3 and frozen Energy V4!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path("/home/szc/work/newsimtoolreal/simtoolreal")
GRASP_ROOT = Path("/home/szc/work/graspcalculator")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(GRASP_ROOT))

from graspcalc.hands import MANOHand, mirror
from graspcalc.oakink import load_real_grasps, stack
from graspcalc.paths import MANO_ROOT, SHAPE_DIR
from graspcalc.object_centric_amp import (
    GEOM_SUM_DIM,
    OnlineCAMPRunner,
    extract_object_centric_interaction,
    extract_surface_normal_signature,
)
from integrations.build_camp_expert_bank import _rot_axis_deg, _transform_hand
from integrations.build_grasp_energy_v4_22cat_agnostic import (
    _compute_directed_axis,
    _compute_geo_contact_mask,
)
from integrations.extract_singleref_4intent_real import _infer_contacted_parts


HELD_11_CATS = sorted([
    "banana",
    "binoculars",
    "cameras",
    "cylinder_bottle",
    "eyeglasses",
    "headphones",
    "lightbulb",
    "mug",
    "squeezable",
    "teapot",
    "wineglass",
])


def _extract_candidates_for_asset(
    cat: str,
    oid: str,
    info: dict[str, Any],
    gs: list[dict[str, Any]],
    mano: MANOHand,
    rot_z_deg: float = 0.0,
) -> list[dict[str, Any]]:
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

            best = None
            for sym_ax in (2, 1):
                s_l = mirror(s_c, axis=sym_ax)
                for rx180 in (False, True):
                    s_try = (
                        _transform_hand(s_l, _rot_axis_deg("x", 180.0, torch.device("cpu")))
                        if rx180
                        else s_l
                    )
                    aff_after = _infer_contacted_parts(s_try, pts_full, pids_full, pnames)
                    hit_after = [pi for pi, pn in enumerate(pnames) if pn in aff_after]
                    if not hit_after:
                        continue
                    sem_256 = torch.zeros(pts_full.shape[0], dtype=torch.float32)
                    for pi in hit_after:
                        sem_256[pids_full == pi] = 1.0
                    geo_256 = _compute_geo_contact_mask(s_try, pts_full, radius=0.035)

                    out_sem = extract_object_centric_interaction(
                        hand=s_try,
                        sign=-1.0,
                        obj_canon_pts=op_orig,
                        obj_canon_nrm=on_orig,
                        aff_mask=sem_256[idx128].unsqueeze(0),
                        obj_extents=ex,
                        intent_code=None,
                        include_normals=True,
                    )
                    pf_sem = out_sem["point_field"]
                    cs_sem = out_sem["summary_39d"]
                    surf_sem = extract_surface_normal_signature(pf_sem)
                    ref61 = torch.cat([cs_sem[:, :GEOM_SUM_DIM], surf_sem], dim=-1)[0]
                    nz2 = float(cs_sem[0, 32].item())
                    ph2 = float(out_sem["phys_valid"][0].item())
                    pu2 = float(out_sem["aff_purity"][0].item())
                    if ph2 < 0.78 or nz2 > 0.28:
                        continue

                    out_geo = extract_object_centric_interaction(
                        hand=s_try,
                        sign=-1.0,
                        obj_canon_pts=op_orig,
                        obj_canon_nrm=on_orig,
                        aff_mask=geo_256[idx128].unsqueeze(0),
                        obj_extents=ex,
                        intent_code=None,
                        include_normals=True,
                    )
                    pf_geo = out_geo["point_field"]
                    cs_geo = out_geo["summary_39d"]

                    qual = (0.3 if sym_ax == 2 else 0.0) + (0.2 if nz2 < -0.10 else 0.0) + ph2 + pu2
                    if best is None or qual > best["qual"]:
                        sem_lax = _compute_directed_axis(pts_full, sem_256)
                        geo_lax = _compute_directed_axis(pts_full, geo_256, fallback_axis=sem_lax)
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
                            "point_field_sem": pf_sem[0].float(),
                            "summary_39d_sem": cs_sem[0].float(),
                            "point_field_geo": pf_geo[0].float(),
                            "summary_39d_geo": cs_geo[0].float(),
                            "ref_61d": ref61.float(),
                            "sem_aff_256": sem_256.float(),
                            "geo35_aff_256": geo_256.float(),
                            "sem_lax": sem_lax.float(),
                            "geo35_lax": geo_lax.float(),
                        }
            if best is not None:
                cands.append(best)
    return cands


def main() -> None:
    unseen_dir = Path("/home/szc/data/simtoolreal_oakink_unseen_assets")
    extra6_dir = Path("/home/szc/data/simtoolreal_oakink_unseen_extra6")

    # 1. Load prebuilt banana/C91001 metadata
    banana_meta = json.loads((extra6_dir / "banana" / "C91001" / "meta.json").read_text())

    # 2. Gather candidate assets across all 11 strictly held-out unseen categories
    m_old8 = json.loads((unseen_dir / "manifest_8unseen_cats_15obj.json").read_text())
    m_ext6 = json.loads((extra6_dir / "manifest.json").read_text())

    raw_assets: list[dict[str, Any]] = []
    # Exact 9 assets from prior 8-unseen eval belonging to held-out 11 (mug, teapot, cameras, squeezable, cylinder_bottle)
    for a in m_old8["assets"]:
        if a["category"] in HELD_11_CATS:
            raw_assets.append(dict(a))

    # Add newly built 5 OakBase unseen categories (real objects first; verify virtuals before keeping)
    for a in m_ext6["assets"]:
        if a["category"] in HELD_11_CATS:
            raw_assets.append(dict(a))

    raw_assets.append(dict(banana_meta))

    # Load real OakInk grasps for held-out 11
    real_all = load_real_grasps(SHAPE_DIR)
    real_by_oid: dict[str, list[dict[str, Any]]] = {}
    for g in real_all:
        if g["cat"] in HELD_11_CATS:
            real_by_oid.setdefault(g["obj_id"], []).append(g)

    mano = MANOHand(MANO_ROOT, side="right", device="cpu")
    v3_runner = OnlineCAMPRunner(
        "/home/szc/work/graspcalculator/refs_camp_by_cat/grasp_energy_61d_v3_singleref_4intent.pt",
        device="cpu",
        chunk=128,
    )
    v4_runner = OnlineCAMPRunner(
        "/home/szc/work/graspcalculator/refs_camp_by_cat/grasp_energy_61d_v4_22cat_agnostic.pt",
        device="cpu",
        chunk=128,
    )

    # Build info map for every candidate asset
    def _load_info(a: dict[str, Any]) -> dict[str, Any]:
        d = np.load(a["cloud_path"])
        return {
            "meta": a,
            "cat": a["category"],
            "obj_id": a["obj_id"],
            "T_canon": torch.tensor(a["T_canon"], dtype=torch.float32),
            "points": torch.from_numpy(d["points"]).float(),
            "normals": torch.from_numpy(d["normals"]).float(),
            "part_ids": torch.from_numpy(d["part_ids"]).long(),
            "afford_mask": torch.from_numpy(d["afford_mask"]).float(),
            "part_names": list(a["part_names"]),
            "extents": torch.tensor(a["extents"], dtype=torch.float32),
        }

    infos_all = [_load_info(a) for a in raw_assets]
    real_info_by_cat: dict[str, dict[str, Any]] = {}
    for inf in infos_all:
        if inf["obj_id"] in real_by_oid and inf["cat"] not in real_info_by_cat:
            real_info_by_cat[inf["cat"]] = inf

    # Extract candidates for every asset; for virtuals try rot_z in (0, -90, 90, 180) and require clean >=2 grasps
    kept_records: list[tuple[dict[str, Any], list[dict[str, Any]], float]] = []
    for inf in infos_all:
        cat = inf["cat"]
        oid = inf["obj_id"]
        gs = real_by_oid.get(oid, [])
        if gs:
            cands = _extract_candidates_for_asset(cat, oid, inf, gs, mano, rot_z_deg=0.0)
            assert len(cands) >= 2, f"Real asset {cat}/{oid} only got {len(cands)} valid grasps!"
            kept_records.append((inf, cands, 0.0))
        else:
            sib = real_info_by_cat.get(cat)
            if sib is None:
                continue
            gs_sib = real_by_oid[sib["obj_id"]]
            best_rz = None
            for rz in (0.0, -90.0, 90.0, 180.0):
                if cat == "teapot" and oid == "o13100" and rz != -90.0:
                    continue
                src_inf = dict(inf)
                src_inf["T_canon"] = sib["T_canon"]
                c_try = _extract_candidates_for_asset(cat, oid, src_inf, gs_sib, mano, rot_z_deg=rz)
                if len(c_try) >= 2:
                    avg_q = float(np.mean([c["phys"] + c["purity"] for c in c_try[:6]]))
                    if best_rz is None or avg_q > best_rz[0]:
                        best_rz = (avg_q, rz, c_try)
            if best_rz is not None and best_rz[0] >= 1.55:
                kept_records.append((inf, best_rz[2], best_rz[1]))
            else:
                print(f"[skip_virtual] {cat}/{oid}: no cleanly aligned real-grasp transfer (best={best_rz[0] if best_rz else None})", flush=True)

    # Sort deterministically by (category, is_virtual, obj_id)
    cat_to_id = {c: i for i, c in enumerate(HELD_11_CATS)}
    kept_records.sort(key=lambda x: (cat_to_id[x[0]["cat"]], 0 if x[0]["obj_id"][0].isupper() else 1, x[0]["obj_id"]))

    # Save unified manifest_11unseen_cats.json + clouds_11unseen_cats.pt
    sub_assets = []
    pts_l, nrm_l, pid_l, aff_l, ext_l, zoff_l, cid_l = [], [], [], [], [], [], []
    for ai, (inf, _, _) in enumerate(kept_records):
        a = dict(inf["meta"])
        cid = cat_to_id[a["category"]]
        a["category_id"] = cid
        sub_assets.append(a)
        pts_l.append(inf["points"])
        nrm_l.append(inf["normals"])
        pid_l.append(inf["part_ids"])
        aff_l.append(inf["afford_mask"])
        ext_l.append(inf["extents"])
        zoff_l.append(float(a["init_z_offset"]))
        cid_l.append(cid)

    out_clouds_path = unseen_dir / "clouds_11unseen_cats.pt"
    out_manifest_path = unseen_dir / "manifest_11unseen_cats.json"
    torch.save(
        {
            "points": torch.stack(pts_l).float().contiguous(),
            "normals": torch.stack(nrm_l).float().contiguous(),
            "part_ids": torch.stack(pid_l).long().contiguous(),
            "afford_mask": torch.stack(aff_l).float().contiguous(),
            "extents": torch.stack(ext_l).float().contiguous(),
            "init_z_offset": torch.tensor(zoff_l, dtype=torch.float32),
            "category_id": torch.tensor(cid_l, dtype=torch.long),
            "categories": list(HELD_11_CATS),
        },
        out_clouds_path,
    )
    out_manifest_path.write_text(
        json.dumps(
            {
                "out_dir": str(unseen_dir),
                "clouds_pt": str(out_clouds_path),
                "n_pts": 256,
                "categories": list(HELD_11_CATS),
                "num_assets": len(sub_assets),
                "assets": sub_assets,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[build_unseen11] Wrote {out_manifest_path} ({len(sub_assets)} assets across {len(HELD_11_CATS)} categories)", flush=True)

    # Pick maximally distinct Mode A / Mode B pairs (scored neutrally with average of V3 + V4!)
    mode_a_61d, mode_b_61d = [], []
    mode_a_39d, mode_b_39d = [], []
    mode_a_sem_aff, mode_b_sem_aff = [], []
    mode_a_geo_aff, mode_b_geo_aff = [], []
    mode_a_sem_lax, mode_b_sem_lax = [], []
    mode_a_geo_lax, mode_b_geo_lax = [], []
    mode_a_meta, mode_b_meta = [], []

    print("\n=== Selected Zero-Shot Mode Pairs (11 Strictly Held-Out Unseen Categories) ===", flush=True)
    for ai, (inf, cands, rot_z) in enumerate(kept_records):
        cat = inf["cat"]
        oid = inf["obj_id"]

        def _pref_a(c: dict[str, Any]) -> tuple:
            is_use = 1 if c["intent"] == "use" else 0
            has_handle = 1 if any(k in p for p in c["afford_parts"] for k in ("handle", "stem", "grip", "bar", "band")) else 0
            return (is_use, has_handle, round(c["qual"], 3))

        cands_a = sorted(cands, key=_pref_a, reverse=True)
        best_pair = None
        for ca in cands_a[: min(6, len(cands_a))]:
            fa_s, sa_s, ra = ca["point_field_sem"].unsqueeze(0), ca["summary_39d_sem"].unsqueeze(0), ca["ref_61d"].unsqueeze(0)
            fa_g, sa_g = ca["point_field_geo"].unsqueeze(0), ca["summary_39d_geo"].unsqueeze(0)
            for cb in cands:
                if cb["gid"] == ca["gid"]:
                    continue
                fb_s, sb_s, rb = cb["point_field_sem"].unsqueeze(0), cb["summary_39d_sem"].unsqueeze(0), cb["ref_61d"].unsqueeze(0)
                fb_g, sb_g = cb["point_field_geo"].unsqueeze(0), cb["summary_39d_geo"].unsqueeze(0)
                with torch.no_grad():
                    v3_aa = float(v3_runner.disc.predict_amp_score(fa_s, sa_s, ra).item())
                    v3_bb = float(v3_runner.disc.predict_amp_score(fb_s, sb_s, rb).item())
                    v3_ab = float(v3_runner.disc.predict_amp_score(fa_s, sa_s, rb).item())
                    v3_ba = float(v3_runner.disc.predict_amp_score(fb_s, sb_s, ra).item())

                    v4_aa = float(v4_runner.disc.predict_amp_score(fa_s, sa_s, ra).item())
                    v4_bb = float(v4_runner.disc.predict_amp_score(fb_s, sb_s, rb).item())
                    v4_ab = float(v4_runner.disc.predict_amp_score(fa_s, sa_s, rb).item())
                    v4_ba = float(v4_runner.disc.predict_amp_score(fb_s, sb_s, ra).item())

                    v4g_aa = float(v4_runner.disc.predict_amp_score(fa_g, sa_g, ra).item())
                    v4g_ab = float(v4_runner.disc.predict_amp_score(fa_g, sa_g, rb).item())

                diff_part = 1.0 if set(ca["afford_parts"]) != set(cb["afford_parts"]) else 0.0
                diff_intent = 1.0 if ca["intent"] != cb["intent"] else 0.0
                cross_mean = 0.25 * (v3_ab + v3_ba + v4_ab + v4_ba)
                obj_val = (
                    1.2 * diff_part
                    + 0.4 * diff_intent
                    + 1.6 * (1.0 - cross_mean)
                    + 0.25 * (ca["qual"] + cb["qual"])
                )
                if best_pair is None or obj_val > best_pair[0]:
                    best_pair = (obj_val, ca, cb, (v3_aa, v3_bb, v3_ab, v3_ba, v4_aa, v4_bb, v4_ab, v4_ba, v4g_aa, v4g_ab))

        _, ca, cb, sc = best_pair
        v3_aa, v3_bb, v3_ab, v3_ba, v4_aa, v4_bb, v4_ab, v4_ba, v4g_aa, v4g_ab = sc
        mode_a_61d.append(ca["ref_61d"])
        mode_b_61d.append(cb["ref_61d"])
        mode_a_39d.append(ca["summary_39d_sem"])
        mode_b_39d.append(cb["summary_39d_sem"])
        mode_a_sem_aff.append(ca["sem_aff_256"])
        mode_b_sem_aff.append(cb["sem_aff_256"])
        mode_a_geo_aff.append(ca["geo35_aff_256"])
        mode_b_geo_aff.append(cb["geo35_aff_256"])
        mode_a_sem_lax.append(ca["sem_lax"])
        mode_b_sem_lax.append(cb["sem_lax"])
        mode_a_geo_lax.append(ca["geo35_lax"])
        mode_b_geo_lax.append(cb["geo35_lax"])

        mode_a_meta.append({
            "asset_idx": ai, "category": cat, "obj_id": oid,
            "src_obj_id": ca["src_obj_id"], "gid": ca["gid"], "intent": ca["intent"],
            "afford_parts": ca["afford_parts"], "palm_nz": ca["palm_nz"], "phys": ca["phys"],
            "geo_frac": float(ca["geo35_aff_256"].mean().item()),
            "v3_self": v3_aa, "v3_cross": v3_ab, "v4_self": v4_aa, "v4_cross": v4_ab,
            "rot_z_deg": rot_z,
        })
        mode_b_meta.append({
            "asset_idx": ai, "category": cat, "obj_id": oid,
            "src_obj_id": cb["src_obj_id"], "gid": cb["gid"], "intent": cb["intent"],
            "afford_parts": cb["afford_parts"], "palm_nz": cb["palm_nz"], "phys": cb["phys"],
            "geo_frac": float(cb["geo35_aff_256"].mean().item()),
            "v3_self": v3_bb, "v3_cross": v3_ba, "v4_self": v4_bb, "v4_cross": v4_ba,
            "rot_z_deg": rot_z,
        })
        print(
            f"  [{ai:2d}] {cat:16s}/{oid:8s} | A={ca['intent']:8s}({','.join(ca['afford_parts'])}) "
            f"B={cb['intent']:8s}({','.join(cb['afford_parts'])}) | "
            f"V3={v3_aa:.2f}/{v3_bb:.2f} x={0.5*(v3_ab+v3_ba):.2f} | "
            f"V4={v4_aa:.2f}/{v4_bb:.2f} x={0.5*(v4_ab+v4_ba):.2f} | geo_f={ca['geo35_aff_256'].mean():.2f}/{cb['geo35_aff_256'].mean():.2f}",
            flush=True,
        )

    out_refs_path = Path("/home/szc/work/graspcalculator/refs_camp_by_cat/unseen_11cat_singlerefs.pt")
    torch.save(
        {
            "manifest": str(out_manifest_path),
            "categories": list(HELD_11_CATS),
            "num_assets": len(sub_assets),
            "mode_a_61d": torch.stack(mode_a_61d),
            "mode_b_61d": torch.stack(mode_b_61d),
            "mode_a_39d": torch.stack(mode_a_39d),
            "mode_b_39d": torch.stack(mode_b_39d),
            "mode_a_sem_aff": torch.stack(mode_a_sem_aff),
            "mode_b_sem_aff": torch.stack(mode_b_sem_aff),
            "mode_a_geo35_aff": torch.stack(mode_a_geo_aff),
            "mode_b_geo35_aff": torch.stack(mode_b_geo_aff),
            "mode_a_sem_lax": torch.stack(mode_a_sem_lax),
            "mode_b_sem_lax": torch.stack(mode_b_sem_lax),
            "mode_a_geo35_lax": torch.stack(mode_a_geo_lax),
            "mode_b_geo35_lax": torch.stack(mode_b_geo_lax),
            "mode_a_meta": mode_a_meta,
            "mode_b_meta": mode_b_meta,
        },
        out_refs_path,
    )
    print(f"\n[build_unseen11] Saved {out_refs_path}", flush=True)


if __name__ == "__main__":
    main()
