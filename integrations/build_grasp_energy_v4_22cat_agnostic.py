#!/usr/bin/env python3
"""Build Energy V4 (22-Cat Intent-Agnostic, Dual-Track Mask, Zero-Virtual-Leakage) L0-L5 ladders
AND the per-asset 22-cat RL dual-mask real single-frame pool!

Design invariants (locked in via /grill-me):
  - Train 22 diverse OakInk categories:
      flashlight, fryingpan, hammer, knife, pincer, power_drill, screwdriver, toothbrush,
      trigger_sprayer, wrench, apple, bottle, bowl, cup, donut, gamecontroller,
      lotion_pump, mouse, pen, phone, scissors, stapler
  - Strictly Held-Out 11 Zero-Shot Categories (ZERO overlap!):
      mug, teapot, cameras, squeezable, cylinder_bottle, wineglass,
      eyeglasses, headphones, binoculars, lightbulb, banana
  - Strictly ZERO virtual objects in Energy V4 ladder training (all virtuals held out!).
  - Completely INTENT-AGNOSTIC: all real grasps across all 4 intents pooled uniformly;
    no intent buckets, no intent labels.
  - 50% / 50% Dual-Track `aff_mask`:
      * Even ladders (50%): pure-geometry contact-proximity patch directly around the
        reference hand's palmar points with randomized radius r ~ U(2.5, 5.0) cm!
      * Odd ladders (50%): OakBase semantic part mask (or full body on single-part objects).
  - Also builds `rl_22cat_agnostic_pool.pt` mapping every asset in `manifest_22cat.json`
    to ALL tabletop-reachable real single-frame grasps of its category with BOTH
    `mask_geo_256` (3.5cm contact patch + multi-radius jitter at runtime) and `mask_sem_256`!
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import trimesh

sys.path.insert(0, "/home/szc/work/graspcalculator")

from graspcalc.hands import HandState, MANOHand, mirror
from graspcalc.oakink import load_mesh, load_real_grasps, stack
from graspcalc.paths import MANO_ROOT, OAKBASE_DIR, SHAPE_DIR
from graspcalc.object_centric_amp import (
    GEOM_SUM_DIM,
    POINT_FIELD_DIM_UNIV,
    REF_GEOM_DIM,
    extract_object_centric_interaction,
    extract_surface_normal_signature,
    paired_grasp_manifold_distance,
)
from integrations.build_camp_expert_bank import (
    CYL_ROLL_CATS,
    RX180_TABLETOP_CATS,
    _load_fallback_canonical_asset,
    _permute_finger_roles,
    _rot_axis_deg,
    _transform_hand,
)
from integrations.extract_singleref_4intent_real import (
    _contact_pivot,
    _infer_contacted_parts,
    _random_small_rot,
    _scale_hand_around_pivot,
    _stretch_obj_around_pivot,
)

TRAIN_22_CATS = sorted([
    "flashlight", "fryingpan", "hammer", "knife", "pincer",
    "power_drill", "screwdriver", "toothbrush", "trigger_sprayer", "wrench",
    "apple", "bottle", "bowl", "cup", "donut",
    "gamecontroller", "lotion_pump", "mouse", "pen", "phone",
    "scissors", "stapler",
])

HELD_OUT_11_CATS = {
    "mug", "teapot", "cameras", "squeezable", "cylinder_bottle",
    "wineglass", "eyeglasses", "headphones", "binoculars", "lightbulb", "banana",
}
assert not (set(TRAIN_22_CATS) & HELD_OUT_11_CATS)

CYL_ROLL_22 = set(CYL_ROLL_CATS) | {"bottle", "cup", "lotion_pump", "pen", "apple", "donut"}
RX180_22 = set(RX180_TABLETOP_CATS) | {"bottle", "bowl", "cup", "lotion_pump", "pen", "scissors", "apple", "donut", "mouse", "phone", "stapler", "gamecontroller"}
SINGLE_PART_CATS = {"apple", "cup", "donut", "phone", "stapler"}


def _rand_rot_mat(angle_deg: float, rng: np.random.Generator) -> torch.Tensor:
    axis = rng.normal(size=3).astype(np.float64)
    axis /= max(float(np.linalg.norm(axis)), 1e-8)
    rad = float(angle_deg) * np.pi / 180.0
    c, s = np.cos(rad), np.sin(rad)
    x, y, z = axis
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)
    R = np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * (K @ K)
    return torch.from_numpy(R.astype(np.float32))


def _rand_unit_vec(rng: np.random.Generator) -> torch.Tensor:
    v = rng.normal(size=3).astype(np.float64)
    v /= max(float(np.linalg.norm(v)), 1e-8)
    return torch.from_numpy(v.astype(np.float32))


def _load_single_part_fallback(cat: str, oid: str, n_pts: int = 256) -> dict[str, Any] | None:
    try:
        mesh, _ = load_mesh(SHAPE_DIR, oid, strip=True)
    except Exception:
        return None
    pts_v = np.asarray(mesh.vertices, dtype=np.float64)
    centered = pts_v - pts_v.mean(axis=0)
    eigvals, eigvecs = np.linalg.eigh(np.cov(centered.T))
    R = eigvecs[:, np.argsort(eigvals)[::-1]].T.copy()
    if np.linalg.det(R) < 0:
        R[2] = -R[2]
    rot_v = pts_v @ R.T
    t = -0.5 * (rot_v.min(axis=0) + rot_v.max(axis=0))
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    mesh_c = mesh.copy()
    mesh_c.apply_transform(T)
    s_pts, fid = trimesh.sample.sample_surface_even(mesh_c, n_pts, seed=0)
    if len(s_pts) < n_pts:
        ex_p, ex_f = trimesh.sample.sample_surface(mesh_c, n_pts - len(s_pts), seed=0)
        s_pts = np.concatenate([s_pts, ex_p], axis=0)
        fid = np.concatenate([fid, ex_f], axis=0)
    return {
        "category": cat,
        "T_canon": torch.from_numpy(T.astype(np.float32)),
        "points": torch.from_numpy(s_pts[:n_pts].astype(np.float32)),
        "normals": torch.from_numpy(np.asarray(mesh_c.face_normals[fid[:n_pts]], dtype=np.float32)),
        "part_ids": torch.zeros(n_pts, dtype=torch.long),
        "part_names": ["body"],
        "extents": torch.from_numpy(mesh_c.extents.astype(np.float32)),
    }


def _compute_geo_contact_mask(hand: HandState, pts: torch.Tensor, radius: float) -> torch.Tensor:
    """Binary pure-geometry contact patch around hand's palmar points within `radius` meters."""
    h_pts = hand.points[0]
    if hand.palmar_mask is not None and hand.palmar_mask.any():
        h_pts = h_pts[hand.palmar_mask]
    d = torch.cdist(pts, h_pts).min(dim=-1).values  # (M,)
    m = (d <= radius).float()
    min_pts = max(8, int(round(0.10 * pts.shape[0])))
    if m.sum().item() < min_pts:
        k_idx = torch.topk(d, k=min_pts, largest=False).indices
        m = torch.zeros_like(d)
        m[k_idx] = 1.0
    return m


def _compute_directed_axis(pts: torch.Tensor, aff_mask: torch.Tensor, fallback_axis: torch.Tensor | None = None) -> torch.Tensor:
    m = aff_mask > 0.5
    nm = ~m
    if m.sum().item() > 2 and nm.sum().item() > 2:
        v = pts[nm].mean(dim=0) - pts[m].mean(dim=0)
        vn = torch.norm(v)
        if vn > 1e-4:
            return (v / vn).float()
    if fallback_axis is not None and torch.norm(fallback_axis) > 1e-4:
        return (fallback_axis / torch.norm(fallback_axis)).float()
    return torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest_22cat", default="/home/szc/data/simtoolreal_oakink_assets_22cat/manifest_22cat.json")
    ap.add_argument("--out_ladders", default="/home/szc/work/graspcalculator/refs_camp_by_cat/grasp_energy_v4_22cat_agnostic_ladders.pt")
    ap.add_argument("--out_rl_pool", default="/home/szc/work/graspcalculator/refs_camp_by_cat/rl_22cat_agnostic_pool.pt")
    ap.add_argument("--ladders_per_grasp", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    cpu = torch.device("cpu")

    manifest = json.loads(Path(args.manifest_22cat).read_text())
    clouds = torch.load(manifest["clouds_pt"], map_location="cpu", weights_only=False)
    assert list(manifest["categories"]) == TRAIN_22_CATS

    # 1. Load canonical real assets from manifest_22cat (plus any extra real OakInk assets from disk)
    asset_db: dict[str, dict[str, Any]] = {}
    for i, a in enumerate(manifest["assets"]):
        oid = a["obj_id"]
        if oid[0].islower():  # strictly skip virtual objects for Energy V4 discriminator data!
            continue
        asset_db[oid] = {
            "category": a["category"],
            "T_canon": torch.tensor(a["T_canon"], dtype=torch.float32),
            "points": clouds["points"][i].float(),
            "normals": clouds["normals"][i].float(),
            "part_ids": clouds["part_ids"][i].long(),
            "part_names": list(a["part_names"]),
            "extents": clouds["extents"][i].float(),
        }

    # Also load prebuilt real assets from seen_dir / unseen_dir manifests if available
    for extra_m_path in (
        Path("/home/szc/data/simtoolreal_oakink_assets/manifest.json"),
        Path("/home/szc/data/simtoolreal_oakink_unseen_assets/manifest.json"),
    ):
        if not extra_m_path.is_file():
            continue
        em = json.loads(extra_m_path.read_text())
        ec = torch.load(em["clouds_pt"], map_location="cpu", weights_only=False)
        for i, a in enumerate(em["assets"]):
            if a["category"] not in TRAIN_22_CATS:
                continue
            oid = a["obj_id"]
            if oid[0].islower() or oid in asset_db:
                continue
            asset_db[oid] = {
                "category": a["category"],
                "T_canon": torch.tensor(a["T_canon"], dtype=torch.float32),
                "points": ec["points"][i].float(),
                "normals": ec["normals"][i].float(),
                "part_ids": ec["part_ids"][i].long(),
                "part_names": list(a["part_names"]),
                "extents": ec["extents"][i].float(),
            }

    # Load ALL real OakInk grasps across the 22 training categories (ZERO virtuals, ZERO held-out 11 cats!)
    real_all = load_real_grasps(SHAPE_DIR)
    real_22 = [g for g in real_all if g["cat"] in TRAIN_22_CATS]
    print(f"[v4_build] Found {len(real_22)} REAL OakInk grasps across 22 training categories.", flush=True)

    # Fallback canonical loader for real objects not already in manifests
    missing_oids = sorted({(g["cat"], g["obj_id"]) for g in real_22 if g["obj_id"] not in asset_db})
    for cat, oid in missing_oids:
        fb = None
        if cat not in SINGLE_PART_CATS:
            fb = _load_fallback_canonical_asset(cat, oid, ["handle", "grip", "drill_grip", "bottle_body", "body"])
        if fb is None:
            fb = _load_single_part_fallback(cat, oid)
        if fb is not None:
            fb["category"] = cat
            asset_db[oid] = fb
    print(f"[v4_build] Canonical REAL assets ready: {len(asset_db)} objects across 22 cats.", flush=True)

    mano = MANOHand(MANO_ROOT, side="right", device="cpu")
    idx128 = torch.linspace(0, 255, 128).long()

    def _build_sem_mask(ainfo: dict[str, Any], aff_parts: list[str]) -> torch.Tensor:
        pnames = ainfo["part_names"]
        hit_pis = [pi for pi, pn in enumerate(pnames) if pn in aff_parts]
        if not hit_pis:
            return torch.ones_like(ainfo["part_ids"], dtype=torch.float32)
        pids = ainfo["part_ids"]
        am = torch.zeros_like(pids, dtype=torch.float32)
        for pi in hit_pis:
            am = torch.where(pids == pi, torch.ones_like(am), am)
        return am if am.sum().item() >= 4 else torch.ones_like(pids, dtype=torch.float32)

    def _extract_left_hand_and_obj(
        g_item: dict[str, Any],
        ainfo: dict[str, Any],
        *,
        pose_override: np.ndarray | None = None,
        shape_override: np.ndarray | None = None,
        rx180_flip: bool = False,
        roll_x_deg: float = 0.0,
    ):
        cat = g_item["cat"]
        sym_ax = 1 if cat == "fryingpan" else 2
        mv = torch.ones(3, dtype=torch.float32)
        mv[sym_ax] = -1.0
        T_c = ainfo["T_canon"]
        R_c, t_c = T_c[:3, :3], T_c[:3, 3]

        pose_t = torch.from_numpy(g_item["pose"] if pose_override is None else pose_override).unsqueeze(0).float()
        shape_t = torch.from_numpy(g_item["shape"] if shape_override is None else shape_override).unsqueeze(0).float()
        tsl_t = torch.from_numpy(g_item["tsl"]).unsqueeze(0).float()

        with torch.no_grad():
            s_r = mano(pose_t, shape_t, tsl_t)
            s_c = _transform_hand(s_r, R_c, t_c)
            s_l = mirror(s_c, axis=sym_ax)
            op_full = ainfo["points"] * mv
            on_full = ainfo["normals"] * mv
            op = op_full[idx128].unsqueeze(0)
            on = on_full[idx128].unsqueeze(0)
            ex = ainfo["extents"].unsqueeze(0)

            tot_roll = (180.0 if rx180_flip else 0.0) + roll_x_deg
            if abs(tot_roll) > 1e-3:
                Rr = _rot_axis_deg("x", tot_roll, cpu)
                s_l = _transform_hand(s_l, Rr)
                op_full = op_full @ Rr.T
                on_full = on_full @ Rr.T
                op = op @ Rr.T
                on = on @ Rr.T
        return s_l, op, on, op_full, on_full, ex

    # =========================================================================
    # Pass 1: Extract ALL valid clean REAL single-frame grasps across 22 cats
    # =========================================================================
    records: list[dict[str, Any]] = []
    skipped = 0
    for g in real_22:
        cat = g["cat"]
        oid = g["obj_id"]
        if oid not in asset_db:
            skipped += 1
            continue
        ainfo = asset_db[oid]
        T_c = ainfo["T_canon"]
        with torch.no_grad():
            s_r0 = mano(stack("pose", [g]), stack("shape", [g]), stack("tsl", [g]))
            s_c0 = _transform_hand(s_r0, T_c[:3, :3], T_c[:3, 3])
            aff_parts = _infer_contacted_parts(s_c0, ainfo["points"], ainfo["part_ids"], ainfo["part_names"])
        sem_full = _build_sem_mask(ainfo, aff_parts)

        s_l0, op0, on0, op_full0, on_full0, ex0 = _extract_left_hand_and_obj(g, ainfo, rx180_flip=False)
        af_sem0 = sem_full[idx128].unsqueeze(0)
        with torch.no_grad():
            out0 = extract_object_centric_interaction(
                s_l0, -1.0, op0, on0, af_sem0, ex0, intent_code=None, include_normals=True
            )
        rx180 = False
        if cat in RX180_22 and float(out0["summary_39d"][0, 32].item()) > 0.0:
            s_l1, op1, on1, op_full1, on_full1, ex1 = _extract_left_hand_and_obj(g, ainfo, rx180_flip=True)
            with torch.no_grad():
                out1 = extract_object_centric_interaction(
                    s_l1, -1.0, op1, on1, af_sem0, ex1, intent_code=None, include_normals=True
                )
            if float(out1["phys_valid"][0].item()) >= 0.25:
                s_l0, op0, on0, op_full0, on_full0, ex0, out0 = s_l1, op1, on1, op_full1, on_full1, ex1, out1
                rx180 = True

        phys0 = float(out0["phys_valid"][0].item())
        if phys0 < 0.25:
            skipped += 1
            continue

        # Also extract geo-mask version at default r=3.5cm
        geo_full_35 = _compute_geo_contact_mask(s_l0, op_full0, radius=0.035)
        af_geo0 = geo_full_35[idx128].unsqueeze(0)
        with torch.no_grad():
            out_geo0 = extract_object_centric_interaction(
                s_l0, -1.0, op0, on0, af_geo0, ex0, intent_code=None, include_normals=True
            )

        pf0_sem = out0["point_field"][0]
        cs0_sem = out0["summary_39d"][0]
        pf0_geo = out_geo0["point_field"][0]
        cs0_geo = out_geo0["summary_39d"][0]
        surf0 = extract_surface_normal_signature(pf0_sem.unsqueeze(0))[0]
        r61_0 = torch.cat([cs0_sem[:GEOM_SUM_DIM], surf0], dim=-1)  # identical for sem & geo!
        piv0 = _contact_pivot(op0, pf0_sem)

        # Normalized palmar points for transferring geo contact patch to same-cat shape variants
        h_palmar = s_l0.points[0][s_l0.palmar_mask] if (s_l0.palmar_mask is not None and s_l0.palmar_mask.any()) else s_l0.points[0]
        palmar_norm = h_palmar / ex0[0].clamp(min=0.02)

        records.append({
            "g": g,
            "cat": cat,
            "cat_id": TRAIN_22_CATS.index(cat),
            "obj_id": oid,
            "gid": g["gid"],
            "intent": g["intent"],
            "aff_parts": aff_parts,
            "ainfo": ainfo,
            "sem_full": sem_full,
            "geo_full_35": geo_full_35,
            "rx180": rx180,
            "s_l0": s_l0,
            "op0": op0,
            "on0": on0,
            "op_full0": op_full0,
            "ex0": ex0,
            "af_sem0": af_sem0,
            "af_geo0": af_geo0,
            "pf0_sem": pf0_sem,
            "cs0_sem": cs0_sem,
            "pf0_geo": pf0_geo,
            "cs0_geo": cs0_geo,
            "surf0": surf0,
            "ref61": r61_0,
            "piv0": piv0,
            "palm_nz": float(cs0_sem[32].item()),
            "phys0": phys0,
            "palmar_norm": palmar_norm,
        })

    n_rec = len(records)
    cc = collections.Counter(r["cat"] for r in records)
    print(f"[v4_build] Extracted {n_rec} REAL single-frame grasps (skipped={skipped}) in {time.time()-t0:.1f}s:", flush=True)
    for c in TRAIN_22_CATS:
        n_t = sum(1 for r in records if r["cat"] == c and r["palm_nz"] <= 0.25)
        print(f"  {c:16s}: real={cc[c]:3d} (tabletop_nz<=0.25: {n_t:3d})", flush=True)

    # Precompute pairwise 61D manifold distances (pure geometry, NO intent labels!)
    cs_all = torch.stack([r["cs0_sem"] for r in records], dim=0)
    sf_all = torch.stack([r["surf0"] for r in records], dim=0)
    d_mat = torch.zeros(n_rec, n_rec, dtype=torch.float32)
    for i in range(n_rec):
        d_mat[i] = paired_grasp_manifold_distance(
            cs_all, sf_all, cs_all[i:i+1].expand(n_rec, -1), sf_all[i:i+1].expand(n_rec, -1)
        )

    # Object-level held-out validation split per category (or grasp-level when category has <3 real objs)
    val_oids_by_cat: dict[str, set[str]] = {}
    for cat in TRAIN_22_CATS:
        cat_oids = list(dict.fromkeys(r["obj_id"] for r in records if r["cat"] == cat))
        if len(cat_oids) >= 3:
            n_val = max(1, int(round(0.18 * len(cat_oids))))
            val_oids_by_cat[cat] = set(cat_oids[-n_val:])
        else:
            val_oids_by_cat[cat] = set()

    # =========================================================================
    # Pass 2: Build Dual-Track-Mask 3-Track L0..L5 Ladders for Energy V4
    # =========================================================================
    lpb = int(args.ladders_per_grasp)  # default 6 -> ~3,600 ladders across 22 cats!
    DIGIT_PERMS = ([4, 3, 2, 1, 0], [2, 3, 4, 0, 1], [0, 4, 3, 2, 1])

    l_fields: list[torch.Tensor] = []
    l_sums: list[torch.Tensor] = []
    l_refs: list[torch.Tensor] = []
    l_cat_ids: list[int] = []
    l_src_ids: list[int] = []
    l_is_val: list[bool] = []
    l_track: list[int] = []
    l_mask_type: list[int] = []  # 0=geo_contact_patch, 1=semantic_part_mask

    print(f"[v4_build] Generating {n_rec * lpb} dual-mask 3-track L0-L5 ladders ({lpb}/real grasp)...", flush=True)
    for ri, rec in enumerate(records):
        g = rec["g"]
        cat = rec["cat"]
        cat_id = rec["cat_id"]
        ainfo = rec["ainfo"]
        rx180 = rec["rx180"]
        op0, on0, op_full0, ex0 = rec["op0"], rec["on0"], rec["op_full0"], rec["ex0"]
        ref61, piv0 = rec["ref61"], rec["piv0"]

        is_val = (rec["obj_id"] in val_oids_by_cat[cat]) if val_oids_by_cat[cat] else (ri % 6 == 5)

        # Intent-agnostic tight REAL-only peer pools (pure geometry d < 0.62, zero intent filtering!)
        peers_diff_obj = [
            j for j in range(n_rec)
            if j != ri and records[j]["cat_id"] == cat_id
            and records[j]["obj_id"] != rec["obj_id"]
            and d_mat[ri, j].item() < 0.62
        ]
        peers_same_cat = [
            j for j in range(n_rec)
            if j != ri and records[j]["cat_id"] == cat_id
            and d_mat[ri, j].item() < 0.56
        ]

        # Real L5 distant-pose hard negatives (pure geometry d >= 0.82 / 0.95, zero intent labels!)
        same_cat_dist = [
            j for j in range(n_rec)
            if j != ri and records[j]["cat_id"] == cat_id and d_mat[ri, j].item() >= 0.82
        ]
        cross_cat_dist = [
            j for j in range(n_rec)
            if records[j]["cat_id"] != cat_id and d_mat[ri, j].item() >= 0.95
        ]

        for li in range(lpb):
            # 50% pure-geometry contact patch (r ~ U(2.5, 5.0) cm), 50% semantic part mask
            use_geo = (li % 2 == 0)
            if use_geo:
                rad = float(rng.uniform(0.025, 0.050))
                af_active = _compute_geo_contact_mask(rec["s_l0"], op0[0], radius=rad).unsqueeze(0)
                with torch.no_grad():
                    o0 = extract_object_centric_interaction(
                        rec["s_l0"], -1.0, op0, on0, af_active, ex0, intent_code=None, include_normals=True
                    )
                pf0, cs0 = o0["point_field"][0], o0["summary_39d"][0]
            else:
                af_active = rec["af_sem0"]
                pf0, cs0 = rec["pf0_sem"], rec["cs0_sem"]

            aff_b = af_active[0] > 0.5
            non_aff_b = ~aff_b
            aff_c = op0[0, aff_b].mean(dim=0) if aff_b.any() else piv0
            if non_aff_b.sum().item() >= 4:
                non_aff_c = op0[0, non_aff_b].mean(dim=0)
            else:
                non_aff_c = aff_c + _rand_unit_vec(rng) * 0.08

            # Track assignment across 6 ladders/grasp:
            #   li in (0, 1): Track 0 (33% rigid self-ref) -> 1 geo + 1 sem
            #   li in (2, 3): Track 1 (33% 3D phys self-ref) -> 1 geo + 1 sem
            #   li in (4, 5): Track 2 (33% tight real peer if avail else Track 1) -> 1 geo + 1 sem
            pert_mode = li % 4
            if li in (0, 1):
                track = 0
                ref_cond = ref61
            elif li in (2, 3):
                track = 1
                ref_cond = ref61
            else:
                pool_p = peers_diff_obj if peers_diff_obj else peers_same_cat
                if pool_p:
                    track = 2
                    d_p = np.array([float(d_mat[ri, j].item()) for j in pool_p], dtype=np.float64)
                    w_p = np.exp(-3.0 * d_p)
                    w_p /= w_p.sum()
                    p_idx = int(rng.choice(pool_p, p=w_p))
                    ref_cond = records[p_idx]["ref61"]
                else:
                    track = 1
                    ref_cond = ref61

            def _pert_rigid(trans_vec=None, rot_mat=None, open_alpha: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
                if abs(open_alpha) > 1e-4:
                    p_mod = g["pose"].copy()
                    p_mod[3:48] = p_mod[3:48] * float(1.0 - open_alpha)
                    s_l, _, _, _, _, _ = _extract_left_hand_and_obj(g, ainfo, pose_override=p_mod, rx180_flip=rx180)
                else:
                    s_l = rec["s_l0"]
                if rot_mat is not None or trans_vec is not None:
                    Rm = torch.eye(3) if rot_mat is None else rot_mat
                    s_l = _transform_hand(s_l, Rm, t=trans_vec, pivot=piv0)
                with torch.no_grad():
                    out = extract_object_centric_interaction(
                        hand=s_l, sign=-1.0, obj_canon_pts=op0, obj_canon_nrm=on0,
                        aff_mask=af_active, obj_extents=ex0, intent_code=None, include_normals=True,
                    )
                return out["point_field"][0], out["summary_39d"][0]

            def _sample_phys_l1() -> tuple[torch.Tensor, torch.Tensor]:
                best_pair = None
                best_phys = -1.0
                for attempt in range(4):
                    s_mult = 1.0 if attempt < 2 else 0.6
                    shape_aug = g["shape"] + rng.normal(0.0, 2.0 * s_mult, size=g["shape"].shape).astype(np.float32)
                    pose_aug = g["pose"].copy()
                    pose_aug[3:] = pose_aug[3:] + rng.normal(0.0, 0.09 * s_mult, size=pose_aug[3:].shape).astype(np.float32)
                    roll_aug = float(rng.uniform(-22.0 * s_mult, 22.0 * s_mult)) if cat in CYL_ROLL_22 else 0.0
                    s_la, op_a, on_a, _, _, ex_a = _extract_left_hand_and_obj(
                        g, ainfo, pose_override=pose_aug, shape_override=shape_aug,
                        rx180_flip=rx180, roll_x_deg=roll_aug,
                    )
                    h_scale = float(rng.uniform(1.0 - 0.10 * s_mult, 1.0 + 0.15 * s_mult))
                    s_la = _scale_hand_around_pivot(s_la, h_scale, piv0)
                    R_sm = _random_small_rot(9.0 * s_mult, rng)
                    t_sm = torch.from_numpy(rng.uniform(-0.007 * s_mult, 0.007 * s_mult, size=3).astype(np.float32))
                    s_la = _transform_hand(s_la, R_sm, t_sm, pivot=piv0)
                    obj_scales = torch.from_numpy(
                        rng.uniform(1.0 - 0.16 * s_mult, 1.0 + 0.18 * s_mult, size=3).astype(np.float32)
                    )
                    op_s, on_s, ex_s = _stretch_obj_around_pivot(op_a, on_a, ex_a, obj_scales, piv0)
                    with torch.no_grad():
                        out_p = extract_object_centric_interaction(
                            hand=s_la, sign=-1.0, obj_canon_pts=op_s, obj_canon_nrm=on_s,
                            aff_mask=af_active, obj_extents=ex_s, intent_code=None, include_normals=True,
                        )
                    ph = float(out_p["phys_valid"][0].item())
                    if ph > best_phys:
                        best_phys = ph
                        best_pair = (out_p["point_field"][0], out_p["summary_39d"][0])
                    if ph >= 0.30:
                        return best_pair
                return best_pair  # type: ignore[return-value]

            # L1
            if track in (0, 2):
                t1 = _rand_unit_vec(rng) * float(rng.uniform(0.002, 0.006))
                R1 = _rand_rot_mat(float(rng.uniform(2.0, 6.0)), rng)
                o1 = float(rng.uniform(-0.05, 0.05))
                pf_1, cs_1 = _pert_rigid(trans_vec=t1, rot_mat=R1, open_alpha=o1)
                l2_t_lo, l2_t_hi, l2_r_lo, l2_r_hi = 0.012, 0.028, 12.0, 28.0
            else:
                pf_1, cs_1 = _sample_phys_l1()
                l2_t_lo, l2_t_hi, l2_r_lo, l2_r_hi = 0.016, 0.032, 16.0, 32.0

            # L2..L4: 4-way progressive 3D funnel
            if pert_mode == 0:
                pf_2, cs_2 = _pert_rigid(_rand_unit_vec(rng) * float(rng.uniform(l2_t_lo, l2_t_hi)), _rand_rot_mat(float(rng.uniform(l2_r_lo, l2_r_hi)), rng), float(rng.uniform(0.10, 0.25)))
                pf_3, cs_3 = _pert_rigid(_rand_unit_vec(rng) * float(rng.uniform(0.034, 0.062)), _rand_rot_mat(float(rng.uniform(34.0, 62.0)), rng), float(rng.uniform(0.25, 0.50)))
                pf_4, cs_4 = _pert_rigid(_rand_unit_vec(rng) * float(rng.uniform(0.070, 0.125)), _rand_rot_mat(float(rng.uniform(70.0, 122.0)), rng), float(rng.uniform(0.50, 0.85)))
            elif pert_mode == 1:
                d_dir = _rand_unit_vec(rng)
                pf_2, cs_2 = _pert_rigid(d_dir * float(rng.uniform(l2_t_lo, l2_t_hi)), None, float(rng.uniform(0.08, 0.20)))
                pf_3, cs_3 = _pert_rigid(d_dir * float(rng.uniform(0.034, 0.062)), None, float(rng.uniform(0.20, 0.42)))
                pf_4, cs_4 = _pert_rigid(d_dir * float(rng.uniform(0.070, 0.125)), None, float(rng.uniform(0.42, 0.72)))
            elif pert_mode == 2:
                pf_2, cs_2 = _pert_rigid(None, _rand_rot_mat(float(rng.uniform(l2_r_lo + 2.0, l2_r_hi + 2.0)), rng))
                pf_3, cs_3 = _pert_rigid(None, _rand_rot_mat(float(rng.uniform(36.0, 66.0)), rng))
                pf_4, cs_4 = _pert_rigid(None, _rand_rot_mat(float(rng.uniform(74.0, 125.0)), rng))
            else:
                d_dir = _rand_unit_vec(rng)
                pf_2, cs_2 = _pert_rigid(d_dir * float(rng.uniform(l2_t_lo, l2_t_hi)), _rand_rot_mat(float(rng.uniform(0.0, 5.0)), rng))
                pf_3, cs_3 = _pert_rigid(d_dir * float(rng.uniform(0.034, 0.062)), _rand_rot_mat(float(rng.uniform(0.0, 8.0)), rng))
                pf_4, cs_4 = _pert_rigid(d_dir * float(rng.uniform(0.070, 0.125)), _rand_rot_mat(float(rng.uniform(0.0, 12.0)), rng))

            # L5: 5 realistic hard negative types
            if li == 0:
                shift_wp = (non_aff_c - aff_c) + _rand_unit_vec(rng) * float(rng.uniform(0.0, 0.015))
                if shift_wp.norm().item() < 0.045:
                    shift_wp = _rand_unit_vec(rng) * float(rng.uniform(0.075, 0.105))
                pf_5, cs_5 = _pert_rigid(shift_wp, _rand_rot_mat(float(rng.uniform(0.0, 50.0)), rng))
            elif li in (1, 4):
                pf_5, cs_5 = _pert_rigid(_rand_unit_vec(rng) * float(rng.uniform(0.0, 0.015)), _rand_rot_mat(float(rng.uniform(140.0, 180.0)), rng))
            elif li == 2:
                dp = DIGIT_PERMS[int(rng.integers(0, len(DIGIT_PERMS)))]
                pf_p, cs_p = _permute_finger_roles(pf0.unsqueeze(0), cs0.unsqueeze(0), dp)
                pf_5, cs_5 = pf_p[0], cs_p[0]
            elif li == 3:
                pool = same_cat_dist if same_cat_dist else cross_cat_dist
                if pool:
                    pick_j = pool[int(rng.integers(0, len(pool)))]
                    pf_5 = records[pick_j]["pf0_geo"] if use_geo else records[pick_j]["pf0_sem"]
                    cs_5 = records[pick_j]["cs0_geo"] if use_geo else records[pick_j]["cs0_sem"]
                else:
                    pf_5, cs_5 = _pert_rigid((non_aff_c - aff_c) * 0.8, _rand_rot_mat(float(rng.uniform(150.0, 180.0)), rng))
            else:
                pf_5, cs_5 = _pert_rigid(_rand_unit_vec(rng) * float(rng.uniform(0.0, 0.018)), _rand_rot_mat(float(rng.uniform(85.0, 135.0)), rng))

            l_fields.append(torch.stack([pf0, pf_1, pf_2, pf_3, pf_4, pf_5], dim=0).half())
            l_sums.append(torch.stack([cs0, cs_1, cs_2, cs_3, cs_4, cs_5], dim=0))
            l_refs.append(ref_cond)
            l_cat_ids.append(cat_id)
            l_src_ids.append(ri)
            l_is_val.append(is_val)
            l_track.append(track)
            l_mask_type.append(0 if use_geo else 1)

        if (ri + 1) % 100 == 0 or (ri + 1) == n_rec:
            print(f"  [{ri+1:3d}/{n_rec}] ladders={len(l_fields)} ({time.time()-t0:.1f}s)", flush=True)

    # =========================================================================
    # Pass 3: Build per-asset 22-Cat Intent-Agnostic Dual-Mask RL Pool
    #         (ONLY tabletop-reachable real single-frame grasps per asset!)
    # =========================================================================
    n_manifest_assets = len(manifest["assets"])
    asset_pools: list[dict[str, torch.Tensor]] = []
    # Also prepare 22 category-level anchor refs (one clean mode per category for OnlineCAMPRunner compatibility)
    cat_modes_meta = []
    cat_anchor_39 = []
    cat_anchor_61 = []
    exp_fields_cat, exp_sums_cat, exp_ref61_cat, exp_mids_cat = [], [], [], []

    for cid, cname in enumerate(TRAIN_22_CATS):
        c_recs = [r for r in records if r["cat_id"] == cid and r["palm_nz"] <= 0.25]
        if not c_recs:
            c_recs = [r for r in records if r["cat_id"] == cid]
        assert c_recs, f"No real records for {cname}"
        # Pick medoid as category anchor
        r61_c = torch.stack([r["ref61"] for r in c_recs], dim=0)
        med_i = int(torch.cdist(r61_c, r61_c).mean(dim=1).argmin().item())
        cat_modes_meta.append({
            "mode_id": cid,
            "name": cname,
            "category": cname,
            "mode": "agnostic",
            "afford_parts": list(c_recs[med_i]["aff_parts"]),
            "n_real_single_refs": len(c_recs),
        })
        cat_anchor_39.append(c_recs[med_i]["cs0_sem"])
        cat_anchor_61.append(c_recs[med_i]["ref61"])
        for r in c_recs:
            exp_fields_cat.append(r["pf0_sem"].half())
            exp_sums_cat.append(r["cs0_sem"])
            exp_ref61_cat.append(r["ref61"])
            exp_mids_cat.append(cid)

    for ai, a_meta in enumerate(manifest["assets"]):
        cat = a_meta["category"]
        cid = TRAIN_22_CATS.index(cat)
        pts_ai = clouds["points"][ai].float()  # (256, 3)
        pids_ai = clouds["part_ids"][ai].long()  # (256,)
        pnames_ai = list(a_meta["part_names"])
        ext_ai = clouds["extents"][ai].float()  # (3,)

        # Tabletop-reachable real grasps of this category (preferring grasps whose parts exist on asset_ai)
        c_recs = [r for r in records if r["cat_id"] == cid and r["palm_nz"] <= 0.25]
        if not c_recs:
            c_recs = [r for r in records if r["cat_id"] == cid]

        # If this is a real manifest object with >= 4 of its own tabletop grasps, prioritize its own + compatible same-cat
        p_r61, p_r39, p_msem, p_lsem, p_mgeo_list, p_lgeo_list = [], [], [], [], [], []
        for r in c_recs:
            # Semantic mask on asset_ai
            hit_pis = [pi for pi, pn in enumerate(pnames_ai) if pn in r["aff_parts"]]
            if hit_pis:
                m_sem = torch.zeros(pts_ai.shape[0], dtype=torch.float32)
                for pi in hit_pis:
                    m_sem = torch.where(pids_ai == pi, torch.ones_like(m_sem), m_sem)
            else:
                m_sem = torch.ones(pts_ai.shape[0], dtype=torch.float32)

            # Exclude battery on power_drill for directed semantic axis
            wrk_pis = [pi for pi, pn in enumerate(pnames_ai) if pi not in hit_pis and "battery" not in pn]
            if hit_pis and wrk_pis:
                wm = torch.zeros(pts_ai.shape[0], dtype=torch.bool)
                for pi in wrk_pis:
                    wm |= (pids_ai == pi)
                am_b = m_sem > 0.5
                if am_b.sum() > 2 and wm.sum() > 2:
                    v = pts_ai[wm].mean(0) - pts_ai[am_b].mean(0)
                    l_sem = (v / v.norm().clamp(min=1e-4)).float()
                else:
                    l_sem = _compute_directed_axis(pts_ai, m_sem)
            else:
                l_sem = _compute_directed_axis(pts_ai, m_sem)

            # Pure-geometry contact patches at 3 radii (2.8cm, 3.8cm, 4.8cm) projected onto asset_ai!
            # Scale normalized palmar coords by ext_ai so it transfers seamlessly to shape variants!
            h_proj = r["palmar_norm"] * ext_ai.clamp(min=0.02)
            # Undo mirroring sign convention? Wait: ref_61d is already in mirrored-obj coords (same canonical axes
            # for symmetric objects; flip mv on asset_ai if exact same object? Note on symmetric objects mv*pts ≈ pts;
            # on exact object, pts_ai matches unmirrored URDF, so verify unmirrored vs mirrored distance!)
            d_proj = torch.cdist(pts_ai, h_proj).min(dim=-1).values
            geos_3, laxs_3 = [], []
            for rad in (0.028, 0.038, 0.048):
                mg = (d_proj <= rad).float()
                min_pts = max(12, int(round(0.10 * pts_ai.shape[0])))
                if mg.sum().item() < min_pts:
                    k_idx = torch.topk(d_proj, k=min_pts, largest=False).indices
                    mg = torch.zeros_like(d_proj)
                    mg[k_idx] = 1.0
                geos_3.append(mg)
                laxs_3.append(_compute_directed_axis(pts_ai, mg, fallback_axis=l_sem))

            p_r61.append(r["ref61"])
            p_r39.append(r["cs0_sem"])
            p_msem.append(m_sem)
            p_lsem.append(l_sem)
            p_mgeo_list.append(torch.stack(geos_3, dim=0))  # (3, 256)
            p_lgeo_list.append(torch.stack(laxs_3, dim=0))  # (3, 3)

        asset_pools.append({
            "asset_idx": ai,
            "category": cat,
            "cat_id": cid,
            "obj_id": a_meta["obj_id"],
            "ref_61d": torch.stack(p_r61, dim=0).float(),          # (K, 61)
            "ref_39d": torch.stack(p_r39, dim=0).float(),          # (K, 39)
            "mask_sem_256": torch.stack(p_msem, dim=0).float(),    # (K, 256)
            "lax_sem_3": torch.stack(p_lsem, dim=0).float(),       # (K, 3)
            "mask_geo_3x256": torch.stack(p_mgeo_list, dim=0).float(),  # (K, 3, 256)
            "lax_geo_3x3": torch.stack(p_lgeo_list, dim=0).float(),     # (K, 3, 3)
        })

    n_val_l = sum(l_is_val)
    out_ladders_payload = {
        "categories": list(TRAIN_22_CATS),
        "held_out_categories": sorted(HELD_OUT_11_CATS),
        "fields": torch.stack(l_fields, dim=0),               # (N, 6, 128, 20) fp16
        "sums": torch.stack(l_sums, dim=0),                   # (N, 6, 39) fp32
        "refs_61": torch.stack(l_refs, dim=0),                # (N, 61) fp32
        "cat_ids": torch.tensor(l_cat_ids, dtype=torch.long),
        "src_ids": torch.tensor(l_src_ids, dtype=torch.long),
        "is_val": torch.tensor(l_is_val, dtype=torch.bool),
        "track": torch.tensor(l_track, dtype=torch.long),
        "mask_type": torch.tensor(l_mask_type, dtype=torch.long),
        "n_real_base_grasps": n_rec,
        "zero_virtual_leakage": True,
        "intent_agnostic": True,
        "dual_track_mask": True,
        # Category-level OnlineCAMPRunner drop-in metadata (22 agnostic categories)
        "rl_modes": cat_modes_meta,
        "rl_anchor_proto39": torch.stack(cat_anchor_39, dim=0).float(),
        "rl_anchor_ref61": torch.stack(cat_anchor_61, dim=0).float(),
        "rl_exp_fields": torch.stack(exp_fields_cat, dim=0).half(),
        "rl_exp_summaries": torch.stack(exp_sums_cat, dim=0).float(),
        "rl_exp_ref_61d": torch.stack(exp_ref61_cat, dim=0).float(),
        "rl_exp_mode_ids": torch.tensor(exp_mids_cat, dtype=torch.long),
    }

    p_lad = Path(args.out_ladders)
    p_lad.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ladders_payload, p_lad)

    p_pool = Path(args.out_rl_pool)
    torch.save(
        {
            "manifest_path": str(args.manifest_22cat),
            "categories": list(TRAIN_22_CATS),
            "held_out_categories": sorted(HELD_OUT_11_CATS),
            "asset_pools": asset_pools,
            "n_assets": n_manifest_assets,
        },
        p_pool,
    )

    tc = collections.Counter(l_track)
    mc = collections.Counter(l_mask_type)
    print(
        f"\n[v4_build] Saved {len(l_fields)} Energy V4 ladders (train={len(l_fields)-n_val_l}, val={n_val_l}, "
        f"tracks={{0_rigid:{tc[0]}, 1_phys3d:{tc[1]}, 2_peer:{tc[2]}}}, masks={{geo:{mc[0]}, sem:{mc[1]}}}) "
        f"-> {p_lad} ({p_lad.stat().st_size/1e6:.1f} MB)",
        flush=True,
    )
    print(
        f"[v4_build] Saved 22-cat RL dual-mask pool ({n_manifest_assets} assets, "
        f"total asset-grasp pairs={sum(x['ref_61d'].shape[0] for x in asset_pools)}) "
        f"-> {p_pool} ({p_pool.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
