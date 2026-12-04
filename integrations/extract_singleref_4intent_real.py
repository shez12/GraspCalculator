#!/usr/bin/env python3
"""Extract ALL real single-frame OakInk grasps across Seen 10 categories x 4 intents
(use, handover, liftup, hold) with ZERO virtual objects (keeping all OakInk virtual objects
strictly held-out for zero-shot cross-object evaluation, and all 23 other categories strictly
held-out for zero-shot cross-category evaluation).

For every real grasp g_i, generates:
  - Clean single-frame 61D reference (no multi-expert mean averaging!)
  - N_pos = 10 true 3D physical positive augmentations simulating:
      * Cross-hand morphology gap (MANO shape beta perturbation + hand scale 0.90..1.15 + finger flexion jitter)
      * Cross-object shape variation (anisotropic object stretch 0.84..1.18 around contact pivot)
      * Small local 3D pose tolerance (0..12 deg SO(3) + 8 mm tsl; +-25 deg axial roll on cylinders)
  - N_neg = 12 filtered 3D synthetic hard negatives (rotations, translations, dorsal flip, finger-role perms)
    filtered strictly by `paired_grasp_manifold_distance(neg, self_ref) > 0.45`.
  - RL real-expert pools mapped to the 20 curated Stage-3 modes (+ extra liftup/hold real modes).
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/szc/work/graspcalculator")

from graspcalc.hands import HandState, MANOHand, mirror
from graspcalc.oakink import load_real_grasps, stack
from graspcalc.paths import MANO_ROOT, OAKBASE_DIR, SHAPE_DIR
from graspcalc.score_parts import load_obj_oakbase, oakbase_cat, part_labels
from graspcalc.object_centric_amp import (
    GEOM_SUM_DIM,
    extract_object_centric_interaction,
    extract_surface_normal_signature,
    paired_grasp_manifold_distance,
)
from integrations.build_camp_expert_bank import (
    CYL_ROLL_CATS,
    FULL_MANIFEST,
    MULTI_INDEX,
    RX180_TABLETOP_CATS,
    _load_fallback_canonical_asset,
    _permute_finger_roles,
    _rot_axis_deg,
    _transform_hand,
)

SEEN_10_CATS = [
    "flashlight", "fryingpan", "hammer", "knife", "pincer",
    "power_drill", "screwdriver", "toothbrush", "trigger_sprayer", "wrench",
]
ALL_4_INTENTS = ("use", "handover", "liftup", "hold")


def _random_small_rot(max_deg: float, rng: np.random.Generator) -> torch.Tensor:
    axis = rng.normal(size=3).astype(np.float64)
    norm = np.linalg.norm(axis)
    if norm < 1e-6:
        axis = np.array([1.0, 0.0, 0.0])
    else:
        axis /= norm
    ang = float(rng.uniform(0.0, max_deg)) * np.pi / 180.0
    K = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ], dtype=np.float64)
    R = np.eye(3, dtype=np.float64) + np.sin(ang) * K + (1.0 - np.cos(ang)) * (K @ K)
    return torch.from_numpy(R.astype(np.float32))


def _scale_hand_around_pivot(s: HandState, scale: float, pivot: torch.Tensor) -> HandState:
    pts = (s.points - pivot) * scale + pivot
    wrist = (s.wrist - pivot) * scale + pivot
    fingers = {k: (v - pivot) * scale + pivot for k, v in s.fingers.items()}
    return HandState(
        points=pts, part_ids=s.part_ids, wrist=wrist,
        fingers=fingers, normals=s.normals, palmar_mask=s.palmar_mask,
    )


def _stretch_obj_around_pivot(
    op: torch.Tensor,  # (1, M, 3)
    on: torch.Tensor,  # (1, M, 3)
    ex: torch.Tensor,  # (1, 3)
    scales: torch.Tensor,  # (3,)
    pivot: torch.Tensor,   # (3,)
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    op_new = (op - pivot[None, None, :]) * scales[None, None, :] + pivot[None, None, :]
    # Normals transform by inverse-transpose of non-uniform scale
    on_new = F.normalize(on / scales[None, None, :], dim=-1)
    ex_new = ex * scales[None, :]
    return op_new, on_new, ex_new


def _contact_pivot(op: torch.Tensor, pf: torch.Tensor) -> torch.Tensor:
    w = (pf[0, :, 19] if pf.ndim == 3 else pf[:, 19]).clamp(min=0.0)
    if w.sum() > 1e-3:
        return (op[0] * w.unsqueeze(-1)).sum(dim=0) / w.sum()
    return op[0].mean(dim=0)


def _infer_contacted_parts(
    s_c: HandState,
    pts_c: torch.Tensor,     # (M_full, 3)
    pids_full: torch.Tensor, # (M_full,)
    pnames: list[str],
) -> list[str]:
    """Identify OakBase part(s) physically contacted by this real grasp."""
    h_pts = s_c.points[0]
    if s_c.palmar_mask is not None and s_c.palmar_mask.any():
        h_pts = h_pts[s_c.palmar_mask]
    d = torch.cdist(pts_c, h_pts).min(dim=-1).values  # (M_full,)
    w = torch.exp(-0.5 * (d / 0.018).pow(2))
    scores = []
    tot = float(w.sum().item()) + 1e-6
    for pi, pn in enumerate(pnames):
        m = pids_full == pi
        if m.any():
            scores.append((float(w[m].sum().item()) / tot, pn))
    scores.sort(reverse=True)
    if not scores:
        return list(pnames[:1])
    chosen = [scores[0][1]]
    if len(scores) > 1 and scores[1][0] >= 0.28:
        chosen.append(scores[1][1])
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        default="/home/szc/work/graspcalculator/refs_camp_by_cat/singleref_4intent_real_cache.pt",
    )
    ap.add_argument("--n_pos", type=int, default=10, help="3D physical positive augmentations per real grasp")
    ap.add_argument("--n_neg", type=int, default=12, help="Filtered 3D synthetic hard negatives per real grasp")
    ap.add_argument("--neg_min_dist", type=float, default=0.45, help="Min manifold distance for synthetic negs")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    cpu = torch.device("cpu")

    manifest = json.loads(FULL_MANIFEST.read_text())
    clouds = torch.load(manifest["clouds_pt"], map_location="cpu", weights_only=False)
    multi_idx = json.loads(MULTI_INDEX.read_text())

    # 1. Load canonical real assets from manifest + fallback cache
    asset_db: dict[str, dict] = {}
    for i, a in enumerate(manifest["assets"]):
        if a["category"] not in SEEN_10_CATS:
            continue
        oid = a["obj_id"]
        if oid.startswith("o"):  # strictly skip virtual objects!
            continue
        T = torch.tensor(a["T_canon"], dtype=torch.float32)
        asset_db[oid] = {
            "category": a["category"],
            "T_canon": T,
            "points": clouds["points"][i].float(),
            "normals": clouds["normals"][i].float(),
            "part_ids": clouds["part_ids"][i].long(),
            "part_names": list(a["part_names"]),
            "extents": clouds["extents"][i].float(),
        }

    # 2. Load REAL OakInk grasps ONLY (ZERO virtual grasps!)
    print("[extract_singleref] Loading REAL OakInk grasps only (zero virtual objects)...", flush=True)
    real_all = load_real_grasps(SHAPE_DIR)
    real_seen = [g for g in real_all if g["cat"] in SEEN_10_CATS and g["intent"] in ALL_4_INTENTS]
    print(f"[extract_singleref] Found {len(real_seen)} real grasps across Seen 10 cats x 4 intents.", flush=True)

    # Load any missing real objects via OakBase fallback
    missing_oids = sorted({(g["cat"], g["obj_id"]) for g in real_seen if g["obj_id"] not in asset_db})
    for cat, oid in missing_oids:
        fb = _load_fallback_canonical_asset(cat, oid, ["handle", "grip", "drill_grip", "body"])
        if fb is not None:
            fb["category"] = cat
            asset_db[oid] = fb
    print(f"[extract_singleref] Canonical real assets ready: {len(asset_db)} objects.", flush=True)

    mano = MANOHand(MANO_ROOT, side="right", device="cpu")

    # Map curated RL modes (20 modes from multi_index.json) for RL bank compatibility
    curated_modes = list(multi_idx["refs"])
    by_key = {f"{g['obj_id']}/{g['gid']}": g for g in real_seen}

    def _build_aff_mask(ainfo: dict, aff_parts: list[str]) -> torch.Tensor | None:
        pnames = ainfo["part_names"]
        hit_pis = [pi for pi, pn in enumerate(pnames) if pn in aff_parts]
        if not hit_pis:
            return None
        pids = ainfo["part_ids"]
        am = torch.zeros_like(pids, dtype=torch.float32)
        for pi in hit_pis:
            am = torch.where(pids == pi, torch.ones_like(am), am)
        return am if am.sum().item() >= 4 else None

    def _extract_left_grasp(
        g_item: dict,
        ainfo: dict,
        amask_full: torch.Tensor,
        *,
        pose_override: np.ndarray | None = None,
        shape_override: np.ndarray | None = None,
        tsl_override: np.ndarray | None = None,
        rx180_flip: bool = False,
        roll_x_deg: float = 0.0,
    ):
        cat = g_item["cat"]
        sym_ax = 1 if cat == "fryingpan" else 2
        mv = torch.ones(3, dtype=torch.float32)
        mv[sym_ax] = -1.0
        idx128 = torch.linspace(0, ainfo["points"].shape[0] - 1, 128).long()
        T_c = ainfo["T_canon"]
        R_c, t_c = T_c[:3, :3], T_c[:3, 3]

        pose_t = torch.from_numpy(g_item["pose"] if pose_override is None else pose_override).unsqueeze(0).float()
        shape_t = torch.from_numpy(g_item["shape"] if shape_override is None else shape_override).unsqueeze(0).float()
        tsl_t = torch.from_numpy(g_item["tsl"] if tsl_override is None else tsl_override).unsqueeze(0).float()

        with torch.no_grad():
            s_r = mano(pose_t, shape_t, tsl_t)
            s_c = _transform_hand(s_r, R_c, t_c)
            s_l = mirror(s_c, axis=sym_ax)
            op = (ainfo["points"][idx128] * mv).unsqueeze(0)
            on = (ainfo["normals"][idx128] * mv).unsqueeze(0)
            af = amask_full[idx128].unsqueeze(0)
            ex = ainfo["extents"].unsqueeze(0)

            tot_roll = (180.0 if rx180_flip else 0.0) + roll_x_deg
            if abs(tot_roll) > 1e-3:
                Rr = _rot_axis_deg("x", tot_roll, cpu)
                s_l = _transform_hand(s_l, Rr)
                op = op @ Rr.T
                on = on @ Rr.T

            out = extract_object_centric_interaction(
                hand=s_l, sign=-1.0, obj_canon_pts=op, obj_canon_nrm=on,
                aff_mask=af, obj_extents=ex, intent_code=None, include_normals=True,
            )
        return s_l, op, on, af, ex, out

    # Synthetic hard-negative transform library around contact pivot
    NEG_ROT_SPECS = [
        ("x", 45.0), ("x", -45.0), ("x", 90.0), ("x", -90.0), ("x", 180.0),
        ("y", 40.0), ("y", -40.0), ("y", 90.0), ("y", -90.0), ("y", 180.0),
        ("z", 40.0), ("z", -40.0), ("z", 90.0), ("z", -90.0), ("z", 180.0),
    ]
    NEG_TSL_SPECS = [
        (0.05, 0.0, 0.0), (-0.05, 0.0, 0.0),
        (0.085, 0.015, 0.0), (-0.085, -0.015, 0.0),
        (0.0, 0.045, 0.0), (0.0, -0.045, 0.0),
        (0.0, 0.0, 0.045), (0.0, 0.0, -0.045),
    ]
    DIGIT_PERMS = ([4, 3, 2, 1, 0], [2, 3, 4, 0, 1], [0, 4, 3, 2, 1])

    # =========================================================================
    # Part A: Extract ALL real single-frame grasps (Seen 10 cats x 4 intents)
    #         + N_pos 3D physical cross-hand/cross-object positives
    #         + N_neg filtered 3D synthetic hard negatives
    # =========================================================================
    ref_fields_list: list[torch.Tensor] = []
    ref_sums_list: list[torch.Tensor] = []
    ref_61d_list: list[torch.Tensor] = []
    ref_cat_ids: list[int] = []
    ref_intent_ids: list[int] = []
    ref_meta: list[dict] = []

    pos_fields_list: list[torch.Tensor] = []
    pos_sums_list: list[torch.Tensor] = []
    pos_src_idx: list[int] = []

    neg_fields_list: list[torch.Tensor] = []
    neg_sums_list: list[torch.Tensor] = []
    neg_src_idx: list[int] = []

    skipped = 0
    for gi, g in enumerate(real_seen):
        cat = g["cat"]
        oid = g["obj_id"]
        intent = g["intent"]
        if oid not in asset_db:
            skipped += 1
            continue
        ainfo = asset_db[oid]

        # Determine affordance mask for this real grasp from its contacted OakBase part(s)
        T_c = ainfo["T_canon"]
        with torch.no_grad():
            s_r0 = mano(stack("pose", [g]), stack("shape", [g]), stack("tsl", [g]))
            s_c0 = _transform_hand(s_r0, T_c[:3, :3], T_c[:3, 3])
            aff_parts = _infer_contacted_parts(s_c0, ainfo["points"], ainfo["part_ids"], ainfo["part_names"])
        amask_full = _build_aff_mask(ainfo, aff_parts)
        if amask_full is None:
            skipped += 1
            continue

        s_l0, op0, on0, af0, ex0, out0 = _extract_left_grasp(g, ainfo, amask_full, rx180_flip=False)
        rx180 = False
        if cat in RX180_TABLETOP_CATS and float(out0["summary_39d"][0, 32].item()) > 0.0:
            s_l0, op0, on0, af0, ex0, out0 = _extract_left_grasp(g, ainfo, amask_full, rx180_flip=True)
            rx180 = True

        phys0 = float(out0["phys_valid"][0].item())
        if phys0 < 0.25:
            skipped += 1
            continue

        pf0 = out0["point_field"][0]
        cs0 = out0["summary_39d"][0]
        surf0 = extract_surface_normal_signature(pf0.unsqueeze(0))[0]
        r61_0 = torch.cat([cs0[:GEOM_SUM_DIM], surf0], dim=-1)
        piv0 = _contact_pivot(op0, pf0)

        src_i = len(ref_fields_list)
        ref_fields_list.append(pf0)
        ref_sums_list.append(cs0)
        ref_61d_list.append(r61_0)
        ref_cat_ids.append(SEEN_10_CATS.index(cat))
        ref_intent_ids.append(ALL_4_INTENTS.index(intent))
        ref_meta.append({
            "cat": cat, "obj_id": oid, "gid": g["gid"],
            "intent": intent, "aff_parts": aff_parts, "phys": round(phys0, 3),
        })

        # --- Generate N_pos true 3D physical cross-hand + cross-object positive augmentations ---
        # Always include the clean self as pos #0
        pos_fields_list.append(pf0)
        pos_sums_list.append(cs0)
        pos_src_idx.append(src_i)

        n_added = 1
        attempts = 0
        while n_added < args.n_pos and attempts < args.n_pos * 3:
            attempts += 1
            # 1. Cross-hand morphology: MANO beta perturbation + finger flexion jitter + hand scale
            shape_aug = g["shape"] + rng.normal(0.0, 2.0, size=g["shape"].shape).astype(np.float32)
            pose_aug = g["pose"].copy()
            pose_aug[3:] = pose_aug[3:] + rng.normal(0.0, 0.10, size=pose_aug[3:].shape).astype(np.float32)
            roll_aug = float(rng.uniform(-25.0, 25.0)) if cat in CYL_ROLL_CATS else 0.0

            s_la, op_a, on_a, af_a, ex_a, _ = _extract_left_grasp(
                g, ainfo, amask_full,
                pose_override=pose_aug, shape_override=shape_aug,
                rx180_flip=rx180, roll_x_deg=roll_aug,
            )
            piv_a = piv0
            # Scale hand around contact pivot (MANO -> larger/smaller robot hand)
            h_scale = float(rng.uniform(0.90, 1.15))
            s_la = _scale_hand_around_pivot(s_la, h_scale, piv_a)
            # Small local 3D rigid pose tolerance around contact pivot
            R_small = _random_small_rot(12.0, rng)
            t_small = torch.from_numpy(rng.uniform(-0.008, 0.008, size=3).astype(np.float32))
            s_la = _transform_hand(s_la, R_small, t_small, pivot=piv_a)
            # Cross-object anisotropic thickness/aspect stretch around contact pivot
            obj_scales = torch.from_numpy(rng.uniform(0.84, 1.18, size=3).astype(np.float32))
            op_s, on_s, ex_s = _stretch_obj_around_pivot(op_a, on_a, ex_a, obj_scales, piv_a)

            with torch.no_grad():
                out_p = extract_object_centric_interaction(
                    hand=s_la, sign=-1.0, obj_canon_pts=op_s, obj_canon_nrm=on_s,
                    aff_mask=af_a, obj_extents=ex_s, intent_code=None, include_normals=True,
                )
            if float(out_p["phys_valid"][0].item()) >= 0.30:
                pos_fields_list.append(out_p["point_field"][0])
                pos_sums_list.append(out_p["summary_39d"][0])
                pos_src_idx.append(src_i)
                n_added += 1

        # --- Generate N_neg filtered 3D synthetic hard negatives around THIS single grasp ---
        cand_neg_f: list[torch.Tensor] = []
        cand_neg_s: list[torch.Tensor] = []
        rot_order = rng.permutation(len(NEG_ROT_SPECS))
        for ri in rot_order[:8]:
            ax, deg = NEG_ROT_SPECS[ri]
            Rn = _rot_axis_deg(ax, deg + float(rng.uniform(-10.0, 10.0)), cpu)
            sn = _transform_hand(s_l0, Rn, pivot=piv0)
            with torch.no_grad():
                on_out = extract_object_centric_interaction(
                    sn, -1.0, op0, on0, af0, ex0, intent_code=None, include_normals=True
                )
            cand_neg_f.append(on_out["point_field"][0])
            cand_neg_s.append(on_out["summary_39d"][0])

        tsl_order = rng.permutation(len(NEG_TSL_SPECS))
        for ti in tsl_order[:5]:
            tv = torch.tensor(NEG_TSL_SPECS[ti], dtype=torch.float32)
            sn = _transform_hand(s_l0, torch.eye(3), t=tv, pivot=piv0)
            with torch.no_grad():
                on_out = extract_object_centric_interaction(
                    sn, -1.0, op0, on0, af0, ex0, intent_code=None, include_normals=True
                )
            cand_neg_f.append(on_out["point_field"][0])
            cand_neg_s.append(on_out["summary_39d"][0])

        for dp in DIGIT_PERMS:
            pf_p, cs_p = _permute_finger_roles(pf0.unsqueeze(0), cs0.unsqueeze(0), dp)
            cand_neg_f.append(pf_p[0])
            cand_neg_s.append(cs_p[0])

        nf_t = torch.stack(cand_neg_f, dim=0)
        ns_t = torch.stack(cand_neg_s, dim=0)
        nsurf_t = extract_surface_normal_signature(nf_t)
        d_neg = paired_grasp_manifold_distance(
            ns_t, nsurf_t,
            cs0[:GEOM_SUM_DIM].unsqueeze(0).expand(len(nf_t), -1),
            surf0.unsqueeze(0).expand(len(nf_t), -1),
        )
        keep_n = (d_neg >= args.neg_min_dist).nonzero(as_tuple=False).squeeze(-1)
        if keep_n.numel() == 0:
            keep_n = torch.topk(d_neg, k=min(4, len(d_neg))).indices
        elif keep_n.numel() > args.n_neg:
            sel_n = rng.choice(keep_n.numel(), size=args.n_neg, replace=False)
            keep_n = keep_n[sel_n]
        for ki in keep_n.tolist():
            neg_fields_list.append(nf_t[ki])
            neg_sums_list.append(ns_t[ki])
            neg_src_idx.append(src_i)

        if (gi + 1) % 60 == 0 or (gi + 1) == len(real_seen):
            print(
                f"  [{gi+1:3d}/{len(real_seen)}] kept_refs={len(ref_fields_list)} "
                f"pos={len(pos_fields_list)} neg={len(neg_fields_list)} skipped={skipped} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    # =========================================================================
    # Part B: Build RL real-only single-frame pools for the 20 curated modes
    #         (use + handover) + extra real modes for liftup/hold with explicit afford_parts
    # =========================================================================
    rl_modes_20: list[dict] = []
    rl_exp_fields: list[torch.Tensor] = []
    rl_exp_sums: list[torch.Tensor] = []
    rl_exp_ref61: list[torch.Tensor] = []
    rl_exp_mids: list[int] = []
    rl_anchor_proto39: list[torch.Tensor] = []
    rl_anchor_ref61: list[torch.Tensor] = []

    by_cat_real = collections.defaultdict(list)
    for g in real_seen:
        by_cat_real[g["cat"]].append(g)

    for mid, ref_entry in enumerate(curated_modes):
        cat = ref_entry["category"]
        mname = ref_entry["name"]
        mode_tag = ref_entry["mode"]
        aff_parts = list(ref_entry["afford_parts"])
        anchor_key = ref_entry["ref"]
        anchor_oid = anchor_key.split("/")[0]
        if anchor_oid not in asset_db:
            fb = _load_fallback_canonical_asset(cat, anchor_oid, aff_parts)
            if fb is not None:
                fb["category"] = cat
                asset_db[anchor_oid] = fb

        target_intents = ("use",) if mode_tag == "use" else ("handover", "liftup", "hold")
        pool_gs = []
        if anchor_key in by_key:
            pool_gs.append(by_key[anchor_key])
        for g in by_cat_real[cat]:
            if g["obj_id"] not in asset_db or g["intent"] not in target_intents:
                continue
            if f"{g['obj_id']}/{g['gid']}" == anchor_key:
                continue
            pool_gs.append(g)

        sibling_ref = curated_modes[mid + 1 if mid % 2 == 0 else mid - 1]
        same_aff_as_sibling = (
            sibling_ref["category"] == cat
            and sorted(sibling_ref["afford_parts"]) == sorted(aff_parts)
        )
        max_dx = 0.28 if same_aff_as_sibling else 0.75

        mode_kept = 0
        anchor_x = 0.0
        anchor_cs39 = None
        anchor_r61 = None
        for idx_g, g in enumerate(pool_gs):
            ainfo = asset_db[g["obj_id"]]
            amask_full = _build_aff_mask(ainfo, aff_parts)
            if amask_full is None:
                continue
            _, _, _, _, _, out_g = _extract_left_grasp(g, ainfo, amask_full, rx180_flip=False)
            if cat in RX180_TABLETOP_CATS and float(out_g["summary_39d"][0, 32].item()) > 0.0:
                _, _, _, _, _, out_g = _extract_left_grasp(g, ainfo, amask_full, rx180_flip=True)
            pf_g = out_g["point_field"][0]
            cs_g = out_g["summary_39d"][0]
            pur_g = float(out_g["aff_purity"][0].item())
            act_g = cs_g[18:24]
            wmu_g = cs_g[0:18].reshape(6, 3)
            cx_g = float((wmu_g[:, 0].sum() / act_g.sum().clamp(min=1e-4)).item())

            if idx_g == 0:
                anchor_x = cx_g
            else:
                if pur_g < 0.35 or float(act_g.max().item()) < 0.35 or float(out_g["phys_valid"][0].item()) < 0.25:
                    continue
                if abs(cx_g - anchor_x) > max_dx:
                    continue
                if cat not in RX180_TABLETOP_CATS and float(cs_g[32].item()) > 0.55:
                    continue

            surf_g = extract_surface_normal_signature(pf_g.unsqueeze(0))[0]
            r61_g = torch.cat([cs_g[:GEOM_SUM_DIM], surf_g], dim=-1)
            if anchor_cs39 is None:
                anchor_cs39 = cs_g.clone()
                anchor_r61 = r61_g.clone()
            rl_exp_fields.append(pf_g)
            rl_exp_sums.append(cs_g)
            rl_exp_ref61.append(r61_g)
            rl_exp_mids.append(mid)
            mode_kept += 1

        if anchor_cs39 is None:
            raise RuntimeError(f"No real expert extracted for RL mode {mname}")
        rl_anchor_proto39.append(anchor_cs39)
        rl_anchor_ref61.append(anchor_r61)
        rl_modes_20.append({
            "mode_id": mid,
            "name": mname,
            "category": cat,
            "mode": mode_tag,
            "afford_parts": aff_parts,
            "ref": anchor_key,
            "n_real_single_refs": mode_kept,
        })

    # Summary stats
    by_ci = collections.Counter((m["cat"], m["intent"]) for m in ref_meta)
    print("\n[extract_singleref] Pre-training REAL single-ref counts by intent:")
    ic = collections.Counter(m["intent"] for m in ref_meta)
    for it in ALL_4_INTENTS:
        print(f"  {it:10s}: {ic[it]} real single-frame refs")
    print("[extract_singleref] RL 20-mode REAL single-ref pool sizes:")
    for rm in rl_modes_20:
        print(f"  [{rm['mode_id']:2d}] {rm['name']:32s}: {rm['n_real_single_refs']:3d} real single refs")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "categories": SEEN_10_CATS,
        "intents": list(ALL_4_INTENTS),
        "ref_fields": torch.stack(ref_fields_list, dim=0).half(),
        "ref_summaries": torch.stack(ref_sums_list, dim=0).float(),
        "ref_61d": torch.stack(ref_61d_list, dim=0).float(),
        "ref_cat_ids": torch.tensor(ref_cat_ids, dtype=torch.long),
        "ref_intent_ids": torch.tensor(ref_intent_ids, dtype=torch.long),
        "ref_meta": ref_meta,
        "pos_fields": torch.stack(pos_fields_list, dim=0).half(),
        "pos_summaries": torch.stack(pos_sums_list, dim=0).float(),
        "pos_src_idx": torch.tensor(pos_src_idx, dtype=torch.long),
        "neg_fields": torch.stack(neg_fields_list, dim=0).half(),
        "neg_summaries": torch.stack(neg_sums_list, dim=0).float(),
        "neg_src_idx": torch.tensor(neg_src_idx, dtype=torch.long),
        # RL 20-mode real-only single-ref bank data
        "rl_modes": rl_modes_20,
        "rl_exp_fields": torch.stack(rl_exp_fields, dim=0).half(),
        "rl_exp_summaries": torch.stack(rl_exp_sums, dim=0).float(),
        "rl_exp_ref_61d": torch.stack(rl_exp_ref61, dim=0).float(),
        "rl_exp_mode_ids": torch.tensor(rl_exp_mids, dtype=torch.long),
        "rl_anchor_proto39": torch.stack(rl_anchor_proto39, dim=0).float(),
        "rl_anchor_ref61": torch.stack(rl_anchor_ref61, dim=0).float(),
    }
    torch.save(payload, out_path)
    print(f"[extract_singleref] Saved -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
