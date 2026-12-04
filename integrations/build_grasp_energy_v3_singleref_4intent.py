#!/usr/bin/env python3
"""Build the zero-leakage, 4-intent, strict single-ref 3D L0-L5 ladder dataset for Energy V3.

Fuses the orthogonal strengths of SR4 and Energy V2:
  - Data hygiene (from SR4): STRICTLY real OakInk grasps across Seen 10 categories x ALL 4 intents
    (use, handover, liftup, hold) with ZERO virtual objects (all virtual objects & all 23 unseen
    categories remain 100% held-out for zero-shot evaluation).
  - Strict Single-Ref conditioning (zero multi-expert averaging, zero sloppy d<0.72 peer blurring).
  - Dual-Track L1 (orthogonal to L2..L4 perturbation modes):
      * L1a (50%): Tight rigid micro-jitter (0.2-0.6 cm / 2-6 deg) -> locks 0.5cm->0cm & 6deg->0deg slope.
      * L1b (50%): True 3D physical cross-hand + cross-object positive (MANO shape beta + finger flexion +
                   hand scale 0.90-1.15 + anisotropic object stretch 0.84-1.18 + small <=9deg/7mm elasticity)
                   -> teaches MANO->Sharpa & cross-object transfer directly inside E_res without virtual leakage.
  - Progressive 4-way 3D L2..L4 funnel (joint / pure approach+open / pure rotation / pure translation).
  - Rich 5-type L5 semantic hard negatives (wrong part, 140-180 deg flip, finger perm, real same-cat
    cross-intent / distant-pose grasps, and medium-hard right-part wrong-orientation grasps).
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
from graspcalc.paths import MANO_ROOT, SHAPE_DIR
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
    FULL_MANIFEST,
    MULTI_INDEX,
    RX180_TABLETOP_CATS,
    _load_fallback_canonical_asset,
    _permute_finger_roles,
    _rot_axis_deg,
    _transform_hand,
)
from integrations.extract_singleref_4intent_real import (
    ALL_4_INTENTS,
    SEEN_10_CATS,
    _contact_pivot,
    _infer_contacted_parts,
    _random_small_rot,
    _scale_hand_around_pivot,
    _stretch_obj_around_pivot,
)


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


def _select_k_medoids(refs_61: torch.Tensor, k: int = 4, anchor_idx: int = 0) -> torch.Tensor:
    n = refs_61.shape[0]
    if n == 0:
        return torch.zeros(k, REF_GEOM_DIM, dtype=torch.float32)
    chosen = [int(anchor_idx) % n]
    while len(chosen) < k and len(chosen) < n:
        c_t = refs_61[chosen]
        dists = torch.cdist(refs_61, c_t).min(dim=1).values
        dists[chosen] = -1.0
        nxt = int(dists.argmax().item())
        if dists[nxt].item() < 1e-4:
            break
        chosen.append(nxt)
    while len(chosen) < k:
        chosen.append(chosen[len(chosen) % len(chosen)])
    return refs_61[chosen].clone()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--sr4_cache",
        default="/home/szc/work/graspcalculator/refs_camp_by_cat/singleref_4intent_real_cache.pt",
        help="Real-only 4-intent cache (supplies curated RL 20-mode real single-ref pools).",
    )
    ap.add_argument(
        "--out",
        default="/home/szc/work/graspcalculator/refs_camp_by_cat/grasp_energy_v3_singleref_4intent_ladders.pt",
    )
    ap.add_argument("--ladders_per_grasp", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    cpu = torch.device("cpu")

    manifest = json.loads(FULL_MANIFEST.read_text())
    clouds = torch.load(manifest["clouds_pt"], map_location="cpu", weights_only=False)
    multi_idx = json.loads(MULTI_INDEX.read_text())
    anchor_oids = {entry["ref"].split("/")[0] for entry in multi_idx["refs"]}

    # 1. Load REAL canonical assets ONLY (strictly skip virtual objects starting with 'o')
    asset_db: dict[str, dict] = {}
    for i, a in enumerate(manifest["assets"]):
        if a["category"] not in SEEN_10_CATS:
            continue
        oid = a["obj_id"]
        if oid.startswith("o"):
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

    # 2. Load REAL OakInk grasps ONLY (ZERO virtual objects!)
    print("[energy_v3_ladder] Loading REAL OakInk grasps ONLY (Seen 10 cats x 4 intents, zero virtuals)...", flush=True)
    real_all = load_real_grasps(SHAPE_DIR)
    real_seen = [g for g in real_all if g["cat"] in SEEN_10_CATS and g["intent"] in ALL_4_INTENTS]
    for g in real_seen:
        assert not str(g["obj_id"]).startswith("o"), f"Virtual object leaked: {g['obj_id']}"
    print(f"[energy_v3_ladder] Found {len(real_seen)} real grasps across Seen 10 x 4 intents.", flush=True)

    missing_oids = sorted({(g["cat"], g["obj_id"]) for g in real_seen if g["obj_id"] not in asset_db})
    for cat, oid in missing_oids:
        fb = _load_fallback_canonical_asset(cat, oid, ["handle", "grip", "drill_grip", "body"])
        if fb is not None:
            fb["category"] = cat
            asset_db[oid] = fb
    print(f"[energy_v3_ladder] Canonical REAL assets ready: {len(asset_db)} objects.", flush=True)

    mano = MANOHand(MANO_ROOT, side="right", device="cpu")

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

    def _extract_left_hand_and_obj(
        g_item: dict,
        ainfo: dict,
        amask_full: torch.Tensor,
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
        idx128 = torch.linspace(0, ainfo["points"].shape[0] - 1, 128).long()
        T_c = ainfo["T_canon"]
        R_c, t_c = T_c[:3, :3], T_c[:3, 3]

        pose_t = torch.from_numpy(g_item["pose"] if pose_override is None else pose_override).unsqueeze(0).float()
        shape_t = torch.from_numpy(g_item["shape"] if shape_override is None else shape_override).unsqueeze(0).float()
        tsl_t = torch.from_numpy(g_item["tsl"]).unsqueeze(0).float()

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

        return s_l, op, on, af, ex

    # =========================================================================
    # Pass 1: Extract all valid clean real single-frame grasps (Seen 10 x 4 intents)
    # =========================================================================
    records: list[dict] = []
    skipped = 0
    for g in real_seen:
        cat = g["cat"]
        oid = g["obj_id"]
        intent = g["intent"]
        if oid not in asset_db:
            skipped += 1
            continue
        ainfo = asset_db[oid]
        T_c = ainfo["T_canon"]
        with torch.no_grad():
            s_r0 = mano(stack("pose", [g]), stack("shape", [g]), stack("tsl", [g]))
            s_c0 = _transform_hand(s_r0, T_c[:3, :3], T_c[:3, 3])
            aff_parts = _infer_contacted_parts(s_c0, ainfo["points"], ainfo["part_ids"], ainfo["part_names"])
        amask_full = _build_aff_mask(ainfo, aff_parts)
        if amask_full is None:
            skipped += 1
            continue

        s_l0, op0, on0, af0, ex0 = _extract_left_hand_and_obj(g, ainfo, amask_full, rx180_flip=False)
        with torch.no_grad():
            out0 = extract_object_centric_interaction(
                s_l0, -1.0, op0, on0, af0, ex0, intent_code=None, include_normals=True
            )
        rx180 = False
        if cat in RX180_TABLETOP_CATS and float(out0["summary_39d"][0, 32].item()) > 0.0:
            s_l0, op0, on0, af0, ex0 = _extract_left_hand_and_obj(g, ainfo, amask_full, rx180_flip=True)
            with torch.no_grad():
                out0 = extract_object_centric_interaction(
                    s_l0, -1.0, op0, on0, af0, ex0, intent_code=None, include_normals=True
                )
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

        # Compute affordance and non-affordance centroids for realistic wrong-part L5 shifts
        aff_b = af0[0] > 0.5
        non_aff_b = ~aff_b
        aff_c = op0[0, aff_b].mean(dim=0) if aff_b.any() else piv0
        if non_aff_b.sum().item() >= 4:
            non_aff_c = op0[0, non_aff_b].mean(dim=0)
            has_non_aff = True
        else:
            non_aff_c = aff_c + torch.tensor([0.08, 0.0, 0.0])
            has_non_aff = False

        records.append({
            "g": g,
            "cat": cat,
            "cat_id": SEEN_10_CATS.index(cat),
            "intent": intent,
            "intent_id": ALL_4_INTENTS.index(intent),
            "obj_id": oid,
            "gid": g["gid"],
            "aff_parts": aff_parts,
            "ainfo": ainfo,
            "amask_full": amask_full,
            "rx180": rx180,
            "s_l0": s_l0,
            "op0": op0,
            "on0": on0,
            "af0": af0,
            "ex0": ex0,
            "pf0": pf0,
            "cs0": cs0,
            "surf0": surf0,
            "ref61": r61_0,
            "piv0": piv0,
            "aff_c": aff_c,
            "non_aff_c": non_aff_c,
            "has_non_aff": has_non_aff,
            "phys0": phys0,
        })

    n_rec = len(records)
    ic = collections.Counter(r["intent"] for r in records)
    print(
        f"[energy_v3_ladder] Extracted {n_rec} REAL single-frame grasps (skipped={skipped}) in {time.time()-t0:.1f}s | "
        f"intents={dict(ic)}",
        flush=True,
    )

    # Precompute pairwise 61D manifold distances across all real grasps (for crisp L5 real hard negatives!)
    cs_all = torch.stack([r["cs0"] for r in records], dim=0)
    sf_all = torch.stack([r["surf0"] for r in records], dim=0)
    d_mat = torch.zeros(n_rec, n_rec, dtype=torch.float32)
    for i in range(n_rec):
        d_mat[i] = paired_grasp_manifold_distance(
            cs_all, sf_all, cs_all[i:i+1].expand(n_rec, -1), sf_all[i:i+1].expand(n_rec, -1)
        )

    # Object-level held-out validation split per category (never holding out curated RL anchor objects)
    val_oids_by_cat: dict[str, set[str]] = {}
    for cat in SEEN_10_CATS:
        cat_oids = list(dict.fromkeys(r["obj_id"] for r in records if r["cat"] == cat))
        non_anchor = [o for o in cat_oids if o not in anchor_oids]
        if len(non_anchor) >= 2:
            n_val = max(1, int(round(0.18 * len(cat_oids))))
            val_oids_by_cat[cat] = set(non_anchor[-n_val:])
        elif len(non_anchor) == 1 and len(cat_oids) >= 3:
            val_oids_by_cat[cat] = {non_anchor[0]}
        else:
            val_oids_by_cat[cat] = set()

    # =========================================================================
    # Pass 2: Build complete 6-level L0..L5 ladders around EVERY real grasp
    # =========================================================================
    lpb = int(args.ladders_per_grasp)
    DIGIT_PERMS = ([4, 3, 2, 1, 0], [2, 3, 4, 0, 1], [0, 4, 3, 2, 1])

    l_fields: list[torch.Tensor] = []
    l_sums: list[torch.Tensor] = []
    l_refs: list[torch.Tensor] = []
    l_cat_ids: list[int] = []
    l_intent_ids: list[int] = []
    l_bucket_ids: list[int] = []  # cat_id * 4 + intent_id (up to 40 buckets!)
    l_src_ids: list[int] = []
    l_is_val: list[bool] = []
    l_track: list[int] = []       # 0=self+rigid_L1a, 1=self+3Dphys_L1b, 2=tight_real_peer (zero virtuals!)

    print(f"[energy_v3_ladder] Generating {n_rec * lpb} 3-track L0-L5 ladders ({lpb}/real grasp)...", flush=True)
    for ri, rec in enumerate(records):
        g = rec["g"]
        cat = rec["cat"]
        cat_id = rec["cat_id"]
        intent_id = rec["intent_id"]
        ainfo = rec["ainfo"]
        amask_full = rec["amask_full"]
        rx180 = rec["rx180"]
        op0, on0, af0, ex0 = rec["op0"], rec["on0"], rec["af0"], rec["ex0"]
        pf0, cs0, ref61 = rec["pf0"], rec["cs0"], rec["ref61"]
        piv0, aff_c, non_aff_c = rec["piv0"], rec["aff_c"], rec["non_aff_c"]

        is_val = rec["obj_id"] in val_oids_by_cat[cat]
        if not val_oids_by_cat[cat]:
            # Fallback grasp-level val split only if category has <3 real objects
            is_val = (ri % 6 == 5)

        # Tight REAL-only same-cat SAME-intent peer pools (d < 0.62, prefer different real obj_id!)
        # Eliminates the "different mesh -> high e_res" shortcut with ZERO virtual leakage and ZERO mode blurring!
        peers_diff_obj = [
            j for j in range(n_rec)
            if j != ri and records[j]["cat_id"] == cat_id
            and records[j]["intent_id"] == intent_id
            and records[j]["obj_id"] != rec["obj_id"]
            and d_mat[ri, j].item() < 0.62
        ]
        peers_same_int = [
            j for j in range(n_rec)
            if j != ri and records[j]["cat_id"] == cat_id
            and records[j]["intent_id"] == intent_id
            and d_mat[ri, j].item() < 0.58
        ]

        # Real L5 semantic hard negative pools (safe d >= 0.78 / 0.88 so valid cross-object matches stay smooth!)
        same_cat_diff_int = [
            j for j in range(n_rec)
            if j != ri and records[j]["cat_id"] == cat_id
            and records[j]["intent_id"] != intent_id and d_mat[ri, j].item() >= 0.78
        ]
        same_cat_dist = [
            j for j in range(n_rec)
            if j != ri and records[j]["cat_id"] == cat_id and d_mat[ri, j].item() >= 0.88
        ]
        cross_cat_dist = [
            j for j in range(n_rec)
            if records[j]["cat_id"] != cat_id and d_mat[ri, j].item() >= 0.95
        ]

        def _pert_rigid(trans_vec=None, rot_mat=None, open_alpha: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
            if abs(open_alpha) > 1e-4:
                p_mod = g["pose"].copy()
                p_mod[3:48] = p_mod[3:48] * float(1.0 - open_alpha)
                s_l, _, _, _, _ = _extract_left_hand_and_obj(
                    g, ainfo, amask_full, pose_override=p_mod, rx180_flip=rx180
                )
            else:
                s_l = rec["s_l0"]
            if rot_mat is not None or trans_vec is not None:
                Rm = torch.eye(3) if rot_mat is None else rot_mat
                s_l = _transform_hand(s_l, Rm, t=trans_vec, pivot=piv0)
            with torch.no_grad():
                out = extract_object_centric_interaction(
                    hand=s_l, sign=-1.0, obj_canon_pts=op0, obj_canon_nrm=on0,
                    aff_mask=af0, obj_extents=ex0, intent_code=None, include_normals=True,
                )
            return out["point_field"][0], out["summary_39d"][0]

        def _sample_phys_l1() -> tuple[torch.Tensor, torch.Tensor]:
            """True 3D physical cross-hand + cross-object positive around THIS single grasp."""
            best_pair = None
            best_phys = -1.0
            for attempt in range(4):
                # Soften slightly on later retries so we always get a clean physically valid contact
                s_mult = 1.0 if attempt < 2 else 0.6
                shape_aug = g["shape"] + rng.normal(0.0, 2.0 * s_mult, size=g["shape"].shape).astype(np.float32)
                pose_aug = g["pose"].copy()
                pose_aug[3:] = pose_aug[3:] + rng.normal(0.0, 0.09 * s_mult, size=pose_aug[3:].shape).astype(np.float32)
                roll_aug = float(rng.uniform(-22.0 * s_mult, 22.0 * s_mult)) if cat in CYL_ROLL_CATS else 0.0

                s_la, op_a, on_a, af_a, ex_a = _extract_left_hand_and_obj(
                    g, ainfo, amask_full,
                    pose_override=pose_aug, shape_override=shape_aug,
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
                        aff_mask=af_a, obj_extents=ex_s, intent_code=None, include_normals=True,
                    )
                ph = float(out_p["phys_valid"][0].item())
                if ph > best_phys:
                    best_phys = ph
                    best_pair = (out_p["point_field"][0], out_p["summary_39d"][0])
                if ph >= 0.30:
                    return best_pair
            return best_pair  # type: ignore[return-value]

        for li in range(lpb):
            # 3-track design across 8 ladders/real grasp (orthogonal to 4-way L2..L4 pert_mode):
            #   li in (0, 1, 2): Track 0 = Strict Self-Ref + tight rigid micro-jitter L1a (0.2-0.6cm / 2-6deg)
            #   li in (3, 4, 5): Track 1 = Strict Self-Ref + true 3D physical cross-hand/cross-obj L1b
            #   li in (6, 7):    Track 2 = Tight REAL-only cross-object same-intent peer (d < 0.62) + rigid L1a
            #                              (falls back to Track 1 if no tight real peer exists)
            pert_mode = li % 4
            if li in (0, 1, 2):
                track = 0
                ref_cond = ref61
            elif li in (3, 4, 5):
                track = 1
                ref_cond = ref61
            else:
                pool_p = peers_diff_obj if peers_diff_obj else peers_same_int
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

            # L1
            if track in (0, 2):
                t1 = _rand_unit_vec(rng) * float(rng.uniform(0.002, 0.006))
                R1 = _rand_rot_mat(float(rng.uniform(2.0, 6.0)), rng)
                o1 = float(rng.uniform(-0.05, 0.05))
                pf_1, cs_1 = _pert_rigid(trans_vec=t1, rot_mat=R1, open_alpha=o1)
                l2_t_lo, l2_t_hi = 0.012, 0.028
                l2_r_lo, l2_r_hi = 12.0, 28.0
            else:
                pf_1, cs_1 = _sample_phys_l1()
                # Start L2 cleanly outside the physical tolerance ball so L1b < L2 is never inverted
                l2_t_lo, l2_t_hi = 0.016, 0.032
                l2_r_lo, l2_r_hi = 16.0, 32.0

            # L2..L4: 4-way progressive 3D misalignment funnel
            if pert_mode == 0:
                pf_2, cs_2 = _pert_rigid(
                    trans_vec=_rand_unit_vec(rng) * float(rng.uniform(l2_t_lo, l2_t_hi)),
                    rot_mat=_rand_rot_mat(float(rng.uniform(l2_r_lo, l2_r_hi)), rng),
                    open_alpha=float(rng.uniform(0.10, 0.25)),
                )
                pf_3, cs_3 = _pert_rigid(
                    trans_vec=_rand_unit_vec(rng) * float(rng.uniform(0.034, 0.062)),
                    rot_mat=_rand_rot_mat(float(rng.uniform(34.0, 62.0)), rng),
                    open_alpha=float(rng.uniform(0.25, 0.50)),
                )
                pf_4, cs_4 = _pert_rigid(
                    trans_vec=_rand_unit_vec(rng) * float(rng.uniform(0.070, 0.125)),
                    rot_mat=_rand_rot_mat(float(rng.uniform(70.0, 122.0)), rng),
                    open_alpha=float(rng.uniform(0.50, 0.85)),
                )
            elif pert_mode == 1:
                # Pure approach trajectory (consistent direction + progressive finger opening)
                d_dir = _rand_unit_vec(rng)
                pf_2, cs_2 = _pert_rigid(
                    trans_vec=d_dir * float(rng.uniform(l2_t_lo, l2_t_hi)),
                    open_alpha=float(rng.uniform(0.08, 0.20)),
                )
                pf_3, cs_3 = _pert_rigid(
                    trans_vec=d_dir * float(rng.uniform(0.034, 0.062)),
                    open_alpha=float(rng.uniform(0.20, 0.42)),
                )
                pf_4, cs_4 = _pert_rigid(
                    trans_vec=d_dir * float(rng.uniform(0.070, 0.125)),
                    open_alpha=float(rng.uniform(0.42, 0.72)),
                )
            elif pert_mode == 2:
                # Pure 3D rotation at contact pivot (0 translation, 0 finger opening)
                pf_2, cs_2 = _pert_rigid(rot_mat=_rand_rot_mat(float(rng.uniform(l2_r_lo + 2.0, l2_r_hi + 2.0)), rng))
                pf_3, cs_3 = _pert_rigid(rot_mat=_rand_rot_mat(float(rng.uniform(36.0, 66.0)), rng))
                pf_4, cs_4 = _pert_rigid(rot_mat=_rand_rot_mat(float(rng.uniform(74.0, 125.0)), rng))
            else:
                # Pure 3D translation (minimal rotation -> sharp spatial funnel down to 0cm)
                d_dir = _rand_unit_vec(rng)
                pf_2, cs_2 = _pert_rigid(
                    trans_vec=d_dir * float(rng.uniform(l2_t_lo, l2_t_hi)),
                    rot_mat=_rand_rot_mat(float(rng.uniform(0.0, 5.0)), rng),
                )
                pf_3, cs_3 = _pert_rigid(
                    trans_vec=d_dir * float(rng.uniform(0.034, 0.062)),
                    rot_mat=_rand_rot_mat(float(rng.uniform(0.0, 8.0)), rng),
                )
                pf_4, cs_4 = _pert_rigid(
                    trans_vec=d_dir * float(rng.uniform(0.070, 0.125)),
                    rot_mat=_rand_rot_mat(float(rng.uniform(0.0, 12.0)), rng),
                )

            # L5: 5 realistic semantic hard negative types
            if li in (0, 4):
                # Wrong-part shift toward non-affordance region (+ mild rotation)
                shift_wp = (non_aff_c - aff_c) + _rand_unit_vec(rng) * float(rng.uniform(0.0, 0.015))
                if shift_wp.norm().item() < 0.045:
                    shift_wp = _rand_unit_vec(rng) * float(rng.uniform(0.075, 0.105))
                R5 = _rand_rot_mat(float(rng.uniform(0.0, 50.0)), rng)
                pf_5, cs_5 = _pert_rigid(trans_vec=shift_wp, rot_mat=R5, open_alpha=0.0)
            elif li in (1, 5):
                # Large dorsal / 140-180 deg orientation flip
                R5 = _rand_rot_mat(float(rng.uniform(140.0, 180.0)), rng)
                t5 = _rand_unit_vec(rng) * float(rng.uniform(0.0, 0.015))
                pf_5, cs_5 = _pert_rigid(trans_vec=t5, rot_mat=R5, open_alpha=0.0)
            elif li == 2:
                # Finger role permutation
                dp = DIGIT_PERMS[int(rng.integers(0, len(DIGIT_PERMS)))]
                pf_p, cs_p = _permute_finger_roles(pf0.unsqueeze(0), cs0.unsqueeze(0), dp)
                pf_5, cs_5 = pf_p[0], cs_p[0]
            elif li in (3, 7):
                # Real same-category cross-intent (or distant-pose) grasp from the 318 REAL pool!
                pool = same_cat_diff_int if same_cat_diff_int else (same_cat_dist if same_cat_dist else cross_cat_dist)
                if pool:
                    pick_j = pool[int(rng.integers(0, len(pool)))]
                    pf_5, cs_5 = records[pick_j]["pf0"], records[pick_j]["cs0"]
                else:
                    R5 = _rand_rot_mat(float(rng.uniform(150.0, 180.0)), rng)
                    pf_5, cs_5 = _pert_rigid(trans_vec=(non_aff_c - aff_c) * 0.8, rot_mat=R5)
            else:
                # li == 6: Large right-part wrong-orientation negative (85-135 deg)
                R5 = _rand_rot_mat(float(rng.uniform(85.0, 135.0)), rng)
                t5 = _rand_unit_vec(rng) * float(rng.uniform(0.0, 0.018))
                pf_5, cs_5 = _pert_rigid(trans_vec=t5, rot_mat=R5, open_alpha=0.0)

            l_fields.append(torch.stack([pf0, pf_1, pf_2, pf_3, pf_4, pf_5], dim=0).half())
            l_sums.append(torch.stack([cs0, cs_1, cs_2, cs_3, cs_4, cs_5], dim=0))
            l_refs.append(ref_cond)
            l_cat_ids.append(cat_id)
            l_intent_ids.append(intent_id)
            l_bucket_ids.append(cat_id * len(ALL_4_INTENTS) + intent_id)
            l_src_ids.append(ri)
            l_is_val.append(is_val)
            l_track.append(track)

        if (ri + 1) % 60 == 0 or (ri + 1) == n_rec:
            print(f"  [{ri+1:3d}/{n_rec}] ladders={len(l_fields)} ({time.time()-t0:.1f}s)", flush=True)

    # Carry over curated RL 20-mode REAL-only single-frame pools + build real-only K-medoids (optional ablation)
    sr4_cache = torch.load(args.sr4_cache, map_location="cpu", weights_only=False)
    rl_exp_ref61 = sr4_cache["rl_exp_ref_61d"].float()
    rl_exp_mids = sr4_cache["rl_exp_mode_ids"].long()
    n_rl_modes = len(sr4_cache["rl_modes"])
    real_kmedoids = []
    for mid in range(n_rl_modes):
        idx_m = (rl_exp_mids == mid).nonzero(as_tuple=False).squeeze(-1)
        if idx_m.numel() > 0:
            real_kmedoids.append(_select_k_medoids(rl_exp_ref61[idx_m], k=4, anchor_idx=0))
        else:
            real_kmedoids.append(sr4_cache["rl_anchor_ref61"][mid:mid+1].expand(4, -1).clone())

    n_val_l = sum(l_is_val)
    out_payload = {
        "categories": list(SEEN_10_CATS),
        "intents": list(ALL_4_INTENTS),
        "fields": torch.stack(l_fields, dim=0),                  # (N, 6, 128, 20) fp16
        "sums": torch.stack(l_sums, dim=0),                      # (N, 6, 39) fp32
        "refs_61": torch.stack(l_refs, dim=0),                   # (N, 61) fp32
        "cat_ids": torch.tensor(l_cat_ids, dtype=torch.long),
        "intent_ids": torch.tensor(l_intent_ids, dtype=torch.long),
        "bucket_ids": torch.tensor(l_bucket_ids, dtype=torch.long),
        "src_ids": torch.tensor(l_src_ids, dtype=torch.long),
        "is_val": torch.tensor(l_is_val, dtype=torch.bool),
        "track": torch.tensor(l_track, dtype=torch.long),
        "n_real_base_grasps": n_rec,
        "zero_virtual_leakage": True,
        # Clean RL 20-mode REAL-only single-ref metadata (for drop-in OnlineCAMPRunner packaging)
        "rl_modes": sr4_cache["rl_modes"],
        "rl_exp_fields": sr4_cache["rl_exp_fields"],
        "rl_exp_summaries": sr4_cache["rl_exp_summaries"],
        "rl_exp_ref_61d": sr4_cache["rl_exp_ref_61d"],
        "rl_exp_mode_ids": sr4_cache["rl_exp_mode_ids"],
        "rl_anchor_proto39": sr4_cache["rl_anchor_proto39"],
        "rl_anchor_ref61": sr4_cache["rl_anchor_ref61"],
        "rl_real_kmedoids_61d": torch.stack(real_kmedoids, dim=0),  # (20, 4, 61) real-only optional ablation
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_payload, out_path)
    tc = collections.Counter(l_track)
    print(
        f"[energy_v3_ladder] Saved {len(l_fields)} ladders (train={len(l_fields)-n_val_l}, val={n_val_l}, "
        f"tracks={{0_rigid:{tc[0]}, 1_phys3d:{tc[1]}, 2_real_peer:{tc[2]}}}) -> {out_path} "
        f"({out_path.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
