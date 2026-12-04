#!/usr/bin/env python3
"""Build a 3D-perturbed multi-scale L0-L5 ladder dataset from OakInk (10 seen categories ONLY)
for training a unified single-scalar Contrastive Grasp Energy Scorer E_theta(x | r).

Key properties:
  - Strictly uses ONLY the 10 seen categories (zero leakage from the 23 unseen categories).
  - Never averages multi-modal experts into a blurred prototype for conditioning:
    conditions every ladder on a REAL individual single-frame 61D ref r (50% self, 50% cross-instance peer).
  - Generates physically consistent 3D perturbations directly in MANO pose + SE(3) space before
    extracting (20D point_field, 39D summary) -> zero feature-space off-manifold shortcuts.
  - Also extracts un-averaged K-medoid multi-refs per curated RL mode (for Soft-Min multimodal RL scoring).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/szc/work/graspcalculator")

from graspcalc.hands import HandState, MANOHand, mirror
from graspcalc.oakink import load_real_grasps, load_virtual_grasps, stack
from graspcalc.paths import MANO_ROOT, OAKBASE_DIR, SHAPE_DIR
from graspcalc.object_centric_amp import (
    GEOM_SUM_DIM,
    POINT_FIELD_DIM_UNIV,
    REF_GEOM_DIM,
    SURF_SIG_DIM,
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


def _rand_rot_mat(angle_deg: float, rng: np.random.Generator) -> torch.Tensor:
    """Random 3D rotation matrix of exact angle `angle_deg` around a uniform unit axis."""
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
    """Greedy farthest-point medoid selection over real un-averaged 61D refs (returns (k, 61))."""
    n = refs_61.shape[0]
    if n == 0:
        return torch.zeros(k, REF_GEOM_DIM, dtype=torch.float32)
    chosen = [int(anchor_idx) % n]
    while len(chosen) < k and len(chosen) < n:
        c_t = refs_61[chosen]  # (C, 61)
        # Pairwise L2 in 61D to pick diverse genuine medoids
        dists = torch.cdist(refs_61, c_t).min(dim=1).values
        dists[chosen] = -1.0
        nxt = int(dists.argmax().item())
        if dists[nxt].item() < 1e-4:
            break
        chosen.append(nxt)
    while len(chosen) < k:
        chosen.append(chosen[len(chosen) % len(chosen)])
    return refs_61[chosen].clone()


def _extract_mano_perturbed(
    mano: MANOHand,
    pose: torch.Tensor,       # (1, 48)
    shape: torch.Tensor,      # (1, 10)
    tsl: torch.Tensor,        # (1, 3)
    R_c: torch.Tensor,        # (3, 3)
    t_c: torch.Tensor,        # (3,)
    sym_ax: int,
    op: torch.Tensor,         # (1, 128, 3)
    on: torch.Tensor,         # (1, 128, 3)
    af: torch.Tensor,         # (1, 128)
    ex: torch.Tensor,         # (1, 3)
    flip_rx180: bool,
    pivot: torch.Tensor,      # (3,)
    *,
    trans_vec: torch.Tensor | None = None,
    rot_mat: torch.Tensor | None = None,
    open_alpha: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Perturb MANO finger curl + SE(3) in canonical 3D space and extract consistent (pf, cs, phys)."""
    p_mod = pose.clone()
    if abs(open_alpha) > 1e-4:
        # Interpolate 45 finger joints toward flat open pose (0) or slightly tighter curl (<0)
        p_mod[:, 3:48] = p_mod[:, 3:48] * float(1.0 - open_alpha)
    with torch.no_grad():
        s_r = mano(p_mod, shape, tsl)
        s_c = _transform_hand(s_r, R_c, t_c)
        s_l = mirror(s_c, axis=sym_ax)
        if flip_rx180:
            Rr = _rot_axis_deg("x", 180.0, torch.device("cpu"))
            s_l = _transform_hand(s_l, Rr)
        if rot_mat is not None or trans_vec is not None:
            Rm = torch.eye(3) if rot_mat is None else rot_mat
            s_l = _transform_hand(s_l, Rm, t=trans_vec, pivot=pivot)
        out = extract_object_centric_interaction(
            hand=s_l,
            sign=-1.0,
            obj_canon_pts=op,
            obj_canon_nrm=on,
            aff_mask=af,
            obj_extents=ex,
            intent_code=None,
            include_normals=True,
        )
    return out["point_field"][0], out["summary_39d"][0], float(out["phys_valid"][0].item())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(FULL_MANIFEST))
    ap.add_argument("--multi_index", default=str(MULTI_INDEX))
    ap.add_argument(
        "--out",
        default="/home/szc/work/graspcalculator/refs_camp_by_cat/grasp_energy_ladder_dataset.pt",
    )
    ap.add_argument("--max_base_per_mode", type=int, default=36)
    ap.add_argument("--ladders_per_base", type=int, default=5)
    ap.add_argument("--min_ladders_per_mode", type=int, default=80)
    ap.add_argument("--k_medoids", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    cpu = torch.device("cpu")

    manifest = json.loads(Path(args.manifest).read_text())
    clouds = torch.load(manifest["clouds_pt"], map_location="cpu", weights_only=False)
    multi_idx = json.loads(Path(args.multi_index).read_text())

    asset_db: dict[str, dict] = {}
    for i, a in enumerate(manifest["assets"]):
        asset_db[a["obj_id"]] = {
            "T_canon": torch.tensor(a["T_canon"], dtype=torch.float32),
            "points": clouds["points"][i].float(),
            "normals": clouds["normals"][i].float(),
            "part_ids": clouds["part_ids"][i].long(),
            "part_names": list(a["part_names"]),
            "extents": clouds["extents"][i].float(),
            "category": a["category"],
        }

    print(f"[energy_ladder] Loaded {len(asset_db)} canonical assets; loading OakInk MANO grasps...", flush=True)
    mano = MANOHand(MANO_ROOT, side="right", device="cpu")
    real_grasps = load_real_grasps(SHAPE_DIR)
    virt_grasps = load_virtual_grasps(SHAPE_DIR, real_grasps)
    all_grasps = real_grasps + virt_grasps
    by_key = {f"{g['obj_id']}/{g['gid']}": g for g in real_grasps}
    real_set = {id(g) for g in real_grasps}
    by_cat: dict[str, list[dict]] = {}
    for g in all_grasps:
        by_cat.setdefault(g["cat"], []).append(g)

    idx128 = torch.linspace(0, 255, 128, dtype=torch.long)

    # First pass: collect clean base records per mode across the 20 curated modes (10 seen categories ONLY)
    mode_records: list[list[dict]] = []
    mode_other_pool: list[list[dict]] = []  # Cross-intent grasps on same category for L5 semantic negs
    modes_meta: list[dict] = []
    mode_ref_61d_list: list[torch.Tensor] = []
    mode_multi_refs_list: list[torch.Tensor] = []
    mode_protos_39_list: list[torch.Tensor] = []

    for mid, ref_entry in enumerate(multi_idx["refs"]):
        cat = ref_entry["category"]
        mname = ref_entry["name"]
        mode_tag = ref_entry["mode"]
        aff_parts = list(ref_entry["afford_parts"])
        anchor_key = ref_entry["ref"]
        sym_ax = 1 if cat == "fryingpan" else 2
        mv = torch.ones(3, dtype=torch.float32)
        mv[sym_ax] = -1.0

        anchor_oid = anchor_key.split("/")[0]
        if anchor_oid not in asset_db:
            fb = _load_fallback_canonical_asset(cat, anchor_oid, aff_parts)
            if fb is not None:
                asset_db[anchor_oid] = fb

        target_intents = ("use",) if mode_tag == "use" else ("handover", "liftup", "hold")
        cands = [
            g for g in by_cat.get(cat, [])
            if g["obj_id"] in asset_db and g.get("intent") in target_intents
        ]
        cands_real = [g for g in cands if id(g) in real_set]
        cands_virt = [g for g in cands if id(g) not in real_set]
        if len(cands_virt) > 100:
            pick_v = rng.choice(len(cands_virt), size=100, replace=False)
            cands_virt = [cands_virt[i] for i in pick_v]

        pool_gs = []
        if anchor_key in by_key:
            pool_gs.append(by_key[anchor_key])
        for g in cands_real + cands_virt:
            if anchor_key in by_key and g["obj_id"] == anchor_oid and g["gid"] == by_key[anchor_key]["gid"]:
                continue
            pool_gs.append(g)

        def _extract_item(g_item: dict):
            ainfo = asset_db[g_item["obj_id"]]
            pnames = ainfo["part_names"]
            hit_pis = [pi for pi, pn in enumerate(pnames) if pn in aff_parts]
            if not hit_pis:
                return None
            pids = ainfo["part_ids"]
            amask_full = torch.zeros_like(pids, dtype=torch.float32)
            for pi in hit_pis:
                amask_full = torch.where(pids == pi, torch.ones_like(amask_full), amask_full)
            if amask_full.sum().item() < 4:
                return None
            T_c = ainfo["T_canon"]
            R_c, t_c = T_c[:3, :3], T_c[:3, 3]
            op = (ainfo["points"][idx128] * mv).unsqueeze(0)
            on = (ainfo["normals"][idx128] * mv).unsqueeze(0)
            af = amask_full[idx128].unsqueeze(0)
            ex = ainfo["extents"].unsqueeze(0)
            pose = stack("pose", [g_item])
            shape = stack("shape", [g_item])
            tsl = stack("tsl", [g_item])

            pf0, cs0, phys0 = _extract_mano_perturbed(
                mano, pose, shape, tsl, R_c, t_c, sym_ax, op, on, af, ex,
                flip_rx180=False, pivot=torch.zeros(3),
            )
            flipped = False
            if cat in RX180_TABLETOP_CATS and float(cs0[32].item()) > 0.0:
                Rr = _rot_axis_deg("x", 180.0, cpu)
                op_f = op @ Rr.T
                on_f = on @ Rr.T
                pf0, cs0, phys0 = _extract_mano_perturbed(
                    mano, pose, shape, tsl, R_c, t_c, sym_ax, op_f, on_f, af, ex,
                    flip_rx180=True, pivot=torch.zeros(3),
                )
                op, on = op_f, on_f
                flipped = True

            surf0 = extract_surface_normal_signature(pf0.unsqueeze(0))[0]
            ref61 = torch.cat([cs0[:GEOM_SUM_DIM], surf0], dim=-1)
            am_pts = op[0, af[0] > 0.5]
            om_pts = op[0, af[0] <= 0.5]
            aff_c = am_pts.mean(dim=0) if am_pts.numel() > 0 else op[0].mean(dim=0)
            non_aff_c = om_pts.mean(dim=0) if om_pts.numel() > 0 else (-aff_c)
            pur0 = float(cs0[33].item())
            return {
                "obj_id": g_item["obj_id"],
                "cat": cat,
                "mode_id": mid,
                "pose": pose,
                "shape": shape,
                "tsl": tsl,
                "R_c": R_c,
                "t_c": t_c,
                "sym_ax": sym_ax,
                "flip_rx180": flipped,
                "op": op,
                "on": on,
                "af": af,
                "ex": ex,
                "aff_c": aff_c,
                "non_aff_c": non_aff_c,
                "pf": pf0,
                "cs": cs0,
                "surf": surf0,
                "ref61": ref61,
                "phys": phys0,
                "pur": pur0,
            }

        anchor_rec = _extract_item(pool_gs[0])
        if anchor_rec is None:
            raise RuntimeError(f"Failed anchor extraction for {mname} ({anchor_key})")
        anchor_act = anchor_rec["cs"][18:24]
        anchor_wmu = anchor_rec["cs"][0:18].reshape(6, 3)
        anchor_x = float((anchor_wmu[:, 0].sum() / anchor_act.sum().clamp(min=1e-4)).item())

        sibling_ref = multi_idx["refs"][mid + 1 if mid % 2 == 0 else mid - 1]
        same_aff_as_sibling = (
            sibling_ref["category"] == cat
            and sorted(sibling_ref["afford_parts"]) == sorted(aff_parts)
        )
        max_dx = 0.28 if same_aff_as_sibling else 0.75

        kept: list[dict] = [anchor_rec]
        for g_item in pool_gs[1:]:
            rec = _extract_item(g_item)
            if rec is None:
                continue
            act0 = rec["cs"][18:24]
            wmu0 = rec["cs"][0:18].reshape(6, 3)
            cx0 = float((wmu0[:, 0].sum() / act0.sum().clamp(min=1e-4)).item())
            if rec["pur"] < 0.35 or float(act0.max().item()) < 0.35 or rec["phys"] < 0.25:
                continue
            if abs(cx0 - anchor_x) > max_dx:
                continue
            if cat not in RX180_TABLETOP_CATS and float(rec["cs"][32].item()) > 0.55:
                continue
            kept.append(rec)

        # Diversify across object instances if > max_base_per_mode
        if len(kept) > args.max_base_per_mode:
            # Always keep anchor_rec (index 0), stratify rest across obj_ids
            rest = kept[1:]
            by_oid: dict[str, list[dict]] = {}
            for r in rest:
                by_oid.setdefault(r["obj_id"], []).append(r)
            selected = [kept[0]]
            oid_keys = list(by_oid.keys())
            rng.shuffle(oid_keys)
            ptr = {k: 0 for k in oid_keys}
            while len(selected) < args.max_base_per_mode:
                progressed = False
                for ok in oid_keys:
                    if ptr[ok] < len(by_oid[ok]) and len(selected) < args.max_base_per_mode:
                        selected.append(by_oid[ok][ptr[ok]])
                        ptr[ok] += 1
                        progressed = True
                if not progressed:
                    break
            kept = selected

        # Un-averaged K-medoid refs + anchor real ref (NO blurred averaging!)
        all_r61 = torch.stack([r["ref61"] for r in kept], dim=0)
        k_meds = _select_k_medoids(all_r61, k=args.k_medoids, anchor_idx=0)
        mode_multi_refs_list.append(k_meds)
        mode_ref_61d_list.append(kept[0]["ref61"].clone())
        mode_protos_39_list.append(kept[0]["cs"].clone())

        # Also extract up to 24 other-intent grasps on same category as semantic L5 negatives
        other_gs = [
            g for g in by_cat.get(cat, [])
            if g["obj_id"] in asset_db and g.get("intent") not in target_intents
        ]
        other_recs: list[dict] = []
        if other_gs:
            pick_o = rng.choice(len(other_gs), size=min(24, len(other_gs)), replace=False)
            for oi in pick_o:
                ro = _extract_item(other_gs[int(oi)])
                if ro is not None:
                    other_recs.append(ro)

        mode_records.append(kept)
        mode_other_pool.append(other_recs)
        modes_meta.append({
            "mode_id": mid,
            "name": mname,
            "category": cat,
            "mode": mode_tag,
            "afford_parts": aff_parts,
            "ref": anchor_key,
            "n_base_kept": len(kept),
        })
        print(
            f"  [{mid:2d}] {mname:32s} base_kept={len(kept):2d} "
            f"| unique_objs={len({r['obj_id'] for r in kept}):2d} | other_intent={len(other_recs):2d}",
            flush=True,
        )

    # Second pass: build complete 6-level 3D physical perturbation ladders (L0..L5)
    # Shape of saved dataset:
    #   fields:   (N_ladders, 6, 128, 20) float16 (compact!)
    #   sums:     (N_ladders, 6, 39)      float32
    #   refs_61:  (N_ladders, 61)         float32
    #   mode_ids: (N_ladders,)            long
    #   is_val:   (N_ladders,)            bool (held-out object instances per mode!)
    l_fields: list[torch.Tensor] = []
    l_sums: list[torch.Tensor] = []
    l_refs: list[torch.Tensor] = []
    l_mids: list[int] = []
    l_is_val: list[bool] = []
    l_peer_flags: list[bool] = []

    num_modes = len(mode_records)
    print(f"\n[energy_ladder] Generating 3D L0-L5 ladders ({args.ladders_per_base} per base grasp)...", flush=True)

    for mid in range(num_modes):
        recs = mode_records[mid]
        sib_mid = mid + 1 if mid % 2 == 0 else mid - 1
        sib_recs = mode_records[sib_mid] if 0 <= sib_mid < num_modes else []
        other_recs = mode_other_pool[mid]

        # Hold out ~15% of object IDs (never index 0 anchor) for strict unseen-instance validation
        unique_oids = list(dict.fromkeys(r["obj_id"] for r in recs))
        val_oids: set[str] = set()
        if len(unique_oids) >= 3:
            n_val_o = max(1, int(round(0.18 * len(unique_oids))))
            val_oids = set(unique_oids[-n_val_o:])

        # Precompute pairwise 61D distance inside mode for clean same-cluster peer pairing
        cs_m = torch.stack([r["cs"] for r in recs], dim=0)
        sf_m = torch.stack([r["surf"] for r in recs], dim=0)
        n_m = len(recs)
        d_mat = torch.zeros(n_m, n_m)
        for i in range(n_m):
            d_mat[i] = paired_grasp_manifold_distance(
                cs_m, sf_m, cs_m[i:i+1].expand(n_m, -1), sf_m[i:i+1].expand(n_m, -1)
            )

        # Guarantee even tiny modes (e.g. wrench/pincer/knife__handover) get >= min_ladders_per_mode diverse ladders
        lpb_mode = max(int(args.ladders_per_base), int(np.ceil(args.min_ladders_per_mode / max(1, n_m))))

        for bi, rec in enumerate(recs):
            is_val = (rec["obj_id"] in val_oids) if val_oids else (bi >= max(1, int(0.85 * n_m)))

            # Find close same-cluster peers (prefer different obj_id for cross-instance zero-shot transfer!)
            peers_diff_obj = [
                j for j in range(n_m)
                if j != bi and recs[j]["obj_id"] != rec["obj_id"] and d_mat[bi, j].item() < 0.72
            ]
            peers_any = [
                j for j in range(n_m)
                if j != bi and d_mat[bi, j].item() < 0.65
            ]

            for li in range(lpb_mode):
                # 60% cross-instance peer ref (teaches zero-shot cross-object generalization);
                # 40% self-ref (anchors exact 0cm/0deg basin & strict L0<L1<L2<L3<L4<L5 ordering).
                # Global SO(3) equivariance is applied on-the-fly on GPU during training to BOTH self & peer!
                use_peer = (li % 5 in (1, 2, 3)) and (len(peers_diff_obj) > 0 or len(peers_any) > 0)
                R_g = None
                op_u, on_u = rec["op"], rec["on"]
                aff_c_u, non_aff_c_u = rec["aff_c"], rec["non_aff_c"]
                pf_0, cs_0 = rec["pf"], rec["cs"]
                if use_peer:
                    pool_p = peers_diff_obj if peers_diff_obj else peers_any
                    d_p = np.array([float(d_mat[bi, j].item()) for j in pool_p], dtype=np.float64)
                    w_p = np.exp(-2.0 * d_p)
                    w_p /= w_p.sum()
                    p_idx = int(rng.choice(pool_p, p=w_p))
                    ref61 = recs[p_idx]["ref61"]
                else:
                    ref61 = rec["ref61"]

                def _pert(trans_vec=None, rot_mat=None, open_alpha=0.0):
                    p_mod = rec["pose"].clone()
                    if abs(open_alpha) > 1e-4:
                        p_mod[:, 3:48] = p_mod[:, 3:48] * float(1.0 - open_alpha)
                    with torch.no_grad():
                        s_r = mano(p_mod, rec["shape"], rec["tsl"])
                        s_l = mirror(_transform_hand(s_r, rec["R_c"], rec["t_c"]), axis=rec["sym_ax"])
                        if rec["flip_rx180"]:
                            s_l = _transform_hand(s_l, _rot_axis_deg("x", 180.0, cpu))
                        if rot_mat is not None or trans_vec is not None:
                            Rm = torch.eye(3) if rot_mat is None else rot_mat
                            s_l = _transform_hand(s_l, Rm, t=trans_vec, pivot=aff_c_u)
                        out = extract_object_centric_interaction(
                            hand=s_l, sign=-1.0, obj_canon_pts=op_u, obj_canon_nrm=on_u,
                            aff_mask=rec["af"], obj_extents=rec["ex"], intent_code=None, include_normals=True,
                        )
                    return out["point_field"][0], out["summary_39d"][0]

                # L1: Tight cross-embodiment micro-jitter ball (0.2-0.6 cm, 2-6 deg, +-5% curl)
                t1 = _rand_unit_vec(rng) * float(rng.uniform(0.002, 0.006))
                R1 = _rand_rot_mat(float(rng.uniform(2.0, 6.0)), rng)
                o1 = float(rng.uniform(-0.05, 0.05))
                pf_1, cs_1 = _pert(trans_vec=t1, rot_mat=R1, open_alpha=o1)

                # L2..L4: Mix joint (25%), pure-approach trans+open (25%), pure-rot (25%), pure-trans (25%)
                # so single-factor 2cm->0cm and 20deg->0deg approaches have crisp non-saturating gradients!
                pert_mode = (bi * lpb_mode + li) % 4
                if pert_mode == 0:
                    # Joint multi-axis misalignment
                    pf_2, cs_2 = _pert(
                        trans_vec=_rand_unit_vec(rng) * float(rng.uniform(0.012, 0.028)),
                        rot_mat=_rand_rot_mat(float(rng.uniform(12.0, 28.0)), rng),
                        open_alpha=float(rng.uniform(0.10, 0.25)),
                    )
                    pf_3, cs_3 = _pert(
                        trans_vec=_rand_unit_vec(rng) * float(rng.uniform(0.032, 0.060)),
                        rot_mat=_rand_rot_mat(float(rng.uniform(32.0, 60.0)), rng),
                        open_alpha=float(rng.uniform(0.25, 0.50)),
                    )
                    pf_4, cs_4 = _pert(
                        trans_vec=_rand_unit_vec(rng) * float(rng.uniform(0.068, 0.125)),
                        rot_mat=_rand_rot_mat(float(rng.uniform(68.0, 120.0)), rng),
                        open_alpha=float(rng.uniform(0.50, 0.85)),
                    )
                elif pert_mode == 1:
                    # Pure approach trajectory (consistent direction, progressive distance + finger opening)
                    d_dir = _rand_unit_vec(rng)
                    pf_2, cs_2 = _pert(
                        trans_vec=d_dir * float(rng.uniform(0.012, 0.028)),
                        open_alpha=float(rng.uniform(0.08, 0.20)),
                    )
                    pf_3, cs_3 = _pert(
                        trans_vec=d_dir * float(rng.uniform(0.032, 0.060)),
                        open_alpha=float(rng.uniform(0.20, 0.40)),
                    )
                    pf_4, cs_4 = _pert(
                        trans_vec=d_dir * float(rng.uniform(0.068, 0.125)),
                        open_alpha=float(rng.uniform(0.40, 0.70)),
                    )
                elif pert_mode == 2:
                    # Pure 3D rotation at contact pivot (0 cm translation, 0 open)
                    pf_2, cs_2 = _pert(rot_mat=_rand_rot_mat(float(rng.uniform(14.0, 30.0)), rng))
                    pf_3, cs_3 = _pert(rot_mat=_rand_rot_mat(float(rng.uniform(34.0, 65.0)), rng))
                    pf_4, cs_4 = _pert(rot_mat=_rand_rot_mat(float(rng.uniform(72.0, 125.0)), rng))
                else:
                    # Pure 3D translation (minimal rotation/open -> sharp spatial funnel down to 0cm)
                    d_dir = _rand_unit_vec(rng)
                    pf_2, cs_2 = _pert(
                        trans_vec=d_dir * float(rng.uniform(0.012, 0.028)),
                        rot_mat=_rand_rot_mat(float(rng.uniform(0.0, 5.0)), rng),
                    )
                    pf_3, cs_3 = _pert(
                        trans_vec=d_dir * float(rng.uniform(0.032, 0.060)),
                        rot_mat=_rand_rot_mat(float(rng.uniform(0.0, 8.0)), rng),
                    )
                    pf_4, cs_4 = _pert(
                        trans_vec=d_dir * float(rng.uniform(0.068, 0.125)),
                        rot_mat=_rand_rot_mat(float(rng.uniform(0.0, 12.0)), rng),
                    )

                # L5: Semantic hard negative (cycle across 4 realistic semantic failure types!)
                neg_type = (bi * lpb_mode + li) % 4
                if neg_type == 0:
                    shift_wp = (non_aff_c_u - aff_c_u) + _rand_unit_vec(rng) * float(rng.uniform(0.0, 0.015))
                    if shift_wp.norm().item() < 0.04:
                        shift_wp = _rand_unit_vec(rng) * 0.08
                    R5 = _rand_rot_mat(float(rng.uniform(0.0, 45.0)), rng)
                    pf_5, cs_5 = _pert(trans_vec=shift_wp, rot_mat=R5, open_alpha=0.0)
                elif neg_type == 1:
                    R5 = _rand_rot_mat(float(rng.uniform(140.0, 180.0)), rng)
                    t5 = _rand_unit_vec(rng) * float(rng.uniform(0.0, 0.015))
                    pf_5, cs_5 = _pert(trans_vec=t5, rot_mat=R5, open_alpha=0.0)
                elif neg_type == 2:
                    perm = [4, 3, 2, 1, 0] if rng.random() < 0.5 else [2, 3, 4, 0, 1]
                    pf_5, cs_5 = _permute_finger_roles(pf_0, cs_0, perm)
                else:
                    picked = None
                    if R_g is None:
                        cand_pool = sib_recs + other_recs
                        if cand_pool:
                            order = rng.permutation(len(cand_pool))
                            for ci in order[:20]:
                                cr = cand_pool[int(ci)]
                                d_sem = float(paired_grasp_manifold_distance(
                                    cr["cs"].unsqueeze(0), cr["surf"].unsqueeze(0),
                                    ref61[:GEOM_SUM_DIM].unsqueeze(0), ref61[GEOM_SUM_DIM:].unsqueeze(0),
                                ).item())
                                if d_sem > 0.55:
                                    picked = cr
                                    break
                    if picked is not None:
                        pf_5, cs_5 = picked["pf"], picked["cs"]
                    else:
                        R5 = _rand_rot_mat(float(rng.uniform(155.0, 180.0)), rng)
                        shift_wp = (non_aff_c_u - aff_c_u) * 0.7
                        pf_5, cs_5 = _pert(trans_vec=shift_wp, rot_mat=R5, open_alpha=0.0)

                l_fields.append(torch.stack([pf_0, pf_1, pf_2, pf_3, pf_4, pf_5], dim=0).half())
                l_sums.append(torch.stack([cs_0, cs_1, cs_2, cs_3, cs_4, cs_5], dim=0))
                l_refs.append(ref61)
                l_mids.append(mid)
                l_is_val.append(is_val)
                l_peer_flags.append(use_peer)

    # Also build deterministic 12cm -> 0cm & 90deg -> 0deg approach sweep benchmarks on 10 representative real objects!
    print("[energy_ladder] Building deterministic 12cm->0cm & 90deg->0deg approach sweep test set...", flush=True)
    sweep_dists = [0.12, 0.10, 0.08, 0.06, 0.04, 0.03, 0.02, 0.015, 0.010, 0.005, 0.000]
    sweep_angles = [90.0, 75.0, 60.0, 45.0, 30.0, 20.0, 12.0, 6.0, 0.0]
    sw_t_pf, sw_t_cs, sw_t_phys, sw_t_ref, sw_t_names = [], [], [], [], []
    sw_r_pf, sw_r_cs, sw_r_phys, sw_r_ref = [], [], [], []

    # Use anchor grasp of each of the 20 modes (approaching along outward palm/object normal direction!)
    for mid in range(num_modes):
        rec = mode_records[mid][0]
        # Approach axis: from affordance centroid toward wrist (natural hand approach direction!)
        with torch.no_grad():
            s_r0 = mano(rec["pose"], rec["shape"], rec["tsl"])
            s_l0 = mirror(_transform_hand(s_r0, rec["R_c"], rec["t_c"]), axis=rec["sym_ax"])
            if rec["flip_rx180"]:
                s_l0 = _transform_hand(s_l0, _rot_axis_deg("x", 180.0, cpu))
            approach_dir = s_l0.wrist[0] - rec["aff_c"]
            if approach_dir.norm().item() < 1e-3:
                approach_dir = torch.tensor([0.0, 0.0, 1.0])
            else:
                approach_dir = approach_dir / approach_dir.norm()

        row_pf, row_cs, row_ph = [], [], []
        for dm in sweep_dists:
            # Open fingers gradually as hand backs away (realistic reaching-to-grasp motion!)
            open_a = min(0.65, dm / 0.12 * 0.65)
            pf_d, cs_d, ph_d = _extract_mano_perturbed(
                mano, rec["pose"], rec["shape"], rec["tsl"], rec["R_c"], rec["t_c"], rec["sym_ax"],
                rec["op"], rec["on"], rec["af"], rec["ex"], rec["flip_rx180"], rec["aff_c"],
                trans_vec=approach_dir * float(dm), open_alpha=open_a,
            )
            row_pf.append(pf_d.half())
            row_cs.append(cs_d)
            row_ph.append(ph_d)
        sw_t_pf.append(torch.stack(row_pf, dim=0))
        sw_t_cs.append(torch.stack(row_cs, dim=0))
        sw_t_phys.append(torch.tensor(row_ph, dtype=torch.float32))
        sw_t_ref.append(rec["ref61"])
        sw_t_names.append(modes_meta[mid]["name"])

        # Pure rotation sweep around Z/Y axis at contact pivot (90deg -> 0deg)
        r_pf, r_cs, r_ph = [], [], []
        for deg in sweep_angles:
            R_sw = _rot_axis_deg("z", float(deg), cpu)
            pf_r, cs_r, ph_r = _extract_mano_perturbed(
                mano, rec["pose"], rec["shape"], rec["tsl"], rec["R_c"], rec["t_c"], rec["sym_ax"],
                rec["op"], rec["on"], rec["af"], rec["ex"], rec["flip_rx180"], rec["aff_c"],
                rot_mat=R_sw, open_alpha=0.0,
            )
            r_pf.append(pf_r.half())
            r_cs.append(cs_r)
            r_ph.append(ph_r)
        sw_r_pf.append(torch.stack(r_pf, dim=0))
        sw_r_cs.append(torch.stack(r_cs, dim=0))
        sw_r_phys.append(torch.tensor(r_ph, dtype=torch.float32))
        sw_r_ref.append(rec["ref61"])

    out_payload = {
        "fields": torch.stack(l_fields, dim=0),             # (N, 6, 128, 20) fp16
        "sums": torch.stack(l_sums, dim=0),                 # (N, 6, 39) fp32
        "refs_61": torch.stack(l_refs, dim=0),              # (N, 61) fp32
        "mode_ids": torch.tensor(l_mids, dtype=torch.long),
        "is_val": torch.tensor(l_is_val, dtype=torch.bool),
        "is_peer": torch.tensor(l_peer_flags, dtype=torch.bool),
        "modes": modes_meta,
        "categories": sorted(list({m["category"] for m in modes_meta})),
        "mode_ref_61d": torch.stack(mode_ref_61d_list, dim=0),           # (20, 61) real anchor medoid
        "mode_multi_refs_61d": torch.stack(mode_multi_refs_list, dim=0), # (20, K, 61) un-averaged K-medoids
        "mode_prototypes": torch.stack(mode_protos_39_list, dim=0),      # (20, 39)
        "sweep_trans": {
            "dists_m": sweep_dists,
            "fields": torch.stack(sw_t_pf, dim=0),
            "sums": torch.stack(sw_t_cs, dim=0),
            "phys": torch.stack(sw_t_phys, dim=0),
            "refs_61": torch.stack(sw_t_ref, dim=0),
            "names": sw_t_names,
        },
        "sweep_rot": {
            "angles_deg": sweep_angles,
            "fields": torch.stack(sw_r_pf, dim=0),
            "sums": torch.stack(sw_r_cs, dim=0),
            "phys": torch.stack(sw_r_phys, dim=0),
            "refs_61": torch.stack(sw_r_ref, dim=0),
            "names": sw_t_names,
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_payload, out_path)
    n_tot = len(l_mids)
    n_val = int(out_payload["is_val"].sum().item())
    n_peer = int(out_payload["is_peer"].sum().item())
    print(
        f"[energy_ladder] Saved {n_tot} ladders ({n_tot - n_val} train / {n_val} val, peer_refs={n_peer}) "
        f"-> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
