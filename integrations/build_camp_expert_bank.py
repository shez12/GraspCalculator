#!/usr/bin/env python3
"""Build universal Object-Centric cAMP expert bank & pre-warmed discriminator from OakInk.

Zero category-specific or part-name-specific tuning:
  1. Extracts 20D surface-normal-aware object-centric palmar contact fields + 39D mode prototypes
     across OakInk real + virtual functional grasps.
  2. Generates universal candidate negatives around each mode's contact pivot (medium/large SO(3)
     rotations, local translations, anatomical finger-role permutations, and cross-intent/sibling
     human grasps) and filters them solely by nearest-neighbor distance to the mode's human expert
     manifold (d_NN > tau_neg). Symmetric tools automatically keep roll invariance while asymmetric
     tools automatically reject sideways/off-facet/finger-swapped grasps.
  3. Pre-warms ObjectCentricCAMPDiscriminator (with 24D surface-normal & force-opposition signature)
     using LSGAN + expert-manifold R1 gradient penalty.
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
from graspcalc.score_parts import load_obj_oakbase, oakbase_cat, part_labels
from graspcalc.object_centric_amp import (
    POINT_FIELD_DIM_UNIV,
    ObjectCentricCAMPDiscriminator,
    apply_symmetric_camp_jitter,
    average_mode_prototypes,
    compute_camp_disc_loss,
    extract_object_centric_interaction,
    extract_surface_normal_signature,
    universal_grasp_manifold_distance,
)

FULL_MANIFEST = Path("/home/szc/data/simtoolreal_oakink_assets/manifest.json")
MULTI_INDEX = Path("/home/szc/work/graspcalculator/refs_multi_by_cat/multi_index.json")
DEFAULT_OUT = Path("/home/szc/work/graspcalculator/refs_camp_by_cat/camp_expert_bank_univ.pt")

# Tabletop canonicalization symmetry metadata (purely aligns raw mid-air OakInk grasps to +Z tabletop hemisphere)
RX180_TABLETOP_CATS = {"flashlight", "pincer", "screwdriver", "toothbrush", "wrench"}
CYL_ROLL_CATS = {"flashlight", "screwdriver"}


def _transform_hand(
    s: HandState,
    R: torch.Tensor,
    t: torch.Tensor | None = None,
    pivot: torch.Tensor | None = None,
) -> HandState:
    """Apply 3x3 proper rotation R (optionally around `pivot`) and translation `t` to HandState."""
    piv = torch.zeros(3, device=s.points.device, dtype=s.points.dtype) if pivot is None else pivot
    pts = (s.points - piv) @ R.T + piv
    wrist = (s.wrist - piv) @ R.T + piv
    fingers = {k: (v - piv) @ R.T + piv for k, v in s.fingers.items()}
    if t is not None:
        pts = pts + t
        wrist = wrist + t
        fingers = {k: v + t for k, v in fingers.items()}
    nrms = None if s.normals is None else torch.nn.functional.normalize(s.normals @ R.T, dim=-1)
    return HandState(
        points=pts,
        part_ids=s.part_ids,
        wrist=wrist,
        fingers=fingers,
        normals=nrms,
        palmar_mask=s.palmar_mask,
    )


def _rot_axis_deg(axis: str, deg: float, device: torch.device) -> torch.Tensor:
    rad = deg * np.pi / 180.0
    c, s = float(np.cos(rad)), float(np.sin(rad))
    if axis == "x":
        return torch.tensor([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], device=device, dtype=torch.float32)
    if axis == "y":
        return torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], device=device, dtype=torch.float32)
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=device, dtype=torch.float32)


def _permute_finger_roles(pf: torch.Tensor, cs: torch.Tensor, digit_perm: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Permute the 5 digits (indices 1..5 in 6-group layout [palm, thumb, index, middle, ring, little])
    consistently across 20D point_field and 39D summary."""
    g_perm = [0] + [1 + p for p in digit_perm]
    pf_p = pf.clone()
    # 20D layout: p_norm(0:3), n_obj(3:6), aff(6:7), c_tight(7:13), c_prox(13:19), c_any(19:20)
    pf_p[..., 7:13] = pf[..., [7 + g for g in g_perm]]
    pf_p[..., 13:19] = pf[..., [13 + g for g in g_perm]]
    pf_p[..., 19:20] = pf_p[..., 8:13].max(dim=-1, keepdim=True).values

    cs_p = cs.clone()
    cs_p[..., 0:18] = cs[..., 0:18].reshape(*cs.shape[:-1], 6, 3)[..., g_perm, :].reshape(*cs.shape[:-1], 18)
    cs_p[..., 18:24] = cs[..., 18:24][..., g_perm]
    return pf_p, cs_p


def _load_fallback_canonical_asset(cat: str, oid: str, aff_parts: list[str], n_pts: int = 256):
    """Build canonical 256-pt cloud on the fly for any curated OakInk ref object not in manifest.json."""
    ob_cat = {"pen": "marker", "scissors": "scissor", "fryingpan": "frying_pan"}.get(
        cat, oakbase_cat(OAKBASE_DIR, cat)
    )
    loaded = load_obj_oakbase(SHAPE_DIR, OAKBASE_DIR, ob_cat, oid, n_pts)
    if loaded is None:
        return None
    obj_t, obj_nt, obj_name = loaded
    pts_orig = obj_t[0].numpy().astype(np.float64)
    nrm_orig = obj_nt[0].numpy().astype(np.float64)
    pnames, lab_raw, _ = part_labels(OAKBASE_DIR, ob_cat, obj_name, pts_orig)
    aff_ids = [i for i, pn in enumerate(pnames) if pn in aff_parts]
    aff_bool = np.isin(lab_raw, aff_ids) if aff_ids else np.ones(len(pts_orig), dtype=bool)
    wrk_ids = [i for i, pn in enumerate(pnames) if i not in aff_ids and "battery" not in pn]
    wrk_bool = np.isin(lab_raw, wrk_ids) if wrk_ids else (~aff_bool)

    center = pts_orig.mean(axis=0)
    centered = pts_orig - center
    eigvals, eigvecs = np.linalg.eigh(np.cov(centered.T))
    R = eigvecs[:, np.argsort(eigvals)[::-1]].T
    if aff_bool.any() and wrk_bool.any():
        if (centered[wrk_bool] @ R[0]).mean() < (centered[aff_bool] @ R[0]).mean():
            R[0] = -R[0]
    if np.linalg.det(R) < 0:
        R[2] = -R[2]
    rot_pts = pts_orig @ R.T
    t = -0.5 * (rot_pts.min(axis=0) + rot_pts.max(axis=0))
    pts_c = rot_pts + t
    nrm_c = nrm_orig @ R.T
    extents = (pts_c.max(axis=0) - pts_c.min(axis=0)).astype(np.float32)
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R.astype(np.float32)
    T[:3, 3] = t.astype(np.float32)
    return {
        "T_canon": torch.from_numpy(T),
        "points": torch.from_numpy(pts_c.astype(np.float32)),
        "normals": torch.from_numpy(nrm_c.astype(np.float32)),
        "part_ids": torch.from_numpy(lab_raw.astype(np.int64)),
        "part_names": pnames,
        "extents": torch.from_numpy(extents),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(FULL_MANIFEST))
    ap.add_argument("--multi_index", default=str(MULTI_INDEX))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--samples_per_mode", type=int, default=128)
    ap.add_argument("--tau_neg", type=float, default=0.38, help="Universal manifold NN threshold for negatives")
    ap.add_argument("--prewarm_steps", type=int, default=1200)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device(args.device)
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

    print(f"[camp_univ] Loaded {len(asset_db)} canonical assets; loading OakInk grasps on {dev}...")
    mano = MANOHand(MANO_ROOT, side="right", device="cpu")
    real_grasps = load_real_grasps(SHAPE_DIR)
    virt_grasps = load_virtual_grasps(SHAPE_DIR, real_grasps)
    all_grasps = real_grasps + virt_grasps
    by_key = {f"{g['obj_id']}/{g['gid']}": g for g in real_grasps}
    by_cat: dict[str, list[dict]] = {}
    for g in all_grasps:
        by_cat.setdefault(g["cat"], []).append(g)

    idx128 = torch.linspace(0, 255, 128, dtype=torch.long)
    modes_meta: list[dict] = []
    mode_prototypes: list[torch.Tensor] = []
    mode_surf_protos: list[torch.Tensor] = []

    all_exp_fields: list[torch.Tensor] = []
    all_exp_sums: list[torch.Tensor] = []
    all_exp_mids: list[torch.Tensor] = []

    all_neg_fields: list[torch.Tensor] = []
    all_neg_sums: list[torch.Tensor] = []
    all_neg_mids: list[torch.Tensor] = []

    raw_per_mode: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    # Universal perturbation schedule (applied identically to every mode; filtered by expert manifold NN)
    UNIVERSAL_ROT_PERTURBS = (
        ("x", 75.0), ("x", -75.0), ("x", 115.0), ("x", -115.0), ("x", 180.0),
        ("y", 80.0), ("y", -80.0), ("y", 180.0),
        ("z", 80.0), ("z", -80.0), ("z", 180.0),
    )
    UNIVERSAL_SHIFT_PERTURBS = (
        (0.04, 0.0, 0.0), (-0.04, 0.0, 0.0),
        (0.07, 0.02, 0.02), (-0.07, 0.02, 0.02),
        (0.0, 0.035, 0.0), (0.0, -0.035, 0.0),
        (0.0, 0.0, 0.04),
    )
    UNIVERSAL_DIGIT_PERMS = (
        [4, 3, 2, 1, 0],  # reverse thumb..little <-> little..thumb
        [2, 3, 4, 0, 1],  # cyclic shift across digits
    )

    cpu = torch.device("cpu")

    for mid, ref_entry in enumerate(multi_idx["refs"]):
        cat = ref_entry["category"]
        mname = ref_entry["name"]
        mode_tag = ref_entry["mode"]
        aff_parts = list(ref_entry["afford_parts"])
        anchor_key = ref_entry["ref"]
        is_use = 1.0 if mode_tag == "use" else 0.0
        intent_vec = torch.tensor([[is_use, 1.0 - is_use]], dtype=torch.float32)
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
        real_set = {id(g) for g in real_grasps}
        cands_real = [g for g in cands if id(g) in real_set]
        cands_virt = [g for g in cands if id(g) not in real_set]
        rng = np.random.default_rng(42 + mid)
        if len(cands_virt) > 120:
            pick_v = rng.choice(len(cands_virt), size=120, replace=False)
            cands_virt = [cands_virt[i] for i in pick_v]
        pool_gs = []
        if anchor_key in by_key:
            pool_gs.append(by_key[anchor_key])
        for g in cands_real + cands_virt:
            if anchor_key in by_key and g["obj_id"] == anchor_oid and g["gid"] == by_key[anchor_key]["gid"]:
                continue
            pool_gs.append(g)

        def _extract_left_canonical(g_item: dict, roll_deg: float = 0.0):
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
            with torch.no_grad():
                s_r = mano(
                    stack("pose", [g_item]),
                    stack("shape", [g_item]),
                    stack("tsl", [g_item]),
                )
                s_c = _transform_hand(s_r, R_c, t_c)
                s_l = mirror(s_c, axis=sym_ax)
                op = (ainfo["points"][idx128] * mv).unsqueeze(0)
                on = (ainfo["normals"][idx128] * mv).unsqueeze(0)
                af = amask_full[idx128].unsqueeze(0)
                ex = ainfo["extents"].unsqueeze(0)

                if abs(roll_deg) > 1e-3:
                    Rr = _rot_axis_deg("x", roll_deg, cpu)
                    s_l = _transform_hand(s_l, Rr)
                    op = op @ Rr.T
                    on = on @ Rr.T

                out = extract_object_centric_interaction(
                    hand=s_l,
                    sign=-1.0,
                    obj_canon_pts=op,
                    obj_canon_nrm=on,
                    aff_mask=af,
                    obj_extents=ex,
                    intent_code=intent_vec,
                    include_normals=True,
                )
                return s_l, op, on, af, ex, out

        anchor_res = _extract_left_canonical(pool_gs[0], roll_deg=0.0)
        if anchor_res is None:
            raise RuntimeError(f"Failed to extract anchor grasp for mode {mname} ({anchor_key})")
        anchor_s_l, anchor_op, anchor_on, anchor_af, anchor_ex, anchor_out = anchor_res
        anchor_sum = anchor_out["summary_39d"][0]
        anchor_act = anchor_sum[18:24]
        anchor_wmu = anchor_sum[0:18].reshape(6, 3)
        anchor_x = float((anchor_wmu[:, 0].sum() / anchor_act.sum().clamp(min=1e-4)).item())

        sibling_ref = multi_idx["refs"][mid + 1 if mid % 2 == 0 else mid - 1]
        same_aff_as_sibling = (
            sibling_ref["category"] == cat
            and sorted(sibling_ref["afford_parts"]) == sorted(aff_parts)
        )
        max_dx = 0.28 if same_aff_as_sibling else 0.75

        mode_fields: list[torch.Tensor] = []
        mode_sums: list[torch.Tensor] = []
        kept_records: list[tuple[HandState, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

        for gi_idx, g_item in enumerate(pool_gs):
            base_res = _extract_left_canonical(g_item, roll_deg=0.0)
            if base_res is None:
                continue
            s_l0, op0, on0, af0, ex0, out0 = base_res
            if cat in RX180_TABLETOP_CATS and float(out0["summary_39d"][0, 32].item()) > 0.0:
                flipped_res = _extract_left_canonical(g_item, roll_deg=180.0)
                if flipped_res is not None:
                    s_l0, op0, on0, af0, ex0, out0 = flipped_res

            pur0 = float(out0["aff_purity"][0].item())
            act0 = out0["summary_39d"][0, 18:24]
            wmu0 = out0["summary_39d"][0, 0:18].reshape(6, 3)
            cx0 = float((wmu0[:, 0].sum() / act0.sum().clamp(min=1e-4)).item())

            if gi_idx > 0:
                if pur0 < 0.35 or float(act0.max().item()) < 0.35:
                    continue
                if abs(cx0 - anchor_x) > max_dx:
                    continue
                if cat not in RX180_TABLETOP_CATS and float(out0["summary_39d"][0, 32].item()) > 0.55:
                    continue

            kept_records.append((s_l0, op0, on0, af0, ex0))
            roll_jitters = [0.0, -30.0, 30.0] if cat in CYL_ROLL_CATS else [0.0]
            for rdeg in roll_jitters:
                if rdeg == 0.0:
                    outr = out0
                else:
                    Rr = _rot_axis_deg("x", rdeg, cpu)
                    s_lr = _transform_hand(s_l0, Rr)
                    outr = extract_object_centric_interaction(
                        s_lr, -1.0, op0 @ Rr.T, on0 @ Rr.T, af0, ex0, intent_vec, include_normals=True
                    )
                mode_fields.append(outr["point_field"][0])
                mode_sums.append(outr["summary_39d"][0])

        n_raw = len(mode_fields)
        mf_t = torch.stack(mode_fields, dim=0)            # (E, 128, 20)
        ms_t = torch.stack(mode_sums, dim=0)              # (E, 39)
        msig_t = extract_surface_normal_signature(mf_t)   # (E, 24)

        proto_39 = average_mode_prototypes(ms_t)
        proto_surf = msig_t.mean(dim=0)

        # Generate universal candidate negatives around local contact pivots + finger permutations + other-intent grasps
        cand_neg_f: list[torch.Tensor] = []
        cand_neg_s: list[torch.Tensor] = []

        # Subsample up to 16 diverse kept experts as perturbation seeds
        seed_indices = np.linspace(0, len(kept_records) - 1, min(16, len(kept_records)), dtype=int)
        with torch.no_grad():
            for si in seed_indices:
                s_l0, op0, on0, af0, ex0 = kept_records[int(si)]
                # Pivot rotations around the affordance centroid on the object so rotated hands stay on-part!
                am_pts = op0[0, af0[0] > 0.5]
                pivot = am_pts.mean(dim=0) if am_pts.numel() > 0 else op0[0].mean(dim=0)

                for ax, deg in UNIVERSAL_ROT_PERTURBS:
                    R_p = _rot_axis_deg(ax, deg, cpu)
                    s_rot = _transform_hand(s_l0, R_p, pivot=pivot)
                    o_rot = extract_object_centric_interaction(
                        s_rot, -1.0, op0, on0, af0, ex0, intent_vec, include_normals=True
                    )
                    cand_neg_f.append(o_rot["point_field"][0])
                    cand_neg_s.append(o_rot["summary_39d"][0])

                for dx, dy, dz in UNIVERSAL_SHIFT_PERTURBS:
                    sh = torch.tensor([dx, dy, dz], dtype=torch.float32)
                    s_sh = _transform_hand(s_l0, torch.eye(3), t=sh)
                    o_sh = extract_object_centric_interaction(
                        s_sh, -1.0, op0, on0, af0, ex0, intent_vec, include_normals=True
                    )
                    cand_neg_f.append(o_sh["point_field"][0])
                    cand_neg_s.append(o_sh["summary_39d"][0])

            # Universal finger-role permutations on up to 32 experts
            perm_idx = torch.linspace(0, n_raw - 1, min(32, n_raw)).long()
            for dperm in UNIVERSAL_DIGIT_PERMS:
                pf_p, cs_p = _permute_finger_roles(mf_t[perm_idx], ms_t[perm_idx], dperm)
                for k_i in range(pf_p.shape[0]):
                    cand_neg_f.append(pf_p[k_i])
                    cand_neg_s.append(cs_p[k_i])

            # Other-intent human grasps on the same category (automatically captures off-mode natural grasps)
            other_gs = [
                g for g in by_cat.get(cat, [])
                if g["obj_id"] in asset_db and g.get("intent") not in target_intents
            ]
            if other_gs:
                pick_o = rng.choice(len(other_gs), size=min(48, len(other_gs)), replace=False)
                for oi_idx in pick_o:
                    res_o = _extract_left_canonical(other_gs[int(oi_idx)], roll_deg=0.0)
                    if res_o is not None:
                        cand_neg_f.append(res_o[5]["point_field"][0])
                        cand_neg_s.append(res_o[5]["summary_39d"][0])

        # Filter ALL candidate negatives solely via universal Nearest-Neighbor Manifold Distance > tau_neg!
        cf_all = torch.stack(cand_neg_f, dim=0)
        cs_all = torch.stack(cand_neg_s, dim=0)
        csig_all = extract_surface_normal_signature(cf_all)
        d_nn = universal_grasp_manifold_distance(cs_all, csig_all, ms_t, msig_t).min(dim=1).values
        keep_neg = d_nn > float(args.tau_neg)
        nf_kept = cf_all[keep_neg]
        ns_kept = cs_all[keep_neg]

        # Cap per-mode perturbation negatives to 160 (uniformly stratified) so training stays well-balanced
        if nf_kept.shape[0] > 160:
            sub_n = torch.linspace(0, nf_kept.shape[0] - 1, 160).long()
            nf_kept = nf_kept[sub_n]
            ns_kept = ns_kept[sub_n]

        # Balance experts to args.samples_per_mode
        if n_raw >= args.samples_per_mode:
            sel = torch.linspace(0, n_raw - 1, args.samples_per_mode).long()
            mf_bal = mf_t[sel]
            ms_bal = ms_t[sel]
        else:
            rep = torch.randint(0, n_raw, (args.samples_per_mode,), generator=torch.Generator().manual_seed(100 + mid))
            mf_bal = mf_t[rep].clone()
            ms_bal = ms_t[rep].clone()
            mf_bal[:n_raw] = mf_t
            ms_bal[:n_raw] = ms_t
            mf_bal[n_raw:, :, 3:6] = torch.nn.functional.normalize(
                mf_bal[n_raw:, :, 3:6] + torch.randn_like(mf_bal[n_raw:, :, 3:6]) * 0.02, dim=-1
            )
            scale_boot = torch.empty(args.samples_per_mode - n_raw, 1, 12).uniform_(0.85, 1.15)
            mf_bal[n_raw:, :, 7:19] = (mf_bal[n_raw:, :, 7:19] * scale_boot).clamp(0.0, 1.0)
            mf_bal[n_raw:, :, 19:20] = mf_bal[n_raw:, :, 8:13].max(dim=-1, keepdim=True).values
            ms_bal[n_raw:, :33] += torch.randn_like(ms_bal[n_raw:, :33]) * 0.02

        raw_per_mode.append((mf_bal, ms_bal, extract_surface_normal_signature(mf_bal)))
        mode_prototypes.append(proto_39)
        mode_surf_protos.append(proto_surf)

        all_exp_fields.append(mf_bal)
        all_exp_sums.append(ms_bal)
        all_exp_mids.append(torch.full((args.samples_per_mode,), mid, dtype=torch.long))

        all_neg_fields.append(nf_kept)
        all_neg_sums.append(ns_kept)
        all_neg_mids.append(torch.full((nf_kept.shape[0],), mid, dtype=torch.long))

        u_lat_proto = proto_39[27:30]
        am_b = anchor_af[0] > 0.5
        om_b = ~am_b
        if am_b.any() and om_b.any():
            v_ax = anchor_op[0, om_b].mean(0) - anchor_op[0, am_b].mean(0)
            ahat_dir = v_ax / v_ax.norm().clamp(min=1e-6)
        else:
            ahat_dir = torch.tensor([1.0 if anchor_x <= 0.0 else -1.0, 0.0, 0.0])
        ref_ori_lat = float((u_lat_proto * ahat_dir).sum().item())

        modes_meta.append(
            {
                "mode_id": mid,
                "name": mname,
                "category": cat,
                "mode": mode_tag,
                "afford_parts": aff_parts,
                "ref": anchor_key,
                "n_raw_experts": n_raw,
                "n_univ_negs": int(nf_kept.shape[0]),
                "ref_ori_lat": round(ref_ori_lat, 3),
                "anchor_x": round(anchor_x, 3),
            }
        )
        print(
            f"  [{mid:2d}] {mname:32s} raw_exp={n_raw:3d} -> {args.samples_per_mode} "
            f"| univ_negs={nf_kept.shape[0]:3d}/{cf_all.shape[0]:3d} (kept d_NN>{args.tau_neg:.2f}) "
            f"| lat={ref_ori_lat:+.2f}",
            flush=True,
        )

    # Explicit Cross-Mode Hard Negatives: pair sibling modes on the same category (filtered by d_NN > tau_neg * 0.85)
    for mid in range(0, len(modes_meta), 2):
        if mid + 1 >= len(modes_meta) or modes_meta[mid]["category"] != modes_meta[mid + 1]["category"]:
            continue
        fa, sa, siga = raw_per_mode[mid]
        fb, sb, sigb = raw_per_mode[mid + 1]
        k = min(80, fa.shape[0], fb.shape[0])

        sa_as_b = sa[:k].clone()
        sa_as_b[:, 37:39] = torch.tensor([0.0, 1.0])
        d_ab = universal_grasp_manifold_distance(sa_as_b, siga[:k], sb, sigb).min(dim=1).values
        ma = d_ab > 0.35

        sb_as_a = sb[:k].clone()
        sb_as_a[:, 37:39] = torch.tensor([1.0, 0.0])
        d_ba = universal_grasp_manifold_distance(sb_as_a, sigb[:k], sa, siga).min(dim=1).values
        mb = d_ba > 0.35

        if ma.any():
            all_neg_fields.append(fa[:k][ma])
            all_neg_sums.append(sa_as_b[ma])
            all_neg_mids.append(torch.full((int(ma.sum().item()),), mid + 1, dtype=torch.long))
        if mb.any():
            all_neg_fields.append(fb[:k][mb])
            all_neg_sums.append(sb_as_a[mb])
            all_neg_mids.append(torch.full((int(mb.sum().item()),), mid, dtype=torch.long))

    exp_fields_all = torch.cat(all_exp_fields, dim=0)
    exp_sums_all = torch.cat(all_exp_sums, dim=0)
    exp_mids_all = torch.cat(all_exp_mids, dim=0)
    protos_all = torch.stack(mode_prototypes, dim=0)
    surf_protos_all = torch.stack(mode_surf_protos, dim=0)

    neg_fields_all = torch.cat(all_neg_fields, dim=0)
    neg_sums_all = torch.cat(all_neg_sums, dim=0)
    neg_mids_all = torch.cat(all_neg_mids, dim=0)

    print(
        f"\n[camp_univ] Pre-warming Universal ObjectCentricCAMPDiscriminator on {dev} "
        f"(experts={len(exp_fields_all)}, hard_negs={len(neg_fields_all)}, steps={args.prewarm_steps})...",
        flush=True,
    )
    disc_cfg = {
        "point_dim": POINT_FIELD_DIM_UNIV,
        "cond_dim": 39,
        "d_model": 128,
        "num_modes": len(modes_meta),
        "use_surface_sig": True,
    }
    disc = ObjectCentricCAMPDiscriminator(**disc_cfg).to(dev)
    with torch.no_grad():
        disc.proto_keys.copy_(protos_all.to(dev))
        disc.proto_surf_sigs.copy_(surf_protos_all.to(dev))

    opt = torch.optim.AdamW(disc.parameters(), lr=5e-4, weight_decay=1e-4)

    ef_gpu = exp_fields_all.to(dev)
    es_gpu = exp_sums_all.to(dev)
    em_gpu = exp_mids_all.to(dev)
    pr_gpu = protos_all.to(dev)

    nf_gpu = neg_fields_all.to(dev)
    ns_gpu = neg_sums_all.to(dev)
    nm_gpu = neg_mids_all.to(dev)

    neg_pools: dict[int, torch.Tensor] = {}
    for m in torch.unique(nm_gpu).tolist():
        neg_pools[int(m)] = (nm_gpu == m).nonzero(as_tuple=False).squeeze(-1)
    neg_mids_list = sorted(neg_pools.keys())

    exp_pools: dict[int, torch.Tensor] = {}
    for m in range(len(modes_meta)):
        exp_pools[m] = (em_gpu == m).nonzero(as_tuple=False).squeeze(-1)

    disc.train()
    bsz = 320
    for step in range(1, args.prewarm_steps + 1):
        # Mode-balanced sampling on BOTH positives and negatives so every mode gets equal gradient share!
        pm = torch.tensor([m % len(modes_meta) for m in range(bsz)], device=dev, dtype=torch.long)
        pi = torch.empty(bsz, device=dev, dtype=torch.long)
        ni = torch.empty(bsz, device=dev, dtype=torch.long)
        for m in range(len(modes_meta)):
            mm = pm == m
            cnt = int(mm.sum().item())
            if cnt == 0:
                continue
            ep = exp_pools[m]
            pi[mm] = ep[torch.randint(0, ep.numel(), (cnt,), device=dev)]
            npool = neg_pools[m]
            ni[mm] = npool[torch.randint(0, npool.numel(), (cnt,), device=dev)]

        ef_b, es_b = apply_symmetric_camp_jitter(ef_gpu[pi], es_gpu[pi], include_normals=True)
        ec_b = pr_gpu[pm]

        nf_b, ns_b = apply_symmetric_camp_jitter(nf_gpu[ni], ns_gpu[ni], include_normals=True)
        nc_b = pr_gpu[pm]

        loss, stats = compute_camp_disc_loss(disc, ef_b, es_b, ec_b, nf_b, ns_b, nc_b, w_gp=5.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
        opt.step()
        if step in (1, 200, 600, args.prewarm_steps):
            print(
                f"  step {step:4d}/{args.prewarm_steps} | loss={stats['camp_disc_loss']:.4f} "
                f"| d_exp={stats['camp_d_expert']:+.3f} | d_neg={stats['camp_d_policy']:+.3f} "
                f"| gp={stats['camp_gp']:.4f} | acc={stats['camp_acc']*100:.1f}%",
                flush=True,
            )

    disc.eval()
    with torch.no_grad():
        s_pos = disc.predict_amp_score(ef_gpu, es_gpu, pr_gpu[em_gpu]).mean().item()
        s_neg = disc.predict_amp_score(nf_gpu, ns_gpu, pr_gpu[nm_gpu]).mean().item()
        print(
            f"[camp_univ] Pre-warmed AMP score: Expert_Pos={s_pos:.3f} vs Universal_Neg={s_neg:.3f} "
            f"(elapsed={time.time()-t0:.1f}s)",
            flush=True,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "object_centric_camp_univ_v2",
        "categories": list(multi_idx["categories"]),
        "modes": modes_meta,
        "mode_prototypes": protos_all.cpu(),
        "mode_surf_prototypes": surf_protos_all.cpu(),
        "expert_fields": exp_fields_all.cpu(),
        "expert_summaries": exp_sums_all.cpu(),
        "expert_mode_ids": exp_mids_all.cpu(),
        "hard_neg_fields": neg_fields_all.cpu(),
        "hard_neg_summaries": neg_sums_all.cpu(),
        "hard_neg_mode_ids": neg_mids_all.cpu(),
        "disc_cfg": disc_cfg,
        "disc_state_dict": {k: v.cpu() for k, v in disc.state_dict().items()},
    }
    torch.save(payload, out_path)
    idx_out = out_path.parent / "camp_univ_index.json"
    idx_out.write_text(
        json.dumps(
            {
                "schema": "object_centric_camp_univ_v2",
                "bank_path": str(out_path),
                "num_categories": len(multi_idx["categories"]),
                "num_modes": len(modes_meta),
                "categories": list(multi_idx["categories"]),
                "modes": modes_meta,
            },
            indent=2,
        )
    )
    print(f"[camp_univ] Saved universal bank -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
