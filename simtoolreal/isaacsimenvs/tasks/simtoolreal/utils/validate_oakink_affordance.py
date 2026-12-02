#!/usr/bin/env python3
"""Validate (and optionally repair) all OakInk assets' afford_parts & afford_mask
against per-category reference grasps in refs_by_cat/index.json.

Checks per asset:
  1. `afford_parts` exactly matches `refs_by_cat/index.json[cat]["afford_parts_orig"]`.
  2. `afford_mask` in `asset_clouds.pt` (and per-asset `cloud.npz`) matches `part_ids`
     mapped through `afford_parts` (unless explicitly overridden by inner-wall mask).
  3. Non-empty affordance & non-affordance point sets (> 4 pts each so 1D functional
     axis `a_hat = mean(other) - mean(afford)` is well-defined).
  4. `a_hat` lies predominantly in the horizontal XY plane (|a_hat_z| < 0.35) and is
     consistent in sign/orientation across all instances of the same category (catches
     180-deg inverted affordance/canonicalization bugs like trigger_sprayer).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
import torch


def _compute_ahat(pts: np.ndarray, mask_bool: np.ndarray) -> tuple[bool, np.ndarray]:
    if int(mask_bool.sum()) <= 4 or int((~mask_bool).sum()) <= 4:
        return False, np.zeros(3, dtype=np.float64)
    v = pts[~mask_bool].mean(axis=0) - pts[mask_bool].mean(axis=0)
    n = float(np.linalg.norm(v))
    if n <= 1e-4:
        return False, np.zeros(3, dtype=np.float64)
    return True, v / n


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--manifest",
        default="/home/szc/data/simtoolreal_oakink_assets/manifest.json",
        help="Path to OakInk manifest.json",
    )
    p.add_argument(
        "--ref_index",
        default="/home/szc/work/graspcalculator/refs_by_cat/index.json",
        help="Path to refs_by_cat/index.json",
    )
    p.add_argument(
        "--fix",
        action="store_true",
        help="In-place repair mismatched afford_parts / afford_mask (creates .bak_pre_validate backup once).",
    )
    args = p.parse_args()

    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text())
    clouds_path = Path(manifest["clouds_pt"])
    clouds = torch.load(clouds_path, map_location="cpu", weights_only=False)
    ref_index = json.loads(Path(args.ref_index).read_text())

    assets = manifest["assets"]
    n_assets = len(assets)
    assert clouds["points"].shape[0] == n_assets, "clouds_pt asset count != manifest assets"

    mismatched_indices: list[int] = []
    geom_warnings: list[str] = []

    by_cat: dict[str, list[int]] = {}
    for i, a in enumerate(assets):
        by_cat.setdefault(a["category"], []).append(i)

    print(f"[validate] Auditing {n_assets} assets across {len(by_cat)} categories against {args.ref_index}")

    for cat in sorted(by_cat.keys()):
        if cat not in ref_index:
            raise KeyError(f"Category '{cat}' missing from {args.ref_index}")
        expected_aff = sorted(ref_index[cat]["afford_parts_orig"])
        cat_ahats = []

        for i in by_cat[cat]:
            a = assets[i]
            oid = a["obj_id"]
            pnames = list(a["part_names"])
            cur_aff = sorted(a["afford_parts"])

            missing_parts = [pn for pn in expected_aff if pn not in pnames]
            if missing_parts:
                geom_warnings.append(
                    f"  [ERROR] {cat}/{oid}: expected afford_parts {expected_aff} missing from part_names={pnames}"
                )
                continue

            aff_pids = [pi for pi, pn in enumerate(pnames) if pn in expected_aff]
            pids_np = clouds["part_ids"][i].numpy()
            expected_mask_bool = np.isin(pids_np, aff_pids)
            cur_mask_bool = clouds["afford_mask"][i].numpy() > 0.5

            # Scissors may optionally carry a refined handle sub-mask; only flag if points fall outside handle
            if cat == "scissors" and cur_aff == expected_aff:
                outside = int((cur_mask_bool & ~expected_mask_bool).sum())
                mask_mismatch = (outside > 0) or (int(cur_mask_bool.sum()) <= 4)
            else:
                mask_mismatch = not np.array_equal(cur_mask_bool, expected_mask_bool)

            if cur_aff != expected_aff or mask_mismatch:
                mismatched_indices.append(i)
                print(
                    f"  [MISMATCH] {cat}/{oid}: afford_parts={a['afford_parts']} -> {expected_aff} "
                    f"(mask pts {int(cur_mask_bool.sum())} -> {int(expected_mask_bool.sum())})"
                )
                if args.fix:
                    a["afford_parts"] = expected_aff
                    clouds["afford_mask"][i] = torch.from_numpy(expected_mask_bool.astype(np.float32))
                    meta_p = Path(a["urdf_path"]).parent / "meta.json"
                    if meta_p.exists():
                        meta = json.loads(meta_p.read_text())
                        meta["afford_parts"] = expected_aff
                        meta_p.write_text(json.dumps(meta, indent=2))
                    npz_p = Path(a["cloud_path"])
                    if npz_p.exists():
                        npz_data = dict(np.load(npz_p, allow_pickle=True))
                        npz_data["afford_mask"] = expected_mask_bool.astype(np.float32)
                        np.savez(npz_p, **npz_data)
                    cur_mask_bool = expected_mask_bool

            pts_np = clouds["points"][i].numpy()
            if "local_axis" in clouds:
                lax = clouds["local_axis"][i].numpy().astype(np.float64)
                ln = float(np.linalg.norm(lax))
                valid_ax = (int(cur_mask_bool.sum()) > 4) and (int((~cur_mask_bool).sum()) > 4) and (ln > 1e-4)
                ahat = lax / max(ln, 1e-8)
            else:
                valid_ax, ahat = _compute_ahat(pts_np, cur_mask_bool)

            # Semantic working-end check (excludes tail counterweights like drill_battery)
            wrk_pis = [
                pi for pi, pn in enumerate(pnames)
                if pn not in expected_aff and "battery" not in pn
            ]
            wrk_mask = np.isin(pids_np, wrk_pis) if wrk_pis else (~cur_mask_bool)
            if valid_ax and wrk_mask.any() and cur_mask_bool.any():
                true_dir = pts_np[wrk_mask].mean(axis=0) - pts_np[cur_mask_bool].mean(axis=0)
                tn = float(np.linalg.norm(true_dir))
                if tn > 1e-4:
                    true_dir = true_dir / tn
                    if float(np.dot(ahat, true_dir)) < 0.5:
                        geom_warnings.append(
                            f"  [ERROR] {cat}/{oid}: functional axis opposes working parts! "
                            f"dot={float(np.dot(ahat, true_dir)):+.3f} a_hat={np.round(ahat,2).tolist()} true_dir={np.round(true_dir,2).tolist()}"
                        )

            if not valid_ax:
                geom_warnings.append(
                    f"  [WARN] {cat}/{oid}: degenerate afford/other split (aff={int(cur_mask_bool.sum())}/256)"
                )
            else:
                if abs(ahat[2]) > 0.35:
                    geom_warnings.append(
                        f"  [WARN] {cat}/{oid}: large vertical a_hat_z={ahat[2]:+.2f} (a_hat={np.round(ahat, 2).tolist()})"
                    )
                cat_ahats.append((oid, ahat))

        # Intra-category orientation consistency check: no two assets in the same category should oppose (>90 deg)
        if len(cat_ahats) >= 2:
            mean_v = np.mean([v for _, v in cat_ahats], axis=0)
            mean_v = mean_v / (np.linalg.norm(mean_v) + 1e-8)
            dots = [(oid, float(np.dot(v, mean_v)), v) for oid, v in cat_ahats]
            min_oid, min_dot, min_v = min(dots, key=lambda x: x[1])
            yaws = [math.degrees(math.atan2(v[1], v[0])) for _, v in cat_ahats]
            print(
                f"  [OK-CAT] {cat:16s} n={len(by_cat[cat]):2d} ref_aff={str(expected_aff):16s} "
                f"min_cos_to_cat_mean={min_dot:+.3f} ({min_oid}) mean_ahat_xy_yaw={math.degrees(math.atan2(mean_v[1], mean_v[0])):+6.1f} deg"
            )
            if min_dot < 0.25:
                geom_warnings.append(
                    f"  [ERROR] {cat}/{min_oid}: 180-deg / orthogonal axis outlier! dot={min_dot:+.3f}, a_hat={np.round(min_v, 2).tolist()}"
                )
        elif len(cat_ahats) == 1:
            oid, v = cat_ahats[0]
            print(
                f"  [OK-CAT] {cat:16s} n= 1 ref_aff={str(expected_aff):16s} "
                f"ahat_xy_yaw={math.degrees(math.atan2(v[1], v[0])):+6.1f} deg"
            )

    if args.fix and mismatched_indices:
        bak_m = manifest_path.with_suffix(".json.bak_pre_validate")
        bak_c = clouds_path.with_suffix(".pt.bak_pre_validate")
        if not bak_m.exists():
            shutil.copy2(manifest_path, bak_m)
        if not bak_c.exists():
            shutil.copy2(clouds_path, bak_c)
        manifest_path.write_text(json.dumps(manifest, indent=2))
        torch.save(clouds, clouds_path)
        print(f"[validate] Repaired {len(mismatched_indices)} assets and saved {manifest_path} + {clouds_path}")

    if geom_warnings:
        print("\n[validate] Geometry / consistency warnings:")
        for w in geom_warnings:
            print(w)
        raise SystemExit(1)

    if mismatched_indices and not args.fix:
        print(f"\n[validate] Found {len(mismatched_indices)} affordance mismatches (re-run with --fix to repair).")
        raise SystemExit(1)

    print(f"\n[validate] ALL {n_assets} assets passed afford_parts & 1D functional-axis orientation checks!")


if __name__ == "__main__":
    main()
