#!/usr/bin/env python3
"""Build a Stage 2 OakInk subset manifest + consolidated clouds (.pt) from manifest.json.

Features:
  - Filters out excluded categories (default: pen, scissors).
  - Always includes each category's Stage 1 reference object first (from refs_by_cat/index.json).
  - Allocates the remaining budget across categories as evenly as possible (water-filling
    with deterministic spacing across sorted category assets) to hit `--target_total` (default 30).
  - Remaps `category_id` cleanly to `0 .. len(categories)-1` so `grasp_score_utils`,
    `per_cat_advantage_norm`, and per-category curriculum stay 1-to-1 aligned.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def _select_indices_for_cat(cat_indices: list[int], rep_idx: int | None, k: int) -> list[int]:
    if k >= len(cat_indices):
        return list(cat_indices)
    if k <= 0:
        return []
    picked = []
    if rep_idx is not None and rep_idx in cat_indices:
        picked.append(rep_idx)
    remaining = [idx for idx in cat_indices if idx not in picked]
    need = k - len(picked)
    if need > 0 and remaining:
        # Evenly spaced deterministic pick across remaining assets (diverse extents/shapes)
        pos = np.linspace(0, len(remaining) - 1, num=need, dtype=int).tolist()
        seen = set()
        for p in pos:
            if remaining[p] not in seen:
                seen.add(remaining[p])
                picked.append(remaining[p])
        for idx in remaining:
            if len(picked) >= k:
                break
            if idx not in seen:
                seen.add(idx)
                picked.append(idx)
    return sorted(picked)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--full_manifest",
        default="/home/szc/data/simtoolreal_oakink_assets/manifest.json",
    )
    p.add_argument(
        "--ref_index",
        default="/home/szc/work/graspcalculator/refs_by_cat/index.json",
    )
    p.add_argument(
        "--exclude_cats",
        nargs="*",
        default=["pen", "scissors"],
    )
    p.add_argument(
        "--target_total",
        type=int,
        default=30,
        help="Target total number of assets across retained categories (0 = keep all).",
    )
    p.add_argument(
        "--out_manifest",
        default="/home/szc/data/simtoolreal_oakink_assets/manifest_10cat_30obj.json",
    )
    p.add_argument(
        "--out_clouds",
        default="/home/szc/data/simtoolreal_oakink_assets/clouds_10cat_30obj.pt",
    )
    args = p.parse_args()

    full_m = json.loads(Path(args.full_manifest).read_text())
    ref_idx = json.loads(Path(args.ref_index).read_text()) if Path(args.ref_index).exists() else {}
    clouds = torch.load(full_m["clouds_pt"], map_location="cpu", weights_only=False)

    assets = full_m["assets"]
    n_total = len(assets)
    exclude = set(args.exclude_cats or [])

    by_cat: dict[str, list[int]] = {}
    for i, a in enumerate(assets):
        if a["category"] not in exclude:
            by_cat.setdefault(a["category"], []).append(i)

    categories = sorted(by_cat.keys())
    avail = {c: len(by_cat[c]) for c in categories}
    max_possible = sum(avail.values())
    target = max_possible if args.target_total <= 0 else min(args.target_total, max_possible)

    # Water-filling allocation: raise per-category quota evenly; break ties in favor of categories with larger pools
    quota = {c: 0 for c in categories}
    remaining = target
    while remaining > 0:
        expandable = [c for c in categories if quota[c] < avail[c]]
        if not expandable:
            break
        if len(expandable) <= remaining:
            for c in expandable:
                quota[c] += 1
            remaining -= len(expandable)
        else:
            # Tie-break by pool size desc, then category name asc for determinism
            expandable.sort(key=lambda c: (-avail[c], c))
            for c in expandable[:remaining]:
                quota[c] += 1
            remaining = 0

    chosen_indices: list[int] = []
    chosen_assets: list[dict] = []
    for cid, cat in enumerate(categories):
        ref_obj = None
        if cat in ref_idx:
            ref_id = ref_idx[cat].get("ref", "")
            ref_obj = ref_id.split("/")[0] if "/" in ref_id else None
        rep_i = None
        if ref_obj is not None:
            for idx in by_cat[cat]:
                if assets[idx].get("obj_id") == ref_obj:
                    rep_i = idx
                    break
        picked = _select_indices_for_cat(by_cat[cat], rep_i, quota[cat])
        for idx in picked:
            chosen_indices.append(idx)
            ac = dict(assets[idx])
            ac["category_id"] = cid
            chosen_assets.append(ac)

    idx_t = torch.tensor(chosen_indices, dtype=torch.long)
    sub_clouds: dict = {}
    for k, v in clouds.items():
        if k == "categories":
            sub_clouds[k] = categories
        elif k in ("category_id", "category_ids"):
            sub_clouds[k] = torch.tensor([a["category_id"] for a in chosen_assets], dtype=torch.long)
        elif torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == n_total:
            sub_clouds[k] = v[idx_t].clone()
        else:
            sub_clouds[k] = v

    out_clouds_p = Path(args.out_clouds)
    out_manifest_p = Path(args.out_manifest)
    out_clouds_p.parent.mkdir(parents=True, exist_ok=True)
    out_manifest_p.parent.mkdir(parents=True, exist_ok=True)

    torch.save(sub_clouds, out_clouds_p)
    out_m = dict(full_m)
    out_m["clouds_pt"] = str(out_clouds_p)
    out_m["categories"] = categories
    out_m["num_assets"] = len(chosen_assets)
    out_m["assets"] = chosen_assets
    out_manifest_p.write_text(json.dumps(out_m, indent=2))

    print(f"[stage2_manifest] Wrote {out_manifest_p} ({len(chosen_assets)} assets across {len(categories)} categories)")
    for cid, cat in enumerate(categories):
        oids = [a["obj_id"] for a in chosen_assets if a["category"] == cat]
        print(f"  [{cid}] {cat:16s} ({len(oids):2d}/{avail[cat]:2d}): {oids}")


if __name__ == "__main__":
    main()
