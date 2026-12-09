#!/usr/bin/env python3
"""Build 4 single-part OakInk category URDFs (stapler, phone, apple, donut) and merge all
22 diverse training categories into one unified SimToolReal manifest + asset_clouds.pt.

Strictly Train 22 Categories:
  Seen 10: flashlight, fryingpan, hammer, knife, pincer, power_drill, screwdriver,
           toothbrush, trigger_sprayer, wrench
  New 12 : bottle, bowl, cup, lotion_pump, pen, scissors, stapler,
           gamecontroller, mouse, phone, apple, donut

Strictly Held-Out 11 Zero-Shot Categories (ZERO overlap!):
  mug, teapot, cameras, squeezable, cylinder_bottle, wineglass,
  eyeglasses, headphones, binoculars, lightbulb, banana
"""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import torch
import trimesh

REPO_ROOT = Path("/home/szc/work/newsimtoolreal/simtoolreal")
GRASP_ROOT = Path("/home/szc/work/graspcalculator")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(GRASP_ROOT))

from dextoolbench.run_coacd import run_coacd
from graspcalc.oakink import load_mesh
from graspcalc.paths import SHAPE_DIR


def build_urdf(
    urdf_path: Path,
    obj_name: str,
    visual_rel: str,
    collision_rels: list[str],
    parts: list[trimesh.Trimesh],
    density: float = 200.0,
    min_mass: float = 0.05,
    max_mass: float = 0.15,
) -> float:
    combined = trimesh.util.concatenate(parts)
    combined.density = density
    raw_mass = float(combined.mass)
    if not np.isfinite(raw_mass) or raw_mass <= 1e-6:
        raw_mass = 0.12
    mass = float(np.clip(raw_mass, min_mass, max_mass))
    scale_inertia = mass / max(raw_mass, 1e-6)
    com = combined.center_mass
    if not np.all(np.isfinite(com)):
        com = np.zeros(3)
    it = combined.moment_inertia * scale_inertia
    if not np.all(np.isfinite(it)):
        it = np.eye(3) * (mass * 0.002)
    for i in range(3):
        it[i, i] = max(float(it[i, i]), 1e-5)

    robot = ET.Element("robot", name=obj_name)
    link = ET.SubElement(robot, "link", name="object")
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", xyz=f"{com[0]:.6g} {com[1]:.6g} {com[2]:.6g}", rpy="0 0 0")
    ET.SubElement(inertial, "mass", value=f"{mass:.6g}")
    ET.SubElement(
        inertial, "inertia",
        ixx=f"{it[0, 0]:.6g}", ixy=f"{it[0, 1]:.6g}", ixz=f"{it[0, 2]:.6g}",
        iyy=f"{it[1, 1]:.6g}", iyz=f"{it[1, 2]:.6g}", izz=f"{it[2, 2]:.6g}",
    )
    vis = ET.SubElement(link, "visual")
    ET.SubElement(vis, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(ET.SubElement(vis, "geometry"), "mesh", filename=visual_rel, scale="1 1 1")
    for crel in collision_rels:
        col = ET.SubElement(link, "collision")
        ET.SubElement(col, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(ET.SubElement(col, "geometry"), "mesh", filename=crel, scale="1 1 1")
    ET.indent(robot, space="  ")
    ET.ElementTree(robot).write(urdf_path, encoding="utf-8", xml_declaration=True)
    return mass


TRAIN_22_CATS = [
    # Original Seen 10
    "flashlight", "fryingpan", "hammer", "knife", "pincer",
    "power_drill", "screwdriver", "toothbrush", "trigger_sprayer", "wrench",
    # 12 diverse new categories
    "apple", "bottle", "bowl", "cup", "donut",
    "gamecontroller", "lotion_pump", "mouse", "pen", "phone",
    "scissors", "stapler",
]

SINGLE_PART_NEW_4 = [
    ("stapler", "C37001"),
    ("phone", "C52001"),
    ("apple", "C90001"),
    ("donut", "O93001"),
]


def build_single_part_asset(cat: str, oid: str, out_root: Path, n_pts: int = 256) -> dict[str, Any]:
    obj_out = out_root / cat / oid
    urdf_path = obj_out / f"{oid}.urdf"
    cloud_path = obj_out / "cloud.npz"
    meta_path = obj_out / "meta.json"
    if urdf_path.exists() and cloud_path.exists() and meta_path.exists():
        return json.loads(meta_path.read_text())

    mesh, name = load_mesh(SHAPE_DIR, oid, strip=True)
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

    obj_out.mkdir(parents=True, exist_ok=True)
    vis_path = obj_out / "visual.obj"
    mesh_c.export(vis_path)

    col_dir = obj_out / "collision"
    col_dir.mkdir(exist_ok=True)
    run_coacd(vis_path, col_dir, max_convex_hull=32, threshold=0.05)
    col_files = sorted(col_dir.glob("*.obj"))
    col_parts = [trimesh.load(str(cf), process=False, force="mesh") for cf in col_files]
    col_rels = [f"collision/{cf.name}" for cf in col_files]
    mass = build_urdf(urdf_path, f"{cat}_{oid}", "visual.obj", col_rels, col_parts)

    # Sample n_pts evenly on canonical surface
    s_pts, fid = trimesh.sample.sample_surface_even(mesh_c, n_pts, seed=0)
    if len(s_pts) < n_pts:
        ex_p, ex_f = trimesh.sample.sample_surface(mesh_c, n_pts - len(s_pts), seed=0)
        s_pts = np.concatenate([s_pts, ex_p], axis=0)
        fid = np.concatenate([fid, ex_f], axis=0)
    s_pts = s_pts[:n_pts].astype(np.float32)
    s_nrm = np.asarray(mesh_c.face_normals[fid[:n_pts]], dtype=np.float32)
    s_pids = np.zeros(n_pts, dtype=np.int64)
    s_aff = np.ones(n_pts, dtype=np.float32)
    np.savez(cloud_path, points=s_pts, normals=s_nrm, part_ids=s_pids, afford_mask=s_aff)

    extents = mesh_c.extents.astype(float).tolist()
    init_z_offset = float(-mesh_c.bounds[0, 2])
    meta = {
        "category": cat,
        "oakbase_cat": cat,
        "obj_id": oid,
        "name": name,
        "urdf_path": str(urdf_path),
        "cloud_path": str(cloud_path),
        "part_names": ["body"],
        "afford_parts": ["body"],
        "T_canon": T.tolist(),
        "extents": extents,
        "init_z_offset": init_z_offset,
        "mass": float(mass),
        "num_hulls": len(col_files),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[single_part] Built {cat}/{oid} ({name}) hulls={len(col_files)} ext={[round(x,3) for x in extents]} mass={mass:.3f}", flush=True)
    return meta


def main() -> None:
    extra7_dir = Path("/home/szc/data/simtoolreal_oakink_assets_extra7")
    seen_dir = Path("/home/szc/data/simtoolreal_oakink_assets")
    unseen_dir = Path("/home/szc/data/simtoolreal_oakink_unseen_assets")
    out_dir = Path("/home/szc/data/simtoolreal_oakink_assets_22cat")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build the 4 single-part OakInk-Shape real objects
    new4_metas = [build_single_part_asset(cat, oid, extra7_dir) for cat, oid in SINGLE_PART_NEW_4]

    # 2. Gather assets across all 22 training categories (cleanly balanced: 1-4 objects per cat)
    m_seen30 = json.loads((seen_dir / "manifest_10cat_30obj.json").read_text())
    m_seen_all = json.loads((seen_dir / "manifest.json").read_text())
    m_unseen = json.loads((unseen_dir / "manifest.json").read_text())
    m_extra7 = json.loads((extra7_dir / "manifest.json").read_text())

    selected: list[dict[str, Any]] = []
    # Keep ALL 30 assets from manifest_10cat_30obj.json (exact continuity with Phase 1!)
    for a in m_seen30["assets"]:
        selected.append(dict(a))

    # Add pen & scissors from seen_dir/manifest.json (up to 3 each, preferring real first)
    for cat in ("pen", "scissors"):
        cands = [a for a in m_seen_all["assets"] if a["category"] == cat]
        cands.sort(key=lambda x: (0 if x["obj_id"][0].isupper() else 1, x["obj_id"]))
        for a in cands[:3]:
            selected.append(dict(a))

    # Add bottle, cup, lotion_pump from unseen_dir/manifest.json (all prebuilt: 2 each)
    for cat in ("bottle", "cup", "lotion_pump"):
        cands = [a for a in m_unseen["assets"] if a["category"] == cat]
        cands.sort(key=lambda x: (0 if x["obj_id"][0].isupper() else 1, x["obj_id"]))
        for a in cands[:3]:
            selected.append(dict(a))

    # Add bowl, gamecontroller, mouse from extra7_dir/manifest.json (up to 3 each, real first)
    for cat in ("bowl", "gamecontroller", "mouse"):
        cands = [a for a in m_extra7["assets"] if a["category"] == cat]
        cands.sort(key=lambda x: (0 if x["obj_id"][0].isupper() else 1, x["obj_id"]))
        for a in cands[:3]:
            selected.append(dict(a))

    # Add stapler, phone, apple, donut
    for a in new4_metas:
        selected.append(dict(a))

    # Sort deterministically by (category, obj_id)
    cats_sorted = sorted(TRAIN_22_CATS)
    cat_to_id = {c: i for i, c in enumerate(cats_sorted)}
    selected.sort(key=lambda a: (cat_to_id[a["category"]], a["obj_id"]))

    pts_l, nrm_l, pid_l, aff_l, ext_l, zoff_l, cid_l = [], [], [], [], [], [], []
    for a in selected:
        d = np.load(a["cloud_path"])
        pts_l.append(d["points"])
        nrm_l.append(d["normals"])
        pid_l.append(d["part_ids"])
        aff_l.append(d["afford_mask"])
        ext_l.append(a["extents"])
        zoff_l.append(a["init_z_offset"])
        cid = cat_to_id[a["category"]]
        a["category_id"] = cid
        cid_l.append(cid)

    clouds_pt = out_dir / "clouds_22cat.pt"
    torch.save(
        {
            "points": torch.from_numpy(np.stack(pts_l)).float(),
            "normals": torch.from_numpy(np.stack(nrm_l)).float(),
            "part_ids": torch.from_numpy(np.stack(pid_l)).long(),
            "afford_mask": torch.from_numpy(np.stack(aff_l)).float(),
            "extents": torch.tensor(ext_l, dtype=torch.float32),
            "init_z_offset": torch.tensor(zoff_l, dtype=torch.float32),
            "category_id": torch.tensor(cid_l, dtype=torch.long),
            "categories": cats_sorted,
        },
        clouds_pt,
    )
    manifest_path = out_dir / "manifest_22cat.json"
    manifest_path.write_text(
        json.dumps(
            {
                "out_dir": str(out_dir),
                "clouds_pt": str(clouds_pt),
                "n_pts": 256,
                "categories": cats_sorted,
                "num_assets": len(selected),
                "assets": selected,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\n[22cat] Wrote {manifest_path} ({len(selected)} assets across {len(cats_sorted)} categories):")
    for c in cats_sorted:
        sub = [a["obj_id"] for a in selected if a["category"] == c]
        print(f"  {cat_to_id[c]:2d} {c:16s}: n={len(sub)} {sub}")


if __name__ == "__main__":
    main()
