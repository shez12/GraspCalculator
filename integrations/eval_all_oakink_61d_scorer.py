#!/usr/bin/env python3
"""Comprehensive evaluation & visual PDF report for the 61D pure-geometry hybrid scorer
across ALL OakInk categories (seen 10 categories [use + handover] + all 23 unseen categories).

Matches the exact visualization style of `graspcalc/score_parts.py`, `summarize.py`, and `report.py`:
- Per-object 4-panel 3D scatter PNGs: REF | best | median | worst (OakBase part colors + red contact + hand groups)
- Per-category 3-panel boxplots: total (hybrid) | s_geom (61D metric) | amp_s (61D disc), colored by intent
- Per-category Chinese summary tables + cross-object retrieval Top-1 / mean rank
- Compiled A4 landscape PDF report + JSON stats.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.image import imread
import numpy as np
import torch

sys.path.insert(0, "/home/szc/work/graspcalculator")

from graspcalc.factors import FactorConfig, contact_maps
from graspcalc.hands import PARTS, HandState, MANOHand, mirror, part_group
from graspcalc.oakink import GROUP_COLORS, load_mesh, load_obj, load_real_grasps, load_virtual_grasps, stack
from graspcalc.object_centric_amp import (
    GEOM_SUM_DIM,
    OnlineCAMPRunner,
    extract_object_centric_interaction,
    extract_surface_normal_signature,
)
from graspcalc.paths import MANO_ROOT, OAKBASE_DIR, SHAPE_DIR
from graspcalc.score_parts import PART_COLORS, load_obj_oakbase, oakbase_cat, part_labels

for _f in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Droid Sans Fallback"):
    if any(x.name == _f for x in fm.fontManager.ttflist):
        plt.rcParams["font.family"] = _f
        break

W_PDF, H_PDF = 11.69, 8.27
INTENTS = ["use", "liftup", "handover", "hold"]
INTENT_COLS = {"use": "tab:blue", "liftup": "tab:orange", "handover": "tab:green", "hold": "tab:red"}
BOX_KEYS = [("total", "total (61D hybrid)"), ("s_geom", "s_geom (61D metric)"), ("amp_s", "amp_s (61D disc)")]

OB_CAT_EXTRA = {
    "pen": "marker",
    "scissors": "scissor",
    "fryingpan": "frying_pan",
    "cameras": "camera",
    "gamecontroller": "game_controller",
    "lotion_pump": "lotion_bottle",
    "squeezable": "squeeze_tube",
}

CAT_CN = {
    "flashlight": "手电筒", "fryingpan": "平底锅", "hammer": "锤子", "knife": "刀",
    "pincer": "钳子", "power_drill": "电钻", "screwdriver": "螺丝刀", "toothbrush": "牙刷",
    "trigger_sprayer": "喷壶", "wrench": "扳手", "mug": "马克杯", "teapot": "茶壶",
    "bottle": "瓶子", "cylinder_bottle": "圆柱瓶", "bowl": "碗", "cameras": "相机",
    "cup": "杯子", "eyeglasses": "眼镜", "gamecontroller": "手柄", "headphones": "耳机",
    "lightbulb": "灯泡", "lotion_pump": "按压瓶", "mouse": "鼠标", "pen": "笔",
    "scissors": "剪刀", "squeezable": "软管", "wineglass": "高脚杯", "binoculars": "望远镜",
    "apple": "苹果", "banana": "香蕉", "donut": "甜甜圈", "phone": "手机", "stapler": "订书机",
}


def resolve_ob_cat(cat: str) -> str:
    return OB_CAT_EXTRA.get(cat, oakbase_cat(OAKBASE_DIR, cat))


def transform_hand(s: HandState, R: torch.Tensor, t: torch.Tensor) -> HandState:
    pts = s.points @ R.T + t
    wrist = s.wrist @ R.T + t
    fingers = {k: v @ R.T + t for k, v in s.fingers.items()}
    nrms = None if s.normals is None else torch.nn.functional.normalize(s.normals @ R.T, dim=-1)
    return HandState(
        points=pts, part_ids=s.part_ids, wrist=wrist,
        fingers=fingers, normals=nrms, palmar_mask=s.palmar_mask,
    )


def compute_canonical_frame(
    pts_orig: np.ndarray,
    aff_bool: np.ndarray,
    ref_R: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """PCA canonical frame (+X: afford -> other, +Z: thinnest), sign-aligned to ref_R when given."""
    center = pts_orig.mean(axis=0)
    centered = pts_orig - center
    eigvals, eigvecs = np.linalg.eigh(np.cov(centered.T))
    R = eigvecs[:, np.argsort(eigvals)[::-1]].T.copy()  # (3, 3)

    if ref_R is not None:
        # Align axis signs consistently with the reference instance (OakInk categories are pre-aligned!)
        for k in range(3):
            if float(np.dot(R[k], ref_R[k])) < 0.0:
                R[k] = -R[k]
    else:
        oth_bool = ~aff_bool
        if aff_bool.sum() > 2 and oth_bool.sum() > 2:
            if (centered[oth_bool] @ R[0]).mean() < (centered[aff_bool] @ R[0]).mean():
                R[0] = -R[0]
    if np.linalg.det(R) < 0:
        R[2] = -R[2]

    rot_pts = pts_orig @ R.T
    t = -0.5 * (rot_pts.min(axis=0) + rot_pts.max(axis=0))
    return R.astype(np.float32), t.astype(np.float32)


def visualize_4panel(path: str, title: str, panels: list):
    fig = plt.figure(figsize=(5 * len(panels), 5.6))
    for k, (name, o, lab, pts, part_ids, oc) in enumerate(panels):
        ax = fig.add_subplot(1, len(panels), k + 1, projection="3d")
        w = np.clip(np.nan_to_num(oc), 0, 1)[:, None]
        base = np.array([PART_COLORS[l % len(PART_COLORS)] for l in lab])
        ax.scatter(*o.T, c=np.clip((1 - w) * base + w * np.array([0.85, 0.0, 0.0]), 0, 1), s=2 + 6 * w[:, 0], alpha=0.8)
        ax.scatter(*pts.T, c=[GROUP_COLORS[part_group(PARTS[p])] for p in part_ids.tolist()], s=1.5, alpha=0.35)
        allp = np.concatenate([o, pts])
        c, r = (allp.max(0) + allp.min(0)) / 2, max((allp.max(0) - allp.min(0)).max() / 2, 0.02)
        ax.set_xlim(c[0] - r, c[0] + r)
        ax.set_ylim(c[1] - r, c[1] + r)
        ax.set_zlim(c[2] - r, c[2] + r)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=20, azim=-60)
        ax.set_axis_off()
        ax.set_title(name, fontsize=8.5)
    fig.suptitle(title, fontsize=10, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_boxes(R: list[dict], field: str, groups: list[str], path: str, title: str):
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    g = [c for c in groups if any(r[field] == c for r in R)]
    if not g:
        plt.close(fig)
        return False
    for a, (k, lab) in zip(ax, BOX_KEYS):
        a.boxplot(
            [[r[k] for r in R if r[field] == c] for c in g],
            showmeans=True,
            tick_labels=[f"{c}\n(n={sum(r[field] == c for r in R)})" for c in g],
        )
        rng = np.random.default_rng(0)
        for j, c in enumerate(g):
            x = [r for r in R if r[field] == c]
            if len(x) > 400:
                idx = rng.choice(len(x), 400, replace=False)
                x_plot = [x[i] for i in idx]
            else:
                x_plot = x
            a.scatter(
                rng.normal(j + 1, 0.07, len(x_plot)),
                [r[k] for r in x_plot],
                s=8, alpha=0.55,
                c=[INTENT_COLS.get(r["intent"], "tab:gray") for r in x_plot],
            )
        a.set_title(lab)
        a.set_ylim(0, 1.02)
        a.tick_params(axis="x", labelsize=8)
    for intent_name, cl in INTENT_COLS.items():
        ax[0].scatter([], [], c=cl, label=intent_name)
    ax[0].legend(fontsize=8, loc="upper right")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return True


def eval_category_run(
    *,
    run_name: str,
    cat: str,
    is_seen: bool,
    ref_spec: str,
    curated_aff_parts: list[str] | None,
    cat_grasps: list[dict],
    is_virtual,
    mano: MANOHand,
    runner: OnlineCAMPRunner,
    out_dir: Path,
    device: torch.device,
    max_viz_objs: int = 6,
    max_retr_refs: int = 25,
    max_objs_per_cat: int = 40,
) -> dict | None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ob_cat = resolve_ob_cat(cat)
    has_ob = os.path.isdir(os.path.join(OAKBASE_DIR, ob_cat))
    objs_all = list(dict.fromkeys(g["obj_id"] for g in cat_grasps))
    # Always keep ALL real objects; cap virtual objects on giant categories (e.g. 535 bottles / 167 mugs)
    real_o_all = [o for o in objs_all if not is_virtual(o)]
    virt_o_all = [o for o in objs_all if is_virtual(o)]
    if max_objs_per_cat > 0 and len(objs_all) > max_objs_per_cat:
        take_v = max(0, max_objs_per_cat - len(real_o_all))
        if take_v < len(virt_o_all) and take_v > 0:
            v_pick = np.linspace(0, len(virt_o_all) - 1, take_v, dtype=int)
            virt_o_all = [virt_o_all[i] for i in v_pick]
        objs_all = real_o_all + virt_o_all

    # Load all valid objects in the category (2048 pts for rich viz & part shares, 128 subsampled per object)
    n_pts_viz = 2048
    vocab: list[str] = []
    data: dict[str, dict] = {}
    for oid in objs_all:
        if has_ob:
            try:
                loaded = load_obj_oakbase(SHAPE_DIR, OAKBASE_DIR, ob_cat, oid, n_pts_viz)
            except Exception:
                loaded = None
            if loaded is None:
                continue
            obj, obj_n, name = loaded
            names, lab_raw, _ = part_labels(OAKBASE_DIR, ob_cat, name, obj[0].numpy())
            for pn in names:
                if pn not in vocab:
                    vocab.append(pn)
            lab = np.array([vocab.index(names[l]) for l in lab_raw], dtype=np.int64)
        else:
            try:
                mesh, name = load_mesh(SHAPE_DIR, oid)
                obj, obj_n, name = load_obj(SHAPE_DIR, oid, n_pts_viz, mesh, name)
            except Exception:
                continue
            if "object" not in vocab:
                vocab.append("object")
            lab = np.zeros(obj.shape[1], dtype=np.int64)
        gs_o = [g for g in cat_grasps if g["obj_id"] == oid]
        if not gs_o or obj.shape[1] < 32:
            continue
        data[oid] = dict(name=name, obj=obj, obj_n=obj_n, lab=lab, gs=gs_o)

    if not data:
        return None

    # Resolve reference grasp (ref_oid / ref_gid)
    ref_oid, ref_gid = "", ""
    if ref_spec and "/" in ref_spec:
        ro, rg = ref_spec.split("/", 1)
        if ro in data and any(g["gid"] == rg for g in data[ro]["gs"]):
            ref_oid, ref_gid = ro, rg
    if not ref_oid:
        real_cands = [(oid, g) for oid, d in data.items() if not is_virtual(oid) for g in d["gs"]]
        g_pick = next((x for x in real_cands if x[1]["intent"] == "use"), None)
        if g_pick is None:
            g_pick = real_cands[0] if real_cands else (next(iter(data)), data[next(iter(data))]["gs"][0])
        ref_oid, ref_gid = g_pick[0], g_pick[1]["gid"]

    d_ref = data[ref_oid]
    i_ref = next(i for i, g in enumerate(d_ref["gs"]) if g["gid"] == ref_gid)
    ref_g = d_ref["gs"][i_ref]

    # Compute part contact shares on original right-hand meshes (exact same definition as score_parts.py for part grouping & red viz)
    fcfg = FactorConfig()
    for oid, d in data.items():
        onehot = torch.nn.functional.one_hot(torch.as_tensor(d["lab"]), len(vocab)).float().to(device)
        st_r = mano(stack("pose", d["gs"]), stack("shape", d["gs"]), stack("tsl", d["gs"]))
        B = len(d["gs"])
        P_list, oc_list = [], []
        obj_g = d["obj"].to(device)
        obj_ng = d["obj_n"].to(device)
        for s0 in range(0, B, 256):
            s1 = min(B, s0 + 256)
            st_sub = HandState(
                points=st_r.points[s0:s1], part_ids=st_r.part_ids, wrist=st_r.wrist[s0:s1],
                fingers={k: v[s0:s1] for k, v in st_r.fingers.items()},
                normals=None if st_r.normals is None else st_r.normals[s0:s1],
                palmar_mask=st_r.palmar_mask,
            )
            _, oc, og = contact_maps(st_sub, obj_g, obj_ng, fcfg)
            A = og @ onehot
            P_list.append((A / A.sum((1, 2), keepdim=True).clamp_min(1e-9)).sum(1).cpu())  # (b, P)
            oc_list.append(oc.cpu())
        d["st_r"] = st_r
        d["part_share_all"] = torch.cat(P_list, dim=0)  # (B, P)
        d["oc_all"] = torch.cat(oc_list, dim=0)         # (B, 2048)

    # Determine affordance part indices (curated for seen modes; auto >= 15% of ref contact for unseen!)
    if curated_aff_parts:
        aff_ids = [vocab.index(p) for p in curated_aff_parts if p in vocab]
    else:
        ref_ps = d_ref["part_share_all"][i_ref].numpy()
        aff_ids = [pi for pi, v in enumerate(ref_ps) if v >= 0.15]
    if not aff_ids:
        aff_ids = list(range(len(vocab)))
    aff_names = [vocab[i] for i in aff_ids]

    # Build canonical left-hand 128-pt clouds + extract 61D features for every grasp in the category
    sym_ax = 1 if cat == "fryingpan" else 2
    mv = torch.ones(3, dtype=torch.float32, device=device)
    mv[sym_ax] = -1.0

    # First compute ref object's PCA frame so all sibling objects align signs cleanly
    ref_aff_bool = np.isin(d_ref["lab"], aff_ids)
    R_ref_np, _ = compute_canonical_frame(d_ref["obj"][0].numpy().astype(np.float64), ref_aff_bool, ref_R=None)

    for oid, d in data.items():
        pts_np = d["obj"][0].numpy().astype(np.float64)
        nrm_np = d["obj_n"][0].numpy().astype(np.float64)
        aff_bool = np.isin(d["lab"], aff_ids)
        R_np, t_np = compute_canonical_frame(pts_np, aff_bool, ref_R=R_ref_np)
        R_t = torch.from_numpy(R_np).to(device)
        t_t = torch.from_numpy(t_np).to(device)

        pts_c = torch.from_numpy((pts_np @ R_np.T + t_np).astype(np.float32)).to(device)
        nrm_c = torch.from_numpy((nrm_np @ R_np.T).astype(np.float32)).to(device)
        ext = (pts_c.max(dim=0).values - pts_c.min(dim=0).values).clamp(min=0.02)

        idx128 = torch.linspace(0, pts_c.shape[0] - 1, 128).long()
        op128 = (pts_c[idx128] * mv).unsqueeze(0)          # (1, 128, 3)
        on128 = (nrm_c[idx128] * mv).unsqueeze(0)          # (1, 128, 3)
        af128 = torch.from_numpy(aff_bool[idx128.numpy()].astype(np.float32)).to(device).unsqueeze(0)  # (1, 128)
        ex1 = ext.unsqueeze(0)                              # (1, 3)

        st_c = transform_hand(d["st_r"], R_t, t_t)
        st_l = mirror(st_c, axis=sym_ax)
        B = len(d["gs"])

        pf_list, cs_list, phys_list, pur_list, surf_list = [], [], [], [], []
        for s0 in range(0, B, 512):
            s1 = min(B, s0 + 512)
            b = s1 - s0
            st_sub = HandState(
                points=st_l.points[s0:s1], part_ids=st_l.part_ids, wrist=st_l.wrist[s0:s1],
                fingers={k: v[s0:s1] for k, v in st_l.fingers.items()},
                normals=None if st_l.normals is None else st_l.normals[s0:s1],
                palmar_mask=st_l.palmar_mask,
            )
            feats = extract_object_centric_interaction(
                hand=st_sub, sign=-1.0,
                obj_canon_pts=op128.expand(b, -1, -1),
                obj_canon_nrm=on128.expand(b, -1, -1),
                aff_mask=af128.expand(b, -1),
                obj_extents=ex1.expand(b, -1),
                intent_code=None,
                include_normals=True,
                chunk=512,
            )
            pf_list.append(feats["point_field"])
            cs_list.append(feats["summary_39d"])
            phys_list.append(feats["phys_valid"])
            pur_list.append(feats["aff_purity"])
            surf_list.append(extract_surface_normal_signature(feats["point_field"]))

        d["pf"] = torch.cat(pf_list, dim=0)
        d["cs"] = torch.cat(cs_list, dim=0)
        d["phys"] = torch.cat(phys_list, dim=0)
        d["pur"] = torch.cat(pur_list, dim=0)
        d["surf"] = torch.cat(surf_list, dim=0)
        d["ref61_all"] = torch.cat([d["cs"][:, :GEOM_SUM_DIM], d["surf"]], dim=-1)  # (B, 61)
        # Release heavy GPU HandState after feature extraction (keep CPU points for viz!)
        d["hand_pts_cpu"] = d["st_r"].points.cpu().numpy()
        del d["st_r"]

    def score_against_ref(ref_61_vec: torch.Tensor) -> dict[str, dict[str, np.ndarray]]:
        """Score ALL grasps on ALL objects in the category against ONE 61D pure-geometry ref."""
        from graspcalc.object_centric_amp import paired_grasp_manifold_distance

        out = {}
        ref_37 = ref_61_vec[:GEOM_SUM_DIM].unsqueeze(0)
        ref_24 = ref_61_vec[GEOM_SUM_DIM:].unsqueeze(0)
        with torch.no_grad():
            for oid, d in data.items():
                B = d["pf"].shape[0]
                amp_list, geom_list = [], []
                for s0 in range(0, B, 512):
                    s1 = min(B, s0 + 512)
                    b = s1 - s0
                    pf_b, cs_b, sf_b = d["pf"][s0:s1], d["cs"][s0:s1], d["surf"][s0:s1]
                    r61_b = ref_61_vec.unsqueeze(0).expand(b, -1)
                    if device.type == "cuda":
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            amp_b = runner.disc.predict_amp_score(pf_b, cs_b, r61_b).float()
                    else:
                        amp_b = runner.disc.predict_amp_score(pf_b, cs_b, r61_b).float()
                    dg_b = paired_grasp_manifold_distance(cs_b, sf_b, ref_37.expand(b, -1), ref_24.expand(b, -1))
                    sg_b = torch.exp(-dg_b / runner.geom_sigma)
                    amp_list.append(amp_b)
                    geom_list.append(sg_b)
                amp_s = torch.cat(amp_list, dim=0)
                s_geom = torch.cat(geom_list, dim=0)
                phys = d["phys"]
                total = phys * (runner.geom_weight * s_geom + (1.0 - runner.geom_weight) * amp_s)
                out[oid] = dict(
                    total=total.cpu().numpy(),
                    s_geom=s_geom.cpu().numpy(),
                    amp_s=amp_s.cpu().numpy(),
                    phys=phys.cpu().numpy(),
                    aff_pur=d["pur"].cpu().numpy(),
                )
        return out

    # 1) Score entire category against the SINGLE chosen reference grasp
    ref_61 = d_ref["ref61_all"][i_ref]
    res = score_against_ref(ref_61)

    share_str = lambda ps: " ".join(f"{vocab[p]} {v * 100:.0f}%" for p, v in enumerate(ps.tolist()) if v > 0.01)
    rows_all = []
    viz_oids = []
    # Prioritize real objects first, then evenly spaced virtual objects for visual panels
    real_oids = [o for o in data if not is_virtual(o)]
    virt_oids = [o for o in data if is_virtual(o)]
    if len(virt_oids) > max(0, max_viz_objs - len(real_oids)):
        take_v = max(0, max_viz_objs - len(real_oids))
        v_idx = np.linspace(0, len(virt_oids) - 1, take_v, dtype=int) if take_v > 0 else []
        chosen_viz = set(real_oids[:max_viz_objs] + [virt_oids[i] for i in v_idx])
    else:
        chosen_viz = set((real_oids + virt_oids)[:max_viz_objs])

    legend = ", ".join(f"{n}={['grey', 'blue', 'green', 'yellow', 'purple'][k % 5]}" for k, n in enumerate(vocab))
    for oid, d in data.items():
        r = res[oid]
        rows = []
        for i, g in enumerate(d["gs"]):
            is_ref = (oid == ref_oid and i == i_ref)
            ps = d["part_share_all"][i]
            ps_dict = {vocab[p]: float(v) for p, v in enumerate(ps.tolist())}
            cls = "no contact" if sum(ps_dict.values()) < 1e-6 else "+".join(
                k for k, v in sorted(ps_dict.items(), key=lambda kv: -kv[1]) if v > 0.15
            )
            rows.append(dict(
                obj_id=oid, obj=d["name"], gid=g["gid"], intent=g["intent"], is_ref=is_ref,
                total=float(r["total"][i]), s_geom=float(r["s_geom"][i]),
                amp_s=float(r["amp_s"][i]), phys=float(r["phys"][i]),
                aff_pur=float(r["aff_pur"][i]), part_share=ps_dict, cls=cls,
            ))
        order = sorted(range(len(rows)), key=lambda i: -rows[i]["total"])
        cand = [i for i in order if not rows[i]["is_ref"]]
        # Compute within-object rank & percentile (excluding ref)
        for rk, idx_c in enumerate(cand):
            rows[idx_c]["rank"] = rk + 1
            rows[idx_c]["n"] = len(cand)
            rows[idx_c]["pct"] = 1.0 - rk / max(len(cand) - 1, 1)
        if oid in chosen_viz and len(cand) >= 1:
            pick = [("best", cand[0]), ("median", cand[len(cand) // 2]), ("worst", cand[-1])]
            panels = [(
                f"REF {ref_oid}/{ref_gid} ({ref_g['intent']})\n{share_str(d_ref['part_share_all'][i_ref])}",
                d_ref["obj"][0].numpy(), d_ref["lab"], d_ref["hand_pts_cpu"][i_ref], mano.part_ids,
                d_ref["oc_all"][i_ref].numpy(),
            )]
            for tag, idx_p in pick:
                x = rows[idx_p]
                panels.append((
                    f"{tag}: {x['gid'][:8]} ({x['intent']})\n"
                    f"S={x['total']:.2f} geom={x['s_geom']:.2f} amp={x['amp_s']:.2f} phys={x['phys']:.2f}\n"
                    f"{share_str(d['part_share_all'][idx_p])}",
                    d["obj"][0].numpy(), d["lab"], d["hand_pts_cpu"][idx_p], mano.part_ids,
                    d["oc_all"][idx_p].numpy(),
                ))
            visualize_4panel(
                str(out_dir / f"viz_{oid}.png"),
                f"[{run_name}] {d['name']} ({oid}) vs ONE 61D ref {ref_oid}/{ref_gid[:8]} | parts: {legend}; red = contact",
                panels,
            )
            viz_oids.append(oid)
        rows_all.extend(rows[i] for i in order)

    # 2) Cross-object retrieval check (real grasp -> rank of transferred copy on virtual objects)
    real_pairs = [(o, i, g) for o in real_oids for i, g in enumerate(data[o]["gs"])]
    if len(real_pairs) > max_retr_refs:
        rng = np.random.default_rng(42)
        pick_r = rng.choice(len(real_pairs), max_retr_refs, replace=False)
        real_pairs = [real_pairs[i] for i in sorted(pick_r)]
    # Pre-index virtual (oid, idx) by gid
    virt_by_gid: dict[str, list[tuple[str, int]]] = collections.defaultdict(list)
    for oid in virt_oids:
        for i, g in enumerate(data[oid]["gs"]):
            virt_by_gid[g["gid"]].append((oid, i))

    retr = []
    all_ranks = []
    for roid, ridx, rg in real_pairs:
        hits = virt_by_gid.get(rg["gid"], [])
        if not hits:
            continue
        r_sc = score_against_ref(data[roid]["ref61_all"][ridx])
        rks = [int((r_sc[oid]["total"] > r_sc[oid]["total"][hi]).sum()) + 1 for oid, hi in hits]
        ns = [len(data[oid]["gs"]) for oid, _ in hits]
        all_ranks.extend(rks)
        retr.append(dict(
            ref=f"{roid}/{rg['gid']}", intent=rg["intent"],
            n_objects=len(hits), top1=float(np.mean(np.array(rks) == 1)),
            mean_rank=float(np.mean(rks)), mean_n=float(np.mean(ns)),
        ))

    # 3) Boxplots (part_summary.png + intent_summary.png)
    R_cand = [r for r in rows_all if not r["is_ref"]]
    classes = sorted(set(r["cls"] for r in R_cand), key=lambda c: -np.mean([r["total"] for r in R_cand if r["cls"] == c]))
    has_part_box = plot_boxes(
        R_cand, "cls", classes[:10], str(out_dir / "part_summary.png"),
        f"{run_name} ({'SEEN' if is_seen else 'UNSEEN'}) vs ONE 61D ref {ref_oid}/{ref_gid[:8]}: by contacted parts",
    )
    has_intent_box = plot_boxes(
        R_cand, "intent", INTENTS, str(out_dir / "intent_summary.png"),
        f"{run_name} ({'SEEN' if is_seen else 'UNSEEN'}) vs ONE 61D ref {ref_oid}/{ref_gid[:8]}: by intent",
    )

    # Summary stats
    ref_intent = ref_g["intent"]
    same_int = [r["total"] for r in R_cand if r["intent"] == ref_intent]
    diff_int = [r["total"] for r in R_cand if r["intent"] != ref_intent]
    ref_cls = rows_all[[r["is_ref"] for r in rows_all].index(True)]["cls"]
    same_cls = [r["total"] for r in R_cand if r["cls"] == ref_cls]
    diff_cls = [r["total"] for r in R_cand if r["cls"] != ref_cls]

    summary = dict(
        run_name=run_name, cat=cat, is_seen=is_seen,
        ref=f"{ref_oid}/{ref_gid}", ref_intent=ref_intent, ref_cls=ref_cls,
        afford_parts=aff_names, parts=vocab,
        n_objects=len(data), n_grasps=len(R_cand),
        mean_total=float(np.mean([r["total"] for r in R_cand])) if R_cand else 0.0,
        mean_s_geom=float(np.mean([r["s_geom"] for r in R_cand])) if R_cand else 0.0,
        mean_amp_s=float(np.mean([r["amp_s"] for r in R_cand])) if R_cand else 0.0,
        mean_phys=float(np.mean([r["phys"] for r in R_cand])) if R_cand else 0.0,
        same_part_mean=float(np.mean(same_cls)) if same_cls else float("nan"),
        diff_part_mean=float(np.mean(diff_cls)) if diff_cls else float("nan"),
        same_intent_mean=float(np.mean(same_int)) if same_int else float("nan"),
        diff_intent_mean=float(np.mean(diff_int)) if diff_int else float("nan"),
        retr_pairs=len(all_ranks),
        retr_top1=float(np.mean(np.array(all_ranks) == 1)) if all_ranks else float("nan"),
        retr_mean_rank=float(np.mean(all_ranks)) if all_ranks else float("nan"),
        viz_oids=viz_oids,
        has_part_box=has_part_box,
        has_intent_box=has_intent_box,
        out_dir=str(out_dir),
    )

    with open(out_dir / "meta.json", "w") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    with open(out_dir / "scores.json", "w") as f:
        json.dump(rows_all, f)
    with open(out_dir / "retrieval.json", "w") as f:
        json.dump(retr, f, indent=1)

    # Free GPU memory cleanly before next category
    for d in data.values():
        for k in ("pf", "cs", "phys", "pur", "surf", "ref61_all"):
            d.pop(k, None)
    torch.cuda.empty_cache()

    print(
        f"[{run_name:30s}] {'SEEN  ' if is_seen else 'UNSEEN'} | objs={len(data):3d} grasps={len(R_cand):5d} | "
        f"same_part={summary['same_part_mean']:.3f} vs diff_part={summary['diff_part_mean']:.3f} | "
        f"retr_top1={summary['retr_top1']*100 if not np.isnan(summary['retr_top1']) else -1:5.1f}% "
        f"(rank={summary['retr_mean_rank'] if not np.isnan(summary['retr_mean_rank']) else -1:.2f}, n={len(all_ranks)})",
        flush=True,
    )
    return summary


def pdf_page(title: str):
    fig = plt.figure(figsize=(W_PDF, H_PDF))
    fig.text(0.04, 0.96, title, fontsize=15, weight="bold", va="top")
    return fig


def pdf_table(fig, rect, header, rows, fs=8.0):
    ax = fig.add_axes(rect)
    ax.axis("off")
    if not rows:
        return
    t = ax.table(cellText=rows, colLabels=header, loc="upper center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(fs)
    t.scale(1, 1.25)
    for (r, _), c in t.get_celld().items():
        if r == 0:
            c.set_facecolor("#dde6f3")
            c.set_text_props(weight="bold")


def build_pdf_report(summaries: list[dict], pdf_path: Path):
    with PdfPages(str(pdf_path)) as pdf:
        # Page 1: Method + Global Overview Table (Seen vs Unseen)
        seen = [s for s in summaries if s["is_seen"]]
        unseen = [s for s in summaries if not s["is_seen"]]
        fig = pdf_page("61D 纯几何混合打分器（s_geom + cAMP）全量 OakInk 数据集检测报告")
        intro = [
            "打分公式：S = phys_valid × (0.5 × s_geom + 0.5 × amp_s)，全程纯几何 61D（37D 空间/朝向 + 24D 法向/对向力），无 intent_code、无离散查表。",
            "测试方式：每个类别/模式仅取 1 个真实参考抓取（Single-Ref 热插拔 score_with_custom_ref），对该类别所有真实+虚拟物体上的全部抓取打分。",
            f"覆盖范围：{len(summaries)} 组评测（Seen 10 类 × use/handover = {len(seen)} 组；Unseen 零样本新类别 = {len(unseen)} 组），共评估 {sum(s['n_grasps'] for s in summaries):,} 条候选抓取。",
        ]
        fig.text(0.04, 0.90, "\n".join(intro), fontsize=9.5, va="top", linespacing=1.45)

        def _agg_row(label, grp):
            if not grp:
                return None
            sp = [s["same_part_mean"] for s in grp if not np.isnan(s["same_part_mean"])]
            dp = [s["diff_part_mean"] for s in grp if not np.isnan(s["diff_part_mean"])]
            rt = [s["retr_top1"] for s in grp if not np.isnan(s["retr_top1"])]
            rk = [s["retr_mean_rank"] for s in grp if not np.isnan(s["retr_mean_rank"])]
            return [
                label, len(grp), sum(s["n_objects"] for s in grp), sum(s["n_grasps"] for s in grp),
                f"{np.mean(sp):.3f}" if sp else "-", f"{np.mean(dp):.3f}" if dp else "-",
                f"+{np.mean(sp)-np.mean(dp):.3f}" if (sp and dp) else "-",
                f"{np.mean(rt)*100:.1f}%" if rt else "-", f"{np.mean(rk):.2f}" if rk else "-",
            ]

        agg_rows = [r for r in [
            _agg_row("Seen 10 类 (use)", [s for s in seen if s["run_name"].endswith("__use")]),
            _agg_row("Seen 10 类 (handover)", [s for s in seen if not s["run_name"].endswith("__use")]),
            _agg_row("Unseen 零样本新类别", unseen),
            _agg_row("全部汇总", summaries),
        ] if r]
        pdf_table(
            fig, [0.04, 0.62, 0.92, 0.19],
            ["分组", "评测数", "物体数", "候选抓取数", "同部件均值", "异部件均值", "部件区分度Δ", "跨物体Top-1", "平均名次"],
            agg_rows, fs=8.5,
        )

        # Detailed per-run overview table (paginated 22 rows per page)
        def _detail_row(s):
            sp = f"{s['same_part_mean']:.3f}" if not np.isnan(s["same_part_mean"]) else "-"
            dp = f"{s['diff_part_mean']:.3f}" if not np.isnan(s["diff_part_mean"]) else "-"
            rt = f"{s['retr_top1']*100:.1f}%" if not np.isnan(s["retr_top1"]) else "-"
            rk = f"{s['retr_mean_rank']:.2f}" if not np.isnan(s["retr_mean_rank"]) else "-"
            return [
                s["run_name"], "Seen" if s["is_seen"] else "Unseen",
                s["n_objects"], s["n_grasps"],
                f"{s['mean_total']:.3f}", f"{s['mean_s_geom']:.3f}", f"{s['mean_amp_s']:.3f}",
                sp, dp, rt, rk,
            ]

        hdr = ["类别/模式", "类型", "物体", "抓取", "总分", "s_geom", "amp_s", "同部件", "异部件", "Top-1", "均名次"]
        pdf_table(fig, [0.04, 0.04, 0.92, 0.55], hdr, [_detail_row(s) for s in summaries[:18]], fs=7.5)
        pdf.savefig(fig, dpi=140)
        plt.close(fig)

        for start in range(18, len(summaries), 26):
            fig = pdf_page(f"全量汇总表（续 {start+1}–{min(start+26, len(summaries))} / {len(summaries)}）")
            pdf_table(fig, [0.04, 0.06, 0.92, 0.84], hdr, [_detail_row(s) for s in summaries[start:start+26]], fs=7.5)
            pdf.savefig(fig, dpi=140)
            plt.close(fig)

        # Per-category visual pages (exact report.py style)
        for s in summaries:
            cn = CAT_CN.get(s["cat"], s["cat"])
            rdir = Path(s["out_dir"])
            rows_all = json.load(open(rdir / "scores.json"))
            R_cand = [r for r in rows_all if not r["is_ref"]]
            if not R_cand:
                continue

            # Stats + Boxplots page
            fig = pdf_page(
                f"{cn} ({s['run_name']}) [{'Seen' if s['is_seen'] else 'Unseen'}]  |  "
                f"REF {s['ref']} ({s['ref_intent']}, afford={','.join(s['afford_parts'])})"
            )
            classes = sorted(set(r["cls"] for r in R_cand), key=lambda c: -np.mean([r["total"] for r in R_cand if r["cls"] == c]))
            trows = []
            for c in classes[:8]:
                x = [r for r in R_cand if r["cls"] == c]
                t = np.array([r["total"] for r in x])
                trows.append([
                    c[:22], len(x), f"{t.mean():.3f}", f"{np.median(t):.3f}", f"[{t.min():.2f},{t.max():.2f}]",
                    f"{np.mean([r['s_geom'] for r in x]):.2f}", f"{np.mean([r['amp_s'] for r in x]):.2f}",
                    f"{np.mean([r['phys'] for r in x]):.2f}", f"{np.mean([r['pct'] for r in x]):.2f}",
                    sum(r["rank"] == 1 for r in x),
                ])
            pdf_table(
                fig, [0.03, 0.62, 0.94, 0.28],
                ["接触部件", "数量", "总分均值", "中位", "[最小,最大]", "s_geom", "amp_s", "phys", "百分位", "Top-1"],
                trows, fs=7.5,
            )
            if s["has_part_box"] and (rdir / "part_summary.png").is_file():
                ax1 = fig.add_axes([0.02, 0.31, 0.96, 0.29])
                ax1.imshow(imread(str(rdir / "part_summary.png")))
                ax1.axis("off")
            if s["has_intent_box"] and (rdir / "intent_summary.png").is_file():
                ax2 = fig.add_axes([0.02, 0.02, 0.96, 0.29])
                ax2.imshow(imread(str(rdir / "intent_summary.png")))
                ax2.axis("off")
            pdf.savefig(fig, dpi=130)
            plt.close(fig)

            # Per-object 4-panel 3D visualizations (3 objects per page, identical to report.py!)
            v_oids = s["viz_oids"]
            for i in range(0, len(v_oids), 3):
                fig = pdf_page(
                    f"{cn} ({s['run_name']}) 逐物体可视化（{i+1}–{min(i+3, len(v_oids))}/{len(v_oids)}）"
                    "  第1格=参考，其后=最好/中位/最差"
                )
                for j, oid in enumerate(v_oids[i:i+3]):
                    vp = rdir / f"viz_{oid}.png"
                    if vp.is_file():
                        ax = fig.add_axes([0.01, 0.63 - j * 0.30, 0.98, 0.29])
                        ax.imshow(imread(str(vp)))
                        ax.axis("off")
                pdf.savefig(fig, dpi=130)
                plt.close(fig)

    print(f"\n[report] Saved full visual PDF -> {pdf_path} ({pdf_path.stat().st_size / 1e6:.1f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default="/home/szc/work/graspcalculator/refs_camp_by_cat/camp_expert_bank_univ61.pt")
    ap.add_argument("--out_root", default="/home/szc/work/graspcalculator/reports/eval_all_oakink_61d_hybrid")
    ap.add_argument("--pdf_out", default="/home/szc/work/graspcalculator/reports/all_oakink_61d_hybrid_scorer_report.pdf")
    ap.add_argument("--max_viz_objs", type=int, default=6)
    ap.add_argument("--max_retr_refs", type=int, default=20)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runner = OnlineCAMPRunner(bank_path=args.bank, device=dev)
    mano = MANOHand(MANO_ROOT, device=dev)
    print(
        f"[eval_all] Loaded 61D hybrid scorer (pure_geom_61d={runner.disc.pure_geom_61d}, "
        f"geom_weight={runner.geom_weight}, geom_sigma={runner.geom_sigma})",
        flush=True,
    )

    real_g = load_real_grasps(SHAPE_DIR)
    virt_g = load_virtual_grasps(SHAPE_DIR, real_g)
    is_virtual = {g["obj_id"] for g in virt_g}.__contains__
    by_cat: dict[str, list[dict]] = collections.defaultdict(list)
    for g in real_g + virt_g:
        by_cat[g["cat"]].append(g)

    camp_idx = json.load(open("/home/szc/work/graspcalculator/refs_camp_by_cat/camp_univ_index.json"))
    seen_cats = set(camp_idx["categories"])

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    summaries = []

    # 1) All 20 seen modes (10 categories x use + handover) — validates same-object multi-ref!
    for m in camp_idx["modes"]:
        cat = m["category"]
        s = eval_category_run(
            run_name=m["name"],
            cat=cat,
            is_seen=True,
            ref_spec=m["ref"],
            curated_aff_parts=m.get("afford_parts"),
            cat_grasps=by_cat[cat],
            is_virtual=is_virtual,
            mano=mano,
            runner=runner,
            out_dir=out_root / m["name"],
            device=dev,
            max_viz_objs=args.max_viz_objs,
            max_retr_refs=args.max_retr_refs,
        )
        if s is not None:
            summaries.append(s)

    # 2) All remaining unseen OakInk categories — zero-shot single-ref hot-plug validation!
    for cat in sorted(by_cat):
        if cat in seen_cats:
            continue
        s = eval_category_run(
            run_name=f"{cat}__zeroshot",
            cat=cat,
            is_seen=False,
            ref_spec="",
            curated_aff_parts=None,
            cat_grasps=by_cat[cat],
            is_virtual=is_virtual,
            mano=mano,
            runner=runner,
            out_dir=out_root / f"{cat}__zeroshot",
            device=dev,
            max_viz_objs=args.max_viz_objs,
            max_retr_refs=args.max_retr_refs,
        )
        if s is not None:
            summaries.append(s)

    with open(out_root / "all_summaries.json", "w") as f:
        json.dump(summaries, f, indent=1, ensure_ascii=False)

    build_pdf_report(summaries, Path(args.pdf_out))
    print(f"[eval_all] Completed {len(summaries)} evaluations in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
