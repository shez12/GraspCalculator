"""Grasp-quality reward from graspcalculator (https://github.com/shez12/GraspCalculator).

Supports two backends:
- "analytic": exact F1 * gate(F4p) * F4d scorer.
- "transformer": distilled reference-conditioned Point Transformer scorer (fp16 GPU).

Scoring trigger (controlled by cfg.reward.grasp_score_interval):
- interval > 0: every `interval` simulation steps after reset (episode_length_buf % interval == 0).
- interval <= 0: once when the object is first lifted.
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

GRASP_TERMS = ("grasp_score", "grasp_f1", "grasp_f4p", "grasp_f4d", "grasp_scored")


def _origin(el):
    from scipy.spatial.transform import Rotation

    T = np.eye(4)
    o = el.find("origin")
    if o is not None:
        T[:3, :3] = Rotation.from_euler("xyz", [float(v) for v in o.get("rpy", "0 0 0").split()]).as_matrix()
        T[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
    return T


def _object_points(urdf_path: str, n_pts: int, afford: int, other: int, seed: int = 0):
    """Surface points / normals / part labels of an object URDF in its root-link frame."""
    import trimesh
    from graspcalc.objects import axis_part_labels

    root = ET.parse(urdf_path).getroot()
    meshes, primitive = [], True
    for c in root.iter("collision"):
        g = c.find("geometry")
        if g.find("box") is not None:
            m = trimesh.creation.box(extents=[float(v) for v in g.find("box").get("size").split()])
        elif g.find("cylinder") is not None:
            cy = g.find("cylinder")
            m = trimesh.creation.cylinder(radius=float(cy.get("radius")), height=float(cy.get("length")))
        elif g.find("sphere") is not None:
            m = trimesh.creation.icosphere(radius=float(g.find("sphere").get("radius")))
        elif g.find("mesh") is not None:
            me = g.find("mesh")
            m = trimesh.load(str(Path(urdf_path).parent / me.get("filename")), force="mesh")
            if me.get("scale"):
                m.apply_scale([float(v) for v in me.get("scale").split()])
            primitive = False
        else:
            continue
        m.apply_transform(_origin(c))
        meshes.append(m)
    merged = trimesh.util.concatenate(meshes)
    face_part = np.concatenate([np.full(len(m.faces), i) for i, m in enumerate(meshes)])
    pts, fi = trimesh.sample.sample_surface(merged, n_pts, seed=seed)
    nrm = merged.face_normals[fi]
    if primitive and len(meshes) == 2:
        lab = np.where(face_part[fi] == 0, afford, other)
    elif primitive:
        lab = np.full(n_pts, afford)
    else:
        lab = np.where(axis_part_labels(pts) == 1, other, afford)
    return pts, nrm, lab


def _quat_to_mat(q):  # (..., 4) wxyz -> (..., 3, 3)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        ],
        -1,
    ).view(*q.shape[:-1], 3, 3)


def init_grasp_scorer(env) -> None:
    """Called once after allocate_state_buffers. No-op unless ref or ref_dir is set."""
    rew = env.cfg.reward
    env._grasp_scorer = None
    env._camp_runner = None
    env._grasp_scorers_by_cat = None
    env._grasp_asset_cat_ids = None
    env._grasp_multi_mode = False
    env._grasp_ref_names = []
    env._grasp_cat_to_ref_ids = None
    env._grasp_ref_aff_per_asset = None
    env._grasp_ref_lab_per_asset = None
    env._grasp_ref_local_axis_per_asset = None
    env._grasp_env_aff_128 = None
    env._grasp_env_s_ax_128 = None
    env._grasp_env_lax_3 = None
    env._agnostic_pool_r61 = None
    env._grasp_backend = "analytic"
    env._grasp_terms = {k: torch.zeros(env.num_envs, device=env.device) for k in GRASP_TERMS}
    ref_dir = getattr(rew, "grasp_score_ref_dir", "")
    camp_bank = getattr(rew, "grasp_score_camp_bank", "")
    if not rew.grasp_score_ref and not ref_dir and not camp_bank:
        return
    if rew.graspcalc_root not in sys.path:
        sys.path.insert(0, rew.graspcalc_root)
    from graspcalc.hands import URDFHand
    from graspcalc.robots import sharpa_ha4

    repo_root = Path(__file__).resolve().parents[4]
    robot_urdf = Path(env.cfg.assets.robot_urdf)
    robot_urdf = robot_urdf if robot_urdf.is_absolute() else repo_root / robot_urdf
    backend = getattr(rew, "grasp_score_backend", "analytic")
    env._grasp_backend = backend
    pts_per_link = 64 if backend in ("object_centric_amp", "camp") else 128
    env._grasp_hand = URDFHand(sharpa_ha4("left", urdf_path=str(robot_urdf), points_per_link=pts_per_link), device=env.device)

    if backend in ("object_centric_amp", "camp"):
        from graspcalc.object_centric_amp import OnlineCAMPRunner

        bank_path = camp_bank or str(Path(ref_dir) / "camp_expert_bank.pt")
        if not bank_path or not Path(bank_path).is_file():
            raise FileNotFoundError(f"cAMP backend requires valid grasp_score_camp_bank, got: {bank_path!r}")
        asset_clouds = getattr(env, "_asset_clouds", None)
        if asset_clouds is None or "categories" not in asset_clouds:
            raise ValueError("object_centric_amp backend requires dataset_manifest with per-asset categories")

        runner = OnlineCAMPRunner(
            bank_path=bank_path,
            device=env.device,
            lr=float(getattr(rew, "grasp_score_camp_lr", 3e-4)),
            w_gp=float(getattr(rew, "grasp_score_camp_gp_weight", 5.0)),
            chunk=max(int(rew.grasp_score_chunk), 512),
        )
        cats_list = list(asset_clouds["categories"])
        cat_to_ref_ids: dict[int, list[int]] = {cid: [] for cid in range(len(cats_list))}
        scorers_proxy = {}
        for entry in runner.modes:
            if entry["category"] not in cats_list:
                continue
            cid = cats_list.index(entry["category"])
            mid = int(entry["mode_id"])
            cat_to_ref_ids[cid].append(mid)
            scorers_proxy[mid] = SimpleNamespace(ref_ori_lat=float(entry.get("ref_ori_lat", 0.0)))

        for cid, cname in enumerate(cats_list):
            if not cat_to_ref_ids[cid]:
                raise ValueError(f"No cAMP modes found for category '{cname}' in {bank_path}")

        env._camp_runner = runner
        env._grasp_scorer = runner
        env._grasp_multi_mode = len(runner.modes) > len(cats_list)
        env._grasp_scorers_by_cat = scorers_proxy
        env._grasp_ref_entries = runner.modes
        env._grasp_ref_names = [m["name"] for m in runner.modes]
        env._grasp_cat_to_ref_ids = {
            cid: torch.tensor(rids, dtype=torch.long, device=env.device)
            for cid, rids in cat_to_ref_ids.items()
        }
        env._grasp_asset_cat_ids = asset_clouds["category_id"].to(env.device, dtype=torch.long)
        vocab = [rew.grasp_score_afford_part, "other"]
        afford, other = 0, 1
    elif backend == "transformer":
        from graspcalc.transformer_scorer import TransformerGraspScorer

        ckpt = getattr(rew, "grasp_score_transformer_ckpt", "")
        if not ckpt:
            raise ValueError("grasp_score_backend='transformer' requires grasp_score_transformer_ckpt")
        env._grasp_scorer = TransformerGraspScorer.from_checkpoint(
            ckpt_path=ckpt,
            ref_path=rew.grasp_score_ref,
            afford_parts=(rew.grasp_score_afford_part,),
            device=env.device,
            use_fp16=True,
        )
        vocab = [rew.grasp_score_afford_part, "other"]
        afford, other = 0, 1
    elif ref_dir:
        import json

        if backend == "invariant_v2":
            from graspcalc.invariant_scorer import InvariantGraspScorer as _ScorerCls
        else:
            from graspcalc.scorer import GraspScorer as _ScorerCls

        asset_clouds = getattr(env, "_asset_clouds", None)
        if asset_clouds is None or "categories" not in asset_clouds:
            raise ValueError("grasp_score_ref_dir requires dataset_manifest with per-asset categories")
        ref_dir_p = Path(ref_dir)
        multi_idx_p = ref_dir_p / "multi_index.json"
        scorers_by_cat = {}
        if multi_idx_p.is_file():
            env._grasp_multi_mode = True
            multi_idx = json.loads(multi_idx_p.read_text())
            cats_list = list(asset_clouds["categories"])
            cat_to_ref_ids: dict[int, list[int]] = {cid: [] for cid in range(len(cats_list))}
            ref_entries_filtered = []
            for entry in multi_idx["refs"]:
                if entry["category"] not in cats_list:
                    continue
                cid = cats_list.index(entry["category"])
                rid = len(ref_entries_filtered)
                scorers_by_cat[rid] = _ScorerCls.from_file(
                    str(entry["path"]),
                    [rew.grasp_score_afford_part],
                    device=env.device,
                    chunk=rew.grasp_score_chunk,
                )
                cat_to_ref_ids[cid].append(rid)
                ref_entries_filtered.append(entry)
            for cid, cname in enumerate(cats_list):
                if not cat_to_ref_ids[cid]:
                    raise ValueError(f"No references found for category '{cname}' in {multi_idx_p}")
            env._grasp_ref_entries = ref_entries_filtered
            env._grasp_ref_names = [e["name"] for e in ref_entries_filtered]
            env._grasp_cat_to_ref_ids = {
                cid: torch.tensor(rids, dtype=torch.long, device=env.device)
                for cid, rids in cat_to_ref_ids.items()
            }
        else:
            for cid, cname in enumerate(asset_clouds["categories"]):
                cand = ref_dir_p / f"{cname}.pt"
                if not cand.exists():
                    if rew.grasp_score_ref:
                        cand = Path(rew.grasp_score_ref)
                    else:
                        raise FileNotFoundError(f"Missing per-category ref for '{cname}': {cand}")
                scorers_by_cat[cid] = _ScorerCls.from_file(
                    str(cand),
                    [rew.grasp_score_afford_part],
                    device=env.device,
                    chunk=rew.grasp_score_chunk,
                )
            env._grasp_ref_names = list(asset_clouds["categories"])
        env._grasp_scorers_by_cat = scorers_by_cat
        env._grasp_asset_cat_ids = asset_clouds["category_id"].to(env.device, dtype=torch.long)
        env._grasp_scorer = scorers_by_cat[0]
        vocab = env._grasp_scorer.vocab
        afford = vocab.index(rew.grasp_score_afford_part)
        other = next(i for i in range(len(vocab)) if i != afford)
    else:
        if backend == "invariant_v2":
            from graspcalc.invariant_scorer import InvariantGraspScorer as _ScorerCls
        else:
            from graspcalc.scorer import GraspScorer as _ScorerCls

        env._grasp_scorer = _ScorerCls.from_file(
            rew.grasp_score_ref,
            [rew.grasp_score_afford_part],
            device=env.device,
            chunk=rew.grasp_score_chunk,
        )
        vocab = env._grasp_scorer.vocab
        afford = vocab.index(rew.grasp_score_afford_part)
        other = next(i for i in range(len(vocab)) if i != afford)

    # Prefer pre-cached OakInk asset clouds when dataset_manifest was used
    asset_clouds = getattr(env, "_asset_clouds", None)
    env._grasp_obj_local_axis = None
    if asset_clouds is not None:
        pts = asset_clouds["points"].to(env.device, dtype=torch.float32)
        nrm = asset_clouds["normals"].to(env.device, dtype=torch.float32)
        aff = asset_clouds["afford_mask"].to(env.device, dtype=torch.float32)
        env._grasp_obj_pts = pts
        env._grasp_obj_nrm = nrm
        env._grasp_obj_aff = aff
        env._grasp_obj_lab = torch.where(aff > 0.5, torch.full_like(aff, afford, dtype=torch.long), torch.full_like(aff, other, dtype=torch.long))
        if "local_axis" in asset_clouds:
            env._grasp_obj_local_axis = asset_clouds["local_axis"].to(env.device, dtype=torch.float32)
        n_assets = pts.shape[0]
        if env._grasp_multi_mode and getattr(env, "_asset_manifest_assets", None) is not None and "part_ids" in asset_clouds:
            num_refs = len(env._grasp_scorers_by_cat)
            m_assets = env._asset_manifest_assets
            pids_all = asset_clouds["part_ids"].to(env.device, dtype=torch.long)  # (A, M)
            M = pts.shape[1]
            ref_aff_table = aff.unsqueeze(0).repeat(num_refs, 1, 1)  # (R, A, M)
            base_lax = (
                env._grasp_obj_local_axis
                if env._grasp_obj_local_axis is not None
                else torch.zeros((n_assets, 3), dtype=torch.float32, device=env.device)
            )
            ref_lax_table = base_lax.unsqueeze(0).repeat(num_refs, 1, 1)  # (R, A, 3)

            for rid, entry in enumerate(env._grasp_ref_entries):
                rcat = entry["category"]
                raff_names = set(entry.get("afford_parts", []))
                for ai, a_meta in enumerate(m_assets):
                    if a_meta["category"] != rcat:
                        continue
                    pnames = a_meta["part_names"]
                    hit_pis = [pi for pi, pn in enumerate(pnames) if pn in raff_names]
                    if not hit_pis:
                        continue
                    mask_am = torch.zeros(M, dtype=torch.bool, device=env.device)
                    for pi in hit_pis:
                        mask_am |= (pids_all[ai] == pi)
                    ref_aff_table[rid, ai] = mask_am.float()

                    # Compute ref-specific directed axis (exclude battery on power_drill)
                    wrk_pis = [
                        pi for pi, pn in enumerate(pnames)
                        if pi not in hit_pis and "battery" not in pn
                    ]
                    if wrk_pis:
                        wrk_m = torch.zeros(M, dtype=torch.bool, device=env.device)
                        for pi in wrk_pis:
                            wrk_m |= (pids_all[ai] == pi)
                    else:
                        wrk_m = ~mask_am
                    if mask_am.sum() > 2 and wrk_m.sum() > 2:
                        v = pts[ai, wrk_m].mean(dim=0) - pts[ai, mask_am].mean(dim=0)
                        vn = torch.norm(v)
                        if vn > 1e-4:
                            ref_lax_table[rid, ai] = v / vn

            env._grasp_ref_aff_per_asset = ref_aff_table
            env._grasp_ref_lab_per_asset = torch.where(
                ref_aff_table > 0.5,
                torch.full_like(ref_aff_table, afford, dtype=torch.long),
                torch.full_like(ref_aff_table, other, dtype=torch.long),
            )
            env._grasp_ref_local_axis_per_asset = ref_lax_table
            # Refresh invalidated obs caches so PointNet dynamically picks up multi-ref tables
            env._obs_asset_pts = None
            env._obs_asset_nrm = None
            env._obs_asset_afford = None
            env._obs_asset_s_ax = None
    else:
        P, N, L = [], [], []
        for path in env._object_urdf_paths:
            p, n, l = _object_points(path, rew.grasp_score_obj_pts, afford, other)
            P.append(p), N.append(n), L.append(l)
        env._grasp_obj_pts = torch.tensor(np.stack(P), dtype=torch.float32, device=env.device)
        env._grasp_obj_nrm = torch.tensor(np.stack(N), dtype=torch.float32, device=env.device)
        env._grasp_obj_lab = torch.tensor(np.stack(L), dtype=torch.long, device=env.device)
        env._grasp_obj_aff = (env._grasp_obj_lab == afford).float()
        n_assets = len(P)

    env._grasp_body_names = list(env.robot.body_names)
    if getattr(env, "_camp_runner", None) is not None and asset_clouds is not None:
        m_pts = env._grasp_obj_pts.shape[1]
        idx128 = torch.linspace(0, m_pts - 1, 128, device=env.device).long()
        env._camp_pts_128 = env._grasp_obj_pts[:, idx128].contiguous()
        env._camp_nrm_128 = env._grasp_obj_nrm[:, idx128].contiguous()
        env._camp_extents = asset_clouds["extents"].to(env.device, dtype=torch.float32).contiguous()
        if env._grasp_ref_aff_per_asset is not None:
            env._camp_ref_aff_128 = env._grasp_ref_aff_per_asset[:, :, idx128].contiguous()
        else:
            env._camp_ref_aff_128 = env._grasp_obj_aff[:, idx128].unsqueeze(0).contiguous()

    # Pre-cache 39-dim morphology-invariant ref feature table (R, 39) & per-env ref index (N,)
    # for goal-conditioned policy/critic observations (supports future multi-ref sampling per object).
    env._grasp_env_ref_61d = None
    if getattr(env, "_camp_runner", None) is not None:
        env._grasp_ref_feats = env._camp_runner.mode_prototypes.clone()
        if getattr(env._camp_runner, "mode_ref_61d", None) is not None:
            env._grasp_ref_feats_61d = env._camp_runner.mode_ref_61d.clone()
        else:
            env._grasp_ref_feats_61d = None
        use_single_ref = (
            bool(getattr(rew, "grasp_score_single_ref_sampling", False))
            and getattr(env._camp_runner, "exp_ref_61d", None) is not None
        )
        agnostic_pool_path = str(getattr(rew, "grasp_score_agnostic_pool", "") or "").strip()
        if agnostic_pool_path:
            pool_data = torch.load(agnostic_pool_path, map_location="cpu", weights_only=False)
            apools = pool_data["asset_pools"]
            assert len(apools) == n_assets, f"Agnostic pool asset count {len(apools)} != env assets {n_assets}"
            k_max = max(int(p["ref_61d"].shape[0]) for p in apools)
            m_pts = env._grasp_obj_pts.shape[1]
            idx128_cpu = torch.linspace(0, m_pts - 1, 128).long()
            p_r61 = torch.zeros((n_assets, k_max, 61), dtype=torch.float32)
            p_msem = torch.ones((n_assets, k_max, 128), dtype=torch.float32)
            p_lsem = torch.zeros((n_assets, k_max, 3), dtype=torch.float32)
            p_mgeo = torch.ones((n_assets, k_max, 3, 128), dtype=torch.float32)
            p_lgeo = torch.zeros((n_assets, k_max, 3, 3), dtype=torch.float32)
            p_cnt = torch.zeros((n_assets,), dtype=torch.long)
            for ai, p in enumerate(apools):
                k = int(p["ref_61d"].shape[0])
                p_cnt[ai] = k
                p_r61[ai, :k] = p["ref_61d"].float()
                p_msem[ai, :k] = p["mask_sem_256"][:, idx128_cpu].float()
                p_lsem[ai, :k] = p["lax_sem_3"].float()
                p_mgeo[ai, :k] = p["mask_geo_3x256"][:, :, idx128_cpu].float()
                p_lgeo[ai, :k] = p["lax_geo_3x3"].float()
            env._agnostic_pool_r61 = p_r61.to(env.device).contiguous()
            env._agnostic_pool_msem = p_msem.to(env.device).contiguous()
            env._agnostic_pool_lsem = p_lsem.to(env.device).contiguous()
            env._agnostic_pool_mgeo = p_mgeo.to(env.device).contiguous()
            env._agnostic_pool_lgeo = p_lgeo.to(env.device).contiguous()
            env._agnostic_pool_cnt = p_cnt.to(env.device).contiguous()
            env._agnostic_geo_prob = float(getattr(rew, "grasp_score_geo_mask_prob", 0.50))
            env._grasp_env_ref_61d = torch.zeros((env.num_envs, 61), dtype=torch.float32, device=env.device)
            env._grasp_env_aff_128 = torch.ones((env.num_envs, 128), dtype=torch.float32, device=env.device)
            env._grasp_env_s_ax_128 = torch.full((env.num_envs, 128, 1), 0.5, dtype=torch.float32, device=env.device)
            env._grasp_env_lax_3 = torch.zeros((env.num_envs, 3), dtype=torch.float32, device=env.device)
            env._grasp_env_ref_ids = env._grasp_asset_cat_ids[env._object_asset_index_per_env].clone()
            sample_env_ref_ids(env, torch.arange(env.num_envs, device=env.device, dtype=torch.long))
            reinit_multi_ref_curriculum(env)
            print(
                f"[grasp_score] Loaded intent-agnostic dual-mask pool: {agnostic_pool_path} "
                f"(assets={n_assets}, k_max={k_max}, geo_mask_prob={env._agnostic_geo_prob:.2f})",
                flush=True,
            )
        else:
            if use_single_ref:
                env._grasp_env_ref_61d = torch.zeros((env.num_envs, 61), dtype=torch.float32, device=env.device)
            if env._grasp_multi_mode and env._grasp_cat_to_ref_ids is not None:
                env._grasp_env_ref_ids = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
                sample_env_ref_ids(env, torch.arange(env.num_envs, device=env.device, dtype=torch.long))
                reinit_multi_ref_curriculum(env)
            else:
                env._grasp_env_ref_ids = env._grasp_asset_cat_ids[env._object_asset_index_per_env].clone()
                if env._grasp_env_ref_61d is not None:
                    env._grasp_env_ref_61d[:] = env._camp_runner.sample_mode_single_refs(env._grasp_env_ref_ids)
    elif env._grasp_scorers_by_cat:
        num_refs = len(env._grasp_scorers_by_cat)
        feats = []
        for cid in range(num_refs):
            sc = env._grasp_scorers_by_cat[cid]
            if hasattr(sc, "ref_feature_vector"):
                feats.append(sc.ref_feature_vector().to(device=env.device, dtype=torch.float32))
            else:
                feats.append(torch.zeros(39, device=env.device, dtype=torch.float32))
        env._grasp_ref_feats = torch.stack(feats, dim=0)  # (R, 39)
        if env._grasp_multi_mode and env._grasp_cat_to_ref_ids is not None:
            env._grasp_env_ref_ids = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
            sample_env_ref_ids(env, torch.arange(env.num_envs, device=env.device, dtype=torch.long))
            reinit_multi_ref_curriculum(env)
        else:
            env._grasp_env_ref_ids = env._grasp_asset_cat_ids[env._object_asset_index_per_env].clone()
    elif env._grasp_scorer is not None and hasattr(env._grasp_scorer, "ref_feature_vector"):
        env._grasp_ref_feats = env._grasp_scorer.ref_feature_vector().to(device=env.device, dtype=torch.float32).unsqueeze(0)
        env._grasp_env_ref_ids = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    else:
        env._grasp_ref_feats = torch.zeros((1, 39), device=env.device, dtype=torch.float32)
        env._grasp_env_ref_ids = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    interval = getattr(rew, "grasp_score_interval", 0)
    trig = f"every {interval} steps" if interval > 0 else "at first lift"
    mode_tag = "refs(multi)" if env._grasp_multi_mode else "cats"
    if getattr(env, "_camp_runner", None) is not None:
        ref_desc = f"camp:{len(env._camp_runner.modes)} {mode_tag}"
    elif env._grasp_scorers_by_cat:
        ref_desc = f"dir:{ref_dir} ({len(env._grasp_scorers_by_cat)} {mode_tag})"
    else:
        ref_desc = rew.grasp_score_ref
    print(
        f"[grasp_score] backend={backend} ref={ref_desc} "
        f"afford='{rew.grasp_score_afford_part}' trigger=({trig}) "
        f"assets={n_assets} scale={rew.grasp_score_rew_scale} "
        f"pot_scale={getattr(rew, 'grasp_score_potential_scale', 0.0)} "
        f"pre_lift_mult={getattr(rew, 'grasp_score_pre_lift_mult', 1.0)} "
        f"single_ref={env._grasp_env_ref_61d is not None}"
    )


def sample_env_ref_ids(env, env_ids: torch.Tensor, fixed_mode_idx: int | None = None) -> None:
    """Sample a candidate reference ID (and optional single-frame 61D expert ref) per env in `env_ids`."""
    if env_ids.numel() == 0:
        return
    if getattr(env, "_agnostic_pool_r61", None) is not None:
        from .obs_utils import _compute_asset_s_ax

        aids = env._object_asset_index_per_env[env_ids]
        cids = env._grasp_asset_cat_ids[aids]
        env._grasp_env_ref_ids[env_ids] = cids
        cnts = env._agnostic_pool_cnt[aids].clamp(min=1)
        k_idx = (torch.rand(env_ids.numel(), device=env.device) * cnts.float()).long().clamp(max=env._agnostic_pool_r61.shape[1] - 1)
        k_idx = torch.minimum(k_idx, cnts - 1)

        env._grasp_env_ref_61d[env_ids] = env._agnostic_pool_r61[aids, k_idx]
        m_sem = env._agnostic_pool_msem[aids, k_idx]  # (n, 128)
        l_sem = env._agnostic_pool_lsem[aids, k_idx]  # (n, 3)
        r_idx = torch.randint(0, 3, (env_ids.numel(),), device=env.device)
        m_geo = env._agnostic_pool_mgeo[aids, k_idx, r_idx]  # (n, 128)
        l_geo = env._agnostic_pool_lgeo[aids, k_idx, r_idx]  # (n, 3)

        use_geo = (torch.rand(env_ids.numel(), device=env.device) < float(getattr(env, "_agnostic_geo_prob", 0.50)))
        aff_sub = torch.where(use_geo.unsqueeze(-1), m_geo, m_sem)
        lax_sub = torch.where(use_geo.unsqueeze(-1), l_geo, l_sem)
        env._grasp_env_aff_128[env_ids] = aff_sub
        env._grasp_env_lax_3[env_ids] = lax_sub
        pts_sub = env._camp_pts_128[aids]  # (n, 128, 3)
        env._grasp_env_s_ax_128[env_ids] = _compute_asset_s_ax(pts_sub, aff_sub.unsqueeze(-1), local_axis=lax_sub)
        return
    if getattr(env, "_grasp_multi_mode", False):
        cat_to_rids = getattr(env, "_grasp_cat_to_ref_ids", None)
        cat_ids_per_asset = getattr(env, "_grasp_asset_cat_ids", None)
        asset_idx = getattr(env, "_object_asset_index_per_env", None)
        if cat_to_rids and cat_ids_per_asset is not None and asset_idx is not None:
            cids = cat_ids_per_asset[asset_idx[env_ids]]
            new_rids = env._grasp_env_ref_ids[env_ids].clone()
            for cid_int, cand_rids in cat_to_rids.items():
                m = cids == cid_int
                cnt = int(m.sum().item())
                if cnt == 0:
                    continue
                k = int(cand_rids.numel())
                if fixed_mode_idx is not None:
                    pick = torch.full((cnt,), int(fixed_mode_idx) % k, dtype=torch.long, device=env.device)
                else:
                    pick = torch.randint(0, k, (cnt,), device=env.device)
                new_rids[m] = cand_rids[pick]
            env._grasp_env_ref_ids[env_ids] = new_rids
    if getattr(env, "_grasp_env_ref_61d", None) is not None and getattr(env, "_camp_runner", None) is not None:
        env._grasp_env_ref_61d[env_ids] = env._camp_runner.sample_mode_single_refs(
            env._grasp_env_ref_ids[env_ids],
            fixed_exp_offset=getattr(env, "_force_single_ref_exp_idx", None),
        )


def reinit_multi_ref_curriculum(env) -> None:
    """Resize per-group score_threshold & success_tolerance tensors to `num_refs` when multi-ref is active."""
    import json

    ref_names = list(getattr(env, "_grasp_ref_names", []) or [])
    if not ref_names:
        return
    num_refs = len(ref_names)
    term = env.cfg.termination
    start_thr = float(getattr(term, "grasp_score_threshold_start", 0.0))
    env._current_success_tolerance_per_cat = torch.full(
        (num_refs,), float(term.success_tolerance), dtype=torch.float32, device=env.device
    )
    env._current_grasp_score_threshold_per_cat = torch.full(
        (num_refs,), start_thr, dtype=torch.float32, device=env.device
    )
    init_spec = str(getattr(term, "grasp_score_threshold_init_by_cat", "") or "").strip()
    if init_spec:
        spec_path = Path(init_spec)
        mapping = json.loads(spec_path.read_text()) if spec_path.is_file() else json.loads(init_spec)
        for rid, rname in enumerate(ref_names):
            cat_part = rname.split("__", 1)[0]
            if rname in mapping:
                env._current_grasp_score_threshold_per_cat[rid] = float(mapping[rname])
            elif cat_part in mapping:
                env._current_grasp_score_threshold_per_cat[rid] = float(mapping[cat_part])
        env._current_grasp_score_threshold = float(
            env._current_grasp_score_threshold_per_cat.mean().item()
        )
        print(
            "[grasp_score_curr] Restored multi-ref thresholds: "
            + ", ".join(
                f"{n}={env._current_grasp_score_threshold_per_cat[i].item():.2f}"
                for i, n in enumerate(ref_names)
            ),
            flush=True,
        )
    env._last_curriculum_update_per_cat = [0] * num_refs


def _score_single_group(env, scorer, sub_ids: torch.Tensor, ref_id: int | None = None) -> dict[str, torch.Tensor]:
    B = len(sub_ids)
    pos = env.robot.data.body_link_pos_w[sub_ids]
    rot = _quat_to_mat(env.robot.data.body_link_quat_w[sub_ids])
    link_T = {}
    for i, name in enumerate(env._grasp_body_names):
        T = torch.eye(4, device=env.device).repeat(B, 1, 1)
        T[:, :3, :3], T[:, :3, 3] = rot[:, i], pos[:, i]
        link_T[name] = T
    hand = env._grasp_hand.from_link_poses(link_T)
    asset = env._object_asset_index_per_env[sub_ids]
    Ro = _quat_to_mat(env.object.data.root_quat_w[sub_ids])
    po = env.object.data.root_pos_w[sub_ids]
    obj = torch.einsum("bij,bmj->bmi", Ro, env._grasp_obj_pts[asset]) + po[:, None]
    with torch.no_grad():
        if env._grasp_backend == "transformer":
            aff_t = (
                env._grasp_ref_aff_per_asset[ref_id, asset]
                if (ref_id is not None and getattr(env, "_grasp_ref_aff_per_asset", None) is not None)
                else env._grasp_obj_aff[asset]
            )
            return scorer.score(hand, env._grasp_hand.palm_normal_sign, obj, aff_t)
        obj_n = torch.einsum("bij,bmj->bmi", Ro, env._grasp_obj_nrm[asset])
        lab_t = (
            env._grasp_ref_lab_per_asset[ref_id, asset]
            if (ref_id is not None and getattr(env, "_grasp_ref_lab_per_asset", None) is not None)
            else env._grasp_obj_lab[asset]
        )
        if ref_id is not None and getattr(env, "_grasp_ref_local_axis_per_asset", None) is not None:
            lax_sub = env._grasp_ref_local_axis_per_asset[ref_id, asset]
        elif getattr(env, "_grasp_obj_local_axis", None) is not None:
            lax_sub = env._grasp_obj_local_axis[asset]
        else:
            lax_sub = None
        if lax_sub is not None and env._grasp_backend == "invariant_v2":
            world_ax = torch.einsum("bij,bj->bi", Ro, lax_sub)
            return scorer.score(
                hand, env._grasp_hand.palm_normal_sign, obj, obj_n, lab_t,
                a_hat_override=world_ax,
            )
        return scorer.score(hand, env._grasp_hand.palm_normal_sign, obj, obj_n, lab_t)


def _build_hand_state(env, sub_ids: torch.Tensor):
    B = len(sub_ids)
    pos = env.robot.data.body_link_pos_w[sub_ids]
    rot = _quat_to_mat(env.robot.data.body_link_quat_w[sub_ids])
    link_T = {}
    for i, name in enumerate(env._grasp_body_names):
        T = torch.eye(4, device=env.device).repeat(B, 1, 1)
        T[:, :3, :3], T[:, :3, 3] = rot[:, i], pos[:, i]
        link_T[name] = T
    return env._grasp_hand.from_link_poses(link_T)


def score_grasps(env, env_ids: torch.Tensor, record_replay: bool = False) -> dict[str, torch.Tensor]:
    """Scores the current hand pose of env_ids against the reference or online cAMP discriminator."""
    B_all = len(env_ids)
    if B_all == 0:
        return {k: torch.zeros(0, device=env.device, dtype=torch.float32) for k in ("total", "f1", "f4p", "f4d", "f_loc")}

    if getattr(env, "_camp_runner", None) is not None:
        hand = _build_hand_state(env, env_ids)
        asset = env._object_asset_index_per_env[env_ids]
        mode_ids = env._grasp_env_ref_ids[env_ids]
        Ro = _quat_to_mat(env.object.data.root_quat_w[env_ids])
        po = env.object.data.root_pos_w[env_ids]
        if getattr(env, "_grasp_env_aff_128", None) is not None:
            aff_mask = env._grasp_env_aff_128[env_ids]
        else:
            aff_idx = mode_ids if env._camp_ref_aff_128.shape[0] > 1 else torch.zeros_like(mode_ids)
            aff_mask = env._camp_ref_aff_128[aff_idx, asset]
        custom_ref_61d = (
            env._grasp_env_ref_61d[env_ids]
            if getattr(env, "_grasp_env_ref_61d", None) is not None
            else None
        )
        return env._camp_runner.score_batch(
            hand=hand,
            sign=env._grasp_hand.palm_normal_sign,
            obj_canon_pts=env._camp_pts_128[asset],
            obj_canon_nrm=env._camp_nrm_128[asset],
            aff_mask=aff_mask,
            obj_extents=env._camp_extents[asset],
            mode_ids=mode_ids,
            obj_rot_w=Ro,
            obj_pos_w=po,
            record_replay=record_replay,
            ref_geom_61d=custom_ref_61d,
        )

    if getattr(env, "_grasp_scorers_by_cat", None):
        out = {k: torch.zeros(B_all, device=env.device, dtype=torch.float32) for k in ("total", "f1", "f4p", "f4d", "f_loc")}
        cat_ids = env._grasp_env_ref_ids[env_ids]
        for cid in torch.unique(cat_ids).tolist():
            mask = cat_ids == cid
            r = _score_single_group(env, env._grasp_scorers_by_cat[int(cid)], env_ids[mask], ref_id=int(cid))
            for k in out:
                if k in r:
                    out[k][mask] = r[k].float()
        return out

    chunk_sz = 512 if env._grasp_backend == "transformer" else B_all
    outs: dict[str, list[torch.Tensor]] = {"total": [], "f1": [], "f4p": [], "f4d": []}
    for start in range(0, B_all, chunk_sz):
        r = _score_single_group(env, env._grasp_scorer, env_ids[start : start + chunk_sz])
        for k in outs:
            outs[k].append(r[k])
    return {k: torch.cat(v, dim=0) for k, v in outs.items()}


def grasp_score_reward(env, score_mask: torch.Tensor) -> torch.Tensor:
    """(N,) reward; also fills env._grasp_terms (raw score terms, non-zero only on scored steps)."""
    for v in env._grasp_terms.values():
        v.zero_()
    rew = torch.zeros(env.num_envs, device=env.device)
    if env._grasp_scorer is None:
        return rew

    pre_mult = float(getattr(env.cfg.reward, "grasp_score_pre_lift_mult", 1.0))
    has_lift = hasattr(env, "_lifted_object")
    if pre_mult <= 0.0 and has_lift:
        score_mask = score_mask & env._lifted_object

    ids = score_mask.nonzero(as_tuple=False).squeeze(-1)
    if len(ids) == 0:
        return rew

    is_camp = getattr(env, "_camp_runner", None) is not None
    all_lifted = bool(env._lifted_object[ids].all().item()) if has_lift else False
    r = score_grasps(env, ids, record_replay=(is_camp and all_lifted))
    if is_camp and not all_lifted and has_lift:
        lifted_sub = ids[env._lifted_object[ids]]
        if lifted_sub.numel() > 0:
            score_grasps(env, lifted_sub, record_replay=True)

    for key, src in (("grasp_score", "total"), ("grasp_f1", "f1"), ("grasp_f4p", "f4p"), ("grasp_f4d", "f4d")):
        env._grasp_terms[key][ids] = r[src]
    env._grasp_terms["grasp_scored"][ids] = 1.0
    env.extras["grasp_score_at_lift"] = float(r["total"].mean())

    s_tot = r["total"]
    if hasattr(env, "_latest_grasp_score"):
        env._latest_grasp_score[ids] = s_tot
    if pre_mult != 1.0 and has_lift:
        lifted = env._lifted_object[ids]
        mult = torch.where(lifted, torch.ones_like(s_tot), torch.full_like(s_tot, pre_mult))
        step_rew = env.cfg.reward.grasp_score_rew_scale * mult * s_tot
    else:
        lifted = torch.ones_like(s_tot, dtype=torch.bool)
        step_rew = env.cfg.reward.grasp_score_rew_scale * s_tot

    pot_scale = float(getattr(env.cfg.reward, "grasp_score_potential_scale", 0.0))
    if pot_scale > 0.0 and hasattr(env, "_max_grasp_score"):
        prev_best = env._max_grasp_score[ids]
        delta_s = torch.clamp(s_tot - prev_best, min=0.0) * lifted.float()
        env._max_grasp_score[ids] = torch.where(lifted, torch.maximum(prev_best, s_tot), prev_best)
        step_rew = step_rew + pot_scale * delta_s

    rew[ids] = step_rew
    return rew
