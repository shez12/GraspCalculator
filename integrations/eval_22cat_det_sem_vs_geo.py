#!/usr/bin/env python3
"""Full 22-Category (All 54 Assets) Deterministic Evaluation of Phase 2 Base Policy
(`outputs/2026-12-07/11-56-18/0_simtoolreal_pointnet_sapg/last/model.pth`, ep 30,000):

Directly compares Dual-Track `Sem Part Mask` vs `Geo38mm Pure-Geometry Contact Mask`
on BIT-FOR-BIT IDENTICAL objects, initial tabletop poses, 6D goal trajectories, and real
single-frame 61D grasps (432 deterministic episodes = 54 assets x 2 distinct grasps x 4 trials):

  Pass 1: Sem_Strict_tol04_thr65     (tol=0.04m, Energy V4 gate thr=0.65, Semantic Part Mask)
  Pass 2: Geo38mm_Strict_tol04_thr65 (tol=0.04m, Energy V4 gate thr=0.65, Pure-Geo 3.8cm Mask)
  Pass 3: Sem_SyncedCF_tol04         (bit-for-bit same pose Grasp A vs Grasp B counterfactual, Sem)
  Pass 4: Geo38mm_SyncedCF_tol04     (bit-for-bit same pose Grasp A vs Grasp B counterfactual, Geo38mm)
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any


SEEN_10_CATS = {
    "flashlight", "fryingpan", "hammer", "knife", "pincer",
    "power_drill", "screwdriver", "toothbrush", "trigger_sprayer", "wrench",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--checkpoint",
        default="/home/szc/work/newsimtoolreal/simtoolreal/outputs/2026-12-07/11-56-18/0_simtoolreal_pointnet_sapg/last/model.pth",
    )
    ap.add_argument(
        "--manifest",
        default="/home/szc/data/simtoolreal_oakink_assets_22cat/manifest_22cat.json",
    )
    ap.add_argument(
        "--agnostic_pool",
        default="/home/szc/work/graspcalculator/refs_camp_by_cat/rl_22cat_agnostic_pool.pt",
    )
    ap.add_argument(
        "--v4_bank",
        default="/home/szc/work/graspcalculator/refs_camp_by_cat/grasp_energy_61d_v4_22cat_agnostic.pt",
    )
    ap.add_argument(
        "--out_json",
        default="/home/szc/work/graspcalculator/reports/eval_phase2_22cat_ep30000_det_sem_vs_geo.json",
    )
    ap.add_argument(
        "--viewer_dir",
        default="/home/szc/work/newsimtoolreal/simtoolreal/outputs/2026-12-09/eval_22cat_ep30000_sem_vs_geo/interactive_viewer",
    )
    ap.add_argument("--trials", type=int, default=4)
    ap.add_argument("--max_steps", type=int, default=1400)
    ap.add_argument("--viewer_steps", type=int, default=360)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    src_manifest = json.loads(Path(args.manifest).read_text())
    assets_meta = src_manifest["assets"]
    cat_list = list(src_manifest["categories"])
    n_objs = len(assets_meta)  # 54
    n_trials = int(args.trials)  # 4
    n_block = n_objs * n_trials  # 216
    n_envs = n_block * 2  # 432

    from isaaclab.app import AppLauncher

    lp = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(lp)
    la, _ = lp.parse_known_args([])
    la.headless = True
    app = AppLauncher(la).app

    import gymnasium as gym
    import numpy as np
    import torch
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.utils.rlgames_utils import register_rlgames_env
    from isaacsimenvs.tasks.simtoolreal.utils.grasp_score_utils import _quat_to_mat, _build_hand_state
    import isaacsimenvs.tasks.simtoolreal.utils.grasp_score_utils as gsu
    from isaacsimenvs.tasks.simtoolreal.pose_viewer import (
        build_pose_viewer_html,
        capture_pose_viewer_frame,
        hole_urdf_for_env,
        object_urdf_for_env,
        table_urdf_for_env,
    )
    from rl_games.torch_runner import Runner

    sys.path.insert(0, "/home/szc/work/graspcalculator")
    from graspcalc.hands import URDFHand
    from graspcalc.robots import sharpa_ha4
    from graspcalc.object_centric_amp import OnlineCAMPRunner

    pool_data = torch.load(args.agnostic_pool, map_location="cpu", weights_only=False)
    asset_pools = pool_data["asset_pools"]
    assert len(asset_pools) == n_objs

    task = "Isaacsimenvs-SimToolReal-Direct-v0"
    agent_key = "rl_games_pointnet_sapg_cfg_entry_point"

    env_cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    env_cfg.scene.num_envs = n_envs
    px = env_cfg.sim.physx
    for attr, val in (
        ("gpu_max_rigid_contact_count", 2**20),
        ("gpu_max_rigid_patch_count", 2**18),
        ("gpu_found_lost_pairs_capacity", 2**18),
        ("gpu_found_lost_aggregate_pairs_capacity", 2**18),
        ("gpu_total_aggregate_pairs_capacity", 2**18),
        ("gpu_heap_capacity", 2**24),
        ("gpu_temp_buffer_capacity", 2**23),
        ("gpu_collision_stack_size", 2**24),
        ("min_velocity_iteration_count", 1),
        ("max_velocity_iteration_count", 1),
    ):
        if hasattr(px, attr):
            setattr(px, attr, val)

    env_cfg.assets.dataset_manifest = args.manifest
    env_cfg.reset.human_like_goals = False
    env_cfg.reset.bounded_random_6d_goals = True
    env_cfg.reset.bounded_random_min_step_m = 0.07
    env_cfg.reset.bounded_random_max_step_m = 0.12
    env_cfg.reset.bounded_random_yaw_range_deg = 45.0
    env_cfg.reset.bounded_random_pitch_roll_range_deg = 30.0
    env_cfg.reset.bounded_random_min_rot_step_deg = 8.0
    env_cfg.reset.bounded_random_max_rot_step_deg = 25.0

    env_cfg.obs.use_pointcloud_obs = True
    env_cfg.obs.use_pointcloud_normals = True
    env_cfg.obs.use_grasp_ref_feat = True
    env_cfg.obs.use_pure_geom_61d_ref = True
    env_cfg.obs.use_palm_rot_in_obj = True

    dr = env_cfg.domain_randomization
    dr.use_obs_delay = False
    dr.use_action_delay = False
    dr.use_object_state_delay_noise = False
    dr.object_state_xyz_noise_std = 0.0
    dr.object_state_rotation_noise_degrees = 0.0
    dr.object_scale_noise_multiplier_range = (1.0, 1.0)
    dr.joint_velocity_obs_noise_std = 0.0
    dr.force_scale = 0.0
    dr.torque_scale = 0.0
    dr.force_prob_range = (0.0, 0.0)
    dr.torque_prob_range = (0.0, 0.0)

    env_cfg.termination.use_grasp_score_curriculum = True
    env_cfg.termination.max_consecutive_successes = 6
    env_cfg.termination.success_steps = 12
    env_cfg.termination.success_tolerance = 0.04
    env_cfg.termination.target_success_tolerance = 0.04
    env_cfg.termination.tolerance_curriculum_interval = 9999999
    env_cfg.termination.grasp_score_threshold_start = 0.65
    env_cfg.termination.grasp_score_threshold_max = 0.65

    env_cfg.reward.keypoint_rew_scale = 600.0
    env_cfg.reward.grasp_score_backend = "object_centric_amp"
    env_cfg.reward.grasp_score_ref = ""
    env_cfg.reward.grasp_score_ref_dir = ""
    env_cfg.reward.grasp_score_camp_bank = ""
    env_cfg.reward.grasp_score_agnostic_pool = ""
    env_cfg.reward.grasp_score_single_ref_sampling = True
    env_cfg.reward.grasp_score_chunk = 512
    env_cfg.reward.grasp_score_interval = 4
    env_cfg.reward.grasp_score_rew_scale = 0.0
    env_cfg.reward.grasp_score_potential_scale = 400.0
    env_cfg.reward.grasp_score_pre_lift_mult = 0.0
    env_cfg.reward.grasp_score_bonus_min_mult = 0.40

    spec = gym.spec(task)
    mod_name, cls_name = spec.entry_point.split(":")
    env = getattr(importlib.import_module(mod_name), cls_name)(cfg=env_cfg)
    dev = env.device

    aidx_np = env._object_asset_index_per_env.cpu().numpy()
    for b in range(n_block):
        assert aidx_np[b] == aidx_np[b + n_block], f"Asset mismatch at {b}: {aidx_np[b]} vs {aidx_np[b + n_block]}"
    print(f"[eval_22cat] Verified aligned 54 assets across 22 categories x 2 grasps x {n_trials} trials = {n_envs} envs.", flush=True)

    repo_root = Path("/home/szc/work/newsimtoolreal/simtoolreal")
    robot_urdf = repo_root / env.cfg.assets.robot_urdf
    env._grasp_backend = "object_centric_amp"
    env._grasp_hand = URDFHand(sharpa_ha4("left", urdf_path=str(robot_urdf), points_per_link=64), device=dev)
    env._grasp_body_names = list(env.robot.body_names)

    v4_runner = OnlineCAMPRunner(args.v4_bank, device=dev, chunk=512)
    v4_runner.push_replay = lambda *a, **kw: None
    env._camp_runner = v4_runner
    env._grasp_scorer = v4_runner

    clouds = env._asset_clouds
    pts_full = clouds["points"].to(dev, dtype=torch.float32)
    nrm_full = clouds["normals"].to(dev, dtype=torch.float32)
    aff_default = clouds["afford_mask"].to(dev, dtype=torch.float32)
    extents = clouds["extents"].to(dev, dtype=torch.float32)
    M = pts_full.shape[1]
    num_refs = n_objs * 2  # 108
    idx128 = torch.linspace(0, M - 1, 128, device=dev).long()

    env._grasp_obj_pts = pts_full
    env._grasp_obj_nrm = nrm_full
    env._grasp_obj_aff = aff_default
    env._grasp_asset_cat_ids = clouds["category_id"].to(dev, dtype=torch.long)
    env._grasp_multi_mode = True
    env._grasp_agnostic_pool = False

    # Pick TWO maximally distinct real single-frame grasps (A, B) per asset from rl_22cat_agnostic_pool.pt
    sem_aff_tab = aff_default.unsqueeze(0).repeat(num_refs, 1, 1)
    sem_lax_tab = torch.zeros((num_refs, n_objs, 3), dtype=torch.float32, device=dev)
    geo_aff_tab = aff_default.unsqueeze(0).repeat(num_refs, 1, 1)
    geo_lax_tab = torch.zeros((num_refs, n_objs, 3), dtype=torch.float32, device=dev)
    ref_61d_table = torch.zeros((num_refs, 61), dtype=torch.float32, device=dev)
    ref_39d_table = torch.zeros((num_refs, 39), dtype=torch.float32, device=dev)
    ref_names: list[str] = []
    pair_has_distinct = np.zeros(n_objs, dtype=bool)

    for ai in range(n_objs):
        ap_i = asset_pools[ai]
        r61 = ap_i["ref_61d"].float()  # (K, 61)
        r39 = ap_i["ref_39d"].float()  # (K, 39)
        ms = ap_i["mask_sem_256"].float()  # (K, 256)
        ls = ap_i["lax_sem_3"].float()  # (K, 3)
        mg = ap_i["mask_geo_3x256"][:, 1, :].float()  # (K, 256) -> r=3.8cm middle radius
        lg = ap_i["lax_geo_3x3"][:, 1, :].float()  # (K, 3)
        K = r61.shape[0]
        if K == 1:
            ia, ib = 0, 0
        else:
            pair_has_distinct[ai] = True
            # Maximize 61D pairwise distance + semantic-mask Hamming difference
            d61 = torch.cdist(r61, r61)
            d61 = d61 / d61.max().clamp(min=1e-6)
            dmask = torch.cdist(ms, ms, p=1) / float(M)
            dgeo = torch.cdist(mg, mg, p=1) / float(M)
            score_mat = d61 + 0.8 * dmask + 0.4 * dgeo
            flat_idx = int(torch.argmax(score_mat).item())
            ia, ib = flat_idx // K, flat_idx % K

        for m_idx, gi in enumerate((ia, ib)):
            rid = ai * 2 + m_idx
            ref_61d_table[rid] = r61[gi].to(dev)
            ref_39d_table[rid] = r39[gi].to(dev)
            sem_aff_tab[rid, ai] = ms[gi].to(dev)
            sem_lax_tab[rid, ai] = ls[gi].to(dev)
            geo_aff_tab[rid, ai] = mg[gi].to(dev)
            geo_lax_tab[rid, ai] = lg[gi].to(dev)
            ref_names.append(f"{assets_meta[ai]['category']}_{assets_meta[ai]['obj_id']}_{'A' if m_idx == 0 else 'B'}")

    tables = {
        "sem": (sem_aff_tab.contiguous(), sem_lax_tab.contiguous()),
        "geo38": (geo_aff_tab.contiguous(), geo_lax_tab.contiguous()),
    }

    env._camp_pts_128 = pts_full[:, idx128].contiguous()
    env._camp_nrm_128 = nrm_full[:, idx128].contiguous()
    env._camp_extents = extents.contiguous()
    env._grasp_ref_feats = ref_39d_table.contiguous()
    env._grasp_ref_feats_61d = ref_61d_table.contiguous()
    env._grasp_ref_names = ref_names
    env._grasp_env_ref_ids = torch.zeros(n_envs, dtype=torch.long, device=dev)
    env._grasp_env_ref_61d = torch.zeros((n_envs, 61), dtype=torch.float32, device=dev)
    env._current_success_tolerance_per_cat = torch.full((num_refs,), 0.04, dtype=torch.float32, device=dev)
    env._current_grasp_score_threshold_per_cat = torch.full((num_refs,), 0.65, dtype=torch.float32, device=dev)
    env._last_curriculum_update_per_cat = [0] * num_refs

    def set_eval_cfg(mask_mode: str, thr: float) -> None:
        aff_tab, lax_tab = tables[mask_mode]
        env._grasp_ref_aff_per_asset = aff_tab
        env._grasp_ref_local_axis_per_asset = lax_tab
        env._camp_ref_aff_128 = aff_tab[:, :, idx128].contiguous()
        env._obs_asset_pts = None
        env._obs_asset_nrm = None
        env._obs_asset_afford = None
        env._obs_asset_s_ax = None
        env._current_success_tolerance_per_cat.fill_(0.04)
        env._current_grasp_score_threshold_per_cat.fill_(float(thr))

    set_eval_cfg("sem", 0.65)

    def _eval22_sample_env_ref_ids(env_obj, env_ids_t: torch.Tensor, fixed_mode_idx=None):
        if env_ids_t.numel() == 0:
            return
        aids = env_obj._object_asset_index_per_env[env_ids_t]
        is_b = (env_ids_t >= n_block).long()
        rids = aids * 2 + is_b
        env_obj._grasp_env_ref_ids[env_ids_t] = rids
        env_obj._grasp_env_ref_61d[env_ids_t] = ref_61d_table[rids]

    gsu.sample_env_ref_ids = _eval22_sample_env_ref_ids
    _eval22_sample_env_ref_ids(env, torch.arange(n_envs, device=dev, dtype=torch.long))

    pass_ctrl = {"sync_blocks": False}
    orig_reset_idx = env._reset_idx

    def _wrapped_reset_idx(env_ids):
        orig_reset_idx(env_ids)
        if not pass_ctrl["sync_blocks"]:
            return
        if env_ids is None or len(env_ids) != n_envs:
            return
        src = torch.arange(0, n_block, device=dev, dtype=torch.long)
        dst = src + n_block
        orig0 = env.scene.env_origins[src]
        orig1 = env.scene.env_origins[dst]
        jp0 = env.robot.data.joint_pos[src].clone()
        jv0 = env.robot.data.joint_vel[src].clone()
        env.robot.write_joint_state_to_sim(jp0, jv0, env_ids=dst)
        env._prev_targets[dst] = jp0
        env._cur_targets[dst] = jp0
        t_pos0 = env.table.data.root_pos_w[src] - orig0
        t_quat0 = env.table.data.root_quat_w[src].clone()
        env.table.write_root_pose_to_sim(torch.cat([t_pos0 + orig1, t_quat0], dim=-1), env_ids=dst)
        env._table_z_per_env[dst] = env._table_z_per_env[src]
        o_pos0 = env.object.data.root_pos_w[src] - orig0
        o_quat0 = env.object.data.root_quat_w[src].clone()
        env.object.write_root_pose_to_sim(torch.cat([o_pos0 + orig1, o_quat0], dim=-1), env_ids=dst)
        env.object.write_root_velocity_to_sim(torch.zeros((n_block, 6), device=dev), env_ids=dst)
        env._object_init_z[dst] = env._object_init_z[src].clone()
        g_pos0 = env.goal_viz.data.root_pos_w[src] - orig0
        g_quat0 = env.goal_viz.data.root_quat_w[src].clone()
        env.goal_viz.write_root_pose_to_sim(torch.cat([g_pos0 + orig1, g_quat0], dim=-1), env_ids=dst)
        env._bounded_traj_pos[dst] = env._bounded_traj_pos[src].clone()
        env._bounded_traj_quat[dst] = env._bounded_traj_quat[src].clone()
        env._bounded_traj_step[dst] = 0

    env._reset_idx = _wrapped_reset_idx

    agent_cfg = load_cfg_from_registry(task, agent_key)
    agent_cfg["params"]["network"]["pointnet"]["point_dim"] = 11
    agent_cfg["params"]["network"]["pointnet"]["cond_dim"] = 61
    agent_cfg["params"]["network"]["pointnet"]["num_queries"] = 6
    agent_cfg["params"]["config"]["central_value_config"]["network"]["pointnet"]["point_dim"] = 11
    agent_cfg["params"]["config"]["central_value_config"]["network"]["pointnet"]["cond_dim"] = 61
    agent_cfg["params"]["config"]["central_value_config"]["network"]["pointnet"]["num_queries"] = 6
    agent_cfg["params"]["config"]["device"] = "cuda:0"
    agent_cfg["params"]["config"]["device_name"] = "cuda:0"
    if "expl_coef_block_size" in agent_cfg["params"]["config"]:
        agent_cfg["params"]["config"]["expl_coef_block_size"] = n_envs

    clip_obs = float(agent_cfg["params"]["env"].get("clip_observations", math.inf))
    clip_actions = float(agent_cfg["params"]["env"].get("clip_actions", math.inf))
    wrapped = register_rlgames_env(env, rl_device="cuda:0", clip_obs=clip_obs, clip_actions=clip_actions)

    runner = Runner()
    runner.load(agent_cfg)
    runner.reset()
    player = runner.create_player()
    player.restore(args.checkpoint)
    player.has_batch_dimension = True
    player.batch_size = n_envs

    # Showcase 1 real object from each of the 12 NEW categories + 4 iconic Seen categories (16 objs x Sem & Geo38mm = 32 Viewers!)
    showcase_cats = [
        "cup", "bowl", "mouse", "donut", "apple", "phone",
        "stapler", "gamecontroller", "bottle", "lotion_pump", "pen", "scissors",
        "hammer", "knife", "power_drill", "fryingpan",
    ]
    showcase_eids: dict[int, tuple[int, str, str]] = {}
    for ord_i, sc_cat in enumerate(showcase_cats, start=1):
        match_ais = [ai for ai, a in enumerate(assets_meta) if a["category"] == sc_cat]
        if not match_ais:
            continue
        # prefer real object (uppercase obj_id)
        match_ais.sort(key=lambda ai: (0 if assets_meta[ai]["obj_id"][0].isupper() else 1, ai))
        ai = match_ais[0]
        showcase_eids[ai] = (ord_i, sc_cat, assets_meta[ai]["obj_id"])

    cat_ids_per_asset = env._grasp_asset_cat_ids.cpu().numpy()
    is_seen10_env = np.array([assets_meta[int(aidx_np[e])]["category"] in SEEN_10_CATS for e in range(n_envs)], dtype=bool)

    def _rot_geodesic_deg(R1: np.ndarray, R2: np.ndarray) -> float:
        tr = float(np.trace(R1.T @ R2))
        cos_a = max(-1.0, min(1.0, (tr - 1.0) * 0.5))
        return math.degrees(math.acos(cos_a))

    def run_pass(
        pass_name: str,
        mask_mode: str,
        thr: float,
        sync_blocks: bool,
        viewer_tag: str | None,
        seed_offset: int,
    ) -> dict[str, Any]:
        tp = time.perf_counter()
        set_eval_cfg(mask_mode, thr)
        player.reset()

        torch.manual_seed(args.seed + seed_offset)
        np.random.seed(args.seed + seed_offset)
        pass_ctrl["sync_blocks"] = sync_blocks

        obs = player.env_reset(wrapped)

        ep_rids = env._grasp_env_ref_ids.clone()
        ep_alt_rids = ep_rids ^ 1
        ep_ref61 = env._grasp_env_ref_61d.clone()
        ep_alt61 = ref_61d_table[ep_alt_rids]

        finished = np.zeros(n_envs, dtype=bool)
        ever_lifted = np.zeros(n_envs, dtype=bool)
        ep_successes = np.zeros(n_envs, dtype=np.int64)
        ep_done_max = np.zeros(n_envs, dtype=bool)
        ep_done_fall = np.zeros(n_envs, dtype=bool)
        ep_done_timeout = np.zeros(n_envs, dtype=bool)

        n_lift_samp = np.zeros(n_envs, dtype=np.int64)
        sum_v4_t = np.zeros(n_envs, dtype=np.float64)
        peak_v4_t = np.zeros(n_envs, dtype=np.float64)
        sum_v4_a = np.zeros(n_envs, dtype=np.float64)
        peak_v4_a = np.zeros(n_envs, dtype=np.float64)
        sum_phys = np.zeros(n_envs, dtype=np.float64)
        sum_pur = np.zeros(n_envs, dtype=np.float64)

        best_palm_pos_obj = np.zeros((n_envs, 3), dtype=np.float64)
        best_palm_rot_obj = np.repeat(np.eye(3, dtype=np.float64)[None, :, :], n_envs, axis=0)
        best_score_for_pose = np.full(n_envs, -1.0, dtype=np.float64)

        viewer_frames: dict[int, list[dict[str, Any]]] = (
            {eid: [] for eid in showcase_eids} if viewer_tag else {}
        )

        pts128 = env._camp_pts_128
        nrm128 = env._camp_nrm_128
        ext128 = env._camp_extents
        aff128 = env._camp_ref_aff_128
        sign = env._grasp_hand.palm_normal_sign

        for step_i in range(args.max_steps):
            if viewer_tag and step_i < args.viewer_steps:
                for eid in viewer_frames:
                    if not finished[eid]:
                        viewer_frames[eid].append(capture_pose_viewer_frame(env, eid))

            with torch.no_grad():
                action = player.get_action(obs, is_deterministic=True)
            obs, rew, dones, infos = player.env_step(wrapped, action)

            if player.is_rnn and player.states is not None:
                done_idx = dones.nonzero(as_tuple=False).squeeze(-1)
                if done_idx.numel() > 0:
                    for s in player.states:
                        s[:, done_idx, :] = 0.0

            dones_np = dones.detach().cpu().numpy().astype(bool)
            active_now = ~finished
            prev_ep_succ_np = env._prev_episode_successes.detach().cpu().numpy()

            just_done = active_now & dones_np
            if just_done.any():
                jd_ids = np.flatnonzero(just_done)
                term_r = env._termination_reasons
                dm_np = term_r["max_successes"].detach().cpu().numpy()
                df_np = term_r["fall"].detach().cpu().numpy()
                dt_np = term_r["timeout"].detach().cpu().numpy()
                for ei in jd_ids:
                    finished[ei] = True
                    ep_successes[ei] = int(prev_ep_succ_np[ei])
                    ep_done_max[ei] = bool(dm_np[ei])
                    ep_done_fall[ei] = bool(df_np[ei])
                    ep_done_timeout[ei] = bool(dt_np[ei])

            still_running = ~finished
            lifted_np = env._lifted_object.detach().cpu().numpy().astype(bool)
            ever_lifted[still_running & lifted_np] = True

            if step_i % 4 == 0:
                eval_mask = still_running & lifted_np
                if eval_mask.any():
                    sub_np = np.flatnonzero(eval_mask)
                    sub_t = torch.as_tensor(sub_np, device=dev, dtype=torch.long)
                    a_sub = env._object_asset_index_per_env[sub_t]
                    Ro = _quat_to_mat(env.object.data.root_quat_w[sub_t])
                    po = env.object.data.root_pos_w[sub_t]
                    hst = _build_hand_state(env, sub_t)

                    palm_pos_w = env.robot.data.body_link_pos_w[sub_t, env._palm_body_id]
                    palm_rot_w = _quat_to_mat(env.robot.data.body_link_quat_w[sub_t, env._palm_body_id])
                    palm_pos_obj = torch.einsum("bij,bi->bj", Ro, palm_pos_w - po).detach().cpu().numpy()
                    palm_rot_obj = torch.einsum("bji,bjk->bik", Ro, palm_rot_w).detach().cpu().numpy()

                    with torch.no_grad():
                        r4_t = v4_runner.score_batch(
                            hand=hst, sign=sign, obj_canon_pts=pts128[a_sub], obj_canon_nrm=nrm128[a_sub],
                            aff_mask=aff128[ep_rids[sub_t], a_sub], obj_extents=ext128[a_sub], mode_ids=ep_rids[sub_t],
                            obj_rot_w=Ro, obj_pos_w=po, record_replay=False, ref_geom_61d=ep_ref61[sub_t],
                        )
                        r4_a = v4_runner.score_batch(
                            hand=hst, sign=sign, obj_canon_pts=pts128[a_sub], obj_canon_nrm=nrm128[a_sub],
                            aff_mask=aff128[ep_alt_rids[sub_t], a_sub], obj_extents=ext128[a_sub], mode_ids=ep_alt_rids[sub_t],
                            obj_rot_w=Ro, obj_pos_w=po, record_replay=False, ref_geom_61d=ep_alt61[sub_t],
                        )

                    s4t = r4_t["total"].detach().cpu().numpy()
                    s4a = r4_a["total"].detach().cpu().numpy()
                    ph = r4_t["f1"].detach().cpu().numpy()
                    pu = r4_t["f4p"].detach().cpu().numpy()

                    n_lift_samp[sub_np] += 1
                    sum_v4_t[sub_np] += s4t
                    peak_v4_t[sub_np] = np.maximum(peak_v4_t[sub_np], s4t)
                    sum_v4_a[sub_np] += s4a
                    peak_v4_a[sub_np] = np.maximum(peak_v4_a[sub_np], s4a)
                    sum_phys[sub_np] += ph
                    sum_pur[sub_np] += pu

                    for j, ei in enumerate(sub_np):
                        if s4t[j] > best_score_for_pose[ei]:
                            best_score_for_pose[ei] = float(s4t[j])
                            best_palm_pos_obj[ei] = palm_pos_obj[j]
                            best_palm_rot_obj[ei] = palm_rot_obj[j]

            if finished.all():
                break

        rem = np.flatnonzero(~finished)
        if rem.size > 0:
            succ_cur_np = env._successes.detach().cpu().numpy()
            for ei in rem:
                ep_successes[ei] = int(succ_cur_np[ei])
                ep_done_timeout[ei] = True

        saved_viewers: list[str] = []
        if viewer_tag:
            vdir = Path(args.viewer_dir)
            vdir.mkdir(parents=True, exist_ok=True)
            for eid, frames in viewer_frames.items():
                if not frames:
                    continue
                ord_i, sc_cat, sc_oid = showcase_eids[eid]
                obj_txt, obj_path = object_urdf_for_env(env, eid)
                tbl_txt, tbl_path = table_urdf_for_env(env, eid)
                hole_txt, hole_path = hole_urdf_for_env(env, eid)
                html_str = build_pose_viewer_html(
                    frames=frames,
                    object_urdf_text=obj_txt,
                    table_urdf_text=tbl_txt,
                    hole_urdf_text=hole_txt,
                    object_urdf_path=obj_path,
                    table_urdf_path=tbl_path,
                    hole_urdf_path=hole_path,
                    url_check="skip",
                )
                fname = f"step_{ord_i:02d}_{sc_cat}_{sc_oid}_{viewer_tag}_succ{int(ep_successes[eid])}_v4_{float(peak_v4_t[eid]):.2f}.html"
                out_p = vdir / fname
                out_p.write_text(html_str, encoding="utf-8")
                saved_viewers.append(str(out_p))

        safe_n = np.maximum(n_lift_samp, 1)
        mn_v4_t = np.where(n_lift_samp > 0, sum_v4_t / safe_n, np.nan)
        mn_v4_a = np.where(n_lift_samp > 0, sum_v4_a / safe_n, np.nan)
        mn_ph = np.where(n_lift_samp > 0, sum_phys / safe_n, np.nan)
        mn_pu = np.where(n_lift_samp > 0, sum_pur / safe_n, np.nan)

        def summarize(eids: np.ndarray) -> dict[str, Any]:
            eids = np.asarray(eids, dtype=np.int64)
            lm = n_lift_samp[eids] > 0
            # For switch accuracy / cross SNR, restrict to assets with >=2 distinct grasps
            lm_dist = lm & pair_has_distinct[aidx_np[eids]]
            s4t, s4a = mn_v4_t[eids][lm_dist], mn_v4_a[eids][lm_dist]
            p4t, p4a = peak_v4_t[eids][lm_dist], peak_v4_a[eids][lm_dist]
            s4t_all = mn_v4_t[eids][lm]
            p4t_all = peak_v4_t[eids][lm]

            m4t = float(np.mean(s4t)) if s4t.size else 0.0
            m4a = float(np.mean(s4a)) if s4a.size else 0.0
            med4t = float(np.median(s4t)) if s4t.size else 0.0
            med4a = float(np.median(s4a)) if s4a.size else 0.0

            b_set = set(int(e) for e in eids if e < n_block)
            dpos, drot = [], []
            for b in b_set:
                if (b + n_block) in eids and pair_has_distinct[aidx_np[b]] and n_lift_samp[b] > 0 and n_lift_samp[b + n_block] > 0:
                    dpos.append(float(np.linalg.norm(best_palm_pos_obj[b] - best_palm_pos_obj[b + n_block]) * 100.0))
                    drot.append(_rot_geodesic_deg(best_palm_rot_obj[b], best_palm_rot_obj[b + n_block]))

            return {
                "n_episodes": int(eids.size),
                "lift_rate": float(ever_lifted[eids].mean()),
                "mean_successes": float(ep_successes[eids].mean()),
                "done_max_rate": float(ep_done_max[eids].mean()),
                "fall_rate": float(ep_done_fall[eids].mean()),
                "timeout_rate": float(ep_done_timeout[eids].mean()),
                "v4_mean_true": float(np.mean(s4t_all)) if s4t_all.size else 0.0,
                "v4_peak_true": float(np.mean(p4t_all)) if p4t_all.size else 0.0,
                "v4_mean_alt": m4a,
                "v4_snr_mean": m4t / max(m4a, 1e-4),
                "v4_snr_med": med4t / max(med4a, 1e-4),
                "v4_sw_mean": float((s4t > s4a).mean()) if s4t.size else 0.0,
                "v4_sw_peak": float((p4t > p4a).mean()) if p4t.size else 0.0,
                "pct_pk_ge_050": float((peak_v4_t[eids] >= 0.50).mean()),
                "pct_pk_ge_065": float((peak_v4_t[eids] >= 0.65).mean()),
                "aff_purity": float(np.mean(mn_pu[eids][lm])) if lm.any() else 0.0,
                "phys_valid": float(np.mean(mn_ph[eids][lm])) if lm.any() else 0.0,
                "ab_palm_cm": float(np.mean(dpos)) if dpos else 0.0,
                "ab_palm_deg": float(np.mean(drot)) if drot else 0.0,
            }

        agg = summarize(np.arange(n_envs))
        seen10_agg = summarize(np.flatnonzero(is_seen10_env))
        new12_agg = summarize(np.flatnonzero(~is_seen10_env))
        by_cat = {}
        for cid, cname in enumerate(cat_list):
            e_c = np.array([e for e in range(n_envs) if int(cat_ids_per_asset[aidx_np[e]]) == cid], dtype=np.int64)
            by_cat[cname] = summarize(e_c)

        elapsed = time.perf_counter() - tp
        print(
            f"[{pass_name:28s}] {elapsed:4.1f}s | "
            f"ALL22: lift={agg['lift_rate']*100:5.1f}% succ={agg['mean_successes']:.2f}/6 done6={agg['done_max_rate']*100:5.1f}% "
            f"V4={agg['v4_mean_true']:.3f}(pk={agg['v4_peak_true']:.3f} snr={agg['v4_snr_mean']:.2f}x sw={agg['v4_sw_mean']*100:.1f}%) pur={agg['aff_purity']:.3f} sep={agg['ab_palm_cm']:.1f}cm/{agg['ab_palm_deg']:.0f}deg | "
            f"Seen10={seen10_agg['mean_successes']:.2f} New12={new12_agg['mean_successes']:.2f}",
            flush=True,
        )
        return {
            "pass_name": pass_name,
            "mask_mode": mask_mode,
            "thr": thr,
            "sync_blocks": sync_blocks,
            "elapsed_s": elapsed,
            "all_22": agg,
            "seen_10": seen10_agg,
            "new_12": new12_agg,
            "by_cat": by_cat,
            "saved_viewers": saved_viewers,
        }

    passes = [
        ("Sem_Strict_tol04_thr65", "sem", 0.65, False, "1_sem", 0),
        ("Geo38_Strict_tol04_thr65", "geo38", 0.65, False, "2_geo38", 0),
        ("Sem_SyncedCF_tol04", "sem", 0.0, True, None, 100),
        ("Geo38_SyncedCF_tol04", "geo38", 0.0, True, None, 100),
    ]

    results = {}
    for pname, mmode, thr, sblk, vtag, soff in passes:
        results[pname] = run_pass(pname, mmode, thr, sblk, vtag, soff)

    print("\n=== PER-CATEGORY DUAL-TRACK COMPARISON (22 Categories, tol=0.04m) ===", flush=True)
    print(f"{'Category':16s} | {'Sem Strict (lift/succ/V4/pur)':30s} | {'Geo38 Strict (lift/succ/V4/pur)':31s} | {'CF sw(sem/geo)':16s}", flush=True)
    print("-" * 104, flush=True)
    for c in cat_list:
        s = results["Sem_Strict_tol04_thr65"]["by_cat"][c]
        g = results["Geo38_Strict_tol04_thr65"]["by_cat"][c]
        cs = results["Sem_SyncedCF_tol04"]["by_cat"][c]
        cg = results["Geo38_SyncedCF_tol04"]["by_cat"][c]
        tag = "*" if c not in SEEN_10_CATS else " "
        print(
            f"{tag}{c:15s} | "
            f"{s['lift_rate']*100:4.0f}% {s['mean_successes']:4.2f} {s['v4_mean_true']:.2f}({s['v4_peak_true']:.2f}) {s['aff_purity']:.2f}   | "
            f"{g['lift_rate']*100:4.0f}% {g['mean_successes']:4.2f} {g['v4_mean_true']:.2f}({g['v4_peak_true']:.2f}) {g['aff_purity']:.2f}    | "
            f"{cs['v4_sw_mean']*100:4.0f}% / {cg['v4_sw_mean']*100:4.0f}%",
            flush=True,
        )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps(
            {
                "checkpoint": args.checkpoint,
                "manifest": args.manifest,
                "categories": cat_list,
                "n_assets": n_objs,
                "trials_per_obj_grasp": n_trials,
                "tol_m": 0.04,
                "passes": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[eval_22cat] Saved full JSON report -> {out_p} (total {time.perf_counter() - t0:.1f}s)", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
