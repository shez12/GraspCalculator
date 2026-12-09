#!/usr/bin/env python3
"""Head-to-Head Zero-Shot Evaluation on ALL 11 Strictly Held-Out Unseen OakInk Categories:
  Phase 1 (`15-41-52/best/model.pth`, Seen 10 cats x 2 intents, Energy V3)
  vs
  Phase 2 (`11-56-18/last/model.pth`, ep 30,000, 22-Cat Intent-Agnostic, Energy V4, 50/50 Dual-Mask)

Evaluates on the BIT-FOR-BIT IDENTICAL 11 unseen categories, real single-frame 61D grasps,
initial tabletop poses, and 6D goal trajectories, scored neutrally by BOTH Energy V3 and Energy V4
plus purely physical metrics (lift, 6D tracking @ tol=0.04m, contact purity, counterfactual switch).

Passes (all inside 1 Isaac Lab session):
  1. Phase1_Sem_Natural          (Phase 1 native Sem Part Mask)
  2. Phase2_Sem_Natural          (Phase 2 Sem Part Mask — direct apples-to-apples)
  3. Phase1_Geo35_Natural        (Phase 1 Pure-Geometry 3.5cm Mask — zero semantic labels)
  4. Phase2_Geo35_Natural        (Phase 2 Pure-Geometry 3.5cm Mask — zero semantic labels)
  5. Phase1_Sem_SyncedCF         (Phase 1 Sem — bit-for-bit same tabletop pose A vs B)
  6. Phase2_Sem_SyncedCF         (Phase 2 Sem — bit-for-bit same tabletop pose A vs B)
  7. Phase2_Geo35_SyncedCF       (Phase 2 Geo35 — bit-for-bit same tabletop pose A vs B)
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ckpt_p1",
        default="/home/szc/work/newsimtoolreal/simtoolreal/outputs/2026-12-04/15-41-52/0_simtoolreal_pointnet_sapg/best/model.pth",
    )
    ap.add_argument(
        "--ckpt_p2",
        default="/home/szc/work/newsimtoolreal/simtoolreal/outputs/2026-12-07/11-56-18/0_simtoolreal_pointnet_sapg/last/model.pth",
    )
    ap.add_argument(
        "--manifest",
        default="/home/szc/data/simtoolreal_oakink_unseen_assets/manifest_11unseen_cats.json",
    )
    ap.add_argument(
        "--unseen_refs",
        default="/home/szc/work/graspcalculator/refs_camp_by_cat/unseen_11cat_singlerefs.pt",
    )
    ap.add_argument(
        "--v3_bank",
        default="/home/szc/work/graspcalculator/refs_camp_by_cat/grasp_energy_61d_v3_singleref_4intent.pt",
    )
    ap.add_argument(
        "--v4_bank",
        default="/home/szc/work/graspcalculator/refs_camp_by_cat/grasp_energy_61d_v4_22cat_agnostic.pt",
    )
    ap.add_argument(
        "--out_json",
        default="/home/szc/work/graspcalculator/reports/eval_unseen_11cats_p1_vs_p2_ep30000.json",
    )
    ap.add_argument(
        "--viewer_dir",
        default="/home/szc/work/newsimtoolreal/simtoolreal/outputs/2026-12-09/eval_unseen_11cats_p1_vs_p2/interactive_viewer",
    )
    ap.add_argument("--trials", type=int, default=6)
    ap.add_argument("--max_steps", type=int, default=1400)
    ap.add_argument("--viewer_steps", type=int, default=360)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    src_manifest = json.loads(Path(args.manifest).read_text())
    assets_meta = src_manifest["assets"]
    cat_list = list(src_manifest["categories"])
    n_objs = len(assets_meta)
    n_trials = int(args.trials)
    n_block = n_objs * n_trials
    n_envs = n_block * 2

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

    urefs = torch.load(args.unseen_refs, map_location="cpu", weights_only=False)
    assert len(urefs["mode_a_meta"]) == n_objs

    task = "Isaacsimenvs-SimToolReal-Direct-v0"
    agent_key = "rl_games_pointnet_sapg_cfg_entry_point"

    env_cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    env_cfg.scene.num_envs = n_envs
    px = env_cfg.sim.physx
    for attr, val in (
        ("gpu_max_rigid_contact_count", 2**19),
        ("gpu_max_rigid_patch_count", 2**17),
        ("gpu_found_lost_pairs_capacity", 2**17),
        ("gpu_found_lost_aggregate_pairs_capacity", 2**17),
        ("gpu_total_aggregate_pairs_capacity", 2**17),
        ("gpu_heap_capacity", 2**23),
        ("gpu_temp_buffer_capacity", 2**22),
        ("gpu_collision_stack_size", 2**23),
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
    env_cfg.termination.grasp_score_threshold_start = 0.0
    env_cfg.termination.grasp_score_threshold_max = 0.0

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
    print(f"[h2h_11unseen] Aligned {n_objs} assets across {len(cat_list)} unseen cats x 2 modes x {n_trials} trials = {n_envs} envs.", flush=True)

    repo_root = Path("/home/szc/work/newsimtoolreal/simtoolreal")
    robot_urdf = repo_root / env.cfg.assets.robot_urdf
    env._grasp_backend = "object_centric_amp"
    env._grasp_hand = URDFHand(sharpa_ha4("left", urdf_path=str(robot_urdf), points_per_link=64), device=dev)
    env._grasp_body_names = list(env.robot.body_names)

    # Neutral dual scorers: BOTH frozen Energy V3 and frozen Energy V4!
    v3_runner = OnlineCAMPRunner(args.v3_bank, device=dev, chunk=512)
    v3_runner.push_replay = lambda *a, **kw: None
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
    num_refs = n_objs * 2
    idx128 = torch.linspace(0, M - 1, 128, device=dev).long()

    env._grasp_obj_pts = pts_full
    env._grasp_obj_nrm = nrm_full
    env._grasp_obj_aff = aff_default
    env._grasp_asset_cat_ids = clouds["category_id"].to(dev, dtype=torch.long)
    env._grasp_multi_mode = True
    env._grasp_agnostic_pool = False

    # Precompute BOTH sem and geo35 tables
    tables: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for mkey, a_aff_k, b_aff_k, a_lax_k, b_lax_k in [
        ("sem", "mode_a_sem_aff", "mode_b_sem_aff", "mode_a_sem_lax", "mode_b_sem_lax"),
        ("geo35", "mode_a_geo35_aff", "mode_b_geo35_aff", "mode_a_geo35_lax", "mode_b_geo35_lax"),
    ]:
        aff_tab = aff_default.unsqueeze(0).repeat(num_refs, 1, 1)
        lax_tab = torch.zeros((num_refs, n_objs, 3), dtype=torch.float32, device=dev)
        for ai in range(n_objs):
            aff_tab[ai * 2, ai] = urefs[a_aff_k][ai].to(dev, dtype=torch.float32)
            aff_tab[ai * 2 + 1, ai] = urefs[b_aff_k][ai].to(dev, dtype=torch.float32)
            lax_tab[ai * 2, ai] = urefs[a_lax_k][ai].to(dev, dtype=torch.float32)
            lax_tab[ai * 2 + 1, ai] = urefs[b_lax_k][ai].to(dev, dtype=torch.float32)
        tables[mkey] = (aff_tab.contiguous(), lax_tab.contiguous())

    ref_61d_table = torch.zeros((num_refs, 61), dtype=torch.float32, device=dev)
    ref_39d_table = torch.zeros((num_refs, 39), dtype=torch.float32, device=dev)
    ref_names: list[str] = []
    for ai in range(n_objs):
        ref_61d_table[ai * 2] = urefs["mode_a_61d"][ai].to(dev, dtype=torch.float32)
        ref_61d_table[ai * 2 + 1] = urefs["mode_b_61d"][ai].to(dev, dtype=torch.float32)
        ref_39d_table[ai * 2] = urefs["mode_a_39d"][ai].to(dev, dtype=torch.float32)
        ref_39d_table[ai * 2 + 1] = urefs["mode_b_39d"][ai].to(dev, dtype=torch.float32)
        ref_names.append(f"{assets_meta[ai]['category']}_{assets_meta[ai]['obj_id']}_A")
        ref_names.append(f"{assets_meta[ai]['category']}_{assets_meta[ai]['obj_id']}_B")

    env._camp_pts_128 = pts_full[:, idx128].contiguous()
    env._camp_nrm_128 = nrm_full[:, idx128].contiguous()
    env._camp_extents = extents.contiguous()
    env._grasp_ref_feats = ref_39d_table.contiguous()
    env._grasp_ref_feats_61d = ref_61d_table.contiguous()
    env._grasp_ref_names = ref_names
    env._grasp_env_ref_ids = torch.zeros(n_envs, dtype=torch.long, device=dev)
    env._grasp_env_ref_61d = torch.zeros((n_envs, 61), dtype=torch.float32, device=dev)
    env._current_success_tolerance_per_cat = torch.full((num_refs,), 0.04, dtype=torch.float32, device=dev)
    env._current_grasp_score_threshold_per_cat = torch.full((num_refs,), 0.0, dtype=torch.float32, device=dev)
    env._last_curriculum_update_per_cat = [0] * num_refs

    def set_mask_mode(mask_mode: str) -> None:
        aff_tab, lax_tab = tables[mask_mode]
        env._grasp_ref_aff_per_asset = aff_tab
        env._grasp_ref_local_axis_per_asset = lax_tab
        env._camp_ref_aff_128 = aff_tab[:, :, idx128].contiguous()
        env._obs_asset_pts = None
        env._obs_asset_nrm = None
        env._obs_asset_afford = None
        env._obs_asset_s_ax = None

    set_mask_mode("sem")

    def _unseen_sample_env_ref_ids(env_obj, env_ids_t: torch.Tensor, fixed_mode_idx=None):
        if env_ids_t.numel() == 0:
            return
        aids = env_obj._object_asset_index_per_env[env_ids_t]
        is_b = (env_ids_t >= n_block).long()
        rids = aids * 2 + is_b
        env_obj._grasp_env_ref_ids[env_ids_t] = rids
        env_obj._grasp_env_ref_61d[env_ids_t] = ref_61d_table[rids]

    gsu.sample_env_ref_ids = _unseen_sample_env_ref_ids
    _unseen_sample_env_ref_ids(env, torch.arange(n_envs, device=dev, dtype=torch.long))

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
    player.has_batch_dimension = True
    player.batch_size = n_envs

    # Showcase 1 real object per category (all 11 unseen categories, Mode A) for P1 vs P2_sem vs P2_geo35!
    showcase_eids: dict[int, tuple[int, str, str, str]] = {}
    seen_sc_cats = set()
    order_i = 0
    for ai, a in enumerate(assets_meta):
        cat = a["category"]
        if cat in seen_sc_cats:
            continue
        # Prefer mug/S10001 for direct continuity with Step 1
        if cat == "mug" and a["obj_id"] != "S10001" and any(x["category"] == "mug" and x["obj_id"] == "S10001" for x in assets_meta):
            continue
        seen_sc_cats.add(cat)
        order_i += 1
        ia = urefs["mode_a_meta"][ai]["intent"]
        pa = "_".join(urefs["mode_a_meta"][ai]["afford_parts"])
        showcase_eids[ai] = (order_i, cat, a["obj_id"], f"{ia}_{pa}")

    cat_ids_per_asset = env._grasp_asset_cat_ids.cpu().numpy()

    def _rot_geodesic_deg(R1: np.ndarray, R2: np.ndarray) -> float:
        tr = float(np.trace(R1.T @ R2))
        cos_a = max(-1.0, min(1.0, (tr - 1.0) * 0.5))
        return math.degrees(math.acos(cos_a))

    def run_pass(
        pass_name: str,
        ckpt_path: str,
        mask_mode: str,
        sync_blocks: bool,
        viewer_tag: str | None,
        seed_offset: int,
    ) -> dict[str, Any]:
        tp = time.perf_counter()
        set_mask_mode(mask_mode)
        player.restore(ckpt_path)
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
        sum_v3_t = np.zeros(n_envs, dtype=np.float64)
        peak_v3_t = np.zeros(n_envs, dtype=np.float64)
        sum_v3_a = np.zeros(n_envs, dtype=np.float64)
        peak_v3_a = np.zeros(n_envs, dtype=np.float64)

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

                    af_t = aff128[ep_rids[sub_t], a_sub]
                    af_a = aff128[ep_alt_rids[sub_t], a_sub]

                    with torch.no_grad():
                        r3_t = v3_runner.score_batch(
                            hand=hst, sign=sign, obj_canon_pts=pts128[a_sub], obj_canon_nrm=nrm128[a_sub],
                            aff_mask=af_t, obj_extents=ext128[a_sub], mode_ids=ep_rids[sub_t],
                            obj_rot_w=Ro, obj_pos_w=po, record_replay=False, ref_geom_61d=ep_ref61[sub_t],
                        )
                        r3_a = v3_runner.score_batch(
                            hand=hst, sign=sign, obj_canon_pts=pts128[a_sub], obj_canon_nrm=nrm128[a_sub],
                            aff_mask=af_a, obj_extents=ext128[a_sub], mode_ids=ep_alt_rids[sub_t],
                            obj_rot_w=Ro, obj_pos_w=po, record_replay=False, ref_geom_61d=ep_alt61[sub_t],
                        )
                        r4_t = v4_runner.score_batch(
                            hand=hst, sign=sign, obj_canon_pts=pts128[a_sub], obj_canon_nrm=nrm128[a_sub],
                            aff_mask=af_t, obj_extents=ext128[a_sub], mode_ids=ep_rids[sub_t],
                            obj_rot_w=Ro, obj_pos_w=po, record_replay=False, ref_geom_61d=ep_ref61[sub_t],
                        )
                        r4_a = v4_runner.score_batch(
                            hand=hst, sign=sign, obj_canon_pts=pts128[a_sub], obj_canon_nrm=nrm128[a_sub],
                            aff_mask=af_a, obj_extents=ext128[a_sub], mode_ids=ep_alt_rids[sub_t],
                            obj_rot_w=Ro, obj_pos_w=po, record_replay=False, ref_geom_61d=ep_alt61[sub_t],
                        )

                    s3t = r3_t["total"].detach().cpu().numpy()
                    s3a = r3_a["total"].detach().cpu().numpy()
                    s4t = r4_t["total"].detach().cpu().numpy()
                    s4a = r4_a["total"].detach().cpu().numpy()
                    ph = r4_t["f1"].detach().cpu().numpy()
                    pu = r4_t["f4p"].detach().cpu().numpy()

                    n_lift_samp[sub_np] += 1
                    sum_v3_t[sub_np] += s3t
                    peak_v3_t[sub_np] = np.maximum(peak_v3_t[sub_np], s3t)
                    sum_v3_a[sub_np] += s3a
                    peak_v3_a[sub_np] = np.maximum(peak_v3_a[sub_np], s3a)
                    sum_v4_t[sub_np] += s4t
                    peak_v4_t[sub_np] = np.maximum(peak_v4_t[sub_np], s4t)
                    sum_v4_a[sub_np] += s4a
                    peak_v4_a[sub_np] = np.maximum(peak_v4_a[sub_np], s4a)
                    sum_phys[sub_np] += ph
                    sum_pur[sub_np] += pu

                    sc_avg = 0.5 * (s3t + s4t)
                    for j, ei in enumerate(sub_np):
                        if sc_avg[j] > best_score_for_pose[ei]:
                            best_score_for_pose[ei] = float(sc_avg[j])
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
                ord_i, sc_cat, sc_oid, cond_lbl = showcase_eids[eid]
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
                fname = f"step_{ord_i:02d}_{sc_cat}_{sc_oid}_{viewer_tag}_succ{int(ep_successes[eid])}_v4_{float(peak_v4_t[eid]):.2f}_v3_{float(peak_v3_t[eid]):.2f}.html"
                out_p = vdir / fname
                out_p.write_text(html_str, encoding="utf-8")
                saved_viewers.append(str(out_p))

        safe_n = np.maximum(n_lift_samp, 1)
        mn_v3_t = np.where(n_lift_samp > 0, sum_v3_t / safe_n, np.nan)
        mn_v3_a = np.where(n_lift_samp > 0, sum_v3_a / safe_n, np.nan)
        mn_v4_t = np.where(n_lift_samp > 0, sum_v4_t / safe_n, np.nan)
        mn_v4_a = np.where(n_lift_samp > 0, sum_v4_a / safe_n, np.nan)
        mn_ph = np.where(n_lift_samp > 0, sum_phys / safe_n, np.nan)
        mn_pu = np.where(n_lift_samp > 0, sum_pur / safe_n, np.nan)

        def summarize(eids: np.ndarray) -> dict[str, Any]:
            eids = np.asarray(eids, dtype=np.int64)
            lm = n_lift_samp[eids] > 0
            s3t, s3a = mn_v3_t[eids][lm], mn_v3_a[eids][lm]
            p3t, p3a = peak_v3_t[eids][lm], peak_v3_a[eids][lm]
            s4t, s4a = mn_v4_t[eids][lm], mn_v4_a[eids][lm]
            p4t, p4a = peak_v4_t[eids][lm], peak_v4_a[eids][lm]

            m3t = float(np.mean(s3t)) if s3t.size else 0.0
            m3a = float(np.mean(s3a)) if s3a.size else 0.0
            m4t = float(np.mean(s4t)) if s4t.size else 0.0
            m4a = float(np.mean(s4a)) if s4a.size else 0.0

            b_set = set(int(e) for e in eids if e < n_block)
            dpos, drot = [], []
            for b in b_set:
                if (b + n_block) in eids and n_lift_samp[b] > 0 and n_lift_samp[b + n_block] > 0:
                    dpos.append(float(np.linalg.norm(best_palm_pos_obj[b] - best_palm_pos_obj[b + n_block]) * 100.0))
                    drot.append(_rot_geodesic_deg(best_palm_rot_obj[b], best_palm_rot_obj[b + n_block]))

            return {
                "n_episodes": int(eids.size),
                "lift_rate": float(ever_lifted[eids].mean()),
                "mean_successes_6d": float(ep_successes[eids].mean()),
                "done_max_6d_rate": float(ep_done_max[eids].mean()),
                "fall_rate": float(ep_done_fall[eids].mean()),
                "timeout_rate": float(ep_done_timeout[eids].mean()),
                "v3_mean_true": m3t,
                "v3_mean_alt": m3a,
                "v3_peak_true": float(np.mean(p3t)) if p3t.size else 0.0,
                "v3_snr": m3t / max(m3a, 1e-4),
                "v3_sw_mean": float((s3t > s3a).mean()) if s3t.size else 0.0,
                "v3_sw_peak": float((p3t > p3a).mean()) if p3t.size else 0.0,
                "v3_pct_pk_ge_050": float((peak_v3_t[eids] >= 0.50).mean()),
                "v4_mean_true": m4t,
                "v4_mean_alt": m4a,
                "v4_peak_true": float(np.mean(p4t)) if p4t.size else 0.0,
                "v4_snr": m4t / max(m4a, 1e-4),
                "v4_sw_mean": float((s4t > s4a).mean()) if s4t.size else 0.0,
                "v4_sw_peak": float((p4t > p4a).mean()) if p4t.size else 0.0,
                "v4_pct_pk_ge_050": float((peak_v4_t[eids] >= 0.50).mean()),
                "v4_pct_pk_ge_065": float((peak_v4_t[eids] >= 0.65).mean()),
                "aff_purity": float(np.mean(mn_pu[eids][lm])) if lm.any() else 0.0,
                "phys_valid": float(np.mean(mn_ph[eids][lm])) if lm.any() else 0.0,
                "ab_palm_cm": float(np.mean(dpos)) if dpos else 0.0,
                "ab_palm_deg": float(np.mean(drot)) if drot else 0.0,
            }

        agg = summarize(np.arange(n_envs))
        by_cat = {}
        for cid, cname in enumerate(cat_list):
            e_c = np.array([e for e in range(n_envs) if int(cat_ids_per_asset[aidx_np[e]]) == cid], dtype=np.int64)
            by_cat[cname] = summarize(e_c)

        elapsed = time.perf_counter() - tp
        print(
            f"[{pass_name:24s}] {elapsed:4.1f}s | lift={agg['lift_rate']*100:5.1f}% 6D={agg['mean_successes_6d']:.2f}/6 "
            f"done6={agg['done_max_6d_rate']*100:5.1f}% pur={agg['aff_purity']:.3f} | "
            f"V3={agg['v3_mean_true']:.3f}(pk={agg['v3_peak_true']:.3f} snr={agg['v3_snr']:.2f}x sw={agg['v3_sw_mean']*100:.1f}%) | "
            f"V4={agg['v4_mean_true']:.3f}(pk={agg['v4_peak_true']:.3f} snr={agg['v4_snr']:.2f}x sw={agg['v4_sw_mean']*100:.1f}%) | "
            f"sep={agg['ab_palm_cm']:.1f}cm/{agg['ab_palm_deg']:.0f}deg",
            flush=True,
        )
        return {
            "pass_name": pass_name,
            "mask_mode": mask_mode,
            "sync_blocks": sync_blocks,
            "elapsed_s": elapsed,
            "all": agg,
            "by_cat": by_cat,
            "saved_viewers": saved_viewers,
        }

    passes = [
        ("P1_Sem_Natural", args.ckpt_p1, "sem", False, "1_P1_sem", 0),
        ("P2_Sem_Natural", args.ckpt_p2, "sem", False, "2_P2_sem", 0),
        ("P1_Geo35_Natural", args.ckpt_p1, "geo35", False, None, 0),
        ("P2_Geo35_Natural", args.ckpt_p2, "geo35", False, "3_P2_geo35", 0),
        ("P1_Sem_SyncedCF", args.ckpt_p1, "sem", True, None, 100),
        ("P2_Sem_SyncedCF", args.ckpt_p2, "sem", True, None, 100),
        ("P2_Geo35_SyncedCF", args.ckpt_p2, "geo35", True, None, 100),
    ]

    results = {}
    for pname, ckpt, mmode, sblk, vtag, soff in passes:
        results[pname] = run_pass(pname, ckpt, mmode, sblk, vtag, soff)

    print("\n=== PER-CATEGORY HEAD-TO-HEAD (Natural Spawn, 11 Unseen Categories) ===", flush=True)
    print(f"{'Category':16s} | {'P1_sem lift/6D/V3/V4':26s} | {'P2_sem lift/6D/V3/V4':26s} | {'P2_geo lift/6D/V4/pur':26s}", flush=True)
    print("-" * 102, flush=True)
    for c in cat_list:
        a = results["P1_Sem_Natural"]["by_cat"][c]
        b = results["P2_Sem_Natural"]["by_cat"][c]
        g = results["P2_Geo35_Natural"]["by_cat"][c]
        print(
            f"{c:16s} | "
            f"{a['lift_rate']*100:4.0f}% {a['mean_successes_6d']:4.2f} {a['v3_peak_true']:.2f}/{a['v4_peak_true']:.2f}   | "
            f"{b['lift_rate']*100:4.0f}% {b['mean_successes_6d']:4.2f} {b['v3_peak_true']:.2f}/{b['v4_peak_true']:.2f}   | "
            f"{g['lift_rate']*100:4.0f}% {g['mean_successes_6d']:4.2f} {g['v4_peak_true']:.2f}/{g['aff_purity']:.2f}",
            flush=True,
        )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps(
            {
                "ckpt_p1": args.ckpt_p1,
                "ckpt_p2": args.ckpt_p2,
                "manifest": args.manifest,
                "unseen_categories": cat_list,
                "n_assets": n_objs,
                "trials_per_obj_mode": n_trials,
                "tol_m": 0.04,
                "passes": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[h2h_11unseen] Saved full JSON report -> {out_p} (total {time.perf_counter() - t0:.1f}s)", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
