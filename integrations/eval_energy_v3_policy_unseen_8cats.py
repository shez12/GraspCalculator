#!/usr/bin/env python3
"""Zero-Shot Unseen-Category Evaluation of Phase 1 Energy V3 Single-Ref RL policy (`best/model.pth`).

Evaluates on 8 STRICTLY NEVER-SEEN OakInk categories (15 assets: 13 real + 2 virtual):
  bottle, cameras, cup, cylinder_bottle, lotion_pump, mug, squeezable, teapot

Neither the RL policy (`best/model.pth`) nor the Energy V3 scorer (`grasp_energy_61d_v3_singleref_4intent.pt`)
ever saw ANY of these 8 categories during training!

Each of the 15 unseen assets is paired with TWO distinct, physically valid, tabletop-reachable
REAL OakInk single-frame 61D references (Mode A = primary `use`, Mode B = distinct `alt`), and
evaluated across two passes (180 envs = 15 assets x 2 modes x 6 trials):
  - Pass 1 (Natural Ref-Aligned Spawn): zero-shot unseen-category grasping, 6D goal tracking,
    Energy V3 single-ref score, cross-mode separation & mode-switch accuracy + 16 paired 3D Viewer HTMLs.
  - Pass 2 (Bit-for-Bit Identical Tabletop Pose Counterfactual Swap): exact same initial object pose,
    robot start pose, and 6D goal trajectory across Mode A vs Mode B, isolating 100% pure policy causality.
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


VIEWER_SHOWCASE_UNSEEN: list[tuple[str, str]] = [
    ("mug", "S10001"),
    ("teapot", "C13001"),
    ("cameras", "C50001"),
    ("bottle", "A16012"),
    ("lotion_pump", "A02011"),
    ("cylinder_bottle", "A15015"),
    ("squeezable", "C03001"),
    ("cup", "C11001"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--checkpoint",
        default="/home/szc/work/newsimtoolreal/simtoolreal/outputs/2026-12-04/15-41-52/0_simtoolreal_pointnet_sapg/best/model.pth",
    )
    ap.add_argument(
        "--manifest",
        default="/home/szc/data/simtoolreal_oakink_unseen_assets/manifest_8unseen_cats_15obj.json",
    )
    ap.add_argument(
        "--v3_bank",
        default="/home/szc/work/graspcalculator/refs_camp_by_cat/grasp_energy_61d_v3_singleref_4intent.pt",
    )
    ap.add_argument(
        "--unseen_refs",
        default="/home/szc/work/graspcalculator/refs_camp_by_cat/unseen_8cat_15obj_singlerefs.pt",
    )
    ap.add_argument(
        "--out_json",
        default="/home/szc/work/graspcalculator/reports/eval_phase1_energy_v3_best_unseen_8cats.json",
    )
    ap.add_argument(
        "--viewer_dir",
        default="/home/szc/work/newsimtoolreal/simtoolreal/outputs/2026-12-07/eval_energy_v3_unseen_8cats/interactive_viewer",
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
    n_objs = len(assets_meta)  # 15
    n_trials = int(args.trials)  # 6
    n_block = n_objs * n_trials  # 90 envs per mode (15 objs x 6 trials)
    n_envs = n_block * 2  # 180 envs: [0..89]=Mode A, [90..179]=Mode B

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

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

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

    # Exact Phase 1 observation & 6D goal configuration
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

    # Skip built-in init_grasp_scorer (since unseen categories are NOT in v3_bank's seen 10 cats)
    # and attach the frozen Energy V3 runner cleanly right after env init!
    env_cfg.reward.keypoint_rew_scale = 600.0
    env_cfg.reward.grasp_score_backend = "object_centric_amp"
    env_cfg.reward.grasp_score_ref = ""
    env_cfg.reward.grasp_score_ref_dir = ""
    env_cfg.reward.grasp_score_camp_bank = ""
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

    # Verify round-robin alignment across Mode A block (0..89) and Mode B block (90..179)
    aidx_np = env._object_asset_index_per_env.cpu().numpy()
    for b in range(n_block):
        assert aidx_np[b] == aidx_np[b + n_block], f"Asset mismatch at {b}: {aidx_np[b]} vs {aidx_np[b+n_block]}"
    print(f"[unseen_eval] Verified 100% aligned asset mapping across 2 blocks of {n_block} envs ({n_objs} objs x {n_trials} trials).", flush=True)

    # Attach frozen Energy V3 scorer (trained ONLY on Seen 10 cats, zero unseen leakage!)
    repo_root = Path("/home/szc/work/newsimtoolreal/simtoolreal")
    robot_urdf = repo_root / env.cfg.assets.robot_urdf
    env._grasp_backend = "object_centric_amp"
    env._grasp_hand = URDFHand(sharpa_ha4("left", urdf_path=str(robot_urdf), points_per_link=64), device=dev)
    env._grasp_body_names = list(env.robot.body_names)

    v3_runner = OnlineCAMPRunner(args.v3_bank, device=dev, chunk=512)
    v3_runner.push_replay = lambda *a, **kw: None
    env._camp_runner = v3_runner
    env._grasp_scorer = v3_runner

    # Build 30 per-(asset, mode) tables: rid = ai * 2 (Mode A) or ai * 2 + 1 (Mode B)
    clouds = env._asset_clouds
    pts_full = clouds["points"].to(dev, dtype=torch.float32)  # (15, 256, 3)
    nrm_full = clouds["normals"].to(dev, dtype=torch.float32)  # (15, 256, 3)
    aff_default = clouds["afford_mask"].to(dev, dtype=torch.float32)  # (15, 256)
    pids_all = clouds["part_ids"].to(dev, dtype=torch.long)  # (15, 256)
    extents = clouds["extents"].to(dev, dtype=torch.float32)  # (15, 3)
    M = pts_full.shape[1]
    num_refs = n_objs * 2  # 30

    env._grasp_obj_pts = pts_full
    env._grasp_obj_nrm = nrm_full
    env._grasp_obj_aff = aff_default
    env._grasp_asset_cat_ids = clouds["category_id"].to(dev, dtype=torch.long)
    env._grasp_multi_mode = True

    ref_aff_table = aff_default.unsqueeze(0).repeat(num_refs, 1, 1)  # (30, 15, 256)
    ref_lax_table = torch.zeros((num_refs, n_objs, 3), dtype=torch.float32, device=dev)
    ref_61d_table = torch.zeros((num_refs, 61), dtype=torch.float32, device=dev)
    ref_39d_table = torch.zeros((num_refs, 39), dtype=torch.float32, device=dev)
    ref_names: list[str] = []

    for ai in range(n_objs):
        a_meta = assets_meta[ai]
        pnames = a_meta["part_names"]
        for m_idx, (meta_list, t61, t39) in enumerate(
            [
                (urefs["mode_a_meta"], urefs["mode_a_61d"], urefs["mode_a_39d"]),
                (urefs["mode_b_meta"], urefs["mode_b_61d"], urefs["mode_b_39d"]),
            ]
        ):
            rid = ai * 2 + m_idx
            ment = meta_list[ai]
            raff_names = set(ment["afford_parts"])
            hit_pis = [pi for pi, pn in enumerate(pnames) if pn in raff_names]
            assert hit_pis, f"Missing parts {raff_names} in {a_meta['name']}"
            mask_am = torch.zeros(M, dtype=torch.bool, device=dev)
            for pi in hit_pis:
                mask_am |= pids_all[ai] == pi
            ref_aff_table[rid, ai] = mask_am.float()

            wrk_pis = [pi for pi in range(len(pnames)) if pi not in hit_pis]
            if wrk_pis:
                wrk_m = torch.zeros(M, dtype=torch.bool, device=dev)
                for pi in wrk_pis:
                    wrk_m |= pids_all[ai] == pi
                if mask_am.sum() > 2 and wrk_m.sum() > 2:
                    v = pts_full[ai, wrk_m].mean(dim=0) - pts_full[ai, mask_am].mean(dim=0)
                    vn = torch.norm(v)
                    if vn > 1e-4:
                        ref_lax_table[rid, ai] = v / vn
            else:
                # Single-part object (e.g. cup): canonical +X axis
                ref_lax_table[rid, ai] = torch.tensor([1.0, 0.0, 0.0], device=dev)

            ref_61d_table[rid] = t61[ai].to(dev, dtype=torch.float32)
            ref_39d_table[rid] = t39[ai].to(dev, dtype=torch.float32)
            ref_names.append(f"{a_meta['category']}_{a_meta['obj_id']}_{'A' if m_idx == 0 else 'B'}_{ment['intent']}")

    idx128 = torch.linspace(0, M - 1, 128, device=dev).long()
    env._grasp_ref_aff_per_asset = ref_aff_table.contiguous()
    env._grasp_ref_local_axis_per_asset = ref_lax_table.contiguous()
    env._camp_pts_128 = pts_full[:, idx128].contiguous()
    env._camp_nrm_128 = nrm_full[:, idx128].contiguous()
    env._camp_extents = extents.contiguous()
    env._camp_ref_aff_128 = ref_aff_table[:, :, idx128].contiguous()
    env._grasp_ref_feats = ref_39d_table.contiguous()
    env._grasp_ref_feats_61d = ref_61d_table.contiguous()
    env._grasp_ref_names = ref_names
    env._grasp_env_ref_ids = torch.zeros(n_envs, dtype=torch.long, device=dev)
    env._grasp_env_ref_61d = torch.zeros((n_envs, 61), dtype=torch.float32, device=dev)

    env._current_success_tolerance_per_cat = torch.full((num_refs,), 0.04, dtype=torch.float32, device=dev)
    env._current_grasp_score_threshold_per_cat = torch.full((num_refs,), 0.0, dtype=torch.float32, device=dev)
    env._last_curriculum_update_per_cat = [0] * num_refs

    # Invalidate PointNet obs caches so _ensure_obs_pointcloud_buffers rebuilds (30, 15, 128, 1)
    env._obs_asset_pts = None
    env._obs_asset_nrm = None
    env._obs_asset_afford = None
    env._obs_asset_s_ax = None

    # Monkey-patch sample_env_ref_ids: Block 0 -> Mode A (ai*2), Block 1 -> Mode B (ai*2+1)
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

    # Restore exact Phase 1 PointNet-SAPG policy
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
    player.reset()
    print(f"[unseen_eval] Restored checkpoint in {time.perf_counter() - t0:.1f}s.", flush=True)

    # Map showcase env_ids (1 object per unseen category x Mode A & B = 16 HTMLs)
    showcase_map: dict[int, tuple[int, str, str, str]] = {}
    for order_i, (sc_cat, sc_oid) in enumerate(VIEWER_SHOWCASE_UNSEEN, start=1):
        match_ai = [ai for ai, a in enumerate(assets_meta) if a["category"] == sc_cat and a["obj_id"] == sc_oid]
        if not match_ai:
            continue
        ai = match_ai[0]
        assert int(aidx_np[ai]) == ai
        ia = urefs["mode_a_meta"][ai]["intent"]
        ib = urefs["mode_b_meta"][ai]["intent"]
        pa = "_".join(urefs["mode_a_meta"][ai]["afford_parts"])
        pb = "_".join(urefs["mode_b_meta"][ai]["afford_parts"])
        showcase_map[ai] = (order_i, sc_cat, sc_oid, f"0A_{ia}_{pa}")
        showcase_map[ai + n_block] = (order_i, sc_cat, sc_oid, f"1B_{ib}_{pb}")

    cat_ids_per_asset = env._grasp_asset_cat_ids.cpu().numpy()

    def _rot_geodesic_deg(R1: np.ndarray, R2: np.ndarray) -> float:
        tr = float(np.trace(R1.T @ R2))
        cos_a = max(-1.0, min(1.0, (tr - 1.0) * 0.5))
        return math.degrees(math.acos(cos_a))

    def run_pass(pass_name: str, sync_blocks: bool, record_viewers: bool, seed_offset: int) -> dict[str, Any]:
        tp = time.perf_counter()
        torch.manual_seed(args.seed + seed_offset)
        np.random.seed(args.seed + seed_offset)
        pass_ctrl["sync_blocks"] = sync_blocks

        player.reset()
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
        ep_steps = np.zeros(n_envs, dtype=np.int64)

        n_lift_samp = np.zeros(n_envs, dtype=np.int64)
        sum_s_true = np.zeros(n_envs, dtype=np.float64)
        peak_s_true = np.zeros(n_envs, dtype=np.float64)
        sum_s_alt = np.zeros(n_envs, dtype=np.float64)
        peak_s_alt = np.zeros(n_envs, dtype=np.float64)
        sum_phys = np.zeros(n_envs, dtype=np.float64)
        sum_pur = np.zeros(n_envs, dtype=np.float64)

        best_palm_pos_obj = np.zeros((n_envs, 3), dtype=np.float64)
        best_palm_rot_obj = np.repeat(np.eye(3, dtype=np.float64)[None, :, :], n_envs, axis=0)
        best_score_for_pose = np.full(n_envs, -1.0, dtype=np.float64)

        prev_succ_live = np.zeros(n_envs, dtype=np.int64)
        goal_hit_scores: list[list[float]] = [[] for _ in range(n_envs)]
        viewer_frames: dict[int, list[dict[str, Any]]] = (
            {eid: [] for eid in showcase_map} if record_viewers else {}
        )

        pts128 = env._camp_pts_128
        nrm128 = env._camp_nrm_128
        ext128 = env._camp_extents
        aff128 = env._camp_ref_aff_128
        sign = env._grasp_hand.palm_normal_sign

        for step_i in range(args.max_steps):
            if record_viewers and step_i < args.viewer_steps:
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
            succ_cur_np = env._successes.detach().cpu().numpy()
            prev_ep_succ_np = env._prev_episode_successes.detach().cpu().numpy()
            latest_s_np = env._latest_grasp_score.detach().cpu().numpy()

            just_done = active_now & dones_np
            if just_done.any():
                jd_ids = np.flatnonzero(just_done)
                term_r = env._termination_reasons
                dm_np = term_r["max_successes"].detach().cpu().numpy()
                df_np = term_r["fall"].detach().cpu().numpy()
                dt_np = term_r["timeout"].detach().cpu().numpy()
                for ei in jd_ids:
                    finished[ei] = True
                    ep_steps[ei] = step_i + 1
                    s_final = int(prev_ep_succ_np[ei])
                    ep_successes[ei] = s_final
                    ep_done_max[ei] = bool(dm_np[ei])
                    ep_done_fall[ei] = bool(df_np[ei])
                    ep_done_timeout[ei] = bool(dt_np[ei])
                    if s_final > prev_succ_live[ei]:
                        for _ in range(s_final - prev_succ_live[ei]):
                            goal_hit_scores[ei].append(float(latest_s_np[ei]))
                        prev_succ_live[ei] = s_final

            still_running = ~finished
            sr_ids = np.flatnonzero(still_running)
            if sr_ids.size > 0:
                inc = succ_cur_np[sr_ids] > prev_succ_live[sr_ids]
                if inc.any():
                    for ei in sr_ids[inc]:
                        diff = int(succ_cur_np[ei] - prev_succ_live[ei])
                        for _ in range(diff):
                            goal_hit_scores[ei].append(float(latest_s_np[ei]))
                        prev_succ_live[ei] = int(succ_cur_np[ei])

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
                        r_t = v3_runner.score_batch(
                            hand=hst, sign=sign, obj_canon_pts=pts128[a_sub], obj_canon_nrm=nrm128[a_sub],
                            aff_mask=aff128[ep_rids[sub_t], a_sub], obj_extents=ext128[a_sub],
                            mode_ids=ep_rids[sub_t], obj_rot_w=Ro, obj_pos_w=po,
                            record_replay=False, ref_geom_61d=ep_ref61[sub_t],
                        )
                        r_a = v3_runner.score_batch(
                            hand=hst, sign=sign, obj_canon_pts=pts128[a_sub], obj_canon_nrm=nrm128[a_sub],
                            aff_mask=aff128[ep_alt_rids[sub_t], a_sub], obj_extents=ext128[a_sub],
                            mode_ids=ep_alt_rids[sub_t], obj_rot_w=Ro, obj_pos_w=po,
                            record_replay=False, ref_geom_61d=ep_alt61[sub_t],
                        )

                    st_np = r_t["total"].detach().cpu().numpy()
                    sa_np = r_a["total"].detach().cpu().numpy()
                    ph_np = r_t["f1"].detach().cpu().numpy()
                    pu_np = r_t["f4p"].detach().cpu().numpy()

                    n_lift_samp[sub_np] += 1
                    sum_s_true[sub_np] += st_np
                    peak_s_true[sub_np] = np.maximum(peak_s_true[sub_np], st_np)
                    sum_s_alt[sub_np] += sa_np
                    peak_s_alt[sub_np] = np.maximum(peak_s_alt[sub_np], sa_np)
                    sum_phys[sub_np] += ph_np
                    sum_pur[sub_np] += pu_np

                    for j, ei in enumerate(sub_np):
                        if st_np[j] > best_score_for_pose[ei]:
                            best_score_for_pose[ei] = float(st_np[j])
                            best_palm_pos_obj[ei] = palm_pos_obj[j]
                            best_palm_rot_obj[ei] = palm_rot_obj[j]

            if finished.all():
                break

        rem = np.flatnonzero(~finished)
        if rem.size > 0:
            succ_cur_np = env._successes.detach().cpu().numpy()
            for ei in rem:
                ep_steps[ei] = args.max_steps
                ep_successes[ei] = int(succ_cur_np[ei])
                ep_done_timeout[ei] = True

        saved_viewers: list[str] = []
        if record_viewers:
            vdir = Path(args.viewer_dir)
            vdir.mkdir(parents=True, exist_ok=True)
            for eid, frames in viewer_frames.items():
                if not frames:
                    continue
                order_i, sc_cat, sc_oid, cond_lbl = showcase_map[eid]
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
                s_pk = float(peak_s_true[eid])
                s_ok = int(ep_successes[eid])
                fname = f"step_{order_i:02d}_UNSEEN_{sc_cat}_{sc_oid}_{cond_lbl}_succ{s_ok}_v3_{s_pk:.2f}.html"
                out_p = vdir / fname
                out_p.write_text(html_str, encoding="utf-8")
                saved_viewers.append(str(out_p))
            print(f"[{pass_name}] Saved {len(saved_viewers)} unseen-category 3D viewer HTMLs -> {vdir}", flush=True)

        safe_n = np.maximum(n_lift_samp, 1)
        mean_st = np.where(n_lift_samp > 0, sum_s_true / safe_n, np.nan)
        mean_sa = np.where(n_lift_samp > 0, sum_s_alt / safe_n, np.nan)
        mean_ph = np.where(n_lift_samp > 0, sum_phys / safe_n, np.nan)
        mean_pu = np.where(n_lift_samp > 0, sum_pur / safe_n, np.nan)

        def summarize(eids: np.ndarray) -> dict[str, Any]:
            eids = np.asarray(eids, dtype=np.int64)
            lm = n_lift_samp[eids] > 0
            st = mean_st[eids][lm]
            sa = mean_sa[eids][lm]
            pk = peak_s_true[eids][lm]
            pka = peak_s_alt[eids][lm]
            mn_t = float(np.mean(st)) if st.size else 0.0
            mn_a = float(np.mean(sa)) if sa.size else 0.0
            med_t = float(np.median(st)) if st.size else 0.0
            med_a = float(np.median(sa)) if sa.size else 0.0
            gh_40 = [sum(1 for sc in goal_hit_scores[ei] if sc >= 0.40) for ei in eids]
            gh_50 = [sum(1 for sc in goal_hit_scores[ei] if sc >= 0.50) for ei in eids]
            gh_65 = [sum(1 for sc in goal_hit_scores[ei] if sc >= 0.65) for ei in eids]

            # Paired 3D palm shift for A-B pairs within eids
            b_set = set(int(e) for e in eids if e < n_block)
            dpos, drot = [], []
            for b in b_set:
                if (b + n_block) in eids and n_lift_samp[b] > 0 and n_lift_samp[b + n_block] > 0:
                    dpos.append(float(np.linalg.norm(best_palm_pos_obj[b] - best_palm_pos_obj[b + n_block]) * 100.0))
                    drot.append(_rot_geodesic_deg(best_palm_rot_obj[b], best_palm_rot_obj[b + n_block]))

            return {
                "n_episodes": int(eids.size),
                "n_lifted": int(lm.sum()),
                "lift_rate": float(ever_lifted[eids].mean()),
                "mean_successes_6d": float(ep_successes[eids].mean()),
                "done_max_6d_rate": float(ep_done_max[eids].mean()),
                "fall_rate": float(ep_done_fall[eids].mean()),
                "timeout_rate": float(ep_done_timeout[eids].mean()),
                "mean_succ_v3_040": float(np.mean(gh_40)),
                "mean_succ_v3_050": float(np.mean(gh_50)),
                "mean_succ_v3_065": float(np.mean(gh_65)),
                "pct_peak_ge_040": float((peak_s_true[eids] >= 0.40).mean()),
                "pct_peak_ge_050": float((peak_s_true[eids] >= 0.50).mean()),
                "pct_peak_ge_065": float((peak_s_true[eids] >= 0.65).mean()),
                "peak_v3_true": float(np.mean(pk)) if pk.size else 0.0,
                "peak_v3_alt": float(np.mean(pka)) if pka.size else 0.0,
                "mean_v3_true": mn_t,
                "mean_v3_alt": mn_a,
                "cross_mode_gap": mn_t - mn_a,
                "cross_mode_snr_mean": mn_t / max(mn_a, 1e-4),
                "cross_mode_snr_med": med_t / max(med_a, 1e-4),
                "mode_switch_acc_mean": float((st > sa).mean()) if st.size else 0.0,
                "mode_switch_acc_peak": float((pk > pka).mean()) if pk.size else 0.0,
                "aff_purity": float(np.mean(mean_pu[eids][lm])) if lm.any() else 0.0,
                "phys_valid": float(np.mean(mean_ph[eids][lm])) if lm.any() else 0.0,
                "paired_ab_palm_pos_cm": float(np.mean(dpos)) if dpos else 0.0,
                "paired_ab_palm_rot_deg": float(np.mean(drot)) if drot else 0.0,
            }

        agg = summarize(np.arange(n_envs))
        mode_a_agg = summarize(np.arange(0, n_block))
        mode_b_agg = summarize(np.arange(n_block, n_envs))

        by_cat = {}
        for cid, cname in enumerate(cat_list):
            e_c = np.array([e for e in range(n_envs) if int(cat_ids_per_asset[aidx_np[e]]) == cid], dtype=np.int64)
            by_cat[cname] = summarize(e_c)

        by_obj = {}
        for ai, a in enumerate(assets_meta):
            e_a = np.flatnonzero((np.arange(n_envs) < n_block) & (aidx_np == ai))
            e_b = np.flatnonzero((np.arange(n_envs) >= n_block) & (aidx_np == ai))
            e_ab = np.concatenate([e_a, e_b])
            by_obj[f"{a['category']}/{a['obj_id']}"] = {
                "mode_a_meta": urefs["mode_a_meta"][ai],
                "mode_b_meta": urefs["mode_b_meta"][ai],
                "all": summarize(e_ab),
                "mode_a": summarize(e_a),
                "mode_b": summarize(e_b),
            }

        elapsed = time.perf_counter() - tp
        print(
            f"[{pass_name}] Done in {elapsed:.1f}s | "
            f"All(180): lift={agg['lift_rate']*100:.1f}% 6D_succ={agg['mean_successes_6d']:.2f}/6 "
            f"done6={agg['done_max_6d_rate']*100:.1f}% | "
            f"pkV3={agg['peak_v3_true']:.3f} meanV3={agg['mean_v3_true']:.3f} vs alt={agg['mean_v3_alt']:.3f} "
            f"(snr={agg['cross_mode_snr_mean']:.2f}x sw_mn={agg['mode_switch_acc_mean']*100:.1f}% sw_pk={agg['mode_switch_acc_peak']*100:.1f}%) "
            f"AB_sep={agg['paired_ab_palm_pos_cm']:.1f}cm/{agg['paired_ab_palm_rot_deg']:.0f}deg",
            flush=True,
        )
        return {
            "pass_name": pass_name,
            "sync_blocks": sync_blocks,
            "elapsed_s": elapsed,
            "all_180": agg,
            "mode_a_90": mode_a_agg,
            "mode_b_90": mode_b_agg,
            "by_cat": by_cat,
            "by_obj": by_obj,
            "saved_viewers": saved_viewers,
        }

    res_p1 = run_pass("Pass1_Unseen8Cats_NaturalSpawn", sync_blocks=False, record_viewers=True, seed_offset=0)
    res_p2 = run_pass("Pass2_Unseen8Cats_SyncedPoseCounterfactual", sync_blocks=True, record_viewers=False, seed_offset=100)

    out_payload = {
        "checkpoint": args.checkpoint,
        "v3_bank": args.v3_bank,
        "manifest": args.manifest,
        "unseen_categories": cat_list,
        "n_unseen_assets": n_objs,
        "trials_per_obj_mode": n_trials,
        "tol_m": 0.04,
        "pass1_natural": res_p1,
        "pass2_synced_counterfactual": res_p2,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"[unseen_eval] Wrote full JSON report -> {out_p} (total {time.perf_counter() - t0:.1f}s)", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
