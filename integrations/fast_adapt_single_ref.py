#!/usr/bin/env python3
"""Generic Single-Sample Fast Post-Training (Tier 2) for SimToolReal x Energy V3/V4.

Given ANY single target bundle `.pt`:
  {label, category, obj_id, manifest_path, ref_61d (61,), ref_39d (39,), aff_mask_256 (256,), local_axis (3,)}
+ a pretrained base policy checkpoint (`best/model.pth`)
+ a frozen Energy V3/V4 scorer bank (`grasp_energy_61d_v3_singleref_4intent.pt`)

This script:
  1. Runs a deterministic BEFORE evaluation (0 min) on 64 paired trials + saves 3D Viewer HTMLs;
  2. Runs lightweight full-parameter PPO/SAPG adaptation (`num_envs=1024`, `lr=1e-4`, wall-clock budget
     default 6.0 min) with zero manual reward engineering (exact Phase 1 Energy potential shaping);
  3. Runs the exact same deterministic AFTER evaluation + saves 3D Viewer HTMLs (`BEFORE` vs `AFTER`)
     under `outputs/2026-12-07/fast_adapt_<label>/interactive_viewer/` so `http://localhost:8088/`
     indexes them immediately!
"""

from __future__ import annotations

import argparse
import copy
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
        "--checkpoint",
        default="/home/szc/work/newsimtoolreal/simtoolreal/outputs/2026-12-04/15-41-52/0_simtoolreal_pointnet_sapg/best/model.pth",
    )
    ap.add_argument(
        "--energy_bank",
        default="/home/szc/work/graspcalculator/refs_camp_by_cat/grasp_energy_61d_v3_singleref_4intent.pt",
    )
    ap.add_argument(
        "--target_pt",
        default="/home/szc/work/graspcalculator/refs_camp_by_cat/fast_adapt_target_mug_S10001_handle.pt",
    )
    ap.add_argument("--num_envs", type=int, default=1536)
    ap.add_argument("--num_sapg_blocks", type=int, default=6)
    ap.add_argument("--max_minutes", type=float, default=6.0)
    ap.add_argument("--snapshot_minutes", default="2.0", help="Comma-separated wall-clock minutes to save intermediate checkpoints.")
    ap.add_argument("--thr_max", type=float, default=0.65, help="Max grasp_score curriculum threshold during fast adaptation.")
    ap.add_argument("--pre_lift_mult", type=float, default=0.0, help="Pre-lift Energy shaping multiplier (env.reward.grasp_score_pre_lift_mult).")
    ap.add_argument("--hover_height_m", type=float, default=0.0, help="If >0, suspend object this height (m) above table with upward-free air-suspension until lifted or hold_steps.")
    ap.add_argument("--hover_hold_steps", type=int, default=120, help="Max policy steps (60Hz) to hold air-suspension before releasing to gravity.")
    ap.add_argument("--label_override", default="", help="Optional override for target label / output folder name.")
    ap.add_argument("--max_epochs", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--critic_lr", type=float, default=1.0e-4)
    ap.add_argument("--kl_threshold", type=float, default=0.020)
    ap.add_argument("--critic_warmup_epochs", type=int, default=0)
    ap.add_argument("--warm_adam_v", action="store_true", default=True)
    ap.add_argument("--sigma_min", type=float, default=0.0)
    ap.add_argument("--sigma_max", type=float, default=0.0)
    ap.add_argument("--sigma_scale", type=float, default=1.0)
    ap.add_argument("--eval_trials", type=int, default=64)
    ap.add_argument("--eval_max_steps", type=int, default=1200)
    ap.add_argument("--viewer_steps", type=int, default=360)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_root", default="/home/szc/work/newsimtoolreal/simtoolreal/outputs/2026-12-09")
    ap.add_argument("--report_dir", default="/home/szc/work/graspcalculator/reports")
    args = ap.parse_args()

    t0 = time.perf_counter()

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
    from isaacsimenvs.utils.rlgames_utils import EnvStatsAlgoObserver, MultiObserver, register_rlgames_env
    from isaacsimenvs.tasks.simtoolreal.utils.grasp_score_utils import _quat_to_mat, _build_hand_state
    import isaacsimenvs.tasks.simtoolreal.utils.grasp_score_utils as gsu
    from isaacsimenvs.tasks.simtoolreal.pose_viewer import (
        build_pose_viewer_html,
        capture_pose_viewer_frame,
        hole_urdf_for_env,
        object_urdf_for_env,
        table_urdf_for_env,
    )
    from rl_games.common.algo_observer import AlgoObserver
    from rl_games.torch_runner import Runner

    sys.path.insert(0, "/home/szc/work/graspcalculator")
    from graspcalc.hands import URDFHand
    from graspcalc.robots import sharpa_ha4
    from graspcalc.object_centric_amp import OnlineCAMPRunner

    target = torch.load(args.target_pt, map_location="cpu", weights_only=False)
    label = str(args.label_override).strip() if str(args.label_override).strip() else str(target["label"])
    run_dir = Path(args.out_root) / f"fast_adapt_{label}"
    viewer_dir = run_dir / "interactive_viewer"
    viewer_dir.mkdir(parents=True, exist_ok=True)

    n_envs = int(args.num_envs)
    n_eval = min(int(args.eval_trials), n_envs)

    task = "Isaacsimenvs-SimToolReal-Direct-v0"
    agent_key = "rl_games_pointnet_sapg_cfg_entry_point"

    env_cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    env_cfg.scene.num_envs = n_envs
    env_cfg.seed = int(args.seed)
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

    # Exact Phase 1 obs / 6D goal / clean physics config
    env_cfg.assets.dataset_manifest = str(target["manifest_path"])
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

    # Fast single-sample curriculum: start gentle (thr=0.0, tol=0.06), climb quickly as successes pass 2.5
    env_cfg.termination.use_grasp_score_curriculum = True
    env_cfg.termination.max_consecutive_successes = 6
    env_cfg.termination.success_steps = 12
    env_cfg.termination.success_tolerance = 0.06
    env_cfg.termination.target_success_tolerance = 0.04
    env_cfg.termination.tolerance_curriculum_interval = 320  # every ~20 epochs (h=16)
    env_cfg.termination.tolerance_curriculum_success_threshold = 2.5
    env_cfg.termination.grasp_score_threshold_start = 0.0
    env_cfg.termination.grasp_score_threshold_step = 0.05
    env_cfg.termination.grasp_score_threshold_max = float(args.thr_max)

    # Skip built-in init_grasp_scorer and attach frozen Energy scorer cleanly for ANY unseen object
    env_cfg.reward.keypoint_rew_scale = 600.0
    env_cfg.reward.grasp_score_backend = "object_centric_amp"
    env_cfg.reward.grasp_score_ref = ""
    env_cfg.reward.grasp_score_ref_dir = ""
    env_cfg.reward.grasp_score_camp_bank = ""
    env_cfg.reward.grasp_score_agnostic_pool = ""
    env_cfg.reward.grasp_score_single_ref_sampling = True
    env_cfg.reward.grasp_score_chunk = 1024
    env_cfg.reward.grasp_score_interval = 4
    env_cfg.reward.grasp_score_rew_scale = 0.0
    env_cfg.reward.grasp_score_potential_scale = 400.0
    env_cfg.reward.grasp_score_pre_lift_mult = float(args.pre_lift_mult)
    env_cfg.reward.grasp_score_bonus_min_mult = 0.40

    spec = gym.spec(task)
    mod_name, cls_name = spec.entry_point.split(":")
    env = getattr(importlib.import_module(mod_name), cls_name)(cfg=env_cfg)
    dev = env.device

    # Optional mid-air suspension mode (e.g. suspended scissors so fingers can pierce both loops unobstructed!)
    if float(args.hover_height_m) > 0.0:
        hover_h = float(args.hover_height_m)
        hover_steps = int(args.hover_hold_steps)
        # Keep lifting threshold comfortable (+5cm above hover height -> 0.65m -> 0.70m inside workspace)
        env.cfg.reward.lifting_bonus_threshold = 0.10
        env._hover_pos_w = torch.zeros(n_envs, 3, device=dev, dtype=torch.float32)
        env._hover_quat_w = torch.zeros(n_envs, 4, device=dev, dtype=torch.float32)
        env._hover_quat_w[:, 0] = 1.0
        env._hover_released = torch.zeros(n_envs, dtype=torch.bool, device=dev)

        _orig_reset_idx = env._reset_idx
        _orig_pre_physics_step = env._pre_physics_step

        def _hover_reset_idx(env_ids):
            _orig_reset_idx(env_ids)
            ids = (
                torch.arange(env.num_envs, device=dev, dtype=torch.long)
                if env_ids is None
                else torch.as_tensor(env_ids, device=dev, dtype=torch.long)
            )
            if ids.numel() == 0:
                return
            pose = torch.cat(
                [env.object.data.root_pos_w[ids], env.object.data.root_quat_w[ids]],
                dim=-1,
            ).clone()
            pose[:, 2] = pose[:, 2] + hover_h
            env.object.write_root_pose_to_sim(pose, env_ids=ids)
            env.object.write_root_velocity_to_sim(torch.zeros(ids.numel(), 6, device=dev), env_ids=ids)
            env._object_init_z[ids] = pose[:, 2] - env.scene.env_origins[ids, 2]
            env._hover_pos_w[ids] = pose[:, :3]
            env._hover_quat_w[ids] = pose[:, 3:7]
            env._hover_released[ids] = False

        def _hover_pre_physics_step(actions):
            _orig_pre_physics_step(actions)
            cur_pos = env.object.data.root_pos_w
            cur_quat = env.object.data.root_quat_w
            cur_vel = env.object.data.root_lin_vel_w
            cur_ang = env.object.data.root_ang_vel_w
            # Permanently release air-suspension as soon as object is lifted +4.5cm, latched lifted, or hold timeout
            lifted_up = (cur_pos[:, 2] - env._hover_pos_w[:, 2]) > 0.045
            env._hover_released |= lifted_up | env._lifted_object | (env.episode_length_buf >= hover_steps)
            active = ~env._hover_released
            if not active.any():
                return
            mass = env._object_mass.squeeze(-1).clamp(min=0.02)  # (N,)
            err_p = env._hover_pos_w - cur_pos  # (N, 3)
            # Unilateral upward-free Z: support from below, zero downward resistance when robot lifts upward!
            err_z = err_p[:, 2].clamp(min=0.0)
            damp_z = torch.where(cur_vel[:, 2] < 0.0, -18.0 * cur_vel[:, 2], torch.zeros_like(cur_vel[:, 2]))
            f_xy = mass.unsqueeze(-1) * (80.0 * err_p[:, :2] - 18.0 * cur_vel[:, :2])
            f_xy = f_xy.clamp(-2.5, 2.5)
            f_z_spring = (mass * (80.0 * err_z + damp_z)).clamp(0.0, 3.5)
            f_z = mass * 9.81 + f_z_spring
            f_hold = torch.stack([f_xy[:, 0], f_xy[:, 1], f_z], dim=-1)  # (N, 3)

            # Orientation stabilizer (q_err = q_tgt * conj(q_cur), shortest arc)
            qt = env._hover_quat_w
            qc = cur_quat
            we = qt[:, 0] * qc[:, 0] + qt[:, 1] * qc[:, 1] + qt[:, 2] * qc[:, 2] + qt[:, 3] * qc[:, 3]
            xe = -qt[:, 0] * qc[:, 1] + qt[:, 1] * qc[:, 0] - qt[:, 2] * qc[:, 3] + qt[:, 3] * qc[:, 2]
            ye = -qt[:, 0] * qc[:, 2] + qt[:, 1] * qc[:, 3] + qt[:, 2] * qc[:, 0] - qt[:, 3] * qc[:, 1]
            ze = -qt[:, 0] * qc[:, 3] - qt[:, 1] * qc[:, 2] + qt[:, 2] * qc[:, 1] + qt[:, 3] * qc[:, 0]
            sgn = torch.where(we < 0.0, -1.0, 1.0)
            e_rot = 2.0 * sgn.unsqueeze(-1) * torch.stack([xe, ye, ze], dim=-1)
            i_eff = (mass * 0.004).unsqueeze(-1)
            tau_hold = (i_eff * (90.0 * e_rot - 18.0 * cur_ang)).clamp(-0.15, 0.15)

            act_f = active.float().view(-1, 1, 1)
            forces = env._object_forces + f_hold.unsqueeze(1) * act_f
            torques = env._object_torques + tau_hold.unsqueeze(1) * act_f
            env.object.set_external_force_and_torque(forces=forces, torques=torques, is_global=True)

        env._reset_idx = _hover_reset_idx
        env._pre_physics_step = _hover_pre_physics_step
        print(
            f"[fast_adapt] Enabled mid-air suspension: hover_height={hover_h:.2f}m, hold_steps={hover_steps} "
            f"(upward-free, releases at +4.5cm lift or {hover_steps/60.0:.2f}s)",
            flush=True,
        )

    # Attach frozen Energy V3/V4 runner + single target ref
    repo_root = Path("/home/szc/work/newsimtoolreal/simtoolreal")
    robot_urdf = repo_root / env.cfg.assets.robot_urdf
    env._grasp_backend = "object_centric_amp"
    env._grasp_hand = URDFHand(sharpa_ha4("left", urdf_path=str(robot_urdf), points_per_link=64), device=dev)
    env._grasp_body_names = list(env.robot.body_names)

    energy_runner = OnlineCAMPRunner(args.energy_bank, device=dev, chunk=1024)
    energy_runner.push_replay = lambda *a, **kw: None
    env._camp_runner = energy_runner
    env._grasp_scorer = energy_runner

    clouds = env._asset_clouds
    pts_full = clouds["points"].to(dev, dtype=torch.float32)  # (1, 256, 3)
    nrm_full = clouds["normals"].to(dev, dtype=torch.float32)  # (1, 256, 3)
    aff_256 = target["aff_mask_256"].to(dev, dtype=torch.float32).view(1, -1)  # (1, 256)
    lax_3 = target["local_axis"].to(dev, dtype=torch.float32).view(1, 3)  # (1, 3)
    extents = clouds["extents"].to(dev, dtype=torch.float32)  # (1, 3)
    ref_61d = target["ref_61d"].to(dev, dtype=torch.float32).view(1, 61)
    ref_39d = target["ref_39d"].to(dev, dtype=torch.float32).view(1, 39)
    idx128 = torch.linspace(0, pts_full.shape[1] - 1, 128, device=dev).long()

    env._grasp_obj_pts = pts_full
    env._grasp_obj_nrm = nrm_full
    env._grasp_obj_aff = aff_256
    env._grasp_obj_local_axis = lax_3
    env._grasp_asset_cat_ids = torch.zeros(1, dtype=torch.long, device=dev)
    env._grasp_multi_mode = True
    env._grasp_agnostic_pool = False
    env._grasp_ref_aff_per_asset = aff_256.unsqueeze(0).contiguous()  # (1, 1, 256)
    env._grasp_ref_local_axis_per_asset = lax_3.unsqueeze(0).contiguous()  # (1, 1, 3)
    env._camp_pts_128 = pts_full[:, idx128].contiguous()
    env._camp_nrm_128 = nrm_full[:, idx128].contiguous()
    env._camp_extents = extents.contiguous()
    env._camp_ref_aff_128 = aff_256[:, idx128].unsqueeze(0).contiguous()  # (1, 1, 128)
    env._grasp_ref_feats = ref_39d.contiguous()
    env._grasp_ref_feats_61d = ref_61d.contiguous()
    env._grasp_ref_names = [label]
    env._grasp_env_ref_ids = torch.zeros(n_envs, dtype=torch.long, device=dev)
    env._grasp_env_ref_61d = ref_61d.expand(n_envs, -1).contiguous().clone()

    env._current_success_tolerance_per_cat = torch.tensor([0.06], dtype=torch.float32, device=dev)
    env._current_grasp_score_threshold_per_cat = torch.tensor([0.0], dtype=torch.float32, device=dev)
    env._last_curriculum_update_per_cat = [0]

    env._obs_asset_pts = None
    env._obs_asset_nrm = None
    env._obs_asset_afford = None
    env._obs_asset_s_ax = None

    def _pinned_single_ref(env_obj, env_ids_t: torch.Tensor, fixed_mode_idx=None):
        if env_ids_t.numel() == 0:
            return
        env_obj._grasp_env_ref_ids[env_ids_t] = 0
        env_obj._grasp_env_ref_61d[env_ids_t] = ref_61d

    gsu.sample_env_ref_ids = _pinned_single_ref

    # Configure PointNet-SAPG agent
    base_agent_cfg = load_cfg_from_registry(task, agent_key)
    for net_cfg in (
        base_agent_cfg["params"]["network"],
        base_agent_cfg["params"]["config"]["central_value_config"]["network"],
    ):
        net_cfg["pointnet"]["point_dim"] = 11
        net_cfg["pointnet"]["cond_dim"] = 61
        net_cfg["pointnet"]["num_queries"] = 6

    cfg_c = base_agent_cfg["params"]["config"]
    cfg_c["name"] = f"0_fast_adapt_{label}"
    cfg_c["full_experiment_name"] = cfg_c["name"]
    cfg_c["train_dir"] = str(run_dir)
    cfg_c["device"] = "cuda:0"
    cfg_c["device_name"] = "cuda:0"
    cfg_c["num_actors"] = n_envs
    cfg_c["horizon_length"] = 16
    cfg_c["seq_length"] = 16
    assert n_envs % args.num_sapg_blocks == 0, f"num_envs ({n_envs}) must be divisible by num_sapg_blocks ({args.num_sapg_blocks})"
    cfg_c["minibatch_size"] = min(6144, (n_envs * 16) // 4)
    cfg_c["mini_epochs"] = 2
    cfg_c["learning_rate"] = float(args.lr)
    cfg_c["kl_threshold"] = float(args.kl_threshold)
    cfg_c["max_epochs"] = int(args.max_epochs)
    cfg_c["save_best_after"] = 20
    cfg_c["save_frequency"] = 100
    cfg_c["per_cat_advantage_norm"] = False
    cfg_c["expl_coef_block_size"] = n_envs // int(args.num_sapg_blocks)
    cfg_c["central_value_config"]["minibatch_size"] = cfg_c["minibatch_size"]
    cfg_c["central_value_config"]["learning_rate"] = float(args.critic_lr)
    cfg_c["central_value_config"]["kl_threshold"] = 0.016

    clip_obs = float(base_agent_cfg["params"]["env"].get("clip_observations", math.inf))
    clip_actions = float(base_agent_cfg["params"]["env"].get("clip_actions", math.inf))
    wrapped = register_rlgames_env(env, rl_device="cuda:0", clip_obs=clip_obs, clip_actions=clip_actions)

    def eval_checkpoint(ckpt_path: str, tag: str, tol_m: float = 0.04, score_thr: float = 0.0, save_viewers: bool = True) -> dict[str, Any]:
        """Deterministic evaluation on `n_eval` trials with strict `tol_m` + offline V3 score tracking."""
        # Pin eval tolerances/thresholds temporarily
        old_tol = env._current_success_tolerance_per_cat.clone()
        old_thr = env._current_grasp_score_threshold_per_cat.clone()
        old_iv = env.cfg.termination.tolerance_curriculum_interval
        env.cfg.termination.tolerance_curriculum_interval = 99999999
        env._current_success_tolerance_per_cat.fill_(tol_m)
        env._current_grasp_score_threshold_per_cat.fill_(score_thr)

        eval_cfg = copy.deepcopy(base_agent_cfg)
        eval_cfg["params"]["config"]["expl_coef_block_size"] = n_envs
        r_eval = Runner()
        r_eval.load(eval_cfg)
        r_eval.reset()
        player = r_eval.create_player()
        player.restore(ckpt_path)
        player.has_batch_dimension = True
        player.batch_size = n_envs
        player.reset()

        torch.manual_seed(args.seed + 777)
        np.random.seed(args.seed + 777)
        obs = player.env_reset(wrapped)

        finished = np.zeros(n_eval, dtype=bool)
        ever_lifted = np.zeros(n_eval, dtype=bool)
        ep_succ = np.zeros(n_eval, dtype=np.int64)
        ep_done6 = np.zeros(n_eval, dtype=bool)
        ep_fall = np.zeros(n_eval, dtype=bool)
        n_samp = np.zeros(n_eval, dtype=np.int64)
        sum_v3 = np.zeros(n_eval, dtype=np.float64)
        peak_v3 = np.zeros(n_eval, dtype=np.float64)
        sum_pur = np.zeros(n_eval, dtype=np.float64)
        sum_phys = np.zeros(n_eval, dtype=np.float64)
        prev_succ = np.zeros(n_eval, dtype=np.int64)
        hit_scores: list[list[float]] = [[] for _ in range(n_eval)]
        loop_boxes = target.get("loop_boxes", None)
        ever_l0 = np.zeros(n_eval, dtype=bool)
        ever_l1 = np.zeros(n_eval, dtype=bool)
        ever_both = np.zeros(n_eval, dtype=bool)
        sum_any_l = np.zeros(n_eval, dtype=np.int64)
        sum_both_l = np.zeros(n_eval, dtype=np.int64)

        viewer_eids = [0, 1, 2, 3] if save_viewers else []
        vframes: dict[int, list[dict[str, Any]]] = {eid: [] for eid in viewer_eids}

        for step_i in range(args.eval_max_steps):
            if save_viewers and step_i < args.viewer_steps:
                for eid in viewer_eids:
                    if not finished[eid]:
                        vframes[eid].append(capture_pose_viewer_frame(env, eid))

            with torch.no_grad():
                action = player.get_action(obs, is_deterministic=True)
            obs, rew, dones, infos = player.env_step(wrapped, action)
            if player.is_rnn and player.states is not None:
                done_idx = dones.nonzero(as_tuple=False).squeeze(-1)
                if done_idx.numel() > 0:
                    for s in player.states:
                        s[:, done_idx, :] = 0.0

            dones_np = dones[:n_eval].detach().cpu().numpy().astype(bool)
            succ_live = env._successes[:n_eval].detach().cpu().numpy()
            prev_ep_succ = env._prev_episode_successes[:n_eval].detach().cpu().numpy()
            latest_s = env._latest_grasp_score[:n_eval].detach().cpu().numpy()

            jd = (~finished) & dones_np
            if jd.any():
                term_r = env._termination_reasons
                dm = term_r["max_successes"][:n_eval].detach().cpu().numpy()
                df = term_r["fall"][:n_eval].detach().cpu().numpy()
                for ei in np.flatnonzero(jd):
                    finished[ei] = True
                    sf = int(prev_ep_succ[ei])
                    ep_succ[ei] = sf
                    ep_done6[ei] = bool(dm[ei])
                    ep_fall[ei] = bool(df[ei])
                    if sf > prev_succ[ei]:
                        for _ in range(sf - prev_succ[ei]):
                            hit_scores[ei].append(float(latest_s[ei]))
                        prev_succ[ei] = sf

            sr = ~finished
            for ei in np.flatnonzero(sr):
                if succ_live[ei] > prev_succ[ei]:
                    for _ in range(int(succ_live[ei] - prev_succ[ei])):
                        hit_scores[ei].append(float(latest_s[ei]))
                    prev_succ[ei] = int(succ_live[ei])

            lifted_np = env._lifted_object[:n_eval].detach().cpu().numpy().astype(bool)
            ever_lifted[sr & lifted_np] = True

            if step_i % 4 == 0:
                em = sr & lifted_np
                if em.any():
                    sub_np = np.flatnonzero(em)
                    sub_t = torch.as_tensor(sub_np, device=dev, dtype=torch.long)
                    Ro = _quat_to_mat(env.object.data.root_quat_w[sub_t])
                    po = env.object.data.root_pos_w[sub_t]
                    hst = _build_hand_state(env, sub_t)
                    with torch.no_grad():
                        r = energy_runner.score_batch(
                            hand=hst, sign=env._grasp_hand.palm_normal_sign,
                            obj_canon_pts=env._camp_pts_128[0:1].expand(len(sub_t), -1, -1),
                            obj_canon_nrm=env._camp_nrm_128[0:1].expand(len(sub_t), -1, -1),
                            aff_mask=env._camp_ref_aff_128[0, 0:1].expand(len(sub_t), -1),
                            obj_extents=env._camp_extents[0:1].expand(len(sub_t), -1),
                            mode_ids=torch.zeros(len(sub_t), dtype=torch.long, device=dev),
                            obj_rot_w=Ro, obj_pos_w=po, record_replay=False,
                            ref_geom_61d=ref_61d.expand(len(sub_t), -1),
                        )
                    st = r["total"].detach().cpu().numpy()
                    pu = r["f4p"].detach().cpu().numpy()
                    ph = r["f1"].detach().cpu().numpy()
                    n_samp[sub_np] += 1
                    sum_v3[sub_np] += st
                    peak_v3[sub_np] = np.maximum(peak_v3[sub_np], st)
                    sum_pur[sub_np] += pu
                    sum_phys[sub_np] += ph

                    # Optional pure-diagnostic TRUE z=0 hole-plane bone-piercing check (zero effect on training/reward!)
                    if loop_boxes and hasattr(hst, "fingers") and isinstance(hst.fingers, dict):
                        f_obj = {}
                        for fn, fpts_w in hst.fingers.items():
                            # fpts_w: (B, K, 3) -> consecutive joint/tip origins in object canonical frame
                            f_obj[fn] = torch.einsum("bij,bki->bkj", Ro, fpts_w - po.unsqueeze(1))
                        in_box_flags = []
                        for bi, lb in enumerate(loop_boxes):
                            x0, x1 = lb["x"]; y0, y1 = lb["y"]
                            cand_fns = ["thumb"] if "thumb" in lb.get("name", "") else [k for k in f_obj if k != "thumb"]
                            hit_b = torch.zeros(len(sub_t), dtype=torch.bool, device=dev)
                            for fn in cand_fns:
                                if fn not in f_obj:
                                    continue
                                fp = f_obj[fn]  # (B, K, 3)
                                p0 = fp[:, :-1, :]  # (B, K-1, 3)
                                p1 = fp[:, 1:, :]
                                z0_s = p0[..., 2]
                                z1_s = p1[..., 2]
                                cross = ((z0_s <= 0.0) & (z1_s >= 0.0)) | ((z1_s <= 0.0) & (z0_s >= 0.0))
                                dz = z1_s - z0_s
                                safe_dz = torch.where(dz.abs() > 1e-7, dz, torch.ones_like(dz))
                                t_int = (-z0_s / safe_dz).clamp(0.0, 1.0)
                                px = p0[..., 0] + t_int * (p1[..., 0] - p0[..., 0])
                                py = p0[..., 1] + t_int * (p1[..., 1] - p0[..., 1])
                                in_hole = cross & (px >= x0) & (px <= x1) & (py >= y0) & (py <= y1)
                                hit_b |= in_hole.any(dim=-1)
                            in_box_flags.append(hit_b.detach().cpu().numpy())
                        if len(in_box_flags) >= 2:
                            b0, b1 = in_box_flags[0], in_box_flags[1]
                            ever_l0[sub_np] |= b0
                            ever_l1[sub_np] |= b1
                            ever_both[sub_np] |= (b0 & b1)
                            sum_any_l[sub_np] += (b0 | b1).astype(np.int64)
                            sum_both_l[sub_np] += (b0 & b1).astype(np.int64)

            if finished.all():
                break

        for ei in np.flatnonzero(~finished):
            ep_succ[ei] = int(env._successes[ei].item())

        saved_v: list[str] = []
        if save_viewers:
            for eid, frames in vframes.items():
                if not frames:
                    continue
                obj_txt, obj_path = object_urdf_for_env(env, eid)
                tbl_txt, tbl_path = table_urdf_for_env(env, eid)
                hole_txt, hole_path = hole_urdf_for_env(env, eid)
                html_str = build_pose_viewer_html(
                    frames=frames, object_urdf_text=obj_txt, table_urdf_text=tbl_txt,
                    hole_urdf_text=hole_txt, object_urdf_path=obj_path, table_urdf_path=tbl_path,
                    hole_urdf_path=hole_path, url_check="skip",
                )
                step_num = 1 if "BEFORE" in tag else (2 if "MID" in tag else 3)
                fname = f"step_{step_num:02d}_{tag}_trial{eid}_succ{int(ep_succ[eid])}_v4_{float(peak_v3[eid]):.2f}.html"
                out_p = viewer_dir / fname
                out_p.write_text(html_str, encoding="utf-8")
                saved_v.append(str(out_p))

        # Restore curriculum state
        env._current_success_tolerance_per_cat.copy_(old_tol)
        env._current_grasp_score_threshold_per_cat.copy_(old_thr)
        env.cfg.termination.tolerance_curriculum_interval = old_iv

        lm = n_samp > 0
        mean_v3_ep = np.where(lm, sum_v3 / np.maximum(n_samp, 1), np.nan)
        mean_pur_ep = np.where(lm, sum_pur / np.maximum(n_samp, 1), np.nan)
        loop_stats = None
        loop_str = ""
        if loop_boxes:
            any_frac = np.where(lm, sum_any_l / np.maximum(n_samp, 1), 0.0)
            both_frac = np.where(lm, sum_both_l / np.maximum(n_samp, 1), 0.0)
            loop_stats = {
                "thumb_loop_ever_rate": float(ever_l0.mean()),
                "finger_loop_ever_rate": float(ever_l1.mean()),
                "any_loop_ever_rate": float((ever_l0 | ever_l1).mean()),
                "both_loops_ever_rate": float(ever_both.mean()),
                "any_loop_lifted_step_frac": float(any_frac[lm].mean()) if lm.any() else 0.0,
                "both_loops_lifted_step_frac": float(both_frac[lm].mean()) if lm.any() else 0.0,
            }
            loop_str = (
                f" | LOOP(th={loop_stats['thumb_loop_ever_rate']*100:.0f}% "
                f"fg={loop_stats['finger_loop_ever_rate']*100:.0f}% "
                f"any={loop_stats['any_loop_ever_rate']*100:.0f}% "
                f"both={loop_stats['both_loops_ever_rate']*100:.0f}% "
                f"step_any={loop_stats['any_loop_lifted_step_frac']*100:.0f}%)"
            )
        res = {
            "tag": tag,
            "tol_m": tol_m,
            "score_thr_gate": score_thr,
            "n_trials": n_eval,
            "lift_rate": float(ever_lifted.mean()),
            "mean_successes": float(ep_succ.mean()),
            "done6_rate": float(ep_done6.mean()),
            "fall_rate": float(ep_fall.mean()),
            "mean_succ_at_v3_040": float(np.mean([sum(1 for sc in h if sc >= 0.40) for h in hit_scores])),
            "mean_succ_at_v3_050": float(np.mean([sum(1 for sc in h if sc >= 0.50) for h in hit_scores])),
            "mean_succ_at_v3_065": float(np.mean([sum(1 for sc in h if sc >= 0.65) for h in hit_scores])),
            "peak_v3_mean": float(peak_v3[lm].mean()) if lm.any() else 0.0,
            "lifted_v3_mean": float(mean_v3_ep[lm].mean()) if lm.any() else 0.0,
            "pct_peak_ge_050": float((peak_v3 >= 0.50).mean()),
            "pct_peak_ge_065": float((peak_v3 >= 0.65).mean()),
            "aff_purity": float(mean_pur_ep[lm].mean()) if lm.any() else 0.0,
            "loop_stats": loop_stats,
            "saved_viewers": saved_v,
        }
        print(
            f"[eval:{tag}] thr={score_thr:.2f} tol={tol_m:.2f} | lift={res['lift_rate']*100:.1f}% "
            f"succ={res['mean_successes']:.2f}/6 done6={res['done6_rate']*100:.1f}% fall={res['fall_rate']*100:.1f}% | "
            f"pkV4={res['peak_v3_mean']:.3f} meanV4={res['lifted_v3_mean']:.3f} "
            f"(pk>=0.50:{res['pct_peak_ge_050']*100:.1f}% >=0.65:{res['pct_peak_ge_065']*100:.1f}%) "
            f"pur={res['aff_purity']:.3f}{loop_str}",
            flush=True,
        )
        return res

    # =========================================================================
    # 1. BEFORE Adaptation (0 min) — pure 6D (thr=0.0) & strict (thr=0.65)
    # =========================================================================
    print(f"\n[fast_adapt] === BEFORE Adaptation (0.0 min) on {label} ===", flush=True)
    before_free = eval_checkpoint(args.checkpoint, tag="BEFORE_6D", tol_m=0.04, score_thr=0.0, save_viewers=True)
    before_strict = eval_checkpoint(args.checkpoint, tag="BEFORE_STRICT65", tol_m=0.04, score_thr=0.65, save_viewers=False)

    # =========================================================================
    # 2. Fast Single-Sample PPO Adaptation (wall-clock budget args.max_minutes)
    # =========================================================================
    train_log: list[dict[str, Any]] = []
    t_adapt_start = time.perf_counter()
    snap_mins = [float(x) for x in str(args.snapshot_minutes).split(",") if x.strip() and float(x) < float(args.max_minutes)]
    snap_ckpts = {m: str(run_dir / f"adapted_{int(round(m))}min") for m in snap_mins}
    snap_saved = {m: False for m in snap_mins}
    ckpt_final_base = str(run_dir / "adapted_final")
    saved_final = {"done": False}

    class FastAdaptObserver(AlgoObserver):
        def __init__(self):
            super().__init__()
            self.algo = None

        def after_init(self, algo):
            self.algo = algo

        def after_print_stats(self, frame, epoch_num, total_time):
            elapsed_s = time.perf_counter() - t_adapt_start
            thr_v = float(env._current_grasp_score_threshold_per_cat[0].item())
            tol_v = float(env._current_success_tolerance_per_cat[0].item())
            succ_m = float(env._prev_episode_successes.float().mean().item())
            lift_m = float(env._lifted_object.float().mean().item())
            v3_m = float(env._latest_grasp_score[env._lifted_object].mean().item()) if env._lifted_object.any() else 0.0
            if epoch_num % 20 == 0 or elapsed_s >= args.max_minutes * 60.0:
                cur_lr = float(getattr(self.algo, "last_lr", 0.0))
                row = {
                    "epoch": int(epoch_num),
                    "frame": int(frame),
                    "elapsed_s": round(elapsed_s, 1),
                    "thr": round(thr_v, 3),
                    "tol": round(tol_v, 4),
                    "prev_ep_succ": round(succ_m, 3),
                    "live_lift": round(lift_m, 3),
                    "live_v3": round(v3_m, 3),
                    "lr": cur_lr,
                }
                train_log.append(row)
                print(
                    f"[adapt +{elapsed_s/60.0:5.2f}m | ep={epoch_num:4d} | fr={frame/1e6:5.2f}M] "
                    f"succ={succ_m:.2f}/6 lift={lift_m*100:5.1f}% liveScore={v3_m:.3f} thr={thr_v:.2f} tol={tol_v:.3f} lr={cur_lr:.1e}",
                    flush=True,
                )
            for m in snap_mins:
                if (not snap_saved[m]) and elapsed_s >= m * 60.0:
                    snap_saved[m] = True
                    self.algo.save(snap_ckpts[m])
                    print(f"[fast_adapt] Saved {m:.1f}-min snapshot -> {snap_ckpts[m]}.pth (ep={epoch_num})", flush=True)
            if elapsed_s >= args.max_minutes * 60.0 or epoch_num >= args.max_epochs:
                if not saved_final["done"]:
                    saved_final["done"] = True
                    self.algo.save(ckpt_final_base)
                    print(f"[fast_adapt] Reached budget ({elapsed_s/60.0:.2f}m, ep={epoch_num}); saved -> {ckpt_final_base}.pth", flush=True)
                self.algo.max_epochs = epoch_num

    print(
        f"\n[fast_adapt] === Starting Fast PPO Adaptation ({args.max_minutes:.1f} min budget, "
        f"n={n_envs}, lr={args.lr}, critic_warmup={args.critic_warmup_epochs}ep, "
        f"sigma=[{args.sigma_min:.2f}..{args.sigma_max:.2f}]) ===",
        flush=True,
    )
    # Reset curriculum cleanly to gentle start before training
    env._frame_counter = 0
    env._last_curriculum_update_per_cat = [0]
    env._current_grasp_score_threshold_per_cat.fill_(0.0)
    env._current_success_tolerance_per_cat.fill_(0.06)

    from rl_games.torch_runner import _restore

    train_cfg = copy.deepcopy(base_agent_cfg)
    runner = Runner(MultiObserver([EnvStatsAlgoObserver(), FastAdaptObserver()]))
    runner.load(train_cfg)
    runner.reset()

    agent = runner.algo_factory.create(runner.algo_name, base_name="run", params=runner.params)
    _restore(
        agent,
        {
            "checkpoint": args.checkpoint,
            "checkpoint_load_mode": "weights",
        },
    )

    # 1) Optional sigma override / scaling; default keeps native pretrained SAPG sigma (matched to exp_avg_sq & KL!)
    with torch.no_grad():
        sig_param = agent.model.a2c_network.sigma
        n_blk = sig_param.shape[0]
        if args.sigma_min > 0.0 and args.sigma_max > 0.0:
            tiers = torch.linspace(float(args.sigma_max), float(args.sigma_min), n_blk, device=sig_param.device)
            sig_param.copy_(torch.log(tiers).unsqueeze(1).expand_as(sig_param))
        elif abs(float(args.sigma_scale) - 1.0) > 1e-4:
            sig_param.add_(math.log(float(args.sigma_scale)))
        print(
            f"[fast_adapt] Active initial sigma_exp = {sig_param.exp().mean(dim=1).cpu().numpy().round(3)}",
            flush=True,
        )

    # 1b) Restore preconditioned Adam exp_avg_sq (zeroed exp_avg) from base checkpoint to eliminate Epoch-1 KL shock!
    if args.warm_adam_v:
        raw_ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        raw_w = raw_ckpt[0] if 0 in raw_ckpt else raw_ckpt
        if "optimizer" in raw_w:
            opt_sd = copy.deepcopy(raw_w["optimizer"])
            for st in opt_sd.get("state", {}).values():
                if "exp_avg" in st:
                    st["exp_avg"] = torch.zeros_like(st["exp_avg"])
            for pg in opt_sd.get("param_groups", []):
                pg["lr"] = float(args.lr)
            agent.optimizer.load_state_dict(opt_sd)
            agent.last_lr = float(args.lr)
            print(f"[fast_adapt] Restored preconditioned Adam exp_avg_sq (zeroed exp_avg) with lr={args.lr}", flush=True)

    # 2) Critic warm-up for first `critic_warmup_epochs` epochs (protect pretrained actor while critic adapts!)
    warmup_ep = int(args.critic_warmup_epochs)
    if warmup_ep > 0:
        orig_train_epoch = agent.train_epoch
        orig_opt_step = agent.optimizer.step

        def _noop_step(*a, **kw):
            return None

        def _warmup_train_epoch():
            cur_ep = int(agent.epoch_num)
            if cur_ep < warmup_ep:
                agent.optimizer.step = _noop_step
                agent.last_lr = 0.0
                for pg in agent.optimizer.param_groups:
                    pg["lr"] = 0.0
            elif cur_ep == warmup_ep:
                agent.optimizer.step = orig_opt_step
                agent.optimizer.state.clear()
                agent.last_lr = float(args.lr)
                for pg in agent.optimizer.param_groups:
                    pg["lr"] = float(args.lr)
                print(f"[fast_adapt] Critic warmup done at ep={cur_ep}; unfroze actor lr={args.lr}", flush=True)
            return orig_train_epoch()

        agent.train_epoch = _warmup_train_epoch

    agent.train()
    adapt_elapsed_s = time.perf_counter() - t_adapt_start

    exp_dir = run_dir / cfg_c["name"]
    cand_ckpts = [
        Path(ckpt_final_base + ".pth"),
        exp_dir / "best" / "model.pth",
        exp_dir / "last" / "model.pth",
        exp_dir / "nn" / f"{cfg_c['name']}.pth",
    ]
    adapted_ckpt = next((str(p) for p in cand_ckpts if p.is_file()), None)
    assert adapted_ckpt is not None, f"Could not find adapted checkpoint under {run_dir}"
    print(f"\n[fast_adapt] Adaptation finished in {adapt_elapsed_s/60.0:.2f} min -> {adapted_ckpt}", flush=True)

    # =========================================================================
    # 3. AFTER Adaptation (Intermediate Snapshots + Final) — exact same deterministic evals + 3D Viewers
    # =========================================================================
    mid_evals: dict[str, Any] = {}
    for idx_m, m in enumerate(snap_mins):
        ck_p = snap_ckpts[m] + ".pth"
        if Path(ck_p).is_file():
            m_lbl = f"{int(round(m))}m"
            print(f"\n[fast_adapt] === MID Adaptation (~{m:.1f} min) on {label} ===", flush=True)
            save_v_mid = (idx_m == len(snap_mins) - 1 and len(snap_mins) >= 2)
            mid_evals[f"{m_lbl}_6d"] = eval_checkpoint(ck_p, tag=f"MID{m_lbl}_6D", tol_m=0.04, score_thr=0.0, save_viewers=save_v_mid)
            mid_evals[f"{m_lbl}_strict65"] = eval_checkpoint(ck_p, tag=f"MID{m_lbl}_STRICT65", tol_m=0.04, score_thr=0.65, save_viewers=False)

    print(f"\n[fast_adapt] === AFTER Adaptation ({adapt_elapsed_s/60.0:.2f} min) on {label} ===", flush=True)
    after_free = eval_checkpoint(adapted_ckpt, tag="AFTER_6D", tol_m=0.04, score_thr=0.0, save_viewers=True)
    after_strict = eval_checkpoint(adapted_ckpt, tag="AFTER_STRICT65", tol_m=0.04, score_thr=0.65, save_viewers=False)

    out_json = Path(args.report_dir) / f"fast_adapt_{label}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "label": label,
        "target_pt": args.target_pt,
        "base_checkpoint": args.checkpoint,
        "adapted_checkpoint": adapted_ckpt,
        "energy_bank": args.energy_bank,
        "num_envs": n_envs,
        "lr": args.lr,
        "thr_max": args.thr_max,
        "adapt_elapsed_s": round(adapt_elapsed_s, 1),
        "before_6d": before_free,
        "before_strict65": before_strict,
        "mid_evals": mid_evals,
        "after_6d": after_free,
        "after_strict65": after_strict,
        "train_log": train_log,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[fast_adapt] Saved full report -> {out_json} (total {time.perf_counter() - t0:.1f}s)", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
