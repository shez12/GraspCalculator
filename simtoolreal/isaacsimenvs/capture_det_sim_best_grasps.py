#!/usr/bin/env python3
"""Step 1 (Isaac Sim env): Deterministic rollout of all 30 Stage 2/3 objects
(4 trials x 580 steps, clean env, success_tolerance=0.04m, gate=0.60), capturing
close-up RTX RGB screenshots of the highest-scoring grasp per object with GoalViz hidden.

Run with `simtoolreal_isaacsim`:
    OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$PWD:/home/szc/work/graspcalculator" \
      /home/szc/.conda/envs/simtoolreal_isaacsim/bin/python -u \
      isaacsimenvs/capture_det_sim_best_grasps.py
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="/home/szc/work/newsimtoolreal/simtoolreal/outputs/2026-12-01/17-25-10/0_simtoolreal_pointnet_sapg/last/model.pth",
    )
    parser.add_argument(
        "--manifest",
        default="/home/szc/data/simtoolreal_oakink_assets/manifest_10cat_30obj.json",
    )
    parser.add_argument(
        "--ref_dir",
        default="/home/szc/work/graspcalculator/refs_by_cat",
    )
    parser.add_argument(
        "--camp_bank",
        default="/home/szc/work/graspcalculator/refs_camp_by_cat/camp_expert_bank.pt",
    )
    parser.add_argument(
        "--out_dir",
        default="/home/szc/work/graspcalculator/reports/stage3_all30_sim_best_grasps",
    )
    parser.add_argument("--trials_per_obj", type=int, default=4)
    parser.add_argument("--steps", type=int, default=580)
    parser.add_argument("--force_ref_mode_idx", type=int, default=0)
    args = parser.parse_args()

    src_manifest = json.loads(Path(args.manifest).read_text())
    n_objs = len(src_manifest["assets"])
    n_trials = int(args.trials_per_obj)
    n_envs = n_objs * n_trials

    from isaaclab.app import AppLauncher

    lp = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(lp)
    la, _ = lp.parse_known_args([])
    la.headless = True
    la.enable_cameras = True
    app = AppLauncher(la).app

    import gymnasium as gym
    import imageio.v2 as imageio
    import numpy as np
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import Camera, CameraCfg
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.utils.rlgames_utils import register_rlgames_env
    from isaacsimenvs.tasks.simtoolreal.utils.grasp_score_utils import score_grasps
    from rl_games.torch_runner import Runner

    task = "Isaacsimenvs-SimToolReal-Direct-v0"
    agent_key = "rl_games_pointnet_sapg_cfg_entry_point"

    env_cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    env_cfg.scene.num_envs = n_envs
    # Wide spacing so neighboring robots/tables never enter close-up shots
    env_cfg.scene.env_spacing = 4.0
    px = env_cfg.sim.physx
    for attr, val in (
        ("gpu_max_rigid_contact_count", 2**19),
        ("gpu_max_rigid_patch_count", 2**17),
        ("gpu_found_lost_pairs_capacity", 2**18),
        ("gpu_found_lost_aggregate_pairs_capacity", 2**18),
        ("gpu_total_aggregate_pairs_capacity", 2**18),
        ("gpu_heap_capacity", 2**24),
        ("gpu_temp_buffer_capacity", 2**23),
        ("gpu_collision_stack_size", 2**24),
    ):
        if hasattr(px, attr):
            setattr(px, attr, val)

    raw_ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    ckpt_inner = raw_ckpt[0] if (isinstance(raw_ckpt, dict) and 0 in raw_ckpt) else raw_ckpt
    is_camp_ckpt = isinstance(ckpt_inner, dict) and "camp_disc_state_dict" in ckpt_inner
    model_sd = ckpt_inner.get("model", {}) if isinstance(ckpt_inner, dict) else {}
    has_cond_pn = any("pointnet.cond_net." in k for k in model_sd.keys())

    env_cfg.assets.dataset_manifest = args.manifest
    env_cfg.reset.human_like_goals = True
    env_cfg.reset.human_like_scale_range = (1.0, 1.0)
    env_cfg.obs.use_pointcloud_obs = True
    env_cfg.obs.use_grasp_ref_feat = True
    if is_camp_ckpt:
        env_cfg.reward.grasp_score_backend = "object_centric_amp"
        env_cfg.reward.grasp_score_camp_bank = args.camp_bank
        env_cfg.reward.grasp_score_interval = 4
        env_cfg.reward.grasp_score_rew_scale = 6.0
        env_cfg.reward.grasp_score_pre_lift_mult = 0.0
    else:
        env_cfg.reward.grasp_score_backend = "invariant_v2"
        env_cfg.reward.grasp_score_ref_dir = args.ref_dir
        env_cfg.reward.grasp_score_interval = 50
        env_cfg.reward.grasp_score_rew_scale = 100.0
    env_cfg.termination.use_grasp_score_curriculum = True
    env_cfg.termination.success_tolerance = 0.04
    env_cfg.termination.target_success_tolerance = 0.04
    env_cfg.termination.grasp_score_threshold_start = 0.60
    env_cfg.termination.grasp_score_threshold_max = 0.60

    dr = env_cfg.domain_randomization
    dr.use_object_state_delay_noise = False
    dr.object_state_xyz_noise_std = 0.0
    dr.object_state_rotation_noise_degrees = 0.0
    dr.object_scale_noise_multiplier_range = (1.0, 1.0)
    dr.joint_velocity_obs_noise_std = 0.0
    dr.force_scale = 0.0
    dr.torque_scale = 0.0
    dr.force_prob_range = (0.0, 0.0)
    dr.torque_prob_range = (0.0, 0.0)

    spec = gym.spec(task)
    mod_name, cls_name = spec.entry_point.split(":")
    env = getattr(importlib.import_module(mod_name), cls_name)(cfg=env_cfg)
    if getattr(env, "_grasp_multi_mode", False) and args.force_ref_mode_idx >= 0:
        env._force_multi_ref_mode_idx = int(args.force_ref_mode_idx)

    camera_cfg = CameraCfg(
        prim_path="/World/BestGraspCamera",
        update_period=0,
        height=720,
        width=960,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=28.0,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.05, 50.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(0.0, 0.0, 10.0),
            rot=(1.0, 0.0, 0.0, 0.0),
            convention="opengl",
        ),
    )
    camera = Camera(cfg=camera_cfg)
    env.sim.reset()
    env.sim.step()
    camera.update(0.0)

    if getattr(env, "_camp_runner", None) is not None and is_camp_ckpt:
        try:
            env._camp_runner.disc.load_state_dict(ckpt_inner["camp_disc_state_dict"])
            env._camp_runner.disc.eval()
        except RuntimeError as e:
            print(f"[capture] WARNING: camp_disc_state_dict mismatch ({e}); keeping bank's prewarmed disc.")
    if has_cond_pn:
        agent_cfg["params"]["network"]["pointnet"]["cond_dim"] = 39
        if "central_value_config" in agent_cfg["params"]["config"]:
            agent_cfg["params"]["config"]["central_value_config"]["network"]["pointnet"]["cond_dim"] = 39
    clip_obs = float(agent_cfg["params"]["env"].get("clip_observations", math.inf))
    clip_actions = float(agent_cfg["params"]["env"].get("clip_actions", math.inf))
    wrapped = register_rlgames_env(env, rl_device="cuda:0", clip_obs=clip_obs, clip_actions=clip_actions)
    agent_cfg["params"]["config"]["device"] = "cuda:0"
    agent_cfg["params"]["config"]["device_name"] = "cuda:0"
    if "expl_coef_block_size" in agent_cfg["params"]["config"]:
        agent_cfg["params"]["config"]["expl_coef_block_size"] = n_envs

    runner = Runner()
    runner.load(agent_cfg)
    runner.reset()
    player = runner.create_player()
    player.restore(args.checkpoint)
    player.has_batch_dimension = True
    player.batch_size = n_envs
    player.reset()

    obs = player.env_reset(wrapped)
    env._current_grasp_score_threshold = 0.60
    if getattr(env, "_current_grasp_score_threshold_per_cat", None) is not None:
        env._current_grasp_score_threshold_per_cat.fill_(0.60)
    if getattr(env, "_current_success_tolerance_per_cat", None) is not None:
        env._current_success_tolerance_per_cat.fill_(0.04)

    aidx = env._object_asset_index_per_env.cpu().numpy()
    assets = env._asset_manifest_assets

    def snap_env(ei: int) -> np.ndarray:
        # Temporarily move green GoalViz underground (z=-10.0) so target mesh is hidden
        ei_t = torch.tensor([ei], device=env.device, dtype=torch.long)
        orig_goal = env.goal_viz.data.root_pose_w[ei : ei + 1].clone()
        hidden_goal = orig_goal.clone()
        hidden_goal[:, 2] = -10.0
        env.goal_viz.write_root_pose_to_sim(hidden_goal, env_ids=ei_t)

        obj_pos = env.object.data.root_pos_w[ei]
        eye = obj_pos + torch.tensor([0.38, -0.36, 0.26], device=env.device)
        camera.set_world_poses_from_view(eye.unsqueeze(0), obj_pos.unsqueeze(0))
        env.sim.render()
        env.sim.render()
        camera.update(0.0)
        rgb = camera.data.output["rgb"][0].cpu().numpy()[:, :, :3].copy()

        env.goal_viz.write_root_pose_to_sim(orig_goal, env_ids=ei_t)
        return rgb

    n_steps = int(args.steps)
    lifted_steps = np.zeros(n_envs, dtype=np.int64)
    pos_near_steps = np.zeros(n_envs, dtype=np.int64)
    gated_steps = np.zeros(n_envs, dtype=np.int64)
    s_sum_by_obj = np.zeros(n_objs, dtype=np.float64)
    s_cnt_by_obj = np.zeros(n_objs, dtype=np.int64)

    best_snaps: dict[int, dict] = {}
    print(f"[det_eval] Running {n_objs} objects x {n_trials} trials = {n_envs} envs for {n_steps} steps...", flush=True)

    for step_i in range(n_steps):
        action = player.get_action(obs, is_deterministic=True)
        obs, rew, dones, infos = player.env_step(wrapped, action)

        if player.is_rnn and player.states is not None:
            done_idx = dones.nonzero(as_tuple=False).squeeze(-1)
            if done_idx.numel() > 0:
                for s in player.states:
                    s[:, done_idx, :] = 0.0

        lifted = env._lifted_object.cpu().numpy()
        pnear = env._pos_near_goal.cpu().numpy()
        lifted_steps += lifted.astype(np.int64)
        pos_near_steps += pnear.astype(np.int64)

        score_mask = pnear | (lifted & (step_i % 10 == 0)) | (step_i == 200)
        if not score_mask.any():
            continue

        eids = np.nonzero(score_mask)[0]
        sc_t = score_grasps(env, torch.as_tensor(eids, device=env.device, dtype=torch.long))
        sc = {k: v.cpu().numpy() for k, v in sc_t.items()}

        # Track best candidate per object on this step before rendering camera
        best_cand_this_step: dict[int, tuple[int, int, float]] = {}
        for j, ei in enumerate(eids):
            oi = int(aidx[ei])
            s_val = float(sc["total"][j])
            if lifted[ei]:
                s_sum_by_obj[oi] += s_val
                s_cnt_by_obj[oi] += 1
            if pnear[ei] and s_val >= 0.60:
                gated_steps[ei] += 1
            prev = best_snaps.get(oi)
            is_better = (
                prev is None
                or (bool(lifted[ei]) and not prev["lifted"])
                or (bool(lifted[ei]) == prev["lifted"] and s_val > prev["S"] + 0.015)
            )
            if is_better:
                cur_c = best_cand_this_step.get(oi)
                if cur_c is None or (bool(lifted[ei]) and not lifted[cur_c[1]]) or s_val > cur_c[2]:
                    best_cand_this_step[oi] = (j, int(ei), s_val)

        for oi, (j, ei, s_val) in best_cand_this_step.items():
            rgb = snap_env(ei)
            ref_name_str = (
                env._grasp_ref_names[int(env._grasp_env_ref_ids[ei].item())]
                if getattr(env, "_grasp_multi_mode", False) and getattr(env, "_grasp_ref_names", None)
                else assets[oi]["category"]
            )
            best_snaps[oi] = {
                "category": assets[oi]["category"],
                "ref_name": ref_name_str,
                "obj_id": assets[oi]["obj_id"],
                "name": assets[oi]["name"],
                "S": s_val,
                "F_pose": float(sc["f1"][j]),
                "F_aff": float(sc["f4p"][j]),
                "F_dist": float(sc["f4d"][j]),
                "F_loc": float(sc["f_loc"][j]),
                "lifted": bool(lifted[ei]),
                "pos_near": bool(pnear[ei]),
                "step": int(step_i),
                "rgb": rgb,
            }
            print(
                f"[snap] step={step_i:3d} {assets[oi]['category']:15s} ({assets[oi]['obj_id']:8s}) "
                f"lift={int(lifted[ei])} S={s_val:.3f} (F_pose={sc['f1'][j]:.2f} F_aff={sc['f4p'][j]:.2f} "
                f"F_dist={sc['f4d'][j]:.2f} F_loc={sc['f_loc'][j]:.2f})",
                flush=True,
            )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    print("\n=== Deterministic Rollout Summary (4 trials x 580 steps, tol=0.04m, tau=0.60) ===", flush=True)
    print(
        f"{'Category':<16} {'ObjID':<8} {'Lift':>5} {'PosNear%':>9} {'Gate>=0.60':>10} {'Mean S':>7} {'Max S':>7}  {'F_pose / F_aff / F_dist / F_loc'}",
        flush=True,
    )
    for oi in range(n_objs):
        mask = aidx == oi
        lift_trials = int((lifted_steps[mask] > 0).sum())
        pn_pct = 100.0 * pos_near_steps[mask].mean() / n_steps
        gt_pct = 100.0 * gated_steps[mask].mean() / n_steps
        mean_s = float(s_sum_by_obj[oi] / max(1, s_cnt_by_obj[oi]))
        snap = best_snaps[oi]
        img_name = f"{snap['category']}_{snap['obj_id']}_S_{snap['S']:.3f}_det_nogreen.png"
        imageio.imwrite(str(out_dir / img_name), snap["rgb"])
        print(
            f"{assets[oi]['category']:<16} {assets[oi]['obj_id']:<8} {lift_trials}/{n_trials:>2}  "
            f"{pn_pct:8.1f}% {gt_pct:9.1f}% {mean_s:7.3f} {snap['S']:7.3f}  "
            f"{snap['F_pose']:.2f} / {snap['F_aff']:.2f} / {snap['F_dist']:.2f} / {snap['F_loc']:.2f}",
            flush=True,
        )
        summary_rows.append(
            {
                "category": assets[oi]["category"],
                "ref_name": snap.get("ref_name", assets[oi]["category"]),
                "obj_id": assets[oi]["obj_id"],
                "name": assets[oi]["name"],
                "image_file": img_name,
                "lift_trials": lift_trials,
                "n_trials": n_trials,
                "lift_rate_pct": round(100.0 * lift_trials / n_trials, 1),
                "pos_near_pct": round(pn_pct, 1),
                "gate60_pct": round(gt_pct, 1),
                "mean_S": round(mean_s, 3),
                "max_S": round(snap["S"], 3),
                "F_pose": round(snap["F_pose"], 2),
                "F_aff": round(snap["F_aff"], 2),
                "F_dist": round(snap["F_dist"], 2),
                "F_loc": round(snap["F_loc"], 2),
                "best_step": snap["step"],
            }
        )

    (out_dir / "summary.json").write_text(json.dumps(summary_rows, indent=2))
    print(f"\n[done] Saved {len(summary_rows)} screenshots + summary.json -> {out_dir}", flush=True)
    del app
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
