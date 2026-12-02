"""Roll the latest training checkpoint over EVERY object in the dataset
manifest and record one mp4 per object.

Variant of ``play_video.py``: instead of a single camera following env 0, a
camera is attached to every env. ``MultiUsdFileCfg(random_choice=False)``
assigns asset ``i`` to env ``i``, so ``num_envs == len(manifest.assets)``
covers each training object exactly once.

    .venv_isaacsim/bin/python isaacsimenvs/rollout_all_objects_video.py \
        --checkpoint outputs/.../last/model.pth \
        --steps 600

Output: ``isaacsimenvs/videos/all_objects/<category>_<obj_id>_<name>.mp4``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

VIDEO_DIR = Path(__file__).resolve().parent / "videos" / "all_objects"
DEFAULT_MANIFEST = "/home/szc/data/simtoolreal_oakink_assets/manifest_12cat_1each.json"
DEFAULT_REF_DIR = "/home/szc/work/graspcalculator/refs_by_cat"
DEFAULT_THR_SNAPSHOT = "/home/szc/.cache/stage1_run7b_thresholds_snapshot.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Path to rl_games .pth checkpoint")
    parser.add_argument("--task", default="Isaacsimenvs-SimToolReal-Direct-v0")
    parser.add_argument("--agent", default="rl_games_pointnet_sapg_cfg_entry_point")
    parser.add_argument("--num_envs", type=int, default=0, help="0 = one env per manifest asset")
    parser.add_argument("--steps", type=int, default=600, help="Policy steps to record (600 = 10s)")
    parser.add_argument("--video_fps", type=int, default=30)
    parser.add_argument("--cam_width", type=int, default=640)
    parser.add_argument("--cam_height", type=int, default=480)
    parser.add_argument("--out_dir", default=str(VIDEO_DIR))
    parser.add_argument("--rl_device", default="cuda:0")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--dataset_manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--no_human_like_goals", action="store_true")
    parser.add_argument("--no_pointcloud_obs", action="store_true")
    parser.add_argument("--no_grasp_ref_feat", action="store_true")
    parser.add_argument("--grasp_score_ref_dir", default=DEFAULT_REF_DIR)
    parser.add_argument("--grasp_score_backend", default="invariant_v2")
    parser.add_argument("--no_grasp_score_curriculum", action="store_true")
    parser.add_argument("--grasp_score_threshold_init_by_cat", default=DEFAULT_THR_SNAPSHOT)
    parser.add_argument("--no_clean_env", action="store_true", help="Keep DR noise/forces on")
    parser.add_argument("--force_ref_mode_idx", type=int, default=-1, help="In multi-ref mode, lock all resets to mode index (0=use, 1=alt, -1=random)")
    my_args = parser.parse_args()

    from isaaclab.app import AppLauncher

    launcher_parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(launcher_parser)
    launcher_args, _ = launcher_parser.parse_known_args([])
    launcher_args.headless = True
    launcher_args.enable_cameras = True
    app = AppLauncher(launcher_args).app

    import gymnasium as gym
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import Camera, CameraCfg
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    import isaacsimenvs  # noqa: F401  triggers gym.register
    from isaacsimenvs.utils.rlgames_utils import register_rlgames_env

    manifest = json.load(open(my_args.dataset_manifest))
    m_assets = manifest["assets"]
    num_envs = my_args.num_envs or len(m_assets)

    # --- Env ---
    env_cfg = load_cfg_from_registry(my_args.task, "env_cfg_entry_point")
    env_cfg.scene.num_envs = num_envs
    # Wider spacing so neighbouring envs don't appear in each env's video frame.
    env_cfg.scene.env_spacing = 4.0
    if num_envs <= 256 and hasattr(env_cfg, "sim") and hasattr(env_cfg.sim, "physx"):
        px = env_cfg.sim.physx
        for attr, val in (
            ("gpu_max_rigid_contact_count", 2**18),
            ("gpu_max_rigid_patch_count", 2**16),
            ("gpu_found_lost_pairs_capacity", 2**17),
            ("gpu_found_lost_aggregate_pairs_capacity", 2**17),
            ("gpu_total_aggregate_pairs_capacity", 2**17),
            ("gpu_heap_capacity", 2**24),
            ("gpu_temp_buffer_capacity", 2**23),
            ("gpu_collision_stack_size", 2**24),
        ):
            if hasattr(px, attr):
                setattr(px, attr, val)

    env_cfg.assets.dataset_manifest = my_args.dataset_manifest
    if not my_args.no_human_like_goals:
        env_cfg.reset.human_like_goals = True
    if not my_args.no_pointcloud_obs:
        env_cfg.obs.use_pointcloud_obs = True
    if not my_args.no_grasp_ref_feat:
        env_cfg.obs.use_grasp_ref_feat = True
    env_cfg.reward.grasp_score_ref_dir = my_args.grasp_score_ref_dir
    env_cfg.reward.grasp_score_backend = my_args.grasp_score_backend
    if not my_args.no_grasp_score_curriculum:
        env_cfg.termination.use_grasp_score_curriculum = True
        env_cfg.termination.grasp_score_threshold_init_by_cat = my_args.grasp_score_threshold_init_by_cat
    if not my_args.no_clean_env:
        env_cfg.reset.human_like_scale_range = (1.0, 1.0)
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

    spec = gym.spec(my_args.task)
    mod_name, cls_name = spec.entry_point.split(":")
    env_cls = getattr(importlib.import_module(mod_name), cls_name)
    env = env_cls(cfg=env_cfg)
    if my_args.force_ref_mode_idx >= 0:
        env._force_multi_ref_mode_idx = int(my_args.force_ref_mode_idx)

    # --- Per-env cameras ---
    camera_cfg = CameraCfg(
        prim_path="/World/envs/env_0/RecordCamera",
        update_period=0,
        height=my_args.cam_height,
        width=my_args.cam_width,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.1, 100.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(0.0, 0.0, 10.0),
            rot=(1.0, 0.0, 0.0, 0.0),
            convention="opengl",
        ),
    )
    import copy

    cameras = []
    for i in range(num_envs):
        cfg_i = copy.deepcopy(camera_cfg)
        cfg_i.prim_path = f"/World/envs/env_{i}/RecordCamera"
        cameras.append(Camera(cfg=cfg_i))
    env.sim.reset()

    # Slightly tighter + steeper framing than the training viewer pose so
    # neighbouring envs stay above the top edge of the frame.
    eye_local = torch.tensor(
        getattr(env_cfg, "record_camera_eye", (0.45, -1.15, 1.25)), device=env.device
    )
    target_local = torch.tensor(
        getattr(env_cfg, "record_camera_target", (0.0, 0.3, 0.45)), device=env.device
    )
    for i, cam in enumerate(cameras):
        origin = env.scene.env_origins[i]
        cam.set_world_poses_from_view((origin + eye_local).unsqueeze(0), (origin + target_local).unsqueeze(0))

    env.sim.step()
    for cam in cameras:
        cam.update(0.0)

    # --- Agent cfg + rl_games wrap ---
    agent_cfg = load_cfg_from_registry(my_args.task, my_args.agent)
    import math

    clip_obs = float(agent_cfg["params"]["env"].get("clip_observations", math.inf))
    clip_actions = float(agent_cfg["params"]["env"].get("clip_actions", math.inf))
    wrapped = register_rlgames_env(
        env,
        rl_device=my_args.rl_device,
        clip_obs=clip_obs,
        clip_actions=clip_actions,
    )

    agent_cfg["params"]["config"]["device"] = my_args.rl_device
    agent_cfg["params"]["config"]["device_name"] = my_args.rl_device
    if "expl_coef_block_size" in agent_cfg["params"]["config"]:
        agent_cfg["params"]["config"]["expl_coef_block_size"] = max(1, num_envs)

    from rl_games.torch_runner import Runner

    runner = Runner()
    runner.load(agent_cfg)
    runner.reset()
    player = runner.create_player()
    player.restore(my_args.checkpoint)
    player.has_batch_dimension = True
    player.batch_size = num_envs
    player.reset()

    # --- Rollout + capture ---
    obs = player.env_reset(wrapped)
    physics_dt = env.sim.get_physics_dt()
    decimation = int(getattr(env.cfg, "decimation", 1) or 1)
    policy_dt = physics_dt * decimation
    capture_every = max(1, round((1.0 / my_args.video_fps) / policy_dt))

    frames: list[list] = [[] for _ in range(num_envs)]
    max_succ = torch.zeros(num_envs, dtype=torch.long, device=env.device)
    lifted_ever = torch.zeros(num_envs, dtype=torch.bool, device=env.device)
    score_sum = torch.zeros(num_envs, dtype=torch.float32, device=env.device)
    score_cnt = torch.zeros(num_envs, dtype=torch.long, device=env.device)
    score_max = torch.zeros(num_envs, dtype=torch.float32, device=env.device)
    # Cross-mode score accumulators (Mode 0 vs Mode 1) when multi-ref library is active
    is_multi = bool(getattr(env, "_grasp_multi_mode", False))
    mode0_sum = torch.zeros(num_envs, dtype=torch.float32, device=env.device)
    mode0_max = torch.zeros(num_envs, dtype=torch.float32, device=env.device)
    mode1_sum = torch.zeros(num_envs, dtype=torch.float32, device=env.device)
    mode1_max = torch.zeros(num_envs, dtype=torch.float32, device=env.device)
    from isaacsimenvs.tasks.simtoolreal.utils.grasp_score_utils import score_grasps

    def _score_under_mode(sub_ids: torch.Tensor, mode_k: int) -> torch.Tensor:
        saved = env._grasp_env_ref_ids.clone()
        cids = env._grasp_asset_cat_ids[env._object_asset_index_per_env[sub_ids]]
        tmp_rids = saved[sub_ids].clone()
        for cid_i, cand_rids in env._grasp_cat_to_ref_ids.items():
            m = cids == cid_i
            if m.any():
                tmp_rids[m] = cand_rids[min(mode_k, int(cand_rids.numel()) - 1)]
        env._grasp_env_ref_ids[sub_ids] = tmp_rids
        try:
            return score_grasps(env, sub_ids)["total"]
        finally:
            env._grasp_env_ref_ids.copy_(saved)

    print(f"[rollout] {num_envs} envs x {my_args.steps} steps, capture_every={capture_every}", flush=True)
    for step_i in range(my_args.steps):
        action = player.get_action(obs, is_deterministic=my_args.deterministic)
        obs, rew, dones, infos = player.env_step(wrapped, action)
        max_succ = torch.maximum(max_succ, env._successes)
        max_succ = torch.maximum(max_succ, env._prev_episode_successes)
        lifted_ever |= env._lifted_object
        if step_i % 10 == 0 and env._lifted_object.any():
            lifted_ids = env._lifted_object.nonzero(as_tuple=False).squeeze(-1)
            sc = score_grasps(env, lifted_ids)["total"]
            score_sum[lifted_ids] += sc
            score_cnt[lifted_ids] += 1
            score_max[lifted_ids] = torch.maximum(score_max[lifted_ids], sc)
            if is_multi:
                s0 = _score_under_mode(lifted_ids, 0)
                s1 = _score_under_mode(lifted_ids, 1)
                mode0_sum[lifted_ids] += s0
                mode0_max[lifted_ids] = torch.maximum(mode0_max[lifted_ids], s0)
                mode1_sum[lifted_ids] += s1
                mode1_max[lifted_ids] = torch.maximum(mode1_max[lifted_ids], s1)
        if getattr(player, "is_rnn", False) and getattr(player, "states", None) is not None:
            done_idx = dones.nonzero(as_tuple=False).squeeze(-1)
            if done_idx.numel() > 0:
                for s in player.states:
                    s[:, done_idx, :] = 0.0

        if step_i % capture_every == 0:
            for i, cam in enumerate(cameras):
                cam.update(capture_every * policy_dt)
                rgb = cam.data.output["rgb"]
                if rgb is not None and rgb.shape[0] > 0:
                    frames[i].append(rgb[0].cpu().numpy()[:, :, :3])
        if step_i % 50 == 0:
            print(f"[rollout] step {step_i}/{my_args.steps}", flush=True)

    # --- Save one mp4 per env/object + summary.json ---
    import imageio

    out_dir = Path(my_args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    asset_idx_per_env = env._object_asset_index_per_env.cpu().tolist()
    summary = []
    print("\n=== Per-Object Rollout Summary ===")
    for i in range(num_envs):
        a = m_assets[int(asset_idx_per_env[i])]
        name = f"{a['category']}_{a['obj_id']}_{a['name']}.mp4"
        if frames[i]:
            imageio.mimwrite(str(out_dir / name), frames[i], fps=my_args.video_fps)
        cnt_i = int(score_cnt[i].item())
        mean_sc = float(score_sum[i].item() / cnt_i) if cnt_i > 0 else 0.0
        max_sc = float(score_max[i].item())
        succ_i = int(max_succ[i].item())
        lift_i = bool(lifted_ever[i].item())
        rec = {
            "env_id": i,
            "category": a["category"],
            "obj_id": a["obj_id"],
            "name": a["name"],
            "video": name,
            "active_ref": (
                env._grasp_ref_names[int(env._grasp_env_ref_ids[i].item())]
                if is_multi and getattr(env, "_grasp_ref_names", None)
                else a["category"]
            ),
            "lifted": lift_i,
            "goals_reached": succ_i,
            "mean_grasp_score_lifted": round(mean_sc, 4),
            "max_grasp_score_lifted": round(max_sc, 4),
        }
        if is_multi:
            rec["score_mode0_mean"] = round(float(mode0_sum[i].item() / cnt_i) if cnt_i > 0 else 0.0, 4)
            rec["score_mode0_max"] = round(float(mode0_max[i].item()), 4)
            rec["score_mode1_mean"] = round(float(mode1_sum[i].item() / cnt_i) if cnt_i > 0 else 0.0, 4)
            rec["score_mode1_max"] = round(float(mode1_max[i].item()), 4)
        summary.append(rec)
        extra_str = (
            f" | S_use(max)={rec['score_mode0_max']:.3f} S_alt(max)={rec['score_mode1_max']:.3f}"
            if is_multi
            else ""
        )
        print(
            f"  [{i:2d}] {rec['active_ref']:32s} {a['obj_id']:8s} | "
            f"lifted={str(lift_i):5s} | goals={succ_i:2d} | score_mean={mean_sc:.3f} max={max_sc:.3f}{extra_str}",
            flush=True,
        )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[rollout] wrote {len(summary)} videos + summary.json to {out_dir}", flush=True)

    del app
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
