"""Run a trained policy and record an mp4 of the rollout.

Unlike ``train.py --test`` (which calls rl_games' ``player.run()`` and gives us
no hook to capture frames), this script builds a manual rollout loop so we can
``camera.update(dt)`` and append rgb frames each step.

    python isaacsimenvs/play_video.py \
        --checkpoint runs/<experiment>/nn/last_<experiment>_ep_<...>_.pth \
        --task Isaacsimenvs-SimToolReal-Direct-v0 \
        --agent rl_games_cfg_entry_point \
        --num_envs 4 --steps 300

Output: ``isaacsimenvs/videos/<task>_rollout.mp4``.
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path


VIDEO_DIR = Path(__file__).resolve().parent / "videos"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Path to rl_games .pth checkpoint")
    parser.add_argument("--task", default="Isaacsimenvs-SimToolReal-Direct-v0", help="Gym task id")
    parser.add_argument(
        "--agent",
        default="rl_games_cfg_entry_point",
        help="Key in gym.register kwargs for the rl_games YAML (PPO vs SAPG).",
    )
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--env_idx", type=int, default=0, help="Which env the camera follows (0..num_envs-1)")
    parser.add_argument("--steps", type=int, default=300, help="Physics steps to record")
    parser.add_argument("--video_fps", type=int, default=30)
    parser.add_argument("--out", default=None, help="Output mp4 path (default: videos/<task>_rollout.mp4)")
    parser.add_argument("--rl_device", default="cuda:0")
    parser.add_argument("--deterministic", action="store_true", help="Use deterministic policy (mean)")
    parser.add_argument(
        "--goal_mode",
        default=None,
        help="Override env_cfg.peg_in_hole.goal_mode before instantiation (e.g. 'dense').",
    )
    parser.add_argument("--dataset_manifest", default="", help="Override env_cfg.assets.dataset_manifest")
    parser.add_argument("--human_like_goals", action="store_true", help="Enable env_cfg.reset.human_like_goals")
    parser.add_argument("--use_pointcloud_obs", action="store_true", help="Enable env_cfg.obs.use_pointcloud_obs")
    parser.add_argument("--use_grasp_ref_feat", action="store_true", help="Enable env_cfg.obs.use_grasp_ref_feat")
    parser.add_argument("--grasp_score_ref_dir", default="", help="Override env_cfg.reward.grasp_score_ref_dir")
    parser.add_argument("--grasp_score_backend", default="invariant_v2", help="Override env_cfg.reward.grasp_score_backend")
    parser.add_argument("--camp_bank", default="", help="Override cAMP expert bank path for camp checkpoints")
    parser.add_argument("--use_grasp_score_curriculum", action="store_true", help="Enable grasp-score-gated success in rollout")
    parser.add_argument("--grasp_score_threshold", type=float, default=0.0, help="Initial grasp score threshold for gated success")
    parser.add_argument("--clean_env", action="store_true", help="Disable obs/state noise, scaling, and post-grasp random forces/torques")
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

    # --- Env ---
    # Direct instantiation (not gym.make) — play loop is manual, no gym
    # step/reset semantics needed, and DirectRLEnv exposes .scene / .sim directly.
    env_cfg = load_cfg_from_registry(my_args.task, "env_cfg_entry_point")
    env_cfg.scene.num_envs = my_args.num_envs
    # Shrink PhysX GPU buffer allocations for small-N rollout so video recording
    # can coexist with a large training run on the same GPU without CUDA OOM.
    if my_args.num_envs <= 16 and hasattr(env_cfg, "sim") and hasattr(env_cfg.sim, "physx"):
        px = env_cfg.sim.physx
        for attr, val in (
            ("gpu_max_rigid_contact_count", 2**16),
            ("gpu_max_rigid_patch_count", 2**14),
            ("gpu_found_lost_pairs_capacity", 2**15),
            ("gpu_found_lost_aggregate_pairs_capacity", 2**15),
            ("gpu_total_aggregate_pairs_capacity", 2**15),
            ("gpu_heap_capacity", 2**22),
            ("gpu_temp_buffer_capacity", 2**21),
            ("gpu_collision_stack_size", 2**22),
        ):
            if hasattr(px, attr):
                setattr(px, attr, val)
    if my_args.goal_mode is not None and hasattr(env_cfg, "peg_in_hole"):
        env_cfg.peg_in_hole.goal_mode = my_args.goal_mode
    if my_args.dataset_manifest:
        env_cfg.assets.dataset_manifest = my_args.dataset_manifest
    if my_args.human_like_goals:
        env_cfg.reset.human_like_goals = True
    if my_args.use_pointcloud_obs:
        env_cfg.obs.use_pointcloud_obs = True
    if my_args.use_grasp_ref_feat:
        env_cfg.obs.use_grasp_ref_feat = True
    raw_ckpt = torch.load(my_args.checkpoint, map_location="cpu", weights_only=False)
    ckpt_inner = raw_ckpt[0] if (isinstance(raw_ckpt, dict) and 0 in raw_ckpt) else raw_ckpt
    is_camp_ckpt = isinstance(ckpt_inner, dict) and "camp_disc_state_dict" in ckpt_inner
    model_sd = ckpt_inner.get("model", {}) if isinstance(ckpt_inner, dict) else {}
    has_cond_pn = any("pointnet.cond_net." in k for k in model_sd.keys())

    if my_args.grasp_score_ref_dir:
        env_cfg.reward.grasp_score_ref_dir = my_args.grasp_score_ref_dir
        env_cfg.reward.grasp_score_backend = my_args.grasp_score_backend
    elif is_camp_ckpt:
        env_cfg.reward.grasp_score_backend = "object_centric_amp"
        env_cfg.reward.grasp_score_camp_bank = getattr(my_args, "camp_bank", "") or "/home/szc/work/graspcalculator/refs_camp_by_cat/camp_expert_bank.pt"
        env_cfg.reward.grasp_score_pre_lift_mult = 0.0
    if my_args.use_grasp_score_curriculum:
        env_cfg.termination.use_grasp_score_curriculum = True
        env_cfg.termination.success_tolerance = 0.075
        env_cfg.termination.grasp_score_threshold_start = float(my_args.grasp_score_threshold)
    if my_args.clean_env:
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

    # --- Camera sensor ---
    # Spawn with a placeholder pose; re-aim using env_cfg.record_camera_{eye,target}
    # after the env's initial sim.reset.
    camera_cfg = CameraCfg(
        prim_path="/World/RecordCamera",
        update_period=0,
        height=720,
        width=1280,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.1, 100.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(0.0, 0.0, 10.0),  # placeholder
            rot=(1.0, 0.0, 0.0, 0.0),
            convention="opengl",
        ),
    )
    camera = Camera(cfg=camera_cfg)
    env.sim.reset()

    # Aim the camera using the env cfg's recording pose (env-local frame).
    env_origin = env.scene.env_origins[my_args.env_idx]
    eye = env_origin + torch.tensor(getattr(env_cfg, "record_camera_eye", env_cfg.viewer.eye), device=env.device)
    target = env_origin + torch.tensor(getattr(env_cfg, "record_camera_target", env_cfg.viewer.lookat), device=env.device)
    camera.set_world_poses_from_view(eye.unsqueeze(0), target.unsqueeze(0))

    # Step the sim once to flush the pose change through PhysX/Hydra so
    # camera.data.pos_w updates.
    env.sim.step()
    camera.update(0.0)

    print(f"[diag] env_origin = {env_origin.cpu().tolist()}")
    print(f"[diag] camera eye desired = {eye.cpu().tolist()}")
    print(f"[diag] camera target = {target.cpu().tolist()}")
    print(f"[diag] camera pos_w actual = {camera.data.pos_w[0].cpu().tolist()}")
    print(f"[diag] camera quat_w actual = {camera.data.quat_w_world[0].cpu().tolist()}")

    if getattr(env, "_camp_runner", None) is not None and is_camp_ckpt:
        try:
            env._camp_runner.disc.load_state_dict(ckpt_inner["camp_disc_state_dict"])
            env._camp_runner.disc.eval()
        except RuntimeError as e:
            print(f"[play_video] WARNING: camp_disc_state_dict mismatch ({e}); keeping bank's prewarmed disc.")

    # --- Agent cfg + rl_games wrap ---
    agent_cfg = load_cfg_from_registry(my_args.task, my_args.agent)
    if has_cond_pn:
        agent_cfg["params"]["network"]["pointnet"]["cond_dim"] = 39
        if "central_value_config" in agent_cfg["params"]["config"]:
            agent_cfg["params"]["config"]["central_value_config"]["network"]["pointnet"]["cond_dim"] = 39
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
        agent_cfg["params"]["config"]["expl_coef_block_size"] = max(1, my_args.num_envs)

    # --- Player ---
    from rl_games.torch_runner import Runner

    runner = Runner()
    runner.load(agent_cfg)
    runner.reset()
    player = runner.create_player()
    player.restore(my_args.checkpoint)
    # `has_batch_dimension` is only set inside `player.run()`, which we bypass.
    # Our obs are always batched (num_envs, obs_dim), so set it explicitly.
    player.has_batch_dimension = True
    player.batch_size = my_args.num_envs
    # Allocate LSTM hidden state (no-op for non-RNN models). Without this,
    # `player.get_action` for an LSTM checkpoint crashes inside
    # `network_builder.py` with `len(states)` on None.
    player.reset()

    # --- Rollout + capture ---
    obs = player.env_reset(wrapped)
    # Use the policy dt (sim_dt × decimation), not the raw physics dt:
    # the rollout loop advances one policy step (= `decimation` physics steps)
    # per `env.step()`. Capturing every Nth physics step would oversample.
    physics_dt = env.sim.get_physics_dt()
    decimation = int(getattr(env.cfg, "decimation", 1) or 1)
    policy_dt = physics_dt * decimation
    capture_every = max(1, round((1.0 / my_args.video_fps) / policy_dt))

    frames = []
    print(f"[play_video] Rolling out {my_args.steps} steps on {my_args.num_envs} envs...", flush=True)
    for step_i in range(my_args.steps):
        action = player.get_action(obs, is_deterministic=my_args.deterministic)
        obs, rew, dones, infos = player.env_step(wrapped, action)
        if getattr(player, "is_rnn", False) and getattr(player, "states", None) is not None:
            done_idx = dones.nonzero(as_tuple=False).squeeze(-1)
            if done_idx.numel() > 0:
                for s in player.states:
                    s[:, done_idx, :] = 0.0

        if step_i % capture_every == 0:
            camera.update(capture_every * policy_dt)
            rgb = camera.data.output["rgb"]
            if rgb is not None and rgb.shape[0] > 0:
                frame = rgb[0].cpu().numpy()[:, :, :3]
                if not frames:
                    print(
                        f"[diag] first frame: shape={frame.shape} dtype={frame.dtype}"
                        f" min={frame.min()} max={frame.max()} mean={frame.mean():.2f}"
                    )
                    import imageio as _io

                    _debug_png = VIDEO_DIR / "first_frame.png"
                    _debug_png.parent.mkdir(parents=True, exist_ok=True)
                    _io.imwrite(str(_debug_png), frame)
                    print(f"[diag] wrote first-frame png to {_debug_png}")
                frames.append(frame)

    # --- Save ---
    import imageio

    # Strip any "Isaac-" prefix and version suffix for the default filename.
    slug = my_args.task.lower().replace("isaac-", "").rsplit("-v", 1)[0]
    out_path = Path(my_args.out) if my_args.out else VIDEO_DIR / f"{slug}_rollout.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(str(out_path), frames, fps=my_args.video_fps)
    print(f"[play_video] Wrote {len(frames)} frames to {out_path}")

    del app
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
