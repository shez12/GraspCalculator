"""Train an isaacsimenvs task with our vendored rl_games.

Pipeline:
    argparse (--task, --agent, AppLauncher, wandb/video flags)
        ↓
    AppLauncher (boots Kit; must precede any isaaclab.* import — see CLAUDE.md)
        ↓
    @hydra_task_config_with_yaml  (configclass defaults ← task YAML overlay ← Hydra CLI)
        ↓
    gym.make(task_id, cfg=env_cfg)  → DirectRLEnv wrapped by gym.Wrapper
        ↓
    isaaclab_rl.RlGamesVecEnvWrapper (via register_rlgames_env — clipping,
                                      device bridging, obs-group routing)
        ↓
    rl_games.torch_runner.Runner (PPO / SAPG — both live in ./rl_games/)

CLI shape:
    python isaacsimenvs/train.py \
        --task Isaacsimenvs-SimToolReal-Direct-v0 \
        --agent rl_games_sapg_cfg_entry_point \   # or rl_games_cfg_entry_point
        --headless --capture_viewer \
        --wandb_activate --wandb_project X --wandb_name Y \
        env.scene.num_envs=4096 \
        agent.params.config.max_epochs=200 \
        agent.params.config.minibatch_size=16384 \
        agent.params.seed=42
"""

from __future__ import annotations

import argparse
import math
import os
import sys


def main() -> None:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description="Train isaacsimenvs task via rl_games.")
    # --- Task/agent selection ---
    parser.add_argument("--task", required=True, help="Gym task id, e.g. Isaacsimenvs-SimToolReal-Direct-v0")
    parser.add_argument(
        "--agent",
        default="rl_games_cfg_entry_point",
        help="Key in gym.register kwargs for the rl_games YAML. "
        "Use rl_games_sapg_cfg_entry_point for SAPG.",
    )
    # --- Runtime toggles ---
    parser.add_argument("--test", action="store_true", help="Run inference (player) instead of training")
    parser.add_argument("--checkpoint", default=None, help="Path to .pth to restore")
    parser.add_argument(
        "--checkpoint_load_mode",
        choices=("resume", "weights"),
        default="resume",
        help="resume restores optimizer/rollout/env state; weights starts fresh from model weights.",
    )
    parser.add_argument(
        "--init_sigma_range",
        default="",
        help="Optional 'lo,hi' tiered initial exploration sigma across SAPG blocks right after loading weights (e.g. '0.16,0.45').",
    )
    parser.add_argument(
        "--critic_warmup_epochs",
        type=int,
        default=0,
        help="Optional number of initial epochs to freeze actor LR=0 while central critic adapts on hot-start.",
    )
    parser.add_argument("--rl_device", default="cuda:0")
    parser.add_argument("--sim_device", default="cuda:0")
    # --- Video ---
    parser.add_argument("--capture_video", action="store_true", help="Attach recording camera; implies --enable_cameras")
    parser.add_argument("--video_interval", type=int, default=10)
    parser.add_argument("--video_capture_frames", type=int, default=120)
    parser.add_argument("--video_fps", type=int, default=30)
    # --- Pose-only interactive HTML viewer (no cameras / no renderer) ---
    parser.add_argument(
        "--capture_viewer",
        action="store_true",
        help="Write periodic pose-only interactive HTML viewers; does not enable Isaac cameras.",
    )
    parser.add_argument("--capture_viewer_len", type=int, default=600)
    parser.add_argument("--capture_viewer_interval", type=int, default=6000)
    parser.add_argument(
        "--capture_viewer_env_id",
        type=int,
        default=-1,
        help="Env id to capture; -1 (default) randomly selects an object/env on every capture window.",
    )
    parser.add_argument("--capture_viewer_wandb_key", default="interactive_viewer")
    parser.add_argument(
        "--capture_viewer_github_raw_base",
        default="",
        help="GitHub raw base URL used by the browser to fetch robot URDF meshes.",
    )
    parser.add_argument(
        "--capture_viewer_url_check",
        choices=("skip", "warn", "error"),
        default="skip",
        help="Whether to HEAD-check the robot URDF URL before writing viewer HTML.",
    )
    # --- wandb ---
    parser.add_argument("--wandb_activate", action="store_true")
    parser.add_argument("--wandb_project", default="isaacsimenvs")
    parser.add_argument("--wandb_group", default="")
    parser.add_argument("--wandb_entity", default="")
    parser.add_argument("--wandb_name", default="", help="Defaults to agent_cfg.params.config.name")
    parser.add_argument("--wandb_tags", nargs="*", default=[])
    parser.add_argument("--wandb_notes", default="")
    parser.add_argument("--wandb_logcode_dir", default="")
    # --- clearml ---
    parser.add_argument("--clearml_activate", action="store_true")
    parser.add_argument("--clearml_project", default="simtoolreal_grasp_score")
    parser.add_argument("--clearml_name", default="", help="Defaults to --wandb_name or agent_cfg.params.config.name")
    parser.add_argument("--clearml_tags", nargs="*", default=[])
    # --- AppLauncher flags (--headless, --enable_cameras, etc.) ---
    AppLauncher.add_app_launcher_args(parser)
    args_cli, hydra_args = parser.parse_known_args()

    # Recording a video requires cameras even if user forgot --enable_cameras.
    if args_cli.capture_video:
        args_cli.enable_cameras = True

    # Hand the leftover key=value tokens to Hydra via sys.argv.
    sys.argv = [sys.argv[0]] + hydra_args

    app = AppLauncher(args_cli).app

    # 2. Safe to import isaaclab-backed modules now.
    import gymnasium as gym
    from hydra.core.hydra_config import HydraConfig
    from omegaconf import OmegaConf
    from rl_games.torch_runner import Runner

    import isaacsimenvs  # noqa: F401  triggers gym.register side effects
    from isaacsimenvs.utils.hydra_utils import hydra_task_config_with_yaml
    from isaacsimenvs.utils.rlgames_utils import (
        EnvStatsAlgoObserver,
        MultiObserver,
        register_rlgames_env,
    )

    @hydra_task_config_with_yaml(args_cli.task, args_cli.agent)
    def run(env_cfg, agent_cfg: dict) -> None:
        hydra_run_dir = HydraConfig.get().runtime.output_dir

        # sim_device CLI flag still wins — it's a launcher-level concern, not
        # something we expect in the task YAML.
        env_cfg.sim.device = args_cli.sim_device
        # Keep simulator/object randomization and the policy runner on the same
        # seed. Previously only rl_games saw the agent seed override.
        env_cfg.seed = int(agent_cfg["params"]["seed"])

        # render_mode="rgb_array" makes DirectRLEnv.render() lazily create a
        # single omni.replicator render_product at cfg.viewer.cam_prim_path —
        # one buffer, num_envs-independent. The custom attach_record_camera
        # path we used before created a Camera sensor and called sim.reset()
        # *after* env init, which momentarily doubled the PhysX scene state
        # (~400 GB at 24576 envs) and OOM'd the slurm cgroup. The Lab-
        # canonical pattern is render_mode + gym.wrappers.RecordVideo (see
        # IsaacLab tests/test_record_video.py).
        env = gym.make(
            args_cli.task,
            cfg=env_cfg,
            render_mode="rgb_array" if args_cli.capture_video else None,
        )

        if args_cli.capture_video:
            from pathlib import Path

            video_folder = str(Path(hydra_run_dir) / "videos")
            env = gym.wrappers.RecordVideo(
                env,
                video_folder=video_folder,
                step_trigger=lambda step: step % args_cli.video_interval == 0,
                video_length=args_cli.video_capture_frames,
                disable_logger=True,
            )

        if args_cli.capture_viewer:
            from pathlib import Path

            from isaacsimenvs.tasks.simtoolreal.pose_viewer import SimToolRealPoseViewerWrapper

            env = SimToolRealPoseViewerWrapper(
                env,
                output_dir=Path(hydra_run_dir) / "interactive_viewer",
                capture_len=args_cli.capture_viewer_len,
                capture_interval=args_cli.capture_viewer_interval,
                env_id=args_cli.capture_viewer_env_id,
                wandb_key=args_cli.capture_viewer_wandb_key,
                github_raw_base=args_cli.capture_viewer_github_raw_base,
                url_check=args_cli.capture_viewer_url_check,
            )

        # Clip bounds live in the rl_games YAML (params.env.*). Default to
        # +inf if absent so a task without clip YAML just runs unbounded —
        # matches isaacgymenvs's `cfg["env"].get("clipObservations", np.Inf)`.
        clip_obs = float(agent_cfg["params"]["env"].get("clip_observations", math.inf))
        clip_actions = float(agent_cfg["params"]["env"].get("clip_actions", math.inf))
        register_rlgames_env(
            env,
            rl_device=args_cli.rl_device,
            clip_obs=clip_obs,
            clip_actions=clip_actions,
        )

        observers = [EnvStatsAlgoObserver()]
        camp_updates = int(agent_cfg["params"]["config"].get("camp_disc_updates", 0))
        if getattr(env.unwrapped, "_camp_runner", None) is not None and camp_updates > 0:
            from isaacsimenvs.utils.camp_observer import CAMPAlgoObserver

            camp_bsz = int(agent_cfg["params"]["config"].get("camp_disc_batch_size", 512))
            observers.append(CAMPAlgoObserver(env, n_updates=camp_updates, batch_size=camp_bsz))
            print(
                f"[camp] Enabled online cAMP discriminator training "
                f"(updates/epoch={camp_updates}, batch_size={camp_bsz}).",
                flush=True,
            )
        if args_cli.wandb_activate:
            from isaacsimenvs.utils.wandb_utils import WandbAlgoObserver

            # WandbAlgoObserver expects attribute access (cfg.wandb_project,
            # cfg.wandb_notes, …) and also passes cfg to omegaconf_to_dict
            # for wandb.config upload. OmegaConf satisfies both.
            wandb_cfg = OmegaConf.create(
                {
                    "wandb_activate": True,
                    "wandb_project": args_cli.wandb_project,
                    "wandb_group": args_cli.wandb_group,
                    "wandb_entity": args_cli.wandb_entity,
                    "wandb_name": args_cli.wandb_name or agent_cfg["params"]["config"]["name"],
                    "wandb_tags": list(args_cli.wandb_tags),
                    "wandb_notes": args_cli.wandb_notes,
                    "wandb_logcode_dir": args_cli.wandb_logcode_dir,
                }
            )
            observers.append(WandbAlgoObserver(wandb_cfg))

        if args_cli.clearml_activate:
            from clearml import Task

            cml_name = (
                args_cli.clearml_name
                or args_cli.wandb_name
                or agent_cfg["params"]["config"]["name"]
            )
            cml_task = Task.init(
                project_name=args_cli.clearml_project,
                task_name=cml_name,
                tags=list(args_cli.clearml_tags) or None,
                auto_connect_frameworks={"tensorboard": True, "matplotlib": True},
            )
            cml_task.connect(OmegaConf.to_container(OmegaConf.create(agent_cfg), resolve=True), name="agent_cfg")

        runner = Runner(MultiObserver(observers))
        # Optional per-category GAE advantage normalization + critic diagnostics
        if agent_cfg["params"]["config"].get("per_cat_advantage_norm", False):
            from isaacsimenvs.utils.cat_advantage import install_per_cat_advantage_hook

            install_per_cat_advantage_hook(
                env,
                floor_ratio=float(
                    agent_cfg["params"]["config"].get("per_cat_advantage_floor_ratio", 0.2)
                ),
                clip_val=float(
                    agent_cfg["params"]["config"].get("per_cat_advantage_clip", 8.0)
                ),
            )
        # Co-locate rl_games artifacts (checkpoints, summaries) with the Hydra
        # run dir so slurm logs + config + videos all live together.
        agent_cfg["params"]["config"]["train_dir"] = hydra_run_dir
        agent_cfg["params"]["config"]["device"] = args_cli.rl_device
        agent_cfg["params"]["config"]["device_name"] = args_cli.rl_device

        runner.load(agent_cfg)
        runner.reset()
        if (not args_cli.test) and (args_cli.init_sigma_range or args_cli.critic_warmup_epochs > 0):
            import torch
            from rl_games.torch_runner import _restore

            agent = runner.algo_factory.create(runner.algo_name, base_name="run", params=runner.params)
            _restore(
                agent,
                {
                    "checkpoint": args_cli.checkpoint,
                    "checkpoint_load_mode": args_cli.checkpoint_load_mode,
                },
            )
            if args_cli.init_sigma_range:
                lo_s, hi_s = [float(x) for x in args_cli.init_sigma_range.split(",")]
                with torch.no_grad():
                    sig_p = agent.model.a2c_network.sigma
                    # SAPG block 0 = highest entropy/exploration, last block = leader (lowest sigma).
                    tiers = torch.linspace(hi_s, lo_s, sig_p.shape[0], device=sig_p.device)
                    sig_p.copy_(torch.log(tiers).unsqueeze(1).expand_as(sig_p))
                    print(
                        f"[hotstart] Set tiered initial sigma_exp (explorer->leader) = {sig_p.exp().mean(dim=1).cpu().numpy().round(3)}",
                        flush=True,
                    )
            warmup_ep = int(args_cli.critic_warmup_epochs)
            if warmup_ep > 0:
                base_lr = float(agent_cfg["params"]["config"]["learning_rate"])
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
                        agent.last_lr = base_lr
                        for pg in agent.optimizer.param_groups:
                            pg["lr"] = base_lr
                        print(f"[hotstart] Critic warmup done at ep={cur_ep}; unfroze actor lr={base_lr}", flush=True)
                    return orig_train_epoch()

                agent.train_epoch = _warmup_train_epoch
            agent.train()
        else:
            runner.run(
                {
                    "train": not args_cli.test,
                    "play": args_cli.test,
                    "checkpoint": args_cli.checkpoint,
                    "checkpoint_load_mode": args_cli.checkpoint_load_mode,
                }
            )

    run()

    # Kit shutdown hangs (per CLAUDE.md + isaacsim_conversion/distill.py).
    del app
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
