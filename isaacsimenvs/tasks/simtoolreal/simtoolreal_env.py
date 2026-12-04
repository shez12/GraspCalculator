"""Thin DirectRLEnv wrapper for SimToolReal.

The env owns Isaac Lab hook wiring and state buffers. Task math lives in the
utility modules called from each hook.
"""

from __future__ import annotations

import torch

from isaaclab.envs import DirectRLEnv

from .simtoolreal_env_cfg import SimToolRealEnvCfg
from .utils.action_utils import apply_action_pipeline, apply_wrench_dr
from .utils.logging_utils import log_step_metrics
from .utils.obs_utils import (
    build_observations,
    build_student_observations,
    compute_intermediate_values,
    compute_obs_dim,
)
from .utils.reset_utils import allocate_state_buffers, reset_env_state
from .utils.grasp_score_utils import init_grasp_scorer
from .utils.reward_utils import compute_rewards
from .utils.scene_utils import apply_physx_material_properties, setup_scene
from .utils.termination_utils import compute_terminations, update_tolerance_curriculum


__all__ = ["SimToolRealEnv", "SimToolRealEnvCfg"]


class SimToolRealEnv(DirectRLEnv):
    cfg: SimToolRealEnvCfg

    def __init__(
        self, cfg: SimToolRealEnvCfg, render_mode: str | None = None, **kwargs
    ) -> None:
        # Override obs/state space from configured field lists before
        # DirectRLEnv / rl_games observes the configclass.
        # Ordering invariant for PointNetA2CBuilder: `grasp_ref_feat` MUST sit immediately before
        # `object_pointcloud` so `cond = raw_proprio[:, p_end - cond_dim : p_end]` slices it cleanly.
        pre_cond = ("palm_rot_in_obj",) if getattr(cfg.obs, "use_palm_rot_in_obj", False) else ()
        ref_field = ("grasp_ref_feat",) if getattr(cfg.obs, "use_grasp_ref_feat", False) else ()
        if getattr(cfg.obs, "use_pointcloud_obs", False):
            drop = {"keypoints_rel_palm", "keypoints_rel_goal", "object_scales"}
            cfg.obs.obs_list = (
                tuple(f for f in cfg.obs.obs_list if f not in drop) + pre_cond + ref_field + ("object_pointcloud",)
            )
            cfg.obs.state_list = (
                tuple(f for f in cfg.obs.state_list if f not in drop) + pre_cond + ref_field + ("object_pointcloud",)
            )
        elif pre_cond or ref_field:
            cfg.obs.obs_list = tuple(cfg.obs.obs_list) + pre_cond + ref_field
            cfg.obs.state_list = tuple(cfg.obs.state_list) + pre_cond + ref_field
        cfg.observation_space = compute_obs_dim(cfg.obs.obs_list, obs_cfg=cfg.obs)
        cfg.state_space = compute_obs_dim(cfg.obs.state_list, obs_cfg=cfg.obs)

        super().__init__(cfg, render_mode, **kwargs)  # runs _setup_scene
        apply_physx_material_properties(self)
        allocate_state_buffers(self)
        init_grasp_scorer(self)

    def _setup_scene(self) -> None:
        setup_scene(self)

    def _reset_idx(self, env_ids) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        super()._reset_idx(env_ids)
        reset_env_state(
            self,
            torch.as_tensor(env_ids, device=self.device, dtype=torch.long),
        )

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        apply_action_pipeline(self, actions)
        apply_wrench_dr(self)

    def _apply_action(self) -> None:
        # Called decimation times per policy step; idempotent.
        self.robot.set_joint_position_target(self._cur_targets)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        update_tolerance_curriculum(self)
        compute_intermediate_values(self)
        return compute_terminations(self)

    def _get_rewards(self) -> torch.Tensor:
        reward = compute_rewards(self)
        log_step_metrics(self)
        return reward

    def _get_observations(self) -> dict[str, torch.Tensor]:
        return build_observations(self)

    def get_student_obs(self) -> dict[str, torch.Tensor]:
        """Return opt-in student observations for distillation code."""
        return build_student_observations(self)
