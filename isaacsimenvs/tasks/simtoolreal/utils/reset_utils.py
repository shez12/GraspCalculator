"""State allocation and reset helpers for SimToolReal."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from isaaclab.utils.math import random_orientation

from .action_utils import sample_log_uniform
from .goal_sampling import (
    sample_absolute_goal_pose,
    sample_bounded_random_6d_trajectories,
    sample_delta_goal_pose,
    sample_human_like_trajectories,
)
from .obs_utils import KEYPOINT_CORNERS, NUM_FINGERTIPS
from .scene_utils import (
    ARM_JOINT_REGEX,
    FINGERTIP_BODY_REGEX,
    HAND_JOINT_REGEX,
    JOINT_NAMES_CANONICAL,
    PALM_BODY_NAME,
)

def allocate_state_buffers(env) -> None:
    """Populate every per-env buffer + index cache used by the hooks.

    Called once from ``__init__`` after ``super().__init__`` (which runs
    ``_setup_scene`` and makes ``env.robot``/``env.object``/``env.goal_viz``
    available).
    """
    dr = env.cfg.domain_randomization
    rew = env.cfg.reward

    # --- Joint/body id caches ---
    env._arm_joint_ids = env.robot.find_joints(ARM_JOINT_REGEX)[0]      # 7
    env._hand_joint_ids = env.robot.find_joints(HAND_JOINT_REGEX)[0]     # 22
    env._palm_body_id = env.robot.find_bodies(PALM_BODY_NAME)[0][0]
    env._fingertip_body_ids = env.robot.find_bodies(FINGERTIP_BODY_REGEX)[0]  # 5
    assert len(env._fingertip_body_ids) == NUM_FINGERTIPS

    # Convert between Lab parser order and canonical policy order.
    lab_names = list(env.robot.data.joint_names)
    assert set(lab_names) == set(JOINT_NAMES_CANONICAL)
    env._perm_canon_to_lab = torch.tensor(
        [JOINT_NAMES_CANONICAL.index(n) for n in lab_names],
        device=env.device, dtype=torch.long,
    )
    env._perm_lab_to_canon = torch.tensor(
        [lab_names.index(n) for n in JOINT_NAMES_CANONICAL],
        device=env.device, dtype=torch.long,
    )

    limits = env.robot.data.joint_pos_limits  # (N, num_joints, 2), Lab order

    # Canonical-order limits for normalizing joint_pos observations.
    env._joint_lower_canon = limits[0, :, 0][env._perm_lab_to_canon]  # (29,)
    env._joint_upper_canon = limits[0, :, 1][env._perm_lab_to_canon]  # (29,)

    # Lab-order limits for action target clamping.
    env._arm_lower = limits[:, env._arm_joint_ids, 0]
    env._arm_upper = limits[:, env._arm_joint_ids, 1]
    env._hand_lower = limits[:, env._hand_joint_ids, 0]
    env._hand_upper = limits[:, env._hand_joint_ids, 1]

    # --- Action target buffers  ---
    action_space = env.cfg.action_space
    env._cur_targets = torch.zeros(env.num_envs, action_space, device=env.device)
    env._prev_targets = torch.zeros(env.num_envs, action_space, device=env.device)

    # --- Keypoint offsets in object local frame ---
    corners = torch.tensor(
        KEYPOINT_CORNERS, device=env.device, dtype=torch.float32
    )  # (4, 3)

    env._keypoint_offsets = (
        corners.unsqueeze(0)
        * (env._object_scale_per_env * rew.object_base_size * rew.keypoint_scale * 0.5).unsqueeze(1)
    )  # (N, 4, 3)

    # Fixed-size reward keypoints follow legacy: fixed_size * keypoint_scale / 2.
    env._keypoint_offsets_fixed = (
        corners
        * (0.5 * rew.keypoint_scale * torch.tensor(rew.fixed_size, device=env.device)).unsqueeze(0)
    ).unsqueeze(0).expand(env.num_envs, -1, -1).contiguous()

    # --- Per-env DR priors (re-sampled on reset; seeded once here) ---
    lo, hi = dr.object_scale_noise_multiplier_range
    env._object_scale_multiplier = torch.empty(
        env.num_envs, 3, device=env.device
    ).uniform_(lo, hi)

    # --- Reward / termination trackers  ---
    # whether the object is lifted
    env._lifted_object = torch.zeros(
        env.num_envs, dtype=torch.bool, device=env.device
    )
    # max lift height above object_init_z reached so far in the current episode (for delta lifting reward)
    env._max_object_lift_z = torch.zeros(
        env.num_envs, dtype=torch.float32, device=env.device
    )
    # best grasp score reached so far in the current episode (for potential-based cAMP shaping)
    env._max_grasp_score = torch.zeros(
        env.num_envs, dtype=torch.float32, device=env.device
    )
    # most recent grasp score per env (for soft bonus_rew scaling)
    env._latest_grasp_score = torch.zeros(
        env.num_envs, dtype=torch.float32, device=env.device
    )
    # the maximum distance between the object and the goal since the last goal reset
    env._closest_keypoint_max_dist = torch.full(
        (env.num_envs,), -1.0, device=env.device
    )
    # the minimum distance between a fingertip and the object since the last goal reset
    env._closest_fingertip_dist = torch.full(
        (env.num_envs, NUM_FINGERTIPS), -1.0, device=env.device
    )
    # the number of succeesses in the current episode
    env._successes = torch.zeros(
        env.num_envs, dtype=torch.long, device=env.device
    )
    # the number of consecutive steps that the object is near the goal
    env._near_goal_steps = torch.zeros(
        env.num_envs, dtype=torch.long, device=env.device
    )

    # --- Tolerance / grasp-score curriculum state ---
    env._current_success_tolerance: float = env.cfg.termination.success_tolerance
    start_thr = float(getattr(env.cfg.termination, "grasp_score_threshold_start", 0.0))
    env._current_grasp_score_threshold: float = start_thr
    cats = getattr(env, "_asset_categories", None)
    num_cats = len(cats) if cats else 1
    env._current_success_tolerance_per_cat = torch.full(
        (num_cats,), float(env.cfg.termination.success_tolerance), dtype=torch.float32, device=env.device
    )
    env._current_grasp_score_threshold_per_cat = torch.full(
        (num_cats,), start_thr, dtype=torch.float32, device=env.device
    )
    init_by_cat_spec = str(
        getattr(env.cfg.termination, "grasp_score_threshold_init_by_cat", "") or ""
    ).strip()
    if init_by_cat_spec and cats:
        import json
        from pathlib import Path

        spec_path = Path(init_by_cat_spec)
        mapping = (
            json.loads(spec_path.read_text())
            if spec_path.is_file()
            else json.loads(init_by_cat_spec)
        )
        for cid, cname in enumerate(cats):
            if cname in mapping:
                env._current_grasp_score_threshold_per_cat[cid] = float(mapping[cname])
        env._current_grasp_score_threshold = float(
            env._current_grasp_score_threshold_per_cat.mean().item()
        )
        print(
            "[grasp_score_curr] Restored per-cat thresholds: "
            + ", ".join(
                f"{c}={env._current_grasp_score_threshold_per_cat[i].item():.2f}"
                for i, c in enumerate(cats)
            ),
            flush=True,
        )
    env._last_curriculum_update_per_cat = [0] * num_cats
    env._prev_episode_successes = torch.zeros(
        env.num_envs, dtype=torch.long, device=env.device
    )
    env._prev_episode_ref_ids = torch.zeros(
        env.num_envs, dtype=torch.long, device=env.device
    )
    env._frame_counter: int = 0
    env._last_curriculum_update: int = 0

    # --- Object lifted-reward reference z (updated on each _reset_object_pose) ---
    init_z = env.cfg.reset.table_reset_z + env.cfg.reset.table_object_z_offset
    env._object_init_z = torch.full(
        (env.num_envs,), init_z, device=env.device
    )

    # --- Per-env table surface z (randomized in _reset_table_pose) ---
    env._table_z_per_env = torch.full(
        (env.num_envs,), env.cfg.reset.table_reset_z, device=env.device
    )

    # --- DR rolling buffers ---
    env._object_state_queue = torch.zeros(
        env.num_envs,
        max(1, dr.object_state_delay_max),
        13,  # pos(3) + quat(4) + lin_vel(3) + ang_vel(3)
        device=env.device,
    )
    env._obs_queue = torch.zeros(
        env.num_envs,
        max(1, dr.obs_delay_max),
        env.cfg.observation_space,
        device=env.device,
    )
    env._action_queue = torch.zeros(
        env.num_envs,
        max(1, dr.action_delay_max),
        action_space,
        device=env.device,
    )

    # --- Wrench DR state (Phase C/D) ---
    env._random_force_prob = sample_log_uniform(
        dr.force_prob_range, env.num_envs
    ).to(env.device)
    env._random_torque_prob = sample_log_uniform(
        dr.torque_prob_range, env.num_envs
    ).to(env.device)
    env._object_forces = torch.zeros(env.num_envs, 1, 3, device=env.device)
    env._object_torques = torch.zeros(env.num_envs, 1, 3, device=env.device)
    env._object_mass = env.object.data.default_mass[:, 0:1].to(env.device)  # (N, 1)

    # --- Step-shared caches populated by compute_intermediate_values (Phase F) ---
    env._keypoints_max_dist = torch.zeros(env.num_envs, device=env.device)
    env._curr_fingertip_distances = torch.zeros(
        env.num_envs, NUM_FINGERTIPS, device=env.device
    )
    env._pos_near_goal = torch.zeros(
        env.num_envs, dtype=torch.bool, device=env.device
    )
    env._near_goal = torch.zeros(
        env.num_envs, dtype=torch.bool, device=env.device
    )
    env._is_success = torch.zeros(
        env.num_envs, dtype=torch.bool, device=env.device
    )

    # --- Fixed-trajectory pool (trajectory_count ablation) ---
    # Loaded once at init from the JSON file. Different runs share the same
    # file and pick the first N via cfg.reset.fixed_trajectory_count
    # (0 = take all). Empty filename = ablation disabled (baseline path).
    if env.cfg.reset.fixed_trajectory_file:
        path = Path(env.cfg.reset.fixed_trajectory_file)
        with open(path) as f:
            payload = json.load(f)
        all_pos = torch.tensor(payload["pos"], device=env.device, dtype=torch.float32)
        all_quat = torch.tensor(payload["quat_wxyz"], device=env.device, dtype=torch.float32)
        n_total = all_pos.shape[0]
        n_take = env.cfg.reset.fixed_trajectory_count or n_total
        if n_take > n_total:
            raise ValueError(
                f"fixed_trajectory_count={n_take} exceeds pool size {n_total} in {path}"
            )
        env._fixed_traj_pos = all_pos[:n_take].contiguous()    # (N, K, 3)
        env._fixed_traj_quat = all_quat[:n_take].contiguous()  # (N, K, 4)
        env._traj_id = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        env._traj_step = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    if getattr(env.cfg.reset, "human_like_goals", False):
        H = int(env.cfg.reset.human_like_goal_horizon)
        env._human_traj_pos = torch.zeros(env.num_envs, H, 3, device=env.device)
        env._human_traj_quat = torch.zeros(env.num_envs, H, 4, device=env.device)
        env._human_traj_quat[..., 0] = 1.0
        env._human_traj_step = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    if getattr(env.cfg.reset, "bounded_random_6d_goals", False):
        K_b = max(int(env.cfg.termination.max_consecutive_successes), 1)
        env._bounded_traj_pos = torch.zeros(env.num_envs, K_b, 3, device=env.device)
        env._bounded_traj_quat = torch.zeros(env.num_envs, K_b, 4, device=env.device)
        env._bounded_traj_quat[..., 0] = 1.0
        env._bounded_traj_step = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    # set the reward buffer to 0
    env.reward_buf = torch.zeros(env.num_envs, device=env.device)


def _randomize_robot_dof_state(env, env_ids: torch.Tensor) -> None:
    """Reset DOF state and seed previous targets from the reset pose."""
    cfg = env.cfg.reset
    default_pos = env.robot.data.default_joint_pos[env_ids]  # (n, num_dofs)
    lower = env.robot.data.joint_pos_limits[env_ids, :, 0]
    upper = env.robot.data.joint_pos_limits[env_ids, :, 1]

    reset_scale = torch.zeros_like(default_pos)
    reset_scale[:, env._arm_joint_ids] = cfg.reset_dof_pos_random_interval_arm
    reset_scale[:, env._hand_joint_ids] = cfg.reset_dof_pos_random_interval_fingers

    sampled_pos = lower + (upper - lower) * torch.rand_like(default_pos)
    joint_pos = torch.lerp(default_pos, sampled_pos, reset_scale).clamp(lower, upper)
    joint_vel = torch.empty_like(default_pos).uniform_(
        -cfg.reset_dof_vel_random_interval,
        cfg.reset_dof_vel_random_interval,
    )

    env.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
    env._prev_targets[env_ids] = joint_pos
    env._cur_targets[env_ids] = joint_pos


def _reset_table_pose(env, env_ids: torch.Tensor) -> None:
    """Randomize the table's pose per env and write the new transform.

    Z position is required (the policy uses `_table_z_per_env` to set the
    object init height). XY position and yaw are gated on
    `table_reset_xy_range_m` / `table_reset_yaw_range_deg` — default ranges
    are zero so this is a no-op for runs that don't opt in.
    """
    cfg = env.cfg.reset
    n = env_ids.numel()
    env_origins = env.scene.env_origins[env_ids]

    dz = torch.empty(n, device=env.device).uniform_(
        -cfg.table_reset_z_range, cfg.table_reset_z_range
    )
    table_z = cfg.table_reset_z + dz
    env._table_z_per_env[env_ids] = table_z

    pos_local = torch.zeros(n, 3, device=env.device)
    pos_local[:, 2] = table_z

    # XY position noise — per-env independent uniform half-widths.
    xy_range = tuple(float(v) for v in cfg.table_reset_xy_range_m)
    if xy_range[0] > 0.0 or xy_range[1] > 0.0:
        rx = torch.empty(n, device=env.device).uniform_(-xy_range[0], xy_range[0])
        ry = torch.empty(n, device=env.device).uniform_(-xy_range[1], xy_range[1])
        pos_local[:, 0] = rx
        pos_local[:, 1] = ry

    # Yaw noise — sample uniform [-r, r] degrees, build a z-axis rotation quat.
    yaw_range_deg = float(cfg.table_reset_yaw_range_deg)
    if yaw_range_deg > 0.0:
        yaw_rad = (
            torch.empty(n, device=env.device).uniform_(-1.0, 1.0)
            * yaw_range_deg * (torch.pi / 180.0)
        )
        half = yaw_rad * 0.5
        w = torch.cos(half)
        z = torch.sin(half)
        quat = torch.stack([w, torch.zeros_like(w), torch.zeros_like(w), z], dim=-1)
    else:
        quat = torch.tensor(
            [1.0, 0.0, 0.0, 0.0], device=env.device, dtype=torch.float32
        ).unsqueeze(0).expand(n, -1)

    pose = torch.cat([pos_local + env_origins, quat], dim=-1)
    env.table.write_root_pose_to_sim(pose, env_ids=env_ids)

def _left_hand_base_yaw_rad(env, env_ids: torch.Tensor) -> torch.Tensor:
    """Return per-env left-hand comfortable base yaw (rad) aligning each asset's a_hat with u_lat."""
    cfg = env.cfg.reset
    center_rad = float(getattr(cfg, "object_init_yaw_center_deg", -150.0)) * (math.pi / 180.0)
    base = torch.full((env_ids.numel(),), center_rad, device=env.device, dtype=torch.float32)
    scorers_by_cat = getattr(env, "_grasp_scorers_by_cat", None)
    cat_ids_per_asset = getattr(
        env, "_grasp_asset_cat_ids", getattr(env, "_asset_category_ids", None)
    )
    asset_idx_all = getattr(env, "_object_asset_index_per_env", None)
    if scorers_by_cat and asset_idx_all is not None:
        if getattr(env, "_grasp_multi_mode", False) and getattr(env, "_grasp_env_ref_ids", None) is not None:
            gids = env._grasp_env_ref_ids[env_ids]
        elif cat_ids_per_asset is not None:
            gids = cat_ids_per_asset[asset_idx_all[env_ids]]
        else:
            gids = None
        if gids is not None:
            for cid, sc in scorers_by_cat.items():
                # Only flip +pi when strongly reversed (< -0.35), avoiding boundary jitter near 0
                if sc is not None and getattr(sc, "ref_ori_lat", 0.0) < -0.35:
                    base = torch.where(gids == cid, base + math.pi, base)
    # Per-env dynamic local axis (intent-agnostic dual-mask single-ref pool)
    env_lax = getattr(env, "_grasp_env_lax_3", None)
    if env_lax is not None:
        lax = env_lax[env_ids]  # (n, 3)
        valid_l = torch.norm(lax[:, :2], dim=-1) > 1e-3
        yaw_l = torch.where(valid_l, torch.atan2(lax[:, 1], lax[:, 0]), torch.zeros_like(base))
        return base - yaw_l
    # Subtract each asset's (or active ref's) local a_hat XY yaw so world a_hat aligns with center_rad
    ref_lax_table = getattr(env, "_grasp_ref_local_axis_per_asset", None)
    if (
        getattr(env, "_grasp_multi_mode", False)
        and ref_lax_table is not None
        and getattr(env, "_grasp_env_ref_ids", None) is not None
        and asset_idx_all is not None
    ):
        rids = env._grasp_env_ref_ids[env_ids]
        aids = asset_idx_all[env_ids]
        lax = ref_lax_table[rids, aids]  # (n, 3)
        valid_l = torch.norm(lax[:, :2], dim=-1) > 1e-3
        yaw_l = torch.where(valid_l, torch.atan2(lax[:, 1], lax[:, 0]), torch.zeros_like(base))
        return base - yaw_l
    clouds = getattr(env, "_asset_clouds", None)
    if clouds is not None and asset_idx_all is not None:
        ahat_yaw = getattr(env, "_asset_ahat_yaw_rad", None)
        if ahat_yaw is None:
            pts = clouds["points"].to(device=env.device, dtype=torch.float32)       # (A, M, 3)
            aff = clouds["afford_mask"].to(device=env.device, dtype=torch.float32)  # (A, M)
            aff_m = (aff > 0.5).float().unsqueeze(-1)
            oth_m = (aff <= 0.5).float().unsqueeze(-1)
            has_both = (aff_m.sum(dim=1).squeeze(-1) > 0) & (oth_m.sum(dim=1).squeeze(-1) > 0)
            c_aff = (pts * aff_m).sum(dim=1) / aff_m.sum(dim=1).clamp_min(1.0)
            c_oth = (pts * oth_m).sum(dim=1) / oth_m.sum(dim=1).clamp_min(1.0)
            ahat = c_oth - c_aff
            if "local_axis" in clouds:
                lax = clouds["local_axis"].to(device=env.device, dtype=torch.float32)
                valid_l = torch.norm(lax, dim=-1) > 1e-3
                ahat = torch.where(valid_l.unsqueeze(-1), lax, ahat)
                has_both = has_both | valid_l
            ahat_yaw = torch.where(
                has_both,
                torch.atan2(ahat[:, 1], ahat[:, 0]),
                torch.zeros(pts.shape[0], device=env.device, dtype=torch.float32),
            )
            env._asset_ahat_yaw_rad = ahat_yaw
        base = base - ahat_yaw[asset_idx_all[env_ids]]
    return base


def _reset_object_pose(env, env_ids: torch.Tensor) -> None:
    """Reset object pose and lifted-reward reference height."""
    cfg = env.cfg.reset
    n = env_ids.numel()
    env_origins = env.scene.env_origins[env_ids]

    if cfg.fixed_start_pose is not None:
        fixed = torch.as_tensor(cfg.fixed_start_pose, device=env.device, dtype=torch.float32)
        pos_local = fixed[:3].unsqueeze(0).expand(n, -1)
        quat = fixed[3:].unsqueeze(0).expand(n, -1)
    elif getattr(env, "_asset_init_z_offset", None) is not None and (
        getattr(cfg, "human_like_goals", False) or getattr(cfg, "bounded_random_6d_goals", False)
    ):
        # Rest tool flat on the table (canonical Z is thinnest axis; table top is table_z + 0.15m)
        noise = torch.empty(n, 3, device=env.device).uniform_(-1.0, 1.0)
        asset_idx = env._object_asset_index_per_env[env_ids]
        z_off = env._asset_init_z_offset[asset_idx]
        pos_local = torch.stack(
            (
                noise[:, 0] * cfg.reset_position_noise_x,
                noise[:, 1] * cfg.reset_position_noise_y,
                env._table_z_per_env[env_ids] + 0.15 + z_off + 0.01 + noise[:, 2].abs() * 0.01,
            ),
            dim=-1,
        )
        # Random yaw centered on left-hand comfortable forward grasp ([-210, -90] deg; +180 for ref_ori_lat < 0)
        base_yaw = _left_hand_base_yaw_rad(env, env_ids)
        yaw_half = float(getattr(cfg, "object_init_yaw_range_deg", 60.0)) * (math.pi / 180.0)
        yaw = base_yaw + torch.empty(n, device=env.device).uniform_(-yaw_half, yaw_half)
        quat = torch.stack(
            [torch.cos(yaw * 0.5), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw * 0.5)],
            dim=-1,
        )
    else:
        noise = torch.empty(n, 3, device=env.device).uniform_(-1.0, 1.0)
        pos_local = torch.stack(
            (
                noise[:, 0] * cfg.reset_position_noise_x,
                noise[:, 1] * cfg.reset_position_noise_y,
                env._table_z_per_env[env_ids]
                + cfg.table_object_z_offset
                + noise[:, 2] * cfg.reset_position_noise_z,
            ),
            dim=-1,
        )
        quat = random_orientation(n, device=env.device)

    pose = torch.cat([pos_local + env_origins, quat], dim=-1)
    env.object.write_root_pose_to_sim(pose, env_ids=env_ids)
    env.object.write_root_velocity_to_sim(
        torch.zeros(n, 6, device=env.device), env_ids=env_ids
    )

    env._object_init_z[env_ids] = pos_local[:, 2]


def _reset_goal_pose(env, env_ids: torch.Tensor, mode: str) -> None:
    """Resample the goal pose and write it to GoalViz."""
    cfg = env.cfg.reset
    n = env_ids.numel()
    env_origins = env.scene.env_origins[env_ids]

    if cfg.fixed_goal_pose is not None:
        fixed = torch.as_tensor(cfg.fixed_goal_pose, device=env.device, dtype=torch.float32)
        new_pos_local = fixed[:3].unsqueeze(0).expand(n, -1)
        new_quat = fixed[3:].unsqueeze(0).expand(n, -1)
        pose = torch.cat([new_pos_local + env_origins, new_quat], dim=-1)
        env.goal_viz.write_root_pose_to_sim(pose, env_ids=env_ids)
        return

    # Fixed-trajectory ablation: ignore goal_sampling_type, draw from the
    # pre-loaded pool. mode acts as the "hard reset vs intra-episode" signal:
    #   "absolute" → fresh episode → pick new traj_id, reset step to 0
    #   anything else → intra-episode goal-hit → advance step
    # The K-th success briefly calls this with step=K (out of bounds) before
    # max_consecutive_successes terminates the episode; the clamp keeps the
    # lookup safe — the goal we write is then immediately overwritten by the
    # full reset.
    if cfg.fixed_trajectory_file:
        K = env._fixed_traj_pos.shape[1]
        if mode == "absolute":
            n_traj = env._fixed_traj_pos.shape[0]
            env._traj_id[env_ids] = torch.randint(
                0, n_traj, (n,), device=env.device, dtype=torch.long,
            )
            env._traj_step[env_ids] = 0
        else:
            env._traj_step[env_ids] = env._traj_step[env_ids] + 1

        traj_id = env._traj_id[env_ids]
        step_clamped = env._traj_step[env_ids].clamp(max=K - 1)
        new_pos_local = env._fixed_traj_pos[traj_id, step_clamped]
        new_quat = env._fixed_traj_quat[traj_id, step_clamped]
        pose = torch.cat([new_pos_local + env_origins, new_quat], dim=-1)
        env.goal_viz.write_root_pose_to_sim(pose, env_ids=env_ids)
        return

    if getattr(cfg, "bounded_random_6d_goals", False):
        K_b = env._bounded_traj_pos.shape[1]
        if mode == "absolute":
            t_pos, t_quat = sample_bounded_random_6d_trajectories(
                n_envs=n,
                num_steps=K_b,
                mins=cfg.target_volume_mins,
                maxs=cfg.target_volume_maxs,
                min_step_m=float(getattr(cfg, "bounded_random_min_step_m", 0.07)),
                max_step_m=float(getattr(cfg, "bounded_random_max_step_m", 0.12)),
                yaw_range_deg=float(getattr(cfg, "bounded_random_yaw_range_deg", 45.0)),
                pitch_roll_range_deg=float(getattr(cfg, "bounded_random_pitch_roll_range_deg", 30.0)),
                min_rot_step_deg=float(getattr(cfg, "bounded_random_min_rot_step_deg", 8.0)),
                max_rot_step_deg=float(getattr(cfg, "bounded_random_max_rot_step_deg", 25.0)),
                base_yaw_rad=_left_hand_base_yaw_rad(env, env_ids),
                device=env.device,
            )
            env._bounded_traj_pos[env_ids] = t_pos
            env._bounded_traj_quat[env_ids] = t_quat
            env._bounded_traj_step[env_ids] = 0
        else:
            env._bounded_traj_step[env_ids] = (env._bounded_traj_step[env_ids] + 1).clamp(max=K_b - 1)
        step_idx = env._bounded_traj_step[env_ids]
        new_pos_local = env._bounded_traj_pos[env_ids, step_idx]
        new_quat = env._bounded_traj_quat[env_ids, step_idx]
        pose = torch.cat([new_pos_local + env_origins, new_quat], dim=-1)
        env.goal_viz.write_root_pose_to_sim(pose, env_ids=env_ids)
        return

    if getattr(cfg, "human_like_goals", False):
        H = env._human_traj_pos.shape[1]
        if mode == "absolute":
            if getattr(env, "_asset_category_ids", None) is not None:
                cids = env._asset_category_ids[env._object_asset_index_per_env[env_ids]]
                cats = env._asset_categories
            else:
                cids = torch.zeros(n, dtype=torch.long, device=env.device)
                cats = ["hammer"]
            t_pos, t_quat = sample_human_like_trajectories(
                category_ids=cids,
                categories=cats,
                num_steps=H,
                mins=cfg.target_volume_mins,
                maxs=cfg.target_volume_maxs,
                yaw_range_deg=float(cfg.human_like_yaw_range_deg),
                scale_range=tuple(float(x) for x in cfg.human_like_scale_range),
                device=env.device,
                base_yaw_rad=_left_hand_base_yaw_rad(env, env_ids),
            )
            env._human_traj_pos[env_ids] = t_pos
            env._human_traj_quat[env_ids] = t_quat
            env._human_traj_step[env_ids] = 0
        else:
            env._human_traj_step[env_ids] = (env._human_traj_step[env_ids] + 1) % H
        step_idx = env._human_traj_step[env_ids]
        new_pos_local = env._human_traj_pos[env_ids, step_idx]
        new_quat = env._human_traj_quat[env_ids, step_idx]
        pose = torch.cat([new_pos_local + env_origins, new_quat], dim=-1)
        env.goal_viz.write_root_pose_to_sim(pose, env_ids=env_ids)
        return

    if mode == "delta":
        prev_pos_local = env.goal_viz.data.root_pos_w[env_ids] - env_origins
        prev_quat = env.goal_viz.data.root_quat_w[env_ids]
        new_pos_local, new_quat = sample_delta_goal_pose(
            prev_pos=prev_pos_local,
            prev_quat_wxyz=prev_quat,
            delta_distance=cfg.delta_goal_distance,
            delta_rotation_degrees=cfg.delta_rotation_degrees,
            mins=cfg.target_volume_mins,
            maxs=cfg.target_volume_maxs,
            scale=cfg.target_volume_region_scale,
        )
    elif mode == "absolute":
        new_pos_local, new_quat = sample_absolute_goal_pose(
            mins=cfg.target_volume_mins,
            maxs=cfg.target_volume_maxs,
            scale=cfg.target_volume_region_scale,
            n_envs=n,
            device=env.device,
        )
    else:
        raise ValueError(f"unknown goal sampling mode: {mode}")

    pose = torch.cat([new_pos_local + env_origins, new_quat], dim=-1)
    env.goal_viz.write_root_pose_to_sim(pose, env_ids=env_ids)


def _clear_goal_trackers(env, env_ids: torch.Tensor) -> None:
    env._closest_keypoint_max_dist[env_ids] = -1.0
    env._closest_fingertip_dist[env_ids] = -1.0
    env._near_goal_steps[env_ids] = 0


def reset_goal_trackers(env, env_ids: torch.Tensor) -> None:
    """Clear per-goal trackers and sample the next goal."""
    _clear_goal_trackers(env, env_ids)
    _reset_goal_pose(env, env_ids, mode=env.cfg.reset.goal_sampling_type)


def reset_env_state(env, env_ids: torch.Tensor) -> None:
    """Full per-env reset after ``super()._reset_idx``."""
    n = env_ids.numel()

    env._prev_episode_successes[env_ids] = env._successes[env_ids]
    if getattr(env, "_grasp_env_ref_ids", None) is not None and hasattr(env, "_prev_episode_ref_ids"):
        env._prev_episode_ref_ids[env_ids] = env._grasp_env_ref_ids[env_ids]
    if getattr(env, "_grasp_multi_mode", False) or getattr(env, "_grasp_env_ref_61d", None) is not None:
        from .grasp_score_utils import sample_env_ref_ids

        sample_env_ref_ids(env, env_ids, fixed_mode_idx=getattr(env, "_force_multi_ref_mode_idx", None))

    _randomize_robot_dof_state(env, env_ids)
    _reset_table_pose(env, env_ids)
    _reset_object_pose(env, env_ids)
    _reset_goal_pose(env, env_ids, mode="absolute")  # full reset → always absolute

    _clear_goal_trackers(env, env_ids)
    env._lifted_object[env_ids] = False
    env._max_object_lift_z[env_ids] = 0.0
    if hasattr(env, "_max_grasp_score"):
        env._max_grasp_score[env_ids] = 0.0
    if hasattr(env, "_latest_grasp_score"):
        env._latest_grasp_score[env_ids] = 0.0
    env._successes[env_ids] = 0

    env._action_queue[env_ids] = 0.0
    env._obs_queue[env_ids] = 0.0
    env._object_state_queue[env_ids] = 0.0
    for queue_name in ("_student_camera_queue", "_student_obs_queue"):
        if hasattr(env, queue_name):
            getattr(env, queue_name)[env_ids] = 0.0
    env._object_forces[env_ids] = 0.0
    env._object_torques[env_ids] = 0.0

    dr = env.cfg.domain_randomization
    env._random_force_prob[env_ids] = sample_log_uniform(
        dr.force_prob_range, n
    ).to(env.device)
    env._random_torque_prob[env_ids] = sample_log_uniform(
        dr.torque_prob_range, n
    ).to(env.device)
    lo, hi = dr.object_scale_noise_multiplier_range
    env._object_scale_multiplier[env_ids] = torch.empty(
        n, 3, device=env.device
    ).uniform_(lo, hi)

    # Camera pose randomization (no-op when cfg.student_obs.use_camera_pose_rand is False).
    from .scene_utils import _apply_camera_pose_rand_at_reset
    _apply_camera_pose_rand_at_reset(env, env_ids)


__all__ = [
    "allocate_state_buffers",
    "reset_env_state",
    "reset_goal_trackers",
]
