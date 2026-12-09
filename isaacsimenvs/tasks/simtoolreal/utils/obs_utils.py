"""Observation assembly and step-shared geometry caches for SimToolReal."""

from __future__ import annotations

import math

import torch

from isaaclab.utils.math import convert_quat, quat_apply, quat_from_angle_axis, quat_mul


# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------


NUM_JOINTS: int = 29
NUM_FINGERTIPS: int = 5
NUM_KEYPOINTS: int = 4

# Policy was trained against the palm center, not the raw wrist body.
PALM_CENTER_OFFSET: tuple[float, float, float] = (-0.0, -0.02, 0.16)

# Shift fingertip body origins to the approximate pad centers.
FINGERTIP_OFFSET: tuple[float, float, float] = (0.02, 0.002, 0.0)

# Object-frame keypoint corners before scaling.
KEYPOINT_CORNERS: tuple[tuple[int, int, int], ...] = (
    (1, 1, 1),
    (1, 1, -1),
    (-1, -1, 1),
    (-1, -1, -1),
)

OBS_FIELD_SIZES: dict[str, int] = {
    "joint_pos": NUM_JOINTS,
    "joint_vel": NUM_JOINTS,
    "prev_action_targets": NUM_JOINTS,
    "palm_pos": 3,
    "palm_rot": 4,
    "palm_vel": 6,
    "object_rot": 4,
    "object_vel": 6,
    "fingertip_pos_rel_palm": 3 * NUM_FINGERTIPS,  # 15
    "keypoints_rel_palm": 3 * NUM_KEYPOINTS,  # 12
    "keypoints_rel_goal": 3 * NUM_KEYPOINTS,  # 12
    "object_scales": 3,
    "closest_keypoint_max_dist": 1,
    "closest_fingertip_dist": NUM_FINGERTIPS,  # 5
    "lifted_object": 1,
    "progress": 1,
    "successes": 1,
    "reward": 1,
    "palm_rot_in_obj": 9,  # R_obj^T @ R_palm flattened (same canonical frame as ref R_palm_canon)
    "grasp_ref_feat": 39,  # 39D legacy or 61D pure-geometry (resolved in compute_obs_dim)
    "object_pointcloud": 128 * 8,  # 1024 (8D) or 1408 (11D with normals; resolved in compute_obs_dim)
}


def _compute_asset_s_ax(
    pts: torch.Tensor,
    aff: torch.Tensor,
    local_axis: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute per-point normalized 1D functional-axis coordinate s_ax in (A, M, 1).
    Matches invariant_scorer.py: axis = local_axis if provided else normalize(mean_other - mean_afford),
    normalized by the 5%-95% affordance span (defaults to 0.5 when no axis is defined).
    """
    aff_bool = aff.squeeze(-1) > 0.5  # (A, M)
    oth_bool = ~aff_bool
    aff_cnt = aff_bool.sum(dim=-1)
    oth_cnt = oth_bool.sum(dim=-1)
    has_axis = (aff_cnt > 4) & (oth_cnt > 4)

    aff_f = aff_bool.float().unsqueeze(-1)
    oth_f = oth_bool.float().unsqueeze(-1)
    aff_mean = (pts * aff_f).sum(dim=1) / aff_cnt.clamp(min=1).float().unsqueeze(-1)
    oth_mean = (pts * oth_f).sum(dim=1) / oth_cnt.clamp(min=1).float().unsqueeze(-1)
    axis_v = oth_mean - aff_mean
    axis_norm = torch.norm(axis_v, dim=-1)
    has_axis = has_axis & (axis_norm > 1e-3)
    a_hat = axis_v / axis_norm.clamp(min=1e-6).unsqueeze(-1)  # (A, 3)
    if local_axis is not None:
        ov = local_axis.to(device=pts.device, dtype=pts.dtype)
        ov_norm = torch.norm(ov, dim=-1)
        valid_ov = (aff_cnt > 4) & (ov_norm > 1e-3)
        ov_unit = ov / ov_norm.clamp(min=1e-6).unsqueeze(-1)
        a_hat = torch.where(valid_ov.unsqueeze(-1), ov_unit, a_hat)
        has_axis = has_axis | valid_ov

    proj = (pts * a_hat.unsqueeze(1)).sum(dim=-1)  # (A, M)
    big = 1e6
    proj_min = proj.masked_fill(~aff_bool, big).min(dim=-1).values
    proj_max = proj.masked_fill(~aff_bool, -big).max(dim=-1).values
    raw_span = (proj_max - proj_min).clamp(min=0.02)
    p_lo = proj_min + 0.05 * raw_span
    p_hi = proj_max - 0.05 * raw_span
    span = (p_hi - p_lo).clamp(min=0.02)
    s_ax = ((proj - p_lo.unsqueeze(-1)) / span.unsqueeze(-1)).clamp(-1.0, 2.0)
    s_ax = torch.where(has_axis.unsqueeze(-1), s_ax, torch.full_like(s_ax, 0.5))
    return s_ax.unsqueeze(-1).contiguous()


def _ensure_obs_pointcloud_buffers(env) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lazily prepare (A, 128, 3) local points & normals, (A, 128, 1) or (R, A, 128, 1) affordance masks, and s_ax on GPU."""
    pts = getattr(env, "_obs_asset_pts", None)
    nrm = getattr(env, "_obs_asset_nrm", None)
    aff = getattr(env, "_obs_asset_afford", None)
    sax = getattr(env, "_obs_asset_s_ax", None)
    if pts is not None and nrm is not None and aff is not None and sax is not None:
        return pts, nrm, aff, sax
    n_pts = 128
    clouds = getattr(env, "_asset_clouds", None)
    idx = None
    if clouds is not None:
        raw_pts = clouds["points"]       # (A, M, 3)
        raw_aff = clouds["afford_mask"]  # (A, M)
        m = raw_pts.shape[1]
        idx = torch.linspace(0, m - 1, n_pts).long()
        pts = raw_pts[:, idx].to(device=env.device, dtype=torch.float32).contiguous()
        if "normals" in clouds:
            nrm = clouds["normals"][:, idx].to(device=env.device, dtype=torch.float32).contiguous()
            nrm = torch.nn.functional.normalize(nrm, dim=-1)
        else:
            nrm = torch.zeros_like(pts)
            nrm[..., 2] = 1.0
        aff = raw_aff[:, idx].unsqueeze(-1).to(device=env.device, dtype=torch.float32).contiguous()
    else:
        # Fallback for procedural / single-URDF eval: sample 128 pts from each URDF
        import trimesh, numpy as np, xml.etree.ElementTree as ET
        from pathlib import Path
        all_p, all_n, all_a = [], [], []
        for upath in env._object_urdf_paths:
            u = Path(upath)
            tree = ET.parse(u)
            meshes = []
            for m_el in tree.findall(".//visual/geometry/mesh") or tree.findall(".//collision/geometry/mesh"):
                fn = m_el.get("filename")
                if fn:
                    mp = u.parent / fn
                    if mp.exists():
                        meshes.append(trimesh.load(mp, force="mesh", process=False))
            if meshes:
                comb = trimesh.util.concatenate(meshes)
                sp, fi = trimesh.sample.sample_surface(comb, n_pts)
                sp = np.asarray(sp, dtype=np.float32)
                sn = np.asarray(comb.face_normals[fi], dtype=np.float32)
            else:
                sp = np.zeros((n_pts, 3), dtype=np.float32)
                sn = np.zeros((n_pts, 3), dtype=np.float32)
                sn[:, 2] = 1.0
            all_p.append(sp)
            all_n.append(sn)
            # Heuristic affordance: x <= 0 is handle in canonical/DexToolBench frame
            all_a.append((sp[:, 0] <= 0.0).astype(np.float32)[:, None])
        pts = torch.from_numpy(np.stack(all_p)).to(device=env.device, dtype=torch.float32).contiguous()
        nrm = torch.nn.functional.normalize(
            torch.from_numpy(np.stack(all_n)).to(device=env.device, dtype=torch.float32).contiguous(),
            dim=-1,
        )
        aff = torch.from_numpy(np.stack(all_a)).to(device=env.device, dtype=torch.float32).contiguous()
    local_ax = clouds.get("local_axis") if clouds is not None else None
    sax = _compute_asset_s_ax(pts, aff, local_axis=local_ax)
    if getattr(env, "_grasp_multi_mode", False) and getattr(env, "_grasp_ref_aff_per_asset", None) is not None and idx is not None:
        ref_aff_sub = env._grasp_ref_aff_per_asset[:, :, idx.to(env.device)].unsqueeze(-1).contiguous()  # (R, A, 128, 1)
        ref_lax_all = getattr(env, "_grasp_ref_local_axis_per_asset", None)
        sax_list = []
        for r_i in range(ref_aff_sub.shape[0]):
            rlax = ref_lax_all[r_i] if ref_lax_all is not None else local_ax
            sax_list.append(_compute_asset_s_ax(pts, ref_aff_sub[r_i], local_axis=rlax))
        env._obs_ref_afford = ref_aff_sub
        env._obs_ref_s_ax = torch.stack(sax_list, dim=0).contiguous()  # (R, A, 128, 1)
    else:
        env._obs_ref_afford = None
        env._obs_ref_s_ax = None
    env._obs_asset_pts = pts
    env._obs_asset_nrm = nrm
    env._obs_asset_afford = aff
    env._obs_asset_s_ax = sax
    return pts, nrm, aff, sax


def _env_pointcloud_local_attrs(env) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-env (local_pts, local_nrm, aff_mask, s_ax) each shaped (N, 128, *), conditioned on active ref_id."""
    asset_pts, asset_nrm, asset_aff, asset_sax = _ensure_obs_pointcloud_buffers(env)
    aidx = env._object_asset_index_per_env
    local_pts = asset_pts[aidx]
    local_nrm = asset_nrm[aidx]
    env_aff = getattr(env, "_grasp_env_aff_128", None)
    env_sax = getattr(env, "_grasp_env_s_ax_128", None)
    if env_aff is not None and env_sax is not None:
        return local_pts, local_nrm, env_aff.unsqueeze(-1), env_sax
    ref_aff = getattr(env, "_obs_ref_afford", None)
    ref_sax = getattr(env, "_obs_ref_s_ax", None)
    ref_ids = getattr(env, "_grasp_env_ref_ids", None)
    if ref_aff is not None and ref_sax is not None and ref_ids is not None:
        return local_pts, local_nrm, ref_aff[ref_ids, aidx], ref_sax[ref_ids, aidx]
    return local_pts, local_nrm, asset_aff[aidx], asset_sax[aidx]


def _compute_pointcloud_obs(
    env,
    obj_pos: torch.Tensor,
    obj_rot: torch.Tensor,
    goal_pos: torch.Tensor,
    goal_rot: torch.Tensor,
    palm_pos: torch.Tensor,
) -> torch.Tensor:
    """Return (N, 128, 8) or (N, 128, 11) tensor: [rel_palm, (curr_nrm), afford_mask, s_ax, to_goal]."""
    local_pts, local_nrm, aff_mask, s_ax = _env_pointcloud_local_attrs(env)
    n, m, _ = local_pts.shape

    q_obj = obj_rot.unsqueeze(1).expand(n, m, 4).reshape(-1, 4)
    q_goal = goal_rot.unsqueeze(1).expand(n, m, 4).reshape(-1, 4)
    flat_pts = local_pts.reshape(-1, 3)

    curr_pts = quat_apply(q_obj, flat_pts).reshape(n, m, 3) + obj_pos.unsqueeze(1)
    goal_pts = quat_apply(q_goal, flat_pts).reshape(n, m, 3) + goal_pos.unsqueeze(1)
    rel_palm = curr_pts - palm_pos.unsqueeze(1)
    to_goal = goal_pts - curr_pts
    if getattr(env.cfg.obs, "use_pointcloud_normals", False):
        curr_nrm = quat_apply(q_obj, local_nrm.reshape(-1, 3)).reshape(n, m, 3)
        return torch.cat([rel_palm, curr_nrm, aff_mask, s_ax, to_goal], dim=-1)
    return torch.cat([rel_palm, aff_mask, s_ax, to_goal], dim=-1)


def compute_obs_dim(field_list, obs_cfg=None) -> int:
    """Return total tensor dim for an ordered list of obs field names."""
    total = 0
    for f in field_list:
        if f == "grasp_ref_feat" and obs_cfg is not None and getattr(obs_cfg, "use_pure_geom_61d_ref", False):
            total += 61
        elif f == "object_pointcloud" and obs_cfg is not None and getattr(obs_cfg, "use_pointcloud_normals", False):
            total += 128 * 11
        else:
            total += OBS_FIELD_SIZES[f]
    return total


def _stack_obs_dict(obs_dict: dict[str, torch.Tensor], field_list) -> torch.Tensor:
    """Concatenate named tensors in config order."""
    return torch.cat(
        [obs_dict[f].reshape(obs_dict[f].shape[0], -1) for f in field_list],
        dim=-1,
    )


# ----------------------------------------------------------------------------
# Quaternion / keypoint helpers
# ----------------------------------------------------------------------------


def _perturb_quat(q_wxyz: torch.Tensor, max_deg: float) -> torch.Tensor:
    """Apply random-axis rotation noise to wxyz quaternions."""
    n = q_wxyz.shape[0]
    axis = torch.nn.functional.normalize(
        torch.randn(n, 3, device=q_wxyz.device), dim=-1
    )
    angle = torch.empty(n, device=q_wxyz.device).uniform_(
        -max_deg, max_deg
    ) * (math.pi / 180.0)
    dq = quat_from_angle_axis(angle, axis)
    return quat_mul(dq, q_wxyz)


def _apply_local_offset(
    pos_w: torch.Tensor,
    rot_wxyz: torch.Tensor,
    offset: tuple[float, float, float],
    batch_shape: tuple[int, ...],
) -> torch.Tensor:
    """Apply one local-frame offset to batched world poses."""
    offset_t = torch.as_tensor(offset, device=pos_w.device, dtype=pos_w.dtype)
    offset_t = offset_t.expand(*batch_shape, 3)
    shifted = quat_apply(
        rot_wxyz.reshape(-1, 4), offset_t.reshape(-1, 3)
    ).reshape(*batch_shape, 3)
    return pos_w + shifted


def _keypoints_world(
    center_pos: torch.Tensor,    # (N, 3)
    center_rot: torch.Tensor,    # (N, 4) wxyz
    kp_offsets: torch.Tensor,    # (N, K, 3)
) -> torch.Tensor:
    """Rotate + translate object-frame keypoints."""
    n_envs, k, _ = kp_offsets.shape
    rot_r = center_rot.unsqueeze(1).expand(-1, k, -1).reshape(-1, 4)
    offsets_r = kp_offsets.reshape(-1, 3)
    return center_pos.unsqueeze(1) + quat_apply(rot_r, offsets_r).reshape(n_envs, k, 3)


def _episode_start(env) -> torch.Tensor:
    return (env.episode_length_buf == 0) & (env._successes == 0)


def _quat_wxyz_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """Convert (N, 4) wxyz unit quaternion to (N, 3, 3) rotation matrix."""
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w),
            2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w),
            2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y),
        ],
        dim=-1,
    ).view(*q.shape[:-1], 3, 3)


def _sample_delay(
    queue: torch.Tensor,
    values: torch.Tensor,
    env,
    flush: torch.Tensor | None = None,
    delay_attr: str = "_obs_delay_idx",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Push current values into a rolling queue and apply per-episode constant delay."""
    delay_buf = getattr(env, delay_attr, None)
    if delay_buf is None or delay_buf.shape[0] != env.num_envs:
        delay_buf = torch.randint(0, queue.shape[1], (env.num_envs,), device=env.device)
        setattr(env, delay_attr, delay_buf)

    if flush is not None and flush.any():
        queue[flush] = values[flush].unsqueeze(1).expand(-1, queue.shape[1], -1)
        delay_buf[flush] = torch.randint(
            0, queue.shape[1], (int(flush.sum().item()),), device=env.device
        )

    queue = torch.roll(queue, shifts=1, dims=1)
    queue[:, 0, :] = values
    idx = delay_buf.clamp(max=queue.shape[1] - 1)
    delayed = queue[torch.arange(env.num_envs, device=env.device), idx]
    return queue, delayed


def _canonical_joint_obs(env) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return policy-order joint pos, vel, and previous targets."""
    perm = env._perm_lab_to_canon
    joint_pos_raw = env.robot.data.joint_pos[:, perm]
    joint_pos = (
        2.0 * (joint_pos_raw - env._joint_lower_canon)
        / (env._joint_upper_canon - env._joint_lower_canon)
        - 1.0
    )
    return joint_pos, env.robot.data.joint_vel[:, perm], env._prev_targets[:, perm]


# ----------------------------------------------------------------------------
# Step-shared intermediate values (feeds _get_dones + _get_rewards)
# ----------------------------------------------------------------------------


def compute_intermediate_values(env) -> None:
    """Update shared geometric state for rewards and terminations."""
    from .reward_utils import update_near_goal_steps  # local import to avoid cycle

    rew_cfg = env.cfg.reward
    term_cfg = env.cfg.termination
    env_origins = env.scene.env_origins

    obj_pos = env.object.data.root_pos_w - env_origins
    obj_rot = env.object.data.root_quat_w
    goal_pos = env.goal_viz.data.root_pos_w - env_origins
    goal_rot = env.goal_viz.data.root_quat_w

    ft_state = env.robot.data.body_state_w[:, env._fingertip_body_ids, :]
    ft_pos = ft_state[:, :, 0:3] - env_origins.unsqueeze(1)
    ft_dist_center = torch.norm(ft_pos - obj_pos.unsqueeze(1), dim=-1)  # (N, 5)
    # P0-1: guide fingertips toward the functional affordance surface (afford_mask > 0.5)
    # instead of the object geometric/mass center (critical for L-shaped tools like trigger_sprayer/power_drill).
    if getattr(env, "_asset_clouds", None) is not None and getattr(env, "_object_asset_index_per_env", None) is not None:
        pts_local, _, aff_env, _ = _env_pointcloud_local_attrs(env)
        aff_bool = aff_env.squeeze(-1) > 0.5  # (N, 128)
        has_aff = aff_bool.any(dim=-1)  # (N,)
        pts_w = quat_apply(
            obj_rot.unsqueeze(1).expand(-1, pts_local.shape[1], -1), pts_local
        ) + obj_pos.unsqueeze(1)
        d_ft_pts = torch.cdist(ft_pos, pts_w)  # (N, 5, 128)
        d_ft_pts = d_ft_pts.masked_fill(~aff_bool.unsqueeze(1), 1e6)
        ft_dist_aff = d_ft_pts.min(dim=-1).values  # (N, 5)
        env._curr_fingertip_distances = torch.where(
            has_aff.unsqueeze(1), ft_dist_aff, ft_dist_center
        )
    else:
        env._curr_fingertip_distances = ft_dist_center

    if rew_cfg.fixed_size_keypoint_reward:
        kp_offsets = env._keypoint_offsets_fixed
    else:
        kp_offsets = env._keypoint_offsets

    obj_kp = _keypoints_world(obj_pos, obj_rot, kp_offsets)
    goal_kp = _keypoints_world(goal_pos, goal_rot, kp_offsets)

    env._keypoints_max_dist = torch.norm(obj_kp - goal_kp, dim=-1).max(dim=-1).values

    # Legacy -1 sentinel: first observed value becomes closest-so-far.
    sentinel = env._closest_keypoint_max_dist < 0.0
    env._closest_keypoint_max_dist = torch.where(
        sentinel, env._keypoints_max_dist, env._closest_keypoint_max_dist
    )
    sentinel_ft = env._closest_fingertip_dist < 0.0
    env._closest_fingertip_dist = torch.where(
        sentinel_ft, env._curr_fingertip_distances, env._closest_fingertip_dist
    )

    tol_per_cat = getattr(env, "_current_success_tolerance_per_cat", None)
    cat_ids_per_asset = getattr(
        env, "_grasp_asset_cat_ids", getattr(env, "_asset_category_ids", None)
    )
    if (
        getattr(term_cfg, "use_grasp_score_curriculum", False)
        and term_cfg.eval_success_tolerance is None
        and tol_per_cat is not None
    ):
        if getattr(env, "_grasp_multi_mode", False) and getattr(env, "_grasp_env_ref_ids", None) is not None:
            base_tol = tol_per_cat[env._grasp_env_ref_ids]
        elif cat_ids_per_asset is not None and getattr(env, "_object_asset_index_per_env", None) is not None:
            base_tol = tol_per_cat[cat_ids_per_asset[env._object_asset_index_per_env]]
        else:
            base_tol = env._current_success_tolerance
    else:
        base_tol = env._current_success_tolerance

    # P0-3: require object to be lifted off the table before near-goal / success can trigger.
    if getattr(term_cfg, "use_decoupled_pose_tolerance", False) and not hasattr(env, "_keypoint_success_tolerance_m"):
        pos_err = torch.norm(obj_pos - goal_pos, dim=-1)
        # Principal-axis (+X) alignment angle (roll-invariant around +X), matching
        # anisotropic fixed_size keypoints so upright power_drill / spinning tools are not rejected.
        x_axis = torch.zeros_like(obj_pos)
        x_axis[:, 0] = 1.0
        obj_x = quat_apply(obj_rot, x_axis)
        goal_x = quat_apply(goal_rot, x_axis)
        cos_ang = torch.clamp((obj_x * goal_x).sum(dim=-1), -1.0, 1.0)
        rot_err = torch.acos(cos_ang)
        rot_tol_rad = float(getattr(term_cfg, "success_rot_tolerance_deg", 60.0)) * (3.141592653589793 / 180.0)
        pos_near = (pos_err <= base_tol) & (rot_err <= rot_tol_rad) & env._lifted_object
    else:
        if hasattr(env, "_keypoint_success_tolerance_m"):
            tol = env._keypoint_success_tolerance_m()
        else:
            tol = base_tol * rew_cfg.keypoint_scale
        pos_near = (env._keypoints_max_dist <= tol) & env._lifted_object
    env._pos_near_goal = pos_near

    if getattr(term_cfg, "use_grasp_score_curriculum", False):
        thr_per_cat = getattr(env, "_current_grasp_score_threshold_per_cat", None)
        cat_ids_per_asset = getattr(
            env, "_grasp_asset_cat_ids", getattr(env, "_asset_category_ids", None)
        )
        if getattr(env, "_grasp_multi_mode", False) and thr_per_cat is not None and getattr(env, "_grasp_env_ref_ids", None) is not None:
            env_thr = thr_per_cat[env._grasp_env_ref_ids]
        elif (
            thr_per_cat is not None
            and cat_ids_per_asset is not None
            and getattr(env, "_object_asset_index_per_env", None) is not None
        ):
            env_thr = thr_per_cat[cat_ids_per_asset[env._object_asset_index_per_env]]
        else:
            env_thr = torch.full_like(
                env._keypoints_max_dist,
                float(getattr(env, "_current_grasp_score_threshold", 0.0)),
            )
        need_gate = pos_near & (env_thr > 0.0)
        has_scorer = (
            getattr(env, "_grasp_scorer", None) is not None
            or getattr(env, "_grasp_scorers_by_cat", None) is not None
        )
        if has_scorer and need_gate.any():
            from .grasp_score_utils import score_grasps

            gate_ids = need_gate.nonzero(as_tuple=False).squeeze(-1)
            live_scores = score_grasps(env, gate_ids)["total"]
            gated = pos_near & (env_thr <= 0.0)
            gated[gate_ids] = live_scores >= env_thr[gate_ids]
            env._near_goal = gated
        else:
            env._near_goal = pos_near
    else:
        env._near_goal = pos_near

    env._near_goal_steps = update_near_goal_steps(
        near_goal=env._near_goal,
        near_goal_steps=env._near_goal_steps,
        force_consecutive=term_cfg.force_consecutive_near_goal_steps,
    )
    env._is_success = env._near_goal_steps >= term_cfg.success_steps


# ----------------------------------------------------------------------------
# Observation builder (Phase D)
# ----------------------------------------------------------------------------


def _apply_object_state_dr(env, obj_pos, obj_rot, obj_linvel, obj_angvel):
    """Apply object-state delay and pose noise."""
    dr = env.cfg.domain_randomization
    state = torch.cat([obj_pos, obj_rot, obj_linvel, obj_angvel], dim=-1)
    env._object_state_queue, delayed = _sample_delay(
        env._object_state_queue, state, env, flush=_episode_start(env), delay_attr="_object_state_delay_idx"
    )
    noisy_pos = delayed[:, 0:3] + torch.randn_like(delayed[:, 0:3]) * dr.object_state_xyz_noise_std
    noisy_rot = _perturb_quat(delayed[:, 3:7], dr.object_state_rotation_noise_degrees)
    noisy_vel = delayed[:, 7:13]
    return noisy_pos, noisy_rot, noisy_vel


def _apply_obs_delay(env, policy_tensor: torch.Tensor) -> torch.Tensor:
    """Apply per-env policy-observation delay."""
    env._obs_queue, delayed = _sample_delay(
        env._obs_queue, policy_tensor, env, flush=_episode_start(env), delay_attr="_obs_delay_idx"
    )
    return delayed


def build_observations(env) -> dict[str, torch.Tensor]:
    """Assemble actor-critic observations with obs-side DR."""
    dr = env.cfg.domain_randomization
    env_origins = env.scene.env_origins

    joint_pos, joint_vel, prev_targets_canon = _canonical_joint_obs(env)

    palm_state = env.robot.data.body_state_w[:, env._palm_body_id, :]  # (N, 13)
    palm_pos_w = palm_state[:, 0:3]
    palm_rot = palm_state[:, 3:7]  # wxyz (Isaac Lab convention)
    palm_vel = palm_state[:, 7:13]

    palm_center_pos_w = _apply_local_offset(
        palm_pos_w, palm_rot, PALM_CENTER_OFFSET, (env.num_envs,)
    )
    palm_pos = palm_center_pos_w - env_origins

    ft_state = env.robot.data.body_state_w[:, env._fingertip_body_ids, :]  # (N, 5, 13)
    ft_body_pos_w = ft_state[:, :, 0:3]
    ft_body_rot_w = ft_state[:, :, 3:7]  # wxyz

    ft_pos_w = _apply_local_offset(
        ft_body_pos_w,
        ft_body_rot_w,
        FINGERTIP_OFFSET,
        (env.num_envs, NUM_FINGERTIPS),
    )

    obj_pos = env.object.data.root_pos_w - env_origins
    obj_rot = env.object.data.root_quat_w  # wxyz
    obj_linvel = env.object.data.root_lin_vel_w
    obj_angvel = env.object.data.root_ang_vel_w
    obj_vel = torch.cat([obj_linvel, obj_angvel], dim=-1)

    goal_pos = env.goal_viz.data.root_pos_w - env_origins
    goal_rot = env.goal_viz.data.root_quat_w  # wxyz

    if dr.use_object_state_delay_noise:
        noisy_obj_pos, noisy_obj_rot, noisy_obj_vel = _apply_object_state_dr(
            env, obj_pos, obj_rot, obj_linvel, obj_angvel
        )
    else:
        noisy_obj_pos, noisy_obj_rot, noisy_obj_vel = obj_pos, obj_rot, obj_vel

    kp_offsets = env._keypoint_offsets * env._object_scale_multiplier.unsqueeze(1)
    obj_kp = _keypoints_world(obj_pos, obj_rot, kp_offsets)
    goal_kp = _keypoints_world(goal_pos, goal_rot, kp_offsets)
    noisy_obj_kp = _keypoints_world(noisy_obj_pos, noisy_obj_rot, kp_offsets)

    # Optional per-env yaw noise on the observed goal (world +Z about goal_pos).
    goal_yaw_obs_noise = getattr(env, "goal_yaw_obs_noise", None)
    if goal_yaw_obs_noise is not None and torch.any(goal_yaw_obs_noise != 0):
        z_axis = torch.tensor(
            [0.0, 0.0, 1.0], device=goal_rot.device, dtype=goal_rot.dtype
        ).unsqueeze(0).expand(env.num_envs, -1)
        yaw_q = quat_from_angle_axis(goal_yaw_obs_noise, z_axis)
        noisy_goal_rot = quat_mul(yaw_q, goal_rot)
        noisy_goal_kp = _keypoints_world(goal_pos, noisy_goal_rot, kp_offsets)
    else:
        noisy_goal_kp = goal_kp

    keypoints_rel_palm_clean = obj_kp - palm_pos.unsqueeze(1)
    keypoints_rel_palm_noisy = noisy_obj_kp - palm_pos.unsqueeze(1)
    keypoints_rel_goal_clean = obj_kp - goal_kp
    keypoints_rel_goal_noisy = noisy_obj_kp - noisy_goal_kp

    fingertip_pos_rel_palm = (
        (ft_pos_w - env_origins.unsqueeze(1)) - palm_pos.unsqueeze(1)
    )  # (N, 5, 3)

    object_scales_obs = env._object_scale_per_env * env._object_scale_multiplier

    # Policy obs use legacy Isaac Gym xyzw; internal math stays wxyz.
    palm_rot_xyzw = convert_quat(palm_rot, to="xyzw")
    obj_rot_xyzw = convert_quat(obj_rot, to="xyzw")
    noisy_obj_rot_xyzw = convert_quat(noisy_obj_rot, to="xyzw")

    obs_clean: dict[str, torch.Tensor] = {
        "joint_pos": joint_pos,
        "joint_vel": joint_vel,
        "prev_action_targets": prev_targets_canon,
        "palm_pos": palm_pos,
        "palm_rot": palm_rot_xyzw,
        "palm_vel": palm_vel,
        "object_rot": obj_rot_xyzw,
        "object_vel": obj_vel,
        "fingertip_pos_rel_palm": fingertip_pos_rel_palm,
        "keypoints_rel_palm": keypoints_rel_palm_clean,
        "keypoints_rel_goal": keypoints_rel_goal_clean,
        "object_scales": object_scales_obs,
        "closest_keypoint_max_dist": env._closest_keypoint_max_dist.unsqueeze(-1),
        "closest_fingertip_dist": env._closest_fingertip_dist,
        "lifted_object": env._lifted_object.float().unsqueeze(-1),
        "progress": torch.log(env.episode_length_buf.float() / 10.0 + 1.0).unsqueeze(-1),
        "successes": torch.log(env._successes.float() + 1.0).unsqueeze(-1),
        "reward": (env.reward_buf * 0.01).unsqueeze(-1),
    }

    obs_noisy = dict(obs_clean)
    obs_noisy["object_rot"] = noisy_obj_rot_xyzw
    obs_noisy["object_vel"] = noisy_obj_vel
    obs_noisy["keypoints_rel_palm"] = keypoints_rel_palm_noisy
    obs_noisy["keypoints_rel_goal"] = keypoints_rel_goal_noisy
    if dr.joint_velocity_obs_noise_std > 0:
        obs_noisy["joint_vel"] = (
            joint_vel + torch.randn_like(joint_vel) * dr.joint_velocity_obs_noise_std
        )

    if "palm_rot_in_obj" in env.cfg.obs.obs_list or "palm_rot_in_obj" in env.cfg.obs.state_list:
        r_palm = _quat_wxyz_to_rotmat(palm_rot)
        r_obj_clean = _quat_wxyz_to_rotmat(obj_rot)
        r_obj_noisy = _quat_wxyz_to_rotmat(noisy_obj_rot)
        obs_clean["palm_rot_in_obj"] = torch.bmm(r_obj_clean.transpose(1, 2), r_palm).reshape(env.num_envs, 9)
        obs_noisy["palm_rot_in_obj"] = torch.bmm(r_obj_noisy.transpose(1, 2), r_palm).reshape(env.num_envs, 9)

    if "grasp_ref_feat" in env.cfg.obs.obs_list or "grasp_ref_feat" in env.cfg.obs.state_list:
        use_61d = bool(getattr(env.cfg.obs, "use_pure_geom_61d_ref", False))
        ref_ids = getattr(env, "_grasp_env_ref_ids", None)
        if use_61d:
            env_single_61 = getattr(env, "_grasp_env_ref_61d", None)
            ref_feats = getattr(env, "_grasp_ref_feats_61d", None)
            if env_single_61 is not None:
                rf = env_single_61
            elif ref_feats is not None and ref_ids is not None:
                rf = ref_feats[ref_ids]
            else:
                rf = torch.zeros((env.num_envs, 61), device=env.device, dtype=torch.float32)
        else:
            ref_feats = getattr(env, "_grasp_ref_feats", None)
            if ref_feats is not None and ref_ids is not None:
                rf = ref_feats[ref_ids]
            else:
                rf = torch.zeros((env.num_envs, 39), device=env.device, dtype=torch.float32)
        obs_clean["grasp_ref_feat"] = rf
        obs_noisy["grasp_ref_feat"] = rf

    if "object_pointcloud" in env.cfg.obs.obs_list or "object_pointcloud" in env.cfg.obs.state_list:
        pc_clean = _compute_pointcloud_obs(env, obj_pos, obj_rot, goal_pos, goal_rot, palm_pos)
        noisy_g_rot = noisy_goal_rot if (goal_yaw_obs_noise is not None and torch.any(goal_yaw_obs_noise != 0)) else goal_rot
        pc_noisy = _compute_pointcloud_obs(env, noisy_obj_pos, noisy_obj_rot, goal_pos, noisy_g_rot, palm_pos)
        obs_clean["object_pointcloud"] = pc_clean
        obs_noisy["object_pointcloud"] = pc_noisy

    state_tensor = _stack_obs_dict(obs_clean, env.cfg.obs.state_list)
    policy_tensor = _stack_obs_dict(obs_noisy, env.cfg.obs.obs_list)

    if dr.use_obs_delay:
        policy_tensor = _apply_obs_delay(env, policy_tensor)

    clip = env.cfg.obs.clamp_abs_observations
    policy_tensor = policy_tensor.clamp(-clip, clip)
    state_tensor = state_tensor.clamp(-clip, clip)

    return {"policy": policy_tensor, "critic": state_tensor}


def _student_proprio_dict(env) -> dict[str, torch.Tensor]:
    joint_pos, joint_vel, prev_targets_canon = _canonical_joint_obs(env)
    return {
        "joint_pos": joint_pos,
        "joint_vel": joint_vel,
        "prev_action_targets": prev_targets_canon,
    }


def _apply_student_tensor_delay(
    env,
    values: torch.Tensor,
    *,
    queue_attr: str,
    delay_max: int,
    enabled: bool,
) -> torch.Tensor:
    if not enabled or delay_max <= 0:
        return values

    flat_values = values.reshape(env.num_envs, -1)
    queue_len = max(1, int(delay_max))
    queue = getattr(env, queue_attr, None)
    expected_shape = (env.num_envs, queue_len, flat_values.shape[-1])
    if (
        queue is None
        or tuple(queue.shape) != expected_shape
        or queue.device != flat_values.device
        or queue.dtype != flat_values.dtype
    ):
        queue = flat_values.unsqueeze(1).expand(-1, queue_len, -1).clone()

    queue, delayed = _sample_delay(
        queue,
        flat_values,
        env,
        flush=_episode_start(env),
        delay_attr=f"{queue_attr}_delay_idx",
    )
    setattr(env, queue_attr, queue)
    return delayed.reshape_as(values)


def _apply_student_bundle_delay(
    env,
    student_obs: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    cfg = env.cfg.student_obs
    if not cfg.use_student_obs_delay or cfg.student_obs_delay_max <= 0:
        return student_obs

    keys = [key for key in ("image", "proprio") if key in student_obs]
    flat_parts = [student_obs[key].reshape(env.num_envs, -1) for key in keys]
    sizes = [part.shape[-1] for part in flat_parts]
    packed = torch.cat(flat_parts, dim=-1)
    delayed = _apply_student_tensor_delay(
        env,
        packed,
        queue_attr="_student_obs_queue",
        delay_max=int(cfg.student_obs_delay_max),
        enabled=True,
    )

    out = dict(student_obs)
    offset = 0
    for key, size in zip(keys, sizes):
        tensor = student_obs[key]
        out[key] = delayed[:, offset : offset + size].reshape_as(tensor)
        offset += size
    return out


def build_student_observations(env) -> dict[str, torch.Tensor]:
    """Assemble optional image/proprio observations for distillation students."""
    cfg = env.cfg.student_obs
    if not cfg.enabled:
        raise RuntimeError(
            "cfg.student_obs.enabled is false; student observations are disabled."
        )

    proprio_fields = tuple(cfg.proprio_list)
    proprio_dict = _student_proprio_dict(env)
    unsupported = [field for field in proprio_fields if field not in proprio_dict]
    if unsupported:
        raise ValueError(
            f"Unsupported cfg.student_obs.proprio_list fields: {unsupported}. "
            f"Supported fields: {sorted(proprio_dict)}."
        )

    if proprio_fields:
        proprio = torch.cat(
            [proprio_dict[field].reshape(env.num_envs, -1) for field in proprio_fields],
            dim=-1,
        )
    else:
        proprio = torch.empty(env.num_envs, 0, device=env.device)

    student_obs = {"proprio": proprio}
    if cfg.image_enabled:
        from .scene_utils import read_student_camera_image

        image = read_student_camera_image(env)
        student_obs["image"] = _apply_student_tensor_delay(
            env,
            image,
            queue_attr="_student_camera_queue",
            delay_max=int(cfg.camera_delay_max),
            enabled=bool(cfg.use_camera_delay),
        )
    return _apply_student_bundle_delay(env, student_obs)


__all__ = [
    "NUM_JOINTS",
    "NUM_FINGERTIPS",
    "NUM_KEYPOINTS",
    "KEYPOINT_CORNERS",
    "OBS_FIELD_SIZES",
    "compute_obs_dim",
    "compute_intermediate_values",
    "build_observations",
    "build_student_observations",
]
