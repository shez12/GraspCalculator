"""Pure-torch goal-pose samplers for SimToolReal (random + human-like tool-use trajectories)."""

from __future__ import annotations

import math

import torch

from isaaclab.utils.math import quat_from_angle_axis, quat_mul, random_orientation


def _scale_workspace_bounds(
    mins: torch.Tensor, maxs: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale workspace bounds about their center."""
    center = 0.5 * (mins + maxs)
    half = 0.5 * (maxs - mins) * scale
    return center - half, center + half


def sample_absolute_goal_pose(
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    scale: float,
    n_envs: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Uniformly sample position and orientation inside the workspace."""
    mins_t = torch.as_tensor(mins, device=device, dtype=torch.float32)
    maxs_t = torch.as_tensor(maxs, device=device, dtype=torch.float32)
    lo, hi = _scale_workspace_bounds(mins_t, maxs_t, scale)
    pos = lo + (hi - lo) * torch.rand(n_envs, 3, device=device)
    return pos, random_orientation(n_envs, device=device)


def sample_delta_goal_pose(
    prev_pos: torch.Tensor,              # (N, 3)
    prev_quat_wxyz: torch.Tensor,         # (N, 4)
    delta_distance: float,
    delta_rotation_degrees: float,
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Perturb the previous goal by a bounded random walk."""
    device = prev_pos.device
    n = prev_pos.shape[0]

    mins_t = torch.as_tensor(mins, device=device, dtype=torch.float32)
    maxs_t = torch.as_tensor(maxs, device=device, dtype=torch.float32)
    lo, hi = _scale_workspace_bounds(mins_t, maxs_t, scale)

    pos_noise = (torch.rand(n, 3, device=device) * 2.0 - 1.0) * delta_distance
    new_pos = torch.clamp(prev_pos + pos_noise, lo, hi)

    axis = torch.nn.functional.normalize(torch.randn(n, 3, device=device), dim=-1)
    angle = (torch.rand(n, device=device) * 2.0 - 1.0) * delta_rotation_degrees * (
        math.pi / 180.0
    )
    dq = quat_from_angle_axis(angle, axis)
    new_quat = quat_mul(dq, prev_quat_wxyz)
    return new_pos, new_quat


def _euler_xyz_to_quat_wxyz(
    roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor
) -> torch.Tensor:
    """Convert XYZ intrinsic (roll, pitch, yaw) tensors of shape (...) to wxyz quats (..., 4)."""
    cr, sr = torch.cos(roll * 0.5), torch.sin(roll * 0.5)
    cp, sp = torch.cos(pitch * 0.5), torch.sin(pitch * 0.5)
    cy, sy = torch.cos(yaw * 0.5), torch.sin(yaw * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return torch.stack([w, x, y, z], dim=-1)


def sample_human_like_trajectories(
    category_ids: torch.Tensor,          # (N,) long
    categories: list[str],
    num_steps: int,
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    yaw_range_deg: float = 30.0,
    scale_range: tuple[float, float] = (0.85, 1.15),
    device: torch.device | None = None,
    base_yaw_rad: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate category-aware human-like functional tool-use trajectories.

    All tools are assumed to be in canonical frame:
      +X = handle -> working head/tip, +Y = secondary axis, +Z = thinnest axis.

    Step 0 is a lifted functional ready pose; steps 1..K-1 execute realistic
    cyclic tool motions (hammer swing, screwdriver spin, pen draw, knife slice,
    pan toss, sprayer/drill aim) with bounded workspace translation, yaw, and
    amplitude randomization — no arbitrary 3D tumbling.

    Returns:
        pos:  (N, K, 3) env-local positions clamped inside workspace bounds.
        quat: (N, K, 4) wxyz unit quaternions.
    """
    dev = device or category_ids.device
    n = category_ids.shape[0]
    k = num_steps

    # Phase parameter u in [0, 1] across the K steps; step 0 is u=0 (ready pose).
    u = torch.linspace(0.0, 1.0, k, device=dev, dtype=torch.float32).unsqueeze(0).expand(n, k)
    cycles = 2.0 * math.pi * u

    # Per-env randomization: workspace anchor, yaw offset, amplitude scale, variant bit
    anchor = torch.stack(
        [
            torch.empty(n, device=dev).uniform_(-0.08, 0.12),
            torch.empty(n, device=dev).uniform_(-0.04, 0.10),
            torch.empty(n, device=dev).uniform_(0.66, 0.74),
        ],
        dim=-1,
    )  # (N, 3)
    yaw_off = torch.empty(n, device=dev).uniform_(-yaw_range_deg, yaw_range_deg) * (
        math.pi / 180.0
    )
    if base_yaw_rad is not None:
        yaw_off = yaw_off + base_yaw_rad.to(device=dev, dtype=torch.float32)
    amp = torch.empty(n, device=dev).uniform_(scale_range[0], scale_range[1]).unsqueeze(1)  # (N, 1)
    variant = torch.rand(n, device=dev) > 0.5  # (N,) bool for dual-mode tools

    # Local trajectory offsets (dx, dy, dz) and Euler angles (roll, pitch, yaw)
    dx = torch.zeros(n, k, device=dev)
    dy = torch.zeros(n, k, device=dev)
    dz = torch.zeros(n, k, device=dev)
    roll = torch.zeros(n, k, device=dev)
    pitch = torch.zeros(n, k, device=dev)
    yaw = torch.zeros(n, k, device=dev)

    # Default functional motion: gentle forward-back aiming sweep (drill, sprayer, flashlight)
    dx = 0.05 * amp * torch.sin(cycles)
    dy = 0.04 * amp * torch.sin(2.0 * cycles)
    dz = 0.02 * amp * torch.cos(cycles)
    pitch = 0.18 * torch.sin(cycles)
    yaw = 0.25 * torch.sin(cycles)

    for cid, cat in enumerate(categories):
        m = category_ids == cid
        if not m.any():
            continue
        c_u = cycles[m]
        c_amp = amp[m]
        c_var = variant[m].unsqueeze(1)

        if cat == "hammer":
            # Variant 0: swing_down (vertical strike arc); Variant 1: swing_side (lateral arc)
            down_dx = -0.06 * c_amp * torch.sin(c_u)
            down_dy = 0.02 * c_amp * torch.sin(c_u)
            down_dz = 0.05 * c_amp * torch.cos(c_u)
            down_pitch = 0.30 * torch.sin(c_u)
            down_yaw = torch.zeros_like(c_u)

            side_dx = 0.05 * c_amp * torch.sin(c_u)
            side_dy = 0.06 * c_amp * torch.cos(c_u)
            side_dz = 0.02 * c_amp * torch.sin(c_u)
            side_pitch = torch.zeros_like(c_u)
            side_yaw = 0.25 * torch.sin(c_u)

            dx[m] = torch.where(c_var, side_dx, down_dx)
            dy[m] = torch.where(c_var, side_dy, down_dy)
            dz[m] = torch.where(c_var, side_dz, down_dz)
            roll[m] = 0.0
            pitch[m] = torch.where(c_var, side_pitch, down_pitch)
            yaw[m] = torch.where(c_var, side_yaw, down_yaw)

        elif cat in ("screwdriver", "wrench"):
            # Gentle wrist turn within left-hand comfortable kinematic range
            base_pitch = torch.where(c_var, torch.full_like(c_u, 0.0), torch.full_like(c_u, 0.35))
            dx[m] = 0.015 * c_amp * torch.sin(c_u)
            dy[m] = 0.015 * c_amp * torch.cos(c_u)
            dz[m] = 0.02 * c_amp * torch.sin(0.5 * c_u)
            roll[m] = 0.40 * torch.sin(2.0 * c_u)
            pitch[m] = base_pitch
            yaw[m] = 0.10 * torch.sin(c_u)

        elif cat in ("pen", "marker", "toothbrush"):
            # Writing / brushing: mild tilt (~17 deg), smooth arc in XY, keep above table
            dx[m] = 0.07 * c_amp * torch.sin(c_u)
            dy[m] = 0.05 * c_amp * torch.sin(2.0 * c_u)
            dz[m] = 0.015 * c_amp * torch.cos(2.0 * c_u)
            roll[m] = 0.12 * torch.sin(c_u)
            pitch[m] = 0.30 + 0.08 * torch.sin(c_u)
            yaw[m] = 0.15 * torch.sin(c_u)

        elif cat in ("knife", "scissors", "pincer"):
            # Slicing / cutting: back-and-forth along tool axis with gentle pitch rocking, keep above table
            dx[m] = 0.07 * c_amp * torch.sin(2.0 * c_u)
            dy[m] = 0.025 * c_amp * torch.sin(c_u)
            dz[m] = 0.02 * c_amp * torch.cos(2.0 * c_u)
            roll[m] = 0.0
            pitch[m] = 0.18 * torch.sin(2.0 * c_u)
            yaw[m] = 0.15 * torch.sin(c_u)

        elif cat == "fryingpan":
            # Level pan with gentle toss / lift-and-tilt arc
            dx[m] = 0.06 * c_amp * torch.sin(c_u)
            dy[m] = 0.04 * c_amp * torch.cos(c_u)
            dz[m] = 0.04 * c_amp * torch.sin(2.0 * c_u)
            roll[m] = 0.12 * torch.sin(c_u)
            pitch[m] = -0.18 * torch.sin(2.0 * c_u)
            yaw[m] = 0.15 * torch.sin(c_u)

        elif cat in ("power_drill", "trigger_sprayer", "flashlight"):
            # Aimed steady forward/slightly down with controlled pan & trigger/aim position
            dx[m] = 0.04 * c_amp * torch.sin(c_u)
            dy[m] = 0.06 * c_amp * torch.sin(c_u)
            dz[m] = 0.03 * c_amp * torch.cos(c_u)
            roll[m] = 0.0
            pitch[m] = 0.10 + 0.10 * torch.sin(c_u)
            yaw[m] = 0.20 * torch.sin(c_u)

    # Rotate local XY displacement by per-env yaw_off and add anchor
    cy = torch.cos(yaw_off).unsqueeze(1)
    sy = torch.sin(yaw_off).unsqueeze(1)
    rx = cy * dx - sy * dy
    ry = sy * dx + cy * dy

    pos = torch.stack(
        [anchor[:, 0:1] + rx, anchor[:, 1:2] + ry, anchor[:, 2:3] + dz],
        dim=-1,
    )
    mins_t = torch.as_tensor(mins, device=dev, dtype=torch.float32)
    maxs_t = torch.as_tensor(maxs, device=dev, dtype=torch.float32)
    pos = torch.clamp(pos, mins_t, maxs_t)

    # Apply global yaw_off around Z
    quat_local = _euler_xyz_to_quat_wxyz(roll, pitch, yaw + yaw_off.unsqueeze(1))
    quat_local = torch.nn.functional.normalize(quat_local, dim=-1)
    return pos, quat_local


def sample_bounded_random_6d_trajectories(
    n_envs: int,
    num_steps: int,
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    *,
    min_step_m: float = 0.07,
    max_step_m: float = 0.12,
    yaw_range_deg: float = 45.0,
    pitch_roll_range_deg: float = 30.0,
    min_rot_step_deg: float = 8.0,
    max_rot_step_deg: float = 25.0,
    base_yaw_rad: torch.Tensor | None = None,
    device: torch.device | str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Category-agnostic bounded random 6D goal walk for generalizable functional grasping.

    - Step 0: comfortable lifted ready zone right above the table (`x in [-0.10, 0.10]`,
      `y in [-0.08, 0.08]`, `z in [0.64, 0.76]`) with mild random wrist orientation
      (combined roll/pitch tilt <= 20 deg, yaw <= 30 deg around `base_yaw_rad`).
    - Steps 1..K-1: smooth random 3D translation in `[min_step_m, max_step_m]` (guaranteed
      strictly outside the 4-6 cm success tolerance ball so standing still never farms goals,
      with bounded vertical jump) + smooth random Euler rotation delta in
      `[min_rot_step_deg, max_rot_step_deg]` clamped inside the ergonomic circular tilt cone
      (`hypot(roll, pitch) <= pitch_roll_range_deg`) and yaw envelope.

    Returns:
        pos:  (N, K, 3) env-local positions.
        quat: (N, K, 4) wxyz unit quaternions.
    """
    dev = torch.device(device)
    n = int(n_envs)
    k = max(1, int(num_steps))

    ws_lo = torch.as_tensor(mins, device=dev, dtype=torch.float32)
    ws_hi = torch.as_tensor(maxs, device=dev, dtype=torch.float32)
    # Keep random goals comfortably inside reachable workspace away from arm singularities
    comfort_lo = torch.maximum(ws_lo, torch.tensor([-0.18, -0.12, 0.62], device=dev))
    comfort_hi = torch.minimum(ws_hi, torch.tensor([0.18, 0.12, 0.82], device=dev))
    center = 0.5 * (comfort_lo + comfort_hi)

    # Step 0 sits near the natural lift zone above the table for reliable initial contact
    step0_lo = torch.maximum(comfort_lo, torch.tensor([-0.10, -0.08, 0.64], device=dev))
    step0_hi = torch.minimum(comfort_hi, torch.tensor([0.10, 0.08, 0.76], device=dev))

    yaw_lim = float(yaw_range_deg) * (math.pi / 180.0)
    pr_lim = float(pitch_roll_range_deg) * (math.pi / 180.0)
    step0_yaw_lim = min(yaw_lim, 30.0 * (math.pi / 180.0))
    step0_pr_lim = min(pr_lim, 20.0 * (math.pi / 180.0))
    rot_lo = float(min_rot_step_deg) * (math.pi / 180.0)
    rot_hi = max(rot_lo, float(max_rot_step_deg) * (math.pi / 180.0))

    if base_yaw_rad is None:
        base_yaw = torch.zeros(n, device=dev, dtype=torch.float32)
    else:
        base_yaw = base_yaw_rad.to(device=dev, dtype=torch.float32)

    pos_all = torch.zeros(n, k, 3, device=dev, dtype=torch.float32)
    rpy_all = torch.zeros(n, k, 3, device=dev, dtype=torch.float32)  # [roll, pitch, yaw_rel]

    # Step 0: comfortable lifted ready zone + circular roll/pitch cone
    pos_all[:, 0] = step0_lo + (step0_hi - step0_lo) * torch.rand(n, 3, device=dev)
    ang0 = torch.empty(n, device=dev).uniform_(0.0, 2.0 * math.pi)
    rad0 = step0_pr_lim * torch.sqrt(torch.rand(n, device=dev))
    rpy_all[:, 0, 0] = rad0 * torch.cos(ang0)
    rpy_all[:, 0, 1] = rad0 * torch.sin(ang0)
    rpy_all[:, 0, 2] = torch.empty(n, device=dev).uniform_(-step0_yaw_lim, step0_yaw_lim)

    for t in range(1, k):
        prev_p = pos_all[:, t - 1]
        # Slightly damp vertical component so consecutive targets do not plunge abruptly in Z
        raw_dir = torch.randn(n, 3, device=dev)
        raw_dir[:, 2] *= 0.65
        dir3 = torch.nn.functional.normalize(raw_dir, dim=-1)
        dist = torch.empty(n, 1, device=dev).uniform_(min_step_m, max_step_m)
        cand = torch.clamp(prev_p + dir3 * dist, comfort_lo, comfort_hi)

        # If clamping near a wall shrank the step below min_step_m, step inward toward center
        short = (cand - prev_p).norm(dim=-1) < min_step_m
        if short.any():
            to_ctr = center.unsqueeze(0) - prev_p[short]
            to_ctr_norm = to_ctr.norm(dim=-1, keepdim=True).clamp(min=1e-4)
            inward = torch.nn.functional.normalize(
                to_ctr / to_ctr_norm + torch.randn_like(to_ctr) * 0.15,
                dim=-1,
            )
            step_in = torch.empty(int(short.sum()), 1, device=dev).uniform_(min_step_m, max_step_m)
            cand[short] = torch.clamp(prev_p[short] + inward * step_in, comfort_lo, comfort_hi)
            # Final fallback: pure direction toward center guarantees >= min_step_m inside box
            still_short = (cand[short] - prev_p[short]).norm(dim=-1) < min_step_m
            if still_short.any():
                s_idx = short.nonzero(as_tuple=False).squeeze(-1)[still_short]
                pure_in = torch.nn.functional.normalize(center.unsqueeze(0) - prev_p[s_idx], dim=-1)
                cand[s_idx] = torch.clamp(prev_p[s_idx] + pure_in * min_step_m, comfort_lo, comfort_hi)
        # Bound vertical jump per step to <= 0.08 m while preserving >= min_step_m in XY if needed
        dz_step = (cand[:, 2] - prev_p[:, 2]).clamp(-0.08, 0.08)
        cand[:, 2] = (prev_p[:, 2] + dz_step).clamp(comfort_lo[2], comfort_hi[2])
        pos_all[:, t] = cand

        # Smooth random Euler delta, clamped to circular roll/pitch cone + yaw envelope
        prev_rpy = rpy_all[:, t - 1]
        rdir = torch.nn.functional.normalize(torch.randn(n, 3, device=dev), dim=-1)
        rmag = torch.empty(n, 1, device=dev).uniform_(rot_lo, rot_hi)
        next_rpy = prev_rpy + rdir * rmag
        pr_norm = torch.hypot(next_rpy[:, 0], next_rpy[:, 1]).clamp(min=1e-6)
        pr_scale = torch.clamp(pr_lim / pr_norm, max=1.0)
        next_rpy[:, 0] = next_rpy[:, 0] * pr_scale
        next_rpy[:, 1] = next_rpy[:, 1] * pr_scale
        next_rpy[:, 2] = next_rpy[:, 2].clamp(-yaw_lim, yaw_lim)
        rpy_all[:, t] = next_rpy

    quat_all = _euler_xyz_to_quat_wxyz(
        rpy_all[:, :, 0],
        rpy_all[:, :, 1],
        rpy_all[:, :, 2] + base_yaw.unsqueeze(1),
    )
    quat_all = torch.nn.functional.normalize(quat_all, dim=-1)
    return pos_all, quat_all


__all__ = [
    "sample_absolute_goal_pose",
    "sample_delta_goal_pose",
    "sample_human_like_trajectories",
    "sample_bounded_random_6d_trajectories",
]
