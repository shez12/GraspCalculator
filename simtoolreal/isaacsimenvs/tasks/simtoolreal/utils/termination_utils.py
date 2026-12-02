"""Termination and success-tolerance curriculum helpers."""

from __future__ import annotations

import torch

from .reset_utils import reset_goal_trackers


def update_tolerance_curriculum(env) -> None:
    """Update tolerance curriculum, or grasp-score threshold curriculum when enabled."""
    env._frame_counter += 1
    term = env.cfg.termination
    use_score_curr = bool(getattr(term, "use_grasp_score_curriculum", False))

    if use_score_curr:
        tighten_after_max = bool(getattr(term, "tighten_tolerance_after_score_max", False))
        thr_per_cat = getattr(env, "_current_grasp_score_threshold_per_cat", None)
        tol_per_cat = getattr(env, "_current_success_tolerance_per_cat", None)
        cat_ids_per_asset = getattr(
            env, "_grasp_asset_cat_ids", getattr(env, "_asset_category_ids", None)
        )
        if getattr(env, "_grasp_multi_mode", False) and getattr(env, "_grasp_env_ref_ids", None) is not None:
            group_ids = getattr(env, "_prev_episode_ref_ids", env._grasp_env_ref_ids)
        elif cat_ids_per_asset is not None and getattr(env, "_object_asset_index_per_env", None) is not None:
            group_ids = cat_ids_per_asset[env._object_asset_index_per_env]
        else:
            group_ids = None
        if thr_per_cat is not None and group_ids is not None:
            env_cat_ids = group_ids
            last_upd = getattr(env, "_last_curriculum_update_per_cat", None)
            if last_upd is None or len(last_upd) != int(thr_per_cat.numel()):
                last_upd = [0] * int(thr_per_cat.numel())
                env._last_curriculum_update_per_cat = last_upd
            all_succ = env._prev_episode_successes.float()
            eligible_mask = (
                env._curriculum_eligible_mask()
                if hasattr(env, "_curriculum_eligible_mask")
                else None
            )
            threshold = term.tolerance_curriculum_success_threshold
            if hasattr(env, "_curriculum_success_threshold"):
                custom_threshold = env._curriculum_success_threshold()
                if custom_threshold is not None:
                    threshold = float(custom_threshold)
            step_inc = float(term.grasp_score_threshold_step)
            max_thr = float(term.grasp_score_threshold_max)
            for cid in range(int(thr_per_cat.numel())):
                if env._frame_counter - last_upd[cid] < term.tolerance_curriculum_interval:
                    continue
                m = env_cat_ids == cid
                if eligible_mask is not None:
                    m = m & eligible_mask
                if m.any() and all_succ[m].mean().item() >= threshold:
                    cur_thr = float(thr_per_cat[cid].item())
                    if cur_thr < max_thr - 1e-6:
                        new_thr = min(cur_thr + step_inc, max_thr)
                        thr_per_cat[cid] = round(new_thr, 6)
                    elif tighten_after_max and tol_per_cat is not None and cid < int(tol_per_cat.numel()):
                        cur_tol = float(tol_per_cat[cid].item())
                        new_tol = max(
                            min(cur_tol * term.tolerance_curriculum_increment, term.success_tolerance),
                            term.target_success_tolerance,
                        )
                        tol_per_cat[cid] = round(new_tol, 6)
                    last_upd[cid] = env._frame_counter
            env._current_grasp_score_threshold = float(thr_per_cat.mean().item())
            if tol_per_cat is not None:
                env._current_success_tolerance = float(tol_per_cat.mean().item())
            else:
                env._current_success_tolerance = float(term.success_tolerance)
            if term.eval_success_tolerance is not None:
                env._current_success_tolerance = float(term.eval_success_tolerance)
            return

    if env._frame_counter - env._last_curriculum_update >= term.tolerance_curriculum_interval:
        successes = env._prev_episode_successes.float()
        eligible_mask = None
        if hasattr(env, "_curriculum_eligible_mask"):
            eligible_mask = env._curriculum_eligible_mask()
        if eligible_mask is not None:
            successes = successes[eligible_mask]

        threshold = term.tolerance_curriculum_success_threshold
        if hasattr(env, "_curriculum_success_threshold"):
            custom_threshold = env._curriculum_success_threshold()
            if custom_threshold is not None:
                threshold = float(custom_threshold)

        if successes.numel() > 0 and successes.mean().item() >= threshold:
            if use_score_curr:
                cur_thr = float(getattr(env, "_current_grasp_score_threshold", 0.0))
                max_thr = float(term.grasp_score_threshold_max)
                if cur_thr < max_thr - 1e-6:
                    new_thr = min(
                        cur_thr + float(term.grasp_score_threshold_step),
                        max_thr,
                    )
                    env._current_grasp_score_threshold = round(new_thr, 6)
                elif bool(getattr(term, "tighten_tolerance_after_score_max", False)):
                    new_tol = env._current_success_tolerance * term.tolerance_curriculum_increment
                    new_tol = max(min(new_tol, term.success_tolerance), term.target_success_tolerance)
                    env._current_success_tolerance = round(new_tol, 6)
            else:
                new_tol = env._current_success_tolerance * term.tolerance_curriculum_increment
                new_tol = max(min(new_tol, term.success_tolerance), term.target_success_tolerance)
                env._current_success_tolerance = new_tol
            env._last_curriculum_update = env._frame_counter

    # Eval pins the success criterion.
    if term.eval_success_tolerance is not None:
        env._current_success_tolerance = float(term.eval_success_tolerance)


def compute_terminations(env) -> tuple[torch.Tensor, torch.Tensor]:
    """Update goal-hit state and return ``(terminated, truncated)``."""
    term_cfg = env.cfg.termination
    env_origins = env.scene.env_origins
    is_success = env._is_success

    # Authoritative updates on goal-hit.
    env._successes = env._successes + is_success.long()
    goal_reset_ids = is_success.nonzero(as_tuple=False).squeeze(-1)
    if goal_reset_ids.numel() > 0:
        reset_goal_trackers(env, goal_reset_ids)
        # zero the length buf so truncation doesn't fire
        env.episode_length_buf[goal_reset_ids] = 0

    # Termination causes.
    object_z_local = env.object.data.root_pos_w[:, 2] - env_origins[:, 2]
    fall = object_z_local < 0.1

    if term_cfg.max_consecutive_successes > 0:
        max_successes_reached = env._successes >= term_cfg.max_consecutive_successes
    else:
        max_successes_reached = torch.zeros_like(fall)

    hand_far = env._curr_fingertip_distances.max(dim=-1).values > 1.5

    terminated = fall | max_successes_reached | hand_far
    truncated = env.episode_length_buf >= env.max_episode_length
    env._termination_reasons = {
        "fall": fall,
        "max_successes": max_successes_reached,
        "hand_far": hand_far,
        "timeout": truncated,
    }
    return terminated, truncated


__all__ = ["update_tolerance_curriculum", "compute_terminations"]
