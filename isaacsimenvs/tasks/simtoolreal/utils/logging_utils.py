"""Task metric publishing for SimToolReal."""

from __future__ import annotations

import torch


def log_step_metrics(env) -> None:
    """Publish step-level extras consumed by RL-Games observers."""
    term_cfg = env.cfg.termination
    if term_cfg.max_consecutive_successes > 0:
        all_goals_hit = env._successes >= term_cfg.max_consecutive_successes
    else:
        all_goals_hit = torch.zeros_like(env._successes, dtype=torch.bool)

    episode_final = {
        "successes": env._successes.float(),
        "all_goals_hit": all_goals_hit.float(),
    }
    episode_final.update(
        {
            f"done_{name}": value.float()
            for name, value in env._termination_reasons.items()
        }
    )

    env.extras["episode_cumulative"] = env._reward_terms
    env.extras["episode_final"] = episode_final
    env.extras["successes"] = env._prev_episode_successes.float()
    env.extras["current_success_tolerance"] = float(env._current_success_tolerance)

    if getattr(term_cfg, "use_grasp_score_curriculum", False):
        pos_near_f = env._pos_near_goal.float()
        gated_near_f = env._near_goal.float()
        prev_succ_f = env._prev_episode_successes.float()
        env.extras["current_grasp_score_threshold"] = float(
            getattr(env, "_current_grasp_score_threshold", 0.0)
        )
        env.extras["pos_near_rate"] = float(pos_near_f.mean().item())
        env.extras["gated_near_rate"] = float(gated_near_f.mean().item())
        env.extras["gated_success_rate"] = float(env._is_success.float().mean().item())

        asset_clouds = getattr(env, "_asset_clouds", None)
        cat_ids_per_asset = getattr(env, "_grasp_asset_cat_ids", None)
        thr_per_cat = getattr(env, "_current_grasp_score_threshold_per_cat", None)
        tol_per_cat = getattr(env, "_current_success_tolerance_per_cat", None)
        if getattr(env, "_grasp_multi_mode", False) and getattr(env, "_grasp_ref_names", None):
            cur_rids = env._grasp_env_ref_ids
            prev_rids = getattr(env, "_prev_episode_ref_ids", cur_rids)
            for rid, rname in enumerate(env._grasp_ref_names):
                mc = cur_rids == rid
                mp = prev_rids == rid
                if mc.any():
                    env.extras[f"pos_near_rate_cat/{rname}"] = float(pos_near_f[mc].mean().item())
                    env.extras[f"gated_near_rate_cat/{rname}"] = float(gated_near_f[mc].mean().item())
                if mp.any():
                    env.extras[f"successes_cat/{rname}"] = float(prev_succ_f[mp].mean().item())
                if thr_per_cat is not None and rid < int(thr_per_cat.numel()):
                    env.extras[f"score_threshold_cat/{rname}"] = float(thr_per_cat[rid].item())
                if tol_per_cat is not None and rid < int(tol_per_cat.numel()):
                    env.extras[f"success_tolerance_cat/{rname}"] = float(tol_per_cat[rid].item())
        elif asset_clouds is not None and "categories" in asset_clouds and cat_ids_per_asset is not None:
            env_cat_ids = cat_ids_per_asset[env._object_asset_index_per_env]
            for cid, cname in enumerate(asset_clouds["categories"]):
                m = env_cat_ids == cid
                if m.any():
                    env.extras[f"pos_near_rate_cat/{cname}"] = float(pos_near_f[m].mean().item())
                    env.extras[f"gated_near_rate_cat/{cname}"] = float(gated_near_f[m].mean().item())
                    env.extras[f"successes_cat/{cname}"] = float(prev_succ_f[m].mean().item())
                    if thr_per_cat is not None and cid < int(thr_per_cat.numel()):
                        env.extras[f"score_threshold_cat/{cname}"] = float(thr_per_cat[cid].item())
                    if tol_per_cat is not None and cid < int(tol_per_cat.numel()):
                        env.extras[f"success_tolerance_cat/{cname}"] = float(tol_per_cat[cid].item())


__all__ = ["log_step_metrics"]
