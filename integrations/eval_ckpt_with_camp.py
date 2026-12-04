#!/usr/bin/env python3
"""Roll out a previous (invariant_v2) checkpoint in Isaac Sim and score its grasps
side-by-side under both the legacy InvariantGraspScorer and the new Object-Centric cAMP scorer.

Evaluates all 30 Stage 3 objects across BOTH Mode 0 (`use`) and Mode 1 (`handover_*`)
(30 objects x 2 modes x 4 trials = 240 envs, headless, low VRAM footprint so it safely
coexists alongside an active training job).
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
        default="/home/szc/work/graspcalculator/refs_multi_by_cat",
    )
    parser.add_argument(
        "--camp_bank",
        default="/home/szc/work/graspcalculator/refs_camp_by_cat/camp_expert_bank_univ.pt",
    )
    parser.add_argument(
        "--out_json",
        default="/home/szc/work/graspcalculator/reports/old_stage3_ckpt_under_camp_univ_eval.json",
    )
    parser.add_argument("--trials_per_mode", type=int, default=4)
    parser.add_argument("--steps", type=int, default=580)
    args = parser.parse_args()

    src_manifest = json.loads(Path(args.manifest).read_text())
    n_objs = len(src_manifest["assets"])
    n_trials = int(args.trials_per_mode)
    # First half (n_objs * n_trials): Mode 0 (use); Second half: Mode 1 (handover)
    n_half = n_objs * n_trials
    n_envs = n_half * 2

    from isaaclab.app import AppLauncher

    lp = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(lp)
    la, _ = lp.parse_known_args([])
    la.headless = True
    app = AppLauncher(la).app

    import gymnasium as gym
    import numpy as np
    import torch
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.utils.rlgames_utils import register_rlgames_env
    from isaacsimenvs.tasks.simtoolreal.utils.grasp_score_utils import score_grasps, _quat_to_mat
    from isaacsimenvs.tasks.simtoolreal.utils.reset_utils import reset_env_state
    from rl_games.torch_runner import Runner

    sys.path.insert(0, "/home/szc/work/graspcalculator")
    from graspcalc.hands import URDFHand
    from graspcalc.robots import sharpa_ha4
    from graspcalc.object_centric_amp import OnlineCAMPRunner

    task = "Isaacsimenvs-SimToolReal-Direct-v0"
    agent_key = "rl_games_pointnet_sapg_cfg_entry_point"

    env_cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    env_cfg.scene.num_envs = n_envs
    # Small PhysX buffers so eval uses <3 GB VRAM alongside active 6144-env training
    px = env_cfg.sim.physx
    for attr, val in (
        ("gpu_max_rigid_contact_count", 2**18),
        ("gpu_max_rigid_patch_count", 2**16),
        ("gpu_found_lost_pairs_capacity", 2**17),
        ("gpu_found_lost_aggregate_pairs_capacity", 2**17),
        ("gpu_total_aggregate_pairs_capacity", 2**17),
        ("gpu_heap_capacity", 2**23),
        ("gpu_temp_buffer_capacity", 2**22),
        ("gpu_collision_stack_size", 2**23),
    ):
        if hasattr(px, attr):
            setattr(px, attr, val)

    env_cfg.assets.dataset_manifest = args.manifest
    env_cfg.reset.human_like_goals = True
    env_cfg.reset.human_like_scale_range = (1.0, 1.0)
    env_cfg.obs.use_pointcloud_obs = True
    env_cfg.obs.use_grasp_ref_feat = True
    # Keep legacy invariant_v2 backend for env obs so old policy sees exact 39D ref_feat it expects!
    env_cfg.reward.grasp_score_backend = "invariant_v2"
    env_cfg.reward.grasp_score_ref_dir = args.ref_dir
    env_cfg.reward.grasp_score_interval = 50
    env_cfg.reward.grasp_score_rew_scale = 100.0
    env_cfg.termination.use_grasp_score_curriculum = True
    env_cfg.termination.success_tolerance = 0.04
    env_cfg.termination.target_success_tolerance = 0.04
    # Disable early multi-success termination & keep gate=0.60 consistent with previous eval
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
    dev = env.device

    # Instantiate new Object-Centric cAMP scorer alongside legacy scorer
    repo_root = Path("/home/szc/work/newsimtoolreal/simtoolreal")
    robot_urdf = repo_root / env.cfg.assets.robot_urdf
    camp_hand = URDFHand(sharpa_ha4("left", urdf_path=str(robot_urdf), points_per_link=64), device=dev)
    camp_runner = OnlineCAMPRunner(args.camp_bank, device=dev, chunk=512)

    m_pts = env._grasp_obj_pts.shape[1]
    idx128 = torch.linspace(0, m_pts - 1, 128, device=dev).long()
    camp_pts_128 = env._grasp_obj_pts[:, idx128].contiguous()
    camp_nrm_128 = env._grasp_obj_nrm[:, idx128].contiguous()
    camp_extents = env._asset_clouds["extents"].to(dev, dtype=torch.float32).contiguous()
    camp_ref_aff_128 = env._grasp_ref_aff_per_asset[:, :, idx128].contiguous()

    def eval_camp_on_envs(sub_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        B = len(sub_ids)
        pos = env.robot.data.body_link_pos_w[sub_ids]
        rot = _quat_to_mat(env.robot.data.body_link_quat_w[sub_ids])
        link_T = {}
        for i, name in enumerate(env._grasp_body_names):
            T = torch.eye(4, device=dev).repeat(B, 1, 1)
            T[:, :3, :3], T[:, :3, 3] = rot[:, i], pos[:, i]
            link_T[name] = T
        hand_st = camp_hand.from_link_poses(link_T)
        asset = env._object_asset_index_per_env[sub_ids]
        mode_ids = env._grasp_env_ref_ids[sub_ids]
        # Sibling mode id (0<->1, 2<->3, ...) to test mode specificity!
        alt_mode_ids = mode_ids ^ 1
        Ro = _quat_to_mat(env.object.data.root_quat_w[sub_ids])
        po = env.object.data.root_pos_w[sub_ids]

        res_true = camp_runner.score_batch(
            hand=hand_st,
            sign=camp_hand.palm_normal_sign,
            obj_canon_pts=camp_pts_128[asset],
            obj_canon_nrm=camp_nrm_128[asset],
            aff_mask=camp_ref_aff_128[mode_ids, asset],
            obj_extents=camp_extents[asset],
            mode_ids=mode_ids,
            obj_rot_w=Ro,
            obj_pos_w=po,
            record_replay=False,
        )
        res_alt = camp_runner.score_batch(
            hand=hand_st,
            sign=camp_hand.palm_normal_sign,
            obj_canon_pts=camp_pts_128[asset],
            obj_canon_nrm=camp_nrm_128[asset],
            aff_mask=camp_ref_aff_128[alt_mode_ids, asset],
            obj_extents=camp_extents[asset],
            mode_ids=alt_mode_ids,
            obj_rot_w=Ro,
            obj_pos_w=po,
            record_replay=False,
        )
        res_true["cross_alt_camp"] = res_alt["total"]
        return res_true

    # Pin Mode 0 on envs [0 : n_half] and Mode 1 on envs [n_half : n_envs], even across mid-episode resets!
    orig_reset_env_state = env._reset_idx

    def _pin_modes(env_ids_t: torch.Tensor):
        cids = env._grasp_asset_cat_ids[env._object_asset_index_per_env[env_ids_t]]
        is_m1 = (env_ids_t >= n_half).long()
        # In multi_index.json, ref_id = 2 * cid + mode_idx
        env._grasp_env_ref_ids[env_ids_t] = cids * 2 + is_m1

    def pinned_reset_idx(env_ids=None):
        if env_ids is None:
            e_t = torch.arange(n_envs, device=dev, dtype=torch.long)
        else:
            e_t = torch.as_tensor(env_ids, device=dev, dtype=torch.long)
        orig_reset_env_state(e_t)
        # Re-pin modes and re-align object yaw & goal trajectory to pinned mode!
        _pin_modes(e_t)
        env._force_multi_ref_mode_idx = None

    # Better yet: hook sample_env_ref_ids directly so reset_env_state uses pinned mode BEFORE sampling object yaw & goal!
    import isaacsimenvs.tasks.simtoolreal.utils.grasp_score_utils as gsu

    def _pinned_sample_env_ref_ids(env_obj, env_ids_t: torch.Tensor, fixed_mode_idx=None):
        if env_ids_t.numel() == 0:
            return
        cids = env_obj._grasp_asset_cat_ids[env_obj._object_asset_index_per_env[env_ids_t]]
        is_m1 = (env_ids_t >= n_half).long()
        env_obj._grasp_env_ref_ids[env_ids_t] = cids * 2 + is_m1

    gsu.sample_env_ref_ids = _pinned_sample_env_ref_ids

    agent_cfg = load_cfg_from_registry(task, agent_key)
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
    mode_group = (np.arange(n_envs) >= n_half).astype(np.int64)  # 0 = Mode0(use), 1 = Mode1(handover)
    assets = env._asset_manifest_assets

    n_steps = int(args.steps)
    lifted_steps = np.zeros(n_envs, dtype=np.int64)
    pos_near_steps = np.zeros(n_envs, dtype=np.int64)

    # Accumulators keyed by (mode_idx, obj_idx)
    stats = {}
    for m_i in (0, 1):
        for oi in range(n_objs):
            stats[(m_i, oi)] = {
                "v2_list": [],
                "camp_list": [],
                "best_v2_frame": None,
                "best_camp_frame": None,
            }

    print(f"[eval_camp] Rolling out {args.checkpoint} on {n_envs} envs (Mode0+Mode1 x 30 objs x {n_trials} trials) for {n_steps} steps...", flush=True)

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

        score_mask = pnear | (lifted & (step_i % 5 == 0))
        if not score_mask.any():
            continue

        eids_np = np.nonzero(score_mask)[0]
        eids_t = torch.as_tensor(eids_np, device=dev, dtype=torch.long)
        v2_out = {k: v.cpu().numpy() for k, v in score_grasps(env, eids_t).items()}
        camp_out = {k: v.cpu().numpy() for k, v in eval_camp_on_envs(eids_t).items()}

        for j, ei in enumerate(eids_np):
            if not lifted[ei]:
                continue
            oi = int(aidx[ei])
            mi = int(mode_group[ei])
            rec = stats[(mi, oi)]

            s_v2 = float(v2_out["total"][j])
            s_camp = float(camp_out["total"][j])
            rec["v2_list"].append(s_v2)
            rec["camp_list"].append(s_camp)

            frame_info = {
                "step": int(step_i),
                "pos_near": bool(pnear[ei]),
                "v2_total": round(s_v2, 4),
                "v2_f1": round(float(v2_out["f1"][j]), 3),
                "v2_f4p": round(float(v2_out["f4p"][j]), 3),
                "v2_f4d": round(float(v2_out["f4d"][j]), 3),
                "v2_floc": round(float(v2_out["f_loc"][j]), 3),
                "camp_total": round(s_camp, 4),
                "camp_disc_raw": round(float(camp_out["f4d"][j]), 3),
                "camp_phys_valid": round(float(camp_out["f1"][j]), 3),
                "camp_aff_purity": round(float(camp_out["f4p"][j]), 3),
                "camp_peak_act": round(float(camp_out["f_loc"][j]), 3),
                "camp_cross_sibling": round(float(camp_out["cross_alt_camp"][j]), 3),
            }
            if rec["best_v2_frame"] is None or s_v2 > rec["best_v2_frame"]["v2_total"]:
                rec["best_v2_frame"] = frame_info
            if rec["best_camp_frame"] is None or s_camp > rec["best_camp_frame"]["camp_total"]:
                rec["best_camp_frame"] = frame_info

    all_rows = []
    for mi, m_label in ((0, "Mode 0: USE"), (1, "Mode 1: HANDOVER")):
        print(f"\n==================== {m_label} (Old Stage 3 Policy -> Scored by Legacy v2 vs New cAMP) ====================", flush=True)
        print(
            f"{'ModeName':<30} {'ObjID':<8} {'Lift':>4} {'Mean_v2':>7} {'Mean_cAMP':>9} | "
            f"{'@Best_v2: v2 -> cAMP (disc, phys, pur, alt)':<45} | {'Max_cAMP':>8}",
            flush=True,
        )
        for oi in range(n_objs):
            env_mask = (aidx == oi) & (mode_group == mi)
            lift_tr = int((lifted_steps[env_mask] > 0).sum())
            pn_pct = 100.0 * pos_near_steps[env_mask].mean() / n_steps
            cid = int(env._grasp_asset_cat_ids[oi].item())
            rname = env._grasp_ref_names[cid * 2 + mi]
            rec = stats[(mi, oi)]

            mean_v2 = float(np.mean(rec["v2_list"])) if rec["v2_list"] else 0.0
            mean_camp = float(np.mean(rec["camp_list"])) if rec["camp_list"] else 0.0
            bv2 = rec["best_v2_frame"]
            bcamp = rec["best_camp_frame"]

            if bv2 is not None:
                bv2_str = (
                    f"{bv2['v2_total']:.3f} -> {bv2['camp_total']:.3f} "
                    f"(d={bv2['camp_disc_raw']:.2f}, p={bv2['camp_phys_valid']:.2f}, pur={bv2['camp_aff_purity']:.2f}, alt={bv2['camp_cross_sibling']:.2f})"
                )
                max_camp = bcamp["camp_total"]
            else:
                bv2_str = "NO LIFT"
                max_camp = 0.0

            print(
                f"{rname:<30} {assets[oi]['obj_id']:<8} {lift_tr}/{n_trials}  "
                f"{mean_v2:7.3f} {mean_camp:9.3f} | {bv2_str:<45} | {max_camp:8.3f}",
                flush=True,
            )
            all_rows.append(
                {
                    "mode_idx": mi,
                    "ref_name": rname,
                    "category": assets[oi]["category"],
                    "obj_id": assets[oi]["obj_id"],
                    "name": assets[oi]["name"],
                    "lift_trials": lift_tr,
                    "n_trials": n_trials,
                    "pos_near_pct": round(pn_pct, 1),
                    "mean_v2": round(mean_v2, 4),
                    "mean_camp": round(mean_camp, 4),
                    "at_best_v2": bv2,
                    "at_best_camp": bcamp,
                }
            )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(all_rows, indent=2))
    print(f"\n[done] Wrote full comparison to {out_p}", flush=True)
    del app
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
