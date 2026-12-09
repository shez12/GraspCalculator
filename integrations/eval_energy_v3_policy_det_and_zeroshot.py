#!/usr/bin/env python3
"""Comprehensive evaluation of Phase 1 Energy V3 Single-Ref RL policy (`best/model.pth`):

  - Pass 1 (Natural Ref-Aligned Spawn, 360 envs = 30 objects x 3 conditions x 4 trials):
      * Test A1: 30-Object Full Deterministic Eval (use & handover, fixed canonical anchor
                 mode_ref_61d, strict tol=0.04m, thr=0.65, max 6 consecutive goals).
      * Test B1: Zero-Shot Novel-Intent Single-Frame Conditioning Eval (10 unseen real
                 single-frame refs across all 10 categories, including brand-new affordance
                 parts knife__blade & trigger_sprayer__closure and unseen intents hold/liftup).
      * Saves paired interactive 3D Viewer HTMLs (`use` vs `handover` vs `novel`) directly
        under `outputs/2026-12-07/eval_energy_v3_best/interactive_viewer/` so the local
        Viewer Hub (`http://localhost:8088/`) indexes them automatically.

  - Pass 2 (Random In-Mode Single-Ref Sampling for Test A2, 240 envs):
      * Test A2: 30-Object Deterministic Eval under random real single-frame sampling from
                 `expert_ref_61d` (exact Phase 1 training distribution, strict tol=0.04m, thr=0.65).

  - Pass 3 (Strict Controlled-Pose Counterfactual Causal Swap for Test B2, 360 envs):
      * Test B2: Bit-for-bit IDENTICAL initial tabletop object pose, robot start pose, and
                 6D goal trajectory across paired `(use, handover, novel)` trials — isolating
                 100% pure policy conditioning causality with zero spawn-yaw confound.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any


NOVEL_REFS_SPEC: dict[str, dict[str, Any]] = {
    "flashlight": {"cache_idx": 5, "tag": "handover_handle_alt"},
    "fryingpan": {"cache_idx": 26, "tag": "handover_handle_body"},
    "hammer": {"cache_idx": 37, "tag": "handover_grip_alt"},
    "knife": {"cache_idx": 58, "tag": "handover_blade_NEWPART"},
    "pincer": {"cache_idx": 77, "tag": "hold_handle_NEWINTENT"},
    "power_drill": {"cache_idx": 90, "tag": "liftup_grip_NEWINTENT"},
    "screwdriver": {"cache_idx": 113, "tag": "handover_handle_alt"},
    "toothbrush": {"cache_idx": 132, "tag": "handover_handle_alt"},
    "trigger_sprayer": {"cache_idx": 148, "tag": "hold_closure_NEWPART"},
    "wrench": {"cache_idx": 316, "tag": "handover_handle_alt"},
}

VIEWER_SHOWCASE_OBJECTS: list[tuple[str, str]] = [
    ("knife", "C20001"),
    ("trigger_sprayer", "A01001"),
    ("power_drill", "Y27035"),
    ("pincer", "O36001"),
    ("fryingpan", "C26001"),
    ("hammer", "C22001"),
    ("flashlight", "o23100"),
    ("screwdriver", "o21100"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--checkpoint",
        default="/home/szc/work/newsimtoolreal/simtoolreal/outputs/2026-12-04/15-41-52/0_simtoolreal_pointnet_sapg/best/model.pth",
    )
    ap.add_argument("--manifest", default="/home/szc/data/simtoolreal_oakink_assets/manifest_10cat_30obj.json")
    ap.add_argument(
        "--v3_bank",
        default="/home/szc/work/graspcalculator/refs_camp_by_cat/grasp_energy_61d_v3_singleref_4intent.pt",
    )
    ap.add_argument(
        "--cache_4intent",
        default="/home/szc/work/graspcalculator/refs_camp_by_cat/singleref_4intent_real_cache.pt",
    )
    ap.add_argument(
        "--out_json",
        default="/home/szc/work/graspcalculator/reports/eval_phase1_energy_v3_best_det_and_zeroshot.json",
    )
    ap.add_argument(
        "--viewer_dir",
        default="/home/szc/work/newsimtoolreal/simtoolreal/outputs/2026-12-07/eval_energy_v3_best/interactive_viewer",
    )
    ap.add_argument("--trials", type=int, default=4)
    ap.add_argument("--max_steps", type=int, default=1400)
    ap.add_argument("--viewer_steps", type=int, default=360)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    src_manifest = json.loads(Path(args.manifest).read_text())
    assets_meta = src_manifest["assets"]
    n_objs = len(assets_meta)
    n_trials = int(args.trials)
    n_block = n_objs * n_trials  # 120 envs per condition (30 objs x 4 trials)
    n_envs = n_block * 3  # 360 envs: [0..119]=use, [120..239]=handover, [240..359]=novel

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
    from isaacsimenvs.tasks.simtoolreal.utils.grasp_score_utils import _quat_to_mat, _build_hand_state
    import isaacsimenvs.tasks.simtoolreal.utils.grasp_score_utils as gsu
    from isaacsimenvs.tasks.simtoolreal.pose_viewer import (
        build_pose_viewer_html,
        capture_pose_viewer_frame,
        hole_urdf_for_env,
        object_urdf_for_env,
        table_urdf_for_env,
    )
    from rl_games.torch_runner import Runner

    sys.path.insert(0, "/home/szc/work/graspcalculator")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Load Energy V3 bank & 4-intent single-ref cache
    v3_data = torch.load(args.v3_bank, map_location="cpu", weights_only=False)
    cache = torch.load(args.cache_4intent, map_location="cpu", weights_only=False)
    cat_list = list(v3_data["categories"])
    n_cats = len(cat_list)
    assert n_cats == 10

    # Prepare the 10 novel single-frame references (rid = 20..29)
    novel_ref_61d_cpu = []
    novel_ref_39d_cpu = []
    novel_entries = []
    for cid, cname in enumerate(cat_list):
        spec = NOVEL_REFS_SPEC[cname]
        idx = int(spec["cache_idx"])
        meta = cache["ref_meta"][idx]
        assert meta["cat"] == cname, f"Mismatch {meta['cat']} vs {cname}"
        novel_ref_61d_cpu.append(cache["ref_61d"][idx].float())
        novel_ref_39d_cpu.append(cache["ref_summaries"][idx].float())
        novel_entries.append(
            {
                "rid": 20 + cid,
                "cid": cid,
                "category": cname,
                "name": f"{cname}__novel_{spec['tag']}",
                "tag": spec["tag"],
                "cache_idx": idx,
                "intent": meta["intent"],
                "src_obj_id": meta["obj_id"],
                "afford_parts": list(meta["aff_parts"]),
                "palm_nz": float(cache["ref_61d"][idx, 32].item()),
            }
        )
    novel_ref_61d_cpu_t = torch.stack(novel_ref_61d_cpu, dim=0)  # (10, 61)
    novel_ref_39d_cpu_t = torch.stack(novel_ref_39d_cpu, dim=0)  # (10, 39)

    task = "Isaacsimenvs-SimToolReal-Direct-v0"
    agent_key = "rl_games_pointnet_sapg_cfg_entry_point"

    env_cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    env_cfg.scene.num_envs = n_envs
    px = env_cfg.sim.physx
    for attr, val in (
        ("gpu_max_rigid_contact_count", 2**19),
        ("gpu_max_rigid_patch_count", 2**17),
        ("gpu_found_lost_pairs_capacity", 2**17),
        ("gpu_found_lost_aggregate_pairs_capacity", 2**17),
        ("gpu_total_aggregate_pairs_capacity", 2**17),
        ("gpu_heap_capacity", 2**23),
        ("gpu_temp_buffer_capacity", 2**22),
        ("gpu_collision_stack_size", 2**23),
        ("min_velocity_iteration_count", 1),
        ("max_velocity_iteration_count", 1),
    ):
        if hasattr(px, attr):
            setattr(px, attr, val)

    # Exact Phase 1 Energy V3 Single-Ref env configuration
    env_cfg.assets.dataset_manifest = args.manifest
    env_cfg.reset.human_like_goals = False
    env_cfg.reset.bounded_random_6d_goals = True
    env_cfg.reset.bounded_random_min_step_m = 0.07
    env_cfg.reset.bounded_random_max_step_m = 0.12
    env_cfg.reset.bounded_random_yaw_range_deg = 45.0
    env_cfg.reset.bounded_random_pitch_roll_range_deg = 30.0
    env_cfg.reset.bounded_random_min_rot_step_deg = 8.0
    env_cfg.reset.bounded_random_max_rot_step_deg = 25.0

    env_cfg.obs.use_pointcloud_obs = True
    env_cfg.obs.use_pointcloud_normals = True
    env_cfg.obs.use_grasp_ref_feat = True
    env_cfg.obs.use_pure_geom_61d_ref = True
    env_cfg.obs.use_palm_rot_in_obj = True

    dr = env_cfg.domain_randomization
    dr.use_obs_delay = False
    dr.use_action_delay = False
    dr.use_object_state_delay_noise = False
    dr.object_state_xyz_noise_std = 0.0
    dr.object_state_rotation_noise_degrees = 0.0
    dr.object_scale_noise_multiplier_range = (1.0, 1.0)
    dr.joint_velocity_obs_noise_std = 0.0
    dr.force_scale = 0.0
    dr.torque_scale = 0.0
    dr.force_prob_range = (0.0, 0.0)
    dr.torque_prob_range = (0.0, 0.0)

    env_cfg.termination.use_grasp_score_curriculum = True
    env_cfg.termination.max_consecutive_successes = 6
    env_cfg.termination.success_steps = 12
    env_cfg.termination.success_tolerance = 0.04
    env_cfg.termination.target_success_tolerance = 0.04
    env_cfg.termination.tolerance_curriculum_interval = 9999999
    env_cfg.termination.grasp_score_threshold_start = 0.65
    env_cfg.termination.grasp_score_threshold_max = 0.65

    env_cfg.reward.keypoint_rew_scale = 600.0
    env_cfg.reward.grasp_score_backend = "object_centric_amp"
    env_cfg.reward.grasp_score_camp_bank = args.v3_bank
    env_cfg.reward.grasp_score_single_ref_sampling = True
    env_cfg.reward.grasp_score_chunk = 1024
    env_cfg.reward.grasp_score_interval = 4
    env_cfg.reward.grasp_score_rew_scale = 0.0
    env_cfg.reward.grasp_score_potential_scale = 400.0
    env_cfg.reward.grasp_score_pre_lift_mult = 0.0
    env_cfg.reward.grasp_score_bonus_min_mult = 0.40

    # Dynamic sampling control switched per pass
    pass_ctrl: dict[str, Any] = {
        "mode": "anchor_plus_novel",  # or "random_exp_trained"
        "sync_blocks": False,
    }

    spec = gym.spec(task)
    mod_name, cls_name = spec.entry_point.split(":")
    env = getattr(importlib.import_module(mod_name), cls_name)(cfg=env_cfg)
    dev = env.device

    # Disable replay buffer recording during eval (critical since novel rids 20..29 > 19)
    env._camp_runner.push_replay = lambda *a, **kw: None

    # Sanity-check exact round-robin asset mapping across all 3 blocks
    aidx_np = env._object_asset_index_per_env.cpu().numpy()
    for b in range(n_block):
        assert aidx_np[b] == aidx_np[b + n_block] == aidx_np[b + 2 * n_block], (
            f"Asset mismatch across blocks at {b}: {aidx_np[b]}, {aidx_np[b+n_block]}, {aidx_np[b+2*n_block]}"
        )
    print(f"[eval] Verified 100% aligned asset mapping across 3 blocks of {n_block} envs ({n_objs} objs x {n_trials} trials).", flush=True)

    # Register 10 novel modes (rid = 20..29) on env's affordance / axis / threshold / feature tables
    pts_full = env._grasp_obj_pts  # (30, M, 3)
    pids_all = env._asset_clouds["part_ids"].to(dev, dtype=torch.long)  # (30, M)
    M = pts_full.shape[1]
    n_assets = pts_full.shape[0]
    m_assets = env._asset_manifest_assets

    novel_aff_rows = env._grasp_obj_aff.unsqueeze(0).repeat(n_cats, 1, 1)  # (10, 30, M)
    base_lax = (
        env._grasp_obj_local_axis
        if getattr(env, "_grasp_obj_local_axis", None) is not None
        else torch.zeros((n_assets, 3), dtype=torch.float32, device=dev)
    )
    novel_lax_rows = base_lax.unsqueeze(0).repeat(n_cats, 1, 1)  # (10, 30, 3)

    for cid, nent in enumerate(novel_entries):
        rcat = nent["category"]
        raff_names = set(nent["afford_parts"])
        for ai, a_meta in enumerate(m_assets):
            if a_meta["category"] != rcat:
                continue
            pnames = a_meta["part_names"]
            hit_pis = [pi for pi, pn in enumerate(pnames) if pn in raff_names]
            assert hit_pis, f"Asset {a_meta['name']} missing novel parts {raff_names}"
            mask_am = torch.zeros(M, dtype=torch.bool, device=dev)
            for pi in hit_pis:
                mask_am |= pids_all[ai] == pi
            novel_aff_rows[cid, ai] = mask_am.float()

            wrk_pis = [pi for pi, pn in enumerate(pnames) if pi not in hit_pis and "battery" not in pn]
            if wrk_pis:
                wrk_m = torch.zeros(M, dtype=torch.bool, device=dev)
                for pi in wrk_pis:
                    wrk_m |= pids_all[ai] == pi
            else:
                wrk_m = ~mask_am
            if mask_am.sum() > 2 and wrk_m.sum() > 2:
                v = pts_full[ai, wrk_m].mean(dim=0) - pts_full[ai, mask_am].mean(dim=0)
                vn = torch.norm(v)
                if vn > 1e-4:
                    novel_lax_rows[cid, ai] = v / vn

    env._grasp_ref_aff_per_asset = torch.cat([env._grasp_ref_aff_per_asset, novel_aff_rows], dim=0).contiguous()  # (30, 30, M)
    env._grasp_ref_local_axis_per_asset = torch.cat(
        [env._grasp_ref_local_axis_per_asset, novel_lax_rows], dim=0
    ).contiguous()  # (30, 30, 3)
    idx128 = torch.linspace(0, M - 1, 128, device=dev).long()
    env._camp_ref_aff_128 = env._grasp_ref_aff_per_asset[:, :, idx128].contiguous()  # (30, 30, 128)
    env._grasp_ref_feats = torch.cat([env._grasp_ref_feats, novel_ref_39d_cpu_t.to(dev)], dim=0).contiguous()  # (30, 39)
    env._grasp_ref_feats_61d = torch.cat([env._grasp_ref_feats_61d, novel_ref_61d_cpu_t.to(dev)], dim=0).contiguous()  # (30, 61)
    env._grasp_ref_names = list(env._grasp_ref_names) + [e["name"] for e in novel_entries]

    # Strict tol=0.04m for all 30 modes; thr=0.65 for trained modes (0..19), thr=0.0 for novel modes (20..29)
    # (Novel modes track pure 6D manipulation freely while we record exact V3 score at every step & goal hit!)
    env._current_success_tolerance_per_cat = torch.full((30,), 0.04, dtype=torch.float32, device=dev)
    env._current_grasp_score_threshold_per_cat = torch.cat(
        [
            torch.full((20,), 0.65, dtype=torch.float32, device=dev),
            torch.full((10,), 0.0, dtype=torch.float32, device=dev),
        ],
        dim=0,
    )
    env._last_curriculum_update_per_cat = [0] * 30

    # Invalidate PointNet obs caches so _ensure_obs_pointcloud_buffers rebuilds (30, 30, 128, 1)
    env._obs_asset_pts = None
    env._obs_asset_nrm = None
    env._obs_asset_afford = None
    env._obs_asset_s_ax = None

    all_ref_61d_table = env._grasp_ref_feats_61d  # (30, 61)

    # Monkey-patch sample_env_ref_ids to pin blocks cleanly
    def _eval_sample_env_ref_ids(env_obj, env_ids_t: torch.Tensor, fixed_mode_idx=None):
        if env_ids_t.numel() == 0:
            return
        cids = env_obj._grasp_asset_cat_ids[env_obj._object_asset_index_per_env[env_ids_t]]
        blk = env_ids_t // n_block  # 0=use, 1=handover, 2=novel
        rids = torch.where(blk == 0, cids * 2, torch.where(blk == 1, cids * 2 + 1, 20 + cids))
        env_obj._grasp_env_ref_ids[env_ids_t] = rids

        if pass_ctrl["mode"] == "random_exp_trained":
            # Trained modes (blk 0 & 1) sample randomly from expert_ref_61d; novel uses fixed novel_ref_61d
            trained_m = blk < 2
            if trained_m.any():
                t_eids = env_ids_t[trained_m]
                env_obj._grasp_env_ref_61d[t_eids] = env_obj._camp_runner.sample_mode_single_refs(rids[trained_m])
            if (~trained_m).any():
                n_eids = env_ids_t[~trained_m]
                env_obj._grasp_env_ref_61d[n_eids] = all_ref_61d_table[rids[~trained_m]]
        else:
            env_obj._grasp_env_ref_61d[env_ids_t] = all_ref_61d_table[rids]

    gsu.sample_env_ref_ids = _eval_sample_env_ref_ids

    # Wrap env._reset_idx to optionally synchronize initial pose/goals from Block 0 into Blocks 1 & 2
    orig_reset_idx = env._reset_idx

    def _wrapped_reset_idx(env_ids):
        orig_reset_idx(env_ids)
        if not pass_ctrl["sync_blocks"]:
            return
        if env_ids is None or len(env_ids) != n_envs:
            return
        src = torch.arange(0, n_block, device=dev, dtype=torch.long)
        orig0 = env.scene.env_origins[src]
        jp0 = env.robot.data.joint_pos[src].clone()
        jv0 = env.robot.data.joint_vel[src].clone()
        t_pos0 = env.table.data.root_pos_w[src] - orig0
        t_quat0 = env.table.data.root_quat_w[src].clone()
        o_pos0 = env.object.data.root_pos_w[src] - orig0
        o_quat0 = env.object.data.root_quat_w[src].clone()
        o_initz0 = env._object_init_z[src].clone()
        g_pos0 = env.goal_viz.data.root_pos_w[src] - orig0
        g_quat0 = env.goal_viz.data.root_quat_w[src].clone()
        bt_pos0 = env._bounded_traj_pos[src].clone()
        bt_quat0 = env._bounded_traj_quat[src].clone()

        for blk_idx in (1, 2):
            dst = src + blk_idx * n_block
            orig_d = env.scene.env_origins[dst]
            env.robot.write_joint_state_to_sim(jp0, jv0, env_ids=dst)
            env._prev_targets[dst] = jp0
            env._cur_targets[dst] = jp0
            env.table.write_root_pose_to_sim(torch.cat([t_pos0 + orig_d, t_quat0], dim=-1), env_ids=dst)
            env._table_z_per_env[dst] = env._table_z_per_env[src]
            env.object.write_root_pose_to_sim(torch.cat([o_pos0 + orig_d, o_quat0], dim=-1), env_ids=dst)
            env.object.write_root_velocity_to_sim(torch.zeros((n_block, 6), device=dev), env_ids=dst)
            env._object_init_z[dst] = o_initz0
            env.goal_viz.write_root_pose_to_sim(torch.cat([g_pos0 + orig_d, g_quat0], dim=-1), env_ids=dst)
            env._bounded_traj_pos[dst] = bt_pos0
            env._bounded_traj_quat[dst] = bt_quat0
            env._bounded_traj_step[dst] = 0

    env._reset_idx = _wrapped_reset_idx

    # Build RL-Games player matching Phase 1 network architecture exactly
    agent_cfg = load_cfg_from_registry(task, agent_key)
    agent_cfg["params"]["network"]["pointnet"]["point_dim"] = 11
    agent_cfg["params"]["network"]["pointnet"]["cond_dim"] = 61
    agent_cfg["params"]["network"]["pointnet"]["num_queries"] = 6
    agent_cfg["params"]["config"]["central_value_config"]["network"]["pointnet"]["point_dim"] = 11
    agent_cfg["params"]["config"]["central_value_config"]["network"]["pointnet"]["cond_dim"] = 61
    agent_cfg["params"]["config"]["central_value_config"]["network"]["pointnet"]["num_queries"] = 6
    agent_cfg["params"]["config"]["device"] = "cuda:0"
    agent_cfg["params"]["config"]["device_name"] = "cuda:0"
    if "expl_coef_block_size" in agent_cfg["params"]["config"]:
        agent_cfg["params"]["config"]["expl_coef_block_size"] = n_envs

    clip_obs = float(agent_cfg["params"]["env"].get("clip_observations", math.inf))
    clip_actions = float(agent_cfg["params"]["env"].get("clip_actions", math.inf))
    wrapped = register_rlgames_env(env, rl_device="cuda:0", clip_obs=clip_obs, clip_actions=clip_actions)

    runner = Runner()
    runner.load(agent_cfg)
    runner.reset()
    player = runner.create_player()
    player.restore(args.checkpoint)
    player.has_batch_dimension = True
    player.batch_size = n_envs
    player.reset()
    print(f"[eval] Restored checkpoint {args.checkpoint} in {time.perf_counter() - t0:.1f}s.", flush=True)

    # Identify showcase env_ids (trial 0 of each showcase object in Blocks 0, 1, 2)
    showcase_map: dict[int, tuple[int, str, str, str]] = {}  # env_id -> (idx_order, cat, obj_id, cond_label)
    for order_i, (sc_cat, sc_oid) in enumerate(VIEWER_SHOWCASE_OBJECTS, start=1):
        match_ai = [ai for ai, a in enumerate(assets_meta) if a["category"] == sc_cat and a["obj_id"] == sc_oid]
        if not match_ai:
            continue
        ai = match_ai[0]
        # trial 0 is simply env_id = ai (block 0), ai + n_block (block 1), ai + 2*n_block (block 2)
        assert int(aidx_np[ai]) == ai
        novel_tag = NOVEL_REFS_SPEC[sc_cat]["tag"]
        showcase_map[ai] = (order_i, sc_cat, sc_oid, "0_use")
        showcase_map[ai + n_block] = (order_i, sc_cat, sc_oid, "1_handover")
        if order_i <= 6:  # First 6 get full 3-way (use / handover / novel) viewers
            showcase_map[ai + 2 * n_block] = (order_i, sc_cat, sc_oid, f"2_novel_{novel_tag}")

    cat_ids_per_asset = env._grasp_asset_cat_ids.cpu().numpy()

    def _rot_geodesic_deg(R1: np.ndarray, R2: np.ndarray) -> float:
        tr = float(np.trace(R1.T @ R2))
        cos_a = max(-1.0, min(1.0, (tr - 1.0) * 0.5))
        return math.degrees(math.acos(cos_a))

    def run_pass(
        pass_name: str,
        mode: str,
        sync_blocks: bool,
        record_viewers: bool = False,
        seed_offset: int = 0,
    ) -> dict[str, Any]:
        tp = time.perf_counter()
        torch.manual_seed(args.seed + seed_offset)
        np.random.seed(args.seed + seed_offset)
        pass_ctrl["mode"] = mode
        pass_ctrl["sync_blocks"] = sync_blocks

        player.reset()
        obs = player.env_reset(wrapped)

        # Snapshot active per-env ref_ids and ref_61d for Episode 1
        ep_rids = env._grasp_env_ref_ids.clone()  # (360,)
        ep_ref61 = env._grasp_env_ref_61d.clone()  # (360, 61)
        ep_cids = env._grasp_asset_cat_ids[env._object_asset_index_per_env]  # (360,)
        ep_use_rids = ep_cids * 2
        ep_ho_rids = ep_cids * 2 + 1
        ep_nov_rids = 20 + ep_cids

        # Cross-eval reference 61D vectors for every env: (use_anchor, ho_anchor, novel_ref)
        # For Test A2 (random_exp), use ep_ref61 for the env's OWN ref, and anchor for alt/novel.
        ref61_use_anchor = all_ref_61d_table[ep_use_rids]
        ref61_ho_anchor = all_ref_61d_table[ep_ho_rids]
        ref61_nov_fixed = all_ref_61d_table[ep_nov_rids]

        finished = np.zeros(n_envs, dtype=bool)
        ever_lifted = np.zeros(n_envs, dtype=bool)
        ep_successes = np.zeros(n_envs, dtype=np.int64)
        ep_done_max = np.zeros(n_envs, dtype=bool)
        ep_done_fall = np.zeros(n_envs, dtype=bool)
        ep_done_timeout = np.zeros(n_envs, dtype=bool)
        ep_steps = np.zeros(n_envs, dtype=np.int64)

        # Accumulators over lifted samples (every 4 steps)
        n_lift_samp = np.zeros(n_envs, dtype=np.int64)
        sum_s_self = np.zeros(n_envs, dtype=np.float64)
        peak_s_self = np.zeros(n_envs, dtype=np.float64)
        sum_s_use = np.zeros(n_envs, dtype=np.float64)
        sum_s_ho = np.zeros(n_envs, dtype=np.float64)
        sum_s_nov = np.zeros(n_envs, dtype=np.float64)
        peak_s_nov = np.zeros(n_envs, dtype=np.float64)
        sum_phys = np.zeros(n_envs, dtype=np.float64)
        sum_pur_self = np.zeros(n_envs, dtype=np.float64)
        sum_pur_nov = np.zeros(n_envs, dtype=np.float64)

        # Canonical palm pose accumulation at peak self-score frame (and mean over lifted frames)
        sum_palm_pos_obj = np.zeros((n_envs, 3), dtype=np.float64)
        best_palm_pos_obj = np.zeros((n_envs, 3), dtype=np.float64)
        best_palm_rot_obj = np.repeat(np.eye(3, dtype=np.float64)[None, :, :], n_envs, axis=0)
        best_score_for_pose = np.full(n_envs, -1.0, dtype=np.float64)

        # Track offline goal-hit counts gated by V3 score (for novel block where env thr=0.0)
        prev_succ_live = np.zeros(n_envs, dtype=np.int64)
        goal_hit_scores: list[list[float]] = [[] for _ in range(n_envs)]

        viewer_frames: dict[int, list[dict[str, Any]]] = (
            {eid: [] for eid in showcase_map} if record_viewers else {}
        )

        runner_v3 = env._camp_runner
        pts128 = env._camp_pts_128
        nrm128 = env._camp_nrm_128
        ext128 = env._camp_extents
        aff128 = env._camp_ref_aff_128
        sign = env._grasp_hand.palm_normal_sign

        for step_i in range(args.max_steps):
            if record_viewers and step_i < args.viewer_steps:
                for eid in viewer_frames:
                    if not finished[eid]:
                        viewer_frames[eid].append(capture_pose_viewer_frame(env, eid))

            with torch.no_grad():
                action = player.get_action(obs, is_deterministic=True)
            obs, rew, dones, infos = player.env_step(wrapped, action)

            if player.is_rnn and player.states is not None:
                done_idx = dones.nonzero(as_tuple=False).squeeze(-1)
                if done_idx.numel() > 0:
                    for s in player.states:
                        s[:, done_idx, :] = 0.0

            dones_np = dones.detach().cpu().numpy().astype(bool)
            active_now = ~finished

            # Detect goal hits BEFORE reset zeroes _successes (note: if env didn't finish this step,
            # _successes incremented; if env finished via max_successes, _prev_episode_successes == 6)
            succ_cur_np = env._successes.detach().cpu().numpy()
            prev_ep_succ_np = env._prev_episode_successes.detach().cpu().numpy()
            latest_s_np = env._latest_grasp_score.detach().cpu().numpy()

            # Check newly finished envs on this step
            just_done = active_now & dones_np
            if just_done.any():
                jd_ids = np.flatnonzero(just_done)
                term_r = env._termination_reasons
                dm_np = term_r["max_successes"].detach().cpu().numpy()
                df_np = term_r["fall"].detach().cpu().numpy()
                dt_np = term_r["timeout"].detach().cpu().numpy()
                for ei in jd_ids:
                    finished[ei] = True
                    ep_steps[ei] = step_i + 1
                    s_final = int(prev_ep_succ_np[ei])
                    ep_successes[ei] = s_final
                    ep_done_max[ei] = bool(dm_np[ei])
                    ep_done_fall[ei] = bool(df_np[ei])
                    ep_done_timeout[ei] = bool(dt_np[ei])
                    if s_final > prev_succ_live[ei]:
                        for _ in range(s_final - prev_succ_live[ei]):
                            goal_hit_scores[ei].append(float(latest_s_np[ei]))
                        prev_succ_live[ei] = s_final

            # Record intermediate goal hits on still-running envs
            still_running = ~finished
            sr_ids = np.flatnonzero(still_running)
            if sr_ids.size > 0:
                inc = succ_cur_np[sr_ids] > prev_succ_live[sr_ids]
                if inc.any():
                    for ei in sr_ids[inc]:
                        diff = int(succ_cur_np[ei] - prev_succ_live[ei])
                        for _ in range(diff):
                            goal_hit_scores[ei].append(float(latest_s_np[ei]))
                        prev_succ_live[ei] = int(succ_cur_np[ei])

            # Track lift & cross-score every 4 steps on still-running lifted envs
            lifted_np = env._lifted_object.detach().cpu().numpy().astype(bool)
            ever_lifted[still_running & lifted_np] = True

            if step_i % 4 == 0:
                eval_mask = still_running & lifted_np
                if eval_mask.any():
                    sub_np = np.flatnonzero(eval_mask)
                    sub_t = torch.as_tensor(sub_np, device=dev, dtype=torch.long)
                    a_sub = env._object_asset_index_per_env[sub_t]
                    Ro = _quat_to_mat(env.object.data.root_quat_w[sub_t])
                    po = env.object.data.root_pos_w[sub_t]
                    hst = _build_hand_state(env, sub_t)

                    # Canonical palm pose in object frame
                    palm_pos_w = env.robot.data.body_link_pos_w[sub_t, env._palm_body_id]
                    palm_rot_w = _quat_to_mat(env.robot.data.body_link_quat_w[sub_t, env._palm_body_id])
                    palm_pos_obj = torch.einsum("bij,bi->bj", Ro, palm_pos_w - po).detach().cpu().numpy()
                    palm_rot_obj = torch.einsum("bji,bjk->bik", Ro, palm_rot_w).detach().cpu().numpy()

                    with torch.no_grad():
                        # 1. Score under env's OWN target ref (ep_ref61 + ep_rids aff mask)
                        r_self = runner_v3.score_batch(
                            hand=hst, sign=sign, obj_canon_pts=pts128[a_sub], obj_canon_nrm=nrm128[a_sub],
                            aff_mask=aff128[ep_rids[sub_t], a_sub], obj_extents=ext128[a_sub],
                            mode_ids=ep_rids[sub_t], obj_rot_w=Ro, obj_pos_w=po,
                            record_replay=False, ref_geom_61d=ep_ref61[sub_t],
                        )
                        # 2. Score under USE anchor (use aff mask + use 61d)
                        r_use = runner_v3.score_batch(
                            hand=hst, sign=sign, obj_canon_pts=pts128[a_sub], obj_canon_nrm=nrm128[a_sub],
                            aff_mask=aff128[ep_use_rids[sub_t], a_sub], obj_extents=ext128[a_sub],
                            mode_ids=ep_use_rids[sub_t], obj_rot_w=Ro, obj_pos_w=po,
                            record_replay=False, ref_geom_61d=ref61_use_anchor[sub_t],
                        )
                        # 3. Score under HANDOVER anchor (ho aff mask + ho 61d)
                        r_ho = runner_v3.score_batch(
                            hand=hst, sign=sign, obj_canon_pts=pts128[a_sub], obj_canon_nrm=nrm128[a_sub],
                            aff_mask=aff128[ep_ho_rids[sub_t], a_sub], obj_extents=ext128[a_sub],
                            mode_ids=ep_ho_rids[sub_t], obj_rot_w=Ro, obj_pos_w=po,
                            record_replay=False, ref_geom_61d=ref61_ho_anchor[sub_t],
                        )
                        # 4. Score under NOVEL single-frame ref (novel aff mask + novel 61d)
                        r_nov = runner_v3.score_batch(
                            hand=hst, sign=sign, obj_canon_pts=pts128[a_sub], obj_canon_nrm=nrm128[a_sub],
                            aff_mask=aff128[ep_nov_rids[sub_t], a_sub], obj_extents=ext128[a_sub],
                            mode_ids=ep_nov_rids[sub_t], obj_rot_w=Ro, obj_pos_w=po,
                            record_replay=False, ref_geom_61d=ref61_nov_fixed[sub_t],
                        )

                    s_self_np = r_self["total"].detach().cpu().numpy()
                    s_use_np = r_use["total"].detach().cpu().numpy()
                    s_ho_np = r_ho["total"].detach().cpu().numpy()
                    s_nov_np = r_nov["total"].detach().cpu().numpy()
                    phys_np = r_self["f1"].detach().cpu().numpy()
                    pur_self_np = r_self["f4p"].detach().cpu().numpy()
                    pur_nov_np = r_nov["f4p"].detach().cpu().numpy()

                    n_lift_samp[sub_np] += 1
                    sum_s_self[sub_np] += s_self_np
                    peak_s_self[sub_np] = np.maximum(peak_s_self[sub_np], s_self_np)
                    sum_s_use[sub_np] += s_use_np
                    sum_s_ho[sub_np] += s_ho_np
                    sum_s_nov[sub_np] += s_nov_np
                    peak_s_nov[sub_np] = np.maximum(peak_s_nov[sub_np], s_nov_np)
                    sum_phys[sub_np] += phys_np
                    sum_pur_self[sub_np] += pur_self_np
                    sum_pur_nov[sub_np] += pur_nov_np
                    sum_palm_pos_obj[sub_np] += palm_pos_obj

                    for j, ei in enumerate(sub_np):
                        if s_self_np[j] > best_score_for_pose[ei]:
                            best_score_for_pose[ei] = float(s_self_np[j])
                            best_palm_pos_obj[ei] = palm_pos_obj[j]
                            best_palm_rot_obj[ei] = palm_rot_obj[j]

            if finished.all():
                break

        # Finalize any still-unfinished envs at max_steps
        rem = np.flatnonzero(~finished)
        if rem.size > 0:
            succ_cur_np = env._successes.detach().cpu().numpy()
            for ei in rem:
                ep_steps[ei] = args.max_steps
                ep_successes[ei] = int(succ_cur_np[ei])
                ep_done_timeout[ei] = True

        # Save interactive 3D Viewer HTMLs if requested
        saved_viewers: list[str] = []
        if record_viewers:
            vdir = Path(args.viewer_dir)
            vdir.mkdir(parents=True, exist_ok=True)
            for eid, frames in viewer_frames.items():
                if not frames:
                    continue
                order_i, sc_cat, sc_oid, cond_lbl = showcase_map[eid]
                obj_txt, obj_path = object_urdf_for_env(env, eid)
                tbl_txt, tbl_path = table_urdf_for_env(env, eid)
                hole_txt, hole_path = hole_urdf_for_env(env, eid)
                html_str = build_pose_viewer_html(
                    frames=frames,
                    object_urdf_text=obj_txt,
                    table_urdf_text=tbl_txt,
                    hole_urdf_text=hole_txt,
                    object_urdf_path=obj_path,
                    table_urdf_path=tbl_path,
                    hole_urdf_path=hole_path,
                    url_check="skip",
                )
                s_pk = float(peak_s_self[eid])
                s_ok = int(ep_successes[eid])
                fname = f"step_{order_i:02d}_{sc_cat}_{sc_oid}_{cond_lbl}_succ{s_ok}_v3_{s_pk:.2f}.html"
                out_p = vdir / fname
                out_p.write_text(html_str, encoding="utf-8")
                saved_viewers.append(str(out_p))
            print(f"[{pass_name}] Saved {len(saved_viewers)} interactive 3D viewer HTMLs to {vdir}", flush=True)

        # Compute per-env lifted means
        safe_n = np.maximum(n_lift_samp, 1)
        mean_s_self = np.where(n_lift_samp > 0, sum_s_self / safe_n, np.nan)
        mean_s_use = np.where(n_lift_samp > 0, sum_s_use / safe_n, np.nan)
        mean_s_ho = np.where(n_lift_samp > 0, sum_s_ho / safe_n, np.nan)
        mean_s_nov = np.where(n_lift_samp > 0, sum_s_nov / safe_n, np.nan)
        mean_phys = np.where(n_lift_samp > 0, sum_phys / safe_n, np.nan)
        mean_pur_self = np.where(n_lift_samp > 0, sum_pur_self / safe_n, np.nan)
        mean_pur_nov = np.where(n_lift_samp > 0, sum_pur_nov / safe_n, np.nan)
        mean_palm_pos = np.where(n_lift_samp[:, None] > 0, sum_palm_pos_obj / safe_n[:, None], np.nan)

        # Helper to summarize any subset of env_ids
        def summarize_trained(eids: np.ndarray) -> dict[str, Any]:
            eids = np.asarray(eids, dtype=np.int64)
            is_ho = eids >= n_block
            lifted_m = n_lift_samp[eids] > 0
            s_true = mean_s_self[eids][lifted_m]
            s_alt = np.where(is_ho, mean_s_use[eids], mean_s_ho[eids])[lifted_m]
            pk_true = peak_s_self[eids][lifted_m]
            pur = mean_pur_self[eids][lifted_m]
            phys = mean_phys[eids][lifted_m]
            med_t = float(np.median(s_true)) if s_true.size else 0.0
            med_a = float(np.median(s_alt)) if s_alt.size else 0.0
            mn_t = float(np.mean(s_true)) if s_true.size else 0.0
            mn_a = float(np.mean(s_alt)) if s_alt.size else 0.0
            return {
                "n_episodes": int(eids.size),
                "n_lifted": int(lifted_m.sum()),
                "lift_rate": float(ever_lifted[eids].mean()),
                "mean_successes": float(ep_successes[eids].mean()),
                "done_max_rate": float(ep_done_max[eids].mean()),
                "fall_rate": float(ep_done_fall[eids].mean()),
                "timeout_rate": float(ep_done_timeout[eids].mean()),
                "mean_steps": float(ep_steps[eids].mean()),
                "peak_v3_true": float(np.mean(pk_true)) if pk_true.size else 0.0,
                "mean_v3_true": mn_t,
                "mean_v3_alt": mn_a,
                "cross_mode_gap": mn_t - mn_a,
                "cross_mode_snr_mean": mn_t / max(mn_a, 1e-4),
                "cross_mode_snr_med": med_t / max(med_a, 1e-4),
                "mode_switch_acc": float((s_true > s_alt).mean()) if s_true.size else 0.0,
                "aff_purity": float(np.mean(pur)) if pur.size else 0.0,
                "phys_valid": float(np.mean(phys)) if phys.size else 0.0,
            }

        # Paired 3D palm separation between use (0..119) and handover (120..239)
        use_ho_pos_cm = []
        use_ho_rot_deg = []
        for b in range(n_block):
            if n_lift_samp[b] > 0 and n_lift_samp[b + n_block] > 0:
                dp = float(np.linalg.norm(best_palm_pos_obj[b] - best_palm_pos_obj[b + n_block]) * 100.0)
                dr_deg = _rot_geodesic_deg(best_palm_rot_obj[b], best_palm_rot_obj[b + n_block])
                use_ho_pos_cm.append(dp)
                use_ho_rot_deg.append(dr_deg)

        # Seen real (uppercase obj_id prefix) vs Virtual shape-var (lowercase obj_id prefix)
        is_real_asset = np.array([a["obj_id"][0].isupper() for a in assets_meta], dtype=bool)
        real_eids = np.array([e for e in range(2 * n_block) if is_real_asset[aidx_np[e]]], dtype=np.int64)
        virt_eids = np.array([e for e in range(2 * n_block) if not is_real_asset[aidx_np[e]]], dtype=np.int64)

        trained_summary = {
            "all_240": summarize_trained(np.arange(0, 2 * n_block)),
            "use_120": summarize_trained(np.arange(0, n_block)),
            "handover_120": summarize_trained(np.arange(n_block, 2 * n_block)),
            "seen_real_10obj": summarize_trained(real_eids),
            "unseen_virtual_20obj": summarize_trained(virt_eids),
            "paired_use_vs_ho_palm_pos_cm": float(np.mean(use_ho_pos_cm)) if use_ho_pos_cm else 0.0,
            "paired_use_vs_ho_palm_rot_deg": float(np.mean(use_ho_rot_deg)) if use_ho_rot_deg else 0.0,
        }

        per_mode = {}
        ep_rids_np = ep_rids.cpu().numpy()
        for rid in range(20):
            mname = env._grasp_ref_names[rid]
            eids_m = np.flatnonzero((np.arange(n_envs) < 2 * n_block) & (ep_rids_np == rid))
            per_mode[mname] = summarize_trained(eids_m)

        per_object = {}
        for ai, a in enumerate(assets_meta):
            e_u = np.flatnonzero((np.arange(n_envs) < n_block) & (aidx_np == ai))
            e_h = np.flatnonzero((np.arange(n_envs) >= n_block) & (np.arange(n_envs) < 2 * n_block) & (aidx_np == ai))
            per_object[f"{a['category']}/{a['obj_id']}"] = {
                "is_real": bool(is_real_asset[ai]),
                "use": summarize_trained(e_u),
                "handover": summarize_trained(e_h),
            }

        # Zero-shot novel-intent conditioning summary (Block 2 = 240..359 paired against Block 0 & Block 1)
        def summarize_novel(b_indices: np.ndarray) -> dict[str, Any]:
            b_indices = np.asarray(b_indices, dtype=np.int64)
            e_u = b_indices
            e_h = b_indices + n_block
            e_n = b_indices + 2 * n_block

            lift_n = n_lift_samp[e_n] > 0
            lift_u = n_lift_samp[e_u] > 0
            lift_h = n_lift_samp[e_h] > 0

            s_n_on_n = mean_s_nov[e_n][lift_n]
            pk_n_on_n = peak_s_nov[e_n][lift_n]
            s_u_on_n = mean_s_nov[e_u][lift_u]
            s_h_on_n = mean_s_nov[e_h][lift_h]
            pk_u_on_n = peak_s_nov[e_u][lift_u]
            pk_h_on_n = peak_s_nov[e_h][lift_h]

            pur_n = mean_pur_nov[e_n][lift_n]
            pur_u = mean_pur_nov[e_u][lift_u]
            pur_h = mean_pur_nov[e_h][lift_h]

            # Paired causal comparison across triplets where all 3 lifted
            all3 = lift_n & lift_u & lift_h
            if all3.any():
                sn3 = mean_s_nov[e_n[all3]]
                su3 = mean_s_nov[e_u[all3]]
                sh3 = mean_s_nov[e_h[all3]]
                best_tr = np.maximum(su3, sh3)
                win_both = float((sn3 > best_tr).mean())
                gain_best = float((sn3 - best_tr).mean())

                pkn3 = peak_s_nov[e_n[all3]]
                pku3 = peak_s_nov[e_u[all3]]
                pkh3 = peak_s_nov[e_h[all3]]
                pk_win_both = float((pkn3 > np.maximum(pku3, pkh3)).mean())
                pk_gain_best = float((pkn3 - np.maximum(pku3, pkh3)).mean())

                dpos_u = [float(np.linalg.norm(best_palm_pos_obj[en] - best_palm_pos_obj[eu]) * 100.0)
                          for eu, en in zip(e_u[all3], e_n[all3])]
                dpos_h = [float(np.linalg.norm(best_palm_pos_obj[en] - best_palm_pos_obj[eh]) * 100.0)
                          for eh, en in zip(e_h[all3], e_n[all3])]
                drot_u = [_rot_geodesic_deg(best_palm_rot_obj[en], best_palm_rot_obj[eu])
                          for eu, en in zip(e_u[all3], e_n[all3])]
                drot_h = [_rot_geodesic_deg(best_palm_rot_obj[en], best_palm_rot_obj[eh])
                          for eh, en in zip(e_h[all3], e_n[all3])]
            else:
                win_both = gain_best = pk_win_both = pk_gain_best = 0.0
                dpos_u = dpos_h = drot_u = drot_h = []

            # Count goal hits at various offline Energy V3 thresholds
            gh_40 = [sum(1 for sc in goal_hit_scores[ei] if sc >= 0.40) for ei in e_n]
            gh_50 = [sum(1 for sc in goal_hit_scores[ei] if sc >= 0.50) for ei in e_n]
            gh_65 = [sum(1 for sc in goal_hit_scores[ei] if sc >= 0.65) for ei in e_n]

            return {
                "n_episodes": int(e_n.size),
                "n_lifted": int(lift_n.sum()),
                "n_paired_all3": int(all3.sum()),
                "lift_rate": float(ever_lifted[e_n].mean()),
                "mean_successes_6d": float(ep_successes[e_n].mean()),
                "done_max_6d_rate": float(ep_done_max[e_n].mean()),
                "mean_succ_at_v3_040": float(np.mean(gh_40)),
                "mean_succ_at_v3_050": float(np.mean(gh_50)),
                "mean_succ_at_v3_065": float(np.mean(gh_65)),
                "mean_s_novel_on_novel": float(np.mean(s_n_on_n)) if s_n_on_n.size else 0.0,
                "mean_s_use_on_novel": float(np.mean(s_u_on_n)) if s_u_on_n.size else 0.0,
                "mean_s_ho_on_novel": float(np.mean(s_h_on_n)) if s_h_on_n.size else 0.0,
                "peak_s_novel_on_novel": float(np.mean(pk_n_on_n)) if pk_n_on_n.size else 0.0,
                "peak_s_use_on_novel": float(np.mean(pk_u_on_n)) if pk_u_on_n.size else 0.0,
                "peak_s_ho_on_novel": float(np.mean(pk_h_on_n)) if pk_h_on_n.size else 0.0,
                "pct_peak_ge_040": float((peak_s_nov[e_n] >= 0.40).mean()),
                "pct_peak_ge_050": float((peak_s_nov[e_n] >= 0.50).mean()),
                "pct_peak_ge_065": float((peak_s_nov[e_n] >= 0.65).mean()),
                "causal_gain_mean_vs_best_trained": gain_best,
                "causal_win_rate_mean_vs_both": win_both,
                "causal_gain_peak_vs_best_trained": pk_gain_best,
                "causal_win_rate_peak_vs_both": pk_win_both,
                "aff_purity_novel_part_under_novel": float(np.mean(pur_n)) if pur_n.size else 0.0,
                "aff_purity_novel_part_under_use": float(np.mean(pur_u)) if pur_u.size else 0.0,
                "aff_purity_novel_part_under_ho": float(np.mean(pur_h)) if pur_h.size else 0.0,
                "palm_shift_vs_use_cm": float(np.mean(dpos_u)) if dpos_u else 0.0,
                "palm_rot_vs_use_deg": float(np.mean(drot_u)) if drot_u else 0.0,
                "palm_shift_vs_ho_cm": float(np.mean(dpos_h)) if dpos_h else 0.0,
                "palm_rot_vs_ho_deg": float(np.mean(drot_h)) if drot_h else 0.0,
            }

        novel_all = summarize_novel(np.arange(0, n_block))
        novel_by_cat = {}
        for cid, nent in enumerate(novel_entries):
            b_c = np.array([b for b in range(n_block) if int(cat_ids_per_asset[aidx_np[b]]) == cid], dtype=np.int64)
            novel_by_cat[nent["category"]] = {
                "ref_info": nent,
                **summarize_novel(b_c),
            }

        elapsed = time.perf_counter() - tp
        print(
            f"[{pass_name}] Done in {elapsed:.1f}s | "
            f"Trained(240): lift={trained_summary['all_240']['lift_rate']*100:.1f}% "
            f"succ={trained_summary['all_240']['mean_successes']:.2f}/6 "
            f"done_max={trained_summary['all_240']['done_max_rate']*100:.1f}% "
            f"V3_true={trained_summary['all_240']['mean_v3_true']:.3f} vs alt={trained_summary['all_240']['mean_v3_alt']:.3f} "
            f"(sw_acc={trained_summary['all_240']['mode_switch_acc']*100:.1f}%) | "
            f"Novel(120): lift={novel_all['lift_rate']*100:.1f}% "
            f"6D_succ={novel_all['mean_successes_6d']:.2f}/6 "
            f"S(nov|nov)={novel_all['mean_s_novel_on_novel']:.3f} (pk={novel_all['peak_s_novel_on_novel']:.3f}) "
            f"vs use={novel_all['mean_s_use_on_novel']:.3f}, ho={novel_all['mean_s_ho_on_novel']:.3f} "
            f"(win_both={novel_all['causal_win_rate_mean_vs_both']*100:.1f}%)",
            flush=True,
        )
        return {
            "pass_name": pass_name,
            "mode": mode,
            "sync_blocks": sync_blocks,
            "elapsed_s": elapsed,
            "trained": trained_summary,
            "per_mode": per_mode,
            "per_object": per_object,
            "novel_all": novel_all,
            "novel_by_cat": novel_by_cat,
            "saved_viewers": saved_viewers,
        }

    # Execute all 3 evaluation passes in one Isaac Lab session!
    res_p1 = run_pass("Pass1_NaturalSpawn_Anchor_and_ZeroShot", mode="anchor_plus_novel", sync_blocks=False, record_viewers=True, seed_offset=0)
    res_p2 = run_pass("Pass2_NaturalSpawn_RandomSingleRef", mode="random_exp_trained", sync_blocks=False, record_viewers=False, seed_offset=100)
    res_p3 = run_pass("Pass3_SyncedPose_CounterfactualSwap", mode="anchor_plus_novel", sync_blocks=True, record_viewers=False, seed_offset=200)

    out_payload = {
        "checkpoint": args.checkpoint,
        "v3_bank": args.v3_bank,
        "manifest": args.manifest,
        "trials_per_obj_cond": n_trials,
        "max_steps": args.max_steps,
        "tol_m": 0.04,
        "trained_score_thr": 0.65,
        "novel_refs": novel_entries,
        "pass1_anchor_and_zeroshot": res_p1,
        "pass2_random_singleref": res_p2,
        "pass3_synced_counterfactual": res_p3,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"[eval] Wrote full report JSON to {out_path} (total {time.perf_counter() - t0:.1f}s).", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
