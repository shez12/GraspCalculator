#!/usr/bin/env python3
"""Unified 5-way A/B evaluation of real Sharpa HA4 RL rollouts (Stage 3 checkpoint across 30 objects x 2 modes):
  1) SR4 Hybrid (0.5 s_geom + 0.5 LSGAN)
  2) Energy V2 Single (1 anchor medoid, trained w/ virtuals)
  3) Energy V2 SoftMin4 (K=4 medoids, trained w/ virtuals)
  4) Energy V3 Single [MAINLINE] (1 real single-frame ref, ZERO virtual leakage, 4 intents, dual-track L1)
  5) Energy V3 Real-SoftMin4 [OPTIONAL ABLATION] (K=4 real-only medoids, ZERO virtual leakage)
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
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--checkpoint",
        default="/home/szc/work/newsimtoolreal/simtoolreal/outputs/2026-12-01/17-25-10/0_simtoolreal_pointnet_sapg/last/model.pth",
    )
    ap.add_argument("--manifest", default="/home/szc/data/simtoolreal_oakink_assets/manifest_10cat_30obj.json")
    ap.add_argument("--ref_dir", default="/home/szc/work/graspcalculator/refs_multi_by_cat")
    ap.add_argument("--sr4_bank", default="/home/szc/work/graspcalculator/refs_camp_by_cat/camp_expert_bank_univ61_singleref_4intent.pt")
    ap.add_argument("--v2_bank", default="/home/szc/work/graspcalculator/refs_camp_by_cat/grasp_energy_61d_v2.pt")
    ap.add_argument("--v3_bank", default="/home/szc/work/graspcalculator/refs_camp_by_cat/grasp_energy_61d_v3_singleref_4intent.pt")
    ap.add_argument("--out_json", default="/home/szc/work/graspcalculator/reports/ab_sharpa_ckpt_energy_v3_5way.json")
    ap.add_argument("--trials_per_mode", type=int, default=3)
    ap.add_argument("--steps", type=int, default=420)
    args = ap.parse_args()

    src_manifest = json.loads(Path(args.manifest).read_text())
    n_objs = len(src_manifest["assets"])
    n_trials = int(args.trials_per_mode)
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
    import isaacsimenvs.tasks.simtoolreal.utils.grasp_score_utils as gsu
    from rl_games.torch_runner import Runner

    sys.path.insert(0, "/home/szc/work/graspcalculator")
    from graspcalc.hands import URDFHand
    from graspcalc.robots import sharpa_ha4
    from graspcalc.object_centric_amp import OnlineCAMPRunner

    task = "Isaacsimenvs-SimToolReal-Direct-v0"
    agent_key = "rl_games_pointnet_sapg_cfg_entry_point"

    env_cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    env_cfg.scene.num_envs = n_envs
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
    env_cfg.reward.grasp_score_backend = "invariant_v2"
    env_cfg.reward.grasp_score_ref_dir = args.ref_dir
    env_cfg.reward.grasp_score_interval = 50
    env_cfg.reward.grasp_score_rew_scale = 100.0
    env_cfg.termination.use_grasp_score_curriculum = True
    env_cfg.termination.success_tolerance = 0.04
    env_cfg.termination.target_success_tolerance = 0.04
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

    def _pinned_sample_env_ref_ids(env_obj, env_ids_t: torch.Tensor, fixed_mode_idx=None):
        if env_ids_t.numel() == 0:
            return
        cids = env_obj._grasp_asset_cat_ids[env_obj._object_asset_index_per_env[env_ids_t]]
        is_m1 = (env_ids_t >= n_half).long()
        env_obj._grasp_env_ref_ids[env_ids_t] = cids * 2 + is_m1

    gsu.sample_env_ref_ids = _pinned_sample_env_ref_ids

    spec = gym.spec(task)
    mod_name, cls_name = spec.entry_point.split(":")
    env = getattr(importlib.import_module(mod_name), cls_name)(cfg=env_cfg)
    dev = env.device

    repo_root = Path("/home/szc/work/newsimtoolreal/simtoolreal")
    robot_urdf = repo_root / env.cfg.assets.robot_urdf
    camp_hand = URDFHand(sharpa_ha4("left", urdf_path=str(robot_urdf), points_per_link=64), device=dev)

    r_sr4 = OnlineCAMPRunner(args.sr4_bank, device=dev, chunk=512)
    r_v2_m = OnlineCAMPRunner(args.v2_bank, device=dev, chunk=512)
    r_v2_s = OnlineCAMPRunner(args.v2_bank, device=dev, chunk=512)
    r_v2_s.mode_multi_refs_61d = None

    r_v3_s = OnlineCAMPRunner(args.v3_bank, device=dev, chunk=512)
    r_v3_s.mode_multi_refs_61d = None  # Default single-ref mainline
    r_v3_m = OnlineCAMPRunner(args.v3_bank, device=dev, chunk=512)
    v3_payload = torch.load(args.v3_bank, map_location="cpu", weights_only=False)
    r_v3_m.mode_multi_refs_61d = v3_payload["mode_real_kmedoids_61d"].to(dev, dtype=torch.float32)

    m_pts = env._grasp_obj_pts.shape[1]
    idx128 = torch.linspace(0, m_pts - 1, 128, device=dev).long()
    pts_128 = env._grasp_obj_pts[:, idx128].contiguous()
    nrm_128 = env._grasp_obj_nrm[:, idx128].contiguous()
    extents = env._asset_clouds["extents"].to(dev, dtype=torch.float32).contiguous()
    ref_aff_128 = env._grasp_ref_aff_per_asset[:, :, idx128].contiguous()

    def build_hand_st(sub_ids: torch.Tensor):
        B = len(sub_ids)
        pos = env.robot.data.body_link_pos_w[sub_ids]
        rot = _quat_to_mat(env.robot.data.body_link_quat_w[sub_ids])
        link_T = {}
        for i, name in enumerate(env._grasp_body_names):
            T = torch.eye(4, device=dev).repeat(B, 1, 1)
            T[:, :3, :3], T[:, :3, 3] = rot[:, i], pos[:, i]
            link_T[name] = T
        return camp_hand.from_link_poses(link_T)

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

    mode_group = (np.arange(n_envs) >= n_half).astype(np.int64)
    aidx = env._object_asset_index_per_env.cpu().numpy()
    cats = env._asset_categories
    cat_ids_per_asset = env._grasp_asset_cat_ids.cpu().numpy()

    logs = {0: [], 1: []}
    per_cat = {}

    print(f"[ab_sharpa_v3] Rolling out {n_envs} envs for {args.steps} steps...", flush=True)
    for step_i in range(args.steps):
        action = player.get_action(obs, is_deterministic=True)
        obs, rew, dones, infos = player.env_step(wrapped, action)
        if player.is_rnn and player.states is not None:
            done_idx = dones.nonzero(as_tuple=False).squeeze(-1)
            if done_idx.numel() > 0:
                for s in player.states:
                    s[:, done_idx, :] = 0.0

        if step_i % 6 != 0:
            continue
        lifted = env._lifted_object
        if not lifted.any():
            continue
        sub_ids = lifted.nonzero(as_tuple=False).squeeze(-1)
        asset = env._object_asset_index_per_env[sub_ids]
        mids = env._grasp_env_ref_ids[sub_ids]
        alt_mids = mids ^ 1
        Ro = _quat_to_mat(env.object.data.root_quat_w[sub_ids])
        po = env.object.data.root_pos_w[sub_ids]
        hst = build_hand_st(sub_ids)

        v2 = score_grasps(env, sub_ids)["total"].cpu().numpy()
        kw_t = dict(hand=hst, sign=camp_hand.palm_normal_sign, obj_canon_pts=pts_128[asset],
                    obj_canon_nrm=nrm_128[asset], aff_mask=ref_aff_128[mids, asset],
                    obj_extents=extents[asset], mode_ids=mids, obj_rot_w=Ro, obj_pos_w=po, record_replay=False)
        kw_a = dict(hand=hst, sign=camp_hand.palm_normal_sign, obj_canon_pts=pts_128[asset],
                    obj_canon_nrm=nrm_128[asset], aff_mask=ref_aff_128[alt_mids, asset],
                    obj_extents=extents[asset], mode_ids=alt_mids, obj_rot_w=Ro, obj_pos_w=po, record_replay=False)

        sr4_t = r_sr4.score_batch(**kw_t)
        sr4_a = r_sr4.score_batch(**kw_a)["total"].cpu().numpy()
        v2s_t = r_v2_s.score_batch(**kw_t)["total"].cpu().numpy()
        v2s_a = r_v2_s.score_batch(**kw_a)["total"].cpu().numpy()
        v2m_t = r_v2_m.score_batch(**kw_t)["total"].cpu().numpy()
        v2m_a = r_v2_m.score_batch(**kw_a)["total"].cpu().numpy()
        v3s_t = r_v3_s.score_batch(**kw_t)["total"].cpu().numpy()
        v3s_a = r_v3_s.score_batch(**kw_a)["total"].cpu().numpy()
        v3m_t = r_v3_m.score_batch(**kw_t)["total"].cpu().numpy()
        v3m_a = r_v3_m.score_batch(**kw_a)["total"].cpu().numpy()

        sr4_tot = sr4_t["total"].cpu().numpy()
        phys_v = sr4_t["f1"].cpu().numpy()

        sub_np = sub_ids.cpu().numpy()
        for j, ei in enumerate(sub_np):
            mg = int(mode_group[ei])
            cname = cats[int(cat_ids_per_asset[int(aidx[ei])])]
            row = (
                float(v2[j]), float(phys_v[j]),
                float(sr4_tot[j]), float(sr4_a[j]),
                float(v2s_t[j]), float(v2s_a[j]),
                float(v2m_t[j]), float(v2m_a[j]),
                float(v3s_t[j]), float(v3s_a[j]),
                float(v3m_t[j]), float(v3m_a[j]),
            )
            logs[mg].append(row)
            per_cat.setdefault((mg, cname), []).append(row)

    def summarize(arr_rows):
        A = np.array(arr_rows, dtype=np.float64)
        if len(A) == 0:
            return {}
        v2, phys = A[:, 0], A[:, 1]
        def corr(x, y):
            if np.std(x) < 1e-6 or np.std(y) < 1e-6:
                return 0.0
            return float(np.corrcoef(x, y)[0, 1])
        res = {
            "n_frames": int(len(A)),
            "v2_mean": round(float(v2.mean()), 4),
            "phys_mean": round(float(phys.mean()), 4),
        }
        names = [
            ("sr4_hybrid", 2, 3),
            ("v2_single", 4, 5),
            ("v2_softmin4", 6, 7),
            ("v3_single", 8, 9),
            ("v3_real_softmin4", 10, 11),
        ]
        for nm, it, ia in names:
            t_v, a_v = A[:, it], A[:, ia]
            res[nm] = {
                "true": round(float(t_v.mean()), 4),
                "alt": round(float(a_v.mean()), 4),
                "gap": round(float((t_v - a_v).mean()), 4),
                "p90": round(float(np.percentile(t_v, 90)), 4),
                "corr_v2": round(corr(t_v, v2), 4),
            }
        return res

    out = {
        "mode0_use": summarize(logs[0]),
        "mode1_handover": summarize(logs[1]),
        "all_lifted": summarize(logs[0] + logs[1]),
        "per_cat": {f"{'use' if m==0 else 'handover'}__{c}": summarize(v) for (m, c), v in sorted(per_cat.items())},
    }
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print("\n=== REAL SHARPA HA4 STAGE 3 CHECKPOINT 5-WAY A/B EVALUATION ===")
    for k in ("mode0_use", "mode1_handover", "all_lifted"):
        s = out[k]
        if not s:
            continue
        print(f"\n[{k}] (n={s['n_frames']} lifted Sharpa frames | inv_v2={s['v2_mean']:.3f}, phys={s['phys_mean']:.3f})")
        for nm in ("sr4_hybrid", "v2_single", "v2_softmin4", "v3_single", "v3_real_softmin4"):
            d = s[nm]
            print(f"  {nm:18s}: true={d['true']:.3f} vs alt={d['alt']:.3f} (gap={d['gap']:+.3f}) | p90={d['p90']:.3f} | corr(v2)={d['corr_v2']:.3f}")
    print(f"\n[ab_sharpa_v3] Saved -> {args.out_json}", flush=True)

    del app
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
