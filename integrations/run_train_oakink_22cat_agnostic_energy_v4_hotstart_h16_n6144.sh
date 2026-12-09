#!/usr/bin/env bash
set -euo pipefail
export OMNI_KIT_ACCEPT_EULA=YES
export OMNI_KIT_CACHE_PATH="${OMNI_KIT_CACHE_PATH:-/data4t/szc/ov_cache}"
export PYTHONPATH="/home/szc/work/newsimtoolreal/simtoolreal:/home/szc/work/graspcalculator:${PYTHONPATH:-}"
cd /home/szc/work/newsimtoolreal/simtoolreal

MANIFEST="${MANIFEST:-/home/szc/data/simtoolreal_oakink_assets_22cat/manifest_22cat.json}"
CAMP_BANK="${CAMP_BANK:-/home/szc/work/graspcalculator/refs_camp_by_cat/grasp_energy_61d_v4_22cat_agnostic.pt}"
AGNOSTIC_POOL="${AGNOSTIC_POOL:-/home/szc/work/graspcalculator/refs_camp_by_cat/rl_22cat_agnostic_pool.pt}"
CKPT="${CKPT:-/home/szc/work/newsimtoolreal/simtoolreal/outputs/2026-12-04/15-41-52/0_simtoolreal_pointnet_sapg/best/model.pth}"
NUM_ENVS="${NUM_ENVS:-6144}"
EXPL_BLOCK="${EXPL_BLOCK:-1024}"
MINIBATCH="${MINIBATCH:-24576}"
RUN_NAME="${RUN_NAME:-oakink_22cat_agnostic_energy_v4_dualmask_hotstart_h16_n${NUM_ENVS}}"

EXTRA_ARGS=()
if [[ -n "${CKPT}" ]]; then
  EXTRA_ARGS+=(
    --checkpoint "${CKPT}"
    --checkpoint_load_mode weights
  )
fi

exec /home/szc/.conda/envs/simtoolreal_isaacsim/bin/python -u isaacsimenvs/train.py \
  --task Isaacsimenvs-SimToolReal-Direct-v0 \
  --agent rl_games_pointnet_sapg_cfg_entry_point \
  --headless \
  "${EXTRA_ARGS[@]}" \
  --capture_viewer --capture_viewer_interval 4000 --capture_viewer_len 300 --capture_viewer_env_id -1 \
  --wandb_activate \
  --clearml_activate \
  --clearml_project simtoolreal_grasp_score \
  --clearml_name "${RUN_NAME}" \
  --wandb_project simtoolreal_grasp_score \
  --wandb_name "${RUN_NAME}" \
  env.scene.num_envs="${NUM_ENVS}" \
  env.sim.physx.gpu_max_rigid_contact_count=4194304 \
  env.sim.physx.gpu_max_rigid_patch_count=2097152 \
  env.sim.physx.min_velocity_iteration_count=1 \
  env.sim.physx.max_velocity_iteration_count=1 \
  env.assets.dataset_manifest="${MANIFEST}" \
  env.reset.human_like_goals=False \
  env.reset.bounded_random_6d_goals=True \
  env.reset.bounded_random_min_step_m=0.07 \
  env.reset.bounded_random_max_step_m=0.12 \
  env.reset.bounded_random_yaw_range_deg=45.0 \
  env.reset.bounded_random_pitch_roll_range_deg=30.0 \
  env.reset.bounded_random_min_rot_step_deg=8.0 \
  env.reset.bounded_random_max_rot_step_deg=25.0 \
  env.obs.use_pointcloud_obs=True \
  env.obs.use_pointcloud_normals=True \
  env.obs.use_grasp_ref_feat=True \
  env.obs.use_pure_geom_61d_ref=True \
  env.obs.use_palm_rot_in_obj=True \
  env.domain_randomization.use_obs_delay=False \
  env.domain_randomization.use_action_delay=False \
  env.domain_randomization.use_object_state_delay_noise=False \
  env.domain_randomization.object_state_xyz_noise_std=0.0 \
  env.domain_randomization.object_state_rotation_noise_degrees=0.0 \
  env.domain_randomization.object_scale_noise_multiplier_range=[1.0,1.0] \
  env.domain_randomization.joint_velocity_obs_noise_std=0.0 \
  env.domain_randomization.force_scale=0.0 \
  env.domain_randomization.torque_scale=0.0 \
  env.domain_randomization.force_prob_range=[0.0,0.0] \
  env.domain_randomization.torque_prob_range=[0.0,0.0] \
  env.termination.use_grasp_score_curriculum=True \
  env.termination.max_consecutive_successes=6 \
  env.termination.success_steps=12 \
  env.termination.success_tolerance=0.06 \
  env.termination.target_success_tolerance=0.04 \
  env.termination.tolerance_curriculum_interval=4000 \
  env.termination.tolerance_curriculum_success_threshold=3.0 \
  env.termination.grasp_score_threshold_start=0.0 \
  env.termination.grasp_score_threshold_step=0.05 \
  env.termination.grasp_score_threshold_max=0.65 \
  env.reward.keypoint_rew_scale=600.0 \
  env.reward.grasp_score_backend=object_centric_amp \
  env.reward.grasp_score_camp_bank="${CAMP_BANK}" \
  env.reward.grasp_score_single_ref_sampling=True \
  env.reward.grasp_score_agnostic_pool="${AGNOSTIC_POOL}" \
  env.reward.grasp_score_geo_mask_prob=0.50 \
  env.reward.grasp_score_camp_lr=0.0001 \
  env.reward.grasp_score_camp_gp_weight=5.0 \
  env.reward.grasp_score_chunk=1024 \
  env.reward.grasp_score_interval=4 \
  env.reward.grasp_score_rew_scale=0.0 \
  env.reward.grasp_score_potential_scale=400.0 \
  env.reward.grasp_score_pre_lift_mult=0.0 \
  env.reward.grasp_score_bonus_min_mult=0.40 \
  agent.params.network.pointnet.point_dim=11 \
  agent.params.network.pointnet.cond_dim=61 \
  agent.params.network.pointnet.num_queries=6 \
  agent.params.config.central_value_config.network.pointnet.point_dim=11 \
  agent.params.config.central_value_config.network.pointnet.cond_dim=61 \
  agent.params.config.central_value_config.network.pointnet.num_queries=6 \
  agent.params.config.horizon_length=16 \
  agent.params.config.seq_length=16 \
  agent.params.config.learning_rate=1.5e-5 \
  agent.params.config.central_value_config.learning_rate=5e-5 \
  agent.params.config.kl_threshold=0.014 \
  agent.params.config.per_cat_advantage_norm=True \
  agent.params.config.per_cat_advantage_floor_ratio=0.2 \
  agent.params.config.per_cat_advantage_clip=8.0 \
  agent.params.config.camp_disc_updates=0 \
  agent.params.config.camp_disc_batch_size=512 \
  agent.params.config.save_frequency=500 \
  agent.params.config.expl_coef_block_size="${EXPL_BLOCK}" \
  agent.params.config.minibatch_size="${MINIBATCH}" \
  agent.params.config.central_value_config.minibatch_size="${MINIBATCH}"
