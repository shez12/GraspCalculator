#!/usr/bin/env bash
set -euo pipefail
export OMNI_KIT_ACCEPT_EULA=YES
export OMNI_KIT_CACHE_PATH="${OMNI_KIT_CACHE_PATH:-/data4t/szc/ov_cache}"
export PYTHONPATH="/home/szc/work/newsimtoolreal/simtoolreal:/home/szc/work/graspcalculator:${PYTHONPATH:-}"
cd /home/szc/work/newsimtoolreal/simtoolreal

MANIFEST="${MANIFEST:-/home/szc/data/simtoolreal_oakink_assets/manifest_10cat_30obj.json}"
CAMP_BANK="${CAMP_BANK:-/home/szc/work/graspcalculator/refs_camp_by_cat/camp_expert_bank.pt}"
NUM_ENVS="${NUM_ENVS:-6144}"
EXPL_BLOCK="${EXPL_BLOCK:-1024}"
MINIBATCH="${MINIBATCH:-24576}"
RUN_NAME="${RUN_NAME:-oakink_stage3_10cat_30obj_20modes_camp_condpn_n${NUM_ENVS}}"

/home/szc/.conda/envs/simtoolreal_isaacsim/bin/python \
  isaacsimenvs/tasks/simtoolreal/utils/validate_oakink_affordance.py \
  --manifest "${MANIFEST}"

exec /home/szc/.conda/envs/simtoolreal_isaacsim/bin/python -u isaacsimenvs/train.py \
  --task Isaacsimenvs-SimToolReal-Direct-v0 \
  --agent rl_games_pointnet_sapg_cfg_entry_point \
  --headless \
  --wandb_activate \
  --clearml_activate \
  --clearml_project simtoolreal_grasp_score \
  --clearml_name "${RUN_NAME}" \
  --wandb_project simtoolreal_grasp_score \
  --wandb_name "${RUN_NAME}" \
  env.scene.num_envs="${NUM_ENVS}" \
  env.sim.physx.gpu_max_rigid_contact_count=4194304 \
  env.sim.physx.gpu_max_rigid_patch_count=2097152 \
  env.assets.dataset_manifest="${MANIFEST}" \
  env.reset.human_like_goals=True \
  env.reset.human_like_scale_range=[1.0,1.0] \
  env.obs.use_pointcloud_obs=True \
  env.obs.use_grasp_ref_feat=True \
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
  env.termination.success_tolerance=0.06 \
  env.termination.target_success_tolerance=0.04 \
  env.termination.tolerance_curriculum_interval=8000 \
  env.termination.tolerance_curriculum_success_threshold=8.0 \
  env.termination.grasp_score_threshold_start=0.0 \
  env.termination.grasp_score_threshold_step=0.05 \
  env.termination.grasp_score_threshold_max=0.65 \
  env.reward.grasp_score_backend=object_centric_amp \
  env.reward.grasp_score_camp_bank="${CAMP_BANK}" \
  env.reward.grasp_score_camp_lr=0.0001 \
  env.reward.grasp_score_camp_gp_weight=5.0 \
  env.reward.grasp_score_chunk=1024 \
  env.reward.grasp_score_interval=4 \
  env.reward.grasp_score_rew_scale=6.0 \
  env.reward.grasp_score_potential_scale=50.0 \
  env.reward.grasp_score_pre_lift_mult=0.0 \
  agent.params.network.pointnet.cond_dim=39 \
  agent.params.network.pointnet.num_queries=6 \
  agent.params.config.central_value_config.network.pointnet.cond_dim=39 \
  agent.params.config.central_value_config.network.pointnet.num_queries=6 \
  agent.params.config.kl_threshold=0.014 \
  agent.params.config.per_cat_advantage_norm=True \
  agent.params.config.per_cat_advantage_floor_ratio=0.2 \
  agent.params.config.per_cat_advantage_clip=8.0 \
  agent.params.config.camp_disc_updates=2 \
  agent.params.config.camp_disc_batch_size=512 \
  agent.params.config.save_frequency=500 \
  agent.params.config.expl_coef_block_size="${EXPL_BLOCK}" \
  agent.params.config.minibatch_size="${MINIBATCH}" \
  agent.params.config.central_value_config.minibatch_size="${MINIBATCH}"
