# Training presets (flags of `python -m blinkmimic.train`). With no flags, train.py is the SuperMimic baseline; every
# change is a flag, so all methods share simulator, MDP and evaluator.
BLINKMIMIC_COMMON="--no_sync --fused_adam --compile_more --lr 4e-4 --wm_batches 5 --wm_hidden 1024,1024,1024 --fail_reset 0.3 --wm_structured --wm_mirror 0.5 --pi_opt muon --wm_opt muon --bin_fix --ref_contact_fix --cuda_graph --graph_early --pi_batch 2048 --lr_decay_ret 0.75 --lr_decay_len 300 --ckpt_light --lr_decay_by 1400"
BLINKMIMIC_UPDATE="$BLINKMIMIC_COMMON --pi_ema 0.995 --contact_reward 0.25 --pi_ref_skip --wm_only_iters 0 --ckpt_minutes 0 --pi_lr_mult 4 --iterations 3500 --ckpt_every 100"
DIRECT_BODY_COMMON="--fused_rot --policy_mode tri_latent --buffer_steps 320 --actor_updates 1 --critic_cadence actor --wrist_sampling importance --warmup_steps 64 --wm_window 8 --wm_batch 2048 --hist 10 --horizon 32 --depth_chunk 512 --log_every 100"
DIRECT_BODY="${BLINKMIMIC_UPDATE/--pi_ref_skip/} $DIRECT_BODY_COMMON --tri_variant direct_body --num_envs 3027"
DIRECT_BODY_CAUSAL="$BLINKMIMIC_COMMON $DIRECT_BODY_COMMON --num_envs 4096 --ckpt_every 100000 --ckpt_minutes 5 --rolling_full"
P2_COMMAND="${DIRECT_BODY_CAUSAL/--depth_chunk 512/--depth_chunk 4096}"
declare -A PRESET=(
  # SuperMimic (paper hyperparameters, mjlab reimplementation)
  [supermimic]=""
  # InstantTrack (main configuration of InstantTrack v1.0, same code base)
  [instanttrack]="--pi_ema 0.995 --no_sync --fused_adam --fused_rot --compile_more --lr 4e-4 --wm_batches 5 --wm_hidden 1024,1024,1024 --fail_reset 0.3 --contact_reward 0.25"
  # this release: InstantTrack + structured world model, mirror augmentation, Muon on policy and world model,
  # reference-action skip, evaluation-guided reset allocation (--eprobe_*), policy batch 2048 with a 4x policy learning
  # rate decayed to 1x over 300 iterations (once the training return reaches 0.75, at iteration 1400 at the latest),
  # CUDA graphs for the updates, the collection step and the probe sweep; 3500 iterations, a policy checkpoint every 100
  [main]="$BLINKMIMIC_UPDATE --fused_rot --collect_graph --reset_masked --eprobe_share 0.15 --eprobe_graph --eprobe_async 20 --eprobe_start 1000 --eprobe_every 125 --eprobe_decay 0.7"
  # Per-world box geometry is set by eager resets. Evaluation runs separately from collection.
  [box_carry]="$BLINKMIMIC_UPDATE --fused_rot"
  [direct_body]="$DIRECT_BODY --iterations 25176 --ckpt_every 100000 --ckpt_minutes 5 --rolling_full --full_at_updates 8582 18828 25176"
  [direct_body_p0]="$DIRECT_BODY_CAUSAL --tri_variant direct_body_p0"
  [direct_body_p1]="$DIRECT_BODY_CAUSAL --tri_variant direct_body_p1"
  [direct_body_p2]="$DIRECT_BODY_CAUSAL --tri_variant direct_body_p2 --render_reset_subset on"
  [shadow]="${DIRECT_BODY/--ckpt_light/} --student_mode shadow --pi_ema 0 --num_envs 4096 --iterations 500 --log_every 25 --lr_decay_by 0 --lr_decay_ret 0 --pi_lr_mult 1"
  [shadow_p2]="$P2_COMMAND --task box_carry --tri_variant direct_body_p2 --student_mode shadow --teacher_ckpt logs/direct_body_p2_2h_s0/last.pt --stage1_wm_updates 0 --cmd_lr 3e-4 --cmd_lr_min 6e-5 --cmd_action_weight 8.0 --pi_ema 0 --eprobe_share 0 --iterations 1500 --log_every 25 --lr_decay_by 0 --lr_decay_ret 0 --pi_lr_mult 1 --render_reset_subset on"
  [alternating]="${DIRECT_BODY/--ckpt_light/} --student_mode alternating --num_envs 4096 --iterations 6000 --log_every 100 --lr_decay_by 0 --lr_decay_ret 0 --pi_lr_mult 0.5"
  [alternating_p2]="$P2_COMMAND --task box_carry --tri_variant direct_body_p2 --student_mode alternating --teacher_ckpt logs/direct_body_p2_2h_s0/last.pt --cmd_dim 10 --predict_rel_root --student_reward_blend 0.15 --student_track_term --stage1_wm_updates 0 --cmd_lr 3e-4 --cmd_lr_min 6e-5 --cmd_action_weight 8.0 --stage1_5_iters 100 --pi_lr 8e-5 --pi_warmup_iters 100 --anchor_weight 0.2 --dagger_weight 0.30 --stage3_dagger_weight 0.15 --stage3_lr_min 3e-6 --stage3_decay_iters 3000 --tracking_gate_min 0.70 --stage2_cmd_bptt_lr 0.0 --gate_chunk_envs 512 --render_mesh_dedup on --render_reset_subset on --pi_ema 0.995 --eprobe_share 0 --iterations 6000 --lr_decay_by 0 --lr_decay_ret 0"
  [tri_latent]="--num_envs 1024 --buffer_steps 1000 --hist 10 --pi_batch 1024 --wm_hidden 1024,1024,1024 --wm_structured --bin_fix --fail_reset 0.3 --contact_reward 0.25 --ref_contact_fix --no_sync --fused_adam --fused_rot --compile_more --cuda_graph --graph_early --iterations 8000 --ckpt_every 2000 --ckpt_minutes 10"
)
PRESET[direct_body_p2_fast]="${PRESET[direct_body_p2]} --utd 0.8 --pi_lr_mult 3.0 --iterations 8000"
PRESET[alternating_p2_fast]="${PRESET[alternating_p2]/--iterations 6000/--iterations 8500} --utd 0.8 --rung_steps 300 --gate_interval 300 --stage2_pass_windows 1"
PRESET[alternating_p2_fast]="${PRESET[alternating_p2_fast]/--stage3_decay_iters 3000/--stage3_decay_iters 2500}"
PRESET[direct_body_p2_deploy]="${PRESET[direct_body_p2_fast]} --render_mesh_dedup on --dr_profile deploy_v1 --motion_dir box_carry_three_stage_v2/augmented_zero_stand"
PRESET[alternating_p2_deploy]="${PRESET[alternating_p2_fast]/--teacher_ckpt logs\/direct_body_p2_2h_s0\/last.pt/--teacher_ckpt logs/teacher_joint16_2h_s0/last.pt} --dr_profile deploy_v1 --zero_cmd_stab_weight 0.15 --safe_yaw_cmd --motion_dir box_carry_three_stage_v2/augmented_zero_stand_v2"
PRESET[alternating_p2_deploy]="${PRESET[alternating_p2_deploy]/--gate_interval 300/--gate_interval 150}"
PRESET[alternating_p2_deploy_v2]="${PRESET[alternating_p2_deploy]} --causal_ramp_aug_prob 0.5 --causal_ramp_supervise --online_zero_cmd_prob 0.25 --online_override_pure_cmd --student_keep_local_safety --imagine_sensor_delay --replay_policy_depth --aux_geom_at_img_time --student_causal_heading --student_wrist_pd_scale 1.0 --student_wrist_pd_tail_cap 8.0 --loaded05_slip_weight 0.5 --loaded05_detach_weight 0.5 --loaded05_box_still_weight 0.25 --student_local_term_stages 02,04 --cmd_align_live_actor --stage2_loaded05_p_min 0.75 --critic_prev_action --cmd_norm_include_online --student_unified_cmd_opt --critic_mask_unboxed"
unset BLINKMIMIC_COMMON BLINKMIMIC_UPDATE DIRECT_BODY_COMMON DIRECT_BODY DIRECT_BODY_CAUSAL P2_COMMAND
# V3 is opt-in. Pass --teacher_ckpt explicitly on a fresh student launch.
V3_COMMON="--paired_critic --exact_soles --local_velocity --anisotropic_feet --foot_xy_std .09 --foot_z_std .045"
PRESET[direct_body_p2_deploy_v3]="${PRESET[direct_body_p2_deploy]} $V3_COMMON --motion_dir box_carry_three_stage_v2/augmented_zero_stand_v2 --wm_joint_contact_modes --wrist_sampling joint_importance --wm_lag_mode layer2_structural"
PRESET[alternating_p2_deploy_v3]="${PRESET[alternating_p2_deploy_v2]/--teacher_ckpt logs\/teacher_joint16_2h_s0\/last.pt/} $V3_COMMON --adaptive_stand_height --eq_weight .10 --zero_cmd_stab_weight 0 --zero_cmd_cont_stab_weight .25 --sole_stability --acceleration_weight 1 --position_weight .25 --swing_weight .20 --buffer_steps 160 --gate_chunk_envs 192 --tracking_gate_min .62 --anchor_weight .35"
unset V3_COMMON
# The comparison presets preserve the exact P1/P2 command lines.
PRESET[direct_body_p2_deploy_v3_p12]="${PRESET[direct_body_p2_deploy_v3]}"
PRESET[alternating_p2_deploy_v3_p12]="${PRESET[alternating_p2_deploy_v3]}"
P34="--v3_carry --wm_joint_contact_modes --wrist_sampling joint_importance --wm_joint_prior_head --wm_prior_loss_weight .30 --wm_mode_supervision_weight .10 --wm_aux_event_weight .10 --no_wm_aux_event_detach --actor_wrist_geom_grad --pd_leak_slope .05"
PRESET[direct_body_p2_deploy_v3]+=" $P34 --teacher_hold_scale 1.5 --teacher_nonboth_add .60 --teacher_pd_agg mean --teacher_pd_scale 1 --teacher_pd_tail_cap 8"
PRESET[alternating_p2_deploy_v3]+=" $P34 --student_wrist_pd_agg mean --branch_a_pd_agg mean --student_local_term_stages 01,02,04"
unset P34

# P5/P6. Retain pre-upgrade V3 presets for reproducible comparisons.
PRESET[direct_body_p2_deploy_v3_p34]="${PRESET[direct_body_p2_deploy_v3]}"
PRESET[alternating_p2_deploy_v3_p34]="${PRESET[alternating_p2_deploy_v3]}"
P56="--solid_tables --grip_reset --recover_heading --replay_classes 20 --freeze_box_weight --parent_split scripts/parent_folds_v3.json"
PRESET[direct_body_p2_deploy_v3]+=" $P56 --teacher_sensor_queue"
PRESET[alternating_p2_deploy_v3]+=" $P56 --causal_velocity --moving_command_override .25 --student_ctx_dim 8 --student_cap_mode matched --student_soft_reg_mode fixed --stratify04 --table_pen_weight .2"
