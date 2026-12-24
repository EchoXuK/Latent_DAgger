#!/usr/bin/env bash
# GPU_ID=<free GPU> trainreg run -- scripts/train_teacher_joint16_v2.sh --confirm-registered
# Set any one to 0 to ablate its effect independently:
# SOFT_BIN_CAP=0.005 (--reset_soft_bin_cap), STAGE04_CAP=0.12 (--teacher_stage04_cap)
# LOADED05_FLOOR=0.06 (--teacher_loaded05_floor), PD_TAIL_CAP=8.0 (--teacher_pd_tail_cap)
# Replay defaults to REPLAY_PROPOSAL=support and REPLAY_KAPPA=4.
# Set REPLAY_PROPOSAL=legacy for the legacy sampling ablation.
# Separate CLI experiments via train.sh (off by default):
# --teacher_pd_agg sum|mean, --teacher_streak_scale, --contact_fail_reset_share
# --joint_replay_mode_score inv_freq
# --wm_aux_event_weight with --wm_aux_event_detach, --wm_mode_supervision_weight
# --wm_joint_prior_head --wm_prior_loss_weight 0.3 --wm_prior_detach_multistep, --actor_wrist_geom_grad
set -euo pipefail
export JOINT16_V2=1
exec bash "$(dirname "$0")/train_teacher_joint16.sh" "$@"
