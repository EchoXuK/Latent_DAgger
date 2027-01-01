#!/usr/bin/env bash
# GPU_ID=<gpu> trainreg run -- bash scripts/train_teacher_v4.sh --confirm-registered
set -euo pipefail
if [[ ${1:-} == --confirm-registered ]]; then shift; fi
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${GPU_ID:-${CUDA_VISIBLE_DEVICES:-0}}" PYTHON=.venv/bin/python PYTHONPATH=src
case "${MODE:-train}" in
    train) name=v4_teacher_s0; schedule=(--iterations 3500 --wm_only_iters 400 --full_at_iters 400,1500,2000,2500,3000,3500) ;;
    smoke) name=v4_teacher_smoke10; schedule=(--iterations 10 --wm_only_iters 1 --log_every 1 --full_at_iters 1,10) ;;
    *) echo "MODE 仅支持 train 或 smoke" >&2; exit 2 ;;
esac
dest="${OUT_DIR:-logs/$name}"
mkdir -- "$dest" || exit 2
exec bash scripts/train.sh "$dest" --preset direct_body_p2_deploy --task box_carry \
    --num_envs "${NUM_ENVS:-4096}" --motion_dir box_carry_three_stage_v2/augmented_zero_stand_v2 --dr_profile deploy_v1 \
    --wm_lag_mode layer2_structural --wm_joint_contact_modes --wm_joint_prior_head --wm_table_meta \
    --wrist_sampling joint_importance --sugar_gait \
    --v4_all_stage_gait --carry_gait_phase_scale 0.5 \
    --v4_table_clearance --table_pen_weight 2.0 --table_pen_clearance_m 0.005 --table_pen_ref_cap_m 0.003 \
    --teacher_hold_scale 1.5 --teacher_nonboth_add 0.60 --teacher_pd_scale 1.0 --teacher_pd_u0 0.72 \
    --teacher_pd_vel_scale 3.0 --teacher_pd_tail_cap 8.0 \
    --self_col_weight_h 2.0 --self_col_weight_r 1.0 --carry_nconmax 128 \
    --reset_soft_bin_cap 0.005 --teacher_stage04_cap 0.12 --teacher_loaded05_floor 0.06 \
    --joint_replay_proposal support --joint_replay_kappa 4 --eprobe_share 0.15 --loaded05_start_boost 0 \
    --critic_target_tau 0.05 --critic_weight_decay 0.0001 --v4_critic_warmup_iters 50 \
    --lr_decay_iters 8000 --seed 0 "${schedule[@]}" "$@"
