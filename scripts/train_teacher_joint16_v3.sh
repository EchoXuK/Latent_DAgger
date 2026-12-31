#!/usr/bin/env bash
# GPU_ID=<gpu> trainreg run -- scripts/train_teacher_joint16_v3.sh --confirm-registered
set -euo pipefail
if [[ ${1:-} == --confirm-registered ]]; then shift; fi
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${GPU_ID:-${CUDA_VISIBLE_DEVICES:-0}}" PYTHON=.venv/bin/python PYTHONPATH=src
case "${MODE:-train}" in
    train) name=teacher_joint16_v3_s0; schedule=(--iterations 8000 --wm_only_iters 400 --full_at_iters 400,1500,2500,3500,8000) ;;
    smoke) name=teacher_joint16_v3_smoke10; schedule=(--iterations 10 --wm_only_iters 1 --log_every 1 --full_at_iters 1,10) ;;
    *) echo "MODE 仅支持 train 或 smoke" >&2; exit 2 ;;
esac
dest="${OUT_DIR:-logs/$name}"
mkdir -- "$dest" || exit 2
exec bash scripts/train.sh "$dest" --preset direct_body_p2_deploy --task box_carry \
    --num_envs "${NUM_ENVS:-4096}" --motion_dir box_carry_three_stage_v2/augmented_zero_stand_v2 --dr_profile deploy_v1 \
    --wm_lag_mode layer2_structural --wm_joint_contact_modes --wrist_sampling joint_importance --sugar_gait \
    --teacher_hold_scale 1.5 --teacher_nonboth_add 0.60 --teacher_pd_scale 1.0 --teacher_pd_u0 0.72 \
    --teacher_pd_vel_scale 3.0 --teacher_pd_tail_cap 8.0 \
    --self_col_weight_h 2.0 --self_col_weight_r 1.0 --table_pen_weight 1.5 --carry_nconmax 512 \
    --reset_soft_bin_cap 0.005 --teacher_stage04_cap 0.12 --teacher_loaded05_floor 0.06 \
    --joint_replay_proposal support --joint_replay_kappa 4 --eprobe_share 0.15 --loaded05_start_boost 0 \
    --lr_decay_iters 8000 --seed 0 "${schedule[@]}" "$@"
