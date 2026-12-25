#!/usr/bin/env bash
# GPU_ID=<free GPU> trainreg run -- scripts/train_teacher_joint16.sh --confirm-registered
set -euo pipefail
cd "$(dirname "$0")/.."
die() { echo "$*" >&2; exit 2; }
[[ ${GPU_ID:-} =~ ^[0-9]+$ ]] || die '请指定单张 GPU_ID'
[[ $# == 1 && $1 == --confirm-registered ]] || die '请先完成 trainreg 登记并传入 --confirm-registered'
export CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHON=.venv/bin/python PYTHONPATH=src
case "${MODE:-train}" in
    train) name=teacher_joint16_s0; schedule=(--iterations 8000 --wm_only_iters 400 --full_at_iters 400,1500,2500,3500,8000) ;;
    # Allow enough actor and critic updates to exercise CUDA graph capture and replay.
    smoke) name=teacher_joint16_smoke10; schedule=(--iterations 10 --wm_only_iters 1 --log_every 1 --full_at_iters 1,10) ;;
    *) die 'MODE 仅支持 train 或 smoke' ;;
esac
extra=()
if [[ ${JOINT16_V2:-0} == 1 ]]; then
    name=${name/teacher_joint16_/teacher_joint16_v2_}
    extra=(--reset_soft_bin_cap "${SOFT_BIN_CAP:-0.005}" --teacher_stage04_cap "${STAGE04_CAP:-0.12}"
           --teacher_loaded05_floor "${LOADED05_FLOOR:-0.06}" --teacher_pd_tail_cap "${PD_TAIL_CAP:-8.0}"
           --joint_replay_proposal "${REPLAY_PROPOSAL:-support}" --joint_replay_kappa "${REPLAY_KAPPA:-4}")
fi
preset=direct_body_p2_deploy
if [[ ${JOINT16_V3:-0} == 1 ]]; then
    preset=direct_body_p2_deploy_v3
    name=${name/teacher_joint16_v2_/teacher_joint16_v3_}
    PYTHON=${V3_PYTHON:-.venv/bin/python}
    extra+=(--fold "${FOLD:-0}")
    if [[ ${MODE:-train} == smoke ]]; then
        extra+=(--eta_smoke --num_envs 512 --wm_batch 256 --pi_batch 256 --buffer_steps 80 --depth_chunk 512)
    fi
fi
dest="${OUT_DIR:-logs/$name}"
[[ $dest =~ ^logs/teacher_joint16_[a-zA-Z0-9_-]+$ ]] || die '须使用独立目录 logs/teacher_joint16_*'
mkdir -- "$dest" || die "拒绝覆盖已有目录 $dest"
exec bash scripts/train.sh "$dest" --preset "$preset" --task box_carry \
    --motion_dir box_carry_three_stage_v2/augmented_zero_stand_v2 \
    --wm_lag_mode layer2_structural --wm_joint_contact_modes --wrist_sampling joint_importance \
    --teacher_hold_scale 1.5 --teacher_nonboth_add 0.60 \
    --teacher_pd_scale 1.0 --teacher_pd_u0 0.80 --teacher_pd_vel_scale 3.0 \
    --eprobe_share 0.15 --loaded05_start_boost 0 --lr_decay_iters 8000 --seed 0 "${schedule[@]}" "${extra[@]}"
