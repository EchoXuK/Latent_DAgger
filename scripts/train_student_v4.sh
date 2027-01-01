#!/usr/bin/env bash
# GPU_ID=<gpu> trainreg run -- bash scripts/train_student_v4.sh --confirm-registered
set -euo pipefail
if [[ ${1:-} == --confirm-registered ]]; then shift; fi
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${GPU_ID:-${CUDA_VISIBLE_DEVICES:-0}}" PYTHON=.venv/bin/python PYTHONPATH=src
teacher="${TEACHER_CKPT:-logs/v4_teacher_s0/full_I003500.pt}"
[[ -f "$teacher" ]] || { echo "教师检查点不存在 $teacher" >&2; exit 2; }
case "${MODE:-train}" in
    train) name=v4_student_s0; schedule=(--iterations 9450 --stage1_5_iters 150) ;;
    smoke) name=v4_student_smoke10; schedule=(--iterations 10 --log_every 1) ;;
    *) echo "MODE 仅支持 train 或 smoke" >&2; exit 2 ;;
esac
dest="${OUT_DIR:-logs/$name}"
mkdir -- "$dest" || exit 2
exec bash scripts/train.sh "$dest" --preset alternating_p2_deploy_v3 --teacher_ckpt "$teacher" \
    --num_envs "${NUM_ENVS:-4096}" --carry_nconmax 128 --wm_lag_mode layer2_structural \
    --v4_all_stage_gait --carry_gait_phase_scale 0.5 \
    --v4_table_clearance --table_pen_weight 1.5 \
    --v4_idle_posture --idle_arm_quad_weight 0.35 \
    --v4_stratified_starts --stage3_phys_reset --v4_train_dr \
    --stage3_action_noise_min 0.02 --zero_cmd_action_rate_mult 1.0 \
    --v4_causal_critic --critic_target_tau 0.03 --stage1_survival_min 0.75 \
    --ckpt_minutes 15.0 --log_every 100 "${schedule[@]}" "$@"
