#!/usr/bin/env bash
# GPU_ID=<gpu> trainreg run -- scripts/train_student_v3.sh --confirm-registered
set -euo pipefail
if [[ ${1:-} == --confirm-registered ]]; then shift; fi
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${GPU_ID:-${CUDA_VISIBLE_DEVICES:-0}}" PYTHON=.venv/bin/python PYTHONPATH=src
teacher="${TEACHER_CKPT:-logs/teacher_joint16_v3_s1/full_I003500.pt}"
[[ -f "$teacher" ]] || { echo "教师检查点不存在 $teacher" >&2; exit 2; }
case "${MODE:-train}" in
    train) name=alternating_p2_deploy_v3_s0; schedule=() ;;
    smoke) name=alternating_p2_deploy_v3_smoke10; schedule=(--iterations 10 --log_every 1) ;;
    *) echo "MODE 仅支持 train 或 smoke" >&2; exit 2 ;;
esac
dest="${OUT_DIR:-logs/$name}"
mkdir -- "$dest" || exit 2
exec bash scripts/train.sh "$dest" --preset alternating_p2_deploy_v3 --teacher_ckpt "$teacher" \
    --num_envs "${NUM_ENVS:-4096}" --compile_more "${schedule[@]}" "$@"
