#!/bin/bash
# Usage: bash scripts/train.sh <log_dir> [--task box_carry|tracking] [extra train.py flags]
# Python: $PYTHON, default "uv run --no-sync python" with the prepared environment.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/presets.sh
LOG_DIR=${1:?usage: bash scripts/train.sh <log_dir> [train.py flags]}; shift
task=box_carry
policy_mode=legacy
prev=
for arg in "$@"; do
  if [[ "$prev" == --task ]]; then
    task=$arg
  elif [[ "$arg" == --task=* ]]; then
    task=${arg#--task=}
  elif [[ "$prev" == --policy_mode ]]; then
    policy_mode=$arg
  elif [[ "$arg" == --policy_mode=* ]]; then
    policy_mode=${arg#--policy_mode=}
  fi
  prev=$arg
done
case "$task" in
  box_carry) preset=box_carry ;;
  tracking) preset=main ;;
  *) echo "Unknown task: $task (expected box_carry or tracking)" >&2; exit 2 ;;
esac
if [[ "$policy_mode" == tri_latent ]]; then
  preset=tri_latent
fi
mkdir -p "$LOG_DIR"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}  # the reference runs used 4 CPU threads
PYTHONPATH=src ${PYTHON:-uv run --no-sync python} -u -m blinkmimic.train --log_dir "$LOG_DIR" --task "$task" ${PRESET[$preset]} "$@" 2>&1 \
  | tee "$LOG_DIR/stdout.log"
