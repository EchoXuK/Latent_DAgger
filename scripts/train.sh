#!/bin/bash
# Usage: bash scripts/train.sh <log_dir> [--task box_carry|tracking] [extra train.py flags]
# Python: $PYTHON, default "uv run --no-sync python" with the prepared environment.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/presets.sh
LOG_DIR=${1:?usage: bash scripts/train.sh <log_dir> [train.py flags]}; shift
task=
policy_mode=
variant=
resume=
prev=
for arg in "$@"; do
  if [[ "$prev" == --resume ]]; then
    resume=$arg
  elif [[ "$arg" == --resume=* ]]; then
    resume=${arg#--resume=}
  elif [[ "$prev" == --tri_variant ]]; then
    variant=$arg
  elif [[ "$arg" == --tri_variant=* ]]; then
    variant=${arg#--tri_variant=}
  elif [[ "$prev" == --task ]]; then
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
if [[ -n "$resume" && ( -z "$task" || -z "$policy_mode" || -z "$variant" ) ]]; then
  saved=$(${PYTHON:-uv run --no-sync python} -c '
import sys, torch
args = torch.load(sys.argv[1], mmap=True, map_location="cpu", weights_only=False)["args"]
print(args.get("task","tracking"), args.get("policy_mode","legacy"), args.get("tri_variant") or "original")
' "$resume")
  read -r saved_task saved_mode saved_variant <<< "$saved"
  task=${task:-$saved_task}
  policy_mode=${policy_mode:-$saved_mode}
  variant=${variant:-$saved_variant}
fi
task=${task:-box_carry}
policy_mode=${policy_mode:-legacy}
variant=${variant:-original}
case "$task" in
  box_carry) preset=box_carry ;;
  tracking) preset=main ;;
  *) echo "Unknown task: $task (expected box_carry or tracking)" >&2; exit 2 ;;
esac
if [[ "$policy_mode" == tri_latent ]]; then
  preset=tri_latent
fi
if [[ "$variant" == direct_body ]]; then
  preset=direct_body
fi
mkdir -p "$LOG_DIR"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}  # the reference runs used 4 CPU threads
PYTHONPATH=src ${PYTHON:-uv run --no-sync python} -u -m blinkmimic.train --log_dir "$LOG_DIR" --task "$task" --policy_mode "$policy_mode" ${PRESET[$preset]} "$@" 2>&1 \
  | tee "$LOG_DIR/stdout.log"
