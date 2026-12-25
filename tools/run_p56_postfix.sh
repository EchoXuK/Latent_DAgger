#!/usr/bin/env bash
# Post-fix (F1-F9) 400-step P5/P6 14-arm paired ablation & evaluation suite.
#
# Single-GPU one-time trainreg launch:
#   GPU_ID=1 trainreg run -- bash tools/run_p56_postfix.sh
#
# Multi-GPU sharded launch (e.g. 3 GPUs in parallel terminals, then summarize on CPU):
#   GPU_ID=1 WORKER=1/3 trainreg run -- bash tools/run_p56_postfix.sh
#   GPU_ID=2 WORKER=2/3 trainreg run -- bash tools/run_p56_postfix.sh
#   GPU_ID=3 WORKER=3/3 trainreg run -- bash tools/run_p56_postfix.sh
#   bash tools/run_p56_postfix.sh --summarize
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -z ${PYTHON:-} ]]; then
  if [[ -x .venv/bin/python ]]; then
    PYTHON="$PWD/.venv/bin/python"
  elif [[ -x ../blinkmimic/.venv/bin/python ]]; then
    PYTHON="$PWD/../blinkmimic/.venv/bin/python"
  else
    echo "Cannot locate project Python interpreter; set PYTHON=/path/to/python" >&2
    exit 2
  fi
fi
export PYTHON PYTHONPATH=src:.
export R="${R:-results/p56_v3_r2}"
export RUN_PREFIX="${RUN_PREFIX:-logs/p56_r2_}"
export STEPS="${STEPS:-400}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-3}"

ALL_TRIALS=(
  teacher replay16 dynamic_box no_delay
  base legacy_cap ratio old_velocity no_moving old_reset old_critic no_collision no_grip old_heading
)

mkdir -p "$R/logs" "$R/paired"

ensure_migrated() {
  local teacher_src="${TEACHER_FULL:-logs/teacher_joint16_v2_s0/full_I008000.pt}"
  local student_src="${STUDENT_FULL:-../blinkmimic/logs/alternating_p2_deploy_v2_r3_s0/last.pt}"
  if [[ ! -s "$R/teacher.pt" ]]; then
    echo "[migrate] $teacher_src -> $R/teacher.pt"
    CUDA_VISIBLE_DEVICES="" "$PYTHON" tools/migrate_v3.py "$teacher_src" "$R/teacher.pt"
  fi
  if [[ ! -s "$R/student.pt" ]]; then
    echo "[migrate] $student_src -> $R/student.pt"
    CUDA_VISIBLE_DEVICES="" "$PYTHON" tools/migrate_v3.py "$student_src" "$R/student.pt"
  fi
  CUDA_VISIBLE_DEVICES="" "$PYTHON" - "$R/teacher.pt" "$R/student.pt" <<'PY'
import sys, torch
for path in sys.argv[1:]:
    ck = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    bias = ck["decoders"]["depth_box_head.2.bias"][10:14].tolist()
    if [round(x, 3) for x in bias] != [-1.5, 0.0, 0.0, -1.5]:
        raise SystemExit(f"ERROR: {path} has stale pre-fix depth_box_head bias {bias}; re-migrate into a clean R dir")
PY
}

summarize_only() {
  local compare_arg=()
  if [[ -f results/p56_v3/paired_summary.json ]]; then
    compare_arg=(--compare results/p56_v3/paired_summary.json)
  fi
  CUDA_VISIBLE_DEVICES="" "$PYTHON" tools/p56_results.py "$R" \
    --teacher-prefix "$RUN_PREFIX" --student-prefix "$RUN_PREFIX" \
    --steps "$STEPS" "${compare_arg[@]}"
}

ensure_migrated

if [[ "${1:-}" == "--summarize" ]]; then
  summarize_only
  exit 0
fi

if [[ -n "${GPU_ID:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPU_ID"
fi
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Please specify GPU_ID=<id> (or CUDA_VISIBLE_DEVICES=<id>)" >&2
  exit 2
fi

worker_idx=1
worker_cnt=1
if [[ -n "${WORKER:-}" ]]; then
  if [[ ! "$WORKER" =~ ^([1-9][0-9]*)/([1-9][0-9]*)$ ]]; then
    echo "Invalid WORKER='$WORKER' (expected K/N, e.g. 1/3)" >&2
    exit 2
  fi
  worker_idx="${BASH_REMATCH[1]}"
  worker_cnt="${BASH_REMATCH[2]}"
  if (( worker_idx > worker_cnt )); then
    echo "Invalid WORKER='$WORKER' (K > N)" >&2
    exit 2
  fi
fi

if (( $# > 0 )); then
  selected=("$@")
else
  selected=()
  for i in "${!ALL_TRIALS[@]}"; do
    if (( (i % worker_cnt) + 1 == worker_idx )); then
      selected+=("${ALL_TRIALS[$i]}")
    fi
  done
fi

echo "[p56_postfix] GPU=${CUDA_VISIBLE_DEVICES} WORKER=${worker_idx}/${worker_cnt} STEPS=${STEPS} R=${R}"
echo "[p56_postfix] Trials (${#selected[@]}): ${selected[*]}"

for trial in "${selected[@]}"; do
  out="${RUN_PREFIX}${trial}"
  target_it=$((8500 + STEPS))
  nf_col=19
  case "$trial" in
    teacher|replay16|dynamic_box|no_delay) target_it=$((8000 + STEPS)) ;;
  esac

  if [[ -s "$out/last.pt" && -s "$out/train_log.csv" ]] && \
     [[ "$(tail -1 "$out/train_log.csv" | cut -d, -f1,${nf_col})" == "${target_it},0" ]]; then
    echo "[skip-train] $trial already finished at it=${target_it} with nonfinite=0"
  else
    if [[ -e "$out" ]]; then
      echo "ERROR: incomplete output dir '$out' already exists; remove it or set a fresh RUN_PREFIX" >&2
      exit 1
    fi
    echo "[$(date '+%F %T')] [train] $trial -> $out (target_it=${target_it})"
    OUT_DIR="$out" bash tools/p56_ablation.sh "$trial" > "$R/logs/train_${trial}.log" 2>&1
    actual="$(tail -1 "$out/train_log.csv" | cut -d, -f1,${nf_col})"
    if [[ "$actual" != "${target_it},0" ]]; then
      echo "ERROR: $trial ended with (it,nonfinite)=($actual), expected (${target_it},0)" >&2
      exit 1
    fi
  fi

  if [[ -s "$R/paired/${trial}.json" ]]; then
    echo "[skip-eval] $trial already has $R/paired/${trial}.json"
  else
    echo "[$(date '+%F %T')] [eval]  $trial -> $R/paired/${trial}.json"
    bash tools/p56_evaluate.sh "$trial"
  fi
done

if (( worker_cnt == 1 && $# == 0 )); then
  echo "[$(date '+%F %T')] [summary] Computing paired 14-arm summary & pre/post comparison"
  summarize_only
else
  echo "[$(date '+%F %T')] Worker ${worker_idx}/${worker_cnt} finished. Once all workers complete, run:"
  echo "  bash tools/run_p56_postfix.sh --summarize"
fi
