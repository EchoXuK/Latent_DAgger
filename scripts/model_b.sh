#!/usr/bin/env bash
# Reproduce the Dec 16 Model B run from the repository root.
set -euo pipefail
cd "$(dirname "$0")/.."
run=logs/model_b_alternating_10d_2h_s0_20261216_1352
teacher=logs/direct_body_p2_2h_s0/last.pt
export PYTHON=${PYTHON:-.venv/bin/python} PYTHONPATH=src
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-3}

usage() {
  echo "Usage: $0 verify | {smoke|eval} [7704|7276|5202] [output.json] | {train|resume} NEW_LOG_DIR" >&2
  exit 2
}

check_weight() {
  local row
  row=$(awk -v path="$1" '$2 == path {print}' "$run/SHA256SUMS")
  if [[ -z "$row" ]] || ! sha256sum --check --quiet <<< "$row"; then
    echo "Missing or damaged checkpoint. Run git lfs pull --include='$1' and retry." >&2
    exit 1
  fi
}

case ${1:-} in
  verify)
    (( $# == 1 )) || usage
    sha256sum --check --quiet "$run/SHA256SUMS"
    sha256sum --check --quiet "$run/start.sha256"
    sha256sum --check --quiet docs/model_b_audit/sources.sha256
    exec "$PYTHON" tools/verify_model_b.py "$run" "$teacher"
    ;;
  smoke|eval)
    (( $# <= 3 )) || usage
    step=${2:-7704}
    case $step in 5202|7276|7704) ;; *) usage ;; esac
    ckpt="$run/ckpt_00$step.pt"
    check_weight "$ckpt"
    output=${3:-results/model_b_${step}_$1.json}
    mkdir -p "$(dirname "$output")"
    extra=()
    if [[ $1 == smoke ]]; then extra=(--eval_steps 8); fi
    echo "Student $step, $1 -> $output"
    exec "$PYTHON" -m blinkmimic.evaluate --run_dir "$run" --ckpt "$ckpt" \
      --eval_branch student --seed 0 --repeats 1 --pair_details "${extra[@]}" --output "$output"
    ;;
  train|resume)
    (( $# == 2 )) && [[ -n $2 ]] || usage
    if [[ $1 == train ]]; then
      check_weight "$teacher"
      source_args=(--teacher_ckpt "$teacher" --max_hours 2)
    else
      check_weight "$run/last.pt"
      # The clock in last.pt already includes the original two hours.
      source_args=(--resume "$run/last.pt")
    fi
    mkdir -p "$(dirname "$2")"
    mkdir "$2"   # Refuse to overwrite any existing run.
    exec bash scripts/train.sh "$2" --preset alternating_p2 --seed 0 --iterations 12000 \
      --utd 0.4 --throughput_every 20 "${source_args[@]}"
    ;;
  *) usage ;;
esac
