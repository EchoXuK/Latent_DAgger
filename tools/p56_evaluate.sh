#!/usr/bin/env bash
# Evaluate every arm with the same validation clips, physical tables and disturbance tape.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:.
if [[ -z ${PYTHON:-} ]]; then
    if [[ -x .venv/bin/python ]]; then
        PYTHON="$PWD/.venv/bin/python"
    elif [[ -x ../blinkmimic/.venv/bin/python ]]; then
        PYTHON="$PWD/../blinkmimic/.venv/bin/python"
    else
        PYTHON=python3
    fi
fi
root=${R:-results/p56_v3}
mkdir -p "$root/paired"
for trial in "$@"; do
    role=student
    case $trial in
        teacher|no_delay|dynamic_box|replay16) role=teacher ;;
    esac
    run=${RUN_PREFIX:-logs/p56_}$trial
    "${PYTHON:-.venv/bin/python}" -u -m blinkmimic.evaluate --run_dir "$run" --ckpt "$run/last.pt" \
        --eval_branch "$role" --eval_split val --seed 0 --common_disturbance_seed 0 --solid_tables 1 \
        --dr_from self --eval_clutter --pair_details --output "$root/paired/$trial.json" > "$root/paired/$trial.log" 2>&1
done
