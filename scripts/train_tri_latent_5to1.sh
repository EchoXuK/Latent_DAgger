#!/usr/bin/env bash
# Fresh seed-0 run. Benchmark the joint schedule before starting the two-hour training clock.
set -euo pipefail
cd "$(dirname "$0")/.."
run_dir=${1:-logs/box_carry_tri_latent_5to1_s0_2h}
if (( $# )); then shift; fi
export PYTHON=${PYTHON:-.venv/bin/python}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PYTHONPATH=src
if [[ -e "$run_dir/args.json" ]]; then
    echo "A training run already exists in $run_dir. Pass a new directory for a fresh run." >&2
    exit 1
fi
"$PYTHON" -u tools/bench_tri_latent.py "$run_dir/sweep" --actor_updates 2 --num_envs 7168 8192 9216 "$@"
selection=$("$PYTHON" -c 'import json,sys
w=json.load(open(sys.argv[1]))["winner"]
print(w["num_envs"],w["buffer_steps"])' "$run_dir/sweep/winner.json")
read -r num_envs buffer_steps <<< "$selection"
bash scripts/train.sh "$run_dir" --task box_carry --policy_mode tri_latent \
    --num_envs "$num_envs" --buffer_steps "$buffer_steps" --wm_batches 10 --actor_updates 2 \
    --seed 0 --iterations 100000 --max_hours 2 --ckpt_minutes 5 "$@"
