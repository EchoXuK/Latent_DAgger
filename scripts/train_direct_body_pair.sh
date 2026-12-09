#!/usr/bin/env bash
# Run one arm of the strict, seed-0 comparison on its allocated GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
arm=${1:?expected A or B}
run_dir=${2:?expected a fresh run directory}
case "$arm" in
    A) mode=(--policy_mode tri_latent --tri_variant direct_body) ;;
    B) mode=(--policy_mode legacy) ;;
    *) echo "Expected A or B" >&2; exit 2 ;;
esac
mkdir -p "$run_dir"
run_dir=$(realpath "$run_dir")
if [[ -e "$run_dir/args.json" || -d "$run_dir/source" ]]; then
    echo "Choose a fresh directory for a from-scratch comparison" >&2
    exit 2
fi
mkdir "$run_dir/source"
cp -a src scripts "$run_dir/source/"
ln -s "$PWD/data" "$run_dir/source/data"
ln -s "$PWD/box_carry_three_stage_v2" "$run_dir/source/box_carry_three_stage_v2"
git diff -- src scripts > "$run_dir/source.patch"
git rev-parse HEAD > "$run_dir/base_commit"
export PYTHON="${PYTHON:-$PWD/.venv/bin/python}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
exec bash "$run_dir/source/scripts/train.sh" "$run_dir" --task box_carry "${mode[@]}" \
    --seed 0 --num_envs 3027 --buffer_steps 320 --utd .4 --warmup_steps 64 \
    --wm_window 8 --wm_batch 2048 --wm_batches 5 --actor_updates 1 --critic_cadence actor \
    --pi_batch 2048 --horizon 32 --log_every 100 --ckpt_every 100000 --ckpt_minutes 5 --rolling_full \
    --iterations 25176 --full_at_updates 8582 18828 25176
