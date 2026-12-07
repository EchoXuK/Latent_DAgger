#!/usr/bin/env bash
# Train from scratch (or resume this experiment) and evaluate the final policy and the frozen baseline.
set -euo pipefail
cd "$(dirname "$0")/.."
run_dir=${1:-logs/box_carry_tri_latent_s0}
baseline=${2:-logs/box_carry_php_termination_resume_20261204_gpu1/ckpt_025176.pt}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PYTHONPATH=src
export PYTHON=${PYTHON:-.venv/bin/python}
final="$run_dir/ckpt_008000.pt"
if [[ ! -f "$final" ]]; then
    ${PYTHON} -u tools/bench_tri_latent.py "$run_dir/sweep"
    selection=$(${PYTHON} -c 'import json,sys
w=json.load(open(sys.argv[1]))["winner"]
print(w["num_envs"],w["buffer_steps"])' "$run_dir/sweep/winner.json")
    read -r num_envs buffer_steps <<< "$selection"
    resume=()
    if [[ -f "$run_dir/last.pt" ]]; then
        resume=(--resume "$run_dir/last.pt")
    fi
    bash scripts/train.sh "$run_dir" --task box_carry --policy_mode tri_latent \
        --num_envs "$num_envs" --buffer_steps "$buffer_steps" "${resume[@]}"
fi
for ckpt in "$final" "$baseline"; do
    if [[ "$ckpt" == "$final" ]]; then
        tag=tri_latent
    else
        tag=baseline
    fi
    ${PYTHON} -u -m blinkmimic.evaluate --run_dir "$(dirname "$ckpt")" --ckpt "$ckpt" \
        --output "$run_dir/eval_$tag.json" | tee "$run_dir/eval_$tag.log"
done
${PYTHON} - "$run_dir" <<'PY'
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
reports = [json.loads((run / f"eval_{name}.json").read_text()) for name in ("baseline", "tri_latent")]
baseline, tri = reports
assert set(baseline["per_clip"]) == set(tri["per_clip"])
assert tri["iteration"] == 8000 and tri["n_clips"] == tri["n_rollouts"] == 1036
print("Stage                       Baseline   Three latents    Return (body)    Depth-swap action RMS")
for name, stage in tri["per_stage"].items():
    old = baseline["per_stage"][name]
    count = stage["n_rollouts"]
    print(f"{name:<24} {count-old['n_failed']:4}/{count:<4}    {count-stage['n_failed']:4}/{count:<4}"
          f"          {stage['body_norm_return']:.3f}            {stage['depth_swap_action_rms']:.6f}")
print(f"Total                    {1036-baseline['n_failed']:4}/1036    {1036-tri['n_failed']:4}/1036")
PY
