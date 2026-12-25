#!/usr/bin/env bash
# Frozen release comparison, identical motion order and seed across all profiles.
set -eu
cd "$(dirname "$0")/.."
out=${1:?usage: tools/eval_v3_library.sh NEW_OUTPUT_DIR [--gait-only]}
profiles=(clean deploy_clutter deploy_cal_g1)
case ${2:-} in
    --gait-only) profiles=(gait) ;;
    "") ;;
    *) echo "Unknown option $2" >&2; exit 2 ;;
esac
mkdir -p "$out"
export PYTHONPATH="$PWD/src:$PWD"
for branch in student teacher; do
    model=logs/alternating_p2_deploy_v2_r3_s0/ckpt_008500.pt
    if [[ $branch = teacher ]]; then model=logs/teacher_joint16_v2_s0/full_I008000.pt; fi
    for profile in "${profiles[@]}"; do
        extra=(--solid_tables "${SOLID_TABLES:-0}")
        if [[ $profile == gait ]]; then
            extra+=(--gait_trace "$out/$branch.npz")
        elif [[ $profile != clean ]]; then
            extra+=(--dr_from self --eval_clutter)
        fi
        if [[ $profile = deploy_cal_g1 ]]; then extra+=(--eval_sensor_profile deploy_cal_g1); fi
        prefix="$out/${branch}_$profile"
        echo "Evaluating $prefix"
        "${PYTHON:-.venv/bin/python}" -u -m blinkmimic.evaluate --run_dir "$(dirname "$model")" \
            --ckpt "$model" --motion_dir box_carry_three_stage_v2/augmented_zero_stand_v2 \
            --eval_branch "$branch" --eval_split all --seed 0 --pair_details "${extra[@]}" \
            --output "$prefix.json" > "$prefix.log" 2>&1
    done
done
