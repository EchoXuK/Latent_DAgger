#!/usr/bin/env bash
# Run one isolated fork under trainreg with a migrated, full checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
trial=${1:?trial name}
root=${R:-results/p56_v3}
out=${OUT_DIR:-logs/p56_$trial}
if [[ -z ${PYTHON:-} ]]; then
  if [[ -x .venv/bin/python ]]; then
    export PYTHON="$PWD/.venv/bin/python"
  elif [[ -x ../blinkmimic/.venv/bin/python ]]; then
    export PYTHON="$PWD/../blinkmimic/.venv/bin/python"
  fi
fi
steps=${STEPS:-200}
[[ $steps =~ ^[1-9][0-9]*$ ]] || { echo "Invalid STEPS=$steps" >&2; exit 2; }
role=student
iterations=$((8500 + steps))
extra=(--stage3_safety_every 0 --student_cap_mode matched --student_ctx_dim 8 --causal_velocity --moving_command_override .25 --stratify04 --table_pen_weight .2)
case $trial in
 base) ;;
 legacy_cap) extra+=(--student_cap_mode legacy) ;;
 ratio) extra+=(--student_soft_reg_mode ratio) ;;
 old_velocity) extra+=(--no-causal_velocity) ;;
 no_moving) extra+=(--moving_command_override 0) ;;
 old_reset) extra+=(--no-stratify04) ;;
 old_critic) extra+=(--student_ctx_dim 0) ;;
 replay16|dynamic_box|teacher|no_delay)
    role=teacher; iterations=$((8000 + steps)); extra=(--teacher_sensor_queue --eprobe_share 0)
    case $trial in
      replay16) extra+=(--replay_classes 16) ;;
      dynamic_box) extra+=(--no-freeze_box_weight) ;;
      no_delay) extra+=(--no-teacher_sensor_queue) ;;
    esac ;;
 no_collision) extra+=(--no-solid_tables) ;;
 no_grip) extra+=(--no-grip_reset) ;;
 old_heading) extra+=(--no-recover_heading) ;;
 *) echo "Unknown trial $trial" >&2; exit 2 ;;
esac
mkdir "$out"
exec bash scripts/train.sh "$out" --resume "$root/$role.pt" --diagnostic_fork --iterations "$iterations" \
    --motion_dir box_carry_three_stage_v2/augmented_zero_stand_v2 --parent_split scripts/parent_folds_v3.json \
    --num_envs 512 --pi_batch 256 --wm_batch 256 --depth_chunk 512 --buffer_steps 80 --log_every 10 \
    --solid_tables --grip_reset --recover_heading --replay_classes 20 --freeze_box_weight "${extra[@]}"
