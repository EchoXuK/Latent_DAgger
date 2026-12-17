#!/bin/bash
# Usage: bash scripts/train.sh <log_dir> [--preset NAME] [extra train.py flags]
# Python: $PYTHON, default "uv run --no-sync python" with the prepared environment.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/presets.sh
LOG_DIR=${1:?usage: bash scripts/train.sh <log_dir> [train.py flags]}; shift
task=
policy_mode=
variant=
student=
resume=
requested_preset=
forward=()
while (($#)); do
  case "$1" in
    --preset)
      requested_preset=${2:?--preset needs a name}
      shift 2
      ;;
    --preset=*)
      requested_preset=${1#--preset=}
      shift
      ;;
    *)
      forward+=("$1")
      shift
      ;;
  esac
done
prev=
for arg in "${forward[@]}"; do
  if [[ "$prev" == --resume ]]; then
    resume=$arg
  elif [[ "$arg" == --resume=* ]]; then
    resume=${arg#--resume=}
  elif [[ "$prev" == --tri_variant ]]; then
    variant=$arg
  elif [[ "$arg" == --tri_variant=* ]]; then
    variant=${arg#--tri_variant=}
  elif [[ "$prev" == --student_mode ]]; then
    student=$arg
  elif [[ "$arg" == --student_mode=* ]]; then
    student=${arg#--student_mode=}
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
saved_args=()
if [[ -n "$resume" ]]; then
  saved=$(${PYTHON:-uv run --no-sync python} -c '
import sys, torch
checkpoint = torch.load(sys.argv[1], mmap=True, map_location="cpu", weights_only=False)
args = checkpoint["args"]
requested, student = sys.argv[2:4]
print(args.get("task","tracking"), args.get("policy_mode","legacy"), args.get("tri_variant") or "original",
      args.get("student_mode") or "off")
if args.get("tri_variant") == "direct_body_p2" and args.get("student_mode") in ("shadow", "alternating"):
    migrating = args["student_mode"] == "shadow" and (requested == "alternating_p2" or student == "alternating")
    options = "num_envs wm_opt pi_opt wm_batch pi_batch wm_hidden wm_window hist horizon buffer_steps warmup_steps depth_chunk amp seed utd"
    options += " render_mesh_dedup render_reset_subset motion_dir carry_nconmax critic_cadence wrist_sampling"
    options += " cmd_lr cmd_lr_min cmd_action_weight stage1_wm_updates stage1_5_iters pi_warmup_iters pi_lr anchor_weight gate_chunk_envs stage2_cmd_bptt_lr"
    options += " student_reward_blend stage3_dagger_weight tracking_gate_min"
    if checkpoint.get("alternating_gate_version", 1) >= 4 or args.get("dagger_weight") != 0.5:
        options += " dagger_weight"
    if not migrating:
        options += " iterations pi_ema log_every"
    print("--cmd_dim={}".format(args.get("cmd_dim", 7)))
    for key in options.split():
        if args.get(key) is not None:
            print(f"--{key}={args[key]}")
    if args.get("stage3_unfreeze_depth"):
        print("--stage3_unfreeze_depth")
    if args.get("predict_rel_root"):
        print("--predict_rel_root")
    if args.get("student_track_term"):
        print("--student_track_term")
' "$resume" "$requested_preset" "$student")
  mapfile -t saved_lines <<< "$saved"
  read -r saved_task saved_mode saved_variant saved_student <<< "${saved_lines[0]}"
  saved_args=("${saved_lines[@]:1}")
  task=${task:-$saved_task}
  policy_mode=${policy_mode:-$saved_mode}
  variant=${variant:-$saved_variant}
  student=${student:-$saved_student}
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
case "$variant" in
  direct_body|direct_body_p0|direct_body_p1|direct_body_p2) preset=$variant ;;
esac
if [[ "$student" == shadow || "$student" == alternating ]]; then
  preset=$student
  if [[ "$variant" == direct_body_p2 ]]; then
    preset=${student}_p2
  fi
fi
preset=${requested_preset:-$preset}
if [[ ! "$preset" =~ ^[a-zA-Z0-9_]+$ || ! ${PRESET[$preset]+known} ]]; then
  echo "Unknown preset: $preset" >&2
  exit 2
fi
read -r -a preset_flags <<< "${PRESET[$preset]}"
if [[ -n "$resume" ]]; then
  resumable=()
  skip=0
  for arg in "${preset_flags[@]}"; do
    if ((skip)); then
      skip=0
    elif [[ "$arg" == --teacher_ckpt ]]; then
      skip=1
    elif [[ "$arg" == --predict_rel_root || "$arg" == --student_track_term ]]; then
      continue
    else
      resumable+=("$arg")
    fi
  done
  preset_flags=("${resumable[@]}")
fi
mkdir -p "$LOG_DIR"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}  # the reference runs used 4 CPU threads
PYTHONPATH=src ${PYTHON:-uv run --no-sync python} -u -m blinkmimic.train --log_dir "$LOG_DIR" --task "$task" --policy_mode "$policy_mode" \
  "${preset_flags[@]}" "${saved_args[@]}" "${forward[@]}" 2>&1 \
  | tee "$LOG_DIR/stdout.log"
