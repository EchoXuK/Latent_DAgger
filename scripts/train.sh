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
if [[ -n ${PYTHON:-} && -x ${PYTHON:-} ]]; then
  python_cmd=("$PYTHON")
else
  read -r -a python_cmd <<< "${PYTHON:-uv run --no-sync python}"
fi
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
BLINKMIMIC_USER_ARGS=$("${python_cmd[@]}" -c 'import json,sys; print(json.dumps(sys.argv[1:]))' "${forward[@]}")
export BLINKMIMIC_USER_ARGS
saved_args=()
if [[ -n "$resume" ]]; then
  saved=$("${python_cmd[@]}" -c '
import sys, torch
checkpoint = torch.load(sys.argv[1], mmap=True, map_location="cpu", weights_only=False)
args = checkpoint["args"]
requested, student = sys.argv[2:4]
print(args.get("task","tracking"), args.get("policy_mode","legacy"), args.get("tri_variant") or "original",
      args.get("student_mode") or "off")
for key in "critic_target_tau critic_weight_decay self_col_weight_h self_col_weight_r table_pen_weight teacher_pd_u0 teacher_pd_tail_cap carry_nconmax teacher_stage04_cap teacher_loaded05_floor contact_fail_reset_share teacher_streak_scale wm_aux_event_weight wm_prior_loss_weight wm_mode_supervision_weight teacher_pd_agg joint_replay_proposal joint_replay_kappa joint_replay_mode_score".split():
    if args.get(key) is not None:
        print(f"--{key}={args[key]}")
for key in "sugar_gait wm_prior_detach_multistep wm_aux_event_detach actor_wrist_geom_grad".split():
    if args.get(key) is not None:
        print(("--" if args[key] else "--no_") + key)
for key in ("wm_joint_prior_head", "wm_table_meta", "v4_all_stage_gait", "v4_table_clearance",
            "v4_depth_encoder", "v4_actor_layernorm", "v4_stage3_deploy_rank", "stage3_wm_norm_all"):
    if args.get(key):
        print(f"--{key}")
for key in ("carry_gait_phase_scale", "table_pen_clearance_m", "table_pen_ref_cap_m",
            "depth_inv_weight", "student_depth_dropout", "student_depth_aug_prob",
            "rung3_a_drop_max", "stage3_wm_lr_min", "stage3_critic_lr_min",
            "place_table_clearance_m", "joint_replay_stage34_floor"):
    if args.get(key) is not None:
        print(f"--{key}={args[key]}")
if args.get("tri_variant") == "direct_body_p2" and (args.get("student_mode") or "off") == "off":
    # Fast and standard teachers share a variant. Recover the actual schedule even without --preset.
    if args.get("wm_joint_contact_modes"):
        print("--wm_joint_contact_modes")
        print("--wrist_sampling=joint_importance")
        for key in "wm_batch wm_window wm_batches num_envs pi_batch depth_chunk seed buffer_steps warmup_steps horizon hist log_every".split():
            print(f"--{key}={args[key]}")
    for key in ("utd", "pi_lr_mult", "iterations", "render_reset_subset", "render_mesh_dedup", "motion_dir", "dr_profile"):
        if args.get(key) is not None:
            print(f"--{key}={args[key]}")
elif args.get("tri_variant") == "direct_body_p2" and args.get("student_mode") in ("shadow", "alternating"):
    migrating = args["student_mode"] == "shadow" and (requested in ("alternating_p2", "alternating_p2_fast", "alternating_p2_deploy", "alternating_p2_deploy_v2", "alternating_p2_deploy_v3") or student == "alternating")
    options = "num_envs wm_opt pi_opt wm_batch pi_batch wm_hidden wm_window hist horizon buffer_steps warmup_steps depth_chunk amp seed"
    if not (migrating and requested in ("alternating_p2_fast", "alternating_p2_deploy", "alternating_p2_deploy_v2", "alternating_p2_deploy_v3")):
        options += " utd"
    options += " render_mesh_dedup render_reset_subset motion_dir dr_profile critic_cadence wrist_sampling"
    options += " cmd_lr cmd_lr_min cmd_action_weight stage1_wm_updates stage1_5_iters pi_warmup_iters pi_lr anchor_weight gate_chunk_envs stage2_cmd_bptt_lr"
    if not migrating:
        for key in ("zero_cmd_cont_stab_weight", "zero_cmd_rel_weight"):
            print(f"--{key}={args.get(key, 0.)}")
        # Missing fields inherit the requested preset, or the legacy parser defaults without one.
        options += " zero_cmd_sym_weight zero_cmd_empty_sym_mult stage2_min_dagger_frac stage3_min_iters"
        options += " stage2_zero_decouple_rung stage3_zero_dagger_scale stage3_zero_fit_act_scale stage3_zero_fit_latent_scale"
    options += " zero_cmd_stab_weight student_reward_blend stage3_dagger_weight tracking_gate_min stage1_survival_min"
    options += " l05_fit_latent_scale l05_fit_act_scale l05_dagger_scale loaded05_slip_weight loaded05_detach_weight"
    options += " loaded05_box_still_weight place_tilt_mode place_tilt_margin student_local_term_stages"
    options += " online_zero_cmd_prob online_zero_hold_steps causal_ramp_aug_prob stage2_loaded05_p_min"
    options += " student_wrist_pd_scale student_wrist_pd_tail_cap student_wrist_pd_u0 student_wrist_pd_agg student_cmd_fit_weight student_cmd_rl_weight"
    options += " branch_a_hold_scale branch_a_nonboth_add branch_a_pd_scale branch_a_pd_u0 branch_a_pd_vel_scale branch_a_pd_tail_cap branch_a_pd_agg"
    for key in (*"causal_ramp_supervise cmd_norm_include_online imagine_sensor_delay aux_geom_at_img_time student_causal_heading cmd_causal_align student_local_ref_reward soft_dagger_domain_exit student_keep_local_safety cmd_align_live_actor student_unified_cmd_opt".split(), "replay_policy_depth", "critic_prev_action", "critic_mask_unboxed"):
        if args.get(key) is not None:
            print(("--" if args[key] else "--no_") + key)
    options += " rung_steps gate_interval stage2_pass_windows"
    options += " stage3_lr_min stage3_decay_iters stage3_decay_start"
    if checkpoint.get("alternating_gate_version", 1) >= 4 or args.get("dagger_weight") != 0.5:
        options += " dagger_weight"
    if not migrating:
        options += " iterations pi_ema log_every"
        if args.get("dr_profile") == "deploy_v1" and args["student_mode"] == "alternating":
            options += " deploy_eval_envs deploy_eval_steps stage3_safety_every"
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
    if args.get("safe_yaw_cmd"):
        print("--safe_yaw_cmd")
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
# Filter only the preset. Keep user paths, one-shot migration arguments and overrides intact and last.
if [[ -n "$resume" ]]; then
  resumable=()
  skip=0
  for arg in "${preset_flags[@]}"; do
    if ((skip)); then
      skip=0
    elif [[ "$arg" == --teacher_ckpt ]]; then
      skip=1
    elif [[ "$arg" == --teacher_ckpt=* || "$arg" == --predict_rel_root || "$arg" == --student_track_term || "$arg" == --safe_yaw_cmd ]]; then
      continue
    else
      resumable+=("$arg")
    fi
  done
  preset_flags=("${resumable[@]}")
fi
mkdir -p "$LOG_DIR"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}  # the reference runs used 4 CPU threads
PYTHONPATH=src "${python_cmd[@]}" -u -m blinkmimic.train --log_dir "$LOG_DIR" --task "$task" --policy_mode "$policy_mode" \
  "${preset_flags[@]}" "${saved_args[@]}" "${forward[@]}" 2>&1 \
  | tee "$LOG_DIR/stdout.log"
