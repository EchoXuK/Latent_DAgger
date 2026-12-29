# 累计变更 · gemini-round-2 · main 2fa614d45d71 · 源码 7a87a4639b76

```text
 deploy/configs/g1_box_carry_sim2sim.yaml |   1 +
 deploy/controller/command_manager.py     |   8 +-
 deploy/controller/fsm.py                 |  10 ++-
 deploy/controller/zero_lock.py           |  82 ++++++++++++++++++++
 deploy/run_sim2sim.py                    |  21 +++++
 deploy/tests/test_deploy_sim2sim.py      |  66 ++++++++++++++++
 pyproject.toml                           |   3 +
 scripts/presets.sh                       |   2 +-
 scripts/train.sh                         |   3 +
 src/blinkmimic/box_carry.py              |   6 +-
 src/blinkmimic/carry_gate.py             |  25 ++++--
 src/blinkmimic/carry_task.py             | 135 +++++++++++++++++++++++++++-----
 src/blinkmimic/cmd_gen.py                |  33 +++++++-
 src/blinkmimic/evaluate.py               |  32 ++++++--
 src/blinkmimic/mdp.py                    | 102 +++++++++++++++++++-----
 src/blinkmimic/online_cmd.py             |  12 ++-
 src/blinkmimic/train.py                  |  78 +++++++++++++++----
 src/blinkmimic/tri_training.py           |  28 ++++++-
 src/g1_stand/__init__.py                 | 117 ++++++++++++++++++++++++++++
 tools/eval_zero_cmd_40s.py               |  46 +++++------
 tools/full_library_metrics.py            | 431 +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
 tools/full_library_rollout.py            | 195 ++++++++++++++++++++++++++++++++++++++++++++++
 tools/test_phase1_routeb.py              |  47 ++++++++++-
 tools/test_sugar_gait.py                 | 223 ++++++++++++++++++++++++++++++++++++++++++++++++++++
 tools/test_tri_latent.py                 |   7 +-
 tools/test_zero_stand.py                 | 183 +++++++++++++++++++++++++++++++++++++++++++
 26 files changed, 1786 insertions(+), 110 deletions(-)
```

## scripts/presets.sh 相对 main

```diff
diff --git a/scripts/presets.sh b/scripts/presets.sh
index 4ba3a33..ef5226e 100755
--- a/scripts/presets.sh
+++ b/scripts/presets.sh
@@ -29,10 +29,10 @@ declare -A PRESET=(
   [tri_latent]="--num_envs 1024 --buffer_steps 1000 --hist 10 --pi_batch 1024 --wm_hidden 1024,1024,1024 --wm_structured --bin_fix --fail_reset 0.3 --contact_reward 0.25 --ref_contact_fix --no_sync --fused_adam --fused_rot --compile_more --cuda_graph --graph_early --iterations 8000 --ckpt_every 2000 --ckpt_minutes 10"
 )
 PRESET[direct_body_p2_fast]="${PRESET[direct_body_p2]} --utd 0.8 --pi_lr_mult 3.0 --iterations 8000"
 PRESET[alternating_p2_fast]="${PRESET[alternating_p2]/--iterations 6000/--iterations 8500} --utd 0.8 --rung_steps 300 --gate_interval 300 --stage2_pass_windows 1"
 PRESET[alternating_p2_fast]="${PRESET[alternating_p2_fast]/--stage3_decay_iters 3000/--stage3_decay_iters 2500}"
 PRESET[direct_body_p2_deploy]="${PRESET[direct_body_p2_fast]} --render_mesh_dedup on --dr_profile deploy_v1 --motion_dir box_carry_three_stage_v2/augmented_zero_stand"
 PRESET[alternating_p2_deploy]="${PRESET[alternating_p2_fast]/--teacher_ckpt logs\/direct_body_p2_2h_s0\/last.pt/--teacher_ckpt logs/teacher_joint16_2h_s0/last.pt} --dr_profile deploy_v1 --zero_cmd_stab_weight 0.15 --safe_yaw_cmd --motion_dir box_carry_three_stage_v2/augmented_zero_stand_v2"
 PRESET[alternating_p2_deploy]="${PRESET[alternating_p2_deploy]/--gate_interval 300/--gate_interval 150}"
-PRESET[alternating_p2_deploy_v2]="${PRESET[alternating_p2_deploy]} --causal_ramp_aug_prob 0.5 --causal_ramp_supervise --online_zero_cmd_prob 0.25 --online_override_pure_cmd --student_keep_local_safety --imagine_sensor_delay --replay_policy_depth --aux_geom_at_img_time --student_causal_heading --student_wrist_pd_scale 1.0 --student_wrist_pd_tail_cap 8.0 --loaded05_slip_weight 0.5 --loaded05_detach_weight 0.5 --loaded05_box_still_weight 0.25 --student_local_term_stages 02,04 --cmd_align_live_actor --stage2_loaded05_p_min 0.75 --critic_prev_action --cmd_norm_include_online --student_unified_cmd_opt --critic_mask_unboxed"
+PRESET[alternating_p2_deploy_v2]="${PRESET[alternating_p2_deploy]/--zero_cmd_stab_weight 0.15/--zero_cmd_stab_weight 0} --zero_cmd_cont_stab_weight 0.7 --zero_cmd_rel_weight 0.05 --online_zero_hold_steps 180 --causal_ramp_aug_prob 0.5 --causal_ramp_supervise --online_zero_cmd_prob 0.25 --online_override_pure_cmd --student_keep_local_safety --imagine_sensor_delay --replay_policy_depth --aux_geom_at_img_time --student_causal_heading --student_wrist_pd_scale 1.0 --student_wrist_pd_tail_cap 8.0 --loaded05_slip_weight 0.5 --loaded05_detach_weight 0.5 --loaded05_box_still_weight 0.25 --student_local_term_stages 02,04 --cmd_align_live_actor --stage2_loaded05_p_min 0.75 --critic_prev_action --cmd_norm_include_online --student_unified_cmd_opt --critic_mask_unboxed"
 unset BLINKMIMIC_COMMON BLINKMIMIC_UPDATE DIRECT_BODY_COMMON DIRECT_BODY DIRECT_BODY_CAUSAL P2_COMMAND
```
