"""SuperMimic training (SuperMimic paper, Algorithm A.1): collect -> fit world model -> BPTT policy + critic update."""

from __future__ import annotations

import argparse
import sys
import copy
import gc
import json
import itertools
import math
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

parser = argparse.ArgumentParser()
parser.add_argument("--dr_profile", choices=("base", "deploy_v1"), help="physical and sensor DR (inherited from checkpoint)")
parser.add_argument("--wm_joint_wrist_contact", action="store_true",
                    help="Predict a joint 00/01/10/11 wrist distribution in causal carry dynamics")
parser.add_argument("--wm_wrist_contact_modes", action="store_true",
                    help="Mix four wrist-contact residuals into the robot and box dynamics")
parser.add_argument("--wm_joint_contact_modes", action="store_true",
                    help="16-way foot/wrist dynamics for a fresh teacher or a matching P2 student")
parser.add_argument("--wm_lag_mode", choices=("auto", "legacy", "layer1_stopgrad", "layer2_structural"), default="auto",
                    help="action routing for fitting, replay and imagination (auto inherits the teacher or resumed mode)")
parser.add_argument("--task", choices=("tracking", "box_carry"), default="tracking")
parser.add_argument("--policy_mode", choices=("legacy", "tri_latent"), default="legacy")
parser.add_argument("--v4_depth_encoder", action="store_true")
parser.add_argument("--v4_actor_layernorm", action="store_true")
parser.add_argument("--depth_inv_weight", type=float, default=.5)
parser.add_argument("--student_depth_dropout", type=float, default=0.)
parser.add_argument("--student_depth_aug_prob", type=float, default=0.0)
parser.add_argument("--tri_variant", choices=("original", "expanded", "direct_body", "direct_body_p0", "direct_body_p1", "direct_body_p2"),
                    help="carry architecture (inherited on resume)")
parser.add_argument("--render_mesh_dedup", choices=("on", "off"), help="deduplicate P2 depth-render meshes (default on)")
parser.add_argument("--render_reset_subset", choices=("on", "off"),
                    help="render small P2 reset batches in a separate context (default off)")
parser.add_argument("--tri_actor_input", choices=("residual", "reencoded"),
                    help="expanded actor imagination input (inherited on resume)")
parser.add_argument("--student_mode", choices=("off", "shadow", "alternating"),
                    help="latent-B distillation or A/B training (inherited on resume)")
parser.add_argument("--warm_start_ckpt", type=str, default=None, help="initialize a fresh tri_latent box-carry teacher from full weights")
parser.add_argument("--freeze_teacher_backbones", action="store_true")
parser.add_argument("--full_at_iters", default="", help="comma-separated iterations for full teacher snapshots")
parser.add_argument("--teacher_hold_scale", type=float, default=0.)
parser.add_argument("--teacher_nonboth_add", type=float, default=0.)
parser.add_argument("--teacher_pd_agg", choices=("lse", "sum", "mean"), default="lse")
parser.add_argument("--joint_replay_proposal", choices=("legacy", "support"), default="legacy")
parser.add_argument("--joint_replay_kappa", type=float, default=4.)
parser.add_argument("--joint_replay_mode_score", choices=("rsqrt", "inv_freq"), default="rsqrt")
parser.add_argument("--joint_replay_stage34_floor", type=float, default=0.0)
parser.add_argument("--wm_joint_prior_head", action="store_true")
parser.add_argument("--wm_table_meta", action="store_true",
                    help="condition object dynamics on heading-relative table geometry")
for flag in ("wm_prior_detach_multistep", "wm_aux_event_detach", "actor_wrist_geom_grad"):
    parser.add_argument("--" + flag, action="store_true", default=flag != "actor_wrist_geom_grad")
    parser.add_argument("--no_" + flag, dest=flag, action="store_false", default=argparse.SUPPRESS)
for key in ("teacher_stage04_cap", "teacher_loaded05_floor", "contact_fail_reset_share", "teacher_streak_scale",
            "wm_aux_event_weight", "wm_prior_loss_weight", "wm_mode_supervision_weight"):
    parser.add_argument("--" + key, type=float, default=.3 if key == "wm_prior_loss_weight" else 0.)
parser.add_argument("--teacher_pd_scale", type=float, default=0.)
parser.add_argument("--teacher_pd_u0", type=float, default=.80)
parser.add_argument("--teacher_pd_vel_scale", type=float, default=3.)
parser.add_argument("--teacher_geom_scale", type=float, default=0.)
parser.add_argument("--teacher_geom_tip_weight", type=float, default=.25)
parser.add_argument("--teacher_pd_tail_cap", type=float, default=0.)
parser.add_argument("--teacher_loaded05_still_scale", type=float, default=0.)
parser.add_argument("--reset_soft_bin_cap", type=float, default=0.)
parser.add_argument("--teacher_warmup_gate", action="store_true")
parser.add_argument("--teacher_warmup_gate_min_pos", type=int, default=20)
parser.add_argument("--no_detach_wrist_state", action="store_true")
parser.add_argument("--migrate_deploy_gate_teacher", help="one-time pre-v6 deploy resume only")
parser.add_argument("--expected_teacher_sha256")
parser.add_argument("--expected_student_sha256")
parser.add_argument("--joint_decay_end", type=int, help="override the checkpoint's joint LR decay endpoint")
parser.add_argument("--deploy_teacher_tapes", nargs="*", help="fixed deployment regression tapes")
parser.add_argument("--deploy_eval_envs", type=int, default=256)
parser.add_argument("--deploy_eval_steps", type=int, default=80)
parser.add_argument("--deploy_gate_only", action="store_true", help="rehearse on a separate seed without training or saving last.pt")
parser.add_argument("--teacher_ckpt", help="full pretrained teacher checkpoint for a fresh latent-B run")
parser.add_argument("--stage1_wm_updates", type=int, help="world-model updates per P2 shadow iteration (default 0)")
parser.add_argument("--stage1_5_iters", type=int, help="P2 conditional Critic warmup length (default 100)")
parser.add_argument("--pi_warmup_iters", type=int, help="P2 alternating Actor LR warmup length (default 100)")
parser.add_argument("--pi_lr", type=float, help="P2 alternating Actor peak LR (default 8e-5)")
parser.add_argument("--anchor_weight", type=float, help="P2 teacher-slice anchor weight (default 0.2)")
parser.add_argument("--dagger_weight", type=float, help="P2 initial student DAgger weight (default 0.25)")
parser.add_argument("--stage2_cmd_bptt_lr", type=float,
                    help="P2 Stage 2 Rung >= 2 command-encoder RL BPTT LR (default 1.5e-5; 0 disables)")
parser.add_argument("--rung_steps", type=int, default=None, help="P2 Stage 2 iterations per rung window (default 500)")
parser.add_argument("--gate_interval", type=int, default=None, help="P2 Stage 2 probe interval (default 100)")
parser.add_argument("--stage2_pass_windows", type=int, default=None, help="consecutive final rung passes (default 2)")
parser.add_argument("--rung3_a_drop_max", type=float, default=.025)
parser.add_argument("--stage1_survival_min", type=float, default=.80,
                    help="minimum Stage 1 survival_50 required for Model B promotion to Stage 1.5 (default 0.80)")
parser.add_argument("--stage2_min_dagger_frac", type=float, default=.2,
                    help="fraction of initial DAgger weight retained on the last Model B rung")
parser.add_argument("--stage3_min_iters", type=int, default=0,
                    help="extend the iteration limit to allow this many steps after entering Stage 3")
parser.add_argument("--gate_chunk_envs", type=int, help="maximum parallel gate worlds (default 512)")
parser.add_argument("--stage3_safety_every", type=int, default=None,
                    help="Stage 3 safety probe period (deploy default 500, otherwise 0 disables)")
parser.add_argument("--stage3_unfreeze_depth", action="store_true", default=None,
                    help="P2 Stage 3 depth-encoder ablation at 0.25 times the Actor LR")
parser.add_argument("--stage3_lr_min", type=float, default=None, help="P2 Stage 3 cosine LR floor (default 3e-6)")
parser.add_argument("--stage3_wm_lr_min", type=float, default=None)
parser.add_argument("--stage3_critic_lr_min", type=float, default=None)
parser.add_argument("--stage3_wm_norm_all", action="store_true")
parser.add_argument("--v4_stage3_deploy_rank", action="store_true")
parser.add_argument("--stage3_decay_iters", type=int, default=None,
                    help="P2 Stage 3 cosine duration (default 3000 iterations, 0 keeps LR at 2e-5)")
parser.add_argument("--stage3_decay_start", type=int, default=None,
                    help="override the Stage 3 start iteration for cosine decay and command BPTT warmup")
parser.add_argument("--alternating_test", choices=("m6", "m3", "m3_smoke"), help="run a P2 curriculum acceptance experiment")
parser.add_argument("--cmd_lr", type=float, help="initial shadow_p2 command learning rate (default 3e-4)")
parser.add_argument("--cmd_lr_min", type=float, help="final shadow_p2 command learning rate (default 6e-5)")
parser.add_argument("--cmd_action_weight", type=float, help="P2 command action-alignment weight (default 8.0)")
parser.add_argument("--predict_rel_root", action="store_true", default=None,
                    help="P2 command-policy ablation that predicts relative-root features")
parser.add_argument("--replay_policy_depth", action="store_true",
                    help="use collected policy depth for command supervision and the first P2 imagination action")
parser.add_argument("--safe_yaw_cmd", action="store_true",
                    help="interpolate unreliable reference headings per clip for command XY velocity")
parser.add_argument("--approach_tilt_mode", choices=("fixed", "ref_margin"),
                    help="training tilt limit for deep approach bends (default fixed)")
parser.add_argument("--approach_tilt_margin", type=float, help="positive reference Rzz margin (default 0.25)")
parser.add_argument("--approach_start_boost", type=float, help="probability of an early approach reset (default 0)")
parser.add_argument("--self_col_weight_h", type=float, default=0.)
parser.add_argument("--self_col_weight_r", type=float, default=0.)
parser.add_argument("--table_pen_weight", type=float, help="carry table penetration penalty (default 0)")
parser.add_argument("--v4_table_clearance", action="store_true", default=False,
                    help="Use signed table clearance and command-relative lift height")
parser.add_argument("--table_pen_clearance_m", type=float, default=.005)
parser.add_argument("--place_table_clearance_m", type=float, default=None)
parser.add_argument("--table_pen_ref_cap_m", type=float, default=.003)
parser.add_argument("--loaded05_slip_weight", type=float, help="loaded05 downward slip penalty (default 0)")
parser.add_argument("--loaded05_detach_weight", type=float, help="loaded05 double release penalty (default 0)")
parser.add_argument("--loaded05_box_still_weight", type=float, help="loaded05 zero-command box motion penalty (default 0)")
parser.add_argument("--loaded05_start_boost", type=float, help="probability of an early loaded05 reset (default 0)")
parser.add_argument("--cmd_dim", type=int, choices=(7, 10),
                    help="P2 command vector dimension: 7 (3D vel + 4-mode) or 10 (+ root_z, pitch, box_z_rel)")
parser.add_argument("--zero_cmd_stab_weight", type=float, default=None,
                    help="P2 penalty for motion at calm zero-velocity commands (default 0)")
parser.add_argument("--v4_idle_posture", action="store_true", default=False,
                    help="Reward relaxed arms and an upright torso during free movement and empty stops")
parser.add_argument("--idle_arm_rest_weight", type=float, default=.25)
parser.add_argument("--idle_waist_zero_weight", type=float, default=.15)
parser.add_argument("--idle_stop_pose_weight", type=float, default=.35)
parser.add_argument("--idle_arm_quad_weight", type=float, default=.8,
                    help="Bounded quadratic arm-rest penalty on empty zero-move/stop under --v4_idle_posture")
parser.add_argument("--student_reward_blend", type=float,
                    help="P2 student blend between reference_reward (0.0) and command_reward (1.0) (default 1.0)")
parser.add_argument("--student_track_term", action="store_true", default=None,
                    help="P2 student termination combines expert tracking termination with physical failure")
parser.add_argument("--stage3_dagger_weight", type=float,
                    help="P2 Stage 3 imagined-DAgger weight; > 0 retains frozen teacher and cmd_aux supervision (default 0.0)")
parser.add_argument("--tracking_gate_min", type=float,
                    help="minimum student_tracking_success required for P2 Stage 3 promotion (default 0.0)")
parser.add_argument("--student_reward", choices=("soft_track", "command"),
                    help="student reward after specialization (default soft_track, inherited on resume)")
parser.add_argument("--carry_nconmax", type=int, help="pooled contact slots per parallel carry world (checked during collection)")
parser.add_argument("--depth_chunk", type=int, default=512, help="target images per detached CNN forward")
parser.add_argument("--robot", type=str, default="g1", help="robot package under blinkmimic/ (g1)")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--iterations", type=int)
parser.add_argument("--buffer_steps", type=int, default=1000)
parser.add_argument("--utd", type=float, default=0.4, help="updates per vectorized simulator step")
parser.add_argument("--horizon", type=int, default=32)
parser.add_argument("--goal_frames", type=int, default=10)
parser.add_argument("--hist", type=int, default=10)
parser.add_argument("--wm_window", type=int, default=8)
parser.add_argument("--wm_batches", type=int, default=10)
parser.add_argument("--stage3_wm_batches", type=int, default=None,
                    help="Override WM batches per iteration in Stage 3; must be >= 1 and divisible by actor_updates")
parser.add_argument("--actor_updates", type=int, default=None,
                    help="actor updates per collection iteration after WM warm-up, evenly interleaved with --wm_batches "
                         "(default 1, inherited on resume)")
parser.add_argument("--critic_cadence", choices=("collection", "actor"),
                    help="fit the critic on each collection's last rollout or after each actor (default collection, inherited on resume)")
parser.add_argument("--wrist_sampling", choices=("native", "uniform", "importance", "balanced", "joint_importance"),
                    help="expanded tri-latent wrist supervision (default native, inherited on resume)")
parser.add_argument("--wm_batch", type=int, default=2048)
parser.add_argument("--pi_batch", type=int, default=4096)
parser.add_argument("--lr", type=float, default=2e-4)
parser.add_argument("--gamma", type=float, default=0.99)
parser.add_argument("--lam", type=float, default=0.95)
parser.add_argument("--action_noise", type=float, default=0.1)
parser.add_argument("--critic_epochs", type=int, default=5)
parser.add_argument("--critic_minibatches", type=int, default=4)
# ---- InstantTrack options (defaults reproduce SuperMimic) ----
parser.add_argument("--wm_hidden", type=str, default="2048,2048,2048", help="world-model MLP widths")
parser.add_argument("--enc_hidden", type=str, default="2048,1024,512,256", help="motion-encoder MLP widths")
parser.add_argument("--dec_hidden", type=str, default="2048,1024,512,256", help="shared-decoder MLP widths")
parser.add_argument("--no_sync", action="store_true", help="remove host-device synchronizations from the update loop")
parser.add_argument("--fail_reset", type=float, default=0.0,
                    help="share of resets sampled one bin before recent termination points (anti-forgetting of hard clips)")
parser.add_argument("--fused_adam", action="store_true", help="fused Adam kernels and a compiled critic update")
parser.add_argument("--pi_beta1", type=float, default=0.9, help="Adam beta1 of the policy (SHAC uses 0.7)")
parser.add_argument("--pi_clip_value", type=float, default=0.1, help="element-wise policy gradient clip after the norm clip (<= 0: off)")
parser.add_argument("--fused_rot", action="store_true", help="elementwise 3x3 products (fused by torch.compile) instead of cuBLAS bmm")
parser.add_argument("--compile_more", action="store_true",
                    help="also compile the per-sim-step MDP heads (reward, termination, obs, goal), the WM normalizer inputs, and the critic bootstrap")  # fmt: skip
parser.add_argument("--pi_ema", type=float,
                    help="Polyak average of the policy weights (decay per update); checkpoints store the average as 'pi'")  # fmt: skip
parser.add_argument("--warmup_steps", type=int, default=64, help="sim steps before any update")
parser.add_argument("--contact_reward", type=float,
                    help="contact and slip weight (default 0.6 for causal carry, evaluation reward unchanged)")
parser.add_argument("--v4_all_stage_gait", action="store_true",
                    help="extend the SUGAR high-kick ceiling and phase reward to carry stages")
parser.add_argument("--carry_gait_phase_scale", type=float, default=.5)
parser.add_argument("--sugar_gait", action="store_true", default=None,
                    help="stateless Joint16 gait rewards and phase-aware termination (default on for fresh Joint16 P2)")
parser.add_argument("--no_sugar_gait", dest="sugar_gait", action="store_false", default=argparse.SUPPRESS)
# ---- method changes of this release (defaults = SuperMimic baseline; scripts/train.sh sets the released recipe) ----
parser.add_argument("--wm_structured", action="store_true",
                    help="semi-implicit world model: velocity increments + position corrections on top of the trapezoidal drift")
parser.add_argument("--wm_mirror", type=float, default=0.0,
                    help="share of each world-model batch replaced by its left-right mirror image (physical symmetry; 0 = off)")
parser.add_argument("--pi_opt", type=str, default="adam", choices=["adam", "muon"],
                    help="policy optimizer: adam, or muon = Muon (Jordan et al. 2024) on the hidden weight matrices of the encoder and "
                         "decoder at Adam's update RMS (same lr), Adam on the first / last layers and vectors")
parser.add_argument("--wm_opt", type=str, default="adam", choices=["adam", "muon"],
                    help="world-model optimizer: adam, or muon = Muon on the hidden weight matrices of the world-model MLP (same "
                         "scheme as --pi_opt muon), Adam elsewhere")
parser.add_argument("--wm_only_iters", type=int, help="world-model-only iterations at the start")
parser.add_argument("--bin_fix", action="store_true",
                    help="correct per-bin reset statistics when several episodes of one step share a bin (env.py _bin_ema)")
parser.add_argument("--pi_lr_mult", type=float, default=None,
                    help="policy learning rate = --lr x this (world model and critic keep --lr)")
parser.add_argument("--lr_decay_ret", type=float, default=0.0,
                    help="progress-triggered decay of --pi_lr_mult (0 = off): once the logged training return (ep_ret_norm) "
                         "reaches this, the policy LR multiplier ramps linearly to 1 over --lr_decay_len iterations")
parser.add_argument("--lr_decay_len", type=int, default=300)
parser.add_argument("--lr_decay_by", type=int, default=0,
                    help="with --lr_decay_ret: start the decay at this iteration at the latest, also if the training return "
                         "has not reached --lr_decay_ret (0 = no deadline)")
parser.add_argument("--ref_contact_fix", action="store_true",
                    help="reference foot contact of the training contact reward from a per-clip calibrated floor "
                         "(height < 5th-percentile + 1.5 cm and horizontal speed < 0.5 m/s) instead of a fixed 4.5 cm")
parser.add_argument("--pi_ref_skip", action="store_true",
                    help="reference-action skip connection, a = (q_ref(f+1) - q0) / alpha + network output")
parser.add_argument("--eprobe_share", type=float,
                    help="reset share for bins before EMA failures (0 = off), before the P1/P2 rare-stage floor. "
                         "The separate deterministic simulator sweeps --eprobe_tile-frame windows with a randomized lead "
                         "every --eprobe_every iterations. P1/P2 rotate up to 128 windows per sweep")
parser.add_argument("--eprobe_tile", type=int)
parser.add_argument("--eprobe_lead_min", type=int)
parser.add_argument("--eprobe_lead_max", type=int)
parser.add_argument("--eprobe_every", type=int)
parser.add_argument("--eprobe_start", type=int, help="first sweep (before it, nearly every probe fails and the focus is ~uniform)")
parser.add_argument("--eprobe_win", type=int, default=10, help="bins (1 s each) before a failure that receive the focus resets")
parser.add_argument("--eprobe_decay", type=float, default=0.5, help="per-sweep decay of the failure counts")
parser.add_argument("--eprobe_graph", action="store_true",
                    help="engineering: one sweep step (observation, policy, simulator step incl. MuJoCo Warp's solver loop, "
                         "bookkeeping) is replayed as a CUDA graph, without the per-step host check for all probes done "
                         "(the sweep always runs lead + tile steps, which every probe needs at most). Same computation; the "
                         "simulator is not bitwise reproducible either way")
parser.add_argument("--eprobe_async", type=int, default=0,
                    help="with --eprobe_graph: run each sweep on a side CUDA stream alongside training, this many sweep steps "
                         "launched per iteration, with a snapshot of the EMA policy taken when the sweep starts; its failures "
                         "update the focus distribution once the last step has run (ceil(steps / this) + 1 iterations later "
                         "instead of at once). 0 = off")
# ---- systems (wall-clock only; the same updates up to floating-point rounding) ----
parser.add_argument("--collect_graph", action="store_true",
                    help="engineering, with --graph_early: one collection step up to the episode ends (observation, policy "
                         "and action noise, simulator step incl. MuJoCo Warp's solver loop, reward, buffer write, normalizer "
                         "updates) is replayed as a CUDA graph; bin statistics and resets of ended episodes stay eager. Same "
                         "computation, different random stream")
parser.add_argument("--reset_masked", action="store_true",
                    help="engineering, with --collect_graph: the episode ends too (bin statistics, resets) as fixed-size masked "
                         "updates inside the collection graph, so a collection step has no host sync; the reset worlds get "
                         "the same values as with ids, random draws are made for all worlds")
parser.add_argument("--graph_early", action="store_true",
                    help="engineering, with --cuda_graph: the replay buffer keeps its fill level on the device and the updates "
                         "are captured at once instead of after the buffer is full (~375 iterations at --utd 0.4). Sampling "
                         "draws uniform floats scaled by the fill level instead of randint: same distribution, different "
                         "random stream")
parser.add_argument("--cuda_graph", action="store_true",
                    help="systems: capture one world-model update and one policy + critic update (forward, backward, optimizer, "
                         "EMA) as CUDA graphs once the replay buffer is full, then replay them (needs --no_sync --fused_adam)")
parser.add_argument("--lr_decay_iters", type=int)
parser.add_argument("--full_at_updates", type=int, nargs="+", default=(),
                    help="save full checkpoints at successful actor updates, stopping at the final requested update (one actor per collection)")
parser.add_argument("--ckpt_every", type=int, default=2000)
parser.add_argument("--ckpt_light", action="store_true", help="periodic checkpoints hold only the deployed policy (what the evaluators read), are written by a background thread, and full checkpoints follow --full_at_updates, --rolling_full and the run end")
parser.add_argument("--rolling_full", action="store_true",
                    help="also atomically refresh full last.pt at each timed policy checkpoint")
parser.add_argument("--ckpt_minutes", type=float, default=3.0, help="also checkpoint every n minutes of training wall-clock")
parser.add_argument("--max_hours", type=float, default=None, help="stop after this much training wall-clock")
parser.add_argument("--throughput_every", type=int, default=0,
                    help="benchmark only: synchronize and record real transition counts every N training iterations")
parser.add_argument("--log_every", type=int, default=50)
parser.add_argument("--motion_dir", type=str, default=None, help="defaults to the robot's motion directory")
parser.add_argument("--log_dir", type=str, default=os.path.join(REPO, "logs", "run"))
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--resume", type=str, default=None)
parser.add_argument("--amp", type=str, default="bf16", choices=["none", "bf16"], help="autocast dtype for MLP matmuls")
parser.add_argument("--l05_dagger_scale", type=float, default=1.)
parser.add_argument("--l05_fit_latent_scale", type=float, default=1.)
parser.add_argument("--l05_fit_act_scale", type=float, default=1.)
parser.add_argument("--place_tilt_mode", choices=("fixed", "directional"), default="fixed")
parser.add_argument("--place_tilt_margin", type=float, default=.25)
parser.add_argument("--student_local_term_stages", default="")
parser.add_argument("--online_override_pure_cmd", action="store_true",
                    help="Use pure command rewards for stops and unsupervised ramps")
parser.add_argument("--v4_stratified_starts", action="store_true")
parser.add_argument("--v4_stage34_start_frac", type=float, default=.15)
parser.add_argument("--v4_trans_start_frac", type=float, default=.25)
parser.add_argument("--stage3_phys_reset", action="store_true")
parser.add_argument("--v4_train_dr", action="store_true")
parser.add_argument("--v4_causal_critic", action="store_true")
parser.add_argument("--v4_critic_warmup_iters", type=int, default=50)
parser.add_argument("--v4_zero_stop", action="store_true")
parser.add_argument("--zero_cmd_action_rate_mult", type=float, default=2.5)
parser.add_argument("--stage3_action_noise_min", type=float)
parser.add_argument("--v4_cmd_decouple", action="store_true")
parser.add_argument("--online_vel_cmd_prob", type=float, default=0.)
parser.add_argument("--stage3_blend_end", type=float)
parser.add_argument("--stage3_dagger_end", type=float)
parser.add_argument("--online_zero_cmd_prob", type=float, default=0.)
parser.add_argument("--online_zero_hold_steps", type=int, default=100)
parser.add_argument("--zero_cmd_cont_stab_weight", type=float, default=0.)
parser.add_argument("--zero_cmd_sym_weight", type=float, default=0.,
                    help="student zero-command mirror equivariance and calm relative-root penalty")
parser.add_argument("--zero_cmd_empty_sym_mult", type=float, default=1.,
                    help="multiply empty-hand symmetry and calm relative-root losses")
parser.add_argument("--critic_target_tau", type=float, default=0.)
parser.add_argument("--critic_weight_decay", type=float, default=0.)
parser.add_argument("--stage2_zero_decouple_rung", type=int, default=-1)
parser.add_argument("--stage3_zero_dagger_scale", type=float, default=1.)
parser.add_argument("--stage3_zero_fit_act_scale", type=float, default=1.)
parser.add_argument("--stage3_zero_fit_latent_scale", type=float, default=1.)
parser.add_argument("--zero_cmd_rel_weight", type=float, default=0.,
                    help="05 static dwell relative-root identity regularization in command fitting")
parser.add_argument("--causal_ramp_aug_prob", type=float, default=0.)


for flag in "cmd_causal_align student_local_ref_reward soft_dagger_domain_exit causal_ramp_supervise cmd_norm_include_online imagine_sensor_delay aux_geom_at_img_time student_causal_heading student_keep_local_safety cmd_align_live_actor student_unified_cmd_opt".split():
    parser.add_argument("--" + flag, action="store_true")
    parser.add_argument("--no_" + flag, dest=flag, action="store_false", default=argparse.SUPPRESS)
parser.add_argument("--student_wrist_pd_scale", type=float, default=0.)
parser.add_argument("--student_wrist_pd_tail_cap", type=float, default=0.)
parser.add_argument("--student_wrist_pd_u0", type=float, default=.80)
parser.add_argument("--student_wrist_pd_agg", choices=("lse", "sum", "mean"), default="lse")
parser.add_argument("--branch_a_hold_scale", type=float, default=None)
parser.add_argument("--branch_a_nonboth_add", type=float, default=None)
parser.add_argument("--branch_a_pd_scale", type=float, default=None)
parser.add_argument("--branch_a_pd_u0", type=float, default=None)
parser.add_argument("--branch_a_pd_vel_scale", type=float, default=None)
parser.add_argument("--branch_a_pd_tail_cap", type=float, default=None)
parser.add_argument("--branch_a_pd_agg", choices=("lse", "sum", "mean"), default=None)
parser.add_argument("--student_cmd_fit_weight", type=float, default=1.)
parser.add_argument("--student_cmd_rl_weight", type=float, default=1.)
parser.add_argument("--stage2_loaded05_p_min", type=float, default=.75)
for flag in ("critic_prev_action", "critic_mask_unboxed"):
    parser.add_argument("--" + flag, action="store_true", default=flag == "critic_prev_action")
for flag in ("student_track_term", "replay_policy_depth", "safe_yaw_cmd", "critic_prev_action", "critic_mask_unboxed"):
    parser.add_argument("--no_" + flag, dest=flag, action="store_false", default=argparse.SUPPRESS)


def parse_local_stages(value):
    names = ("01_approach_lift", "02_carry_move", "03_lower_place", "04_locomotion", "05_zero_stand")
    mapping = {token: i for i, name in enumerate(names) for token in (name, name[:2], str(i))}
    mapping["05_stand_up"] = 4
    result = [False] * len(names)
    if value.strip():
        for token in value.split(","):
            if token.strip() not in mapping:
                parser.error(f"invalid --student_local_term_stages token {token!r}")
            result[mapping[token.strip()]] = True
    return tuple(result)


def effective_action_noise(iteration, gate, args, *, model_b_alternating=None):
    if model_b_alternating is None:
        model_b_alternating = MODEL_B_ALTERNATING
    minimum = args.stage3_action_noise_min
    if not model_b_alternating or gate.stage != 3 or minimum is None:
        return args.action_noise
    if gate.stage3_decay_iters == 0:
        return minimum
    start = gate.entered if gate.stage3_decay_start is None else gate.stage3_decay_start
    progress = min(1., max(0., (iteration - start) / gate.stage3_decay_iters))
    return minimum + (args.action_noise - minimum) * .5 * (1. + math.cos(math.pi * progress))


def validate_v4_context(args, model_b_alternating, object_state):
    if args.v4_depth_encoder and (args.policy_mode != "tri_latent" or args.tri_variant not in (
            "direct_body_p0", "direct_body_p1", "direct_body_p2")):
        parser.error("--v4_depth_encoder requires a causal carry variant of --policy_mode tri_latent")
    if args.v4_actor_layernorm and args.policy_mode != "tri_latent":
        parser.error("--v4_actor_layernorm requires --policy_mode tri_latent")
    if args.wm_table_meta and not object_state:
        parser.error("--wm_table_meta requires object state")
    # The early CLI check may precede inheritance. Recheck after resolve_sugar_gait.
    if args.v4_all_stage_gait and args.sugar_gait is False:
        parser.error("--v4_all_stage_gait requires --sugar_gait")
    if args.v4_train_dr and args.dr_profile != "deploy_v1":
        parser.error("--v4_train_dr requires --dr_profile deploy_v1")
    if args.v4_causal_critic and not (model_b_alternating and object_state):
        parser.error("--v4_causal_critic requires alternating P2 with object state")


def validate_route_b(args):
    if not 0. <= args.depth_inv_weight <= 5.:
        parser.error("--depth_inv_weight must be finite and in [0, 5]")
    if not 0. <= args.student_depth_dropout <= .5:
        parser.error("--student_depth_dropout must be finite and in [0, 0.5]")
    if not 0. <= args.student_depth_aug_prob <= .8:
        parser.error("--student_depth_aug_prob must be finite and in [0, 0.8]")
    fractions = args.v4_stage34_start_frac, args.v4_trans_start_frac
    if not all(0. <= x <= 1. for x in fractions) or sum(fractions) > 1.:
        parser.error("--v4_stage34_start_frac and --v4_trans_start_frac must be in [0, 1] and sum to at most 1")
    if args.v4_critic_warmup_iters < 0:
        parser.error("--v4_critic_warmup_iters must be nonnegative")
    if not 1. <= args.zero_cmd_action_rate_mult < float("inf"):
        parser.error("--zero_cmd_action_rate_mult must be finite and at least 1")
    if args.v4_zero_stop and args.stage3_action_noise_min is None:
        args.stage3_action_noise_min = min(.02, args.action_noise)
    if args.stage3_action_noise_min is not None and not (
            math.isfinite(args.stage3_action_noise_min) and 0. <= args.stage3_action_noise_min <= args.action_noise):
        parser.error("--stage3_action_noise_min must be finite and in [0, action_noise]")
    if args.stage3_blend_end is not None and not 0. <= args.stage3_blend_end <= 1.:
        parser.error("--stage3_blend_end must be in [0, 1]")
    if args.stage3_dagger_end is not None and not 0. <= args.stage3_dagger_end < float("inf"):
        parser.error("--stage3_dagger_end must be finite and nonnegative")
    if not (math.isfinite(args.stage1_survival_min) and 0. < args.stage1_survival_min <= 1.):
        parser.error("--stage1_survival_min must be finite and in (0, 1]")
    if not .01 <= args.rung3_a_drop_max <= .25:
        parser.error("--rung3_a_drop_max must be finite and in [0.01, 0.25]")
    if args.stage3_wm_lr_min is not None and not 0. < args.stage3_wm_lr_min <= 2e-5:
        parser.error("--stage3_wm_lr_min must be finite and in (0, 2e-5]")
    if args.stage3_critic_lr_min is not None and not 0. < args.stage3_critic_lr_min <= 3e-4:
        parser.error("--stage3_critic_lr_min must be finite and in (0, 3e-4]")
    if not 0. <= args.joint_replay_stage34_floor <= .30:
        parser.error("--joint_replay_stage34_floor must be finite and in [0, 0.30]")
    for name in ("stage2_loaded05_p_min", "l05_dagger_scale", "l05_fit_latent_scale", "l05_fit_act_scale",
                 "online_zero_cmd_prob", "online_vel_cmd_prob", "causal_ramp_aug_prob", "stage2_min_dagger_frac", "critic_target_tau"):
        if not 0 <= getattr(args, name) <= 1:
            parser.error(f"--{name} must be in [0, 1]")
    for name in ("zero_cmd_cont_stab_weight", "zero_cmd_rel_weight", "zero_cmd_sym_weight", "place_tilt_margin",
                 "zero_cmd_empty_sym_mult", "stage3_zero_dagger_scale", "stage3_zero_fit_act_scale",
                 "stage3_zero_fit_latent_scale", "critic_weight_decay", "idle_arm_rest_weight",
                 "idle_waist_zero_weight", "idle_stop_pose_weight", "idle_arm_quad_weight"):
        if not 0 <= getattr(args, name) < float("inf"):
            parser.error(f"--{name} must be finite and nonnegative")
    if args.idle_stop_pose_weight > .45:
        parser.error("--idle_stop_pose_weight must be at most 0.45")
    if not 0. <= args.carry_gait_phase_scale <= 2.:
        parser.error("--carry_gait_phase_scale must be finite and in [0, 2]")
    if not 0. <= args.table_pen_clearance_m <= .05:
        parser.error("--table_pen_clearance_m must be in [0, 0.05]")
    if args.place_table_clearance_m is not None and not 0. <= args.place_table_clearance_m <= .05:
        parser.error("--place_table_clearance_m must be finite and in [0, 0.05]")
    if not 0. <= args.table_pen_ref_cap_m <= .02:
        parser.error("--table_pen_ref_cap_m must be in [0, 0.02]")
    if args.idle_arm_rest_weight + args.idle_waist_zero_weight + .15 > 1.:
        parser.error("--idle_arm_rest_weight and --idle_waist_zero_weight must sum to at most 0.85")
    if args.online_zero_hold_steps < 1:
        parser.error("--online_zero_hold_steps must be positive")
    if args.stage2_zero_decouple_rung < -1:
        parser.error("--stage2_zero_decouple_rung must be at least -1")
    if args.stage3_min_iters < 0:
        parser.error("--stage3_min_iters must be nonnegative")
    if args.student_wrist_pd_tail_cap and args.student_wrist_pd_tail_cap <= 2.:
        parser.error("--student_wrist_pd_tail_cap must be zero or greater than 2")
    if not (0 <= args.student_wrist_pd_u0 < 1 and all(0 <= x < float("inf") for x in
            (args.student_wrist_pd_scale, args.student_wrist_pd_tail_cap, args.student_cmd_fit_weight, args.student_cmd_rl_weight))):
        parser.error("invalid student PD or command gradient weight")
    args.student_local_term_mask = parse_local_stages(args.student_local_term_stages)


def validate_teacher_options(args, *, restored=False):
    for key in ("teacher_hold_scale", "teacher_pd_scale", "teacher_nonboth_add", "teacher_geom_scale",
                "teacher_geom_tip_weight", "teacher_loaded05_still_scale", "reset_soft_bin_cap",
                "teacher_stage04_cap", "teacher_loaded05_floor", "contact_fail_reset_share", "teacher_streak_scale",
                "wm_aux_event_weight", "wm_prior_loss_weight", "wm_mode_supervision_weight"):
        if not 0 <= getattr(args, key) < math.inf:
            parser.error(f"--{key} must be finite and nonnegative")
    if not 1 <= args.joint_replay_kappa < math.inf:
        parser.error("--joint_replay_kappa must be finite and >= 1")
    if (args.teacher_stage04_cap and not .08 <= args.teacher_stage04_cap <= 1
            or args.teacher_loaded05_floor > .92 or args.contact_fail_reset_share > 1):
        parser.error("invalid teacher reset bounds or contact failure share")
    if args.reset_soft_bin_cap > 1.:
        parser.error("--reset_soft_bin_cap cannot exceed 1")
    if args.teacher_pd_tail_cap != 0.:
        if not 2. < args.teacher_pd_tail_cap < math.inf:
            parser.error("--teacher_pd_tail_cap must be zero or finite and greater than 2")
        if not args.teacher_pd_scale:
            parser.error("--teacher_pd_tail_cap requires positive --teacher_pd_scale")
    if not 0 < args.teacher_pd_u0 < 1 or not 0 < args.teacher_pd_vel_scale < math.inf:
        parser.error("expected 0 < --teacher_pd_u0 < 1 and finite positive --teacher_pd_vel_scale")
    if args.teacher_warmup_gate_min_pos < 1:
        parser.error("--teacher_warmup_gate_min_pos must be positive")
    if not args.resume or restored:
        p2_student = (args.task == "box_carry" and args.policy_mode == "tri_latent"
                      and args.tri_variant == "direct_body_p2" and args.student_mode in ("shadow", "alternating")
                      and (args.teacher_ckpt or args.resume))
        if args.wm_joint_contact_modes != (args.wrist_sampling == "joint_importance"):
            parser.error("--wm_joint_contact_modes and --wrist_sampling joint_importance must be used together")
        if args.wm_joint_contact_modes:
            if (args.warm_start_ckpt or (args.teacher_ckpt and not p2_student)
                    or args.freeze_teacher_backbones or args.teacher_warmup_gate
                    or args.wm_wrist_contact_modes):
                parser.error("joint contact modes require a fresh teacher, matching P2 student, or their own --resume")
            if args.wm_batch < 8 or args.wm_batch % 8 or args.wm_window < 1:
                parser.error("joint_importance requires a positive multiple-of-eight --wm_batch and positive --wm_window")
            if min(args.buffer_steps, args.warmup_steps) < max(args.hist, args.wm_window):
                parser.error("joint_importance replay and warmup must cover history and the WM window")
            args.wm_joint_wrist_contact = True
        # Fresh P2 students learn their WM architecture from the teacher before the restored check.
        joint_replay = args.joint_replay_proposal != "legacy" or args.joint_replay_mode_score != "rsqrt"
        if not args.wm_joint_contact_modes and (
                args.wm_joint_prior_head or args.wm_aux_event_weight or args.wm_mode_supervision_weight
                or (joint_replay and (restored or not p2_student))):
            parser.error("Joint16 options require --wm_joint_contact_modes")
        if args.teacher_streak_scale and not args.wm_joint_wrist_contact:
            parser.error("--teacher_streak_scale requires --wm_joint_wrist_contact")
        if args.teacher_nonboth_add and not args.teacher_hold_scale:
            parser.error("--teacher_nonboth_add requires positive --teacher_hold_scale")
        if args.teacher_hold_scale and not args.wm_joint_wrist_contact:
            parser.error("--teacher_hold_scale requires --wm_joint_wrist_contact")
        if args.wm_wrist_contact_modes and not args.wm_joint_wrist_contact:
            parser.error("--wm_wrist_contact_modes requires --wm_joint_wrist_contact")
        if args.wm_joint_contact_modes and not p2_student and args.student_mode not in (None, "off"):
            parser.error("Joint16 students need a P2 --teacher_ckpt or --resume")
        if (args.teacher_streak_scale or args.teacher_stage04_cap or args.teacher_loaded05_floor
                or args.contact_fail_reset_share or args.teacher_hold_scale or args.teacher_pd_scale or args.teacher_nonboth_add
                or args.teacher_geom_scale or args.teacher_pd_tail_cap or args.teacher_loaded05_still_scale
                or args.freeze_teacher_backbones or args.teacher_warmup_gate or (args.wm_joint_contact_modes and not p2_student)):
            if (args.tri_variant != "direct_body_p2" or args.policy_mode != "tri_latent"
                    or args.task != "box_carry" or args.student_mode not in (None, "off")):
                parser.error("Route A teacher options require an independent box_carry P2 teacher")
        if args.teacher_warmup_gate and (not (args.warm_start_ckpt or restored) or (args.wm_only_iters or 0) <= 0):
            parser.error("--teacher_warmup_gate requires --warm_start_ckpt and positive --wm_only_iters")
    args.detach_wrist_state = not args.no_detach_wrist_state
    tokens = args.full_at_iters.split(",") if args.full_at_iters else []
    if any(not token.strip().isdecimal() or int(token) < 1 for token in tokens):
        parser.error("--full_at_iters requires comma-separated positive integers")
    return {int(token) for token in tokens}


def explicit_options(parser, argv):
    actions = parser._option_string_actions
    return {actions[token].dest for arg in argv if (token := arg.split("=", 1)[0]) in actions}


def resolve_sugar_gait(args, prior):
    # Check after inheriting the student's WM. Old reset bins use the legacy positive cap.
    enabled = args.wm_joint_contact_modes and args.tri_variant == "direct_body_p2"
    if args.resume:
        saved = prior.get("sugar_gait", False)
        if args.sugar_gait is not None and args.sugar_gait != saved:
            parser.error("cannot switch gait reward on --resume with existing reset statistics")
        args.sugar_gait = saved
    if args.sugar_gait is None:
        args.sugar_gait = enabled
    if args.sugar_gait and not enabled:
        parser.error("--sugar_gait requires a Joint16 P2 world model")
    if args.sugar_gait and not 0. <= args.contact_reward < math.inf:
        parser.error("--contact_reward must be finite and nonnegative")


def merge_resume(args, prior, explicit):
    for key in ("wm_joint_prior_head", "wm_table_meta", "v4_depth_encoder", "v4_actor_layernorm"):
        if key in explicit and not prior.get(key, False):
            parser.error(f"--{key} conflicts with checkpoint architecture")
    immutable = """wm_table_meta wm_joint_prior_head wm_joint_contact_modes wm_wrist_contact_modes wm_joint_wrist_contact wm_structured
                   hist goal_frames wm_hidden tri_variant tri_actor_input cmd_dim predict_rel_root
                   v4_depth_encoder v4_actor_layernorm""".split()
    for key in immutable:
        if prior.get(key) is not None:
            if key in explicit and getattr(args, key) != prior[key]:
                parser.error(f"--{key} conflicts with checkpoint architecture")
            setattr(args, key, prior[key])
    keys = """teacher_stage04_cap teacher_loaded05_floor contact_fail_reset_share teacher_streak_scale wm_aux_event_weight wm_prior_loss_weight wm_mode_supervision_weight
        teacher_pd_agg joint_replay_proposal joint_replay_kappa joint_replay_mode_score joint_replay_stage34_floor
        wm_prior_detach_multistep wm_aux_event_detach actor_wrist_geom_grad
        teacher_warmup_gate teacher_warmup_gate_min_pos freeze_teacher_backbones teacher_hold_scale
        teacher_pd_scale teacher_pd_u0 teacher_pd_vel_scale no_detach_wrist_state wm_only_iters actor_updates lr lr_decay_iters
        lr_decay_by lr_decay_ret teacher_nonboth_add full_at_iters teacher_geom_scale teacher_geom_tip_weight
        teacher_pd_tail_cap teacher_loaded05_still_scale reset_soft_bin_cap l05_fit_latent_scale l05_fit_act_scale
        l05_dagger_scale loaded05_slip_weight loaded05_detach_weight loaded05_box_still_weight place_tilt_mode
        place_tilt_margin table_pen_weight self_col_weight_h self_col_weight_r carry_nconmax student_local_term_stages online_zero_cmd_prob online_zero_hold_steps
        critic_target_tau critic_weight_decay cmd_causal_align student_local_ref_reward soft_dagger_domain_exit
        causal_ramp_supervise cmd_norm_include_online imagine_sensor_delay aux_geom_at_img_time student_causal_heading student_keep_local_safety cmd_align_live_actor student_unified_cmd_opt
        student_wrist_pd_scale student_wrist_pd_tail_cap student_wrist_pd_u0 student_wrist_pd_agg student_cmd_fit_weight student_cmd_rl_weight
        causal_ramp_aug_prob replay_policy_depth stage1_survival_min stage2_loaded05_p_min critic_prev_action critic_mask_unboxed
        safe_yaw_cmd student_track_term approach_tilt_mode approach_tilt_margin approach_start_boost
        loaded05_start_boost online_override_pure_cmd zero_cmd_stab_weight stage3_wm_batches
        rung3_a_drop_max stage3_wm_lr_min stage3_critic_lr_min stage3_wm_norm_all v4_stage3_deploy_rank
        v4_idle_posture idle_arm_rest_weight idle_waist_zero_weight idle_stop_pose_weight idle_arm_quad_weight
        v4_zero_stop zero_cmd_action_rate_mult stage3_action_noise_min
        v4_cmd_decouple online_vel_cmd_prob stage3_blend_end stage3_dagger_end
        v4_stratified_starts v4_stage34_start_frac v4_trans_start_frac stage3_phys_reset
        v4_train_dr v4_causal_critic v4_critic_warmup_iters depth_inv_weight student_depth_dropout student_depth_aug_prob
        v4_all_stage_gait carry_gait_phase_scale v4_table_clearance table_pen_clearance_m
        place_table_clearance_m table_pen_ref_cap_m""".split()
    # Non-alternating checkpoints also contain resolved Branch A defaults.
    resolved_student = args.student_mode or prior.get("student_mode", "off")
    if resolved_student == "alternating":
        keys += ["branch_a_hold_scale", "branch_a_nonboth_add", "branch_a_pd_scale", "branch_a_pd_u0",
                 "branch_a_pd_vel_scale", "branch_a_pd_tail_cap", "branch_a_pd_agg"]
    # Shadow checkpoints carry parser defaults, not a student specialization schedule.
    if not (prior.get("student_mode") == "shadow" and args.student_mode == "alternating"):
        keys += ["zero_cmd_cont_stab_weight", "zero_cmd_rel_weight", "zero_cmd_sym_weight",
                 "zero_cmd_empty_sym_mult", "stage3_zero_dagger_scale", "stage3_zero_fit_act_scale",
                 "stage3_zero_fit_latent_scale", "stage2_min_dagger_frac", "stage3_min_iters", "stage2_zero_decouple_rung"]
    for key in keys:
        if key not in explicit and prior.get(key) is not None:
            setattr(args, key, prior[key])
    validate_route_b(args)
    if "critic_prev_action" not in prior and "critic_prev_action" not in explicit and args.critic_prev_action:
        print("--resume: upgrading legacy v1 Critic to v2 (--critic_prev_action); pass --no_critic_prev_action to keep v1")


def write_effective_args(args, prior, explicit):
    rows = []
    for key, value in sorted(vars(args).items()):
        default = parser.get_default(key)
        if value != default or key in explicit or (key in prior and value != prior[key]):
            source = "cli" if key in explicit else "prior" if key in prior and value == prior[key] else "preset"
            rows.append(dict(key=key, source=source, default=default, prior=prior.get(key), final=value))
    with open(os.path.join(args.log_dir, "effective_args_diff.json"), "w") as stream:
        json.dump(rows, stream, indent=2)


args = parser.parse_args()
explicit = explicit_options(parser, json.loads(os.environ["BLINKMIMIC_USER_ARGS"])
                            if "BLINKMIMIC_USER_ARGS" in os.environ else sys.argv[1:])
prior = {}
if not args.resume:
    validate_route_b(args)
    if not args.teacher_ckpt:
        # Without a source checkpoint the DR profile and policy mode are already final.
        validate_v4_context(args, args.tri_variant == "direct_body_p2" and args.student_mode == "alternating",
                            args.task == "box_carry")
    FULL_AT_ITERS = validate_teacher_options(args)
if args.migrate_deploy_gate_teacher is not None and not args.resume:
    parser.error("--migrate_deploy_gate_teacher requires --resume")
TRI = args.policy_mode == "tri_latent"
if args.warm_start_ckpt is not None:
    if args.resume is not None or args.teacher_ckpt is not None:
        parser.error("--warm_start_ckpt cannot be combined with --resume or --teacher_ckpt")
    if not TRI or args.task != "box_carry" or args.student_mode not in (None, "off"):
        parser.error("--warm_start_ckpt requires a fresh tri_latent box_carry teacher (--student_mode off)")


def validate_schedule(actor_updates):
    if args.wm_batches < 1 or actor_updates < 1 or args.wm_batches % actor_updates:
        parser.error("--actor_updates must be positive and divide --wm_batches into equal nonempty groups")
    if args.stage3_wm_batches is not None and (args.stage3_wm_batches < 1 or args.stage3_wm_batches % actor_updates):
        parser.error("--stage3_wm_batches must be >= 1 and divisible by --actor_updates")


def resolve_approach_args(args, saved):
    # None denotes omission only. Explicit fixed/zero overrides an enabled checkpoint.
    defaults = dict(approach_tilt_mode="fixed", approach_tilt_margin=.25, approach_start_boost=0., table_pen_weight=0.)
    for key, default in defaults.items():
        if getattr(args, key, None) is None:
            value = saved.get(key)
            setattr(args, key, default if value is None else value)
    if args.approach_tilt_mode not in ("fixed", "ref_margin"):
        parser.error("--approach_tilt_mode must be fixed or ref_margin")
    if not 0. < args.approach_tilt_margin < float("inf"):
        parser.error("--approach_tilt_margin must be finite and positive")
    if not 0. <= args.approach_start_boost <= 1.:
        parser.error("--approach_start_boost must be in [0, 1]")
    if not 0. <= args.table_pen_weight < float("inf"):
        parser.error("--table_pen_weight must be finite and nonnegative")


def resolve_loaded05_args(args, saved):
    for key in ("loaded05_slip_weight", "loaded05_detach_weight", "loaded05_box_still_weight", "loaded05_start_boost"):
        value = getattr(args, key, None)
        if value is None:
            value = saved.get(key)
        if value is None:
            value = 0.
        if not 0. <= value < float("inf"):
            parser.error(f"--{key} must be finite and nonnegative")
        if key == "loaded05_start_boost" and value > 1.:
            parser.error("--loaded05_start_boost must be in [0, 1]")
        setattr(args, key, value)


if not args.resume:
    resolve_approach_args(args, {})
    resolve_loaded05_args(args, {})
if args.actor_updates is None and not args.resume:
    args.actor_updates = 1
if not args.resume:
    validate_schedule(args.actor_updates)
if args.task == "box_carry" and args.reset_masked:
    parser.error("box_carry updates per-world box geometry at reset; omit --reset_masked")
if args.motion_dir:
    args.motion_dir = os.path.abspath(args.motion_dir)

import mujoco
import torch
import torch.nn as nn

from blinkmimic.box_carry import BOX_FEATURE_DIM, DR_PROFILES, box_features, stage_index, task_motion, task_robot
from blinkmimic.alternating import (
    DUAL_WM_WINDOW_VERSION, GATE_INTERVAL, GATE_VERSION, RUNGS, RUNG_STEPS, GateController, action_mse,
    cmd_domain_exit, command_lr, imagined_dagger, legacy_imagined_dagger, m3_result, soft_cmd_domain_exit,
    teacher_domain_after_step,
)
from blinkmimic.buffer import ReplayBuffer
from blinkmimic import online_cmd, teacher_route_a as route_a
from blinkmimic.carry_reset import cap_stage_focus, inverse_sweep_weights, sole_collision_spheres
from blinkmimic.carry_task import CarryStudentTask
from blinkmimic.cmd_gen import CommandLib, CommandState, mirror_cmd
from blinkmimic.dr import DeploySensorBuffer, ImaginedSensorQueue, XiLayout
from blinkmimic.rotations import causal_safe_yaw_step, init_causal_yaw_u
from blinkmimic.env import DECIMATION, PHYSICS_DT, TrackingSim, make_sim
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP, RewardCfg, flatten_state, inv_dim, invariant_features, unflatten_state
from blinkmimic.motion import CONTROL_DT
from blinkmimic.table_geom import mirror_packed_table_meta, pack_table_meta
import blinkmimic.networks as networks
import blinkmimic.rotations as rotations
from blinkmimic.networks import Critic, Policy, WorldModel, check_pruned, policy_kwargs
from blinkmimic.mirror import Mirror
from blinkmimic.optim import masked_step, clean_rows, clean_state, StatsTransaction, polyak_update_critic
from blinkmimic.tri_training import prepare_critic, clean_windows
from blinkmimic.deploy_gate import wm_arch_version
from blinkmimic.optim import adam_state_with_added_params, cosine_lr, slow_adam_group
from blinkmimic.sensing import ObsPipeline
from blinkmimic.tri_latent import (
    BODY, BODY_WITH_ROOT, CAUSAL_VARIANTS, DIRECT_VARIANTS, GEOMETRY_VARIANTS, P0_VARIANT, P2_VARIANT,
    SHADOW_VERSION, ReconstructionHeads, TriLatentPolicy, expand_rel_root_rows, init_depth_gate, step_depth_gate,
    tri_world_kwargs,
)


def cpu_snapshot(value):
    """Detach nested state dicts, including tensor LRs, from all live storage."""
    if torch.is_tensor(value):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        result = copy.copy(value)  # retain OrderedDict and module state_dict metadata
        for key, item in value.items():
            result[key] = cpu_snapshot(item)
        return result
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_snapshot(item) for item in value)
    return copy.deepcopy(value)


def capture_deploy_policy_snapshot(weights, pi_avg, *, iteration, stage, rung, a_success, b_score, safety_survival):
    source = "ema" if pi_avg is not None and int(pi_avg.n_averaged) > 0 else "live"
    return dict(weights=cpu_snapshot(weights.state_dict()), weight_source=source, iteration=iteration,
                stage=stage, rung=rung, a_success=a_success, b_score=b_score, safety_survival=safety_survival)


def capture_train_anchor(pi, pi_avg, decoders, opt_pi, opt_cmd, opt_cmd_rl, *,
                         iteration, stage, rung, a_success, b_score, weight_source, critic=None, opt_v=None, critic_target=None):
    # Only descriptive metadata belongs here. The deployment budget lives exclusively in gate.
    meta = dict(iteration=iteration, stage=stage, rung=rung, a_success=a_success, b_score=b_score,
                weight_source=weight_source)
    aux = decoders.cmd_aux_head if decoders is not None else None
    anchor = dict(pi_live=pi.state_dict(), pi_avg=pi_avg.state_dict() if pi_avg is not None else None,
                  cmd_aux_head=aux.state_dict() if aux is not None else None,
                  opt_pi=opt_pi.state_dict(), opt_cmd=opt_cmd.state_dict(),
                  opt_cmd_rl=opt_cmd_rl.state_dict() if opt_cmd_rl is not None else None, meta=meta)
    if critic is not None:
        anchor["critic_state"] = critic.state_dict()
    if critic_target is not None:
        anchor["critic_target_state"] = critic_target.state_dict()
    if opt_v is not None:
        anchor["opt_v"] = opt_v.state_dict()
    return cpu_snapshot(anchor)


@torch.no_grad()
def restore_train_anchor(anchor, pi, pi_avg, decoders, opt_pi, opt_cmd, opt_cmd_rl, *,
                         critic=None, opt_v=None, critic_target=None):
    """Restore in place with the update graphs closed. Never lend the anchor's moments to an optimizer."""
    pi.load_state_dict(anchor["pi_live"])
    if pi_avg is not None and anchor.get("pi_avg") is not None:
        pi_avg.load_state_dict(anchor["pi_avg"])
    if decoders is not None and decoders.cmd_aux_head is not None and anchor.get("cmd_aux_head") is not None:
        decoders.cmd_aux_head.load_state_dict(anchor["cmd_aux_head"])
    if critic is not None and anchor.get("critic_state") is not None:
        critic.load_state_dict(anchor["critic_state"])
    if critic_target is not None:
        saved_target = anchor.get("critic_target_state")
        critic_target.load_state_dict(saved_target if saved_target is not None else critic.state_dict())
    for key, optimizer in (("opt_pi", opt_pi), ("opt_cmd", opt_cmd), ("opt_cmd_rl", opt_cmd_rl), ("opt_v", opt_v)):
        if optimizer is None or anchor.get(key) is None:
            continue
        # MuonAdam.param_groups spans both children and is rebuilt by load_state_dict.
        lrs = [group["lr"] for group in optimizer.param_groups]
        optimizer.load_state_dict(copy.deepcopy(anchor[key]))
        if optimizer is opt_v:
            for group in optimizer.param_groups:
                group["weight_decay"] = optimizer.defaults["weight_decay"]
        for group, lr0 in zip(optimizer.param_groups, lrs, strict=True):
            if torch.is_tensor(lr0) and group["lr"] is not lr0:
                if torch.is_tensor(group["lr"]):
                    lr0.copy_(group["lr"])
                else:
                    lr0.fill_(group["lr"])
                group["lr"] = lr0
        children = (optimizer,) if isinstance(optimizer, torch.optim.Optimizer) else (optimizer.muon, optimizer.adam)
        for child in children:
            for param, state in child.state.items():
                for name, value in state.items():
                    if torch.is_tensor(value):
                        state[name] = value.to(param.device)
        optimizer.zero_grad(set_to_none=True)


torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.manual_seed(args.seed)
networks.AMP_DTYPE = torch.bfloat16 if args.amp == "bf16" else None
dev = "cuda:0"
os.makedirs(args.log_dir, exist_ok=True)

best_deploy_policy = best_train_anchor = None
WARMUP_GATE_STATE = "warmup" if args.teacher_warmup_gate else "admitted"
warmup_report = None
if args.resume:
    ck = torch.load(args.resume, map_location=dev, weights_only=False)
    WARMUP_GATE_STATE = route_a.restore_gate_state(ck)
    prior = ck["args"]
    if "teacher_warmup_gate" in explicit and args.teacher_warmup_gate and not prior.get("teacher_warmup_gate"):
        parser.error("cannot add a fresh teacher gate to --resume")
    merge_resume(args, prior, explicit)
    if args.actor_updates is None:
        args.actor_updates = 1
    validate_schedule(args.actor_updates)
    if WARMUP_GATE_STATE == "warmup":
        if ck["iteration"] >= args.wm_only_iters:
            raise SystemExit(3)
        ref_wm_sd, ref_wm_lag_mode, ref_scales = cpu_snapshot(ck.pop("warmup_reference"))
    args.wm_joint_wrist_contact |= ck["args"].get("wm_joint_wrist_contact", False)
    if args.wm_joint_contact_modes and not prior.get("wm_joint_contact_modes", False):
        parser.error("Cannot convert an existing teacher to joint contact modes with --resume")
    args.wm_joint_contact_modes = prior.get("wm_joint_contact_modes", False)
    if args.wm_wrist_contact_modes and not prior.get("wm_wrist_contact_modes", False):
        parser.error("Adding wrist contact modes requires a fresh --warm_start_ckpt")
    args.wm_wrist_contact_modes = prior.get("wm_wrist_contact_modes", False)
    resolve_approach_args(args, ck["args"])
    resolve_loaded05_args(args, ck["args"])
    # Release the temporary CUDA copies before constructing the simulator and models.
    best_deploy_policy = cpu_snapshot(ck.pop("best_deploy_policy", None))
    best_train_anchor = cpu_snapshot(ck.pop("best_train_anchor", None))
    saved_student = ck["args"].get("student_mode", "off")
    migrate_alternating = saved_student == "shadow" and args.student_mode == "alternating"
    if args.student_mode is not None and args.student_mode != saved_student and not migrate_alternating:
        parser.error(f"--resume uses --student_mode {saved_student}")
    args.student_mode = args.student_mode or saved_student
    saved_reward = ck["args"].get("student_reward", "soft_track")
    if saved_student == "alternating" and args.student_reward not in (None, saved_reward):
        parser.error(f"--resume uses --student_reward {saved_reward}")
    if not migrate_alternating:
        args.student_reward = args.student_reward or saved_reward
    saved_variant = ck["args"].get("tri_variant", "original")
    if args.tri_variant is not None and args.tri_variant != saved_variant:
        parser.error(f"--resume uses --tri_variant {saved_variant}")
    args.tri_variant = saved_variant
    if saved_variant == "expanded" or saved_variant in DIRECT_VARIANTS:
        saved_input = ck["args"].get("tri_actor_input", "residual")
        if args.tri_actor_input is not None and args.tri_actor_input != saved_input:
            parser.error(f"--resume uses --tri_actor_input {saved_input}")
        args.tri_actor_input = saved_input
    if args.carry_nconmax is None:
        args.carry_nconmax = ck["args"].get("carry_nconmax")
    if args.critic_cadence is None:
        args.critic_cadence = ck["args"].get("critic_cadence")
    if args.wrist_sampling is None:
        args.wrist_sampling = ck["args"].get("wrist_sampling")
args.critic_cadence = args.critic_cadence or "collection"
args.wrist_sampling = args.wrist_sampling or "native"
args.tri_variant = args.tri_variant or "original"
args.student_mode = args.student_mode or "off"
if args.resume and not (args.tri_variant == P2_VARIANT and args.student_mode in ("shadow", "alternating")):
    FULL_AT_ITERS = validate_teacher_options(args, restored=True)
CAUSAL = args.tri_variant in CAUSAL_VARIANTS
GEOMETRY_SUPERVISION = args.tri_variant in GEOMETRY_VARIANTS
saved = ck["args"] if CAUSAL and args.resume else {}
if args.iterations is None:
    default_iterations = 16_000 if GEOMETRY_SUPERVISION else 5_000 if CAUSAL else 320_000
    args.iterations = saved.get("iterations", default_iterations)
ALTERNATING = args.student_mode == "alternating"
WITH_COMMANDS = args.student_mode != "off"
P2 = args.tri_variant == P2_VARIANT
MODEL_B_SHADOW = P2 and args.student_mode == "shadow"
MODEL_B_ALTERNATING = P2 and ALTERNATING
MODEL_B_COMMANDS = P2 and WITH_COMMANDS
M3_TEST = args.alternating_test in ("m3", "m3_smoke")
m3_windows = list(ck.get("m3_windows", ())) if M3_TEST and args.resume else []
saved_gate_version = ck.get("alternating_gate_version", 1) if args.resume else GATE_VERSION
alternating_defaults = dict(stage1_5_iters=100, pi_warmup_iters=100, pi_lr=8e-5, anchor_weight=.2,
                            rung_steps=RUNG_STEPS, gate_interval=GATE_INTERVAL, stage2_pass_windows=2,
                            dagger_weight=.25, stage2_cmd_bptt_lr=0., gate_chunk_envs=512,
                            zero_cmd_stab_weight=0.,
                            stage3_unfreeze_depth=False, student_reward_blend=1., student_track_term=False,
                            stage3_dagger_weight=0., tracking_gate_min=0., stage3_lr_min=3e-6,
                            stage3_decay_iters=3000, stage3_decay_start=None)
if MODEL_B_ALTERNATING:
    for key, default in alternating_defaults.items():
        if getattr(args, key) is None:
            value = saved.get(key)
            if key == "dagger_weight" and saved_gate_version < 4 and value == .5:
                value = None
            setattr(args, key, value if value is not None else default)
    if args.rung_steps < 50 or args.gate_interval < 50 or args.rung_steps % args.gate_interval:
        parser.error("--rung_steps and --gate_interval must be >= 50 and --gate_interval must divide --rung_steps")
    if not 0. <= args.zero_cmd_stab_weight < float("inf"):
        parser.error("--zero_cmd_stab_weight must be finite and nonnegative")
    if args.stage2_pass_windows not in (1, 2):
        parser.error("--stage2_pass_windows must be 1 or 2")
    if args.stage3_unfreeze_depth and args.stage3_dagger_weight > 0:
        parser.error("--stage3_unfreeze_depth cannot be combined with --stage3_dagger_weight > 0 because Stage 3 "
                     "DAgger detaches depth to keep imagined teacher targets aligned with frozen teacher depth")
    if (args.stage1_5_iters < 1 or args.pi_warmup_iters < 2 or not 2e-5 <= args.pi_lr < float("inf")
            or not 0 <= args.anchor_weight < float("inf") or not 0 <= args.dagger_weight < float("inf")
            or not 0 <= args.stage2_cmd_bptt_lr < float("inf")
            or not 0. <= args.student_reward_blend <= 1.
            or not 0. <= args.stage3_dagger_weight < float("inf")
            or not 0. < args.stage3_lr_min <= 2e-5 or args.stage3_decay_iters < 0
            or (args.stage3_decay_start is not None and args.stage3_decay_start < 0)
            or not 0. <= args.tracking_gate_min <= 1.
            or not 1 <= args.gate_chunk_envs <= 512):
        parser.error("invalid alternating_p2 warmup length, LR, loss weight or gate chunk size")
    if args.alternating_test == "m6" and args.num_envs != 4096:
        parser.error("the M6 experiment requires 4096 training environments")
    if args.student_reward not in (None, "command"):
        parser.error("alternating_p2 uses the command task reward")
elif args.alternating_test or any(getattr(args, key) is not None for key in alternating_defaults):
    parser.error("P2 alternating controls require --tri_variant direct_body_p2 --student_mode alternating")
if ALTERNATING and args.pi_lr_mult is None:
    args.pi_lr_mult = .5
args.student_reward = args.student_reward or ("command" if MODEL_B_ALTERNATING else "soft_track")
def check_depth_resume(parser, stage, unfreeze_depth, previous_args):
    if stage == 3 and unfreeze_depth != bool(previous_args.get("stage3_unfreeze_depth", False)):
        parser.error("--stage3_unfreeze_depth must match the Stage 3 checkpoint's depth optimizer architecture")


def resolve_joint_decay_end(requested, iterations, checkpoint):
    if requested is not None:
        return requested
    if checkpoint is None:
        return iterations
    return checkpoint.get("joint_decay_end", checkpoint["args"].get("iterations"))


def resolve_stage3_safety_every(requested, deploy_gate_active):
    if requested is None:
        return 500 if deploy_gate_active else 0
    return requested


def extend_stage3_iterations(args, gate):
    """Use the original Stage 3 entry even when resuming in the middle of specialization."""
    if gate.stage == 3 and args.stage3_min_iters > 0:
        end = gate.entered + args.stage3_min_iters
        if end > args.iterations:
            print(f"Stage 3 entered at {gate.entered}, extending iterations {args.iterations} -> {end}", flush=True)
            args.iterations = end
            return True
    return False


def training_iterations(start, args):
    # A Stage 2 pass can extend the limit during the last originally scheduled iteration.
    while start < args.iterations:
        yield start
        start += 1


gate_state = ck.get("gate", {}) if ALTERNATING and args.resume else {}
gate_fields = set(GateController.__dataclass_fields__)
gate = GateController(**({k: v for k, v in gate_state.items() if k in gate_fields and
                          (saved_gate_version >= 6 or not k.startswith("deploy_"))}
                         | {"model_b": MODEL_B_ALTERNATING, "deploy_gate": False,
                            "stage1_survival_min": args.stage1_survival_min,
                            "rung3_a_drop_max": args.rung3_a_drop_max,
                            "stage3_wm_lr_min": args.stage3_wm_lr_min,
                            "stage3_critic_lr_min": args.stage3_critic_lr_min,
                            "loaded05_full_p_min": args.stage2_loaded05_p_min}))
if ALTERNATING:
    if (gate.stage == 2 and gate.rung == len(RUNGS) - 1 and gate_state.get("deploy_gate")
            and gate_state.get("loaded05_full_p_min") != gate.loaded05_full_p_min):
        gate.passed_windows = 0
    if saved_gate_version < 2 or (MODEL_B_ALTERNATING and saved_gate_version < DUAL_WM_WINDOW_VERSION):
        gate.passed_windows = 0
        m3_windows.clear()
    command_decay_end = ck.get("command_decay_end", ck["args"]["iterations"]) if args.resume else args.iterations
    if args.pi_ema is None:
        args.pi_ema = ck["args"].get("pi_ema", .995) if args.resume and not migrate_alternating else .995
    if (args.wm_batches, args.actor_updates or 1, args.critic_epochs * args.critic_minibatches) != (5, 1, 20):
        parser.error("alternating uses five WM updates, one Actor update and twenty Critic updates per iteration")
    if args.horizon != 32:
        parser.error("alternating uses a 32-step imagination horizon")
    if MODEL_B_ALTERNATING:
        if args.resume:
            check_depth_resume(parser, gate.stage, args.stage3_unfreeze_depth, saved)
            if gate.stage == 3 and args.stage3_dagger_weight > 0 and "teacher_pi" not in ck:
                parser.error("--stage3_dagger_weight > 0 cannot resume a Stage 3 checkpoint without teacher_pi")
        gate.stage1_5_iters = args.stage1_5_iters
        gate.rung_steps = args.rung_steps
        gate.gate_interval = args.gate_interval
        gate.stage2_pass_windows = args.stage2_pass_windows
        gate.pi_warmup_iters = args.pi_warmup_iters
        if "pi_warmup_total" not in gate_state:
            gate.pi_warmup_total = gate.pi_warmup_iters
        gate.initial_dagger_weight = args.dagger_weight
        gate.stage2_min_dagger_frac = args.stage2_min_dagger_frac
        extend_stage3_iterations(args, gate)
        gate.stage3_dagger_weight = args.stage3_dagger_weight
        gate.stage3_dagger_end = args.stage3_dagger_end
        gate.stage3_blend_end = args.stage3_blend_end
        gate.stage3_lr_min = args.stage3_lr_min
        gate.stage3_decay_iters = args.stage3_decay_iters
        if args.stage3_decay_start is not None:
            gate.stage3_decay_start = args.stage3_decay_start
        gate.student_reward_blend = args.student_reward_blend
        gate.tracking_gate_min = args.tracking_gate_min
        gate.local_tracking_gate = bool(args.student_local_ref_reward)
        if saved_gate_version < DUAL_WM_WINDOW_VERSION or any(
                saved.get(key) != getattr(args, key) for key in ("gate_chunk_envs", "motion_dir", "seed")):
            gate.teacher_success = gate.teacher_fast_success = None
        joint_decay_end = resolve_joint_decay_end(args.joint_decay_end, args.iterations, ck if args.resume else None)
        if joint_decay_end is None or joint_decay_end <= 0:
            parser.error("--joint_decay_end must be positive")
        args.joint_decay_end = joint_decay_end
        print(f"alternating joint_decay_end={joint_decay_end} iterations={args.iterations}", flush=True)
elif args.student_reward == "command":
    parser.error("--student_reward command requires --student_mode alternating")
DIRECT = args.tri_variant in DIRECT_VARIANTS
EXPANDED = DIRECT or args.tri_variant == "expanded"
if MODEL_B_COMMANDS:
    saved_predict_rel = bool(saved.get("predict_rel_root", False))
    if args.resume and args.predict_rel_root and not saved_predict_rel:
        parser.error("--predict_rel_root does not match the saved policy architecture")
    args.predict_rel_root = saved_predict_rel if args.predict_rel_root is None else args.predict_rel_root
    saved_cmd_dim = int(saved.get("cmd_dim", 7))
    if args.resume and args.cmd_dim is not None and args.cmd_dim != saved_cmd_dim:
        parser.error(f"--cmd_dim does not match the saved policy architecture ({saved_cmd_dim})")
    args.cmd_dim = saved_cmd_dim if args.cmd_dim is None else args.cmd_dim
    for key, default in (("stage1_wm_updates", 0), ("cmd_lr", 3e-4), ("cmd_lr_min", 6e-5), ("cmd_action_weight", 8.)):
        if getattr(args, key) is None:
            setattr(args, key, saved.get(key) if saved.get(key) is not None else default)
    if args.stage1_wm_updates < 0 or not 0 < args.cmd_lr_min <= args.cmd_lr < float("inf"):
        parser.error("shadow_p2 needs nonnegative WM updates and finite, positive command learning rates")
    if not 0 <= args.cmd_action_weight < float("inf"):
        parser.error("--cmd_action_weight must be finite and nonnegative")
    if args.wm_mirror != .5 or args.wm_batch % 2:
        parser.error("shadow_p2 requires --wm_mirror 0.5 and an even --wm_batch for paired camera frames")
    if MODEL_B_ALTERNATING and args.stage1_wm_updates != 0:
        parser.error("alternating_p2 requires zero Stage 1 WM updates")
    decay_default = 1500 if MODEL_B_ALTERNATING else args.iterations
    command_decay_end = ck.get("command_decay_end", decay_default) if args.resume else decay_default
    if MODEL_B_ALTERNATING and args.resume and migrate_alternating:
        gate.stage1_step = ck["iteration"]
    print(f"shadow_p2 schedule: {args.stage1_wm_updates} WM updates/iteration, command LR {args.cmd_lr:g} to "
          f"{args.cmd_lr_min:g} over {command_decay_end} iterations", flush=True)
else:
    # Teacher checkpoints persist the resolved default predict_rel_root=False.
    if (args.predict_rel_root or args.cmd_dim not in (None, 7) or
            any(value is not None for value in (args.stage1_wm_updates, args.cmd_lr, args.cmd_lr_min, args.cmd_action_weight))):
        parser.error("command LR, action weight, Stage 1 WM updates, --predict_rel_root and --cmd_dim 10 require P2 command training")
    args.predict_rel_root = False
    args.cmd_dim = 7
FROZEN_STAGE1_WM = MODEL_B_SHADOW and args.stage1_wm_updates == 0
legacy_defaults = dict(wm_only_iters=500, lr_decay_iters=250_000, pi_lr_mult=1., pi_ema=0., render_mesh_dedup="off",
                       render_reset_subset="off",
                       eprobe_share=0., eprobe_tile=300, eprobe_lead_min=200, eprobe_lead_max=450,
                       eprobe_every=250, eprobe_start=1250)
carry_defaults = dict(wm_only_iters=200, lr_decay_iters=args.iterations, pi_lr_mult=2., pi_ema=.995,
                      render_mesh_dedup="on" if P2 else "off", eprobe_share=.15, eprobe_tile=150,
                      eprobe_lead_min=30, eprobe_lead_max=75, eprobe_start=1000)
defaults = legacy_defaults
if GEOMETRY_SUPERVISION:
    defaults = legacy_defaults | carry_defaults
elif args.tri_variant == P0_VARIANT:
    defaults = legacy_defaults | dict(wm_only_iters=0, pi_lr_mult=4., pi_ema=.995)
if MODEL_B_SHADOW:
    defaults |= dict(wm_only_iters=0, pi_lr_mult=1., pi_ema=0., eprobe_share=0.)
elif MODEL_B_ALTERNATING:
    defaults |= dict(wm_only_iters=0, eprobe_share=0.)
for key, default in defaults.items():
    if getattr(args, key) is None:
        setattr(args, key, saved.get(key, default))
if args.wm_only_iters < 0 or args.lr_decay_iters < 1:
    parser.error("--wm_only_iters must be nonnegative and --lr_decay_iters must be positive")
if args.render_mesh_dedup == "on" and not P2:
    parser.error("--render_mesh_dedup on requires --tri_variant direct_body_p2")
if args.render_reset_subset == "on" and not P2:
    parser.error("--render_reset_subset on requires --tri_variant direct_body_p2")
if CAUSAL:
    print(f"Training schedule: iterations={args.iterations}, lr_decay_iters={args.lr_decay_iters}, "
          f"wm_only_iters={args.wm_only_iters}, pi_lr_mult={args.pi_lr_mult}, pi_ema={args.pi_ema}", flush=True)
if args.eprobe_share and (not 0 < args.eprobe_share <= 1 or args.eprobe_every < 1 or args.eprobe_tile < 1
                          or not 0 <= args.eprobe_lead_min <= args.eprobe_lead_max):
    parser.error("invalid evaluation-guided reset schedule")
if args.contact_reward is None:
    args.contact_reward = (ck["args"].get("contact_reward", .60) if args.resume else .60) if CAUSAL else 0.
if CAUSAL:
    args.ref_contact_fix = True
if args.teacher_ckpt and (not WITH_COMMANDS or args.resume):
    parser.error("--teacher_ckpt is for a fresh latent-B run")
if WITH_COMMANDS:
    if not (TRI and (args.tri_variant == "direct_body" or MODEL_B_COMMANDS) and args.hist == 10) or (not ALTERNATING and args.pi_ema) or args.full_at_updates:
        parser.error("latent-B training needs direct_body or direct_body_p2, ten history frames and iteration-based checkpointing")
    if not (args.resume or args.teacher_ckpt):
        parser.error("shadow needs --teacher_ckpt or --resume")
    if min(args.buffer_steps, args.warmup_steps) < max(args.hist, args.wm_window):
        parser.error("shadow replay and warmup must cover both the body history and the WM window")
    if args.teacher_ckpt:
        args.teacher_ckpt = os.path.abspath(args.teacher_ckpt)
if (args.imagine_sensor_delay or args.student_causal_heading or args.student_unified_cmd_opt
        or args.student_wrist_pd_scale) and not MODEL_B_ALTERNATING:
    parser.error("student rollout options require alternating P2")
if args.aux_geom_at_img_time and not (MODEL_B_COMMANDS and args.replay_policy_depth):
    parser.error("--aux_geom_at_img_time requires P2 --replay_policy_depth")
if (args.online_zero_cmd_prob or args.causal_ramp_aug_prob or args.online_vel_cmd_prob) and (not MODEL_B_ALTERNATING or args.cmd_dim != 10):
    parser.error("Online commands require alternating P2 with --cmd_dim 10")
if args.zero_cmd_sym_weight and not (MODEL_B_ALTERNATING and args.cmd_dim == 10 and args.predict_rel_root):
    parser.error("--zero_cmd_sym_weight requires alternating P2 with --cmd_dim 10 and --predict_rel_root")
if TRI and (args.task != "box_carry" or args.goal_frames != 10 or args.depth_chunk < 1 or
            args.pi_ref_skip or args.collect_graph):
    parser.error("incompatible sensor-policy task, reference or collection configuration")
if TRI and args.eprobe_share and (not GEOMETRY_SUPERVISION or args.eprobe_graph or args.eprobe_async or not args.pi_ema):
    parser.error("tri_latent evaluation-guided resets require P1 or P2, an EMA policy and eager probes")
if TRI and not DIRECT and (args.pi_ema or args.wm_mirror or args.pi_opt != "adam" or args.wm_opt != "adam"):
    parser.error("the historical tri-latent variants use their original optimizer and augmentation settings")
if DIRECT and (args.wm_mirror not in (0., .5) or args.tri_actor_input not in (None, "reencoded")):
    parser.error("direct_body uses reencoded feedback and supports paired half-batch mirror augmentation")
if DIRECT and args.wm_mirror and args.wm_batch % 2:
    parser.error("half-batch mirror augmentation needs an even --wm_batch")
if EXPANDED:
    args.tri_actor_input = args.tri_actor_input or "reencoded"
elif args.tri_actor_input is not None:
    parser.error("--tri_actor_input requires --tri_variant expanded")
REENCODED = args.tri_actor_input == "reencoded"
if args.wrist_sampling != "native" and not EXPANDED:
    parser.error("--wrist_sampling requires the expanded tri-latent model")
if args.carry_nconmax is not None and (not TRI or args.carry_nconmax < 1):
    parser.error("--carry_nconmax needs a positive capacity and the tri_latent carry collector")
if EXPANDED and not TRI:
    parser.error("the selected --tri_variant requires --policy_mode tri_latent")
if EXPANDED and not DIRECT and args.buffer_steps < args.hist + args.wm_window - 1:
    parser.error("expanded replay needs buffer_steps >= hist + wm_window - 1")


def resolve_dr_profile(requested, checkpoint):
    """Only resume and distillation share a physics contract. Warm starts transfer weights only."""
    if checkpoint is None:
        return requested or "base"
    saved_profile = checkpoint["args"].get("dr_profile", "base")
    if saved_profile not in DR_PROFILES or (requested is not None and requested != saved_profile):
        parser.error(f"--dr_profile {requested!r} incompatible with checkpoint dr_profile={saved_profile!r}")
    return saved_profile


def resolve_wm_lag_mode(requested, saved_args, *, model_b_alternating, dr_profile, m3_test):
    if requested != "auto":
        return requested
    # Old checkpoints have no routing metadata. Preserve explicit ablations on subsequent resumes.
    mode = saved_args.get("wm_lag_mode", "auto")
    if mode == "auto":
        return "layer1_stopgrad" if model_b_alternating and dr_profile == "deploy_v1" and not m3_test else "legacy"
    if mode not in ("legacy", "layer1_stopgrad", "layer2_structural"):
        raise ValueError(f"Invalid checkpoint wm_lag_mode={mode!r}")
    return mode


if WITH_COMMANDS and not args.resume:
    source = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=True)
    route_a.validate_teacher_source_gate(source)
    args.dr_profile = resolve_dr_profile(args.dr_profile, source)
else:
    args.dr_profile = resolve_dr_profile(args.dr_profile, ck if args.resume else None)
BRANCH_A_REWARD_MAP = (
    ("branch_a_hold_scale", "teacher_hold_scale", 0.),
    ("branch_a_nonboth_add", "teacher_nonboth_add", 0.),
    ("branch_a_pd_scale", "teacher_pd_scale", 0.),
    ("branch_a_pd_u0", "teacher_pd_u0", .80),
    ("branch_a_pd_vel_scale", "teacher_pd_vel_scale", 3.),
    ("branch_a_pd_tail_cap", "teacher_pd_tail_cap", 0.),
    ("branch_a_pd_agg", "teacher_pd_agg", "lse"),
)


def resolve_branch_a_reward_args(args, parser, *, model_b_alternating, teacher_source=None, student_ck=None,
                                 explicit=frozenset()):
    if not model_b_alternating:
        for b_key, _, default in BRANCH_A_REWARD_MAP:
            if b_key in explicit or (not args.resume and getattr(args, b_key, None) is not None):
                parser.error(f"--{b_key} requires alternating P2")
            setattr(args, b_key, default)
        return
    saved_student_args = student_ck.get("args", {}) if isinstance(student_ck, dict) else {}
    teacher_args = teacher_source.get("args", {}) if isinstance(teacher_source, dict) else {}
    if not teacher_args and isinstance(student_ck, dict):
        if any(saved_student_args.get(b_key) is None for b_key, _, _ in BRANCH_A_REWARD_MAP):
            t_path = (student_ck.get("teacher_wm_ref") or {}).get("teacher_path")
            if isinstance(t_path, str) and t_path:
                t_json = os.path.join(os.path.dirname(t_path), "args.json")
                if os.path.isfile(t_json):
                    with open(t_json) as f:
                        teacher_args = json.load(f)
    for b_key, t_key, default in BRANCH_A_REWARD_MAP:
        if b_key in explicit and getattr(args, b_key, None) is not None:
            val = getattr(args, b_key)
        elif saved_student_args.get(b_key) is not None:
            val = saved_student_args[b_key]
        elif teacher_args.get(t_key) is not None:
            val = teacher_args[t_key]
        else:
            val = default
        setattr(args, b_key, val)
    if args.branch_a_hold_scale == 0. and "branch_a_nonboth_add" not in explicit:
        args.branch_a_nonboth_add = 0.
    if args.branch_a_pd_scale == 0. and "branch_a_pd_tail_cap" not in explicit:
        args.branch_a_pd_tail_cap = 0.
    for b_key in ("branch_a_hold_scale", "branch_a_nonboth_add", "branch_a_pd_scale", "branch_a_pd_tail_cap"):
        if not 0. <= getattr(args, b_key) < math.inf:
            parser.error(f"--{b_key} must be finite and nonnegative")
    if args.branch_a_nonboth_add and not args.branch_a_hold_scale:
        parser.error("--branch_a_nonboth_add requires positive --branch_a_hold_scale")
    if args.branch_a_hold_scale and not getattr(args, "wm_joint_wrist_contact", False):
        parser.error("--branch_a_hold_scale requires --wm_joint_wrist_contact")
    if args.branch_a_pd_tail_cap != 0.:
        if not 2. < args.branch_a_pd_tail_cap < math.inf:
            parser.error("--branch_a_pd_tail_cap must be zero or finite and greater than 2")
        if not args.branch_a_pd_scale:
            parser.error("--branch_a_pd_tail_cap requires positive --branch_a_pd_scale")
    if not 0. < args.branch_a_pd_u0 < 1. or not 0. < args.branch_a_pd_vel_scale < math.inf:
        parser.error("expected 0 < --branch_a_pd_u0 < 1 and finite positive --branch_a_pd_vel_scale")
    if args.branch_a_hold_scale or args.branch_a_pd_scale:
        print(f"alternating branch_a teacher rewards: hold_scale={args.branch_a_hold_scale:g} "
              f"(nonboth={args.branch_a_nonboth_add:g}), pd_scale={args.branch_a_pd_scale:g} "
              f"(u0={args.branch_a_pd_u0:g}, vel_scale={args.branch_a_pd_vel_scale:g}, "
              f"tail_cap={args.branch_a_pd_tail_cap:g}, agg={args.branch_a_pd_agg})", flush=True)


if MODEL_B_COMMANDS:
    from blinkmimic.tri_training import inherit_p2_policy, inherit_p2_world

    inherit_p2_world(args, ck if args.resume else source)
    inherit_p2_policy(args, ck if args.resume else source)
    FULL_AT_ITERS = validate_teacher_options(args, restored=True)
resolve_sugar_gait(args, prior)
for key in ("self_col_weight_h", "self_col_weight_r"):
    if not 0. <= getattr(args, key) < math.inf:
        parser.error(f"--{key} must be finite and nonnegative")
resolve_branch_a_reward_args(
    args, parser, model_b_alternating=MODEL_B_ALTERNATING,
    teacher_source=None if args.resume else (source if WITH_COMMANDS else None),
    student_ck=ck if args.resume else None, explicit=explicit,
)
lag_source = ck["args"] if args.resume else (source["args"] if MODEL_B_COMMANDS else {})
args.wm_lag_mode = resolve_wm_lag_mode(args.wm_lag_mode, lag_source,
                                      model_b_alternating=MODEL_B_ALTERNATING, dr_profile=args.dr_profile,
                                      m3_test=M3_TEST)
DEPLOY_GATE_ACTIVE = MODEL_B_ALTERNATING and args.dr_profile == "deploy_v1" and not M3_TEST
args.stage3_safety_every = resolve_stage3_safety_every(args.stage3_safety_every, DEPLOY_GATE_ACTIVE)
if args.stage3_safety_every < 0:
    parser.error("--stage3_safety_every must be nonnegative")
if DEPLOY_GATE_ACTIVE:
    from blinkmimic.deploy_gate import (
        evaluate_deploy_snapshot, finite_evidence, resolve_teacher_wm_ref, write_deploy_evidence,
    )

    if args.resume:
        gate.enable_deploy_gate(gate_state, saved_gate_version)
    else:
        gate.deploy_gate = True
    if gate.deploy_stop_reason is not None:
        parser.error(f"deploy gate halted: {gate.deploy_stop_reason}")
    if args.deploy_eval_envs < 1 or args.deploy_eval_steps < 32:
        parser.error("deploy evaluation requires positive envs and at least 32 steps")
    if args.deploy_teacher_tapes is None:
        args.deploy_teacher_tapes = saved.get("deploy_teacher_tapes")
    if args.deploy_gate_only and (not args.resume or "teacher_pi" not in ck):
        parser.error("--deploy_gate_only needs a student --resume with teacher_pi")
elif args.migrate_deploy_gate_teacher is not None or args.deploy_gate_only:
    parser.error("deploy gate migration/rehearsal requires alternating P2 deploy_v1 outside M3")
if args.dr_profile != "base" and args.task != "box_carry":
    parser.error("--dr_profile deploy_v1 requires --task box_carry")


def apply_v4_train_dr(robot):
    import dataclasses
    dr = dataclasses.replace(
        robot.dr, friction_range=(.40, 1.25), box_mass_range=(.8, 3.8), box_friction_range=(.55, 1.30),
        effort_scale_range=(.88, 1.), sensor_imu_tilt=.02, sensor_gyro_bias=.005,
        sensor_obs_delay_prob=.10, sensor_drop_prob=.01, push_velocity=(.35, .35, .06, .25, .25, .25),
        torso_force_n=22., box_force_n=6.)
    return dataclasses.replace(robot, dr=dr)


def build_transition_frame_mask(motion, half_window: int = 25) -> torch.Tensor:
    """Count mode changes in each frame's inclusive, clip-clamped window."""
    clip = motion.clip_id
    f = torch.arange(motion.num_frames, device=clip.device)
    start, end = motion.clip_start[clip], motion.clip_end[clip]
    mode = motion.commands.mode_id
    change = (f > start) & (mode != mode.roll(1))
    prefix = torch.cat((f.new_zeros(1), change.cumsum(0)))
    lo, hi = (f - half_window).maximum(start), (f + half_window).minimum(end)
    zero = motion.commands.zero_start[clip]
    return (prefix[hi + 1] > prefix[lo]) | ((zero >= lo) & (zero <= hi))


write_effective_args(args, prior, explicit)
robot = task_robot(args.robot, args.task, dr_profile=args.dr_profile)
if args.v4_train_dr:
    robot = apply_v4_train_dr(robot)
J = robot.num_joints
kin = Kinematics(robot, dev)
PURE_P2_TEACHER = P2 and args.task == "box_carry" and not WITH_COMMANDS
# Reuse the manifest/NPZ pass to get the real mode boundaries and recovery flags.
motion = task_motion(args.task, args.motion_dir, robot, kin, dev, with_commands=WITH_COMMANDS or PURE_P2_TEACHER,
                     cmd_dim=10 if PURE_P2_TEACHER else args.cmd_dim,
                     safe_yaw_cmd=args.safe_yaw_cmd)
if PURE_P2_TEACHER:
    teacher_commands, motion.commands = motion.commands, None
if (args.student_causal_heading or args.cmd_causal_align or args.v4_cmd_decouple) and getattr(motion, "commands", None) is not None:
    motion.commands = CommandLib(motion, motion.commands.mode_id, cmd_dim=args.cmd_dim,
                                 safe_yaw_cmd=args.safe_yaw_cmd, causal_yaw_cmd=args.student_causal_heading,
                                 cmd_causal_align=args.cmd_causal_align, v4_cmd_decouple=args.v4_cmd_decouple)
if MODEL_B_ALTERNATING and args.gate_chunk_envs < sum(stage_index(stage) >= 3 for stage in motion.stages):
    parser.error("--gate_chunk_envs must fit all locomotion and fifth-stage clips in one fast probe")
OBJECT_STATE = motion.object_state
validate_v4_context(args, MODEL_B_ALTERNATING, OBJECT_STATE)
if args.v4_stratified_starts and MODEL_B_ALTERNATING and getattr(motion, "commands", None) is not None:
    motion_transition_mask = build_transition_frame_mask(motion)
decode_state = partial(unflatten_state, object_state=OBJECT_STATE)
if OBJECT_STATE:
    print(f"box_carry: {len(motion.names)} clips, {motion.num_frames} frames at 50 Hz", flush=True)
layout = XiLayout(robot, dev)
normalize_xi = layout.normalize
reward_options = dict(self_col_weight_h=args.self_col_weight_h, self_col_weight_r=args.self_col_weight_r,
                      v4_all_stage_gait=args.v4_all_stage_gait, carry_gait_phase_scale=args.carry_gait_phase_scale,
                      v4_table_clearance=args.v4_table_clearance, table_pen_clearance_m=args.table_pen_clearance_m,
                      place_table_clearance_m=args.place_table_clearance_m,
                      table_pen_ref_cap_m=args.table_pen_ref_cap_m,
                      table_pen_weight=args.table_pen_weight, local_ref_reward=args.student_local_ref_reward)
reward_cfg = (RewardCfg(w_foot_pos=.5, w_box_ori=1.2, w_action_rate=-.05, sugar_gait=args.sugar_gait, **reward_options)
              if CAUSAL else RewardCfg(**reward_options))
mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), layout.dim, robot.sensing, reward_cfg,
          xi_slices=layout.slices)
if ALTERNATING:
    student_task = CarryStudentTask(mdp, robot.joint_names)
    p_imag, p_collect, dagger_weight, reward_blend = [torch.zeros((), device=dev) for _ in range(4)]
    alternating_window = torch.zeros(4, dtype=torch.float64, device=dev)
    for tensor, value in zip((p_imag, p_collect, dagger_weight), gate.schedule):
        tensor.fill_(value)
    RESUME_ALTERNATING_WINDOW = ck.get("alternating_window") if args.resume else None
    truncate_students = False
if MODEL_B_ALTERNATING:
    anchor_weight = torch.full((), args.anchor_weight, device=dev)
    actor_lr_scale = torch.zeros((), device=dev)
    gate_wm8 = torch.zeros(4, dtype=torch.float64, device=dev)
    wm8_enabled = torch.zeros((), dtype=torch.bool, device=dev)
    gate_actor_losses = torch.zeros(4, dtype=torch.float64, device=dev)
    if args.resume and saved_gate_version >= DUAL_WM_WINDOW_VERSION:
        for key, window in (("gate_wm8", gate_wm8), ("gate_actor_losses", gate_actor_losses)):
            if key in ck:
                window.copy_(ck[key])
    elif args.resume and "gate_wm8" in ck:
        print("--resume: restarting v5 gate statistics (previous checkpoint lacks dual WM windows)", flush=True)
    best_actor = ck.get("best_actor") if args.resume else None
    if best_actor is not None:
        best_actor["weights"] = {key: value.cpu() for key, value in best_actor["weights"].items()}
pipe = ObsPipeline(robot, mdp, layout, dev, PHYSICS_DT)
K, Hh, HZ = args.goal_frames, args.hist, args.horizon
GOAL_DIM = motion.goal_dim(K)
CRITIC_IN = inv_dim(J) + mdp.critic_extra + GOAL_DIM
student_base_dim = mdp.student_critic_dim if args.v4_causal_critic else None
STUDENT_CRITIC_IN = (student_base_dim or CRITIC_IN) + args.cmd_dim if MODEL_B_ALTERNATING else 0

widths = lambda s: tuple(int(x) for x in s.split(","))  # noqa: E731
networks.RunningNorm.no_sync = args.no_sync
rotations.ELEMENTWISE = args.fused_rot
import torch._dynamo as dynamo

dynamo.config.cache_size_limit = max(dynamo.config.cache_size_limit, 64)
if hasattr(dynamo.config, "recompile_limit"):
    dynamo.config.recompile_limit = max(dynamo.config.recompile_limit, 64)

wm = WorldModel(J, layout.dim, use_prev_action=robot.has_action_delay, hidden=widths(args.wm_hidden),
                structured=args.wm_structured, dt=CONTROL_DT, object_state=OBJECT_STATE,
                table_meta=args.wm_table_meta, joint_wrist_contact=args.wm_joint_wrist_contact,
                wrist_contact_modes=args.wm_wrist_contact_modes,
                joint_contact_modes=args.wm_joint_contact_modes, joint_prior_head=args.wm_joint_prior_head,
                legacy_wrist_geometry=getattr(args, "wm_legacy_wrist_geometry", False),
                **(tri_world_kwargs(args.tri_variant, kin) if TRI else {})).to(dev)
# per-component floors on the error normalization (pos, rot, lin vel, ang vel, q, qd increments)
ERR_FLOOR = torch.cat((torch.full((3,), 3e-3), torch.full((3,), 5e-3), torch.full((3,), 2e-2), torch.full((3,), 5e-2),
                       torch.full((J,), 3e-3), torch.full((J,), 5e-2))).to(dev)  # fmt: skip


if DEPLOY_GATE_ACTIVE:
    teacher_wm_ref = resolve_teacher_wm_ref(args, ck if args.resume else None, robot, layout, wm, ERR_FLOOR,
                                            fresh_teacher=None if args.resume else source)
    print(f"deploy_gate_v1 teacher iteration={teacher_wm_ref['teacher_iteration']} "
          f"wm_sha256={teacher_wm_ref['wm_tensor_sha256']} formal_evals={gate.deploy_formal_evals_used}/2", flush=True)
if TRI:
    from blinkmimic.carry_camera import CarryCamera
    from blinkmimic.tri_training import (
        COMMAND_METRICS, DEPTH_GEOMETRY_METRICS, TriLatentUpdates, UnifiedCommandGradients, command_parameters, frozen_command_modules,
        checkpoint_xi_slices, load_shadow_teacher, load_warm_start_teacher, load_with_added_modules, validate_command_optimizers,
    )

    pi = TriLatentPolicy(Hh, args.tri_variant, with_commands=WITH_COMMANDS,
                         v4_depth_encoder=args.v4_depth_encoder, v4_actor_layernorm=args.v4_actor_layernorm,
                         predict_rel_root=args.predict_rel_root, cmd_dim=args.cmd_dim).to(dev)
    decoders = ReconstructionHeads(Hh, args.tri_variant, with_commands=WITH_COMMANDS,
                                   v4_depth_encoder=args.v4_depth_encoder,
                                   cmd_dim=args.cmd_dim, with_event_head=args.wm_aux_event_weight > 0,
                                   event_hidden_dim=widths(args.wm_hidden)[-1]).to(dev)
    fail_head = Critic(CRITIC_IN).to(dev)
    vector_encoders = (pi.priv_encoder,) if DIRECT else (pi.body_encoder, pi.priv_encoder)
    if CAUSAL:
        vector_encoders += (pi.priv_ln,)
    depth_encoders = (pi.depth_encoder, pi.depth_ln) if CAUSAL else (pi.depth_encoder,)
    if args.v4_depth_encoder:
        depth_encoders += (pi.roi_head,)
    if args.freeze_teacher_backbones:
        route_a.freeze_teacher_backbones(pi)
        wm_modules = (wm, decoders)
    elif MODEL_B_COMMANDS:
        wm_modules = (wm,)
    elif WITH_COMMANDS:
        wm_modules = (wm, decoders.depth_box_head)
    else:
        wm_modules = (wm, *vector_encoders, *depth_encoders, decoders)
    if WITH_COMMANDS and args.wm_aux_event_weight:
        wm_modules += (decoders.contact_event_head,)
    wm_params = [p for module in wm_modules for p in module.parameters()]
    actor_params = list(pi.actor.parameters())
else:
    pi = Policy(mdp.obs_dim, GOAL_DIM, J, hist=Hh, enc_hidden=widths(args.enc_hidden), dec_hidden=widths(args.dec_hidden),
                **policy_kwargs(vars(args), robot)).to(dev)
    wm_params, actor_params = list(wm.parameters()), list(pi.parameters())
if args.critic_mask_unboxed:
    if not OBJECT_STATE or (CRITIC_IN, CRITIC_IN - GOAL_DIM - BOX_FEATURE_DIM, CRITIC_IN - 15 * K - 1) != (1279, 373, 1128):
        parser.error("--critic_mask_unboxed requires the 1279D carry layout")
stu_p = inv_dim(J) + layout.dim if args.v4_causal_critic and args.critic_mask_unboxed and OBJECT_STATE else None
critic = Critic(CRITIC_IN, prev_action_dim=J if args.critic_prev_action else 0,
                mask_unboxed_payload=args.critic_mask_unboxed, conditional=ALTERNATING, student_in_dim=STUDENT_CRITIC_IN,
                student_cmd_dim=args.cmd_dim if MODEL_B_ALTERNATING else 0, student_base_dim=student_base_dim,
                student_presence_index=stu_p,
                student_unboxed_slice=(stu_p + 1, stu_p + BOX_FEATURE_DIM + 8) if stu_p is not None else None,
                student_hidden=(512, 256, 128) if args.v4_causal_critic else (256, 128),
                student_layernorm=args.v4_causal_critic).to(dev)
critic_target = None
if args.critic_target_tau > 0:
    critic_target = copy.deepcopy(critic).to(dev).eval().requires_grad_(False)
    critic_target_tau_t = torch.tensor(args.critic_target_tau, device=dev, dtype=torch.float32)


@torch.no_grad()
def sync_critic_target():
    if critic_target is not None:
        critic_target.load_state_dict(critic.state_dict())


def migrate_student_critic(critic, ck, anchor):
    """Retain the teacher and shared action statistics when replacing the student head."""
    prefixes = ("student_net.", "student_norm.", "student_cmd_norm.")

    def student_shapes(state):
        return {k: v.shape for k, v in state.items() if k.startswith(prefixes)}

    saved = ck["critic"]
    if student_shapes(saved) == student_shapes(critic.state_dict()):
        return False
    shared = {k: v for k, v in saved.items() if not k.startswith(prefixes)}
    shared = prepare_critic(ck, critic, shared)
    # Single-head conditional checkpoints have one trailing branch indicator.
    if "student_net.0.weight" not in saved and shared["net.0.weight"].shape[1] == critic.net[0].in_features + 1:
        shared["net.0.weight"] = shared["net.0.weight"][:, :-1]
    missing, unexpected = critic.load_state_dict(shared, strict=False)
    if unexpected or any(not k.startswith(prefixes) for k in missing):
        raise ValueError(f"Invalid shared Critic weights: missing {missing}, unexpected {unexpected}")
    if anchor is not None:
        # A rollback may still restore the accepted policy, but never the incompatible head or moments.
        for key in ("critic_state", "critic_target_state", "opt_v"):
            anchor.pop(key, None)
    return True


def resume_critic_target(ck):
    if critic_target is None:
        return
    saved = ck.get("critic_target")
    current = critic_target.state_dict()
    if saved is not None and saved.keys() == current.keys() and all(
            saved[k].shape == v.shape for k, v in current.items()):
        critic_target.load_state_dict(saved, strict=True)
    else:
        sync_critic_target()
        print("--resume: initialized critic_target from critic (legacy checkpoint)", flush=True)


if EXPANDED:
    modules = dict(policy=pi, world=wm, decoders=decoders, critic=critic, failure=fail_head)
    print("Parameters", {name: sum(p.numel() for p in m.parameters()) for name, m in modules.items()}, flush=True)
GRAPH = args.cuda_graph
if GRAPH:
    assert args.no_sync and args.fused_adam, "--cuda_graph needs --no_sync --fused_adam"
    assert not pipe.stateful, "--cuda_graph: not with stateful sensing"
assert not args.eprobe_async or args.eprobe_share > 0, "--eprobe_async needs --eprobe_share"
assert not args.lr_decay_by or args.lr_decay_ret > 0, "--lr_decay_by needs --lr_decay_ret"
fused = {"fused": True} if args.fused_adam else {}
# --cuda_graph: the learning rate is a device tensor (filled every iteration) and Adam keeps its step on the GPU, so the
# captured optimizer steps follow the schedule
adam_kw = lambda: {"fused": True, "capturable": True, "lr": torch.tensor(args.lr, device=dev)} if GRAPH else {"lr": args.lr, **fused}  # noqa: E731
if args.wm_opt == "muon" or args.pi_opt == "muon":
    from blinkmimic.optim import MuonAdam
if args.wm_opt == "muon":
    wm_owner = nn.ModuleList(wm_modules) if DIRECT else wm
    # Include the separated output Linear so the final hidden trunk matrix is still a Muon matrix.
    wm_mlp = nn.Sequential(wm.net, wm.dynamics_head) if DIRECT else wm.net
    opt_wm = MuonAdam(wm_owner, [wm_mlp], lr=args.lr, betas=(0.9, 0.999), fused=args.fused_adam, capturable=GRAPH)
else:
    opt_wm = torch.optim.Adam(wm_params, **adam_kw())
if GEOMETRY_SUPERVISION and not MODEL_B_COMMANDS and not args.freeze_teacher_backbones:
    adam_wm = opt_wm.adam if args.wm_opt == "muon" else opt_wm
    encoder_params = (p for m in (*vector_encoders, *depth_encoders) for p in m.parameters())
    slow_adam_group(adam_wm, encoder_params, .25)
if args.pi_opt == "muon":
    pi_module = pi.actor if DIRECT else pi
    pi_mlps = [pi.actor] if DIRECT else [pi.enc, pi.dec]
    opt_pi = MuonAdam(pi_module, pi_mlps, lr=args.lr, betas=(args.pi_beta1, 0.95), fused=args.fused_adam, capturable=GRAPH)
elif TRI:
    opt_pi = torch.optim.AdamW(actor_params, betas=(.9, .95), weight_decay=0., **adam_kw())
else:
    opt_pi = torch.optim.Adam(pi.parameters(), betas=(args.pi_beta1, 0.95), **adam_kw())


specialization_depth_modules = (pi.depth_encoder, pi.depth_ln) if MODEL_B_ALTERNATING else ()


def add_specialization_params():
    base_optimizer = opt_pi if isinstance(opt_pi, torch.optim.Optimizer) else opt_pi.adam
    if MODEL_B_ALTERNATING:
        if not args.stage3_unfreeze_depth:
            return []
        params = [p for module in specialization_depth_modules for p in module.parameters()]
        lr_scale = .25
    else:
        params, lr_scale = list(pi.cmd_encoder.parameters()), .20
    base_optimizer.add_param_group(dict(params=params, lr_scale=lr_scale, **adam_kw()))
    return params


specialization_params = add_specialization_params() if ALTERNATING and gate.stage == 3 else []
NONFINITE = torch.zeros((), dtype=torch.long, device=dev)  # --no_sync: skipped non-finite policy updates
pi_avg = torch.optim.swa_utils.AveragedModel(pi, device=dev, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.pi_ema),
                                             use_buffers=True) if args.pi_ema > 0 else None  # fmt: skip
opt_v = (torch.optim.AdamW(critic.parameters(), weight_decay=args.critic_weight_decay, **adam_kw())
         if args.critic_weight_decay > 0 else torch.optim.Adam(critic.parameters(), **adam_kw()))
optimizers = [opt_wm, opt_pi, opt_v]
keep_stage3_teacher = MODEL_B_ALTERNATING and args.stage3_dagger_weight > 0
if WITH_COMMANDS:
    teacher = None if (MODEL_B_ALTERNATING and gate.stage == 3 and not keep_stage3_teacher) else (
        TriLatentPolicy(Hh, args.tri_variant, v4_depth_encoder=args.v4_depth_encoder,
                        v4_actor_layernorm=args.v4_actor_layernorm).to(dev).eval().requires_grad_(False)
    )
    command_scale = torch.ones(pi.latent_dims[-1], device=dev)
    for module in frozen_command_modules(pi, decoders):
        module.requires_grad_(False)
    pi.actor.requires_grad_(ALTERNATING and gate.stage >= 2)
    critic.requires_grad_(ALTERNATING and gate.stage >= (1.5 if MODEL_B_ALTERNATING else 2))
    cmd_params = command_parameters(pi, decoders)
    opt_cmd = torch.optim.AdamW(cmd_params, weight_decay=0.0, **adam_kw())
    optimizers.append(opt_cmd)
    if MODEL_B_ALTERNATING:
        cmd_stage2_bptt_params = tuple(pi.cmd_encoder.parameters()) + tuple(pi.cmd_ln.parameters())
        cmd_bptt_params = cmd_stage2_bptt_params + (tuple(pi.hat_rel.parameters()) if pi.predict_rel_root else ())
        opt_cmd_rl = torch.optim.AdamW(cmd_bptt_params, weight_decay=0.0, **adam_kw())
        optimizers.append(opt_cmd_rl)
        if args.student_unified_cmd_opt:
            # Keep the existing checkpoint/LR slot. Only this AdamW updates shared weights in Stage 3.
            opt_cmd_unified = opt_cmd_rl
            unified_cmd = UnifiedCommandGradients(cmd_bptt_params)


def retire_command_auxiliary():
    global cmd_params
    auxiliary = set(decoders.cmd_aux_head.parameters())
    opt_cmd.zero_grad(set_to_none=True)
    cmd_params = tuple(p for p in cmd_params if p not in auxiliary)
    opt_cmd.param_groups[0]["params"] = list(cmd_params)
    for p in auxiliary:
        opt_cmd.state.pop(p, None)
    decoders.cmd_aux_head = None


if MODEL_B_ALTERNATING and gate.stage == 3:
    if args.resume and bool(saved.get("student_unified_cmd_opt", False)) != args.student_unified_cmd_opt:
        parser.error("Stage 3 resume requires the saved --student_unified_cmd_opt setting")
    if not keep_stage3_teacher:
        retire_command_auxiliary()
    for module in specialization_depth_modules:
        module.requires_grad_(args.stage3_unfreeze_depth)
if TRI:
    opt_fail = torch.optim.Adam(fail_head.parameters(), **adam_kw())
    optimizers.append(opt_fail)
    tri = TriLatentUpdates(pi, wm, decoders, fail_head, mdp, motion, normalize_xi, args, xi_layout=layout,
                           teacher=teacher if WITH_COMMANDS else None, command_scale=command_scale if WITH_COMMANDS else None)
    tri.return_both_feet = MODEL_B_ALTERNATING
    tri.validate_wm_clip_params(wm_params)
    if MODEL_B_COMMANDS and teacher is not None:
        validate_command_optimizers(pi, teacher, decoders, opt_cmd=opt_cmd, opt_wm=opt_wm, opt_pi=opt_pi,
                                    opt_v=opt_v, opt_fail=opt_fail)
        if MODEL_B_SHADOW:
            NONFINITE = tri.command_nonfinite
    if MODEL_B_ALTERNATING:
        fail_head.requires_grad_(False)
        wm.requires_grad_(gate.stage >= 1.5)
    if FROZEN_STAGE1_WM:
        wm.requires_grad_(False)
        fail_head.requires_grad_(False)

start_it, wall_offset, sim_steps = 0, 0.0, 0
# Raw action components outside the command boundary / components seen, for real and imagined actions.
budget_counts = torch.zeros(5, dtype=torch.long, device=dev)
def count_commands(commands, index, valid=None):
    with torch.no_grad():
        outside = commands.detach().abs() > 20
        if valid is not None:
            outside = outside & valid[..., None]
            size = valid.sum() * commands.shape[-1]
        else:
            size = commands.numel()
        budget_counts[index].add_(outside.sum())
        budget_counts[index + 1].add_(size)



def migrate_wrist_layernorm(wm, opt_wm, ck, *, muon):
    # A student that inherited the pre-LayerNorm head must keep the old geometry
    # and optimizer layout. Only migrate if the target actually added LayerNorm.
    if wm.legacy_wrist_geometry or "wrist_head.2.weight" not in ck["wm"]:
        return
    for key, value in wm.wrist_head[1].state_dict().items():
        ck["wm"][f"wrist_head.1.{key}"] = value
        ck["wm"][f"wrist_head.3.{key}"] = ck["wm"].pop(f"wrist_head.2.{key}")
    saved_opt = ck["opt_wm"]["adam"] if muon else ck["opt_wm"]
    wrist_adam = opt_wm.adam if muon else opt_wm
    migrated = adam_state_with_added_params(wrist_adam, saved_opt, wm.wrist_head[1].parameters())
    if muon:
        ck["opt_wm"]["adam"] = migrated
    else:
        ck["opt_wm"] = migrated
    print("--resume: migrated the P2 wrist head and its optimizer state", flush=True)


def load_opt_states(ck: dict, *, upgrade_shadow=False, migrate_critic=False, reset_wm=False):
    """Optimizer states of a checkpoint; with --cuda_graph the device learning-rate tensors are kept (filled)."""
    lr_t = {id(o): [g["lr"] for g in o.param_groups] for o in optimizers}
    if reset_wm:
        print("--resume: changed WM or decoder heads, restarting opt_wm only", flush=True)
    elif not upgrade_shadow:
        opt_wm.load_state_dict(ck["opt_wm"])
    policy_state = ck["opt_pi"]
    if MODEL_B_ALTERNATING and gate.stage == 3 and specialization_params:
        adam = opt_pi if isinstance(opt_pi, torch.optim.Optimizer) else opt_pi.adam
        saved_adam = policy_state if adam is opt_pi else policy_state["adam"]
        if len(saved_adam["param_groups"][-1]["params"]) == len(list(pi.depth_encoder.parameters())):
            migrated = adam_state_with_added_params(adam, saved_adam, pi.depth_ln.parameters())
            policy_state = migrated if adam is opt_pi else dict(policy_state, adam=migrated)
    if ALTERNATING and not MODEL_B_ALTERNATING and gate.stage == 3:
        saved_adam = policy_state if isinstance(opt_pi, torch.optim.Optimizer) else policy_state["adam"]
        group = saved_adam["param_groups"][-1]
        count = len(specialization_params)
        if len(group["params"]) == count + len(list(pi.depth_encoder.parameters())):
            # Older Stage 3 checkpoints put the depth parameters after the command encoder.
            for param_id in group["params"][count:]:
                saved_adam["state"].pop(param_id, None)
            group["params"] = group["params"][:count]
    opt_pi.load_state_dict(policy_state)
    if not migrate_critic:
        opt_v.load_state_dict(ck["opt_v"])
        # Loading Adam moments also imports the old parameter group settings.
        for group in opt_v.param_groups:
            group["weight_decay"] = opt_v.defaults["weight_decay"]
    if TRI:
        opt_fail.load_state_dict(ck["opt_fail"])
    if WITH_COMMANDS and not upgrade_shadow:
        opt_cmd.load_state_dict(ck["opt_cmd"])
        cmd_rl = globals().get("opt_cmd_rl")
        if cmd_rl is not None and "opt_cmd_rl" in ck:
            saved_cmd_rl = ck["opt_cmd_rl"]
            if pi.predict_rel_root:
                added = tuple(pi.hat_rel.parameters())
                if len(saved_cmd_rl["param_groups"][0]["params"]) + len(added) == len(cmd_rl.param_groups[0]["params"]):
                    saved_cmd_rl = adam_state_with_added_params(cmd_rl, saved_cmd_rl, added)
            cmd_rl.load_state_dict(saved_cmd_rl)
        if pi.predict_rel_root:
            for optimizer in (opt_cmd, cmd_rl):
                if optimizer is None:
                    continue
                for param in pi.hat_rel[-1].parameters():
                    moments = optimizer.state.get(param, {})
                    for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                        if name in moments:
                            moments[name] = expand_rel_root_rows(moments[name], param)
    for o in optimizers:
        for g, lr0 in zip(o.param_groups, lr_t[id(o)]):
            if torch.is_tensor(lr0) and g["lr"] is not lr0:
                if torch.is_tensor(g["lr"]):
                    lr0.copy_(g["lr"])
                else:
                    lr0.fill_(g["lr"])
                g["lr"] = lr0


need_v4_critic_warmup = 0
INIT_BINS = None  # --resume: reset-sampler statistics, copied into the simulator once it exists
RESUME_CTRL = None  # --resume: the control state of last.pt, applied once the objects exist
upgrade_shadow = WITH_COMMANDS and not MODEL_B_COMMANDS and args.resume and ck.get("shadow_version", 1) < SHADOW_VERSION


if args.warm_start_ckpt is not None:
    source = torch.load(args.warm_start_ckpt, map_location="cpu", weights_only=True)
    route_a.validate_teacher_source_gate(source)
    if args.teacher_warmup_gate:
        ref_wm_sd = cpu_snapshot(source["wm"])
        ref_wm_lag_mode = source["args"].get("wm_lag_mode") or "legacy"
        ref_scales = dict(inc_std=(ref_wm_sd["inc_norm.var"] + wm.inc_norm.eps**2).sqrt(),
                          box_inc_std=(ref_wm_sd["box_inc_norm.var"] + wm.box_inc_norm.eps**2).sqrt(),
                          err_floor=ERR_FLOOR.cpu().clone())
    load_warm_start_teacher(source, pi, decoders, wm, critic, fail_head, checkpoint_xi_slices(source), layout.slices)
    sync_critic_target()
    if pi_avg is not None:
        pi_avg.module.load_state_dict(pi.state_dict())
    print(f"Teacher warm start from {args.warm_start_ckpt} with fresh optimizers and EMA count", flush=True)
    del source

if WITH_COMMANDS and not args.resume:
    load_shadow_teacher(source, pi, teacher, decoders, wm, critic, fail_head, conditional_critic=ALTERNATING)
    sync_critic_target()
    print(f"shadow teacher loaded from iteration {source['iteration']}: {args.teacher_ckpt}", flush=True)
    del source

if args.resume:
    # needs the full training state: last.pt. "pi" is the Polyak average with --pi_ema (what evaluation uses), so the
    # live policy comes from "pi_live" and the average from "pi_avg"
    assert "opt_pi" in ck, f"--resume {args.resume}: no optimizer state (use last.pt)"
    if ck.get("args", {}).get("task", "tracking") != args.task:
        raise ValueError(f"--resume {args.resume}: checkpoint task differs from --task {args.task}")
    if ck["args"].get("policy_mode", "legacy") != args.policy_mode:
        raise ValueError("Checkpoint and training policy modes differ")
    event_changed = bool(args.wm_aux_event_weight) != bool(ck["args"].get("wm_aux_event_weight", 0.))
    if TRI:
        if upgrade_shadow:
            weights = {key: value for key, value in ck["decoders"].items() if not key.startswith("depth_box_head.")}
            load_with_added_modules(decoders, weights, ("depth_box_head.",))
        else:
            if event_changed:
                weights = {k: v for k, v in ck["decoders"].items() if not k.startswith("contact_event_head.")}
                load_with_added_modules(decoders, weights, ("contact_event_head.",))
            else:
                decoders.load_state_dict(ck["decoders"])
        fail_head.load_state_dict(ck["fail_head"])
    check_pruned(ck.get("args", {}), what=args.resume)
    if P2:
        migrate_wrist_layernorm(wm, opt_wm, ck, muon=args.wm_opt == "muon")
    wm_weights = WorldModel.lift_independent_wrist_head_state(ck["wm"], wm)
    lifted_wrist = wm_weights is not ck["wm"]
    wm.load_state_dict(wm_weights)
    del wm_weights
    pi.load_state_dict(ck.get("pi_live", ck["pi"]))
    migrate_critic = args.v4_causal_critic and migrate_student_critic(critic, ck, best_train_anchor)
    if not migrate_critic:
        ck["critic"] = prepare_critic(ck, critic, ck["critic"], ck["opt_v"])
    legacy_dual_critic = (
        MODEL_B_ALTERNATING and not migrate_alternating
        and "student_net.0.weight" not in ck["critic"]
    )
    if migrate_critic:
        sync_critic_target()
        need_v4_critic_warmup = args.v4_critic_warmup_iters
        print(f"--resume: retained shared Critic weights, initialized causal student head and fresh opt_v, "
              f"synced target, warmup={need_v4_critic_warmup} iterations", flush=True)
    elif ALTERNATING and migrate_alternating:
        critic.load_unconditional(ck["critic"])
    elif legacy_dual_critic:
        migrated_critic = {k: v for k, v in ck["critic"].items()
                           if not k.startswith(("student_net.", "student_norm.", "student_cmd_norm."))}
        migrated_critic["net.0.weight"] = migrated_critic["net.0.weight"][:, :CRITIC_IN + critic.prev_action_dim]
        critic.load_unconditional(migrated_critic)
        print("--resume: migrated legacy single-head conditional Critic to dual-head Critic", flush=True)
    else:
        critic.load_state_dict(ck["critic"])
    if not migrate_critic:
        resume_critic_target(ck)
    if WITH_COMMANDS:
        if teacher is not None:
            teacher.load_state_dict(ck["teacher_pi"])
        if upgrade_shadow:
            pi.depth_encoder.load_state_dict(teacher.depth_encoder.state_dict())
            pi.depth_norm.load_state_dict(teacher.depth_norm.state_dict())
            pi.cmd_norm.load_state_dict(networks.RunningNorm(3).state_dict())
            print("shadow upgrade: restored Model A depth and restarted geometry, command statistics and optimizers", flush=True)
        else:
            tri.restore_command_scale(ck["sigma_a_cal"] if "sigma_a_cal" in ck else ck["command_scale"])
            # Symmetrize the two signed axes in the accumulated command statistics.
            if not MODEL_B_COMMANDS:
                pi.cmd_norm.var[1:].add_(pi.cmd_norm.mean[1:].square())
                pi.cmd_norm.mean[1:].zero_()
    load_opt_states(
        ck,
        upgrade_shadow=upgrade_shadow, reset_wm=lifted_wrist or event_changed,
        migrate_critic=migrate_critic or (ALTERNATING and migrate_alternating) or legacy_dual_critic,
    )
    start_it, wall_offset, sim_steps = ck["iteration"], ck["wall_time"], ck["sim_steps"]
    if pi_avg is not None:
        if ck.get("pi_avg") is not None:
            pi_avg.load_state_dict(ck["pi_avg"])
        elif not ALTERNATING or gate.stage >= 2:
            pi_avg.module.load_state_dict(ck["pi"])
            pi_avg.n_averaged.fill_(1)
            print(f"--resume: no pi_avg in {args.resume}; EMA continued from the saved averaged policy 'pi'", flush=True)
    if ALTERNATING and not MODEL_B_ALTERNATING and gate.stage == 3:
        for policy in (pi, pi_avg.module):
            policy.depth_encoder.load_state_dict(teacher.depth_encoder.state_dict())
            policy.depth_norm.load_state_dict(teacher.depth_norm.state_dict())
    if args.full_at_updates or ALTERNATING or GEOMETRY_SUPERVISION:
        NONFINITE.fill_(ck.get("nonfinite", 0))
    if args.full_at_updates:
        if "budget_counts" in ck:
            budget_counts.copy_(ck["budget_counts"])
    RESUME_CTRL = ck.get("ctrl")
    if RESUME_CTRL is not None:
        INIT_BINS = {k: v.to(dev) for k, v in RESUME_CTRL["env_bins"].items()}
    else:
        print(f"--resume: no control state in {args.resume}; LR trigger, probe failures and reset statistics restart", flush=True)
    # a warm restart either way: the replay buffer, simulator state and random streams are not saved
    del ck

if ALTERNATING and args.actor_updates != 1:
    parser.error("alternating uses one Actor update per iteration")

if args.full_at_updates and (args.actor_updates != 1 or args.wm_only_iters != 0
                            or min(args.full_at_updates) < 1 or args.iterations != max(args.full_at_updates)):
    parser.error("--full_at_updates uses one actor per collection from iteration zero and ends at --iterations")


def write_training_args(args):
    with open(os.path.join(args.log_dir, "args.json"), "w") as args_file:
        json.dump(vars(args), args_file, indent=2)


write_training_args(args)
if args.replay_policy_depth and not args.imagine_sensor_delay:
    print("Policy depth replay: command supervision and first P2 imagination action only. "
          "WM and later actions use synchronized depth dynamics.")


def _wm_actions(a, a_prev, xi_n):
    if TRI:
        return tri._dynamics_actions(a, a_prev, xi_n)
    index = layout.slices.get("action_lag")
    if index is None or args.wm_lag_mode == "legacy":
        return a, a_prev
    lag = xi_n[..., index] * layout.scale[index] + layout.center[index]
    return networks.route_dynamics_actions(a, a_prev, lag, args.wm_lag_mode, 0., DECIMATION)


def _wm_rollout(s, a, a_prev, xi, scene, table_meta=None):
    S = decode_state(s[:, 0])
    preds = []
    for j in range(args.wm_window):
        xi_n = normalize_xi(xi[:, j])
        action, previous = _wm_actions(a[:, j], a_prev[:, j], xi_n)
        S = wm.step(S, action, previous, xi_n, scene, table_meta)
        preds.append(S)
    return tuple(torch.stack([P[i] for P in preds], 1) for i in range(len(S)))  # (B, k, ...)


FEET = [robot.tracked_bodies.index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")] if robot.name == "g1" else []
mdp.feet = torch.tensor(FEET, dtype=torch.long, device=dev)
assert args.contact_reward == 0 or FEET, "--contact_reward needs foot bodies (g1)"
soles = None
if robot.name == "g1" and OBJECT_STATE:
    soles = sole_collision_spheres(mujoco.MjModel.from_xml_path(str(robot.mjcf_path)), kin)
    mdp.set_sole_spheres(*soles)
if CAUSAL:
    run_clips = motion.running_clip_indices()
    motion.set_ref_contact(FEET, calibrated=True, local_floor_clips=motion.walking_clip_indices(),
                           run_clips=run_clips, sole_spheres=soles)
elif args.ref_contact_fix:
    motion.set_ref_contact(FEET)


def training_weights(*, entering_stage2=False):
    if pi_avg is None or (ALTERNATING and gate.stage < 2 and not entering_stage2):
        return pi
    if int(pi_avg.n_averaged) == 0:
        return pi
    return pi_avg.module


if args.deploy_gate_only:
    from blinkmimic.carry_gate import CarryGateProbe

    rehearsal = CarryGateProbe(robot, motion, mdp, dev, K, Hh, chunk_envs=args.gate_chunk_envs,
                               dynamics_actions=_wm_actions)
    try:
        candidate = training_weights(entering_stage2=True)
        result = evaluate_deploy_snapshot(args, gate, rehearsal, teacher, candidate, command_scale, wm, teacher_wm_ref, layout)
        summary = write_deploy_evidence(args, start_it, teacher_wm_ref, result)
        print(f"deploy_gate_v1 rehearsal (no training, no formal budget used) {summary}", flush=True)
    finally:
        rehearsal.close()
    raise SystemExit(0 if result["status"] == "pass" else 3)


def _wm_err(S_hat, s1, mask, scene):
    std = torch.maximum(wm.inc_norm.std(), ERR_FLOOR)
    from blinkmimic.optim import clean_state, clean_rows
    keep = mask.bool()
    error = wm.state_error(clean_state(S_hat, keep), decode_state(clean_rows(s1, keep)))
    e = (error[..., :wm.robot_out_dim] / std).square().mean(-1)
    loss = (e * mask).sum() / s1.shape[0]
    if OBJECT_STATE:
        box_std = torch.maximum(wm.box_inc_norm.std(), ERR_FLOOR[:12])
        box_error = (error[..., wm.robot_out_dim:] / box_std).square().mean(-1)
        present = scene[:, :1].bool()
        # Joint replay supplies fractional window weights. Preserve them in both box reductions.
        valid = present * mask
        box_loss = (torch.where(valid.bool(), box_error, 0.0) * valid).sum() / valid.sum().clamp_min(1e-8)
        loss = loss + box_loss * mask.sum() / s1.shape[0]
        e = e + torch.where(present, box_error, 0.0)
    return loss, e[:, -1]


def _imag_transition(S, a, a_prev, f, xi_n, table_meta=None):
    next_frame = f + 1
    scene = None
    if OBJECT_STATE:
        next_frame = torch.minimum(next_frame, motion.clip_end[motion.clip_id[f]])
        scene = motion.scene(f)
    a, a_prev = _wm_actions(a, a_prev, xi_n)
    return wm.step(S, a, a_prev, xi_n, scene, table_meta), next_frame


def _imag_step(S, o_hist, a_prev, f, xi, xi_n, g, table_meta=None):
    a = pi(o_hist, g)
    S1, f1 = _imag_transition(S, a, a_prev, f, xi_n, table_meta)
    o1 = mdp.add_noise(mdp.obs(S1, a, xi, f1))
    o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
    return S1, a, o_hist, f1, motion.goal(f1, K)


def _imag_step_sensed(S, o_hist, a_prev, f, xi, xi_n, g, st, table_meta=None):
    """Imagination step with the robot's stateful signal chain (filters, delay) at the control rate."""
    a = pi(o_hist, g)
    S1, f1 = _imag_transition(S, a, a_prev, f, xi_n, table_meta)
    gyro, accel = pipe.imu_from_states(S, S1, CONTROL_DT) if robot.sensing.imu is not None else (None, None)
    st = pipe.filter_update(st, S1[5], gyro, accel, xi, CONTROL_DT, noise=True, ctrl_rate=True)
    o1, st = pipe.observe(st, pipe.raw_obs(st, S1, a, xi, f1), noise=True, delay=True)
    o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
    return S1, a, o_hist, f1, motion.goal(f1, K), st


wrist_pd = (route_a.extract_wrist_pd_params(robot, dev)
            if args.teacher_pd_scale or args.student_wrist_pd_scale or getattr(args, "branch_a_pd_scale", 0.)
            else None)


def _reward_term(S, f, a, a_prev, *, foot_contacts=None, wrist_joint=None, q_src=None, qd_src=None, xi_raw=None):
    if OBJECT_STATE:
        reward, terms = mdp.reward(S, f, a, a_prev, terms=True, w_contact=args.contact_reward,
                                   foot_contacts=foot_contacts)
        if wrist_joint is not None and args.teacher_hold_scale:
            reward = reward + route_a.teacher_hold_penalty(
                S, f, motion, wrist_joint, scale=args.teacher_hold_scale, nonboth_add=args.teacher_nonboth_add)
        if q_src is not None:
            mask, _ = route_a.teacher_hold_mask(motion, f)
            tail_cap = getattr(args, "teacher_pd_tail_cap", 0.)
            reward = reward + route_a.teacher_wrist_pd_penalty(
                q_src, qd_src, S[5], a, a_prev, xi_raw, layout, wrist_pd, mask, scale=args.teacher_pd_scale,
                u0=args.teacher_pd_u0, vel_scale=args.teacher_pd_vel_scale, tail_cap=tail_cap,
                agg=getattr(args, "teacher_pd_agg", "lse"))
        return reward, mdp.soft_termination(S, f, terms=terms)
    return mdp.reward(S, f, a, a_prev, w_contact=args.contact_reward), mdp.soft_termination(S, f)


def student_pd_cost(source, qd_next, action, previous):
    q, qd, xi = source
    return route_a.teacher_wrist_pd_penalty(
        q, qd, qd_next, action, previous, xi, layout, wrist_pd, torch.ones_like(q[..., 0], dtype=torch.bool),
        scale=args.student_wrist_pd_scale, tail_cap=args.student_wrist_pd_tail_cap,
        u0=args.student_wrist_pd_u0, agg=args.student_wrist_pd_agg)


def branch_a_pd_cost(source, qd_next, f, action, previous):
    q, qd, xi = source
    mask, _ = route_a.teacher_hold_mask(motion, f)
    return route_a.teacher_wrist_pd_penalty(
        q, qd, qd_next, action, previous, xi, layout, wrist_pd, mask,
        scale=args.branch_a_pd_scale, u0=args.branch_a_pd_u0, vel_scale=args.branch_a_pd_vel_scale,
        tail_cap=args.branch_a_pd_tail_cap, agg=args.branch_a_pd_agg)


def _student_score(S, f, cmd, contacts, terms, blend, *, soft, track_cap=None, wrist_joint=None,
                   stop_active=None, ramp_active=None, vel_active=None, both_feet_prob=None,
                   causal_heading=None, dwell_drift=None, phys_reset=False):
    """Score real and imagined student transitions against the same destination frame."""
    clip = motion.clip_id[f]
    stage = motion.clip_stage[clip]
    scene = motion.scene(f)
    recovery = student_task.recovery_clips[clip]
    reward = student_task.reward(
        S, scene, cmd, contacts, terms, args.contact_reward, blend, track_cap=track_cap, stage=stage, wrist_joint=wrist_joint,
        stop_active=stop_active, ramp_active=ramp_active, vel_active=vel_active,
        both_feet_prob=both_feet_prob, causal_heading=causal_heading, dwell_drift=dwell_drift,
        ramp_aligned=getattr(args, "causal_ramp_supervise", False),
        cmd_causal_align=getattr(args, "cmd_causal_align", False),
        local_ref_reward=getattr(args, "student_local_ref_reward", False),
        pure_cmd_override=getattr(args, "online_override_pure_cmd", False),
        zero_cmd_cont_stab_weight=getattr(args, "zero_cmd_cont_stab_weight", 0.),
        zero_cmd_stab_weight=getattr(args, "zero_cmd_stab_weight", 0.) or 0.,
        v4_zero_stop=getattr(args, "v4_zero_stop", False),
        zero_cmd_action_rate_mult=getattr(args, "zero_cmd_action_rate_mult", 2.5),
        v4_cmd_decouple=getattr(args, "v4_cmd_decouple", False),
        v4_idle_posture=getattr(args, "v4_idle_posture", False),
        idle_arm_rest_weight=getattr(args, "idle_arm_rest_weight", .25),
        idle_waist_zero_weight=getattr(args, "idle_waist_zero_weight", .15),
        idle_stop_pose_weight=getattr(args, "idle_stop_pose_weight", .35),
        idle_arm_quad_weight=getattr(args, "idle_arm_quad_weight", .8),
        v4_table_clearance=getattr(args, "v4_table_clearance", False),
        table_pen_weight=getattr(args, "table_pen_weight", 0.), recovery=recovery,
        table_meta=motion.table_meta[clip] if hasattr(motion, "table_meta") else None,
        loaded05_slip_weight=getattr(args, "loaded05_slip_weight", 0.),
        loaded05_detach_weight=getattr(args, "loaded05_detach_weight", 0.),
        loaded05_box_still_weight=getattr(args, "loaded05_box_still_weight", 0.))
    failure = student_task.failure(
        S, scene, cmd[..., 3:7].argmax(-1), recovery, soft=soft,
        stage=stage, ref_rzz=motion.root_R[f, 2, 2], approach_tilt_mode=args.approach_tilt_mode,
        approach_tilt_margin=args.approach_tilt_margin, place_tilt_mode=getattr(args, "place_tilt_mode", "fixed"),
        place_tilt_margin=getattr(args, "place_tilt_margin", .25))
    if (getattr(args, "student_keep_local_safety", False)
            and (phys_reset or not getattr(args, "student_track_term", False))):
        safety = student_task.student_tracking(
            S, f, torch.zeros_like(failure), (), soft=soft, stop_active=stop_active,
            ramp_active=ramp_active, vel_active=vel_active, cmd=cmd, keep_local_safety=True, causal_heading=causal_heading,
            ref_heading=motion.causal_yaw[f] if causal_heading is not None and hasattr(motion, "causal_yaw") else None)
        failure = 1. - (1. - failure) * (1. - safety) if soft else failure | safety
    return reward, failure


def _alternating_reward(S, f, a, a_prev, cmd, contacts, use_student, blend):
    r_a, terms = MDP.reward(mdp, S, f, a, a_prev, terms=True, w_contact=args.contact_reward, kinematic_terms=True)
    d_a = mdp.soft_termination(S, f, terms=terms)
    r_b, d_b = _student_score(S, f, cmd, contacts, terms, blend, soft=True)
    return torch.where(use_student, r_b, r_a), torch.where(use_student, d_b, d_a)


def _causal_alternating_reward(S, f, a, a_prev, cmd, contacts, use_student, blend, specialize, wrist_joint=None,
                               stop_active=None, ramp_active=None, both_feet_prob=None,
                               causal_heading=None, pd_source=None, dwell_drift=None, vel_active=None):
    r_a, terms = MDP.reward(mdp, S, f, a, a_prev, terms=True, w_contact=args.contact_reward,
                            kinematic_terms=True, foot_contacts=contacts[..., :2], stop_active=stop_active)
    phys_reset = specialize and getattr(args, "stage3_phys_reset", False)
    r_b, d_b = _student_score(S, f, cmd, contacts, terms, blend, soft=True, track_cap=student_task.track_cap(f),
                              wrist_joint=wrist_joint, stop_active=stop_active, ramp_active=ramp_active, vel_active=vel_active,
                              phys_reset=phys_reset, both_feet_prob=both_feet_prob,
                              causal_heading=causal_heading, dwell_drift=dwell_drift)
    if pd_source is not None and getattr(args, "student_wrist_pd_scale", 0.) > 0:
        r_b = r_b + student_pd_cost(pd_source, S[5], a, a_prev)
    track_term = getattr(args, "student_track_term", False)
    if specialize and not track_term and getattr(args, "stage3_dagger_weight", 0.) <= 0:
        return r_b, d_b, None
    if not specialize:
        if wrist_joint is not None and getattr(args, "branch_a_hold_scale", 0.) > 0:
            r_a = r_a + route_a.teacher_hold_penalty(
                S, f, motion, wrist_joint, scale=args.branch_a_hold_scale,
                nonboth_add=getattr(args, "branch_a_nonboth_add", 0.))
        if pd_source is not None and getattr(args, "branch_a_pd_scale", 0.) > 0:
            r_a = r_a + branch_a_pd_cost(pd_source, S[5], f, a, a_prev)
    d_a = mdp.soft_termination(S, f, terms=terms)
    if track_term and not phys_reset:
        tracking = d_a
        stages = getattr(args, "student_local_term_mask", ())
        if any(stages) or stop_active is not None or ramp_active is not None or vel_active is not None:
            tracking = student_task.student_tracking(S, f, d_a, stages, soft=True,
                                                     stop_active=stop_active, ramp_active=ramp_active, vel_active=vel_active,
                                                     cmd=cmd, keep_local_safety=getattr(args, "student_keep_local_safety", False),
                                                     causal_heading=causal_heading,
                                                     ref_heading=motion.causal_yaw[f] if causal_heading is not None
                                                     and hasattr(motion, "causal_yaw") else None)
        d_b = 1. - (1. - tracking) * (1. - d_b)
    if specialize:
        return r_b, d_b, d_a.detach()
    return torch.where(use_student, r_b, r_a), torch.where(use_student, d_b, d_a), d_a.detach()


def record_collision_costs(terms):
    collision_sums[:3].add_(torch.stack([terms[k].mean() for k in
                                        ("self_col_h_cost", "self_col_r_cost", "table_pen_cost")]))
    collision_sums[3].add_(1.)


def _teacher_real_score(state, next_frame, action, previous):
    # Called after the last physics substep and before episode returns and reset statistics are updated.
    contacts = camera.contacts()
    reward, terms = mdp.reward(state, next_frame, action, previous, terms=True, w_contact=args.contact_reward,
                               foot_contacts=contacts[..., :2].float())
    terms["contacts"] = contacts
    return reward, mdp.termination(state, next_frame, terms=terms), terms


def _p2_real_score(S, f, a, a_prev, cmd, contacts, use_student, blend, specialize, stop_active=None,
                   ramp_active=None, both_feet_prob=None, causal_heading=None, pd_source=None, vel_active=None):
    contact_weight = args.contact_reward if getattr(args, "sugar_gait", False) else 0.
    r_a, terms = MDP.reward(mdp, S, f, a, a_prev, terms=True, kinematic_terms=True,
                            w_contact=contact_weight, foot_contacts=contacts[..., :2].float(), stop_active=stop_active)
    d_a = MDP.termination(mdp, S, f, terms=terms)
    phys_reset = specialize and getattr(args, "stage3_phys_reset", False)
    r_b, d_b = _student_score(S, f, cmd, contacts.float(), terms, blend, soft=False, track_cap=student_task.track_cap(f),
                              stop_active=stop_active, ramp_active=ramp_active, vel_active=vel_active,
                              phys_reset=phys_reset, both_feet_prob=both_feet_prob, causal_heading=causal_heading)
    if pd_source is not None:
        r_b = r_b + student_pd_cost(pd_source, S[5], a, a_prev)
    if getattr(args, "student_track_term", False) and not phys_reset:
        tracking = d_a
        stages = getattr(args, "student_local_term_mask", ())
        if any(stages) or stop_active is not None or ramp_active is not None or vel_active is not None:
            tracking = student_task.student_tracking(S, f, d_a, stages, soft=False,
                                                     stop_active=stop_active, ramp_active=ramp_active, vel_active=vel_active,
                                                     cmd=cmd, keep_local_safety=getattr(args, "student_keep_local_safety", False),
                                                     causal_heading=causal_heading,
                                                     ref_heading=motion.causal_yaw[f] if causal_heading is not None
                                                     and hasattr(motion, "causal_yaw") else None)
        d_b = d_b | tracking
    col_means = (torch.stack([terms[k].mean() for k in ("self_col_h_cost", "self_col_r_cost", "table_pen_cost")])
                 if "self_col_h_cost" in terms else None)
    if specialize:
        domain_exit = cmd_domain_exit(S, f, motion, d_a, terms) if getattr(args, "stage3_dagger_weight", 0.) > 0 else d_a
        return r_b, d_b, d_a, domain_exit, col_means
    domain_exit = cmd_domain_exit(S, f, motion, d_a, terms)
    return torch.where(use_student, r_b, r_a), torch.where(use_student, d_b, d_a), d_a, domain_exit, col_means


def _gae_targets(V, rews, dones, valid=None):
    """GAE(lambda) returns over the imagined transitions; V is (H+1, B), bootstrapped from V[-1]."""
    R = V[-1]
    targets = []
    for t in range(HZ - 1, -1, -1):
        boot = rews[t] + args.gamma * (1 - dones[t]) * ((1 - args.lam) * V[t + 1] + args.lam * R)
        R = torch.where(valid[t], boot, V[t]) if valid is not None else boot
        targets.append(R)
    return torch.stack(targets[::-1])


def _critic_loss(X, Y, valid, use_student=None, student_X=None, a_prev=None):
    if valid is not None:
        X, Y, student_X, a_prev = (clean_rows(x, valid) if x is not None else None
                                   for x in (X, Y, student_X, a_prev))
    error = (critic(X, use_student, student_X, a_prev) - Y).square()
    if valid is None:
        return error.mean()
    return torch.where(valid, error, 0.0).sum() / valid.sum().clamp_min(1)


def _wm_norm_data(S0, S1, a, a_prev, xi, scene, table_meta=None):
    xi_n = normalize_xi(xi)
    a, a_prev = _wm_actions(a, a_prev, xi_n)
    table_args = {} if table_meta is None else dict(table_meta=table_meta)
    return wm.inputs(S0, a, a_prev, xi_n, scene, **table_args), wm.targets(S0, S1), wm.increments(S0, S1)


def _critic_input(S, f, xi_n, g):
    return torch.cat((mdp.critic_features(S, f, xi_n), g), -1)


def _student_critic_input(S, f, xi_n, contacts, stop_active, vel_active, ramp_active):
    return mdp.student_critic_features(S, f, xi_n, contacts, stop_active=stop_active,
                                       vel_active=vel_active, ramp_active=ramp_active)


wm_rollout = torch.compile(_wm_rollout)
wm_err = torch.compile(_wm_err)
imag_step = torch.compile(_imag_step)
imag_step_sensed = torch.compile(_imag_step_sensed)
reward_term = torch.compile(_reward_term)
if ALTERNATING:
    alternating_reward = torch.compile(_alternating_reward)
if MODEL_B_ALTERNATING:
    causal_alternating_reward = torch.compile(_causal_alternating_reward)
    p2_real_score = torch.compile(_p2_real_score) if args.compile_more else _p2_real_score
critic_input_c = torch.compile(_critic_input)
if args.v4_causal_critic:
    student_critic_input_c = torch.compile(_student_critic_input)
wm_norm_data_c = torch.compile(_wm_norm_data)
gae_targets_c = torch.compile(_gae_targets)
critic_loss_c = torch.compile(_critic_loss)


def update_wm_normalizers(transition):
    if FROZEN_STAGE1_WM or (MODEL_B_ALTERNATING and gate.stage == 1):
        return
    mask = ~transition["is_student"] if ALTERNATING else None
    if MODEL_B_ALTERNATING:
        if gate.stage == 3 and getattr(args, "stage3_wm_norm_all", False):
            mask = torch.ones_like(transition["is_student"], dtype=torch.bool)
        else:
            mask = mask | transition["in_teacher_domain"]
    if "force_active" in transition:
        valid = ~transition["force_active"]
        mask = valid if mask is None else mask & valid
    def field(name):
        return clean_rows(transition[name], mask) if mask is not None else transition[name]

    S0, S1 = decode_state(field("s")), decode_state(field("s1"))
    scene = motion.scene(field("f")) if OBJECT_STATE else None
    norm_data = wm_norm_data_c if args.compile_more else _wm_norm_data
    table_args = {}
    if wm.use_table_meta and hasattr(motion, "table_meta"):
        table_args["table_meta"] = pack_table_meta(motion.table_meta[motion.clip_id[field("f")]])
    inputs, targets, increments = norm_data(S0, S1, field("a"), field("a_prev"), field("xi"), scene, **table_args)
    wm.update_normalizers(inputs, targets, increments, scene, mask)


def lr_at(it: int) -> float:
    return cosine_lr(args.lr, .05 if GEOMETRY_SUPERVISION else .03, args.lr_decay_iters, it)


def set_requires_grad(m: nn.Module, flag: bool):
    for p in m.parameters():
        p.requires_grad_(flag)


def set_command_bptt_grad(enabled, *, keep_encoder_grad: bool = False):
    encoder_grad = enabled or keep_encoder_grad
    pi.cmd_encoder.requires_grad_(encoder_grad)
    if MODEL_B_ALTERNATING:
        pi.cmd_ln.requires_grad_(encoder_grad)
        if pi.predict_rel_root:
            pi.hat_rel.requires_grad_(enabled)
            if not enabled:
                pi.hat_rel.zero_grad(set_to_none=True)


# ------------------------------------------------------------------------------------------------
mirror = Mirror(robot, layout.slices, dev, link_bodies=layout.link_bodies) if args.wm_mirror > 0 else None


if DIRECT:
    tri.mirror = mirror


def _mirror_windows(w: dict, n: int) -> dict:
    """Replace the first n windows by their mirror images (states, actions, sim context)."""
    out = dict(w)
    present = w["scene"][:n, :1].bool() if OBJECT_STATE else None
    ms = lambda x: flatten_state(mirror.state(decode_state(x), present))  # noqa: E731
    for k, fn in (("s", ms), ("s1", ms), ("a", mirror.joints), ("a_prev", mirror.joints), ("xi", mirror.xi)):
        out[k] = torch.cat((fn(w[k][:n]), w[k][n:]))
    if OBJECT_STATE:
        out["scene"] = torch.cat((mirror.box_scene(w["scene"][:n]), w["scene"][n:]))
    return out


def wm8_metrics(window):
    all_sum, all_batches, inside_sum, inside_batches = window.tolist()
    return dict(wm_err8=all_sum / all_batches if all_batches else None,
                wm_err8_batches=int(all_batches),
                wm_err8_in_domain=inside_sum / inside_batches if inside_batches else None,
                wm_err8_in_domain_batches=int(inside_batches))


def wm_update():
    if TRI:
        loss, e8 = tri.fit(buffer, wm_err, opt_wm, wm_params, opt_fail)
        if MODEL_B_ALTERNATING:
            # Replays share the same graph across warmup, extension and joint training.
            gate_wm8.add_(torch.where(wm8_enabled, tri.wm8_stats, 0.))
        return loss, e8
    w = buffer.sample_windows(args.wm_batch, args.wm_window)
    w = clean_windows(w)
    scene = motion.scene(w["f"][:, 0]) if OBJECT_STATE else None
    w["scene"] = scene
    if mirror is not None:
        w = _mirror_windows(w, int(args.wm_batch * args.wm_mirror))
    table_args = {}
    if wm.use_table_meta and hasattr(motion, "table_meta"):
        tables = pack_table_meta(motion.table_meta[motion.clip_id[w["f"][:, 0]]])
        if mirror is not None:
            n = int(args.wm_batch * args.wm_mirror)
            tables[:n] = mirror_packed_table_meta(tables[:n])
        table_args["table_meta"] = tables
    S_hat = wm_rollout(w["s"], w["a"], w["a_prev"], w["xi"], w["scene"], **table_args)
    loss, e_last = wm_err(S_hat, w["s1"], w["mask"], w["scene"])
    opt_wm.zero_grad(set_to_none=True)
    loss.backward()
    gn = nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
    masked_step(opt_wm, loss.isfinite() & gn.isfinite() & w["mask"].bool().any())
    m = w["mask"][:, -1]
    return loss.detach() / args.wm_window, (e_last.detach() * m).sum() / m.sum().clamp(min=1)


def sample_valid_starts(B: int):
    if args.no_sync:
        # fixed-size selection without reading the valid count on the host: stable-sort the valid
        # candidates first (only starts within H frames of a clip end are invalid, < 1%)
        s, h = buffer.sample_starts(2 * B, Hh)
        f = s["f"]
        ok = f + HZ <= motion.clip_end[motion.clip_id[f]]
        idx = torch.sort((~ok).to(torch.uint8), stable=True).indices[:B]
        return {k: v[idx] for k, v in s.items()}, {k: v[idx] for k, v in h.items()}
    starts, hists, n = [], [], 0
    while n < B:
        s, h = buffer.sample_starts(2 * B, Hh)
        f = s["f"]
        ok = f + HZ <= motion.clip_end[motion.clip_id[f]]
        idx = ok.nonzero(as_tuple=False).squeeze(-1)[: B - n]
        starts.append({k: v[idx] for k, v in s.items()}), hists.append({k: v[idx] for k, v in h.items()})
        n += len(idx)
    cat = lambda ds: {k: torch.cat([d[k] for d in ds]) for k in ds[0]}  # noqa: E731
    return cat(starts), cat(hists)


class Graphed:
    """Run ``fn`` eagerly until ``ready()``; then eagerly on a side stream for ``warmup`` calls, capture it as a CUDA
    graph on the next call and replay it from then on. Borrowed outputs are valid until the next replay."""

    def __init__(self, fn, ready, warmup: int = 3, borrow_outputs=False):
        self.borrow_outputs = borrow_outputs
        self.fn, self.ready, self.warmup, self.calls, self.graph, self.out = fn, ready, warmup, 0, None, None
        self.warmup_stream = None

    def __call__(self, *args):
        if self.graph is None and not self.ready():
            return self.fn(*args)
        self.calls += 1
        if self.calls <= self.warmup:
            if self.warmup_stream is None:
                self.warmup_stream = torch.cuda.Stream()
            side = self.warmup_stream
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                out = self.fn(*args)
            torch.cuda.current_stream().wait_stream(side)
            return out
        if self.graph is None:
            torch.cuda.synchronize()
            self.warmup_stream = None
            torch.cuda.empty_cache()  # return the eager phase's cached blocks before the graph takes its own pool
            t0 = time.time()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out = self.fn(*args)
            torch.cuda.synchronize()
            print(f"cuda_graph: captured {self.fn.__name__} in {time.time() - t0:.1f} s, "
                  f"{torch.cuda.memory_reserved() / 2**30:.1f} GB reserved", flush=True)  # fmt: skip
        self.graph.replay()
        return self.out if self.borrow_outputs else tuple(x.clone() for x in self.out)

    def close(self):
        self.out = self.graph = self.warmup_stream = None
        self.calls = 0


def actor_update(*, critic_only=False):
    specialize = ALTERNATING and gate.stage == 3
    causal_critic = getattr(args, "v4_causal_critic", False)
    replay_policy_depth = MODEL_B_ALTERNATING and getattr(args, "replay_policy_depth", False)
    stage3_dagger = MODEL_B_ALTERNATING and specialize and getattr(args, "stage3_dagger_weight", 0.) > 0
    if stage3_dagger and args.stage3_unfreeze_depth:
        raise ValueError("--stage3_unfreeze_depth cannot be combined with --stage3_dagger_weight > 0 because Stage 3 "
                         "DAgger detaches depth to keep imagined teacher targets aligned with frozen teacher depth")
    with_oracle = (not specialize or stage3_dagger) and not critic_only
    cmd_rl = globals().get("opt_cmd_rl")
    keep_cmd_bptt_grad = (MODEL_B_ALTERNATING and not specialize and not critic_only and gate.stage == 2
                          and getattr(args, "stage2_cmd_bptt_lr", 0.) > 0)
    stage2_bptt = keep_cmd_bptt_grad and gate.rung >= 2
    joint_command = MODEL_B_ALTERNATING and specialize
    step_cmd_rl = stage2_bptt or joint_command
    if (step_cmd_rl or keep_cmd_bptt_grad) and cmd_rl is None:
        raise ValueError("Model B alternating command BPTT requires opt_cmd_rl")
    trainable = actor_params + specialization_params if specialize else actor_params
    if MODEL_B_ALTERNATING:
        if getattr(args, "v4_stratified_starts", False):
            age, world_id = buffer.stratified_start_indices(
                args.pi_batch, Hh, stage34_frac=args.v4_stage34_start_frac, trans_frac=args.v4_trans_start_frac)
        else:
            age, world_id = buffer.start_indices(args.pi_batch, Hh)
        s, h = buffer.starts_at(age, world_id, Hh)
        row = buffer._row(age)
        if causal_critic:
            s["contact0"] = buffer.data["contact0"][row, world_id]
        alpha_d = buffer.data["depth_gate"][row, world_id, None]
        if with_oracle:
            initial_in_domain = buffer.data["in_teacher_domain"][row, world_id]
    elif TRI and not DIRECT:
        s, h = buffer.eligible_starts(args.pi_batch, Hh)
    else:
        s, h = buffer.sample_starts(args.pi_batch, Hh) if OBJECT_STATE else sample_valid_starts(args.pi_batch)
    from blinkmimic.objective import actor_objective_varlen, boundary, rollout_frames
    from blinkmimic.optim import clean_rows, clean_state, gated_ema, masked_step
    B = args.pi_batch
    frames = s["f"][None, :] + torch.arange(HZ + 1, device=dev)[:, None]
    remaining = torch.full_like(s["f"], HZ)
    if OBJECT_STATE:
        last = motion.clip_end[motion.clip_id[s["f"]]]
        frames, destinations, remaining = rollout_frames(s, last, HZ)
    if "ep_step" in s:
        remaining = remaining.minimum(env.max_episode_steps - s["ep_step"])
    length = remaining.clamp(0, HZ)
    valid = torch.arange(HZ, device=dev)[:, None] < length
    active = length > 0
    count = active.sum().clamp_min(1)
    s = {key: clean_rows(x, active) for key, x in s.items()}
    h = {key: clean_rows(x, active) for key, x in h.items()}
    frames = torch.where(active, frames, 0)
    if MODEL_B_ALTERNATING:
        alpha_d = clean_rows(alpha_d, active)
    S = decode_state(s["s"])
    xi, f, a_prev = s["xi"], s["f"], s["a_prev"]
    table_args = {}
    if getattr(wm, "use_table_meta", False) and hasattr(motion, "table_meta"):
        table_args["table_meta"] = pack_table_meta(motion.table_meta[motion.clip_id[f]])
    xi_n = normalize_xi(xi)
    if TRI:
        for enc in vector_encoders:
            set_requires_grad(enc, False)
        with torch.no_grad():
            if MODEL_B_ALTERNATING:
                o_hist = h["body"]
                if not specialize or stage3_dagger:
                    o_hist = torch.cat((o_hist, h["relative"]), -1)
                    current = mdp.with_box_features(o_hist[:, -1], S, f)
            elif DIRECT:
                clean_history = mdp.obs(decode_state(h["s"]), h["a_prev"], h["xi"], h["f"])
                o_hist = h["body"] if ALTERNATING else mdp.add_noise(clean_history)[..., :BODY]
                if CAUSAL:
                    o_hist = torch.cat((o_hist, h["relative"]), -1)
                    current = torch.cat((o_hist[:, -1], clean_history[:, -1, BODY_WITH_ROOT:]), -1)
                else:
                    current = torch.cat((o_hist[:, -1], s["relative"], clean_history[:, -1, BODY_WITH_ROOT:]), -1)
            else:
                o_hist = h["measured"][..., :BODY]
                clean = mdp.obs(S, a_prev, xi, f)
                current = torch.cat((h["measured"][:, -1], clean[:, 99:]), -1)
            all_goals = (None if causal_critic and specialize and not stage3_dagger else
                         motion.goal(frames.flatten(), K).view(HZ + 1, args.pi_batch, -1))
            if MODEL_B_ALTERNATING:
                scene = motion.scene(f)
                priv = pi.privileged(current, all_goals[0]) if (not specialize or stage3_dagger) else None
                z = None if specialize and args.stage3_unfreeze_depth else pi.encode_depth(s["depth"])
                if replay_policy_depth and z is not None:
                    z_policy0 = pi.encode_depth(s["policy_depth"])
            elif EXPANDED:
                priv = pi.privileged(current, all_goals[0])
                scene = motion.scene(f)
                if CAUSAL:
                    z = pi.encode_depth(s["depth"])
                    actor_input = pi.actor_features(o_hist, z, priv, depth_dropout=True)
                    references = None
                else:
                    z = pi.encode_all(o_hist, s["depth"], priv)
                    actor_input = torch.cat((pi.body_norm(o_hist).flatten(1), z), -1) if DIRECT else z
                    references = pi.normalize_goal(all_goals[1:])
            else:
                z = pi.encode_depth(s["depth"])
    elif pipe.stateful:  # the observations the policy actually saw, and the sensing state after the last one
        o_hist, st = h["o"], pipe.unpack(s["obs_state"])
    else:
        with torch.no_grad():
            o_hist = mdp.obs(decode_state(h["s"]), h["a_prev"], h["xi"], h["f"])
        o_hist = mdp.add_noise(o_hist)
    if MODEL_B_ALTERNATING and specialize and args.stage3_unfreeze_depth:
        z = pi.encode_depth(s["depth"])
        if replay_policy_depth:
            z_policy0 = pi.encode_depth(s["policy_depth"])
    queue = None
    if MODEL_B_ALTERNATING and getattr(args, "imagine_sensor_delay", False):
        with torch.set_grad_enabled(specialize and args.stage3_unfreeze_depth):
            queue = ImaginedSensorQueue(robot.dr, s, pi.encode_depth)
        policy_z = getattr(queue, "depth", z)
    set_requires_grad(wm, False)
    set_requires_grad(critic, False)
    B = args.pi_batch
    use_student = None
    if ALTERNATING:
        use_student = torch.rand(B, device=dev) < p_imag
        online = any(k in s for k in ("stop_active", "ramp_active", "vel_active"))
        if online:
            use_student = use_student | online_cmd.override_mask(s)
        cmd = s["cmd"]
        cmd_state = CommandState.from_replay(f, cmd, s["cmd_state"])
        cmds, contacts, wrist_joints, oracle_actions = [], [], [], []
        set_command_bptt_grad(specialize, keep_encoder_grad=keep_cmd_bptt_grad)
        if MODEL_B_ALTERNATING and (not specialize or stage3_dagger):
            step_fn = (tri.alternating_step_stage3 if stage3_dagger else
                       tri.alternating_step_stage2_bptt if keep_cmd_bptt_grad else tri.alternating_step)
    g0 = (all_goals[0] if all_goals is not None else None) if TRI else motion.goal(f, K)
    g = g0
    S0 = S
    sym_weight = getattr(args, "zero_cmd_sym_weight", 0.) if MODEL_B_ALTERNATING and not critic_only else 0.
    use_drift = MODEL_B_ALTERNATING and getattr(args, "zero_cmd_cont_stab_weight", 0.) > 0
    if use_drift or sym_weight:
        from blinkmimic.tri_training import window_drift, zero_command_masks
        zero_mask, calm_mask = zero_command_masks(S0, cmd, use_student, active, s.get("stop_active"))
    if sym_weight:
        # Use the paired camera view from the very same transition. Invalid replay rows
        # may contain uninitialized pixels, which must not reach the CNN.
        paired_key = "policy_mirror_depth" if replay_policy_depth else "mirror_depth"
        mirror_depth = clean_rows(buffer.data[paired_key][row, world_id], active)
        mirror_z = pi.encode_depth(mirror_depth)
        student_z = z_policy0 if replay_policy_depth else z
        sym_loss, rel_dwell_loss = tri.zero_command_symmetry_loss(
            o_hist, student_z, mirror_z, cmd, alpha_d, zero_mask, calm_mask)
    Ss, As, Aps, Fs, Gs = [], [], [], [], []
    raw_actions = []
    student_pd = MODEL_B_ALTERNATING and (
        getattr(args, "student_wrist_pd_scale", 0.) > 0
        or (not specialize and getattr(args, "branch_a_pd_scale", 0.) > 0)
    )
    teacher_pd = getattr(args, "teacher_pd_scale", 0.) > 0.
    both_feet_probs = []
    teacher_contacts = TRI and not ALTERNATING and getattr(tri, "teacher_wrist_contact", False)
    teacher_feet = TRI and not ALTERNATING and getattr(tri, "teacher_foot_contact", False)
    if teacher_feet:
        foot_contacts = []
    if teacher_contacts:
        wrist_joints = []
    if teacher_pd or student_pd:
        q_srcs, qd_srcs = [], []
    for t in range(HZ):
        live = valid[t]
        S = clean_state(S, live)
        a_prev = clean_rows(a_prev, live)
        if TRI:
            z = clean_rows(z, live)
            o_hist = clean_rows(o_hist, live)
            if ALTERNATING:
                # The successor command belongs to X_L even when its transition is padding.
                cmds.append(cmd)
                cmd = clean_rows(cmd, live)
                if priv is not None:
                    priv = clean_rows(priv, live)
            elif EXPANDED:
                actor_input = clean_rows(actor_input, live)
        if teacher_pd or student_pd:
            q_srcs.append(S[4])
            qd_srcs.append(S[5])
        Aps.append(a_prev)
        if TRI:
            if EXPANDED:
                f = frames[t + 1]
                if MODEL_B_ALTERNATING:
                    # Pass a tensor throughout the aligned rollout, keeping the legacy call signature otherwise.
                    policy_input = dict(policy_z=z_policy0 if t == 0 else z) if replay_policy_depth else {}
                    if queue is not None:
                        policy_input = dict(policy_z=clean_rows(policy_z, live))
                    if specialize and not stage3_dagger:
                        S, a_prev, z, contact = tri.student_step(S, z, o_hist, cmd, a_prev, xi_n, scene, alpha_d,
                                                                **policy_input, **table_args)
                    else:
                        S, a_prev, z, contact, oracle = step_fn(
                            S, z, o_hist, priv, cmd, a_prev, xi_n, scene, use_student, alpha_d,
                            with_oracle=with_oracle, **policy_input, **table_args,
                        )
                        if with_oracle:
                            oracle_actions.append(oracle)
                    if isinstance(contact, tuple):
                        if len(contact) == 3:
                            both_feet_probs.append(contact[2])
                        contact, wrist_joint = contact[:2]
                        wrist_joints.append(wrist_joint)
                    contacts.append(contact)
                    if t + 1 < HZ:
                        goal = all_goals[t + 1] if (not specialize or stage3_dagger) else None
                        o_hist, priv = tri.alternating_observation(S, o_hist, a_prev, xi, f, goal)
                        if queue is not None:
                            delivered, policy_z = queue.step(o_hist[:, -1], z)
                            o_hist = torch.cat((o_hist[:, :-1], delivered[:, None]), 1)
                        cmd = motion.commands.sample_cmd(f, cmd_state)
                        if online:
                            cmd = online_cmd.replay_command(cmd, cmds[-1], s, motion, f)
                        alpha_d = step_depth_gate(alpha_d, cmd)
                elif ALTERNATING:
                    S, a_prev, z, contact, oracle = tri.alternating_step(
                        S, z, o_hist, priv, cmd, a_prev, xi_n, scene, references[t],
                        use_student, **table_args,
                    )
                    contacts.append(contact)
                    oracle_actions.append(oracle)
                    if t + 1 < HZ:
                        o_hist, priv = tri.alternating_observation(S, o_hist, a_prev, xi, f, all_goals[t + 1])
                        cmd = motion.commands.sample_cmd(f, cmd_state)
                elif DIRECT:
                    reference = references[t] if references is not None else None
                    step = tri.direct_step(S, z, actor_input, o_hist[:, -1], a_prev, xi_n, scene, reference, **table_args)
                    if teacher_feet:
                        foot_contacts.append(clean_rows(step[5], live))
                    if teacher_contacts:
                        S, a_prev, z, raw, wrist_joint = step[:5]
                        wrist_joints.append(wrist_joint)
                    else:
                        S, a_prev, z, raw = step[:4]
                    if args.full_at_updates:
                        raw_actions.append(raw)
                else:
                    S, a_prev, z = tri.imagine_step(S, z, actor_input, a_prev, xi_n, scene, references[t], **table_args)
                if not ALTERNATING and t + 1 < HZ:
                    if REENCODED:
                        o_hist, actor_input = tri.reencode_actor_input(S, o_hist, a_prev, xi, f, all_goals[t + 1], z)
                    else:
                        actor_input = z.detach()
            else:
                S, a_prev, o_hist, current, z, f = tri.imagine_step(S, o_hist, current, z, a_prev, f, xi, xi_n, g, **table_args)
            g = all_goals[t + 1] if all_goals is not None else None
        elif pipe.stateful:
            S, a_prev, o_hist, f, g, st = imag_step_sensed(S, o_hist, a_prev, f, xi, xi_n, g, st, **table_args)
        else:
            S, a_prev, o_hist, f, g = imag_step(S, o_hist, a_prev, f, xi, xi_n, g, **table_args)
        S = clean_state(S, live)
        a_prev = clean_rows(a_prev, live)
        Ss.append(S), As.append(a_prev), Fs.append(f), Gs.append(g)
    flat = lambda xs: torch.stack(xs).flatten(0, 1)  # noqa: E731  (H*B, ...)
    S_all = tuple(flat([St[i] for St in Ss]) for i in range(len(S)))
    f_all = clean_rows(destinations.flatten() if OBJECT_STATE else flat(Fs), valid.flatten())
    contacts = [clean_rows(x, valid[t]) for t, x in enumerate(contacts)] if ALTERNATING else []
    if teacher_contacts or MODEL_B_ALTERNATING:
        wrist_joints = [clean_rows(x, valid[t]) for t, x in enumerate(wrist_joints)]
    if MODEL_B_ALTERNATING:
        joint_args = {"wrist_joint": flat(wrist_joints)} if wrist_joints else {}
        if use_drift:
            joint_args["dwell_drift"] = window_drift(
                S0, S_all, calm_mask, valid, zero=zero_mask if getattr(args, "v4_zero_stop", False) else None)
        if both_feet_probs:
            joint_args["both_feet_prob"] = flat(both_feet_probs)
        if student_pd:
            joint_args["pd_source"] = (flat(q_srcs), flat(qd_srcs), xi.repeat(HZ, 1))
        if "yaw_u" in s:
            u = s["yaw_u"]
            headings = []
            for state in Ss:
                heading, u = causal_safe_yaw_step(state[1], u)
                headings.append(heading)
            joint_args["causal_heading"] = flat(headings)
        if online:
            for key in ("stop_active", "ramp_active", "vel_active"):
                if key in s:
                    joint_args[key] = s[key].repeat(HZ)
        r, d, track_done = causal_alternating_reward(S_all, f_all, flat(As), flat(Aps), clean_rows(flat(cmds), valid.flatten()),
                                                     flat(contacts), use_student.repeat(HZ), reward_blend, specialize,
                                                     **joint_args)
    elif ALTERNATING:
        blend = reward_blend if specialize and args.student_reward == "command" else None
        r, d = alternating_reward(S_all, f_all, flat(As), flat(Aps), clean_rows(flat(cmds), valid.flatten()), flat(contacts),
                                  use_student.repeat(HZ), blend)
    else:
        teacher_args = {}
        if teacher_feet:
            teacher_args["foot_contacts"] = flat(foot_contacts)
        if teacher_contacts:
            teacher_args["wrist_joint"] = flat(wrist_joints)
        if teacher_pd:
            teacher_args.update(q_src=flat(q_srcs), qd_src=flat(qd_srcs), xi_raw=s["xi"].repeat(HZ, 1))
        r, d = reward_term(S_all, f_all, flat(As), flat(Aps), **teacher_args)
    r, d = r.view(HZ, B), d.view(HZ, B)
    if OBJECT_STATE:
        if ALTERNATING and not MODEL_B_ALTERNATING:
            with torch.no_grad():
                complete_b = use_student & (remaining >= HZ)
                survived = (1. - d.detach()).prod(0)
                alternating_window[2].add_(torch.where(complete_b, survived, 0.).sum(dtype=torch.float64))
                alternating_window[3].add_(complete_b.sum())
    r, d = clean_rows(r, valid), clean_rows(d, valid)
    rews, dones = r.detach(), d.detach()
    goals = all_goals if TRI else torch.stack([g0, *Gs])
    dual_critic = getattr(critic, "student_in_dim", 0) > 0
    all_cmds = None
    if dual_critic:
        with torch.no_grad():
            cmd_boot = motion.commands.sample_cmd(f, cmd_state)
            if online:
                cmd_boot = online_cmd.replay_command(cmd_boot, cmds[-1], s, motion, f)
            all_cmds = torch.stack((*cmds, cmd_boot))
    actions = torch.stack((s["a_prev"], *As))
    state_frames = frames if TRI else torch.stack((s["f"], *Fs))
    rollout = (S0, tuple(st.detach() for st in S_all), s["f"], state_frames[1:].flatten(), goals, xi_n,
               rews, dones, valid, use_student, all_cmds, actions.detach())
    if causal_critic:
        # s and contacts have already been cleaned with active and valid[t], respectively.
        all_contacts = torch.stack((s["contact0"].float(), *contacts))
        overrides = (s.get("stop_active"), s.get("vel_active"), s.get("ramp_active"))
        rollout += (all_contacts.detach(), *overrides)
    if critic_only:
        set_requires_grad(wm, True)
        set_requires_grad(critic, True)
        set_command_bptt_grad(True)
        return (), rollout
    if args.full_at_updates:
        with torch.no_grad():
            valid_count = valid.sum() if valid is not None else HZ * B
            budget_counts[4].add_(valid_count)
            count_commands(torch.stack(raw_actions if DIRECT else As), 2, valid)
    end = lambda x: boundary(x, length)
    state = tuple(end(torch.stack((x, *(st[i] for st in Ss)))) for i, x in enumerate(S0))
    base_in = None
    if not (causal_critic and specialize):
        base_in = (critic_input_c if args.compile_more else _critic_input)(state, end(state_frames), xi_n, end(goals))
    if causal_critic:
        stu_base = student_critic_input_c(state, end(state_frames), xi_n, end(all_contacts), *overrides)
        stu_in = torch.cat((stu_base, end(all_cmds)), -1)
    else:
        stu_in = torch.cat((base_in, end(all_cmds)), -1) if dual_critic else None
    extra = dict(a_prev=end(actions)) if getattr(critic, "prev_action_dim", 0) else {}
    target_critic = critic_target if getattr(args, "critic_target_tau", 0.) > 0 else critic
    if dual_critic:
        v_boot = target_critic(None if specialize else base_in, use_student, stu_in, **extra)
    else:
        v_boot = target_critic(base_in, use_student, **extra)
    J, c_t, c = actor_objective_varlen(r, d, v_boot, args.gamma, valid)
    r_sum = (c_t * r).detach().sum(0)
    rl_loss = -torch.where(active, J, 0.).sum() / count
    loss = rl_loss
    if sym_weight:
        loss = loss + sym_weight * (sym_loss + .5 * rel_dwell_loss)
    if getattr(args, "wm_joint_contact_modes", False):
        tri.record_stage("actor_start_share", s["f"], active)
    if getattr(args, "teacher_streak_scale", 0.):
        eligible, loaded = route_a.teacher_hold_mask(motion, s["f"])
        mass = route_a.teacher_violation_mass(torch.stack(wrist_joints), eligible & valid, loaded, s)
        loss = loss + route_a.teacher_streak_loss(mass, args.gamma, c_t, valid, args.teacher_streak_scale)
    if not ALTERNATING and args.teacher_geom_scale > 0:
        geom_cost = route_a.teacher_wrist_geom_cost(
            S_all, f_all, motion, kin, wrist_geom_params, tip_weight=args.teacher_geom_tip_weight).view(HZ, B)
        loss = loss + route_a.teacher_aux_loss(geom_cost, args.gamma, c_t, valid, args.teacher_geom_scale)
    if not ALTERNATING and args.teacher_loaded05_still_scale > 0:
        still_cost = route_a.teacher_loaded05_still_cost(S_all, f_all, motion).view(HZ, B)
        loss = loss + route_a.teacher_aux_loss(still_cost, args.gamma, c_t, valid, args.teacher_loaded05_still_scale)
    if MODEL_B_ALTERNATING:
        dagger_loss = anchor_loss = loss.new_zeros(())
        if not specialize or stage3_dagger:
            with torch.no_grad():
                d_initial = mdp.soft_termination(S0, s["f"])
                if getattr(args, "soft_dagger_domain_exit", False):
                    d_initial = soft_cmd_domain_exit(S0, s["f"], motion, d_initial)
                    track_done = soft_cmd_domain_exit(S_all, f_all, motion, track_done)
                d_a = torch.cat((d_initial[None], track_done.view(HZ, B)[:-1]), dim=0)
            actions, targets = torch.stack(As), torch.stack(oracle_actions)
            scale = getattr(args, "l05_dagger_scale", 1.)
            step_scale = None
            if online or scale != 1.:
                step_scale = online_cmd.dagger_scale(s, motion, scale, getattr(args, "causal_ramp_supervise", False))
            zero_rung = getattr(args, "stage2_zero_decouple_rung", -1)
            zero_decouple = specialize or (MODEL_B_ALTERNATING and gate.stage == 2
                                           and zero_rung >= 0 and gate.rung >= zero_rung)
            zero_scale = getattr(args, "stage3_zero_dagger_scale", 1.)
            if zero_decouple and zero_scale != 1.:
                from blinkmimic.tri_training import zero_imitation_mask
                is_zero = zero_imitation_mask(motion, s["f"], torch.stack(cmds))
                factor = torch.where(is_zero, zero_scale, 1.)
                step_scale = factor if step_scale is None else step_scale * factor
            dagger_loss = imagined_dagger(actions, targets, valid, d_a, use_student,
                                          initial_in_domain=initial_in_domain, step_scale=step_scale)
            if not specialize:
                anchor_loss = action_mse(actions, targets, valid & ~use_student.unsqueeze(0))
                loss = loss + dagger_weight * dagger_loss + (1. - p_imag) * anchor_weight * anchor_loss
            else:
                loss = loss + dagger_weight * dagger_loss
    elif ALTERNATING:
        dagger_loss = legacy_imagined_dagger(torch.stack(As), torch.stack(oracle_actions), valid, c_t, use_student)
        loss = loss + dagger_weight * dagger_loss
    unified = joint_command and getattr(args, "student_unified_cmd_opt", False)
    if unified:
        cmd_rl = opt_cmd_unified
    active_cmd_bptt = ()
    if step_cmd_rl:
        active_cmd_bptt = cmd_bptt_params if joint_command else globals().get("cmd_stage2_bptt_params", cmd_bptt_params)
    if step_cmd_rl or keep_cmd_bptt_grad:
        cmd_rl.zero_grad(set_to_none=True)
    opt_pi.zero_grad(set_to_none=True)
    loss.backward()
    if unified:
        rl_cmd_gn = nn.utils.clip_grad_norm_(active_cmd_bptt, 2.0)
        unified_cmd.merge(args.student_cmd_fit_weight if keep_stage3_teacher else 0., args.student_cmd_rl_weight)
    gn = nn.utils.clip_grad_norm_(trainable, 1.0)
    if args.pi_clip_value > 0:
        nn.utils.clip_grad_value_(trainable, args.pi_clip_value)
    finite = torch.isfinite(gn) & loss.isfinite() & active.any()
    if step_cmd_rl:
        cmd_gn = nn.utils.clip_grad_norm_(active_cmd_bptt, 1.0)
        if args.pi_clip_value > 0:
            nn.utils.clip_grad_value_(active_cmd_bptt, args.pi_clip_value)
        finite = finite & torch.isfinite(cmd_gn)
        if unified:
            finite = finite & torch.isfinite(rl_cmd_gn) & unified_cmd.ok
    if args.no_sync:
        NONFINITE.add_((~finite).long())
    masked_step(opt_pi, finite)
    if step_cmd_rl:
        masked_step(cmd_rl, finite)
    if pi_avg is not None:
        gated_ema(pi_avg, pi, args.pi_ema, finite)
    set_requires_grad(wm, True)
    set_requires_grad(critic, True)
    if ALTERNATING:
        set_command_bptt_grad(True)
    elif TRI and not getattr(args, "freeze_teacher_backbones", False):
        for enc in vector_encoders:
            set_requires_grad(enc, True)
    n_steps = length.clamp_min(1)
    reward_limit = mdp.step_reward_limit(s["f"])
    if OBJECT_STATE and not getattr(args, "sugar_gait", False):
        reward_limit = reward_limit + 2 * args.contact_reward * CONTROL_DT
    reward = torch.where(active, r_sum / n_steps / reward_limit, 0.).sum() / count
    metrics = (loss.detach(), reward, gn.detach(), torch.where(active, c.detach(), 0.).sum() / count)
    if ALTERNATING:
        metrics += (rl_loss.detach(), dagger_loss.detach())
        if MODEL_B_ALTERNATING:
            metrics += (anchor_loss.detach(),)
            if not specialize:
                gate_actor_losses[:3].add_(torch.stack(metrics[-3:]))
                gate_actor_losses[3].add_(1)
    return metrics, rollout


@torch.no_grad()
def critic_warmup_rollout():
    return actor_update(critic_only=True)


def critic_update(initial, predicted, first_frame, frames, goals, xi_n, rews, dones, valid, use_student=None,
                  all_cmds=None, actions=None, all_contacts=None, stop_active=None, vel_active=None, ramp_active=None):
    # Consume the caller's current actor rollout. Both graphs use the same CUDA stream.
    B = xi_n.shape[0]
    v_loss = torch.zeros((), device=dev)
    dual_critic = getattr(critic, "student_in_dim", 0) > 0
    specialize = ALTERNATING and gate.stage == 3
    with torch.no_grad():
        S_c = tuple(torch.cat((s0, st), 0) for s0, st in zip(initial, predicted))
        f_c = torch.cat((first_frame, frames))
        xi_c = xi_n.unsqueeze(0).expand(HZ + 1, -1, -1).flatten(0, 1)
        if valid is None:
            valid = torch.ones_like(rews, dtype=torch.bool)
        length = valid.long().sum(0)
        valid_states = torch.arange(HZ + 1, device=dev)[:, None] <= length
        # A zero-length sample has no training target or normalization weight.
        valid_states = valid_states & (length > 0)
        keep = valid_states.flatten()
        S_c = clean_state(S_c, keep)
        f_c, xi_c = clean_rows(f_c, keep), clean_rows(xi_c, keep)
        causal_critic = getattr(args, "v4_causal_critic", False)
        base_X = None
        if not (causal_critic and specialize):
            base_X = critic_input_c(S_c, f_c, xi_c, clean_rows(goals.flatten(0, 1), keep)).view(HZ + 1, B, -1)
        if causal_critic:
            flags = tuple(clean_rows(x.expand(HZ + 1, -1), valid_states).flatten() if x is not None else None
                          for x in (stop_active, vel_active, ramp_active))
            contacts = clean_rows(all_contacts, valid_states).flatten(0, 1)
            student_base = student_critic_input_c(S_c, f_c, xi_c, contacts, *flags).view(HZ + 1, B, -1)
        else:
            student_base = base_X
        if actions is not None:
            actions = clean_rows(actions, valid_states)
        if dual_critic:
            all_cmds = clean_rows(all_cmds, valid_states)
        X = None if (dual_critic and specialize) else base_X
        X_stu = torch.cat((student_base, all_cmds), -1) if dual_critic else None
    target_critic = critic_target if critic_target is not None else critic
    txn = StatsTransaction(critic.buffers())
    stats_ok = valid.any()
    if critic.a_prev_norm is not None:
        stats_ok = stats_ok & critic.a_prev_norm.update(actions, valid_states)
    branches = use_student.unsqueeze(0).expand(HZ + 1, -1) if ALTERNATING else None
    if dual_critic:
        if X is not None:
            stats_ok = stats_ok & critic.norm.update(X, valid_states & ~branches)
        stats_ok = stats_ok & critic.update_student_norm(X_stu, valid_states if specialize else (valid_states & branches))
    else:
        norm_mask = valid_states & ~branches if ALTERNATING else valid_states
        stats_ok = stats_ok & critic.norm.update(X, norm_mask)
    with torch.no_grad():
        targets = (gae_targets_c if args.fused_adam else _gae_targets)(
            target_critic(X, branches, X_stu, actions), rews, dones, valid,
        )  # (H, B)
    Xf = None if X is None else X[:-1].reshape(-1, X.shape[-1])
    X_stuf = None if X_stu is None else X_stu[:-1].reshape(-1, X_stu.shape[-1])
    stats_ok = stats_ok & txn.finite() & clean_rows(targets, valid).isfinite().all()
    accepted = torch.zeros((), device=dev, dtype=torch.bool)
    Af = actions[:-1].flatten(0, 1) if actions is not None else None
    Yf = targets.reshape(-1)
    valid_flat = valid.flatten()
    branches_flat = branches[:-1].reshape(-1) if ALTERNATING else None
    n = Yf.shape[0]
    mb = n // args.critic_minibatches
    for _ in range(args.critic_epochs):
        perm = torch.randperm(n, device=dev)
        for i in range(args.critic_minibatches):
            idx = perm[i * mb : (i + 1) * mb]
            valid_batch = valid_flat[idx]
            mode_batch = branches_flat[idx] if ALTERNATING else None
            x_batch = Xf[idx] if Xf is not None else None
            x_stu_batch = X_stuf[idx] if X_stuf is not None else None
            v_loss = (critic_loss_c if args.fused_adam else _critic_loss)(
                x_batch, Yf[idx], valid_batch, mode_batch, x_stu_batch, Af[idx] if Af is not None else None,
            )
            opt_v.zero_grad(set_to_none=True)
            v_loss.backward()
            groups = [critic.student_net] if dual_critic else []
            if X is not None:
                groups.append(critic.net)
            grad_ok = torch.stack([nn.utils.clip_grad_norm_(g.parameters(), 1.) for g in groups]).isfinite().all()
            ok = stats_ok & valid_batch.any() & v_loss.isfinite() & grad_ok
            masked_step(opt_v, ok)
            accepted.logical_or_(ok)
    txn.commit(accepted)
    if critic_target is not None:
        polyak_update_critic(critic_target, critic, critic_target_tau_t, accepted)
    return (v_loss.detach(),)


# ------------------------------------------------------------------------------------------------
sim_cfg = make_sim(robot)
if args.carry_nconmax is not None:
    sim_cfg.nconmax = args.carry_nconmax


def batch_single_reset(perturb):
    """Keep compiled reset geometry on the dynamic batch >= 2 path without drawing extra noise."""
    def call(state, scene, shift, angles, joint_delta, table_meta=None):
        if len(scene) != 1:
            return perturb(state, scene, shift, angles, joint_delta, table_meta)
        def pair(x):
            return torch.cat((x, x), dim=0)

        if table_meta is not None:
            from blinkmimic.table_geom import TableSpec
            table_meta = TableSpec(*(pair(getattr(table_meta, k)) for k in table_meta.__annotations__))
        result = perturb(tuple(map(pair, state)), pair(scene), pair(shift), pair(angles), pair(joint_delta), table_meta)
        return tuple(value[:1] for value in result)
    return call


def student_curriculum_active():
    if not MODEL_B_ALTERNATING or gate.stage < 2:
        return False
    return not (getattr(args, "alternating_test", None) == "m3" and gate.stage == 2 and gate.rung == 0)


if args.compile_more:
    # the simulator wrapper calls these once per control step in eager mode otherwise (FK + rotations: thousands of kernels)
    mdp.reward, mdp.termination, mdp.obs = torch.compile(mdp.reward), torch.compile(mdp.termination), torch.compile(mdp.obs)
    motion.goal = torch.compile(motion.goal)
env = TrackingSim(sim_cfg, args.num_envs, robot, motion, mdp, dev, gamma=args.gamma, fail_reset=args.fail_reset,
                  bin_fix=args.bin_fix, reset_noise=not OBJECT_STATE or GEOMETRY_SUPERVISION,
                  carry_reset=GEOMETRY_SUPERVISION, compile_reset=args.compile_more,
                  student_curriculum=student_curriculum_active(), approach_start_boost=args.approach_start_boost,
                  loaded05_start_boost=args.loaded05_start_boost, reset_soft_bin_cap=args.reset_soft_bin_cap,
                  teacher_stage04_cap=args.teacher_stage04_cap, teacher_loaded05_floor=args.teacher_loaded05_floor,
                  contact_fail_reset_share=args.contact_fail_reset_share)
if not ALTERNATING and args.teacher_geom_scale > 0:
    wrist_geom_params = route_a.extract_wrist_geom_params(env.sim.mj_model, kin, prefix="robot/")
if MODEL_B_ALTERNATING and args.compile_more and env.carry_reset_noise is not None:
    env.carry_reset_noise.perturb = batch_single_reset(env.carry_reset_noise.perturb)
if TRI:
    camera = CarryCamera(env, compile_noise=args.compile_more, deduplicate_meshes=args.render_mesh_dedup == "on",
                         render_reset_subset=args.render_reset_subset == "on")
    paired_images = DIRECT and mirror is not None
    if paired_images:
        camera.prepare_mirror(mirror)
    depth_current = mirror_current = None
    measured_current = None
    depth_events = None
if WITH_COMMANDS:
    command_state = motion.commands.new_state(args.num_envs)
    depth_targets_current = None
    contact_current = torch.zeros((args.num_envs, 4), dtype=torch.bool, device=dev)
if ALTERNATING:
    env_use_student = torch.zeros(args.num_envs, dtype=torch.bool, device=dev)
if MODEL_B_ALTERNATING:
    env_teacher_domain = torch.ones_like(env_use_student)
    env_cmd_domain = torch.ones_like(env_use_student)
    env_depth_gate = torch.zeros(args.num_envs, 1, device=dev)
online_commands = None
if args.online_zero_cmd_prob or args.causal_ramp_aug_prob or args.online_vel_cmd_prob:
    online_commands = online_cmd.OnlineCommands(env, kin, args)
if OBJECT_STATE and TRI:
    import warp as wp
    from mujoco_warp._src.types import OverflowType

    data = env.sim.wp_data
    collision_counts = (wp.to_torch(data.ncollision), wp.to_torch(data.nacon))
    collision_sums = torch.zeros(4, device=dev)
    collision_peak = torch.zeros(2, dtype=torch.int32, device=dev)
    overflow_flags = wp.to_torch(data.overflow)
    collision_bits = int(OverflowType.BROADPHASE | OverflowType.NARROWPHASE | OverflowType.CCD)
if INIT_BINS is not None:  # --resume: the checkpoint's reset-sampler statistics (episodes already running keep their start)
    if "bin_contact_fail" in INIT_BINS:
        env.bin_contact_fail.copy_(INIT_BINS["bin_contact_fail"])
    env.bin_G.copy_(INIT_BINS["bin_G"]), env.bin_fail.copy_(INIT_BINS["bin_fail"]), env.bin_w_avg.copy_(INIT_BINS["bin_w_avg"])
deploy_sensors = None
if TRI and args.dr_profile != "base":
    deploy_sensors = DeploySensorBuffer(robot.dr, args.num_envs, pi.body_dim, dev,
                                        paired_depth=paired_images and args.replay_policy_depth)


sensor_fields = {}
if args.imagine_sensor_delay and deploy_sensors is not None:
    for key, tensor in deploy_sensors.export_state().items():
        dtype = torch.float16 if key in ("held_depth", "depth_ring") else tensor.dtype
        sensor_fields[key] = (tuple(tensor.shape[1:]), dtype)
if args.student_causal_heading:
    yaw_memory = torch.zeros(args.num_envs, 2, device=dev)
buffer = ReplayBuffer(args.buffer_steps, args.num_envs, dev, J, layout.dim,
                      mdp.obs_dim if pipe.stateful else None, pipe.state_dim if pipe.stateful else None,
                      object_state=OBJECT_STATE, tri_latent=TRI, tri_variant=args.tri_variant,
                      v4_depth_encoder=args.v4_depth_encoder,
                      mirror_depth=DIRECT and mirror is not None, with_commands=WITH_COMMANDS,
                      with_student=ALTERNATING, cmd_dim=args.cmd_dim, store_policy_depth=args.replay_policy_depth,
                      sensor_fields=sensor_fields, store_depth_age=args.replay_policy_depth, image_labels=args.aux_geom_at_img_time,
                      causal_heading=args.student_causal_heading, aligned_ramp=args.causal_ramp_supervise,
                      store_stop_state=args.online_zero_cmd_prob > 0, store_ramp_state=args.causal_ramp_aug_prob > 0,
                      store_vel_state=args.online_vel_cmd_prob > 0,
                      stratified_starts=MODEL_B_ALTERNATING and args.v4_stratified_starts)
if args.teacher_streak_scale:
    for key, dtype in (("acquired_0", torch.bool), ("both_0", torch.bool), ("streak_0", torch.long)):
        buffer.fields[key] = ((), dtype)
        buffer.data[key] = torch.zeros_like(buffer.data["cut"], dtype=dtype)
if env.force_enabled:
    buffer.fields["force_active"] = ((), torch.bool)
    buffer.data["force_active"] = torch.zeros_like(buffer.data["cut"])
if MODEL_B_ALTERNATING:
    buffer.fields["depth_gate"] = ((), torch.float32)
    buffer.data["depth_gate"] = torch.zeros_like(buffer.data["f"], dtype=torch.float32)
    buffer.fields["in_cmd_domain"] = ((), torch.bool)
    buffer.data["in_cmd_domain"] = torch.ones_like(buffer.data["in_teacher_domain"])
    buffer.use_device_ptr(device_size=True)
    mixed_rows_remaining = 0
    cmd_teacher_only = False
obs_hist = torch.zeros(args.num_envs, Hh, pi.body_dim if TRI else mdp.obs_dim, device=dev)
CG = {"calls": 0}  # --collect_graph: static tensors and the graph


@torch.no_grad()
def _collect_core():
    """One collection step up to the episode ends, on the static tensors of CG (the --collect_graph body)."""
    o = env.observe()
    fresh = env.ep_step == 0
    oh = CG["obs_hist"]
    oh_new = torch.where(fresh[:, None, None], o.unsqueeze(1).expand_as(oh), torch.cat((oh[:, 1:], o.unsqueeze(1)), 1))
    g = motion.goal(env.f, K)
    pi.obs_norm.update(o)
    pi.goal_norm.update(g)
    a = pi(oh_new, g)
    a = torch.clamp(a + args.action_noise * torch.randn_like(a), -20, 20)
    out = env.step_core(a)
    buffer.add_device(out)
    update_wm_normalizers(out)
    oh.copy_(oh_new)
    # the simulator wrapper rebinds these per step: copy them back into the static tensors the graph reads
    CG["f"].copy_(env.f), CG["ep_step"].copy_(env.ep_step), CG["a_prev"].copy_(env.a_prev)
    env.f, env.ep_step, env.a_prev = CG["f"], CG["ep_step"], CG["a_prev"]
    core = {"done": out["done"], "term": out["term"], "f": out["f"],
            "r_mean": (out["r"] / mdp.step_reward_limit(out["f"])).mean()}
    if args.reset_masked:  # the episode ends in the graph too (reset_masked writes f, ep_step, a_prev in place)
        out = env.step_tail_masked(out)
        n = out["n_done"]
        nan = torch.full((), float("nan"), device=dev)
        core.update(ep_len=torch.where(n > 0, out["ep_len_sum"] / n.clamp(min=1), nan),
                    ep_ret=torch.where(n > 0, out["ep_ret_norm_sum"] / n.clamp(min=1), nan),
                    term_sum=out["term"].float().sum(), done_sum=n)  # fmt: skip
    return core


@torch.no_grad()
def collect_graphed_step():
    import warp as wp
    from mjlab.sim.sim_data import TorchArray

    global obs_hist
    if CG["calls"] == 0:
        CG.update(obs_hist=obs_hist.clone(), f=env.f.clone(), ep_step=env.ep_step.clone(), a_prev=env.a_prev.clone())
        env.f, env.ep_step, env.a_prev = CG["f"], CG["ep_step"], CG["a_prev"]
    CG["calls"] += 1
    if CG["calls"] <= 3:  # warmup on the default stream (Warp's own stream orders with it implicitly)
        out = _collect_core()
    elif "graph" not in CG:
        torch.cuda.synchronize()
        t0 = time.time()
        CG["graph"] = torch.cuda.CUDAGraph()
        setitem, env.sim.use_cuda_graph = TorchArray.__setitem__, False  # as eprobe_sweep_graphed
        TorchArray.__setitem__ = lambda self, idx, value: self._tensor.__setitem__(idx, value)
        try:
            with torch.cuda.graph(CG["graph"], capture_error_mode="thread_local"):
                ws = wp.stream_from_torch(torch.cuda.current_stream())
                with wp.ScopedStream(ws, sync_enter=False, sync_exit=False):
                    wp.capture_begin(stream=ws, external=True)
                    try:
                        CG["out"] = _collect_core()
                    finally:
                        CG["wp_graph"] = wp.capture_end(stream=ws)  # keep: it holds the captured kernels' modules
        finally:
            TorchArray.__setitem__, env.sim.use_cuda_graph = setitem, True
        torch.cuda.synchronize()
        print(f"--collect_graph: captured one collection step in {time.time() - t0:.1f} s", flush=True)
        CG["graph"].replay()  # the capture itself does not run the step
        out = CG["out"]
    else:
        CG["graph"].replay()
        out = CG["out"]
    buffer.advance_host()
    obs_hist = CG["obs_hist"]
    return out


@torch.no_grad()
def collect_depth(ids=None, *, with_targets=False):
    if depth_events is not None:
        start = timestamp()
    if MODEL_B_COMMANDS:
        images = camera.images(ids, paired=True, with_targets=True, mirror_targets=True)
    else:
        images = camera.images(ids, paired=paired_images, with_targets=with_targets)
    if depth_events is not None:
        depth_events.append((start, timestamp()))
    return images


@torch.no_grad()
def collect_tri_step():
    global depth_current, mirror_current, measured_current, obs_hist
    global depth_targets_current, contact_current, truncate_students, mirror_visible_current
    global mixed_rows_remaining
    o = env.observe() if measured_current is None else measured_current
    if depth_current is None:
        initial_images = collect_depth(with_targets=WITH_COMMANDS)
        depth_current = initial_images[0]
        if paired_images:
            mirror_current = initial_images[2]
        if WITH_COMMANDS:
            depth_targets_current = initial_images[-1]
        if MODEL_B_COMMANDS:
            mirror_visible_current = initial_images[3]
    body = o[:, :pi.body_dim]
    fresh = (env.ep_step == 0)[:, None, None]
    policy_depth, policy_mirror_depth = depth_current, mirror_current
    if deploy_sensors is not None:
        body = deploy_sensors.body_step(body, fresh[:, 0, 0])
        if paired_images and args.replay_policy_depth:
            policy_depth, policy_mirror_depth = deploy_sensors.depth_step(
                depth_current, fresh[:, 0, 0], mirror_depth=mirror_current)
        else:
            policy_depth = deploy_sensors.depth_step(depth_current, fresh[:, 0, 0])
    obs_hist = torch.where(fresh, body[:, None], torch.cat((obs_hist[:, 1:], body[:, None]), 1))
    student_only = MODEL_B_ALTERNATING and gate.stage == 3
    mixed = ALTERNATING and (gate.stage >= (1.5 if MODEL_B_ALTERNATING else 2) or truncate_students)
    x = None if student_only else pi.privileged(o, motion.goal(env.f, K))
    if WITH_COMMANDS:
        cmd = motion.commands.sample_cmd(env.f, command_state, reset_mask=env.ep_step == 0)
        if ALTERNATING:
            env_use_student.copy_(torch.where(env.ep_step == 0, torch.rand(args.num_envs, device=dev) < p_collect,
                                              env_use_student))
        if MODEL_B_ALTERNATING:
            env_teacher_domain.logical_or_(fresh[:, 0, 0])
            env_cmd_domain.logical_or_(fresh[:, 0, 0])
            if online_commands is not None:
                cmd = online_commands.command(env, cmd, env_use_student, depth_targets_current, contact_current)
                online_commands.mask_domains(env_teacher_domain, env_cmd_domain)
            env_depth_gate.copy_(torch.where(fresh[:, 0], init_depth_gate(cmd), step_depth_gate(env_depth_gate, cmd)))
        paired_cmd = torch.cat((cmd, mirror_cmd(cmd)), dim=0)
        cmd_pairs = torch.cat((paired_cmd[:, :3], paired_cmd[:, 7:10]), -1) if args.cmd_dim == 10 else paired_cmd[:, :3]
        if ALTERNATING and not args.cmd_norm_include_online:
            pi.cmd_norm.update(cmd_pairs, (~env_use_student).repeat(2))
        else:
            pi.cmd_norm.update(cmd_pairs)
        if student_only:
            act = pi.command_encoded(obs_hist, pi.encode_depth(policy_depth), cmd, env_depth_gate)
        elif mixed:
            depth = pi.encode_depth(policy_depth)
            act = pi.act_dual(obs_hist, depth, x, cmd, env_use_student, env_depth_gate if MODEL_B_ALTERNATING else None,
                              depth_dropout=True)
        else:
            act = teacher(obs_hist, policy_depth, x)
    else:
        if not getattr(args, "freeze_teacher_backbones", False):
            pi.update_norms(body, policy_depth, x)
        act = pi(obs_hist, policy_depth, x, depth_dropout=True)
    act = act + effective_action_noise(it, gate, args) * torch.randn_like(act)
    if args.full_at_updates:
        count_commands(act, 0)
    pd_source = None
    if args.student_causal_heading or args.student_wrist_pd_scale:
        src = env.state()
        if args.student_causal_heading:
            yaw_memory.copy_(torch.where(fresh[:, 0], init_causal_yaw_u(src[1]),
                                         causal_safe_yaw_step(src[1], yaw_memory)[1]))
        if args.student_wrist_pd_scale:
            pd_source = (src[4].clone(), src[5].clone(), env.xi)
    if mixed:
        online_fields = online_commands.fields if online_commands is not None else {}
        def score(state, next_frame, action, previous):
            contacts = camera.contacts()
            if MODEL_B_ALTERNATING:
                reward, done, track_done, domain_exit, col_means = p2_real_score(
                    state, next_frame, action, previous, cmd, contacts, env_use_student, reward_blend, student_only,
                    causal_heading=causal_safe_yaw_step(state[1], yaw_memory)[0] if args.student_causal_heading else None,
                    pd_source=pd_source,
                    stop_active=online_fields.get("stop_active"), ramp_active=online_fields.get("ramp_active"),
                    vel_active=online_fields.get("vel_active"),
                )
                if col_means is not None:
                    collision_sums[:3].add_(col_means)
                    collision_sums[3].add_(1.)
                return reward, done, {"contacts": contacts, "track_term": track_done, "domain_exit": domain_exit}
            r_a, terms = mdp.reward(state, next_frame, action, previous, terms=True, kinematic_terms=True)
            term_a = mdp.termination(state, next_frame, terms=terms)
            blend = reward_blend if gate.stage == 3 and args.student_reward == "command" else None
            r_b, term_b = _student_score(state, next_frame, cmd, contacts.float(), terms, blend, soft=False)
            terms["contacts"] = contacts
            terms["track_term"] = term_a
            return torch.where(env_use_student, r_b, r_a), torch.where(env_use_student, term_b, term_a), terms

        truncate = env_use_student if truncate_students else None
        # Both finite-duration overrides can extend the reference tail until their last tick.
        budget = online_fields.get("stop_remaining")
        if "vel_active" in online_fields:
            budget = online_cmd.remaining_steps(online_fields, torch.zeros_like(env.f))
        out = env.step_core(act.clamp(-20, 20), score=score, force_truncate=truncate, stop_remaining=budget)
        out["contact"] = out["terms"].pop("contacts")
        out["track_term"] = out["terms"].pop("track_term")
        domain_exit = out["terms"].pop("domain_exit", out["track_term"])
        if not truncate_students and not MODEL_B_ALTERNATING:
            alternating_window[0].add_((env_use_student & out["term"]).sum())
            alternating_window[1].add_((env_use_student & out["done"]).sum())
        truncate_students = False
    else:
        if args.sugar_gait:
            out = env.step_core(act.clamp(-20, 20), score=_teacher_real_score)
            out["contact"] = out["terms"].pop("contacts")
        else:
            out = env.step_core(act.clamp(-20, 20))
            out["contact"] = camera.contacts()
        if ALTERNATING:
            out["track_term"] = out["term"]
            domain_exit = out["track_term"]
    if P2 and not WITH_COMMANDS:
        env.record_teacher_contact(out, *route_a.teacher_hold_mask(motion, out["f"]))
    if args.wm_joint_contact_modes:
        tri.record_stage("reset_share", out["f"], out["ep_step"] == 0)
        tri.record_stage("frame_share", out["f"], torch.ones_like(out["done"]))
    if ALTERNATING:
        out.update(is_student=env_use_student, cmd_state=command_state.replay_parameters())
    if MODEL_B_ALTERNATING:
        out.update(
            in_teacher_domain=~env_use_student | env_teacher_domain,
            in_cmd_domain=~env_use_student | env_cmd_domain,
            depth_gate=env_depth_gate[:, 0],
        )
        env_teacher_domain.copy_(teacher_domain_after_step(env_teacher_domain, env_use_student, out["track_term"]))
        env_cmd_domain.copy_(teacher_domain_after_step(env_cmd_domain, env_use_student, domain_exit))
    if OBJECT_STATE and TRI:
        if "self_col_h_cost" in out["terms"]:
            record_collision_costs(out["terms"])
        # Warp ORs substep overflow bits until reset. Inspect them before step_tail resets ended worlds.
        torch._assert_async(((overflow_flags & collision_bits) == 0).all(), "carry collision workspace overflow")
        torch.maximum(collision_peak, torch.cat(collision_counts), out=collision_peak)
    next_images = collect_depth(with_targets=buffer.with_depth_targets)
    depth1, clean1 = next_images[:2]
    if buffer.with_depth_targets:
        targets1 = next_images[-1]
        out.update(visible1=targets1.visible, foreground1=targets1.foreground,
                   ankle_height1=targets1.ankle_height, table_visible1=targets1.table_visible)
    if WITH_COMMANDS:
        out.update(cmd=cmd, body=body[:, :BODY], contact0=contact_current, visible=depth_targets_current.visible)
        depth_targets_current = targets1
        contact_current = out["contact"]
    if MODEL_B_COMMANDS:
        out["mirror_visible"] = mirror_visible_current
        mirror_visible_current = next_images[3]
    if args.replay_policy_depth:
        out["policy_depth"] = policy_depth
        out["policy_depth_age"] = (deploy_sensors.img_age if deploy_sensors is not None
                                   else torch.zeros_like(out["f"]))
        if args.aux_geom_at_img_time:
            labels = torch.cat((out["s"], cmd[:, 4:5], out["visible"][:, None], out["mirror_visible"][:, None]), -1)
            if deploy_sensors is not None:
                labels = deploy_sensors.image_labels(labels, fresh[:, 0, 0])
            out.update(s_img=labels[:, :-3], approach_img=labels[:, -3].bool(),
                       visible_img=labels[:, -2].bool(), mirror_visible_img=labels[:, -1].bool())
        if paired_images:
            out["policy_mirror_depth"] = policy_mirror_depth
    if paired_images:
        out.update(mirror_depth=mirror_current, mirror_depth1=next_images[2])
        mirror_current = next_images[2]
    if EXPANDED:
        # s1 is the terminal/pre-push state. Continuing worlds use exactly this noise draw on the next call.
        clean_next = mdp.obs(decode_state(out["s1"]), out["a"], out["xi"], out["f"] + 1)
        measured_current = mdp.add_noise(clean_next)
        if DIRECT:
            # P2 command history must use a single sensor timestamp for all 99 features.
            out["relative"] = (body if CAUSAL and WITH_COMMANDS else o)[:, BODY:BODY_WITH_ROOT]
            if not CAUSAL:
                out["relative1"] = measured_current[:, BODY:BODY_WITH_ROOT]
        else:
            out["measured1"] = measured_current[:, :99]
    out.update(measured=o[:, :99], depth=depth_current, depth1=depth1, clean1=clean1,
               eligible=out["f"] + HZ <= motion.clip_end[motion.clip_id[out["f"]]])
    if MODEL_B_ALTERNATING:
        if online_commands is not None:
            online_commands.record(out)
        if args.v4_stratified_starts:
            out["stage_id"] = motion.clip_stage[motion.clip_id[out["f"]]].to(torch.uint8)
            active_override = False
            for key in ("stop_active", "vel_active"):
                if key in buffer.online_fields:
                    active_override = active_override | out[key]
            out["is_transition"] = motion_transition_mask[out["f"]] | active_override
        if args.student_causal_heading:
            out["yaw_u"] = yaw_memory
        if sensor_fields:
            out.update(deploy_sensors.export_state())
        buffer.add_device(out)
        buffer.advance_host()
        mixed_rows_remaining = buffer.T if mixed else max(0, mixed_rows_remaining - 1)
    else:
        buffer.add(out)
    curriculum_mask = ~env_use_student if (ALTERNATING and gate.stage < 3) else None
    out = env.step_tail(out, return_reset_ids=True, curriculum_mask=curriculum_mask)
    depth_current = depth1
    ids = out["reset_ids"]
    if len(ids):
        camera.reset_extrinsics(ids)
        reset_images = collect_depth(ids, with_targets=WITH_COMMANDS)
        depth_current.index_copy_(0, ids, reset_images[0])
        if paired_images:
            mirror_current.index_copy_(0, ids, reset_images[2])
        if WITH_COMMANDS:
            reset_targets = reset_images[-1]
            depth_targets_current.visible.index_copy_(0, ids, reset_targets.visible)
            if online_commands is not None:
                depth_targets_current.table_visible.index_copy_(0, ids, reset_targets.table_visible)
                contact_current[ids] = False
        if MODEL_B_COMMANDS:
            mirror_visible_current.index_copy_(0, ids, reset_images[3])
    if EXPANDED and env.push_enabled:
        # Re-read post-kick states at fixed batch size, preserving other noise draws.
        refreshed = mdp.obs(env.state(), env.a_prev, env.xi, env.f)
        measured_current = torch.where(out["cut"][:, None], mdp.add_noise(refreshed), measured_current)
    elif EXPANDED and len(ids):
        fresh_obs = MDP.obs(mdp, env.state(ids), env.a_prev[ids], env.xi[ids], env.f[ids])
        measured_current = measured_current.index_copy(0, ids, mdp.add_noise(fresh_obs))
    return out


@torch.no_grad()
def collect(n_steps: int, stats: dict):
    global obs_hist, sim_steps
    if args.collect_graph:
        for _ in range(n_steps):
            core = collect_graphed_step()
            sim_steps += args.num_envs
            stats["r"].append(core["r_mean"].clone())
            if args.reset_masked:  # every step appends; steps without an ended episode carry NaN means (skipped in the log)
                for k_s, k_c in (("ep_len", "ep_len"), ("ep_ret", "ep_ret"), ("term", "term_sum"), ("done", "done_sum")):
                    stats[k_s].append(core[k_c].clone())
                continue
            out = env.step_tail({"done": core["done"], "term": core["term"], "f": core["f"]})
            if "ep_len" in out:
                stats["ep_len"].append(out["ep_len"].mean())
                stats["ep_ret"].append(out["ep_ret_norm"].mean())
                stats["term"].append(core["term"].float().sum())
                stats["done"].append(core["done"].float().sum())
        return
    for _ in range(n_steps):
        if TRI:
            out = collect_tri_step()
        else:
            o = env.observe()
            fresh = env.ep_step == 0
            obs_hist = torch.where(fresh[:, None, None], o.unsqueeze(1).expand_as(obs_hist), torch.cat((obs_hist[:, 1:], o.unsqueeze(1)), 1))
            g = motion.goal(env.f, K)
            pi.obs_norm.update(o)
            pi.goal_norm.update(g)
            a = pi(obs_hist, g)
            a = a + args.action_noise * torch.randn_like(a)
            if args.full_at_updates:
                count_commands(a, 0)
            a = torch.clamp(a, -20, 20)
            out = env.step(a)
            buffer.add(out)
        update_wm_normalizers(out)
        sim_steps += args.num_envs
        stats["r"].append((out["r"] / mdp.step_reward_limit(out["f"])).mean())
        if "ep_len" in out:
            stats["ep_len"].append(out["ep_len"].mean())
            stats["ep_ret"].append(out["ep_ret_norm"].mean())
            stats["term"].append(out["term"].float().sum())
            stats["done"].append(out["done"].float().sum())


def cmd_update(teacher_only=False):
    if ALTERNATING and not MODEL_B_ALTERNATING:
        pi.actor.requires_grad_(False)
    specialize = MODEL_B_ALTERNATING and gate.stage == 3
    zero_rung = getattr(args, "stage2_zero_decouple_rung", -1)
    zero_decouple = specialize or (MODEL_B_ALTERNATING and gate.stage == 2
                                   and zero_rung >= 0 and gate.rung >= zero_rung)
    unified = specialize and args.student_unified_cmd_opt
    result = tri.fit_cmd(buffer, opt_cmd, cmd_params, teacher_only=teacher_only, prepared=MODEL_B_ALTERNATING,
                         specialize=specialize, zero_decouple=zero_decouple, unified=unified_cmd if unified else None)
    if ALTERNATING and not MODEL_B_ALTERNATING:
        pi.actor.requires_grad_(gate.stage == 2)
    return result


def actor_graphs():
    rollout_fn = critic_warmup_rollout if MODEL_B_ALTERNATING and gate.stage == 1.5 else actor_update
    if not GRAPH:
        return rollout_fn, critic_update
    actor = Graphed(rollout_fn, lambda: full(),
                    borrow_outputs=True)
    return actor, Graphed(critic_update, lambda: actor.graph is not None)


if GRAPH:
    assert not args.reset_masked or args.collect_graph, "--reset_masked needs --collect_graph"
    if args.reset_masked:
        env.use_static_focus()
    assert not args.collect_graph or (args.graph_early and not env.push_enabled and not pipe.stateful), \
        "--collect_graph: needs --graph_early; no pushes, sensing state"
    if not MODEL_B_ALTERNATING:
        buffer.use_device_ptr(device_size=args.graph_early)
    # captured sampling has static bounds (buffer.size): capture once the buffer is full (--graph_early: device-side
    # bounds, capture at once)
    full = (lambda: True) if args.graph_early else (lambda: buffer.size == buffer.T)
    wm_update_g = Graphed(wm_update, full)
    if WITH_COMMANDS:
        cmd_update_g = Graphed(cmd_update, full)
else:
    wm_update_g = wm_update
    cmd_update_g = cmd_update
actor_update_g, critic_update_g = actor_graphs()


if ALTERNATING or PURE_P2_TEACHER:
    from blinkmimic.carry_gate import PROBE_COUNT_PREFIXES, CarryGateProbe, measure_gate_runs

if ALTERNATING:
    gate_probe = CarryGateProbe(robot, motion, mdp, dev, K, Hh,
                               chunk_envs=args.gate_chunk_envs if MODEL_B_ALTERNATING else 256,
                               dynamics_actions=_wm_actions)


def teacher_probe_due(iteration, full_iters, gate_state):
    return gate_state == "admitted" and (
        iteration in full_iters or (iteration >= 4000 and iteration % 500 == 0))


def teacher_probe_view(motion, mdp, commands):
    # Share FK/reference storage without enabling commands in training or reset probes.
    view = copy.copy(motion)
    view.commands = commands
    head = copy.copy(mdp)
    head.motion = view
    return view, head


def teacher_monitor_step(window, iteration, wm_loss, wm8, values, returns, terms, done):
    """Keep one row per collection on device, independent of log and probe cadence."""
    zero, one = window[0].new_zeros(()), window[0].new_ones(())

    def total(xs):
        return sum(xs[1:], xs[0]) if xs else zero

    row = (wm_loss, wm8, one, total(values), one * len(values),
           total(returns), one * len(returns), total(terms), total(done))
    torch.stack(row, out=window[(iteration - 1) % len(window)])


def teacher_monitor_metrics(window):
    wm_loss, wm8, n, value, nv, returns, nr, terms, done = window.double().sum(0).tolist()
    return dict(wm_loss=wm_loss / n, wm_err8=wm8 / n, v_loss=value / nv if nv else None,
                ep_ret_norm=returns / nr if nr else None, survival=1. - terms / done if done else None)


def teacher_improved(candidate, best, clip_count):
    if not clip_count or candidate["rollouts"] != clip_count or candidate.get("nonfinite_failed") != 0:
        return False
    for name in ("physical_success", "success"):
        if candidate.get(name) is None or not 0. <= candidate[name] <= 1.:
            return False
    if candidate.get("wm_err8") is None or not math.isfinite(candidate["wm_err8"]):
        return False

    def rank(row):
        return row["physical_success"], row["success"], -row["wm_err8"]

    return best is None or "physical_success" not in best or rank(candidate) > rank(best)


def probe_teacher(iteration, window, best):
    # The snapshot and the full checkpoint both use training_weights() without an intervening update.
    devices = [torch.cuda.current_device()] if torch.device(dev).type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(args.seed)
        if devices:
            torch.cuda.manual_seed(args.seed)
        view, head = teacher_probe_view(motion, mdp, teacher_commands)
        probe = CarryGateProbe(robot, view, head, dev, K, Hh, chunk_envs=256, use_graph=False)
        try:
            score = probe.run(training_weights(), "teacher", teacher_physical=True)
        finally:
            probe.close()
            gc.collect()
            torch.cuda.empty_cache()
    candidate = dict(iteration=iteration, success=score["success"], rollouts=score["rollouts"],
                     physical_success=score.get("physical_success"), nonfinite_failed=score.get("nonfinite_failed"),
                     seconds=score.get("seconds"), **teacher_monitor_metrics(window))
    improved = teacher_improved(candidate, best, len(motion.names))
    print(f"teacher full probe | {candidate} | best_teacher={'updated' if improved else 'kept'}", flush=True)
    return candidate if improved else best, improved


def p2_gate_scores(stage, *, full_student=False, fast_subset=False, stress=False):
    baseline = None
    a_steps = 150 if fast_subset else None
    baseline_key = "teacher_fast_success" if fast_subset else "teacher_success"
    teacher_success = getattr(gate, baseline_key)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.random.default_generator.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        live = training_weights()
        align = gate_probe.run(teacher, "teacher", student=pi, command_scale=command_scale, steps=50,
                               ema_actor=live if live is not pi else None,
                               fast_subset=fast_subset)
        comparison = stage == 2 or stress
        if comparison and teacher_success is None:
            baseline = gate_probe.run(teacher, "teacher", steps=a_steps, fast_subset=fast_subset)
            teacher_success = baseline["success"]
            setattr(gate, baseline_key, teacher_success)
        score_a = gate_probe.run(live, "live_a", steps=a_steps, fast_subset=fast_subset) if comparison else None
        score_b = gate_probe.run(live, "student", steps=None if full_student else 50,
                                 fast_subset=fast_subset, world=wm if comparison else None,
                                 horizon=HZ, normalize_xi=normalize_xi)
    result = {k: align[k] for k in ("latent_loss", "cosine", "action_rms", "action_rms_frozen", "action_rms_live", "action_rms_ema", "depth_cosine", "alignment_samples") if k in align}
    result.update(fast_subset=fast_subset, survival_50=score_b["survival_50"], b_survival_50=score_b["survival_50"],
                  b_rollouts_50=score_b["rollouts_50"], student_rollouts=score_b["rollouts"],
                  student_tracking_success=score_b["success"], physical_success=score_b.get("physical_success"),
                  physical_survival=score_b["physical_survival"])
    result.update({key: value for key, value in score_b.items() if key.startswith(PROBE_COUNT_PREFIXES)
                   or key.startswith("unified_") or key == "gate_scorer_version"
                   or key in ("safety_failed", "safety_survival", "nonfinite_failed", "physical_completed_legacy_strict")})
    if "gate_scorer_version" in result:
        result.update(legacy_physical_success_min=.85, unified_loaded05_p_min=gate.loaded05_full_p_min)
    if comparison:
        real, imagined = score_b["real_survival_b"], score_b["imag_survival_b"]
        result.update(a_success=score_a["success"], a_drop=teacher_success - score_a["success"],
                      teacher_success=teacher_success, a_rollouts=score_a["rollouts"], a_eval_steps=a_steps,
                      real_survival_b=real, imag_survival_b=imagined, paired_rollouts=score_b["paired_rollouts"],
                      real_vs_imag_gap=abs(real - imagined) if real is not None and imagined is not None else None)
    if stress:
        result.update(alignment_seconds=align["seconds"], a_seconds=score_a["seconds"], b_seconds=score_b["seconds"],
                      a_control_steps=score_a["control_steps"], b_control_steps=score_b["control_steps"],
                      baseline_seconds=baseline["seconds"] if baseline else None)
    elif torch.cuda.is_available() and (
        full_student or (torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > 2 * 2**30)
    ):
        gc.collect()
        torch.cuda.empty_cache()
    return result


def reset_p2_mode_worlds(mask):
    global depth_current, measured_current
    ids = mask.nonzero(as_tuple=True)[0]
    if not len(ids):
        return
    if buffer.size:
        buffer.data["cut"][(buffer.ptr - 1) % buffer.T, ids] = True
    env.reset(ids)
    camera.reset_extrinsics(ids)
    depth_current = measured_current = None
    contact_current[ids] = False


def p2_stage_transition(previous_stage, previous_rung, reason):
    global teacher, specialization_params, actor_update_g, critic_update_g, wm_update_g, cmd_update_g
    regression = reason == "regression"
    set_curr = getattr(env, "set_student_curriculum", None)
    if set_curr is not None:
        was_active = getattr(env, "student_curriculum", False)
        now_active = student_curriculum_active()
        set_curr(now_active)
        if now_active and not was_active and hasattr(motion, "clip_stage"):
            standup = motion.is_recovery_stage[motion.clip_id[env.f]]
            keep = torch.rand_like(env.f, dtype=torch.float32) < 0.30
            reset_p2_mode_worlds(standup & ~keep)
    cmd_rl = globals().get("opt_cmd_rl")
    bptt_crossed = (cmd_rl is not None and getattr(args, "stage2_cmd_bptt_lr", 0.) > 0
                    and previous_stage == 2 and gate.stage == 2
                    and (previous_rung >= 2) != (gate.rung >= 2))
    zero_rung = getattr(args, "stage2_zero_decouple_rung", -1)
    # Rung zero can activate on entry from Stage 1.5, whose command graph is already captured.
    zero_decouple_crossed = (globals().get("MODEL_B_ALTERNATING", False) and zero_rung >= 0 and gate.stage == 2
                             and (previous_stage == 2 and previous_rung >= zero_rung) != (gate.rung >= zero_rung))
    if (gate.stage == previous_stage and not (regression and gate.rung < previous_rung)
            and not bptt_crossed and not zero_decouple_crossed):
        return
    torch.cuda.synchronize()
    for update in (actor_update_g, critic_update_g, cmd_update_g if regression or zero_decouple_crossed else None):
        if isinstance(update, Graphed):
            update.close()
    gc.collect()
    torch.cuda.empty_cache()
    if gate.stage == 1:
        reset_p2_mode_worlds(env_use_student)
        env_use_student.zero_()
    if regression:
        if best_train_anchor is not None:
            restore_kwargs = dict(critic=critic, opt_v=opt_v)
            if globals().get("critic_target") is not None:
                restore_kwargs["critic_target"] = critic_target
            restore_train_anchor(best_train_anchor, pi, pi_avg, decoders, opt_pi, opt_cmd, cmd_rl,
                                 **restore_kwargs)
        else:
            # Old checkpoints may have only the accepted actor, or no accepted rung yet.
            weights = teacher.actor.state_dict() if best_actor is None else best_actor["weights"]
            pi.actor.load_state_dict(weights)
            opt_pi.zero_grad(set_to_none=True)
            for opt in ([opt_pi] if isinstance(opt_pi, torch.optim.Optimizer) else [opt_pi.muon, opt_pi.adam]):
                opt.state.clear()
            if cmd_rl is not None:
                cmd_rl.zero_grad(set_to_none=True)
                cmd_rl.state.clear()
            if pi_avg is not None:
                pi_avg.module.load_state_dict(pi.state_dict())
                pi_avg.n_averaged.zero_()
        if gate.stage == 2:
            gate.pi_warmup_step = 0
            gate.pi_warmup_total = min(50, gate.pi_warmup_iters)
    if regression or zero_decouple_crossed:
        cmd_update_g = Graphed(cmd_update, full) if GRAPH else cmd_update
    if gate.stage == 3:
        keep_stage3 = getattr(args, "stage3_dagger_weight", 0.) > 0
        for update in (wm_update_g, cmd_update_g):
            if isinstance(update, Graphed):
                update.close()
        gate_probe.close()
        reset_p2_mode_worlds(~env_use_student)
        if cmd_rl is not None:
            cmd_rl.zero_grad(set_to_none=True)
            if getattr(args, "student_unified_cmd_opt", False):
                # Keep the RL optimizer's schedule, but inherit the shared fit moments.
                for p in cmd_bptt_params:
                    state = opt_cmd.state.pop(p, None)
                    if state:
                        cmd_rl.state[p] = {k: v.to(device=p.device, copy=True) for k, v in state.items()}
            else:
                cmd_rl.state.clear()
        if not keep_stage3:
            retire_command_auxiliary()
            opt_cmd.state.clear()
            tri.teacher = teacher = None
        else:
            opt_cmd.zero_grad(set_to_none=True)
        specialization_params = add_specialization_params()
        for module in specialization_depth_modules:
            module.requires_grad_(args.stage3_unfreeze_depth)
        opt_wm.zero_grad(set_to_none=True)
        opt_v.zero_grad(set_to_none=True)
        opt_pi.zero_grad(set_to_none=True)
        for name in ("step_graph", "forward_graph", "reset_graph", "sense_graph"):
            setattr(env.sim, name, None)
        gc.collect()
        torch.cuda.empty_cache()
        env.sim.create_graph()
        wm_update_g = Graphed(wm_update, full) if GRAPH else wm_update
        cmd_update_g = (Graphed(cmd_update, full) if GRAPH else cmd_update) if keep_stage3 else cmd_update
    pi.actor.requires_grad_(gate.stage >= 2)
    critic.requires_grad_(gate.stage >= 1.5)
    wm.requires_grad_(gate.stage >= 1.5)
    actor_update_g, critic_update_g = actor_graphs()


def record_p2_pass(iteration, previous, stats):
    global best_deploy_policy, best_train_anchor, best_actor
    # Attribute the pass to the evaluated stage/rung, before specialization changes the optimizer layout.
    stage, rung = previous["stage"], previous["rung"]
    b_score = None
    track_val = (stats.get("unified_T_B")
                 if getattr(gate, "local_tracking_gate", False) and stats.get("unified_T_B") is not None
                 else stats.get("student_tracking_success"))
    if track_val is not None and stats.get("physical_success") is not None:
        b_score = float(track_val) + float(stats["physical_success"])
    # A legacy best_actor could come from a failed window. Only rank against an admitted anchor.
    if stage == 2 and best_train_anchor is not None:
        prev = best_train_anchor["meta"]
        if (prev["stage"] == 2 and rung <= prev["rung"] and b_score is not None
                and prev["b_score"] is not None and b_score < prev["b_score"]):
            return
    safety = stats.get("safety_survival")
    if "deploy_eval" in stats:
        safety = stats["deploy_eval"].get("metrics", {}).get("deploy", {}).get("safety_survival")
    meta = dict(iteration=iteration, stage=stage, rung=rung, a_success=stats["a_success"], b_score=b_score)
    weights = training_weights()
    deploy = capture_deploy_policy_snapshot(weights, pi_avg, safety_survival=safety, **meta)
    anchor_kwargs = dict(weight_source=deploy["weight_source"], critic=critic, opt_v=opt_v, **meta)
    if globals().get("critic_target") is not None:
        anchor_kwargs["critic_target"] = critic_target
    anchor = capture_train_anchor(pi, pi_avg, decoders, opt_pi, opt_cmd, opt_cmd_rl, **anchor_kwargs)
    actor = dict(success=stats["a_success"], b_score=b_score, iteration=iteration, rung=rung,
                 weights=cpu_snapshot(weights.actor.state_dict()))
    best_train_anchor, best_actor = anchor, actor
    # A recovery pass can refresh the training anchor below the best deployed rung.
    update_deploy = best_deploy_policy is None
    if best_deploy_policy is not None:
        best_rank = (best_deploy_policy["stage"], best_deploy_policy["rung"])
        best_b = best_deploy_policy["b_score"]
        update_deploy = (stage, rung) > best_rank or (
            (stage, rung) == best_rank and (b_score is None or best_b is None or b_score >= best_b))
    if update_deploy:
        best_deploy_policy = deploy
    print(f"accepted P2 snapshot it {iteration} | stage {stage} rung {rung} | weight_source={deploy['weight_source']} "
          f"| best_deploy_policy={'updated' if update_deploy else 'kept'}", flush=True)


def check_alternating_gate(iteration, *, shadow_migration=False, update_metrics=None):
    global truncate_students, actor_update_g, critic_update_g, specialization_params, cmd_update_g

    previous = gate.state_dict()
    stats = dict(update_metrics or {})
    if MODEL_B_ALTERNATING:
        stats.update(a_success=None, a_drop=None, b_survival_50=None, real_vs_imag_gap=None)
        elapsed = iteration - gate.entered
        rung_boundary = gate.stage == 2 and elapsed > 0 and elapsed % gate.rung_steps == 0
        fast_subset = gate.stage == 2 and not rung_boundary
        if gate.stage != 1.5:
            full_student = rung_boundary and gate.rung == len(RUNGS) - 1
            stats.update(p2_gate_scores(gate.stage, full_student=full_student, fast_subset=fast_subset))
        elif gate.deploy_gate:
            # On re-entry an earlier rollback may have restored a nonempty EMA.
            candidate = training_weights(entering_stage2=True)
            evaluation = evaluate_deploy_snapshot(args, gate, gate_probe, teacher, candidate, command_scale, wm,
                                                  teacher_wm_ref, layout, v_loss=stats.get("v_loss"))
            stats = finite_evidence(stats)
            stats["deploy_eval"] = write_deploy_evidence(args, iteration, teacher_wm_ref, evaluation)
    else:
        stats.update(legacy_gate_scores())
    reason = gate.observe(iteration, stats, shadow_migration=shadow_migration)
    if MODEL_B_ALTERNATING:
        if (reason in ("critic_warmup_passed", "deploy_warmup_passed")
                or (rung_boundary and reason in ("rung_passed", "specialization_passed", "rung3_dwell_passed")
                    and not stats.get("fast_subset") and stats["a_rollouts"] == len(motion.names))):
            record_p2_pass(iteration, previous, stats)
        p2_stage_transition(previous["stage"], previous["rung"], reason)
    elif gate.stage != previous["stage"]:
        pi.actor.requires_grad_(gate.stage >= 2)
        critic.requires_grad_(gate.stage >= 2)
        if gate.stage == 1:
            truncate_students = True
            pi.actor.load_state_dict(teacher.actor.state_dict())
            for optimizer in ([opt_pi] if isinstance(opt_pi, torch.optim.Optimizer) else [opt_pi.muon, opt_pi.adam]):
                optimizer.zero_grad(set_to_none=True)
                optimizer.state.clear()
            pi_avg.n_averaged.zero_()
        if gate.stage == 3:
            specialization_params = add_specialization_params()
            cmd_update_g = cmd_update
        actor_update_g, critic_update_g = actor_graphs()
    for tensor, value in zip((p_imag, p_collect, dagger_weight), gate.schedule):
        tensor.fill_(value)
    alternating_window.zero_()
    log_alternating_gate(iteration, previous, reason, stats, shadow_migration)
    return reason, stats


def log_alternating_gate(iteration, previous, reason, stats, shadow_migration=False):
    if gate.deploy_gate or reason == "stage3_safety_check":
        # Decide regression on the raw values first, then serialize NaN/Inf as JSON null.
        from blinkmimic.deploy_gate import finite_evidence
        stats = finite_evidence(stats)
    entry = dict(iteration=iteration, before=previous, after=gate.state_dict(), reason=reason, shadow_migration=shadow_migration,
                 metrics=stats, p_b_imag=gate.schedule[0], p_b_collect=gate.schedule[1],
                 dagger_weight=gate.stage3_dagger_at(iteration) if gate.model_b and gate.stage == 3 else gate.schedule[2])
    with open(os.path.join(args.log_dir, "alternating_gate.jsonl"), "a") as stream:
        stream.write(json.dumps(entry) + "\n")
    print(f"alternating it {iteration} | stage {gate.stage} rung {gate.rung} | {reason} | {stats}", flush=True)


def stage3_safety_due(gate, iteration, every, total_iters=None):
    elapsed = iteration - gate.entered
    return (gate.stage == 3 and every > 0 and elapsed > 0
            and (elapsed % every == 0 or iteration == total_iters))


def check_stage3_safety(iteration):
    """Score only the deployed policy. Keep the Stage 2 training anchor and the formal ledger untouched."""
    global best_deploy_policy
    weights = training_weights()
    devices = [torch.cuda.current_device()] if torch.device(dev).type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(args.seed)
        if devices:
            torch.cuda.manual_seed(args.seed)
        probe = CarryGateProbe(robot, motion, mdp, dev, K, Hh, chunk_envs=args.gate_chunk_envs,
                               use_graph=False, dynamics_actions=_wm_actions)
        try:
            stats = probe.run(weights, "student", steps=50, fast_subset=True)
            if hasattr(probe, "run_five_task_snapshot"):
                stats["five_tasks"] = probe.run_five_task_snapshot(weights)
        finally:
            probe.close()
            gc.collect()
            torch.cuda.empty_cache()

    survival = stats.get("survival_50")
    stats["survival_50_alarm"] = survival is None or not math.isfinite(survival) or survival < .85
    previous = best_deploy_policy if best_deploy_policy is not None and best_deploy_policy["stage"] == 3 else None
    best_score = previous["b_score"] if previous else None
    metadata = {}
    if "five_tasks" in stats:
        from blinkmimic.carry_gate import score_five_task_snapshot, score_v4_deploy_snapshot
        rank = score_five_task_snapshot(stats["five_tasks"], hard_nonfinite=stats["nonfinite_failed"])
        stats["five_task_score"] = rank
        version = stats["five_tasks"].get("gate_scorer_version", "unified_v1")
        per_stage = stats["five_tasks"].get("per_stage", {})
        stats["unified_per_stage"] = {
            name: {k: row[k] for k in ("n", "P", "T_A", "T_B", "Y") if k in row}
            for name, row in per_stage.items()
        }
        core_names = ("01_approach_lift", "02_carry_move", "03_lower_place", "04_locomotion", "empty05", "loaded05")
        core_rows = [per_stage[k] for k in core_names if k in per_stage]
        core_n = sum(r.get("n", 0) for r in core_rows)
        if core_n > 0:
            stats["unified_physical_success"] = sum(r.get("P", 0) for r in core_rows) / core_n
            stats["unified_T_B"] = sum(r.get("T_B", 0) for r in core_rows) / core_n
            stats["unified_Y"] = sum(r.get("Y", 0) for r in core_rows) / core_n
        deploy_rank = getattr(args, "v4_stage3_deploy_rank", False)
        selection_mode = "v4_deploy_composite" if deploy_rank else "five_task_worst_margin"
        ranked = (previous and previous.get("selection_mode") == selection_mode
                  and previous.get("gate_scorer_version", "unified_v1") == version)
        if deploy_rank:
            v4_rank = score_v4_deploy_snapshot(
                stats["five_tasks"], hard_nonfinite=stats["nonfinite_failed"], min_safety=.90, max_table_pen=.08,
                table_pen_rate=stats["five_tasks"].get("table_pen_rate"))
            stats["v4_deploy_score"] = v4_rank
            safety, score = v4_rank.get("safety"), v4_rank.get("composite_score")
            refresh = bool(v4_rank["safe"] and score is not None and math.isfinite(score)
                           and (not ranked or score > previous["composite_score"]))
            metadata = dict(selection_mode=selection_mode, gate_scorer_version=version, **v4_rank)
        else:
            safety, score = rank.get("safety"), rank["worst_margin"]
            refresh = rank["safe"] and (not ranked or (score, rank["mean_Y"]) > (
                previous["worst_margin"], previous["mean_Y"]))
            metadata = dict(selection_mode=selection_mode, gate_scorer_version=version, **rank)
    else:
        # Compatibility for older external probes which expose only run/run_loaded05_full.
        safety, score = stats.get("safety_survival"), survival
        refresh = (stats.get("nonfinite_failed") == 0 and safety is not None and math.isfinite(safety)
                   and safety >= .90 and not stats["survival_50_alarm"]
                   and (best_score is None or score >= best_score))
    if refresh:
        best_deploy_policy = capture_deploy_policy_snapshot(
            weights, pi_avg, iteration=iteration, stage=3, rung=gate.rung,
            a_success=None, b_score=score, safety_survival=safety)
        best_deploy_policy.update(metadata)
        stats["weight_source"] = best_deploy_policy["weight_source"]
        if metadata.get("selection_mode") == "v4_deploy_composite":
            print(f"Stage 3 it {iteration} | best_deploy_policy updated | mode={metadata['selection_mode']} "
                  f"score={score:.4f} safety={safety:.4f} tabP={metadata.get('table_pen_rate')}", flush=True)
    else:
        print(f"WARNING Stage 3 it {iteration} | safety or rank insufficient | keeping best_deploy_policy", flush=True)
    stats.update(fast_subset=True, best_deploy_updated=refresh, previous_stage3_score=best_score)
    # Independent full-length legacy diagnostic.
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(args.seed)
        if devices:
            torch.cuda.manual_seed(args.seed)
        stats["loaded05_full_299"] = probe.run_loaded05_full(weights)
    log_alternating_gate(iteration, gate.state_dict(), "stage3_safety_check", stats)
    return refresh


def legacy_gate_scores():
    stats = {}
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.random.default_generator.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        if gate.stage == 1:
            stats.update(gate_probe.run(teacher, "teacher", student=pi, command_scale=command_scale, steps=50))
            student_score = gate_probe.run(pi, "student", steps=50)
            stats.update(survival_50=student_score["survival_50"], student_rollouts=student_score["rollouts_50"])
            stats["physical_survival_50"] = student_score.get("physical_survival")
        else:
            if gate.teacher_success is None:
                gate.teacher_success = gate_probe.run(teacher, "teacher")["success"]
            current = gate_probe.run(training_weights(), "live_a")
            term, ended, survived, imagined = alternating_window.tolist()
            stats.update(term_b=term / ended if ended else None, term_b_count=int(term), real_b_ends=int(ended),
                         imag_survival_b=survived / imagined if imagined else None, imag_b_starts=int(imagined),
                         a_drop=gate.teacher_success - current["success"], a_success=current["success"],
                         teacher_success=gate.teacher_success, a_rollouts=current["rollouts"])
            if gate.rung == 3:
                student_score = gate_probe.run(training_weights(), "student")
                stats.update(physical_success=student_score.get("physical_success"),
                             physical_survival=student_score.get("physical_survival"),
                             student_tracking_success=student_score["success"], student_rollouts=student_score["rollouts"])
    return stats


EPROBE = args.eprobe_share > 0  # --eprobe_share; off: code path and random stream unchanged
EPROBE_VERSION = 2
if EPROBE:
    EP_TILE = torch.cat([torch.arange(int(motion.clip_start[c]), int(motion.clip_end[c]) - 1, args.eprobe_tile)
                         for c in range(len(motion.names))]).to(dev)  # fmt: skip
    P_EP = len(EP_TILE)
    if GEOMETRY_SUPERVISION:
        tile_stages = motion.clip_stage[motion.clip_id[EP_TILE]]
        rare = [EP_TILE[tile_stages == stage] for stage in (3, 4)]
        common = EP_TILE[tile_stages < 3]
        reserved = [min(16, len(tiles)) for tiles in rare]
        groups = [(common, min(len(common), 128 - sum(reserved))), *zip(rare, reserved)]
        probe_rng = torch.Generator(device=dev).manual_seed(args.seed)
        EP_GROUPS = [(group[torch.randperm(len(group), device=dev, generator=probe_rng)], count)
                     for group, count in groups if count]
        P_EP = sum(count for _, count in EP_GROUPS)
        EP_SLOT_WEIGHT = inverse_sweep_weights(EP_GROUPS)
    assert pi_avg is not None, "--eprobe_share sweeps the EMA policy: needs --pi_ema"
    assert not args.eprobe_async or args.eprobe_graph, "--eprobe_async needs --eprobe_graph"
    EP_PI = copy.deepcopy(pi_avg.module) if args.eprobe_async else pi_avg.module  # sweep policy (async: a snapshot)
    EP_SIDE, EP_ASYNC, ITER_NOW = (torch.cuda.Stream() if args.eprobe_async else None), {}, [0]
    penv = TrackingSim(make_sim(robot), P_EP, robot, motion, mdp, dev, eval_mode=True, randomize=False, reset_noise=False)
    if GEOMETRY_SUPERVISION:
        probe_camera = CarryCamera(penv, deduplicate_meshes=args.render_mesh_dedup == "on")
    EP_FAIL = torch.zeros(motion.num_bins, device=dev)  # decayed counts of first failures per bin
    # bin b -> the next bin of the same clip (or itself at the clip end): walking it --eprobe_win times spreads a failure
    # weight back over the window before it
    _nxt = torch.arange(motion.num_bins, device=dev) + 1
    EP_NEXT = torch.where((_nxt < motion.num_bins) & (motion.bin_clip[_nxt.clamp(max=motion.num_bins - 1)] == motion.bin_clip), _nxt, _nxt - 1)
    print(f"--eprobe: {P_EP} probe worlds (tiles of {args.eprobe_tile} frames)", flush=True)


@torch.no_grad()
def eprobe_sweep_eager(n_steps, stop, fcap):
    hist = None
    fail_f = torch.full((P_EP,), -1, dtype=torch.long, device=dev)
    for _ in range(n_steps):
        o = penv.observe()
        body = o[:, :EP_PI.body_dim] if GEOMETRY_SUPERVISION else o
        hist = body.unsqueeze(1).repeat(1, Hh, 1) if hist is None else torch.cat((hist[:, 1:], body.unsqueeze(1)), 1)
        goal = motion.goal(penv.f, K)
        if GEOMETRY_SUPERVISION:
            a = EP_PI(hist, probe_camera.images()[0], EP_PI.privileged(o, goal))
        else:
            a = EP_PI(hist, goal)
        alive = ~penv.done_eval.clone()
        f_now = penv.f.clone()
        finite = torch.isfinite(a).all(-1)
        out = penv.step(torch.where(finite[:, None], a.clamp(-20, 20), 0.) if GEOMETRY_SUPERVISION else a)
        fail_f = torch.where(alive & (out["term"] | ~finite), f_now, fail_f)
        penv.done_eval |= penv.f >= stop
        if GEOMETRY_SUPERVISION:
            penv.done_eval |= ~finite
        penv.f = torch.minimum(penv.f, fcap)
        if bool(penv.done_eval.all()):
            break
    return fail_f


EPG = {}  # --eprobe_graph: static tensors and the graph


def _eprobe_step():
    o = penv.observe()
    h = torch.cat((EPG["hist"][:, 1:], o.unsqueeze(1)), 1)
    a = EP_PI(h, motion.goal(penv.f, K))
    alive = ~penv.done_eval.clone()
    f_now = penv.f.clone()
    out = penv.step(a)
    ff = torch.where(alive & (out["term"] | ~torch.isfinite(a).all(-1)), f_now, EPG["fail_f"])  # non-finite world: failed
    penv.done_eval |= penv.f >= EPG["stop"]
    f1 = torch.minimum(penv.f, EPG["fcap"])
    # the simulator wrapper rebinds these per step: copy them back into the static tensors the graph reads
    EPG["hist"].copy_(h), EPG["fail_f"].copy_(ff), EPG["f"].copy_(f1)
    EPG["ep_step"].copy_(penv.ep_step), EPG["a_prev"].copy_(penv.a_prev)
    penv.f, penv.ep_step, penv.a_prev = EPG["f"], EPG["ep_step"], EPG["a_prev"]


@torch.no_grad()
def eprobe_sweep_graphed(n_steps, stop, fcap):
    for _ in range(eprobe_graph_setup(n_steps, stop, fcap)):
        EPG["graph"].replay()
    return EPG["fail_f"].clone()


@torch.no_grad()
def eprobe_graph_setup(n_steps, stop, fcap):
    """eprobe_sweep_eager as replays of one captured step. The first history (H copies of o_0) is set eagerly; the
    first step shifts in o_0 again (the state has not moved), so the histories match the eager loop."""
    import warp as wp
    from mjlab.sim.sim_data import TorchArray

    if not EPG:
        EPG.update(hist=torch.zeros(P_EP, Hh, mdp.obs_dim, device=dev), fail_f=torch.zeros(P_EP, dtype=torch.long, device=dev),
                   stop=torch.zeros(P_EP, dtype=torch.long, device=dev), fcap=torch.zeros(P_EP, dtype=torch.long, device=dev),
                   f=penv.f.clone(), ep_step=penv.ep_step.clone(),
                   a_prev=penv.a_prev.clone())  # fmt: skip
    EPG["stop"].copy_(stop), EPG["fcap"].copy_(fcap), EPG["fail_f"].fill_(-1)
    EPG["f"].copy_(penv.f), EPG["ep_step"].copy_(penv.ep_step), EPG["a_prev"].copy_(penv.a_prev)
    penv.f, penv.ep_step, penv.a_prev = EPG["f"], EPG["ep_step"], EPG["a_prev"]
    EPG["hist"].copy_(penv.observe().unsqueeze(1).expand(-1, Hh, -1))
    penv._obs = None
    if "graph" not in EPG:
        for _ in range(3):  # warmup on the default stream (Warp's own stream orders with it implicitly)
            _eprobe_step()
        n_steps -= 3  # the warmup steps are sweep steps; the capture below records its step without running it
        torch.cuda.synchronize()
        t0 = time.time()
        EPG["graph"] = torch.cuda.CUDAGraph()
        # mjlab writes simulator arrays on Warp's stream and launches Warp's own step graph, neither of which may enter a
        # torch capture: write on the capture stream, launch the step's kernels (Warp's capture_while solver loop becomes a
        # conditional node of this graph)
        setitem, penv.sim.use_cuda_graph = TorchArray.__setitem__, False
        TorchArray.__setitem__ = lambda self, idx, value: self._tensor.__setitem__(idx, value)
        try:
            # own capture stream: cuBLAS workspaces are keyed by stream, and graphs captured on torch's shared default capture
            # stream would share one workspace with the training graphs that this graph runs concurrently with (--eprobe_async)
            with torch.cuda.graph(EPG["graph"], stream=torch.cuda.Stream(), capture_error_mode="thread_local"):
                ws = wp.stream_from_torch(torch.cuda.current_stream())
                with wp.ScopedStream(ws, sync_enter=False, sync_exit=False):
                    wp.capture_begin(stream=ws, external=True)
                    try:
                        _eprobe_step()
                    finally:
                        EPG["wp_graph"] = wp.capture_end(stream=ws)  # keep: it holds the captured kernels' modules
        finally:
            TorchArray.__setitem__, penv.sim.use_cuda_graph = setitem, True
        torch.cuda.synchronize()
        print(f"--eprobe_graph: captured one sweep step in {time.time() - t0:.1f} s", flush=True)
    return n_steps  # steps left to replay


@torch.no_grad()
def eprobe_burst(it):
    """Evaluate EMA rollouts on the selected tiles and spread first failures over the preceding bins."""
    if int(pi_avg.n_averaged) == 0:
        print(f"--eprobe it {it}: skipped (policy EMA has no updates)", flush=True)
        return
    m, P = motion, P_EP
    t0 = time.time()
    tiles = EP_TILE
    if GEOMETRY_SUPERVISION:
        sweep = (it - args.eprobe_start) // args.eprobe_every
        tiles = torch.cat([group[(torch.arange(count, device=dev) + sweep * count) % len(group)]
                           for group, count in EP_GROUPS])
    cid = m.clip_id[tiles]
    lead = int(torch.randint(args.eprobe_lead_min, args.eprobe_lead_max + 1, (1,)))
    f0 = torch.maximum(tiles - lead, m.clip_start[cid])
    # a probe is done at its tile end or at the clip's last frame (the full evaluation also checks the last transition);
    # finished probes keep stepping with the frame capped so that f + 1 stays in the clip
    stop = torch.minimum(tiles + args.eprobe_tile, m.clip_end[cid])
    fcap = torch.minimum(stop, m.clip_end[cid] - 1)
    ids = torch.arange(P, device=dev)
    penv.done_eval[:] = False
    penv.failed_eval[:] = False
    penv.reset(ids, f0)
    if args.eprobe_async:
        avg = list(pi_avg.module.parameters()) + list(pi_avg.module.buffers())
        torch._foreach_copy_(list(EP_PI.parameters()) + list(EP_PI.buffers()), avg)
        EP_ASYNC.update(it=it, lead=lead, t0=t0, left=eprobe_graph_setup(lead + args.eprobe_tile, stop, fcap), first=True)
        return
    if args.eprobe_graph:
        fail_f = eprobe_sweep_graphed(lead + args.eprobe_tile, stop, fcap)
    else:
        fail_f = eprobe_sweep_eager(lead + args.eprobe_tile, stop, fcap)
    eprobe_finish(it, lead, t0, fail_f)


@torch.no_grad()
def eprobe_async_tick(launch):
    """--eprobe_async, per iteration: launch=False: if the running sweep's last steps were launched in an earlier iteration,
    wait for them and apply its failures; launch=True: launch the next steps of the running sweep on the side stream."""
    if not EP_ASYNC:
        return
    if not launch:
        if EP_ASYNC["left"] == 0:
            torch.cuda.current_stream().wait_event(EP_ASYNC["done"])
            eprobe_finish(EP_ASYNC["it"], EP_ASYNC["lead"], EP_ASYNC["t0"], EPG["fail_f"].clone())
            EP_ASYNC.clear()
        return
    if EP_ASYNC["left"] == 0:
        return
    if EP_ASYNC.pop("first", False):
        EP_SIDE.wait_stream(torch.cuda.current_stream())  # the reset, static inputs and policy snapshot
    k = min(args.eprobe_async, EP_ASYNC["left"])
    with torch.cuda.stream(EP_SIDE):
        for _ in range(k):
            EPG["graph"].replay()
    EP_ASYNC["left"] -= k
    if EP_ASYNC["left"] == 0:
        EP_ASYNC["done"] = torch.cuda.Event()
        EP_ASYNC["done"].record(EP_SIDE)


def eprobe_finish(it, lead, t0, fail_f):
    m, P = motion, P_EP
    EP_FAIL.mul_(args.eprobe_decay)
    hit = fail_f >= 0
    fb = m.frame_bin[fail_f[hit]]
    weights = EP_SLOT_WEIGHT[hit] if GEOMETRY_SUPERVISION else torch.ones_like(fb, dtype=EP_FAIL.dtype)
    EP_FAIL.index_add_(0, fb, weights)
    if EP_FAIL.sum() > 0:
        w, q = EP_FAIL.clone(), EP_FAIL.clone()
        for _ in range(args.eprobe_win):  # q[b] = sum of w over b .. b + win (same clip): the window before each failure
            w = w[EP_NEXT] * (EP_NEXT != torch.arange(m.num_bins, device=dev)).float()
            q += w
        focus = q / q.sum()
        if GEOMETRY_SUPERVISION:
            focus = cap_stage_focus(focus, env.bin_stage, env.stage_counts)
        env.set_focus(focus, args.eprobe_share)
    nf = int((fail_f >= 0).sum())
    fl = sorted({(m.names[int(m.clip_id[f])].replace("_subject", "_s"), int(f - m.clip_start[m.clip_id[f]])) for f in fail_f[fail_f >= 0].tolist()})
    lag = f" | applied at it {ITER_NOW[0]}" if args.eprobe_async else ""
    print(f"--eprobe it {it}: lead {lead} | {nf}/{P} failures {fl[:8]} | {time.time() - t0:.1f} s{lag}", flush=True)


def warmup_causal_critic(steps):
    if steps <= 0:
        return
    for group in opt_v.param_groups:
        if torch.is_tensor(group["lr"]):
            group["lr"].fill_(3e-4)
        else:
            group["lr"] = 3e-4
    reward_blend.fill_(gate.reward_blend(start_it + 1, args.student_reward == "command"))
    if gate.stage == 1:
        # Stage 1 normally has no student rollouts. Use the Stage 1.5 warmup mixture temporarily.
        p_imag.fill_(RUNGS[0][0])
    for step in range(steps):
        if args.v4_stratified_starts:
            buffer.prepare_start_sampling(Hh)
        _, rollout = critic_warmup_rollout()
        (loss,) = critic_update(*rollout)
        if step == 0:
            first_loss = loss.clone()
    sync_critic_target()
    if gate.stage == 1:
        p_imag.fill_(gate.schedule[0])
        critic.requires_grad_(False)
    print(f"causal Critic warmup ({steps} iterations) v_loss start={first_loss:.6g} end={loss:.6g}", flush=True)


stats = {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": []}
if ALTERNATING and args.resume and migrate_alternating and not upgrade_shadow and start_it < args.iterations:
    check_alternating_gate(start_it, shadow_migration=True)
it = start_it  # Collection also uses the Stage 3 noise schedule during replay refill.
collect(args.warmup_steps, stats)  # the replay buffer is not checkpointed, so a resumed run refills it too
if ALTERNATING and gate.stage >= 2:
    # Rebuilding replay is outside the resumed controller's measurement window.
    if RESUME_ALTERNATING_WINDOW is not None:
        alternating_window.copy_(RESUME_ALTERNATING_WINDOW)
    else:
        alternating_window.zero_()
if WITH_COMMANDS and (not args.resume or upgrade_shadow):
    count = tri.calibrate_command_scale(buffer)
    print(f"shadow command scale calibrated on {count} natural transitions, min {command_scale.min().item():.4f}, "
          f"mean {command_scale.mean().item():.4f}", flush=True)
if need_v4_critic_warmup > 0:
    warmup_causal_critic(need_v4_critic_warmup)
log_path = os.path.join(args.log_dir, "train_log.csv")
if MODEL_B_ALTERNATING and os.path.exists(log_path) and os.path.getsize(log_path):
    # Older rows have no domain measurement. Preserve their values and column order.
    with open(log_path) as previous:
        if "wm_err8_in_domain" not in previous.readline().strip().split(","):
            previous.seek(0)
            with open(log_path + ".tmp", "w") as upgraded:
                upgraded.write(previous.readline().rstrip("\n") + ",wm_err8_in_domain\n")
                for line in previous:
                    upgraded.write(line.rstrip("\n") + ",\n")
            os.replace(log_path + ".tmp", log_path)
log_f = open(log_path, "a")
if log_f.tell() == 0:
    log_f.write("iteration,wall_h,sim_steps,wm_loss,wm_err8,pi_loss,v_loss,imag_rew,pi_gradnorm,imag_survival,sim_rew,ep_len,ep_ret_norm,term_frac,it_per_s,lr"
                ",pi_lr,pi_mult,nonfinite" + (",wm_err8_in_domain" if MODEL_B_ALTERNATING else "") + "\n")
    log_f.flush()
LOG_EXTRA = "pi_lr" in open(log_path).readline()  # lr = base LR; pi_lr = policy LR (x pi_mult)
if TRI:
    tri_log = open(os.path.join(args.log_dir, "tri_metrics.csv"), "a", buffering=1)
    if tri_log.tell() == 0:
        latent_columns = "body_latent_mse_scaled,depth_latent_mse_scaled,priv_latent_mse_scaled," if EXPANDED else ""
        if CAUSAL:
            latent_columns = "depth_latent_mse_scaled,"
        elif DIRECT:
            latent_columns = "depth_latent_mse_scaled,priv_latent_mse_scaled,"
        contact_column = "contact_ce16" if args.wm_joint_contact_modes else "contact_bce"
        tri_log.write("iteration," + ("" if DIRECT else "body_l1,") + f"priv_loss,depth_l1,latent_mse_scaled,{contact_column},fail_bce," + latent_columns +
                      "collect_ms,render_and_noise_ms,wm_updates_ms,actor_ms,critic_ms,peak_allocated_gib,peak_reserved_gib\n")
if GEOMETRY_SUPERVISION:
    depth_log = open(os.path.join(args.log_dir, "depth_geometry.csv"), "a", buffering=1)
    if depth_log.tell() == 0:
        fields = (*DEPTH_GEOMETRY_METRICS, *(f"{field}_count" for field in DEPTH_GEOMETRY_METRICS),
                  "weighted_depth_l1", "encoder_lr")
        depth_log.write(",".join(("iteration", *fields)) + "\n")
if WITH_COMMANDS:
    fields = (*COMMAND_METRICS, "depth_cosine", *DEPTH_GEOMETRY_METRICS,
              *(f"{field}_count" for field in DEPTH_GEOMETRY_METRICS), "weighted_depth_l1", "cmd_updates_ms")
    header = ",".join(("iteration", *fields)) + "\n"
    path = os.path.join(args.log_dir, "shadow_metrics.csv")
    if os.path.exists(path):
        with open(path) as previous:
            if previous.readline() not in ("", header):
                path = os.path.join(args.log_dir, f"shadow_metrics_v{SHADOW_VERSION}.csv")
    shadow_log = open(path, "a", buffering=1)
    if shadow_log.tell() == 0:
        shadow_log.write(header)
if ALTERNATING:
    alternating_log = open(os.path.join(args.log_dir, "alternating_metrics.csv"), "a", buffering=1)
    if alternating_log.tell() == 0:
        header = "iteration,stage,rung,actor_rl_loss,dagger_loss,dagger_weight,cmd_lr"
        if MODEL_B_ALTERNATING:
            header += ",anchor_loss,anchor_weight,stage1_5_step,pi_warmup_step,wm_lr,critic_lr"
        alternating_log.write(header + "\n")
# --ckpt_light: one background writer; a failed write is re-raised in the training loop (or at the end), at most 2 queued
CKPT_POOL, CKPT_PENDING = (ThreadPoolExecutor(max_workers=1) if args.ckpt_light else None), []


def ckpt_wait(drain=False):
    while CKPT_PENDING and (drain or CKPT_PENDING[0].done() or len(CKPT_PENDING) > 2):
        CKPT_PENDING.pop(0).result()


def _save_atomic(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def _link_checkpoint(last, path):
    """Publish an immutable full snapshot even when last.pt is replaced later."""
    tmp = path + f".{os.getpid()}.tmp"
    try:
        os.link(last, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.lexists(tmp):
            os.unlink(tmp)


def run_teacher_gate():
    # Instantiate the original independent or joint head, without perturbing training RNG.
    with torch.random.fork_rng(devices=[]):
        ref = WorldModel(J, layout.dim, use_prev_action=robot.has_action_delay, hidden=widths(args.wm_hidden),
                         structured=args.wm_structured, dt=CONTROL_DT, object_state=True,
                         **tri_world_kwargs(args.tri_variant, kin, wm_weights=ref_wm_sd))
    ref.load_state_dict(ref_wm_sd)
    ref.to(dev).eval()
    cohort = route_a.replay_cohort(buffer, motion, layout, args.motion_dir)
    if (wm.use_table_meta or ref.use_table_meta) and hasattr(motion, "table_meta"):
        cohort["table_meta"] = pack_table_meta(motion.table_meta[cohort["clip"]])
    report = route_a.evaluate_teacher_warmup_gate(
        wm, ref, cohort, ref_scales, candidate_lag_mode=args.wm_lag_mode, ref_lag_mode=ref_wm_lag_mode,
        cfg=route_a.WarmupGateConfig(min_positives=args.teacher_warmup_gate_min_pos))
    actor_state = opt_pi.state_dict()
    actor_updates = (any(v["state"] for v in actor_state.values()) if args.pi_opt == "muon"
                     else bool(actor_state["state"]))
    ema_count = int(pi_avg.n_averaged) if pi_avg is not None else 0
    if actor_updates or ema_count:
        raise RuntimeError("teacher actor or EMA updated during WM warmup")
    report.update(iteration=it + 1, actor_updates=0, ema_count=ema_count)
    path = os.path.join(args.log_dir, "warmup_gate.json")
    with open(path + ".tmp", "w") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
    os.replace(path + ".tmp", path)
    print(f"Teacher gate {report['status']} at {it + 1}: {report['reasons']}", flush=True)
    return report


def iteration_rate(end, start, elapsed):
    return (end - start) / max(elapsed, 1e-9)


def shadow_depth_values(tri, teacher, wm_updates, model_b_alternating):
    cosine = tri.depth_cosine.item() if teacher is not None else ""
    geometry = (tri.depth_metrics.tolist() if wm_updates and not model_b_alternating
                else [""] * tri.depth_metrics.numel())
    return cosine, geometry


t_start = time.time() - wall_offset
next_ckpt_s = wall_offset + args.ckpt_minutes * 60
t_log = time.time()
last_log_it = start_it
step_acc = RESUME_CTRL.get("step_acc", 0.) if RESUME_CTRL else 0.
actor_metrics = ("pi", "ir", "gn", "surv", "actor_rl_loss", "dagger_loss") if ALTERNATING else ("pi", "ir", "gn", "surv")
if MODEL_B_ALTERNATING:
    actor_metrics += ("anchor_loss",)
agg = {key: [] for key in ("wm", "wm8", "v", *actor_metrics)}
# first iteration with a policy update (after --wm_only_iters); a resumed run is past it
POLICY_START = (args.wm_only_iters if WARMUP_GATE_STATE == "admitted"
                and (start_it > 0 or args.wm_only_iters == 0) else None)
DECAY_AT = [None]  # --lr_decay_ret: iteration of the trigger
if RESUME_CTRL is not None:
    DECAY_AT[0] = RESUME_CTRL["decay_at"]
    matching_probe = not GEOMETRY_SUPERVISION or RESUME_CTRL.get("eprobe_version") == EPROBE_VERSION
    if EPROBE and matching_probe and RESUME_CTRL.get("ep_fail") is not None:
        EP_FAIL.copy_(RESUME_CTRL["ep_fail"].to(dev))
    restore_focus = matching_probe and RESUME_CTRL.get("focus_q") is not None and (EPROBE or not GEOMETRY_SUPERVISION)
    if restore_focus:
        focus_share = args.eprobe_share if GEOMETRY_SUPERVISION else RESUME_CTRL["focus_share"]
        env.set_focus(RESUME_CTRL["focus_q"].to(dev), focus_share)
    print(f"--resume: LR trigger at {DECAY_AT[0]}, focus {'set' if restore_focus else 'none'}", flush=True)


def timestamp():
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


if PURE_P2_TEACHER:
    best_teacher = (RESUME_CTRL or {}).get("best_teacher")
    teacher_window = torch.zeros(500, 9, device=dev)
    if (RESUME_CTRL or {}).get("teacher_window") is not None:
        teacher_window.copy_(RESUME_CTRL["teacher_window"])

milestones = sorted(set(args.full_at_updates))
successful = start_it - int(NONFINITE) if milestones else 0
pending_updates = [u for u in milestones if u > successful]
next_attempt = pending_updates[0] + (start_it - successful) if pending_updates else None
iterations = itertools.count(start_it) if pending_updates else training_iterations(start_it, args)
if args.throughput_every > 0:
    rate_log = open(os.path.join(args.log_dir, "throughput.csv"), "w", buffering=1)
    rate_log.write("iteration,sim_steps,monotonic_s,nonfinite\n")
experiment = None
m3_train_start = None
m3_train_iter = None
m3_ckpt_pause_s = 0.
for it in iterations:
    lr = lr_at(it)
    fit_commands = WITH_COMMANDS and (not ALTERNATING or gate.stage < 3 or keep_stage3_teacher)
    if ALTERNATING:
        reward_blend.fill_(gate.reward_blend(it + 1, args.student_reward == "command"))
        if MODEL_B_ALTERNATING and gate.stage == 3 and gate.stage3_dagger_end is not None:
            dagger_weight.fill_(gate.stage3_dagger_at(it + 1))
    if MODEL_B_ALTERNATING:
        pi_lr, wm_lr = gate.learning_rates(it, joint_decay_end, args.pi_lr)
        wm8_enabled.fill_(gate.collect_wm8 or gate.stage == 3)
        actor_lr_scale.fill_(pi_lr / args.pi_lr)
        cmd_lr = pi_lr if gate.stage == 3 else 1e-4
        cmd_bptt_warmup = min(1., gate.pi_warmup_step / max(1, gate.pi_warmup_total - 1)) if gate.stage == 2 else 0.
        cmd_rl_lr = (gate.stage3_cmd_bptt_lr(it, pi_lr) if gate.stage == 3 else
                     args.stage2_cmd_bptt_lr * cmd_bptt_warmup if gate.stage == 2 and gate.rung >= 2 else 0.)
        if gate.stage == 1:
            cmd_lr = cosine_lr(args.cmd_lr, args.cmd_lr_min / args.cmd_lr,
                               max(1, command_decay_end - 1), gate.stage1_step)
    elif MODEL_B_SHADOW:
        cmd_lr = cosine_lr(args.cmd_lr, args.cmd_lr_min / args.cmd_lr, max(1, command_decay_end - 1), it)
    elif fit_commands:
        cmd_lr = command_lr(args.lr, it + 1, command_decay_end if ALTERNATING else args.iterations,
                            joint=ALTERNATING and gate.stage == 2)
    pi_mult = args.pi_lr_mult  # --lr_decay_ret: ramps to 1 after the trigger
    if DECAY_AT[0] is not None:
        pi_mult = args.pi_lr_mult + (1.0 - args.pi_lr_mult) * min(1.0, (it - DECAY_AT[0]) / max(args.lr_decay_len, 1))
    for o in optimizers:
        update_lr = lr * (pi_mult if o is opt_pi else 1.0)
        if MODEL_B_ALTERNATING:
            if o is opt_pi:
                update_lr = pi_lr
            elif o is opt_wm:
                update_lr = wm_lr
            elif o is opt_v:
                update_lr = gate.stage3_critic_lr(it, 3e-4)
            elif o is opt_cmd:
                update_lr = cmd_lr
            elif o is opt_cmd_rl:
                update_lr = cmd_rl_lr
        elif fit_commands and o is opt_cmd:
            update_lr = cmd_lr
        for gparam in o.param_groups:
            group_lr = update_lr * gparam.get("lr_scale", 1.)
            if torch.is_tensor(gparam["lr"]):
                if MODEL_B_ALTERNATING and o is opt_pi:
                    gparam["lr"].copy_(actor_lr_scale * (args.pi_lr * gparam.get("lr_scale", 1.)))
                else:
                    gparam["lr"].fill_(group_lr)
            else:
                gparam["lr"] = group_lr
    step_acc += 1.0 / args.utd
    n = int(step_acc)
    step_acc -= n
    probe_due = EPROBE and it >= args.eprobe_start and (
        (it - args.eprobe_start if GEOMETRY_SUPERVISION else it) % args.eprobe_every == 0)
    if args.eprobe_async:
        ITER_NOW[0] = it
        eprobe_async_tick(launch=False)
        assert not (EP_ASYNC and probe_due), "--eprobe_async too small"
    if probe_due:
        eprobe_burst(it)
    if args.eprobe_async:
        eprobe_async_tick(launch=True)
    if not WITH_COMMANDS and WARMUP_GATE_STATE == "admitted" and POLICY_START is None and it + 1 >= args.wm_only_iters:
        POLICY_START = args.wm_only_iters
        print(f"policy updates start at iteration {POLICY_START}", flush=True)
        open(os.path.join(args.log_dir, "policy_start.txt"), "w").write(f"{POLICY_START}\n")
    joint = (gate.stage >= 2 if ALTERNATING else not WITH_COMMANDS and WARMUP_GATE_STATE == "admitted"
             and POLICY_START is not None and it >= POLICY_START)
    warm_critic = MODEL_B_ALTERNATING and gate.stage == 1.5
    groups = args.actor_updates if joint else 1
    wm_updates = args.stage1_wm_updates if MODEL_B_SHADOW else args.wm_batches // groups
    if MODEL_B_ALTERNATING and gate.stage == 3 and args.stage3_wm_batches is not None:
        wm_updates = args.stage3_wm_batches // groups
    if MODEL_B_ALTERNATING and gate.stage == 1:
        wm_updates = 0
    log_due = (it + 1) % args.log_every == 0
    if MODEL_B_ALTERNATING and gate.stage in (1.5, 2):
        # A 50-step extension can move gate boundaries off the usual log cadence.
        log_due |= (gate.stage1_5_step + 1 >= gate.stage1_5_iters + gate.stage1_5_extra_iters
                    if warm_critic else gate.due(it + 1, args.log_every))
    timed_tri = TRI and log_due
    if timed_tri:
        depth_events, wm_times, actor_times, critic_times = [], [], [], []
        collect_start = timestamp()
    if PURE_P2_TEACHER:
        episode_start, value_start = len(stats["ep_ret"]), len(agg["v"])
    collect(n, stats)
    if MODEL_B_ALTERNATING and fit_commands:
        teacher_only = gate.stage == 1 and mixed_rows_remaining == 0
        if teacher_only != cmd_teacher_only and isinstance(cmd_update_g, Graphed):
            if cmd_update_g.graph is not None:
                torch.cuda.synchronize()
            cmd_update_g.close()
        cmd_teacher_only = teacher_only
    if timed_tri:
        collect_end = cursor = timestamp()
    for _group in range(groups):
        for _ in range(wm_updates):
            l, e8 = wm_update_g()
        if timed_tri:
            wm_end = timestamp() if wm_updates else cursor
            if wm_updates:
                wm_times.append((cursor, wm_end))
                cursor = wm_end
        if fit_commands:
            if MODEL_B_ALTERNATING and not cmd_teacher_only:
                buffer.prepare_command_sampling(Hh)
            cmd_steps = 1 if (MODEL_B_ALTERNATING and gate.stage == 3) else 5
            for _ in range(cmd_steps):
                cmd_update_g(MODEL_B_ALTERNATING and cmd_teacher_only)
            if timed_tri:
                cmd_end = cursor = timestamp()
        actor_begin = cursor if timed_tri else None
        if joint or warm_critic:
            if MODEL_B_ALTERNATING and args.v4_stratified_starts:
                buffer.prepare_start_sampling(Hh)
            metrics, rollout = actor_update_g()
            # The next actor replay overwrites its outputs. Keep the scalar metrics for the log.
            for key, metric in zip(actor_metrics, metrics):
                agg[key].append(metric.clone())
            if timed_tri:
                cursor = timestamp()
                actor_times.append((actor_begin, cursor))
            if args.critic_cadence == "actor":
                (vl,) = critic_update_g(*rollout)
                agg["v"].append(vl.clone())
                if timed_tri:
                    critic_end = timestamp()
                    critic_times.append((cursor, critic_end))
                    cursor = critic_end
    gate_due = WARMUP_GATE_STATE == "warmup" and it + 1 == args.wm_only_iters
    if gate_due:
        warmup_report = run_teacher_gate()
        WARMUP_GATE_STATE = warmup_report["status"]
        del ref_wm_sd, ref_scales
    if wm_updates:
        agg["wm"].append(l), agg["wm8"].append(e8)
    if (joint or warm_critic) and args.critic_cadence == "collection":
        (vl,) = critic_update_g(*rollout)
        agg["v"].append(vl)
        if timed_tri:
            end = timestamp()
            critic_times.append((cursor, end))
            cursor = end
    if joint or warm_critic:
        del rollout
    if PURE_P2_TEACHER:
        teacher_monitor_step(teacher_window, it + 1, l, e8, agg["v"][value_start:],
                             stats["ep_ret"][episode_start:], stats["term"][episode_start:], stats["done"][episode_start:])
    if log_due:
        if timed_tri:
            if MODEL_B_COMMANDS and teacher is not None:
                tri.measure_depth_cosine(depth_current[:64])
            cursor.synchronize()
            total_ms = lambda events: sum(a.elapsed_time(b) for a, b in events)
            phase_ms = [collect_start.elapsed_time(collect_end), total_ms(depth_events), total_ms(wm_times),
                        total_ms(actor_times), total_ms(critic_times)]
            memory = [torch.cuda.max_memory_allocated() / 2**30, torch.cuda.max_memory_reserved() / 2**30]
            tri_log.write(",".join(str(v) for v in [it + 1, *tri.metrics.tolist(), *phase_ms, *memory]) + "\n")
            if GEOMETRY_SUPERVISION and wm_updates and not MODEL_B_ALTERNATING:
                encoder_lr = 0. if args.freeze_teacher_backbones else lr * .25
                depth_log.write(",".join(map(str, (it + 1, *tri.depth_metrics.tolist(), encoder_lr))) + "\n")
            if WITH_COMMANDS:
                command_metrics = tri.command_metrics.tolist() if fit_commands else [""] * len(COMMAND_METRICS)
                depth_cosine, depth_metrics = shadow_depth_values(tri, teacher, wm_updates, MODEL_B_ALTERNATING)
                cmd_ms = wm_end.elapsed_time(cmd_end) if fit_commands else 0.
                shadow_log.write(",".join(str(value) for value in
                                 (it + 1, *command_metrics, depth_cosine, *depth_metrics, cmd_ms)) + "\n")
                if fit_commands:
                    print(f"shadow it {it + 1} | latent {command_metrics[1]:.4f} | cosine {command_metrics[2]:.4f} | "
                          f"action RMS {command_metrics[3]:.4f} | depth cosine {depth_cosine:.4f} | "
                          f"cmd lr {cmd_lr:.3g}", flush=True)
            if DIRECT and tri.joint_replay is not None and wm_updates:
                with open(os.path.join(args.log_dir, "joint_replay.jsonl"), "a") as summary:
                    summary.write(json.dumps(dict(iteration=it+1, **tri.joint_replay.diagnostics(buffer.N),
                        **{k: float(v) for k, v in tri.joint_calib_metrics.items()},
                        **{k: (v / v.sum().clamp_min(1)).tolist() for k, v in tri.stage_counts.items()})) + "\n")
            if DIRECT and tri.wrist is not None and wm_updates:
                tri.wrist.record_last(buffer)
                aux_start, aux_end = tri.wrist.timers
                with open(os.path.join(args.log_dir, "wrist.jsonl"), "a") as summary:
                    summary.write(json.dumps(dict(iteration=it+1, sampled_wm_updates=1,
                                                  auxiliary_forward_ms=aux_start.elapsed_time(aux_end), tally=tri.wrist.tally.tolist(),
                                                  diagnostics=tri.wrist.diagnostics.tolist())) + "\n")
                tri.wrist.tally.zero_()
                tri.wrist.diagnostics.zero_()
            if OBJECT_STATE and TRI:
                h, r, t, count = collision_sums.tolist()
                if count:
                    print(f"collision means: self_col_h {h/count:.7g}, self_col_r {r/count:.7g}, table_pen {t/count:.7g}")
                    collision_sums.zero_()
                print(f"NONFINITE={int(NONFINITE)} overflow={int((overflow_flags & collision_bits).any())}")
                broad, contacts = collision_peak.tolist()
                print(f"collision pool peaks: broadphase {broad}, contacts {contacts}, capacity {env.sim.wp_data.naconmax}", flush=True)
            depth_events = None
        mean = lambda x: float(sum(float(v) for v in x) / max(len(x), 1))  # noqa: E731
        mean_nn = lambda x: mean([v for v in (float(v) for v in x) if v == v])  # noqa: E731  (--reset_masked: NaN = no end)
        if ALTERNATING:
            losses = [mean(agg[key]) if joint else "" for key in ("actor_rl_loss", "dagger_loss")]
            logged_dagger = gate.stage3_dagger_at(it + 1) if MODEL_B_ALTERNATING and gate.stage == 3 else gate.schedule[2]
            metrics = [it + 1, gate.stage, gate.rung, *losses, logged_dagger, cmd_lr if fit_commands else ""]
            if MODEL_B_ALTERNATING:
                metrics += [mean(agg["anchor_loss"]) if joint else "", args.anchor_weight if gate.stage == 2 else 0.,
                            gate.stage1_5_step + int(warm_critic), min(gate.pi_warmup_step + int(gate.stage == 2),
                                                                     gate.pi_warmup_total), wm_lr, 3e-4 if joint or warm_critic else 0.]
            alternating_log.write(",".join(map(str, metrics)) + "\n")
        now = time.time()
        ips = iteration_rate(it + 1, last_log_it, now - t_log)
        t_log, last_log_it = now, it + 1
        wall_h = (time.time() - t_start) / 3600
        term_frac = float(sum(float(v) for v in stats["term"]) / max(sum(float(v) for v in stats["done"]), 1))
        row = [it + 1, wall_h, sim_steps, mean(agg["wm"]), mean(agg["wm8"]), mean(agg["pi"]), mean(agg["v"]), mean(agg["ir"]),
               mean(agg["gn"]), mean(agg["surv"]), mean(stats["r"]), mean_nn(stats["ep_len"]), mean_nn(stats["ep_ret"]), term_frac, ips, lr]  # fmt: skip
        extra = [pi_lr if MODEL_B_ALTERNATING else lr * pi_mult,
                 pi_lr / args.pi_lr if MODEL_B_ALTERNATING else float(pi_mult), int(NONFINITE)] if LOG_EXTRA else []
        if MODEL_B_ALTERNATING:
            wm_log = wm8_metrics(gate_wm8)
            row[4] = wm_log["wm_err8"]
            extra.append(wm_log["wm_err8_in_domain"])
            if gate.stage == 3:
                gate_wm8.zero_()
        log_f.write(",".join(f"{x:.6g}" if isinstance(x, float) else "" if x is None else str(x) for x in row + extra) + "\n")
        deadline = args.lr_decay_by > 0 and it + 1 >= args.lr_decay_by
        if args.lr_decay_ret > 0 and DECAY_AT[0] is None and (row[12] >= args.lr_decay_ret or deadline):
            DECAY_AT[0] = it + 1
            why = f"training return {row[12]:.3f} >= {args.lr_decay_ret}" if row[12] >= args.lr_decay_ret else f"deadline --lr_decay_by {args.lr_decay_by}"
            print(f"--lr_decay_ret: {why} at it {it + 1}: policy LR x{args.pi_lr_mult} -> x1 over {args.lr_decay_len} its", flush=True)
        log_f.flush()
        e8_text = f"{row[4]:.4f}" if row[4] is not None else "-"
        print(f"it {it + 1} | {wall_h:.3f} h | wm {row[3]:.4f} e8 {e8_text} | pi {row[5]:.3f} v {row[6]:.4f} imag_r {row[7]:.3f} surv {row[9]:.3f} "
              f"| sim_r {row[10]:.3f} ep_len {row[11]:.1f} ep_ret {row[12]:.3f} term {term_frac:.2f} | {ips:.2f} it/s", flush=True)  # fmt: skip
        stats = {k: [] for k in stats}
        agg = {k: [] for k in agg}
    gate_changed = False
    deploy_halt = False
    if ALTERNATING:
        gate.advance()
        if M3_TEST and gate.stage == 2 and gate.rung == 0:
            if m3_train_start is None and (not GRAPH or actor_update_g.graph is not None):
                torch.cuda.synchronize()
                m3_train_start, m3_train_iter = time.perf_counter(), it + 1
        if gate.due(it + 1, args.log_every):
            previous_stage, previous_rung, entered = gate.stage, gate.rung, gate.entered
            rate = None
            if m3_train_start is not None:
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - m3_train_start - m3_ckpt_pause_s
                rate = iteration_rate(it + 1, m3_train_iter, elapsed)
            update_metrics = None
            if MODEL_B_ALTERNATING:
                update_metrics = dict(**wm8_metrics(gate_wm8),
                                      v_loss=float(vl) if joint or warm_critic else None)
                if joint:
                    rl_sum, dagger_sum, anchor_sum, updates = gate_actor_losses.tolist()
                    if updates:
                        weighted_dagger = gate.schedule[2] * dagger_sum / updates
                        weighted_anchor = (1. - gate.schedule[0]) * args.anchor_weight * anchor_sum / updates
                        update_metrics.update(actor_rl_loss=rl_sum / updates, dagger_loss=dagger_sum / updates,
                                              anchor_loss=anchor_sum / updates, actor_updates=int(updates),
                                              weighted_dagger_loss=weighted_dagger, weighted_anchor_loss=weighted_anchor)
                if rate is not None:
                    update_metrics.update(steady_it_per_s=rate, ckpt_pause_s=m3_ckpt_pause_s,
                                          steady_iters=it + 1 - m3_train_iter, steady_seconds=elapsed)
            gate_reason, gate_metrics = check_alternating_gate(it + 1, update_metrics=update_metrics)
            if MODEL_B_ALTERNATING:
                if extend_stage3_iterations(args, gate):
                    write_training_args(args)
                    write_effective_args(args, prior, explicit)
                gate_wm8.zero_()
                gate_actor_losses.zero_()
            gate_changed = gate_reason != "hold"
            deploy_halt = gate_reason == "deploy_halt"
            if m3_train_start is not None:
                m3_train_start, m3_train_iter = time.perf_counter(), it + 1
                m3_ckpt_pause_s = 0.
            if M3_TEST:
                if previous_stage == 1 and gate.stage == 1.5:
                    m3_windows.append(dict(iteration=it + 1, stage=1, reason=gate_reason, **gate_metrics))
                elif previous_stage == 1.5:
                    m3_windows.append(dict(iteration=it + 1, stage=1.5, reason=gate_reason, **gate_metrics))
                    if gate.stage == 1 or (args.alternating_test == "m3_smoke" and gate.stage == 2):
                        experiment = dict(experiment=args.alternating_test, passed=gate.stage == 2,
                                          windows=m3_windows)
                elif previous_stage == 2 and previous_rung == 0:
                    m3_windows.append(dict(iteration=it + 1, stage=2, reason=gate_reason, **gate_metrics))
                    if gate.stage == 1 or it + 1 - entered >= gate.rung_steps:
                        experiment = m3_result(m3_windows)
        if MODEL_B_ALTERNATING and stage3_safety_due(gate, it + 1, args.stage3_safety_every, args.iterations):
            # A new deployment best must reach the atomic last.pt even with --ckpt_light.
            gate_changed = check_stage3_safety(it + 1) or gate_changed
    if args.alternating_test == "m6" and it == start_it:
        def measure_probe():
            return p2_gate_scores(gate.stage, fast_subset=True, stress=True)

        rows = []
        with open(os.path.join(args.log_dir, "m6.jsonl"), "w", buffering=1) as report:
            for row in measure_gate_runs(measure_probe, dev, 10):
                rows.append(row)
                report.write(json.dumps(row) + "\n")
                print(f"M6 fast probe {row['attempt']}/10 | {row['seconds']:.2f} s | +{row['peak_extra_gib']:.3f} GiB", flush=True)
        drift = max(r["end_bytes"] for r in rows[1:]) - min(r["end_bytes"] for r in rows[1:])
        full, = measure_gate_runs(lambda: p2_gate_scores(gate.stage, full_student=True, stress=True), dev, 1)
        print(f"M6 full probe | {full['metrics']['a_rollouts']} clips | {full['seconds']:.2f} s | "
              f"+{full['peak_extra_gib']:.3f} GiB", flush=True)
        expected_fast = min(len(motion.names), args.gate_chunk_envs)
        full["extra_from_training_gib"] = (full["peak_bytes"] - rows[0]["baseline_bytes"]) / 2**30
        max_extra = max(full["extra_from_training_gib"], max(r["peak_extra_gib"] for r in rows))
        experiment = dict(experiment="m6", calls=len(rows), passed=(len(rows) == 10 and drift == 0
            and max_extra <= 2. and full["seconds"] < 250.
            and full["metrics"]["a_rollouts"] == full["metrics"]["student_rollouts"] == len(motion.names) and all(
                r["seconds"] <= 25 and r["peak_extra_gib"] <= 2
                and r["metrics"]["a_rollouts"] == r["metrics"]["student_rollouts"] == expected_fast for r in rows)),
            warm_end_drift_bytes=drift, max_seconds=max(r["seconds"] for r in rows),
            max_extra_gib=max_extra, full=full)
    if args.throughput_every > 0 and (it + 1) % args.throughput_every == 0:
        torch.cuda.synchronize()
        rate_log.write(f"{it+1},{sim_steps},{time.perf_counter():.9f},{int(NONFINITE)}\n")
    teacher_updated = False
    if PURE_P2_TEACHER and teacher_probe_due(it + 1, FULL_AT_ITERS, WARMUP_GATE_STATE):
        best_teacher, teacher_updated = probe_teacher(it + 1, teacher_window, best_teacher)
    wall = time.time() - t_start
    out_of_time = args.max_hours is not None and wall >= args.max_hours * 3600
    if M3_TEST and experiment is None and (it + 1 == args.iterations or out_of_time):
        experiment = dict(experiment=args.alternating_test, passed=False, stage=gate.stage, iteration=it + 1,
                          reason="iteration_budget" if not out_of_time else "time_budget", windows=m3_windows)
    timed = args.ckpt_minutes > 0 and wall >= next_ckpt_s
    if timed:
        next_ckpt_s += args.ckpt_minutes * 60
    milestone = None
    if next_attempt is not None and it + 1 == next_attempt:
        skipped = int(NONFINITE)
        successful = it + 1 - skipped
        if successful == pending_updates[0]:
            milestone = pending_updates.pop(0)
        next_attempt = pending_updates[0] + skipped if pending_updates else None
    final_ck = (not pending_updates if milestones else it + 1 == args.iterations) or out_of_time or experiment is not None
    rolling = args.rolling_full and timed
    full_iter_due = (it + 1) in FULL_AT_ITERS
    force_full = full_iter_due or teacher_updated or gate_due or gate_changed or rolling or final_ck or milestone is not None
    periodic = (it + 1) % args.ckpt_every == 0 or timed
    if args.ckpt_light and not force_full and periodic:
        sd = training_weights().state_dict()
        small = {"pi": {k: v.detach().to("cpu", copy=True) for k, v in sd.items()}, "iteration": it + 1,
                 "wall_time": time.time() - t_start, "sim_steps": sim_steps, "args": vars(args),
                 "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
        if WITH_COMMANDS and teacher is not None:
            small.update(teacher_pi={k: v.detach().cpu() for k, v in teacher.state_dict().items()},
                         decoders={k: v.detach().cpu() for k, v in decoders.state_dict().items()},
                         command_scale=command_scale.cpu(), shadow_version=SHADOW_VERSION)
        if ALTERNATING:
            small["gate"] = gate.state_dict()
        path = os.path.join(args.log_dir, f"ckpt_{it + 1:06d}.pt")
        if milestones:
            small["actor_updates_done"] = it + 1 - int(NONFINITE)
        ckpt_wait()
        CKPT_PENDING.append(CKPT_POOL.submit(_save_atomic, small, path))
    elif force_full or periodic:
        if m3_train_start is not None:
            # Do not charge queued training kernels to checkpoint I/O.
            torch.cuda.synchronize()
            checkpoint_start = time.perf_counter()
        ck = {"critic_input_version": 2 if critic.prev_action_dim else 1, "wm_arch_version": wm_arch_version(wm.state_dict()),
              "wm": wm.state_dict(), "pi": training_weights().state_dict(), "pi_live": pi.state_dict(), "critic": critic.state_dict(), "opt_wm": opt_wm.state_dict(),
              "opt_pi": opt_pi.state_dict(), "opt_v": opt_v.state_dict(), "iteration": it + 1,
              "wall_time": time.time() - t_start, "sim_steps": sim_steps, "args": vars(args),
              "pi_avg": pi_avg.state_dict() if pi_avg is not None else None,
              "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
        if critic_target is not None:
            ck["critic_target"] = critic_target.state_dict()
        ck["xi_slices"] = {k: [sl.start, sl.stop] for k, sl in env.layout.slices.items()}
        ck["ctrl"] = {"step_acc": step_acc, "decay_at": DECAY_AT[0], "ep_fail": EP_FAIL.cpu() if EPROBE else None,
                      "focus_q": env.focus_q.cpu() if env.focus_q is not None else None,
                      "focus_share": float(env.focus_share_t) if env.focus_static else env.focus_share,
                      "env_bins": {"bin_contact_fail": env.bin_contact_fail.cpu(), "bin_G": env.bin_G.cpu(), "bin_fail": env.bin_fail.cpu(), "bin_w_avg": env.bin_w_avg.cpu()}}  # fmt: skip
        if PURE_P2_TEACHER:
            ck["ctrl"].update(best_teacher=best_teacher, teacher_window=teacher_window.cpu())
        if args.teacher_warmup_gate:
            ck["ctrl"]["warmup_gate_state"] = WARMUP_GATE_STATE
            if WARMUP_GATE_STATE == "warmup":
                ck["warmup_reference"] = (ref_wm_sd, ref_wm_lag_mode, ref_scales)
            if warmup_report is not None:
                ck["ctrl"]["warmup_gate_reasons"] = warmup_report["reasons"]
        if TRI:
            ck.update(decoders=decoders.state_dict(), fail_head=fail_head.state_dict(), opt_fail=opt_fail.state_dict())
        if WITH_COMMANDS:
            ck.update(command_scale=command_scale, opt_cmd=opt_cmd.state_dict(), shadow_version=SHADOW_VERSION)
            if teacher is not None:
                ck["teacher_pi"] = teacher.state_dict()
        if MODEL_B_COMMANDS:
            ck["command_decay_end"] = command_decay_end
        if ALTERNATING:
            ck.update(gate=gate.state_dict(), alternating_gate_version=GATE_VERSION, command_decay_end=command_decay_end,
                      alternating_window=alternating_window.clone(), nonfinite=int(NONFINITE))
        if MODEL_B_ALTERNATING:
            ck.update(sigma_a_cal=command_scale, joint_decay_end=joint_decay_end, best_actor=best_actor,
                      best_deploy_policy=best_deploy_policy, best_train_anchor=best_train_anchor,
                      gate_wm8=gate_wm8, gate_actor_losses=gate_actor_losses, opt_cmd_rl=opt_cmd_rl.state_dict())
            if DEPLOY_GATE_ACTIVE:
                ck["teacher_wm_ref"] = teacher_wm_ref
            if M3_TEST:
                ck["m3_windows"] = m3_windows
        if GEOMETRY_SUPERVISION:
            ck["nonfinite"] = int(NONFINITE)
            ck["ctrl"]["eprobe_version"] = EPROBE_VERSION
        if milestones:
            ck.update(actor_updates_done=it + 1 - int(NONFINITE), nonfinite=int(NONFINITE),
                      budget_counts=budget_counts.clone())
        last = os.path.join(args.log_dir, "last.pt")
        _save_atomic(ck, last)
        if teacher_updated:
            _link_checkpoint(last, os.path.join(args.log_dir, "best_teacher.pt"))
        if full_iter_due and WARMUP_GATE_STATE == "admitted":
            route_a.link_full_iteration(last, it + 1)
        if WARMUP_GATE_STATE == "halted":
            print(f"Teacher warmup halted, saved {last}", flush=True)
            raise SystemExit(3)
        if deploy_halt:
            print(f"deploy_halt at {it + 1}: {gate.deploy_stop_reason} | "
                  f"formal={gate.deploy_formal_evals_used}/2 extensions={gate.deploy_extension_used}/1 "
                  f"bounces={gate.deploy_cmd_bounces_used}/2 | saved {last}", flush=True)
            gate_probe.close()
            if CKPT_POOL is not None:
                ckpt_wait(drain=True)
                CKPT_POOL.shutdown()
            raise SystemExit(3)
        if milestone is not None:
            full = os.path.join(args.log_dir, f"full_U{milestone:06d}.pt")
            _link_checkpoint(last, full)
        policy_only = TRI or (args.ckpt_light and rolling and not final_ck and milestone is None)
        inference_keys = ("pi",) if policy_only else ("pi", "pi_live", "wm")
        if WITH_COMMANDS and teacher is not None:
            inference_keys += ("teacher_pi", "command_scale", "decoders", "shadow_version")
        if ALTERNATING:
            inference_keys += ("gate",)
        small = {k: ck[k] for k in (*inference_keys, "iteration", "wall_time", "sim_steps", "args", "saved_at")}
        path = os.path.join(args.log_dir, f"ckpt_{it + 1:06d}.pt")
        if milestones:
            small["actor_updates_done"] = ck["actor_updates_done"]
        _save_atomic(small, path)
        if m3_train_start is not None:
            m3_ckpt_pause_s += time.perf_counter() - checkpoint_start
    if milestones and not pending_updates:
        break
    if experiment is not None:
        with open(os.path.join(args.log_dir, "alternating_experiment.json"), "w") as result:
            json.dump(experiment, result, indent=2)
        break
    if out_of_time:
        print(f"time budget of {args.max_hours} h reached at it {it + 1}", flush=True)
        break
if CKPT_POOL is not None:  # every background checkpoint written (a failed write raises here: non-zero exit)
    ckpt_wait(drain=True)
    CKPT_POOL.shutdown()
if ALTERNATING:
    gate_probe.close()
