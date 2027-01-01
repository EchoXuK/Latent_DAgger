"""Checkpoint evaluation (SuperMimic paper Appendix F.1) on all motions of the library.

Each motion plays once from its first frame with friction 1.0, no domain randomization, no
observation or action noise. A motion fails if the rollout triggers the training termination.
Normalized return is the undiscounted reward sum divided by its maximum attainable value.

Run as a watcher: ``python -m blinkmimic.evaluate --run_dir logs/<run> --watch``.

Robustness: ``--dr_from <robot>`` evaluates under that robot's training randomization and sensing
(``self`` for the evaluated robot's own), still one start per clip from its first frame;
``--repeats n`` runs every clip n times to average the randomness.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--robot", type=str, default="g1", help="robot package under blinkmimic/ (g1)")
parser.add_argument("--run_dir", type=str, required=True)
parser.add_argument("--watch", action="store_true")
parser.add_argument("--ckpt", type=str, default=None, help="evaluate one checkpoint")
parser.add_argument("--record", type=str, default=None, help="save trajectories (npz) for rendering")
parser.add_argument("--output", type=str, help="write full results for --ckpt to this JSON file")
parser.add_argument("--motion_dir", type=str, default=None, help="defaults to the robot's motion directory")
yaw_options = parser.add_mutually_exclusive_group()
yaw_options.add_argument("--safe_yaw_cmd", action="store_true", default=None,
                         help="interpolate unreliable command headings (default follows checkpoint)")
yaw_options.add_argument("--no-safe_yaw_cmd", dest="safe_yaw_cmd", action="store_false")
parser.add_argument("--every", type=int, default=1, help="evaluate every n-th checkpoint")
parser.add_argument("--eval_depth_stress", action="store_true", help="Add depth clutter, holes and sensor noise")
parser.add_argument("--eval_clutter", action="store_true",
                    help="enable non-colliding 3D visual clutter during evaluation even without --dr_from")
parser.add_argument("--dr_from", type=str, default=None, help="evaluate under this robot's training randomization ('self': own)")
parser.add_argument("--eval_sensor_profile", choices=("default", "deploy_cal_g1"), default="default",
                    help="evaluation-only G1 sensor calibration for deploy_v1")
parser.add_argument("--eval_hand_box_friction", type=float, default=None,
                    help="override sliding friction on arm collision geoms and box after evaluation reset")
parser.add_argument("--dr_parts", type=str, default="all", choices=["all", "dynamics", "sensing"],
                    help="with --dr_from: take only its simulator randomization or only its sensing")
parser.add_argument("--repeats", type=int, default=1, help="rollouts per clip")
parser.add_argument("--online", action="store_true", help="evaluate the online policy stored in a full checkpoint")
parser.add_argument("--pair_details", action="store_true", help="record first failure frames and raw command saturation")
parser.add_argument("--eval_branch", choices=("teacher", "live_a", "student"), default="teacher",
                    help="roll out the frozen teacher, current A policy or deployable B policy")
parser.add_argument("--eval_steps", type=int, help="evaluate a fixed prefix on clips with at least this many transitions")
parser.add_argument("--eval_hold", action="store_true", help="hold reference commands for up to 40 control ticks")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--common_disturbance_seed", type=int, help="clip-clock kick and force schedule")
parser.add_argument("--eval_box_mass_range", metavar="LO,HI", help="evaluation-only box mass range in kg")
parser.add_argument("--zero_stands_only", action="store_true", help="evaluate the complete ABCD cohort")
parser.add_argument("--eval_split", default="train", help="train, val, test, all, or a comma-separated list")
parser.add_argument("--eval_cmd_dim", type=int, choices=(7, 10))
parser.add_argument("--causal_planner", choices=("none", "scheme_b"), default="none")
parser.add_argument("--causal_planner_noise", action="store_true")
parser.add_argument("--causal_approach_range_m", type=float, default=.85)
parser.add_argument("--causal_place_range_m", type=float, default=.90)
args = parser.parse_args()
for name in ("causal_approach_range_m", "causal_place_range_m"):
    value = getattr(args, name)
    if not math.isfinite(value) or value <= 0:
        parser.error(f"--{name} must be finite and > 0")
if args.eval_box_mass_range is not None:
    try:
        lo, hi = map(float, args.eval_box_mass_range.split(","))
    except ValueError:
        parser.error("--eval_box_mass_range requires LO,HI")
    if not 0 < lo <= hi < math.inf:
        parser.error("expected finite 0 < LO <= HI")
    args.eval_box_mass_range = (lo, hi)
if args.eval_sensor_profile == "deploy_cal_g1" and not args.dr_from:
    parser.error("--eval_sensor_profile deploy_cal_g1 requires --dr_from")
if args.eval_hand_box_friction is not None and (not math.isfinite(args.eval_hand_box_friction)
                                                or args.eval_hand_box_friction <= 0):
    parser.error("--eval_hand_box_friction must be finite and > 0")
if args.eval_steps is not None and args.eval_steps < 1:
    parser.error("--eval_steps must be positive")

import dataclasses
import re

import numpy as np
import torch

import blinkmimic.networks as networks
from blinkmimic.table_geom import SLAB_HZ
from blinkmimic.box_carry import STAGES, box_features, task_motion, task_robot
from blinkmimic.carry_metrics import CarryStageStats
from blinkmimic.carry_task import CarryPhysicalStats, CarryStudentTask, UnifiedFiveTaskStats
from blinkmimic.cmd_gen import CommandLib, CommandMode
from blinkmimic.dr import DeploySensorBuffer, XiLayout
from blinkmimic.env import EvalDisturbanceAudit, TrackingSim, make_sim
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP, unflatten_state
from blinkmimic.networks import Policy, evaluation_weights, policy_kwargs, run_mlp
from blinkmimic.robot import RobotSpec, get_robot
from blinkmimic.rotations import mat_to_quat
from blinkmimic.tri_latent import (
    DEPTH_GEOMETRY_METRICS, GEOMETRY_VARIANTS, SHADOW_VERSION, ReconstructionHeads, TriLatentPolicy, command_alignment,
    ROI_METRICS, depth_geometry_errors, init_depth_gate, perturb_depth_v4, roi_geometry_errors, step_depth_gate,
)


def eval_sensor_profile(robot, profile):
    if profile == "default":
        return robot, {}
    overrides = dict(sensor_gyro_bias=.0005, sensor_obs_delay_prob=0., sensor_drop_prob=.002)
    calibrated = dataclasses.replace(robot, dr=dataclasses.replace(robot.dr, **overrides))
    return calibrated, dict(overrides=overrides, source=(
        "Stage 1 Q18: G1 5 s calibration <=0.0002 rad/s with 2.5x margin. "
        "Zero observation delay and 0.002 drop probability are evaluation assumptions."))


def make_friction_eval_env(*args, **kwargs):
    """Keep the box support contacts independent of its arm contact coefficient."""
    from unittest.mock import patch
    from blinkmimic.env import make_scene_cfg, _carry_contacts

    def add_support_pairs(spec):
        _carry_contacts(spec)
        # All support geoms use the same default solver settings and priority. The box
        # sets condim=4. After each reset we fill the two tangents with the DR mix.
        for surface in ("terrain", "table1/slab", "table2/slab",
                        "table1_pedestal/pedestal", "table2_pedestal/pedestal"):
            spec.add_pair(geomname1="box/box_geom", geomname2=surface, condim=4)

    def eval_scene(*args, **kwargs):
        return dataclasses.replace(make_scene_cfg(*args, **kwargs), spec_fn=add_support_pairs)

    # TrackingSim constructs its SceneCfg internally. Scope the hook to this one evaluation scene.
    with patch("blinkmimic.env.make_scene_cfg", eval_scene):
        env = TrackingSim(*args, **kwargs)
    env.sim.expand_model_fields(("pair_friction",))
    return env


def apply_eval_hand_box_friction(env, target):
    model = env.sim.mj_model
    arms = [g for g in env.robot.indexing.geom_ids.tolist()
            if model.geom_contype[g] and re.fullmatch(r"(left|right)_(wrist|elbow|shoulder)_.*",
                                                      model.body(model.geom_bodyid[g]).name.split("/")[-1])]
    if not arms:
        raise ValueError("no arm collision geoms matched --eval_hand_box_friction")
    box = env.box_geom
    ids = arms + [box]
    friction = env.sim.model.geom_friction[:]
    # A geom-only override would also change max(mu_box, mu_support). Freeze
    # that original mix per world, using compiled pair IDs (MuJoCo reorders pairs).
    surfaces = [model.geom("terrain").id, *env.table_geoms]
    pairs = {int(b if a == box else a): i for i, (a, b) in enumerate(zip(model.pair_geom1, model.pair_geom2))
             if box in (a, b)}
    pair_ids = [pairs[g] for g in surfaces]
    support_mu = friction[:, surfaces, 0].maximum(friction[:, box:box + 1, 0])
    pair_friction = env.sim.model.pair_friction[:]
    pair_friction[:, pair_ids, :2] = support_mu[..., None]

    expected = friction.clone()
    expected[:, ids, 0] = target
    friction[:, ids, 0] = target
    if not torch.equal(friction, expected):
        raise RuntimeError("unexpected change outside arm/box sliding friction")
    if not torch.equal(pair_friction[:, pair_ids, :2], support_mu[..., None].expand(-1, -1, 2)):
        raise RuntimeError("box support friction changed")
    return dict(geom_ids=ids, geom_count=len(ids), arm_geom_count=len(arms), foot_ground_unchanged=True,
                support_geoms_unchanged=True, box_table_unchanged=True, box_ground_unchanged=True)


def transfer_dr(target: RobotSpec, source: RobotSpec, parts: str = "all") -> RobotSpec:
    """``source``'s randomization and/or sensing on ``target``. PD-gain ranges are given per actuator group,
    so each target group takes the range of the source entry that covers most of its joints."""
    if parts == "sensing":
        return dataclasses.replace(target, sensing=source.sensing)
    if parts == "dynamics":
        return dataclasses.replace(transfer_dr(target, source), sensing=target.sensing)
    if target.name == source.name:
        return target
    src_acts = source.robot_cfg().articulation.actuators
    tgt_acts = target.robot_cfg().articulation.actuators
    joints = lambda act, names: {n for n in names if any(re.fullmatch(p, n) for p in act.target_names_expr)}  # noqa: E731
    entries = [(set().union(*(joints(src_acts[i], source.joint_names) for i in ids)), kp, kd) for ids, kp, kd in source.dr.pd_gain_scale]
    groups: dict[int, list[int]] = {}
    for i, act in enumerate(tgt_acts):
        tj = joints(act, target.joint_names)
        best = max(range(len(entries)), key=lambda e: len(tj & entries[e][0]))
        groups.setdefault(best, []).append(i)
    pd = tuple((tuple(ids), entries[e][1], entries[e][2]) for e, ids in sorted(groups.items()))
    dr = dataclasses.replace(source.dr, pd_gain_scale=pd)
    return dataclasses.replace(target, dr=dr, sensing=source.sensing, com_range=source.com_range)


torch.backends.cuda.matmul.allow_tf32 = True
torch.manual_seed(args.seed)
dev = "cuda:0"


def eval_command_dim(task, run_args, override=None):
    # Standalone teachers may carry an unused historical cmd_dim=7 in args.
    command_run = run_args.get("student_mode") in ("shadow", "alternating")
    native = int(run_args.get("cmd_dim", 7))
    if command_run and override is not None and override != native:
        raise ValueError("command policy requires its trained command dimension")
    return override or (10 if task == "box_carry" and not command_run else native)


def validate_eval_branch(checkpoint):
    with_commands = checkpoint["args"].get("student_mode") in ("shadow", "alternating")
    if with_commands and "teacher_pi" not in checkpoint and args.eval_branch != "student":
        parser.error("this checkpoint only contains the student policy; use --eval_branch student")


ck = torch.load(args.ckpt, map_location="cpu", weights_only=False) if args.ckpt else None
if ck is not None:
    validate_eval_branch(ck)
args_file = os.path.join(args.run_dir, "args.json")
run_args = ck["args"] if ck else {}
if ck is None and os.path.isfile(args_file):
    with open(args_file) as stream:
        run_args = json.load(stream)
task = run_args.get("task", "tracking")
if args.safe_yaw_cmd is None:
    args.safe_yaw_cmd = run_args.get("safe_yaw_cmd", False)
if args.eval_hand_box_friction is not None and task != "box_carry":
    parser.error("--eval_hand_box_friction requires box_carry")
if args.eval_sensor_profile == "deploy_cal_g1" and run_args.get("dr_profile") != "deploy_v1":
    parser.error("--eval_sensor_profile deploy_cal_g1 requires a deploy_v1 run")
if args.eval_box_mass_range and task != "box_carry":
    parser.error("--eval_box_mass_range requires box_carry")
if args.eval_clutter and task != "box_carry":
    parser.error("--eval_clutter requires box_carry")
if args.eval_depth_stress and task != "box_carry":
    parser.error("--eval_depth_stress requires box_carry")
student_branch = args.eval_branch == "student"
command_run = run_args.get("student_mode") in ("shadow", "alternating")
if (args.eval_branch != "teacher" or args.eval_hold) and not command_run:
    parser.error("--eval_branch live_a/student and --eval_hold require a latent-B checkpoint or run")
robot = task_robot(args.robot, task, dr_profile=run_args.get("dr_profile", "base"))
if args.dr_from:
    robot = transfer_dr(robot, robot if args.dr_from == "self" else get_robot(args.dr_from), args.dr_parts)
    print("pd_gain_scale on this robot:", robot.dr.pd_gain_scale)
robot, sensor_calibration = eval_sensor_profile(robot, args.eval_sensor_profile)
kin = Kinematics(robot, dev)
cmd_dim = eval_command_dim(task, run_args, args.eval_cmd_dim)
if args.causal_planner == "scheme_b" and (task != "box_carry" or cmd_dim != 10 or args.eval_hold):
    parser.error("scheme_b requires 10D box_carry commands without --eval_hold")
if args.causal_planner_noise and args.causal_planner == "none":
    parser.error("--causal_planner_noise requires scheme_b")
motion = task_motion(task, args.motion_dir or run_args.get("motion_dir"), robot, kin, dev,
                     with_commands=task == "box_carry", cmd_dim=cmd_dim, safe_yaw_cmd=args.safe_yaw_cmd,
                     split=args.eval_split)
cmd_causal_align = run_args.get("cmd_causal_align", False)
if (run_args.get("student_causal_heading", False) or cmd_causal_align) and getattr(motion, "commands", None) is not None:
    motion.commands = CommandLib(motion, motion.commands.mode_id, cmd_dim=cmd_dim,
                                 safe_yaw_cmd=args.safe_yaw_cmd, causal_yaw_cmd=True,
                                 cmd_causal_align=cmd_causal_align)
# Keep the default RewardCfg for comparable Model A/B norm_return. Training ep_ret_norm
# uses the training reward weights and can have a different normalization.
layout = XiLayout(robot, dev)
mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), layout.dim, robot.sensing,
          xi_slices=layout.slices)
selected_clips = torch.arange(len(motion.names), device=dev)
if args.zero_stands_only:
    if task != "box_carry":
        parser.error("--zero_stands_only requires box_carry")
    selected_clips = selected_clips[(motion.clip_stage == 4) & ~motion.is_recovery_stage]
    if not len(selected_clips):
        parser.error("no 05_zero_stand clips")
if args.eval_steps is not None:
    selected_clips = selected_clips[motion.clip_len[selected_clips] > args.eval_steps]
    if not len(selected_clips):
        parser.error("no clips have enough transitions for --eval_steps")
clip_names = [motion.names[i] for i in selected_clips.tolist()]
C = len(clip_names)
N = C * args.repeats
clip_of = selected_clips.repeat(args.repeats)


@torch.no_grad()
def evaluate(env: TrackingSim, ck: dict, record: str | None = None) -> dict:
    a_ = ck["args"]
    # The environment is reused in watch mode. Keep eval_default scoring independent of termination.
    mdp.sugar_termination = motion.object_state and bool(a_.get("sugar_gait", False))
    K, Hh = a_["goal_frames"], a_["hist"]
    networks.AMP_DTYPE = torch.bfloat16 if a_.get("amp", "none") == "bf16" else None
    widths = lambda key, default: tuple(int(x) for x in a_.get(key, default).split(","))  # noqa: E731
    with_commands = a_.get("student_mode") in ("shadow", "alternating")
    open_loop = with_commands and args.eval_branch == "teacher"
    physical = unified = None
    # Depth-free policies use the same contact sensor, without feeding images to the policy.
    sensor = camera if camera is not None else contact_sensor
    if motion.object_state and hasattr(sensor, "contacts"):
        carry = CarryStudentTask(mdp, robot.joint_names)
        physical = CarryPhysicalStats(carry, clip_of, audit_safety=True)
        if hasattr(motion, "scenes"):
            unified = UnifiedFiveTaskStats(carry, clip_of)
    if camera is not None:
        policy_commands = with_commands and not open_loop
        eval_cmd_dim = int(a_.get("cmd_dim", 7))
        arch = dict(v4_depth_encoder=bool(a_.get("v4_depth_encoder", False)),
                    v4_actor_layernorm=bool(a_.get("v4_actor_layernorm", False)))
        pi = TriLatentPolicy(Hh, a_.get("tri_variant", "original"), with_commands=policy_commands,
                             predict_rel_root=policy_commands and a_.get("predict_rel_root", False),
                             cmd_dim=eval_cmd_dim if policy_commands else 7, **arch).to(dev)
    else:
        pi = Policy(mdp.obs_dim, motion.goal_dim(K), robot.num_joints, hist=Hh, enc_hidden=widths("enc_hidden", "2048,1024,512,256"),
                    dec_hidden=widths("dec_hidden", "2048,1024,512,256"), **policy_kwargs(a_, robot)).to(dev)  # fmt: skip
    pi.load_state_dict(ck["teacher_pi"] if open_loop else evaluation_weights(ck, args.online))
    pi.eval()
    if motion.object_state:
        stage_names = getattr(motion, "stage_names", STAGES)
        stages = torch.tensor([stage_names.index(stage) for stage in motion.stages], device=dev)[clip_of]
        modes_seen = torch.zeros((N, len(CommandMode)), device=dev, dtype=torch.bool)
    if open_loop:
        student = TriLatentPolicy(Hh, a_["tri_variant"], with_commands=True,
                                  predict_rel_root=a_.get("predict_rel_root", False),
                                  cmd_dim=int(a_.get("cmd_dim", 7)), **arch).to(dev).eval()
        student.load_state_dict(evaluation_weights(ck, args.online))
        scale = ck["command_scale"].to(dev)
        alignment = torch.zeros((len(STAGES), 5), device=dev, dtype=torch.float64)
    depth_policy = student if open_loop else pi
    has_roi = camera is not None and getattr(depth_policy, "v4_depth_encoder", False)
    stress_gen = None
    if getattr(args, "eval_depth_stress", False):
        stress_gen = torch.Generator(device=dev).manual_seed(args.seed + 7919)
    if has_roi:
        roi_names = (*ROI_METRICS, "roi_box_vis_acc", "roi_table_vis_acc")
        roi_sum = torch.zeros(len(roi_names), device=dev, dtype=torch.float64)
        roi_count = torch.zeros_like(roi_sum)
    decoders = None
    if camera is not None and not student_branch and "decoders" in ck and (
        has_roi or (open_loop and ck.get("shadow_version", 1) >= SHADOW_VERSION) or a_.get("tri_variant") in GEOMETRY_VARIANTS
    ):
        has_command_aux = any(key.startswith("cmd_aux_head.") for key in ck["decoders"])
        decoders = ReconstructionHeads(Hh, a_["tri_variant"], with_commands=has_command_aux,
                                       v4_depth_encoder=has_roi,
                                       cmd_dim=int(a_.get("cmd_dim", 7))).to(dev).eval()
        # Event prediction is training-only. Still check every evaluation weight strictly.
        decoders.load_state_dict({k: v for k, v in ck["decoders"].items() if not k.startswith("contact_event_head.")})
        geometry_sum = torch.zeros(len(DEPTH_GEOMETRY_METRICS), device=dev, dtype=torch.float64)
        geometry_count = torch.zeros_like(geometry_sum)
    ids = torch.arange(N, device=dev)
    frames = motion.clip_start[clip_of].clone()
    if hasattr(env, "reset_eval_disturbances"):
        schedule = {}
        if args.common_disturbance_seed is not None and unified is not None and args.eval_steps is None:
            schedule["schedule_lengths"] = (unified.transitions + 1).tolist()
        env.reset_eval_disturbances(args.seed, frames=frames, common_seed=args.common_disturbance_seed, **schedule)
    else:
        env.done_eval[:] = False
        env.failed_eval[:] = False
        env.reset(ids, frames)
    friction_audit = None
    if args.eval_hand_box_friction is not None:
        original_mu = env.sim.model.geom_friction[:, :, 0].clone()
        friction_audit = apply_eval_hand_box_friction(env, args.eval_hand_box_friction)
    if camera is not None:
        camera.reset_extrinsics(ids)
    audit = None
    if hasattr(env, "reset_eval_disturbances"):
        audit = env.disturbance_audit = EvalDisturbanceAudit(env)
    clip_end = motion.clip_end[clip_of]
    native_steps = motion.clip_len[clip_of] - 1
    transitions = native_steps
    previous_cmd = None
    if unified is not None:
        unified.begin(env.state())
        transitions = unified.transitions
    ret = torch.zeros(N, device=dev)
    stage_stats = CarryStageStats(motion, N, dev, action_metrics=args.pair_details) if motion.object_state else None
    first_failure = torch.full((N,), -1, device=dev, dtype=torch.long) if args.pair_details else None
    first_bits = torch.zeros_like(first_failure) if args.pair_details else None
    sensors = None
    if camera is not None and getattr(env, "randomize", False) and args.dr_parts != "dynamics":
        dr = robot.dr
        if dr.sensor_obs_delay_prob or dr.sensor_drop_prob or dr.depth_delay_max_steps or dr.depth_hold_prob:
            sensors = DeploySensorBuffer(dr, N, pi.body_dim, dev)
    planner = None
    if getattr(args, "causal_planner", "none") == "scheme_b":
        from blinkmimic.causal_planner import SchemeBCausalPlanner
        planner = SchemeBCausalPlanner(mdp.kin, N, dev, noise=args.causal_planner_noise, seed=args.seed,
                                       approach_range_m=args.causal_approach_range_m,
                                       place_range_m=args.causal_place_range_m)
    hist = None
    with_targets = decoders is not None or planner is not None or has_roi or stress_gen is not None
    alpha_d = None
    traj = {"root_p": [], "root_quat": [], "q": [], "f": [], "alive": []}
    box_traj = {"box_pos": [], "box_quat": [], "box_linvel": [], "box_angvel": []} if stage_stats else {}
    step = 0
    while args.eval_steps is None or step < args.eval_steps:
        active = ~env.done_eval if physical is None else ~env.done_eval | physical.active
        if unified is not None or getattr(env, "common_schedule", None) is not None:
            active = step < transitions
        if not bool(active.any()):
            break
        o = env.observe()
        alive = ~env.done_eval.clone()
        obs = o[:, :pi.body_dim] if camera is not None else o
        if sensors is not None:
            fresh = env.ep_step == 0
            obs = sensors.body_step(obs, fresh)
        hist = obs[:, None].expand(-1, Hh, -1) if hist is None else torch.cat((hist[:, 1:], obs[:, None]), 1)
        if camera is not None:
            images = camera.images(with_targets=with_targets)
            targets = images[-1] if with_targets else None
            eval_img = images[0]
            if stress_gen is not None:
                eval_img = perturb_depth_v4(
                    eval_img, targets.foreground, bg_patch_prob=1., bg_patches=3,
                    hole_patch_prob=1., hole_patches=2, pixel_drop_prob=.25, jitter=True, generator=stress_gen)
        if motion.object_state:
            if planner is None:
                cmd = motion.commands.sample_cmd(env.f, train=False, eval_hold=args.eval_hold)
            else:
                targets = images[-1] if camera is not None else sensor.images(with_targets=True)[-1]
                cmd = planner.command(env, targets, sensor.contacts(),
                                      zero=env.f >= motion.commands.zero_start[clip_of],
                                      loaded=motion.scenes[clip_of, 0].bool())
                if unified is not None and previous_cmd is not None:
                    extension = unified.moving & (step >= native_steps)
                    cmd = torch.where(extension[:, None], previous_cmd, cmd)
                previous_cmd = cmd
            if with_commands:
                modes_seen |= alive[:, None] & cmd[:, 3:7].bool()
        if camera is None:
            a = pi(hist, motion.goal(env.f, K))
            raw_finite = torch.isfinite(a).all(-1)
            if physical is not None:
                a = torch.where(raw_finite[:, None], a, 0.)
            if args.pair_details and stage_stats is not None:
                stage_stats.add_commands(slice(None), a, alive)
        else:
            depth = eval_img if sensors is None else sensors.depth_step(eval_img, fresh)
            if student_branch or open_loop:
                if alpha_d is None:
                    alpha_d = init_depth_gate(cmd)
                alpha_d = step_depth_gate(alpha_d, cmd)
            if not student_branch:
                x = pi.privileged(o, motion.goal(env.f, K))
            a = torch.empty_like(env.a_prev)
            raw_finite = torch.empty_like(alive)
            for start in range(0, N, C):
                sl = slice(start, start + C)
                if student_branch:
                    a[sl], raw_finite[sl] = pi.eval_command_action(
                        hist[sl], depth[sl], cmd[sl], alive[sl], stage_stats, sl, step % 16 == 0,
                        alpha_d=alpha_d[sl], return_raw_finite=True)
                else:
                    a[sl], raw_finite[sl] = pi.eval_action(
                        hist[sl], depth[sl], x[sl], alive[sl], stage_stats, sl, step % 16 == 0, return_raw_finite=True)
            a = torch.where(raw_finite[:, None], a, 0.)
            if open_loop:
                _, latent, cosine, action, depth_cosine = command_alignment(
                    student, pi, hist, depth, cmd, x, scale, shared_depth=student.causal_carry, alpha_d=alpha_d,
                )
                batch_metrics = torch.stack((latent, cosine, action, depth_cosine, torch.ones_like(action)), -1)
                alignment.index_add_(0, stages, torch.where(alive[:, None], batch_metrics, 0.).double())
            if decoders is not None or has_roi:
                state = env.state()
                box = box_features(state, motion.scene(env.f))
                z_depth = depth_policy.encode_depth(eval_img)
                visible = targets.visible & box[:, 0].bool()
                is_place = motion.place_clips[motion.clip_id[env.f]]
            if decoders is not None:
                pred = run_mlp(decoders.depth_box_head, z_depth)
                error, valid = depth_geometry_errors(pred, box, visible, targets.table_visible, state[0][:, 2],
                    targets.ankle_height, is_place, SLAB_HZ)
                valid &= alive[:, None]
                geometry_sum += torch.where(valid, error, 0.).sum(0, dtype=torch.float64)
                geometry_count += valid.sum(0)
            if has_roi:
                raw = depth_policy.predict_roi(z_depth, probs=False)
                error, valid = roi_geometry_errors(raw, box, visible, targets.table_visible, state[0][:, 2],
                                                   is_place, SLAB_HZ)
                # The table height validity mask is also the table visibility label.
                correct = torch.stack(((raw[:, 0] > 0) == visible, (raw[:, 3] > 0) == valid[:, 4]), -1)
                values = torch.cat((error, correct.float()), -1)
                masks = torch.cat((valid, valid[:, ::3]), -1) & alive[:, None]
                roi_sum += torch.where(masks, values, 0.).sum(0, dtype=torch.float64)
                roi_count += masks.sum(0)
        step += 1
        if record:
            S = env.state()
            traj["root_p"].append(S[0].cpu()), traj["root_quat"].append(mat_to_quat(S[1]).cpu())
            traj["q"].append(S[4].cpu()), traj["f"].append(env.f.cpu()), traj["alive"].append(alive.cpu())
            if box_traj:
                for states, value in zip(box_traj.values(), (S[6], mat_to_quat(S[7]), S[8], S[9])):
                    states.append(value.cpu())
        out = env.step(a)
        if camera is not None or physical is not None:
            # The simulator only saw the safe replacement for nonfinite policy outputs.
            nonfinite_hit = alive & ~raw_finite
            env.failed_eval |= nonfinite_hit
            env.done_eval |= nonfinite_hit
            out["term"] = out["term"] | ~raw_finite
        if physical is not None:
            state = unflatten_state(out["s1"], object_state=True)
            contacts = sensor.contacts()
            physical.add(state, contacts, cmd, out["f"], action_finite=raw_finite)
            if unified is not None:
                unified.add(state, contacts, cmd, out["f"], action_finite=raw_finite)
        if args.pair_details:
            frame = out["f"] + 1 - motion.clip_start[clip_of]
            hit = alive & out["term"]
            first_failure = torch.where(hit, frame, first_failure)
            if motion.object_state:
                state = env.state()
                dest = out["f"] + 1
                cfg, terms = mdp.cfg, out["terms"]
                boxed = motion.scene(dest)[:, 0].bool()
                flags = ((state[0][:, 2] - motion.root_p[dest, 2]).abs() > cfg.term_height,
                         (state[1][:, 2, 2] - motion.root_R[dest, 2, 2]).abs() > cfg.term_tilt,
                         terms["e_root_pos"] > cfg.term_root_pos**2, terms["e_key_body_pos"] > cfg.term_body_pos**2,
                         boxed & (terms["e_box_pos"] > cfg.term_box_pos**2),
                         boxed & (terms["e_box_ori"] > cfg.term_box_ori**2))
                if camera is not None or physical is not None:
                    flags += (nonfinite_hit,)  # bit 6 preserves the six existing tracking reasons
                bits = sum(flag.long() << j for j, flag in enumerate(flags))
                first_bits = torch.where(hit, bits, first_bits)
        ret += torch.where(alive, out["r"], 0.0)
        if stage_stats:
            stage_stats.add(out, alive)
        env.f = torch.minimum(env.f, clip_end - 1)  # finished clips keep stepping; keep f+1 in range
    if friction_audit is not None:
        changed = friction_audit["geom_ids"]
        env.sim.model.geom_friction[:, changed, 0] = original_mu[:, changed]
    clip_len = motion.clip_len[clip_of]
    steps = clip_len - 1 if args.eval_steps is None else (clip_len - 1).clamp_max(args.eval_steps)
    cap = steps.float() * mdp.step_reward_limit(motion.clip_start[clip_of])
    norm = ret / cap
    norm_c = norm.view(args.repeats, C).mean(0)
    fail_c = env.failed_eval.view(args.repeats, C).float().mean(0)
    res = {
        "reward_cfg": "eval_default",
        "sugar_termination": mdp.sugar_termination,
        "safe_yaw_cmd": getattr(args, "safe_yaw_cmd", False),
        "eval_sensor_profile": args.eval_sensor_profile,
        "eval_sensor_calibration": sensor_calibration,
        "eval_hand_box_friction": args.eval_hand_box_friction,
        "eval_hand_box_friction_audit": friction_audit,
        "norm_return": norm.mean().item(),
        "norm_return_framew": (ret.sum() / cap.sum()).item(),
        "n_failed": int(env.failed_eval.sum().item()),
        "fail_rate": env.failed_eval.float().mean().item(),
        "failed": [clip_names[i] for i in (fail_c > 0).nonzero().flatten().tolist()],
        "per_clip": {clip_names[i]: round(norm_c[i].item(), 4) for i in range(C)},
        "per_clip_fail_rate": {clip_names[i]: round(fail_c[i].item(), 3) for i in range(C) if fail_c[i] > 0},
    }
    if audit is not None:
        res.update(eval_split=args.eval_split, loaded_split_counts=getattr(motion, "loaded_split_counts", {}),
                   eval_box_mass_range=args.eval_box_mass_range,
                   eval_disturbance_audit=dict(seed=args.seed, common_seed=args.common_disturbance_seed,
                                               clips=clip_names * args.repeats, **audit.summary()))
        env.disturbance_audit = None
    if unified is not None:
        res["unified_tasks"] = unified.summary(env.failed_eval)
        res.update(eval_cmd_dim=motion.commands.cmd_dim, causal_planner=getattr(args, "causal_planner", "none"),
                   causal_planner_noise=getattr(args, "causal_planner_noise", False),
                   causal_approach_range_m=getattr(args, "causal_approach_range_m", .85),
                   causal_place_range_m=getattr(args, "causal_place_range_m", .90))
    if args.eval_clutter:
        res["eval_clutter"] = True
    if stress_gen is not None:
        res["eval_depth_stress"] = True
    if has_roi:
        res["roi_metrics"] = {key: dict(samples=int(count), mean=value / count if count else None)
            for key, value, count in zip(roi_names, roi_sum.tolist(), roi_count.tolist())}
    if args.pair_details:
        res["weights"] = "online" if args.online else "deployed"
        res["evaluation_seed"] = args.seed
        res["wall_seconds"] = ck["wall_time"]
        res["successful_updates"] = ck.get("actor_updates_done")
        if motion.object_state:
            if not torch.equal(first_bits > 0, env.failed_eval):
                raise RuntimeError("evaluation failure reasons disagree with the official termination")
            res["first_failure_bits"] = dict(zip(clip_names, first_bits.view(args.repeats, C).T.tolist()))
        res["first_failure_frames"] = dict(zip(clip_names, first_failure.view(args.repeats, C).T.tolist()))
        if stage_stats is not None:
            exceeded, total = stage_stats.commands.sum(0).tolist()
            res["command_saturation"] = dict(exceeded=exceeded, total=total)
    if stage_stats:
        res["per_stage"] = stage_stats.summary(clip_ids=selected_clips if args.eval_steps or args.zero_stands_only else None,
                                               steps=args.eval_steps)
        res.update(n_clips=C, n_rollouts=N, success_rate=1 - res["fail_rate"], iteration=ck["iteration"])
    if args.eval_steps is not None:
        res.update(eval_steps=args.eval_steps, eval_branch=args.eval_branch, survival_rate=1 - res["fail_rate"],
                   excluded_short_clips=[name for name, n in zip(motion.names, motion.clip_len.tolist()) if n <= args.eval_steps])
    if with_commands:
        res.update(eval_branch=args.eval_branch, eval_hold=args.eval_hold)
        for i, stage in enumerate(stage_names):
            if stage in res["per_stage"]:
                counts = modes_seen[stages == i].sum(0).tolist()
                res["per_stage"][stage]["rollouts_by_mode"] = {mode.name: counts[mode] for mode in CommandMode}
    if physical is not None:
        if physical.audit_safety:
            res["safety_audit"] = physical.safety_summary()
        res["physical_survival_rate"] = (N - int(physical.failed.sum())) / N
        res["safety_failed"] = int(physical.safety_failed.sum())
        res["safety_survival"] = 1. - res["safety_failed"] / N
        res["nonfinite_failed"] = int(physical.nonfinite_failed.sum())
        res["loaded05"] = physical.loaded05_summary(full_rollout=args.eval_steps is None)
        res["stage0_event_taxonomy"] = physical.stage0_event_taxonomy(include_per_clip=bool(args.pair_details))
        if args.eval_steps is None:
            res["physical_success_count"] = int(physical.completed.sum())
            res["physical_success_rate"] = res["physical_success_count"] / N
            res["physical_completed_legacy_strict"] = int(physical.completed_legacy_strict.sum())
            for i, stage in enumerate(stage_names):
                if stage in res["per_stage"]:
                    row = res["per_stage"][stage]
                    row["physical_success_count"] = int(physical.completed[stages == i].sum())
                    row["physical_success_rate"] = row["physical_success_count"] / row["n_rollouts"]
    if open_loop:
        def alignment_stats(row):
            latent, cosine, action, depth_cosine, count = row.tolist()
            return dict(samples=int(count), latent_loss=latent / count, cosine=cosine / count,
                        action_rms=(action / count) ** 0.5, depth_cosine=depth_cosine / count) if count else dict(samples=0)
        res["open_loop"] = alignment_stats(alignment.sum(0))
        res["open_loop"]["per_stage"] = {stage: alignment_stats(row) for stage, row in zip(stage_names, alignment)}
    if decoders is not None:
        res["depth_geometry"] = {key: dict(samples=int(count), mean=error / count if count else None)
            for key, error, count in zip(DEPTH_GEOMETRY_METRICS, geometry_sum.tolist(), geometry_count.tolist())}
    if record:
        box_data = {}
        if stage_stats:
            box_data = {"box_scene": motion.scenes.cpu().numpy(), "ref_box_pos": motion.box_pos.cpu().numpy(),
                        "ref_box_rot": motion.box_rot.cpu().numpy(), "ref_box_linvel": motion.box_lin_vel.cpu().numpy(),
                        "ref_box_angvel": motion.box_ang_vel.cpu().numpy()}
        arrays = {k: torch.stack(v).numpy() for k, v in (traj | box_traj).items()}
        np.savez_compressed(record, names=np.array(clip_names), **arrays, **box_data,
                            ref_root_p=motion.root_p.cpu().numpy(), ref_root_R=motion.root_R.cpu().numpy(), ref_q=motion.q.cpu().numpy(),
                            clip_start=motion.clip_start[selected_clips].cpu().numpy(),
                            clip_len=motion.clip_len[selected_clips].cpu().numpy())  # fmt: skip
    return res


sim_cfg = make_sim(robot)
clutter_count = max(robot.dr.clutter_count, 6) if args.eval_clutter else None
clutter_enabled = True if args.eval_clutter else None
make_env = TrackingSim if args.eval_hand_box_friction is None else make_friction_eval_env
env = make_env(sim_cfg, N, robot, motion, mdp, dev, eval_mode=True, randomize=args.dr_from is not None,
               clutter_count=clutter_count, clutter_enabled=clutter_enabled, eval_box_mass_range=args.eval_box_mass_range,
               common_disturbances=False)
camera = contact_sensor = None
if motion.object_state or run_args.get("policy_mode") == "tri_latent":
    from blinkmimic.carry_camera import CarryCamera
    contact_sensor = CarryCamera(env, deduplicate_meshes=run_args.get("render_mesh_dedup") == "on")
    if run_args.get("policy_mode") == "tri_latent":
        camera = contact_sensor
override_suffix = "" if args.eval_sensor_profile == "default" else f"_{args.eval_sensor_profile}"
if args.eval_depth_stress:
    override_suffix += "_depth_stress"
if args.zero_stands_only:
    override_suffix += "_abcd"
if args.safe_yaw_cmd != run_args.get("safe_yaw_cmd", False):
    override_suffix += "_safe_yaw_cmd" if args.safe_yaw_cmd else "_legacy_yaw_cmd"
if args.eval_hand_box_friction is not None:
    override_suffix += f"_hand_box_{args.eval_hand_box_friction}"
if args.causal_planner != "none":
    override_suffix += "_scheme_b" + ("_noise" if args.causal_planner_noise else "")
if args.eval_cmd_dim:
    override_suffix += f"_cmd{args.eval_cmd_dim}"
if args.common_disturbance_seed is not None:
    override_suffix += f"_common{args.common_disturbance_seed}"
if args.eval_box_mass_range:
    override_suffix += "_mass%g-%g" % args.eval_box_mass_range
if args.eval_split != "train":
    override_suffix += f"_{args.eval_split}"
if ck is not None:
    res = evaluate(env, ck, args.record)
    print(json.dumps({k: v for k, v in res.items() if k != "per_clip"}, indent=1))
    if args.output:
        with open(args.output, "w") as stream:
            json.dump(res, stream, indent=1)
    elif args.record is None and (args.dr_from or args.repeats > 1 or args.eval_clutter or override_suffix):
        tag = f"dr-{args.dr_from or 'none'}{'' if args.dr_parts == 'all' else '-' + args.dr_parts}_x{args.repeats}"
        if args.eval_clutter:
            tag += "_clutter"
        json.dump(res, open(args.ckpt.replace(".pt", f"_eval_{tag}{override_suffix}.json"), "w"), indent=1)
    sys.exit(0)
eval_suffix = (f"_{args.eval_branch}_{args.eval_steps}step" if args.eval_steps is not None
               else f"_{args.eval_branch}" if args.eval_branch != "teacher" else "")
if args.eval_hold:
    eval_suffix += "_hold"
if args.eval_clutter:
    eval_suffix += "_clutter"
eval_suffix += override_suffix
out_csv = os.path.join(args.run_dir, f"eval{eval_suffix}.csv")
done = set()
if os.path.exists(out_csv):
    done = {int(l.split(",")[0]) for l in open(out_csv).read().strip().splitlines()[1:]}
else:
    open(out_csv, "w").write("iteration,train_wall_h,saved_at,eval_at,norm_return,norm_return_framew,n_failed,failed\n")
while True:
    ckpts = sorted(glob.glob(os.path.join(args.run_dir, "ckpt_*.pt")))[:: args.every]
    todo = [c for c in ckpts if int(os.path.basename(c)[5:11]) not in done]
    for c in todo:
        it = int(os.path.basename(c)[5:11])
        ck = torch.load(c, map_location="cpu", weights_only=False)
        validate_eval_branch(ck)
        if ck["args"].get("dr_profile", "base") != run_args.get("dr_profile", "base"):
            parser.error(f"{c} dr_profile differs from run configuration")
        t0 = time.time()
        res = evaluate(env, ck)
        line = f"{it},{ck['wall_time'] / 3600:.4f},{ck['saved_at']},{time.strftime('%Y-%m-%d %H:%M:%S')},{res['norm_return']:.4f},{res['norm_return_framew']:.4f},{res['n_failed']},{'|'.join(res['failed'])}\n"
        open(out_csv, "a").write(line)
        json.dump(res, open(c.replace(".pt", f"_eval{eval_suffix}.json"), "w"), indent=1)
        print(f"[eval] it {it} ({ck['wall_time'] / 3600:.2f} h): norm return {res['norm_return']:.4f}, failed {res['n_failed']}/{C} ({time.time() - t0:.0f}s)", flush=True)
        done.add(it)
    if not args.watch:
        break
    time.sleep(60)
