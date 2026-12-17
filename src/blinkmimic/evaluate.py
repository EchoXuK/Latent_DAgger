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
parser.add_argument("--every", type=int, default=1, help="evaluate every n-th checkpoint")
parser.add_argument("--dr_from", type=str, default=None, help="evaluate under this robot's training randomization ('self': own)")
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
args = parser.parse_args()
if args.eval_steps is not None and args.eval_steps < 1:
    parser.error("--eval_steps must be positive")

import dataclasses
import re

import numpy as np
import torch

import blinkmimic.networks as networks
from blinkmimic.box_carry import STAGES, TABLE_HALF_SIZE, box_features, task_motion, task_robot
from blinkmimic.carry_metrics import CarryStageStats
from blinkmimic.carry_task import CarryPhysicalStats, CarryStudentTask
from blinkmimic.cmd_gen import CommandMode
from blinkmimic.dr import XiLayout
from blinkmimic.env import TrackingSim, make_sim
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP, unflatten_state
from blinkmimic.networks import Policy, evaluation_weights, policy_kwargs, run_mlp
from blinkmimic.robot import RobotSpec, get_robot
from blinkmimic.rotations import mat_to_quat
from blinkmimic.tri_latent import (
    DEPTH_GEOMETRY_METRICS, GEOMETRY_VARIANTS, SHADOW_VERSION, ReconstructionHeads, TriLatentPolicy, command_alignment,
    depth_geometry_errors, init_depth_gate, step_depth_gate,
)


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
student_branch = args.eval_branch == "student"
command_run = run_args.get("student_mode") in ("shadow", "alternating")
if (args.eval_branch != "teacher" or args.eval_hold) and not command_run:
    parser.error("--eval_branch live_a/student and --eval_hold require a latent-B checkpoint or run")
robot = task_robot(args.robot, task)
if args.dr_from:
    robot = transfer_dr(robot, robot if args.dr_from == "self" else get_robot(args.dr_from), args.dr_parts)
    print("pd_gain_scale on this robot:", robot.dr.pd_gain_scale)
kin = Kinematics(robot, dev)
cmd_dim = int(run_args.get("cmd_dim", 7))
motion = task_motion(task, args.motion_dir or run_args.get("motion_dir"), robot, kin, dev,
                     with_commands=command_run, cmd_dim=cmd_dim)
# Keep the default RewardCfg for comparable Model A/B norm_return. Training ep_ret_norm
# uses the training reward weights and can have a different normalization.
mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), XiLayout(robot, dev).dim, robot.sensing)
selected_clips = torch.arange(len(motion.names), device=dev)
if args.eval_steps is not None:
    selected_clips = selected_clips[motion.clip_len > args.eval_steps]
    if not len(selected_clips):
        parser.error("no clips have enough transitions for --eval_steps")
clip_names = [motion.names[i] for i in selected_clips.tolist()]
C = len(clip_names)
N = C * args.repeats
clip_of = selected_clips.repeat(args.repeats)


@torch.no_grad()
def evaluate(env: TrackingSim, ck: dict, record: str | None = None) -> dict:
    a_ = ck["args"]
    K, Hh = a_["goal_frames"], a_["hist"]
    networks.AMP_DTYPE = torch.bfloat16 if a_.get("amp", "none") == "bf16" else None
    widths = lambda key, default: tuple(int(x) for x in a_.get(key, default).split(","))  # noqa: E731
    with_commands = a_.get("student_mode") in ("shadow", "alternating")
    open_loop = with_commands and args.eval_branch == "teacher"
    physical = CarryPhysicalStats(CarryStudentTask(mdp, robot.joint_names), clip_of) if student_branch and with_commands else None
    if camera is not None:
        policy_commands = with_commands and not open_loop
        eval_cmd_dim = int(a_.get("cmd_dim", 7))
        pi = TriLatentPolicy(Hh, a_.get("tri_variant", "original"), with_commands=policy_commands,
                             predict_rel_root=policy_commands and a_.get("predict_rel_root", False),
                             cmd_dim=eval_cmd_dim if policy_commands else 7).to(dev)
    else:
        pi = Policy(mdp.obs_dim, motion.goal_dim(K), robot.num_joints, hist=Hh, enc_hidden=widths("enc_hidden", "2048,1024,512,256"),
                    dec_hidden=widths("dec_hidden", "2048,1024,512,256"), **policy_kwargs(a_, robot)).to(dev)  # fmt: skip
    pi.load_state_dict(ck["teacher_pi"] if open_loop else evaluation_weights(ck, args.online))
    pi.eval()
    if with_commands:
        stages = torch.tensor([STAGES.index(stage) for stage in motion.stages], device=dev)[clip_of]
        modes_seen = torch.zeros((N, len(CommandMode)), device=dev, dtype=torch.bool)
    if open_loop:
        student = TriLatentPolicy(Hh, a_["tri_variant"], with_commands=True,
                                  predict_rel_root=a_.get("predict_rel_root", False),
                                  cmd_dim=int(a_.get("cmd_dim", 7))).to(dev).eval()
        student.load_state_dict(evaluation_weights(ck, args.online))
        scale = ck["command_scale"].to(dev)
        alignment = torch.zeros((len(STAGES), 5), device=dev, dtype=torch.float64)
    decoders = None
    if camera is not None and not student_branch and "decoders" in ck and (
        (open_loop and ck.get("shadow_version", 1) >= SHADOW_VERSION) or a_.get("tri_variant") in GEOMETRY_VARIANTS
    ):
        has_command_aux = any(key.startswith("cmd_aux_head.") for key in ck["decoders"])
        decoders = ReconstructionHeads(Hh, a_["tri_variant"], with_commands=has_command_aux,
                                       cmd_dim=int(a_.get("cmd_dim", 7))).to(dev).eval()
        decoders.load_state_dict(ck["decoders"])
        depth_policy = student if open_loop else pi
        geometry_sum = torch.zeros(len(DEPTH_GEOMETRY_METRICS), device=dev, dtype=torch.float64)
        geometry_count = torch.zeros_like(geometry_sum)
    ids = torch.arange(N, device=dev)
    env.done_eval[:] = False
    env.failed_eval[:] = False
    if args.pair_details:
        torch.manual_seed(args.seed)
    env.reset(ids, motion.clip_start[clip_of].clone())
    clip_end = motion.clip_end[clip_of]
    ret = torch.zeros(N, device=dev)
    stage_stats = CarryStageStats(motion, N, dev, action_metrics=args.pair_details) if motion.object_state else None
    first_failure = torch.full((N,), -1, device=dev, dtype=torch.long) if args.pair_details else None
    first_bits = torch.zeros_like(first_failure) if args.pair_details else None
    hist = None
    alpha_d = None
    traj = {"root_p": [], "root_quat": [], "q": [], "f": [], "alive": []}
    box_traj = {"box_pos": [], "box_quat": [], "box_linvel": [], "box_angvel": []} if stage_stats else {}
    step = 0
    while args.eval_steps is None or step < args.eval_steps:
        active = ~env.done_eval if physical is None else ~env.done_eval | physical.active
        if not bool(active.any()):
            break
        o = env.observe()
        alive = ~env.done_eval.clone()
        obs = o[:, :pi.body_dim] if camera is not None else o
        hist = obs[:, None].expand(-1, Hh, -1) if hist is None else torch.cat((hist[:, 1:], obs[:, None]), 1)
        if camera is None:
            a = pi(hist, motion.goal(env.f, K))
            if args.pair_details and stage_stats is not None:
                stage_stats.add_commands(slice(None), a, alive)
        else:
            images = camera.images(with_targets=decoders is not None)
            depth = images[0]
            if student_branch or open_loop:
                cmd = motion.commands.sample_cmd(env.f, train=False, eval_hold=args.eval_hold)
                modes_seen |= alive[:, None] & cmd[:, 3:7].bool()
            if student_branch:
                if alpha_d is None:
                    alpha_d = init_depth_gate(cmd)
                alpha_d = step_depth_gate(alpha_d, cmd)
            if not student_branch:
                x = pi.privileged(o, motion.goal(env.f, K))
            a = torch.empty_like(env.a_prev)
            for start in range(0, N, C):
                sl = slice(start, start + C)
                if student_branch:
                    a[sl] = pi.eval_command_action(hist[sl], depth[sl], cmd[sl], alive[sl], stage_stats, sl, step % 16 == 0,
                                                   alpha_d=alpha_d[sl])
                else:
                    a[sl] = pi.eval_action(hist[sl], depth[sl], x[sl], alive[sl], stage_stats, sl, step % 16 == 0)
            if open_loop:
                _, latent, cosine, action, depth_cosine = command_alignment(student, pi, hist, depth, cmd, x, scale,
                                                                           shared_depth=student.causal_carry)
                batch_metrics = torch.stack((latent, cosine, action, depth_cosine, torch.ones_like(action)), -1)
                alignment.index_add_(0, stages, torch.where(alive[:, None], batch_metrics, 0.).double())
            if decoders is not None:
                targets = images[-1]
                state = env.state()
                box = box_features(state, motion.scene(env.f))
                pred = run_mlp(decoders.depth_box_head, depth_policy.encode_depth(depth))
                visible = targets.visible & box[:, 0].bool()
                error, valid = depth_geometry_errors(pred, box, visible, targets.table_visible, state[0][:, 2],
                    targets.ankle_height, motion.place_clips[motion.clip_id[env.f]], TABLE_HALF_SIZE[2])
                valid &= alive[:, None]
                geometry_sum += torch.where(valid, error, 0.).sum(0, dtype=torch.float64)
                geometry_count += valid.sum(0)
        step += 1
        if record:
            S = env.state()
            traj["root_p"].append(S[0].cpu()), traj["root_quat"].append(mat_to_quat(S[1]).cpu())
            traj["q"].append(S[4].cpu()), traj["f"].append(env.f.cpu()), traj["alive"].append(alive.cpu())
            if box_traj:
                for states, value in zip(box_traj.values(), (S[6], mat_to_quat(S[7]), S[8], S[9])):
                    states.append(value.cpu())
        out = env.step(a)
        if physical is not None:
            physical.add(unflatten_state(out["s1"], object_state=True), camera.contacts(), cmd, out["f"])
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
                bits = sum(flag.long() << j for j, flag in enumerate(flags))
                first_bits = torch.where(hit, bits, first_bits)
        ret += torch.where(alive, out["r"], 0.0)
        if stage_stats:
            stage_stats.add(out, alive)
        env.f = torch.minimum(env.f, clip_end - 1)  # finished clips keep stepping; keep f+1 in range
    clip_len = motion.clip_len[clip_of]
    steps = clip_len - 1 if args.eval_steps is None else (clip_len - 1).clamp_max(args.eval_steps)
    cap = steps.float() * mdp.step_reward_limit(motion.clip_start[clip_of])
    norm = ret / cap
    norm_c = norm.view(args.repeats, C).mean(0)
    fail_c = env.failed_eval.view(args.repeats, C).float().mean(0)
    res = {
        "reward_cfg": "eval_default",
        "norm_return": norm.mean().item(),
        "norm_return_framew": (ret.sum() / cap.sum()).item(),
        "n_failed": int(env.failed_eval.sum().item()),
        "fail_rate": env.failed_eval.float().mean().item(),
        "failed": [clip_names[i] for i in (fail_c > 0).nonzero().flatten().tolist()],
        "per_clip": {clip_names[i]: round(norm_c[i].item(), 4) for i in range(C)},
        "per_clip_fail_rate": {clip_names[i]: round(fail_c[i].item(), 3) for i in range(C) if fail_c[i] > 0},
    }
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
        res["per_stage"] = stage_stats.summary(clip_ids=selected_clips if args.eval_steps else None, steps=args.eval_steps)
        res.update(n_clips=C, n_rollouts=N, success_rate=1 - res["fail_rate"], iteration=ck["iteration"])
    if args.eval_steps is not None:
        res.update(eval_steps=args.eval_steps, eval_branch=args.eval_branch, survival_rate=1 - res["fail_rate"],
                   excluded_short_clips=[name for name, n in zip(motion.names, motion.clip_len.tolist()) if n <= args.eval_steps])
    if with_commands:
        res.update(eval_branch=args.eval_branch, eval_hold=args.eval_hold)
        for i, stage in enumerate(STAGES):
            if stage in res["per_stage"]:
                counts = modes_seen[stages == i].sum(0).tolist()
                res["per_stage"][stage]["rollouts_by_mode"] = {mode.name: counts[mode] for mode in CommandMode}
    if physical is not None:
        res["physical_survival_rate"] = (N - int(physical.failed.sum())) / N
        if args.eval_steps is None:
            res["physical_success_count"] = int(physical.completed.sum())
            res["physical_success_rate"] = res["physical_success_count"] / N
            for i, stage in enumerate(STAGES):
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
        res["open_loop"]["per_stage"] = {stage: alignment_stats(row) for stage, row in zip(STAGES, alignment)}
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
env = TrackingSim(sim_cfg, N, robot, motion, mdp, dev, eval_mode=True, randomize=args.dr_from is not None)
camera = None
if run_args.get("policy_mode") == "tri_latent":
    from blinkmimic.carry_camera import CarryCamera
    camera = CarryCamera(env, deduplicate_meshes=run_args.get("render_mesh_dedup") == "on")
if ck is not None:
    res = evaluate(env, ck, args.record)
    print(json.dumps({k: v for k, v in res.items() if k != "per_clip"}, indent=1))
    if args.output:
        with open(args.output, "w") as stream:
            json.dump(res, stream, indent=1)
    elif args.record is None and (args.dr_from or args.repeats > 1):
        tag = f"dr-{args.dr_from or 'none'}{'' if args.dr_parts == 'all' else '-' + args.dr_parts}_x{args.repeats}"
        json.dump(res, open(args.ckpt.replace(".pt", f"_eval_{tag}.json"), "w"), indent=1)
    sys.exit(0)
eval_suffix = (f"_{args.eval_branch}_{args.eval_steps}step" if args.eval_steps is not None
               else f"_{args.eval_branch}" if args.eval_branch != "teacher" else "")
if args.eval_hold:
    eval_suffix += "_hold"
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
