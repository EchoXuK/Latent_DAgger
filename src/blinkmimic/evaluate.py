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
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

import dataclasses
import re

import numpy as np
import torch

import blinkmimic.networks as networks
from blinkmimic.box_carry import task_motion, task_robot
from blinkmimic.carry_metrics import CarryStageStats
from blinkmimic.dr import XiLayout
from blinkmimic.env import TrackingSim, make_sim
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP
from blinkmimic.networks import Policy, evaluation_weights, policy_kwargs
from blinkmimic.robot import RobotSpec, get_robot
from blinkmimic.rotations import mat_to_quat
from blinkmimic.tri_latent import BODY, TriLatentPolicy, privileged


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
ck = torch.load(args.ckpt, map_location="cpu", weights_only=False) if args.ckpt else None
args_file = os.path.join(args.run_dir, "args.json")
run_args = ck["args"] if ck else {}
if ck is None and os.path.isfile(args_file):
    with open(args_file) as stream:
        run_args = json.load(stream)
task = run_args.get("task", "tracking")
robot = task_robot(args.robot, task)
if args.dr_from:
    robot = transfer_dr(robot, robot if args.dr_from == "self" else get_robot(args.dr_from), args.dr_parts)
    print("pd_gain_scale on this robot:", robot.dr.pd_gain_scale)
kin = Kinematics(robot, dev)
motion = task_motion(task, args.motion_dir or run_args.get("motion_dir"), robot, kin, dev)
mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), XiLayout(robot, dev).dim, robot.sensing)
C = len(motion.names)
N = C * args.repeats
clip_of = torch.arange(N, device=dev) % C


@torch.no_grad()
def evaluate(env: TrackingSim, ck: dict, record: str | None = None) -> dict:
    a_ = ck["args"]
    K, Hh = a_["goal_frames"], a_["hist"]
    networks.AMP_DTYPE = torch.bfloat16 if a_.get("amp", "none") == "bf16" else None
    widths = lambda key, default: tuple(int(x) for x in a_.get(key, default).split(","))  # noqa: E731
    if camera is not None:
        pi = TriLatentPolicy(Hh, a_.get("tri_variant", "original")).to(dev)
    else:
        pi = Policy(mdp.obs_dim, motion.goal_dim(K), robot.num_joints, hist=Hh, enc_hidden=widths("enc_hidden", "2048,1024,512,256"),
                    dec_hidden=widths("dec_hidden", "2048,1024,512,256"), **policy_kwargs(a_, robot)).to(dev)  # fmt: skip
    pi.load_state_dict(evaluation_weights(ck, args.online))
    pi.eval()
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
    traj = {"root_p": [], "root_quat": [], "q": [], "f": [], "alive": []}
    box_traj = {"box_pos": [], "box_quat": [], "box_linvel": [], "box_angvel": []} if stage_stats else {}
    step = 0
    while not bool(env.done_eval.all()):
        o = env.observe()
        alive = ~env.done_eval.clone()
        obs = o[:, :BODY] if camera is not None else o
        hist = obs[:, None].expand(-1, Hh, -1) if hist is None else torch.cat((hist[:, 1:], obs[:, None]), 1)
        goal = motion.goal(env.f, K)
        if camera is None:
            a = pi(hist, goal)
            if args.pair_details and stage_stats is not None:
                stage_stats.add_commands(slice(None), a, alive)
        else:
            depth = camera.images()[0]
            x = privileged(o, goal)
            a = torch.empty_like(env.a_prev)
            for start in range(0, N, C):
                sl = slice(start, start + C)
                a[sl] = pi.eval_action(hist[sl], depth[sl], x[sl], alive[sl], stage_stats, sl, step % 16 == 0)
        step += 1
        if record:
            S = env.state()
            traj["root_p"].append(S[0].cpu()), traj["root_quat"].append(mat_to_quat(S[1]).cpu())
            traj["q"].append(S[4].cpu()), traj["f"].append(env.f.cpu()), traj["alive"].append(alive.cpu())
            if box_traj:
                for states, value in zip(box_traj.values(), (S[6], mat_to_quat(S[7]), S[8], S[9])):
                    states.append(value.cpu())
        out = env.step(a)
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
    cap = (clip_len - 1).float() * mdp.step_reward_limit(motion.clip_start[clip_of])
    norm = ret / cap
    norm_c = norm.view(args.repeats, C).mean(0)
    fail_c = env.failed_eval.view(args.repeats, C).float().mean(0)
    res = {
        "norm_return": norm.mean().item(),
        "norm_return_framew": (ret.sum() / cap.sum()).item(),
        "n_failed": int(env.failed_eval.sum().item()),
        "fail_rate": env.failed_eval.float().mean().item(),
        "failed": [motion.names[i] for i in (fail_c > 0).nonzero().flatten().tolist()],
        "per_clip": {motion.names[i]: round(norm_c[i].item(), 4) for i in range(C)},
        "per_clip_fail_rate": {motion.names[i]: round(fail_c[i].item(), 3) for i in range(C) if fail_c[i] > 0},
    }
    if args.pair_details:
        res["weights"] = "online" if args.online else "deployed"
        res["evaluation_seed"] = args.seed
        res["wall_seconds"] = ck["wall_time"]
        res["successful_updates"] = ck.get("actor_updates_done")
        if motion.object_state:
            if not torch.equal(first_bits > 0, env.failed_eval):
                raise RuntimeError("evaluation failure reasons disagree with the official termination")
            res["first_failure_bits"] = dict(zip(motion.names, first_bits.view(args.repeats, C).T.tolist()))
        res["first_failure_frames"] = dict(zip(motion.names, first_failure.view(args.repeats, C).T.tolist()))
        if stage_stats is not None:
            exceeded, total = stage_stats.commands.sum(0).tolist()
            res["command_saturation"] = dict(exceeded=exceeded, total=total)
    if stage_stats:
        res["per_stage"] = stage_stats.summary()
        res.update(n_clips=C, n_rollouts=N, success_rate=1 - res["fail_rate"], iteration=ck["iteration"])
    if record:
        box_data = {}
        if stage_stats:
            box_data = {"box_scene": motion.scenes.cpu().numpy(), "ref_box_pos": motion.box_pos.cpu().numpy(),
                        "ref_box_rot": motion.box_rot.cpu().numpy(), "ref_box_linvel": motion.box_lin_vel.cpu().numpy(),
                        "ref_box_angvel": motion.box_ang_vel.cpu().numpy()}
        arrays = {k: torch.stack(v).numpy() for k, v in (traj | box_traj).items()}
        np.savez_compressed(record, names=np.array(motion.names), **arrays, **box_data,
                            ref_root_p=motion.root_p.cpu().numpy(), ref_root_R=motion.root_R.cpu().numpy(), ref_q=motion.q.cpu().numpy(),
                            clip_start=motion.clip_start.cpu().numpy(), clip_len=motion.clip_len.cpu().numpy())  # fmt: skip
    return res


sim_cfg = make_sim(robot)
env = TrackingSim(sim_cfg, N, robot, motion, mdp, dev, eval_mode=True, randomize=args.dr_from is not None)
camera = None
if run_args.get("policy_mode") == "tri_latent":
    from blinkmimic.carry_camera import CarryCamera
    camera = CarryCamera(env)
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
out_csv = os.path.join(args.run_dir, "eval.csv")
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
        t0 = time.time()
        res = evaluate(env, ck)
        line = f"{it},{ck['wall_time'] / 3600:.4f},{ck['saved_at']},{time.strftime('%Y-%m-%d %H:%M:%S')},{res['norm_return']:.4f},{res['norm_return_framew']:.4f},{res['n_failed']},{'|'.join(res['failed'])}\n"
        open(out_csv, "a").write(line)
        json.dump(res, open(c.replace(".pt", "_eval.json"), "w"), indent=1)
        print(f"[eval] it {it} ({ck['wall_time'] / 3600:.2f} h): norm return {res['norm_return']:.4f}, failed {res['n_failed']}/{C} ({time.time() - t0:.0f}s)", flush=True)
        done.add(it)
    if not args.watch:
        break
    time.sleep(60)
