"""Clean full-library teacher/student rollouts. Run from the repository root with PYTHONPATH=src."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

import blinkmimic.networks as networks
from blinkmimic.box_carry import task_motion, task_robot
from blinkmimic.carry_camera import CarryCamera
from blinkmimic.carry_task import CarryPhysicalStats, CarryStudentTask
from blinkmimic.cmd_gen import CommandLib
from blinkmimic.dr import XiLayout
from blinkmimic.env import TrackingSim, make_sim
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP, flatten_state, unflatten_state
from blinkmimic.networks import evaluation_weights
from blinkmimic.rotations import init_causal_yaw_u, causal_safe_yaw_step
from blinkmimic.tri_latent import TriLatentPolicy, init_depth_gate, step_depth_gate

LIB = Path("box_carry_three_stage_v2/augmented_zero_stand_v2")
WEIGHTS = dict(teacher="logs/teacher_joint16_v2_s0/full_I008000.pt",
               student="logs/alternating_p2_deploy_v2_r3_s0/ckpt_008500.pt")
DEV = "cuda:0"
FEEDBACK = dict(k_xy=1.5, k_yaw=1.5, max_xy=.30, max_yaw=.50)


def correct(cmd, xy, H, target_xy, target_H):
    # An external pose controller. The policy still receives only the usual ten channels.
    c = FEEDBACK
    error = (H[:, :2, :2].mT @ (target_xy - xy).unsqueeze(-1)).squeeze(-1)
    delta = c["k_xy"] * error
    delta *= (c["max_xy"] / delta.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp_max(1.)
    rot = H.mT @ target_H
    angle = torch.atan2(rot[:, 1, 0], rot[:, 0, 0])
    adjusted = cmd.clone()
    adjusted[:, :2] += delta
    adjusted[:, 2] += (angle * c["k_yaw"]).clamp(-c["max_yaw"], c["max_yaw"])
    return adjusted


def prepare(out):
    args = {}
    policies = {}
    for label, path in WEIGHTS.items():
        ck = torch.load(path, map_location="cpu", weights_only=False)
        a = args[label] = ck["args"]
        student = label == "student"
        assert a["dr_profile"] == "deploy_v1" and a["render_mesh_dedup"] == "on"
        assert a["policy_mode"] == "tri_latent" and a["hist"] == 10
        pi = TriLatentPolicy(a["hist"], a["tri_variant"], with_commands=student,
                             predict_rel_root=student and a.get("predict_rel_root", False),
                             cmd_dim=a["cmd_dim"] if student else 7).to(DEV)
        pi.load_state_dict(evaluation_weights(ck))
        policies[label] = pi.eval()
        print(label, path, ck["iteration"], a["tri_variant"], a["amp"], "loaded")
        del ck
    a = args["student"]
    assert a["cmd_dim"] == 10 and a["student_causal_heading"] and a["student_track_term"]
    assert list(a["student_local_term_mask"]) == [False, True, False, True, False]
    assert a["approach_tilt_mode"] == a["place_tilt_mode"] == "fixed"
    robot = task_robot("g1", "box_carry", dr_profile=a["dr_profile"])
    kin = Kinematics(robot, DEV)
    m = task_motion("box_carry", str(LIB), robot, kin, DEV, with_commands=True, cmd_dim=10,
                    safe_yaw_cmd=False, split="all")
    m.commands = CommandLib(m, m.commands.mode_id, cmd_dim=10, safe_yaw_cmd=True, causal_yaw_cmd=True)
    layout = XiLayout(robot, DEV)
    mdp = MDP(kin, m, torch.tensor(robot.default_joint_pos_list(), device=DEV), layout.dim, robot.sensing,
              xi_slices=layout.slices)
    with (LIB / "manifest.csv").open() as stream:
        rows = sorted(csv.DictReader(stream), key=lambda r: (r["stage"], r["clip_npz"]))
    assert len(rows) == len(m.names) == 1062 and len(set(m.names)) == len(rows)
    assert [r["stage"] + "/" + Path(r["clip_npz"]).stem for r in rows] == m.names
    print("Library", m.loaded_split_counts, m.num_frames, int(m.clip_len.max()), "frames")
    metadata = dict(weights=WEIGHTS, library=str(LIB), seed=0, feedback=FEEDBACK, joint_names=list(robot.joint_names),
                    clips=m.names, reference_paths=[r["clip_npz"] for r in rows],
                    student_local_term_mask=a["student_local_term_mask"], thresholds=vars(mdp.cfg),
                    sugar_termination={k: bool(v.get("sugar_gait", False)) for k, v in args.items()})
    (out / "setup.json").write_text(json.dumps(metadata, indent=2))
    f = torch.arange(m.num_frames, device=DEV)
    np.savez(out / "reference.npz", state=flatten_state(m.ref_state(f)).cpu().numpy(),
             yaw=m.causal_yaw[:, :2, 0].cpu().numpy(), commands=m.commands.sample_cmd(f, train=False).cpu().numpy(),
             start=m.clip_start.cpu().numpy(), length=m.clip_len.cpu().numpy(), scene=m.scenes.cpu().numpy(),
             **m.table_meta.arrays())
    print("Saved reference. Building simulation.")
    env = TrackingSim(make_sim(robot), len(rows), robot, m, mdp, DEV, eval_mode=True, randomize=False)
    camera = CarryCamera(env, deduplicate_meshes=True)
    print("Clean eval", env.N, "worlds. randomize", env.randomize, "reset_noise", env.reset_noise,
          "delayed_action", env.delayed_action, "device", torch.cuda.get_device_name())
    return env, camera, CarryStudentTask(mdp, robot.joint_names), args, policies


def training_rule(task, state, dest, strict, cmd, heading, a):
    m = task.mdp.motion
    clip = m.clip_id[dest]
    failure = task.failure(state, m.scene(dest), cmd[:, 3:7].argmax(-1), task.recovery_clips[clip],
                           stage=m.clip_stage[clip], ref_rzz=m.root_R[dest, 2, 2],
                           approach_tilt_mode=a["approach_tilt_mode"], approach_tilt_margin=a["approach_tilt_margin"],
                           place_tilt_mode=a["place_tilt_mode"], place_tilt_margin=a["place_tilt_margin"])
    tracking = task.student_tracking(state, dest, strict, a["student_local_term_mask"], soft=False, cmd=cmd,
                                     keep_local_safety=a["student_keep_local_safety"], causal_heading=heading,
                                     ref_heading=m.causal_yaw[dest])
    return failure, tracking


def rollout(out, label, env, camera, task, args, policies):
    m = env.motion
    teacher = label == "teacher"
    key = "teacher" if teacher else "student"
    pi, a = policies[key], args[key]
    # The teacher and the two student rollouts share one simulator and its default reward.
    task.mdp.sugar_termination = bool(a.get("sugar_gait", False))
    networks.AMP_DTYPE = torch.bfloat16 if a["amp"] == "bf16" else None
    ids = torch.arange(env.N, device=DEV)
    env.reset_eval_disturbances(0, frames=m.clip_start)
    camera.reset_extrinsics(ids)
    physical = CarryPhysicalStats(task, ids)
    n = m.num_frames
    # Only write valid frame indices. Each finished world gets its own discard slot.
    def buf(width, dtype=torch.float32):
        return torch.zeros((n + env.N, width), device=DEV, dtype=dtype)
    state, yaw, act, cmdlog, contact, flags = buf(84), buf(2), buf(29), buf(10), buf(4, torch.bool), buf(9, torch.bool)
    initial = env.state()
    state[m.clip_start] = flatten_state(initial)
    H, u = causal_safe_yaw_step(initial[1], init_causal_yaw_u(initial[1]))
    yaw[m.clip_start] = H[:, :2, 0]
    first = torch.full((env.N, 3), -1, device=DEV, dtype=torch.int64)
    hist = gate = None
    t0 = time.monotonic()
    for step in range(int(m.clip_len.max()) - 1):
        live = step + 1 < m.clip_len
        obs = env.observe()
        body = obs[:, :pi.body_dim]
        hist = (body[:, None].expand(-1, a["hist"], -1) if hist is None
                else torch.cat((hist[:, 1:], body[:, None]), 1))
        depth = camera.images(with_targets=False)[0]
        cmd = m.commands.sample_cmd(env.f, train=False)
        if label == "corrected":
            cmd = correct(cmd, env.state()[0][:, :2], H, m.root_p[env.f, :2], m.causal_yaw[env.f])
        if teacher:
            x = pi.privileged(obs, m.goal(env.f, a["goal_frames"]))
            action, finite = pi.eval_action(hist, depth, x, live, None, slice(None), False, return_raw_finite=True)
        else:
            gate = step_depth_gate(init_depth_gate(cmd) if gate is None else gate, cmd)
            action, finite = pi.eval_command_action(hist, depth, cmd, live, None, slice(None), False,
                                                     alpha_d=gate, return_raw_finite=True)
        result = env.step(torch.where(finite[:, None], action, 0.))
        dest = result["f"] + 1
        next_state = env.state()
        H, u = causal_safe_yaw_step(next_state[1], u)
        contacts = camera.contacts()
        physical.add(unflatten_state(result["s1"], object_state=True), contacts, cmd, result["f"], action_finite=finite)
        bad = ~finite | ~torch.isfinite(result["s1"]).all(-1)
        strict = result["term"] | bad
        if label == "student":
            fail, track = training_rule(task, next_state, dest, strict, cmd, H, a)
        else:
            fail = track = torch.zeros_like(strict)
        hit = torch.stack((strict, physical.safety_failed, fail | track | bad), -1)
        first = torch.where(live[:, None] & (first < 0) & hit, step + 1, first)
        at = torch.where(live, dest, n + ids)
        state[at], yaw[at], act[at], cmdlog[at] = result["s1"], H[:, :2, 0], result["a"], cmd
        contact[at] = contacts
        flags[at] = torch.stack((strict, physical.safety_failed, fail, track, bad, physical.failed,
                                 physical.sustained_lost_grip, physical.dual_hand_detach_failed,
                                 physical.box_slip_drop_failed), -1)
        env.f = torch.minimum(env.f, m.clip_end - 1)
        if step == 0 or (step + 1) % 250 == 0:
            print(label, step + 1, "worlds", int(live.sum()), "first stops (strict/safety/train)",
                  (first >= 0).sum(0).tolist(), "elapsed", round(time.monotonic()-t0, 1), "s",
                  "GPU peak", round(torch.cuda.max_memory_allocated()/1e9, 2), "GB")
    assert (first[:, 1] >= 0).equal(physical.safety_failed)
    print(label, "end", (first >= 0).sum(0).tolist(), "physical completions", int(physical.completed.sum()),
          "nonfinite", int(flags[:n, 4].sum()))
    values = dict(state=state, yaw=yaw, action=act, cmd=cmdlog, contact=contact, flags=flags)
    np.savez(out / (label+".npz"), **{k: v[:n].cpu().numpy() for k,v in values.items()},
             first=first.cpu().numpy(), completed=physical.completed.cpu().numpy())


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--runs", nargs="+", choices=["teacher","student","corrected"],
                        default=["student","teacher","corrected"])
    opts = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(0)
    opts.out.mkdir(parents=True, exist_ok=True)
    setup = prepare(opts.out)
    for label in opts.runs:
        rollout(opts.out, label, *setup)


if __name__ == "__main__":
    main()
