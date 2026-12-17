"""Read-only closed-loop diagnostics of P2 on the full carry-move stratum.

Run with PYTHONPATH=src. XY, yaw and latent substitutions use simulation
ground truth. The gyro probes use only proprioception and operator commands.
No modified mode is an official score of the original student.
"""
import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import torch

from blinkmimic import networks
from blinkmimic.box_carry import STAGES, task_motion, task_robot
from blinkmimic.carry_gate import LONG_CLIPS, CarryGateProbe
from blinkmimic.dr import XiLayout
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP
from blinkmimic.motion import CONTROL_DT
from blinkmimic.rotations import mv3, yaw_mat
from blinkmimic.tri_latent import TriLatentPolicy, step_depth_gate, student_depth

MODES = ("base", "repeat", "xy", "yaw", "xy_yaw", "true_rel", "true_z", "live_a",
         "vel40", "post10", "hold", "vel10", "online", "gyro", "gyro_repeat", "gyro_bias", "gyro_hold",
         "sync", "sync_repeat", "sync_bias", "sync_hold")
MEASURES = ("root_xy_m", "yaw_rad", "box_m", "box_xy_m", "box_z_m", "relative_m",
            "box_angle_rad", "root_projection_m", "heading_projection_m", "local_projection_m")
TICKS = (50, 100, 200, 400, 800, 1200)


def rate_feedback(body, cmd, accumulated, *, bias=0.):
    """One scalar of memory, reset at clip start. No index into reference data.

    Project gyro onto world vertical using negative projected gravity.
    A rectangular integral approximates turning error, not the Euler yaw.
    Bias is injected only into this extra integrator for a sensitivity test.
    """
    vertical = -(body[:, 58:61] * body[:, 61:64]).sum(-1) + bias
    accumulated.add_((cmd[:, 2] - vertical) * CONTROL_DT).clamp_(-.4, .4)
    corrected = cmd.clone()
    corrected[:, 2] += accumulated  # gain 1/s
    return corrected


def aligned_feedback(history, cmd, rates, accumulated, *, bias=0.):
    """Compare the command at t-7 to measured vertical rates over [t-7, t]."""
    rates.copy_(torch.cat((rates[:, 1:], cmd[:, 2:3]), -1))
    measured = -(history[:, -8:, 58:61] * history[:, -8:, 61:64]).sum(-1).mean(-1) + bias
    delta = torch.where(rates[:, 0].isfinite(), rates[:, 0] - measured, 0.)
    accumulated.add_(delta * CONTROL_DT).clamp_(-.4, .4)
    corrected = cmd.clone()
    corrected[:, 2] += accumulated
    return corrected


class AuditProbe(CarryGateProbe):
    """Retain the official dynamics, camera, resets, completion and tracking rules."""

    def _initialize(self, policy):
        super()._initialize(policy)
        n = len(self.worlds)
        self.last = self.actions.new_zeros((n, len(MEASURES)))
        self.flags = self.worlds.new_zeros(n)
        self.cross = self.worlds.new_full((n, 3), -1)
        self.snapshots = self.actions.new_full((n, len(TICKS), 2), -1.)
        self.ticks = self.worlds.new_tensor(TICKS)
        self.bounds = self.actions.new_tensor([.09, .16, .20])
        self.accumulated = self.actions.new_zeros(n)
        self.rates = self.actions.new_empty(n, 8)

    def _predict(self, policy, *, deploy, alignment):
        if self.mode in ("base", "repeat", "online"):
            return super()._predict(policy, deploy=deploy, alignment=alignment)
        env, m, f = self.env, self.motion, self.env.f
        obs = env.observe()
        self.history.copy_(torch.cat((self.history[:, 1:], obs[:, None, :policy.body_dim]), dim=1))
        depth = self.camera.eval_depth()
        cmd = m.commands.sample_cmd(f, train=False)
        if self.mode in ("vel40", "vel10", "post10", "hold", "gyro_hold", "sync_hold"):
            held = m.commands.sample_cmd(f, train=False, eval_hold=True)
            if self.mode == "vel10":  # 02 has a single mode for the entire clip
                start = m.clip_start[m.clip_id[f]]
                held = m.commands.sample_cmd(f - (f - start) % 10, train=False)
            if self.mode != "post10":
                cmd[:, :3] = held[:, :3]
            if self.mode in ("post10", "hold", "gyro_hold", "sync_hold"):
                cmd[:, 7:] = held[:, 7:]
        if self.mode.startswith("gyro"):
            cmd = rate_feedback(obs[:, :93], cmd, self.accumulated, bias=.02 if self.mode == "gyro_bias" else 0.)
        if self.mode.startswith("sync"):
            # Only the CARRY_MOVE bit can enable accumulation. Rewarm after mode changes.
            carry = cmd[:, 5] > .5
            self.accumulated.masked_fill_(~carry, 0.)
            self.rates.masked_fill_(~carry[:, None], float("nan"))
            cmd = aligned_feedback(self.history[:, :, :93], cmd, self.rates, self.accumulated,
                                   bias=.02 if self.mode == "sync_bias" else 0.)
            self.rates.masked_fill_(~carry[:, None], float("nan"))
        if self.mode in ("xy", "yaw", "xy_yaw"):
            p, rot = env.state()[:2]
            inv = yaw_mat(rot).transpose(-1, -2)
            if self.mode != "yaw":
                delta = mv3(inv, m.root_p[f] - p)
                cmd[:, :2] += delta[:, :2].clamp(-.2, .2)
            if self.mode != "xy":
                rel = inv @ yaw_mat(m.root_R[f])
                angle = torch.atan2(rel[:, 1, 0], rel[:, 0, 0])
                cmd[:, 2] += angle.clamp(-.4, .4)
        self.alpha.copy_(step_depth_gate(self.alpha, cmd))
        self.commands.copy_(cmd)
        if self.mode in ("true_rel", "true_z", "live_a"):
            z_d = student_depth(policy.encode_depth(depth), cmd, self.alpha)
            # Change just the input to the shared Actor. Keep the student's relative
            # rotation estimate conditioned on z_B even when feeding z_A to the Actor.
            z_b = policy.encode_cmd(self.history, z_d, cmd)
            body = policy.student_actor_body(self.history, z_b) if self.mode == "true_z" else self.history
            z = z_b
            if self.mode != "true_rel":
                z = policy.encode_priv(policy.privileged(obs, self.goal(f, self.goal_frames)))
            action = policy.actor_from_priv(body, z_d, z).clamp(-20, 20)
        else:
            action = policy.forward_deploy(self.history, depth, cmd, self.alpha)
        self.actions.copy_(action)
        env._obs = None

    def _score(self, state, frame, action, previous):
        if self.full:
            return super()._score(state, frame, action, previous)
        m, cfg = self.motion, self.mdp.cfg
        root, body, box, ori = self.mdp._carry_termination_errors(state, frame, None)
        terms = dict(e_root_pos=root, e_key_body_pos=body, e_box_pos=box, e_box_ori=ori)
        term = self.mdp.termination(state, frame, terms=terms)
        p, rot, b = state[0], state[1], state[6]
        rp, rr, rb = m.root_p[frame], m.root_R[frame], m.box_pos[frame]
        flags = ((p[:, 2] - rp[:, 2]).abs() > cfg.term_height,
                 (rot[:, 2, 2] - rr[:, 2, 2]).abs() > cfg.term_tilt,
                 root > cfg.term_root_pos**2, body > cfg.term_body_pos**2,
                 box > cfg.term_box_pos**2, ori > cfg.term_box_ori**2)
        bits = sum(flag.long() << i for i, flag in enumerate(flags))
        # Decompose the world error exactly into root translation, rotation of
        # the reference lever arm, and residual box motion in the heading frame.
        h = yaw_mat(rot) @ yaw_mat(rr).transpose(-1, -2)
        translated = p - rp
        rotated = mv3(h, rb - rp) - (rb - rp)
        delta = b - rb
        local = delta - translated - rotated
        direction = delta / box.sqrt()[:, None].clamp_min(1e-8)
        projections = [(part * direction).sum(-1) for part in (translated, rotated, local)]
        values = torch.stack(((p - rp)[:, :2].norm(dim=-1), torch.atan2(h[:, 1, 0], h[:, 0, 0]).abs(),
                              box.sqrt(), delta[:, :2].norm(dim=-1), delta[:, 2].abs(), local.norm(dim=-1),
                              ori.sqrt(), *projections), -1)
        alive = ~self.env.done_eval
        step = self.env.ep_step + 1
        self.last.copy_(torch.where(alive[:, None], values, self.last))
        self.flags.copy_(torch.where(alive, bits, self.flags))
        crossed = alive[:, None] & (values[:, 2:3] > self.bounds) & (self.cross < 0)
        self.cross.copy_(torch.where(crossed, step[:, None], self.cross))
        save = alive[:, None] & (step[:, None] == self.ticks)
        self.snapshots.copy_(torch.where(save[..., None], values[:, None, :3:2], self.snapshots))
        return torch.zeros_like(root), term, None

    def prepare(self, mode, full):
        self.mode, self.full = mode, full
        self.accumulated.zero_()
        self.rates.fill_(float("nan"))
        self.graphs.clear()  # predict graph depends on intervention; dynamics are identical
        self.last.zero_()
        self.flags.zero_()
        self.cross.fill_(-1)
        self.snapshots.fill_(-1.)

    def audit(self, pi, clips, mode, output):
        self.prepare(mode, False)
        torch.manual_seed(0)
        n = len(clips)
        steps = int(self.motion.clip_len[clips].max()) - 1
        self._run_chunks([(clips, steps)], defaultdict(float), pi, True, False, None, None, 32, None)
        assert self.env.done_eval.all() and not self.physical.active.any()
        assert (self.env.failed_eval == (self.flags != 0)).all()
        assert self.last.isfinite().all()
        assert torch.allclose(self.last[:, -3:].sum(-1), self.last[:, 2], atol=1e-5)
        t = ~self.env.failed_eval
        p = self.physical.completed
        meta = torch.stack((clips, self.motion.clip_len[clips], t, p, ~self.physical.failed, self.flags,
                            torch.where(t, -1, self.tracking_failed)), dim=1)
        fields = ["clip_id", "length", "track", "physical", "survival", "bits", "failure_step",
                  "box09_step", "box16_step", "box20_step", *MEASURES]
        fields += [f"{key}_{tick}" for tick in TICKS for key in ("root_xy_m", "box_m")]
        nums = torch.cat((self.last, self.snapshots.flatten(1)), dim=1)
        rows = [a + [round(v, 6) for v in b] for a, b in zip(torch.cat((meta, self.cross), 1).tolist(), nums.tolist())]
        assert n == len(rows)
        with (output / f"{mode}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(fields)
            writer.writerows(rows)
        return int(t.sum()), int(p.sum()), int((~t & p).sum())


def full_gate(probe, pi, mode, output):
    """Use exactly the gate's descending-length order, 32 long and two short chunks."""
    assert mode in ("base", "repeat", "sync", "sync_repeat")
    if probe.long_probe is None:
        probe.long_probe = AuditProbe(probe.robot, probe.motion, probe.mdp, probe.device,
                                      probe.goal_frames, probe.hist, chunk_envs=LONG_CLIPS)
        probe.long_probe._initialize(pi)
    torch.manual_seed(0)
    rows = []
    counts = defaultdict(float)
    for p, chunks in ((probe.long_probe, [probe.long_chunk]), (probe, probe.short_chunks)):
        p.prepare(mode, True)
        for clips, ticks in chunks:
            p.accumulated.zero_()
            p.rates.fill_(float("nan"))
            p._run_chunks([(clips, ticks)], counts, pi, True, False, None, None, 32, None)
            n = len(clips)
            assert p.env.done_eval.all() and not p.physical.active.any()
            values = torch.stack((~p.env.failed_eval, p.physical.completed, ~p.physical.failed,
                                  torch.where(p.env.failed_eval, p.tracking_failed, -1)), -1)
            rows.extend([[k, *v] for k, v in zip(clips.tolist(), values[:n].tolist())])
    assert sorted(row[0] for row in rows) == list(range(len(probe.motion.names)))
    assert sum(r[1] for r in rows) == len(rows) - counts["failed"]
    assert sum(r[2] for r in rows) == counts["physical_completed"]
    with (output / f"full_{mode}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("clip_id", "track", "physical", "survival", "failure_step"))
        writer.writerows(sorted(rows))
    return sum(r[1] for r in rows), sum(r[2] for r in rows), sum(r[2] and not r[1] for r in rows)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=MODES)
    parser.add_argument("--full", action="store_true", help="All stages with gate chunking (base/repeat/sync/sync_repeat)")
    args = parser.parse_args()
    modes = args.modes or (("base", "sync") if args.full else MODES)
    if args.full and not set(modes) <= {"base", "repeat", "sync", "sync_repeat"}:
        parser.error("--full supports base, repeat, sync and sync_repeat only")
    args.output.mkdir(exist_ok=True, parents=True)
    ck = torch.load(args.run / "last.pt", map_location="cpu", weights_only=True, mmap=True)
    cfg = json.loads((args.run / "args.json").read_text())
    assert ck["iteration"] == 7704 and cfg["cmd_dim"] == 10 and cfg["tri_variant"] == "direct_body_p2"
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    networks.AMP_DTYPE = torch.bfloat16 if cfg["amp"] == "bf16" else None
    dev = "cuda:0"
    robot = task_robot(cfg["robot"], cfg["task"])
    kin = Kinematics(robot, dev)
    motion = task_motion(cfg["task"], cfg["motion_dir"], robot, kin, dev, with_commands=True, cmd_dim=10)
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), XiLayout(robot, dev).dim, robot.sensing)
    clips = torch.tensor([i for i, s in enumerate(motion.stages) if s == STAGES[1]], device=dev)
    assert len(clips) == 501 and (motion.commands.mode_id[motion.clip_stage[motion.clip_id] == 1] == 2).all()
    pi = TriLatentPolicy(cfg["hist"], cfg["tri_variant"], with_commands=True,
                         predict_rel_root=cfg["predict_rel_root"], cmd_dim=10).to(dev).eval()
    probe = AuditProbe(robot, motion, mdp, dev, cfg["goal_frames"], cfg["hist"],
                       chunk_envs=cfg["gate_chunk_envs"] if args.full else len(clips))
    try:
        probe._initialize(pi)
        for mode in modes:
            pi.load_state_dict(networks.evaluation_weights(ck, online=mode == "online"))
            start = time.perf_counter()
            counts = full_gate(probe, pi, mode, args.output) if args.full else probe.audit(pi, clips, mode, args.output)
            print(mode, "tracking, physical, physical_only", counts, "seconds", time.perf_counter() - start, flush=True)
    finally:
        probe.close()


if __name__ == "__main__":
    main()
