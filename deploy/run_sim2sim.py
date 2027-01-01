"""Single-thread lockstep driver. Demo clocks advance only on physics steps."""
from collections import defaultdict
import json
import math
import time

import numpy as np

from g1_stand import measure
from deploy.config import arguments
from deploy.controller.fsm import Controller
from deploy.controller.g1_deploy_onnx import hud
from deploy.controller.keyboard_input import Keyboard
from deploy.controller.onnx_runner import OnnxRunner, rotation
from deploy.protocol.messages import SimControlMsg
from deploy.protocol.transport import InProcBridge
from deploy.sim.run_sim_loop import Simulator, viewer, pace


class Script:
    def __init__(self, name, hz, scene="table_carry"):
        self.name = name
        self.phases = [("hover", .5, []), ("lock", 2, ["]"]), ("activate", .5, ["ENTER"])]
        if name == "estop":
            self.phases += [("motion", .2, [])]
        else:
            self.phases += [("release", None, ["9"]),
                            ("empty_stand", 10 if name == "empty_stand" else 1, [])]
            if name == "full_cycle":
                if scene == "floor_box":
                    self.phases += [("floor_approach", 1.0, ["2"]),
                                    ("approach_lift", 5.5, []),
                                    ("carry_move", 3., ["3", "X"]),
                                    ("lower_place", 7.0, ["4"])]
                else:
                    self.phases += [("approach_lift", 4.5, ["2"]),
                                    ("carry_move", 3., ["3", "X"]),
                                    ("lower_place", 5.2, ["4"])]
                # Step back at 0.50 m/s from the default 0.22 m/s forward/back speed (+14 * 0.02).
                self.phases += [("resume_move", 1.5, ["U"]*14+["S"]), ("stop", .5, ["-S"])]
        self.phases.append(("estop", 1, ["O"]))
        self.hz, self.index, self.start = hz, 0, 0

    def step(self, i, gantry, manager):
        phase, duration, keys = self.phases[self.index]
        elapsed = i-self.start
        if duration is None and elapsed > 3*self.hz:
            raise TimeoutError("gantry failed to release")
        if (gantry == "SLACK" if duration is None else elapsed >= round(self.hz*duration)):
            self.start, self.index = i, self.index+1
            phase, _, keys = self.phases[self.index]
        # Preserve the benchmark's original ramped commands independently of
        # the interactive hold speeds. The grasp controller can still stop them.
        if i == self.start:
            if phase == "motion" or (phase == "approach_lift" and "2" in keys):
                speed = .1 if phase == "motion" else .2
                manager.request[0] = min(speed, manager.config["limit"][0])
            elif phase == "floor_approach":
                speed = min(.45, manager.config["limit"][0])
                manager.request[0] = manager.velocity[0] = speed
            elif phase == "approach_lift" and not keys:
                manager._stop()
        return phase, keys if i == self.start else []


class Metrics:
    def __init__(self):
        self.rows = defaultdict(list)
        self.stand = []
        self.locked_steps = 0
        self.nonfinite = self.falls = 0
        self.fallen = False
        self.latency = None

    def sample_stand(self, sim):
        # Ground truth belongs only to the independent scorer. Sample one coherent physics state.
        d = sim.d
        R = rotation(d.qpos[3:7])
        self.stand.append((*d.qpos[:2], math.atan2(R[1, 0], R[0, 0]), np.linalg.norm(d.qvel[:2]),
                           R[2] @ d.qvel[3:6]))

    def record(self, phase, sim, state, ctrl):
        if not all(np.isfinite(a).all() for a in (sim.d.qpos, sim.d.qvel, sim.d.ctrl)):
            self.nonfinite += 1
            return
        if phase == "empty_stand":
            if ctrl.zero_lock is not None and ctrl.zero_lock.locked:
                self.locked_steps += 1
            if (len(self.rows[phase]) + 1) % sim.decimation == 0:
                self.sample_stand(sim)
        up = rotation(state.quat)[2]
        tilt = math.acos(np.clip(up[2], -1, 1))
        active = ctrl.state == "POLICY_ACTIVE"
        placing = active and ctrl.manager.placing_box
        picking = active and ctrl.manager.picking_floor
        approaching = active and ctrl.manager.approaching_crouch
        fell = (state.pelvis_z < ctrl.safety.cfg["hard_floor"]
                or ctrl.safety.excessive_tilt(state, up, placing=placing,
                                              picking=picking, approaching=approaching))
        self.falls += int(fell and not self.fallen)
        # A tumbling pelvis can cross the tilt limit repeatedly before hitting
        # the ground. Count another fall only after getting back upright.
        if fell or (state.pelvis_z >= .60 and up[2] >= .80):
            self.fallen = fell
        c = state.contacts
        self.rows[phase].append((state.pelvis_z, tilt, int(c.left_wrist), int(c.right_wrist),
                                 sim.d.qpos[36:39].copy(), sim.d.qpos[:2].copy(), ctrl.state,
                                 ctrl.manager.mode+1))

    def summary(self, sim, ctrl, name):
        phases = {}
        for phase, rows in self.rows.items():
            z, tilt, left, right, box, xy, states, modes = zip(*rows)
            phases[phase] = dict(seconds=len(rows)/sim.hz,
                                 pelvis_z=dict(min=min(z), max=max(z), mean=np.mean(z)),
                                 tilt_max_rad=max(tilt), wrist_contacts=[sum(left), sum(right)],
                                 both_wrists_steps=sum(a*b for a, b in zip(left, right)),
                                 box_pos=box[-1].tolist(), box_z_max=max(p[2] for p in box),
                                 xy_delta=(xy[-1]-xy[0]).tolist(),
                                 states=list(dict.fromkeys(states)), modes=list(dict.fromkeys(modes)))
        if name == "empty_stand":
            phases["empty_stand"].update(stand=measure("A", self.stand, expected_steps=500,
                                                        safe=not (self.falls or self.nonfinite or ctrl.reason)),
                                         locked_seconds=self.locked_steps / sim.hz)
        return dict(demo=name, physics_mode=sim.cfg["physics_mode"], scene=sim.scene, phases=phases,
                    fsm_transitions=ctrl.transitions, estop_latency_ms=self.latency,
                    nonfinite_count=self.nonfinite+ctrl.safety.nonfinite, falls=self.falls,
                    fault=ctrl.reason, blackbox=str(ctrl.safety.path), inferences=ctrl.inferences)


def run(args, cfg):
    sim = Simulator(cfg)
    ctrl = Controller(OnnxRunner(args.onnx), cfg, args.log_dir, args.auto_engage)
    server, client = InProcBridge.pair()
    keyboard = Keyboard(args.input_type == "keyboard")
    demo = args.scripted_demo
    script = Script(demo, sim.hz, sim.scene) if demo else None
    metrics = Metrics()
    i = 0
    requested = None
    rates = cfg["rates"]
    with viewer(sim, keyboard, args.headless, ctrl) as view, keyboard.active():
        deadline = time.monotonic()
        try:
            while not ctrl.done(i/sim.hz):
                t = i/sim.hz
                phase, keys = script.step(i, sim.gantry.state, ctrl.manager) if demo else ("interactive", [])
                if view and not view.is_running():
                    keys = ["O"]
                elif i % (sim.hz//rates["input"]) == 0:
                    keys = keys + keyboard.poll()
                if "O" in keys:
                    keys = ["O"]
                    if requested is None:
                        requested = i
                if "[" not in keys and ctrl.state != "ESTOP":
                    for k in keys:
                        if k in ("0", "9", "8", "B", "P", "N", "M"):
                            client.send(SimControlMsg(k))
                            sim.control(server.recv().key)
                policy = i % sim.decimation == 0
                server.send(sim.observe(policy))
                state = client.recv()
                client.send(ctrl.tick(t, state, keys, policy))
                if phase == "empty_stand" and not metrics.stand:
                    metrics.sample_stand(sim)
                applied = sim.step(t, server.recv())
                if requested is not None and metrics.latency is None and not applied.kp.any():
                    metrics.latency = (i-requested)*1000/sim.hz
                if demo:
                    metrics.record(phase, sim, state, ctrl)
                elif i % (sim.hz//rates["hud"]) == 0:
                    hud(ctrl, state)
                if view and i % (sim.hz//rates["viewer"]) == 0 and view.is_running():
                    view.sync()
                i += 1
                if not demo or view:
                    deadline = pace(deadline, 1/sim.hz)
        finally:
            ctrl.finish()
    return metrics.summary(sim, ctrl, demo)


if __name__ == "__main__":
    print(json.dumps(run(*arguments("local")), allow_nan=False))
