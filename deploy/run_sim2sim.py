"""Single-thread lockstep driver. Demo clocks advance only on physics steps."""
from collections import defaultdict
import json
import math
import time

import numpy as np

from deploy.config import arguments
from deploy.controller.fsm import Controller
from deploy.controller.g1_deploy_onnx import hud
from deploy.controller.keyboard_input import Keyboard
from deploy.controller.onnx_runner import OnnxRunner, rotation
from deploy.protocol.messages import SimControlMsg
from deploy.protocol.transport import InProcBridge
from deploy.sim.run_sim_loop import Simulator, viewer, pace


class Script:
    def __init__(self, name, hz):
        self.name = name
        self.phases = [("hover", .5, []), ("lock", 2, ["]"]), ("activate", .5, ["ENTER"])]
        if name == "estop":
            self.phases += [("motion", .2, ["W"])]
        else:
            self.phases += [("release", None, ["9"]),
                            ("empty_stand", 10 if name == "empty_stand" else 1, [])]
            if name == "full_cycle":
                self.phases += [("approach_lift", 4.5, ["W", "W", "2"]),
                                ("carry_move", 3., ["3", "X"]), ("lower_place", 3.5, ["4"])]
        self.phases.append(("estop", 1, ["O"]))
        self.hz, self.index, self.start = hz, 0, 0

    def step(self, i, gantry):
        phase, duration, keys = self.phases[self.index]
        elapsed = i-self.start
        if duration is None and elapsed > 3*self.hz:
            raise TimeoutError("gantry failed to release")
        if (gantry == "SLACK" if duration is None else elapsed >= round(self.hz*duration)):
            self.start, self.index = i, self.index+1
            phase, _, keys = self.phases[self.index]
        return phase, keys if i == self.start else []


class Metrics:
    def __init__(self):
        self.rows = defaultdict(list)
        self.nonfinite = self.falls = 0
        self.fallen = False
        self.latency = None

    def record(self, phase, sim, state, ctrl):
        if not all(np.isfinite(a).all() for a in (sim.d.qpos, sim.d.qvel, sim.d.ctrl)):
            self.nonfinite += 1
            return
        tilt = math.acos(np.clip(rotation(state.quat)[2, 2], -1, 1))
        fell = sim.d.qpos[2] < .25 or tilt > math.radians(55)
        self.falls += int(fell and not self.fallen)
        self.fallen = fell
        c = sim.contact
        self.rows[phase].append((sim.d.qpos[2], tilt, int(c.left_wrist), int(c.right_wrist),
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
        return dict(demo=name, physics_mode=sim.cfg["physics_mode"], scene=sim.scene, phases=phases,
                    fsm_transitions=ctrl.transitions, estop_latency_ms=self.latency,
                    nonfinite_count=self.nonfinite+ctrl.safety.nonfinite, falls=self.falls,
                    wrist_demand=sim.wrist_demand(), planner_fault=ctrl.manager.fault,
                    fault=ctrl.reason, blackbox=str(ctrl.safety.path), inferences=ctrl.inferences)


def run(args, cfg):
    sim = Simulator(cfg)
    ctrl = Controller(OnnxRunner(args.onnx), cfg, args.log_dir, args.auto_engage)
    server, client = InProcBridge.pair()
    keyboard = Keyboard(args.input_type == "keyboard")
    demo = args.scripted_demo
    script = Script(demo, sim.hz) if demo else None
    metrics = Metrics()
    i = 0
    requested = None
    rates = cfg["rates"]
    with viewer(sim, keyboard, args.headless) as view, keyboard.active():
        deadline = time.monotonic()
        try:
            while not ctrl.done(i/sim.hz):
                t = i/sim.hz
                phase, keys = script.step(i, sim.gantry.state) if demo else ("interactive", [])
                if i % (sim.hz//rates["input"]) == 0:
                    keys = keys + keyboard.poll()
                if view and not view.is_running():
                    keys = ["O"]
                if "O" in keys:
                    keys = ["O"]
                    if requested is None:
                        requested = i
                if "[" not in keys and ctrl.state != "ESTOP":
                    for k in keys:
                        if k in ("9", "8", "B", "P"):
                            client.send(SimControlMsg(k))
                            sim.control(server.recv().key)
                policy = i % sim.decimation == 0
                server.send(sim.observe(policy))
                state = client.recv()
                client.send(ctrl.tick(t, state, keys, policy))
                # Match the two-process order. The controller sees the old epoch on key-down.
                if "0" in keys and ctrl.resetting:
                    client.send(SimControlMsg("0"))
                    sim.control(server.recv().key)
                applied = sim.step(t, server.recv())
                ctrl.delivered()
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
