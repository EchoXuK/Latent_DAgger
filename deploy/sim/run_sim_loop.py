"""MuJoCo peer and substep actuator watchdog."""
import logging
import time

import mujoco as mj
import numpy as np

from deploy.config import MODES, KP, KD, EFFORT
from deploy.controller.safety import damping
from deploy.protocol.messages import LowCmd, LowState
from .depth_sensor import DepthSensor
from .gantry import Gantry
from .scene_builder import (
    DEFAULT_BOX_HALF, DEFAULT_BOX_MASS, build_scene, reset, contacts, contact_lookup, respawn,
)


class Watchdog:
    def __init__(self, timeout):
        self.timeout = timeout
        self.last = -np.inf
        self.warned = False
        self.brake = damping()

    def command(self, now, msg=None):
        if msg is not None:
            if all(x.shape == (29,) and np.isfinite(x).all() for x in vars(msg).values()):
                self.last = now
                self.current = LowCmd(msg.q_des, np.clip(msg.kp, 0, 2*KP),
                                      np.clip(msg.kd, 0, np.maximum(3*KD, 2.)),
                                      msg.dq_des, np.clip(msg.tau_ff, -EFFORT, EFFORT))
                self.warned = False
            else:
                self.last = -np.inf
        if now-self.last > self.timeout:
            if not self.warned:
                logging.warning("LowCmd missing or invalid, braking")
                self.warned = True
            return self.brake
        return self.current


class Simulator:
    def __init__(self, cfg):
        self.cfg = cfg
        self.scene = cfg["scene"]
        self.hz = MODES[cfg["physics_mode"]]
        self.decimation = self.hz // cfg["rates"]["policy"]
        box_cfg = cfg.get("box", {})
        box_half = tuple(box_cfg.get("half_size", DEFAULT_BOX_HALF))
        box_mass = float(box_cfg.get("mass", DEFAULT_BOX_MASS))
        self.m = build_scene(cfg["physics_mode"], self.scene, box_half=box_half, box_mass=box_mass,
                             solid_tables=cfg.get("solid_tables", True))
        self.d = mj.MjData(self.m)
        self.sensor = DepthSensor(self.m)
        self.lookup = contact_lookup(self.m)
        self.watchdog = Watchdog(cfg["safety"]["watchdog"])
        self.reset_id = 0
        self.reset()

    def reset(self):
        self.reset_id += 1
        self.sequence = 0
        self.request_ratio = np.zeros(29)
        self.saturated = np.zeros(29, dtype=np.int64)
        self.current_streak = np.zeros_like(self.saturated)
        self.max_streak = np.zeros_like(self.saturated)
        self.peak_ratio = np.zeros(29)
        self.pd_steps = 0
        reset(self.m, self.d, self.cfg["gantry"]["height"])
        self.gantry = Gantry(self.m, self.d, self.cfg["gantry"])
        self.contact = contacts(self.d, self.lookup)
        self.push = None

    def control(self, key):
        if key == "0":
            self.reset()
        elif key == "B":
            self.reset_id += 1
            self.sequence = 0
            respawn(self.m, self.d, self.scene)
        elif key == "P":
            angle = np.random.uniform(0, 2*np.pi)
            self.push = 5*self.hz*np.array([np.cos(angle), np.sin(angle)])
        else:
            self.gantry.key(key, self.d)

    def observe(self, depth):
        d = self.d
        if depth:
            # mj_step integrates qpos after computing kinematics.
            mj.mj_fwdPosition(self.m, d)
            self.contact = contacts(d, self.lookup)
        # Free-joint qvel[3:6] already uses the pelvis axes, as does LowState.gyro.
        self.sequence += 1
        return LowState(d.time, d.qpos[7:36].copy(), d.qvel[6:35].copy(), d.qpos[3:7].copy(),
                        d.qvel[3:6].copy(), d.actuator_force.copy(), self.reset_id, self.sensor.capture(d) if depth else None, self.sequence)

    def actuate(self, c):
        m, d = self.m, self.d
        tau = c.kp*(c.q_des-d.qpos[7:36])+c.kd*(c.dq_des-d.qvel[6:35])+c.tau_ff
        # Pre-clipping PD demand, sampled before integration for both physics rates.
        self.request_ratio = np.abs(tau)/EFFORT
        self.peak_ratio = np.maximum(self.peak_ratio, self.request_ratio)
        over = self.request_ratio >= 1.
        self.saturated += over
        self.current_streak = (self.current_streak+1)*over
        self.max_streak = np.maximum(self.max_streak, self.current_streak)
        self.pd_steps += 1
        if self.hz == 500:
            d.ctrl[:] = np.clip(tau, -EFFORT, EFFORT)
        else:
            m.actuator_gainprm[:, 0] = c.kp
            m.actuator_biasprm[:, 0] = c.tau_ff+c.kd*c.dq_des
            m.actuator_biasprm[:, 1] = -c.kp
            m.actuator_biasprm[:, 2] = -c.kd
            d.ctrl[:] = c.q_des

    def wrist_demand(self):
        indices = [20, 21, 27, 28]
        return dict(samples=self.pd_steps, peak_ratio=self.peak_ratio[indices].tolist(),
                    saturation_duty=(self.saturated[indices]/max(1, self.pd_steps)).tolist(),
                    longest_seconds=(self.max_streak[indices]/self.hz).tolist())

    def step(self, now, msg=None):
        c = self.watchdog.command(now, msg)
        self.actuate(c)
        self.gantry.apply(self.d, self.contact)
        if self.push is not None:
            self.d.body("torso_link").xfrc_applied[:2] = self.push
        mj.mj_step(self.m, self.d)
        if self.push is not None:
            self.d.body("torso_link").xfrc_applied[:] = 0
            self.push = None
        self.contact = contacts(self.d, self.lookup)
        return c


def viewer(sim, keyboard, headless):
    from contextlib import nullcontext
    if headless:
        return nullcontext()
    from mujoco.viewer import launch_passive
    view = launch_passive(sim.m, sim.d, key_callback=keyboard.callback)
    view.cam.lookat[:] = [.6, 0., .65]
    view.cam.distance = 3.2
    view.cam.azimuth = 110
    view.cam.elevation = -15
    return view


def pace(deadline, dt):
    delay = deadline-time.monotonic()
    if delay > 0:
        time.sleep(delay)
    return max(deadline+dt, time.monotonic()-dt)


def main():
    from deploy.config import arguments
    from deploy.controller.keyboard_input import Keyboard
    from deploy.protocol.messages import SimControlMsg
    from deploy.protocol.transport import SocketLoopbackBridge, endpoint
    args, cfg = arguments("sim")
    sim = Simulator(cfg)
    keys = Keyboard(args.input_type == "keyboard")
    with SocketLoopbackBridge(endpoint(args), server=True) as link:
        print("Waiting for controller", link.endpoint, flush=True)
        link.accept()
        with viewer(sim, keys, args.headless) as view, keys.active():
            tick = 0
            closing = False
            tx_warned = False
            deadline = time.monotonic()
            sim.watchdog.last = deadline
            sim.watchdog.current = sim.watchdog.brake
            try:
                while True:
                    if view and not view.is_running() and not closing:
                        closing = True
                        keys.events.put("O")
                    for key in keys.poll():
                        link.send(SimControlMsg(key))
                    cmd = None
                    while (msg := link.recv()) is not None:
                        if isinstance(msg, LowCmd):
                            cmd = msg
                        elif isinstance(msg, SimControlMsg):
                            if msg.key == "QUIT":
                                return
                            sim.control(msg.key)
                    try:
                        if hasattr(link, "flush"):
                            link.flush(0.)
                        link.send(sim.observe(tick % sim.decimation == 0))
                        tx_warned = False
                    except BlockingIOError:
                        if not tx_warned:
                            logging.warning("LowState send buffer full, skipping periodic state")
                            tx_warned = True
                    sim.step(time.monotonic(), cmd)
                    if view and not closing and tick % (sim.hz//cfg["rates"]["viewer"]) == 0:
                        view.sync()
                    tick += 1
                    deadline = pace(deadline, 1/sim.hz)
            except (EOFError, OSError, ValueError) as exc:
                logging.warning("Controller disconnected: %s", exc)
                for _ in range(round(.3*sim.hz)):
                    sim.step(time.monotonic(), damping())


if __name__ == "__main__":
    main()
