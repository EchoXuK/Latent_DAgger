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
    BOX_PRESETS, DEFAULT_BOX_HALF, DEFAULT_BOX_MASS, DEFAULT_TABLE_HEIGHTS,
    MULTI_SCENE_STATIONS, TABLE_PRESETS,
    apply_single_scene_preset, box_geoms, build_scene, contact_lookup, contacts,
    held_box_geom, reset, respawn,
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
        self.display_speed = cfg["velocity"].get("hold", (.22, .25, .50))
        self.display_status = ""
        self.scene = cfg["scene"]
        self.hz = MODES[cfg["physics_mode"]]
        self.decimation = self.hz // cfg["rates"]["policy"]
        box_cfg = cfg.get("box", {})
        table_cfg = cfg.get("table", {})
        self.box_preset = str(box_cfg.get("preset", "default"))
        if self.box_preset not in BOX_PRESETS:
            self.box_preset = "default"
        self.box_half = tuple(box_cfg.get("half_size", DEFAULT_BOX_HALF))
        self.box_mass = float(box_cfg.get("mass", DEFAULT_BOX_MASS))
        self.box_rgba = box_cfg.get("rgba")
        self.table_preset = str(table_cfg.get("preset", "default"))
        if self.table_preset not in TABLE_PRESETS:
            self.table_preset = "default"
        self.table_heights = tuple(table_cfg.get("heights", DEFAULT_TABLE_HEIGHTS))
        self._preset_modified = False
        self.m = build_scene(cfg["physics_mode"], self.scene, box_half=self.box_half,
                             box_mass=self.box_mass, table_heights=self.table_heights,
                             box_rgba=self.box_rgba)
        self.d = mj.MjData(self.m)
        self.box_geom_ids = box_geoms(self.m)
        self.sensor = DepthSensor(self.m)
        self.lookup = contact_lookup(self.m)
        self.watchdog = Watchdog(cfg["safety"]["watchdog"])
        self._update_scene_info()
        self.reset()

    def _update_scene_info(self):
        if self.scene in MULTI_SCENE_STATIONS:
            self.display_scene_info = f"{self.scene} ({len(self.box_geom_ids)} boxes, {len(self.sensor.tables)} tables)"
        elif self.scene == "floor_box":
            sx, sy, sz = (round(v * 200) for v in self.box_half)
            self.display_scene_info = f"box={self.box_preset} ({sx}x{sy}x{sz}cm {self.box_mass:.1f}kg) floor"
        else:
            sx, sy, sz = (round(v * 200) for v in self.box_half)
            t0, t1 = self.table_heights
            self.display_scene_info = (f"box={self.box_preset} ({sx}x{sy}x{sz}cm {self.box_mass:.1f}kg) "
                                       f"table={self.table_preset} ({t0:.2f}/{t1:.2f}m)")

    def reset(self):
        reset(self.m, self.d, self.cfg["gantry"]["height"])
        if self._preset_modified and self.scene not in MULTI_SCENE_STATIONS:
            apply_single_scene_preset(self.m, self.d, self.scene, self.box_half, self.box_mass,
                                      table_heights=self.table_heights, box_rgba=self.box_rgba)
            self.sensor.sync_geometry(self.m)
        self.gantry = Gantry(self.m, self.d, self.cfg["gantry"])
        self.contact = contacts(self.d, self.lookup)
        self.push = None

    def _cycle_box_preset(self):
        if self.scene in MULTI_SCENE_STATIONS:
            return
        names = tuple(BOX_PRESETS)
        self.box_preset = names[(names.index(self.box_preset) + 1) % len(names)]
        preset = BOX_PRESETS[self.box_preset]
        self.box_half = tuple(preset["half_size"])
        self.box_mass = float(preset["mass"])
        self.box_rgba = preset["rgba"]
        self._preset_modified = True
        apply_single_scene_preset(self.m, self.d, self.scene, self.box_half, self.box_mass,
                                  table_heights=self.table_heights, box_rgba=self.box_rgba)
        self.sensor.sync_geometry(self.m)
        self._update_scene_info()

    def _cycle_table_preset(self):
        if self.scene not in ("table_carry", "empty"):
            return
        names = tuple(TABLE_PRESETS)
        self.table_preset = names[(names.index(self.table_preset) + 1) % len(names)]
        self.table_heights = tuple(TABLE_PRESETS[self.table_preset])
        self._preset_modified = True
        apply_single_scene_preset(self.m, self.d, self.scene, self.box_half, self.box_mass,
                                  table_heights=self.table_heights, box_rgba=self.box_rgba)
        self.sensor.sync_geometry(self.m)
        self._update_scene_info()

    def control(self, key):
        if key.startswith("HOLD:"):
            # Display only. These settings never drive the actuators directly.
            values = tuple(map(float, key[5:].split(",")))
            if len(values) == 3 and np.isfinite(values).all():
                self.display_speed = values
        elif key.startswith("STATUS:"):
            self.display_status = key[7:]
        elif key == "0":
            self.reset()
        elif key == "B":
            respawn(self.m, self.d, self.scene, table_heights=self.table_heights)
        elif key == "N":
            self._cycle_box_preset()
        elif key == "M":
            self._cycle_table_preset()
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
        held = held_box_geom(d, self.lookup, self.box_geom_ids) if depth else None
        # Free-joint qvel[3:6] already uses the pelvis axes, as does LowState.gyro.
        return LowState(d.time, d.qpos[7:36].copy(), d.qvel[6:35].copy(), d.qpos[3:7].copy(),
                        d.qvel[3:6].copy(), d.qpos[2], self.gantry.state, self.contact,
                        d.actuator_force.copy(), self.sensor.capture(d, held_box=held) if depth else None)

    def actuate(self, c):
        m, d = self.m, self.d
        if self.hz == 500:
            tau = c.kp*(c.q_des-d.qpos[7:36])+c.kd*(c.dq_des-d.qvel[6:35])+c.tau_ff
            d.ctrl[:] = np.clip(tau, -EFFORT, EFFORT)
        else:
            m.actuator_gainprm[:, 0] = c.kp
            m.actuator_biasprm[:, 0] = c.tau_ff+c.kd*c.dq_des
            m.actuator_biasprm[:, 1] = -c.kp
            m.actuator_biasprm[:, 2] = -c.kd
            d.ctrl[:] = c.q_des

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


def viewer(sim, keyboard, headless, controller=None):
    from contextlib import nullcontext
    if headless:
        return nullcontext()
    if sim.cfg.get("viewer", "control") == "control":
        from .control_viewer import control_viewer
        return control_viewer(sim, keyboard, controller)
    # The native viewer always runs its own shortcuts. Leave that window
    # completely separate from the operator's terminal keyboard.
    from .control_viewer import native_viewer
    return native_viewer(sim)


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
