from collections import deque
import json
import logging
import math
import os
from pathlib import Path
import time

import numpy as np

from deploy.config import KD, Q0, EFFORT, ROOT
from deploy.protocol.messages import LowCmd
from .command_manager import APPROACH_LIFT, LOWER_PLACE


REAL_DAMPING_KD = np.array(
    [8.0, 8.0, 6.0, 8.0, 4.0, 4.0] * 2
    + [5.0, 4.0, 4.0]
    + [3.0, 3.0, 3.0, 3.0, 2.0, 1.5, 1.5] * 2,
    dtype=float,
)
REAL_PASSIVE_KD = np.array(
    [4.0, 4.0, 3.0, 4.0, 2.0, 2.0] * 2
    + [2.5, 2.0, 2.0]
    + [1.5, 1.5, 1.5, 1.5, 1.0, 1.0, 1.0] * 2,
    dtype=float,
)


def _validated_kd(kd, name="kd"):
    arr = np.asarray(kd, dtype=float)
    if arr.ndim == 0:
        arr = np.full(29, float(arr), dtype=float)
    if arr.shape != (29,) or not np.isfinite(arr).all() or np.any(arr < 0):
        raise ValueError(f"{name} must be finite, nonnegative, and broadcastable to (29,)")
    return arr.copy()


def damping(kd=None):
    gains = 1.5 * KD if kd is None else _validated_kd(kd, "damping_kd")
    return LowCmd(Q0, np.zeros(29), gains)


class SafetySupervisor:
    def __init__(self, cfg, log_dir=None):
        self.cfg = cfg
        self.directory = Path(log_dir) if log_dir else ROOT / cfg["log_dir"]
        maxlen = int(cfg.get("blackbox_frames", 500))
        if maxlen < 1:
            raise ValueError("blackbox_frames must be positive")
        self.frames = deque(maxlen=maxlen)
        self.nonfinite = 0
        self.reset_streaks()
        self.torque_warnings = 0
        self.torque_scale = float(cfg.get("torque_scale", 1.10))
        self.torque_streak_limit = int(cfg.get("torque_streak", 5))
        self.min_up = math.cos(math.radians(cfg["tilt_deg"]))
        self.bend_timeout = float(cfg.get("place_bend_timeout_s", 3.))
        if not math.isfinite(self.bend_timeout) or self.bend_timeout < 0:
            raise ValueError("place_bend_timeout_s must be finite and nonnegative")
        self.pickup_timeout = float(cfg.get("pickup_bend_timeout_s", 3.))
        if not math.isfinite(self.pickup_timeout) or self.pickup_timeout < 0:
            raise ValueError("pickup_bend_timeout_s must be finite and nonnegative")
        self.path = None

    def reset_streaks(self):
        self.torque_streak = 0
        self.bend_since = None
        self.bend_phase = None
        self.upright_since = None

    def excessive_tilt(self, s, up, *, placing, picking=False, approaching=False):
        """Read-only test shared by the policy watchdog and substep fall metrics."""
        r20, r21, r22 = up  # world up in pelvis coordinates
        if r22 >= self.min_up:
            return False
        elapsed = 0. if self.bend_since is None else s.time-self.bend_since
        # Two-tier forward-bend envelope aligned with carry_task.py:
        # deep bend (R22 >= -0.30, ~107.5 deg) for confirmed floor pickup or placement,
        # moderate lean (R22 >= 0.35, ~69.5 deg) for table/unconfirmed Auto approach.
        allowed = ((picking and elapsed < self.pickup_timeout and r22 >= -.30)
                   or (placing and elapsed < self.bend_timeout and r22 >= -.30)
                   or (approaching and elapsed < self.pickup_timeout and r22 >= .35))
        return not (allowed and elapsed >= 0. and s.gantry == "SLACK"
                    and (s.contacts.left_foot or s.contacts.right_foot)
                    and r20 <= -.20 and abs(r21) <= .55)

    def check(self, s, depth, cmd, active, *, placing=False, picking=False,
              approaching=False, bend_phase=None):
        if not all(np.isfinite(x).all() for x in (s.time, s.q, s.qd, s.quat, s.gyro, s.pelvis_z,
                                                   s.torque, depth.image, cmd)):
            self.nonfinite += 1
            return "nonfinite sensor"
        if abs(np.linalg.norm(s.quat)-1) > .01:
            return "invalid attitude"
        if np.any(np.abs(s.torque) > EFFORT*self.torque_scale):
            self.torque_streak += 1
            if self.torque_streak == 1:
                self.torque_warnings += 1
                logging.warning("Measured torque exceeded %.2fx effort limit", self.torque_scale)
            if self.torque_streak >= self.torque_streak_limit:
                return "torque"
        else:
            if np.any(np.abs(s.torque) > EFFORT+1e-3):
                self.torque_warnings += 1
            self.torque_streak = 0
        slack = active and s.gantry == "SLACK"
        placing = slack and placing and cmd[3+LOWER_PLACE] > .5
        in_approach = slack and cmd[3+APPROACH_LIFT] > .5
        approaching = in_approach and (approaching or picking)
        picking = in_approach and picking
        if not (placing or in_approach):
            self.bend_since = None
            self.bend_phase = None
            self.upright_since = None
        elif bend_phase is not None and bend_phase != self.bend_phase:
            if (self.bend_phase, bend_phase) in (("approach", "lift"), ("lower", "rise")):
                self.bend_since = None
                self.upright_since = None
            self.bend_phase = bend_phase
        if active and s.gantry in ("RELEASING", "SLACK"):
            from .onnx_runner import rotation
            up = rotation(s.quat)[2]
            if self.excessive_tilt(s, up, placing=placing, picking=picking, approaching=approaching):
                return "tilt"
            if up[2] < self.min_up:
                self.upright_since = None
                if self.bend_since is None:
                    self.bend_since = s.time
            elif up[2] >= .80 and s.pelvis_z >= .60:
                if self.upright_since is None:
                    self.upright_since = s.time
                if s.time - self.upright_since >= .30 - 1e-9:
                    self.bend_since = None
            else:
                self.upright_since = None
            if s.gantry == "SLACK":
                straight = (cmd[3] or cmd[5]) and cmd[7] >= .72 and abs(cmd[8]) <= .15
                if s.pelvis_z < (self.cfg["stand_floor"] if straight else self.cfg["hard_floor"]):
                    return "pelvis"
        return None

    def outputs(self, actions, z):
        if not np.isfinite(actions).all() or not np.isfinite(z).all():
            self.nonfinite += 1
            return "nonfinite policy"
        if np.max(np.abs(actions)) > 20:
            return "action"
        return None

    def dump(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / f"g1-{time.time_ns()}.jsonl"
        tmp = self.path.with_suffix(".tmp")
        with tmp.open("w") as f:
            for frame in self.frames:
                print(json.dumps(frame, allow_nan=False, separators=(",", ":")), file=f)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(self.path)
