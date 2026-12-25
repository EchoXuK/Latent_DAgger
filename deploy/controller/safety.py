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



def damping():
    return LowCmd(Q0, np.zeros(29), 1.5*KD)


class SafetySupervisor:
    def __init__(self, cfg, log_dir=None):
        self.cfg = cfg
        self.directory = Path(log_dir) if log_dir else ROOT / cfg["log_dir"]
        self.frames = deque(maxlen=500)
        self.nonfinite = 0
        self.torque_streak = 0
        self.torque_warnings = 0
        self.torque_scale = float(cfg.get("torque_scale", 1.25))
        self.torque_streak_limit = int(cfg.get("torque_streak", 5))
        self.path = None
        self.reset_streaks()

    def reset_streaks(self):
        self.torque_streak = 0
        self.request_streak = np.zeros(29, dtype=int)
        self.request_peak = np.zeros(29)
        self.saturated = np.zeros(29, dtype=int)
        self.requests = 0

    def demand(self, s, c):
        tau = c.kp*(c.q_des-s.q)+c.kd*(c.dq_des-s.qd)+c.tau_ff
        ratio = np.abs(tau)/EFFORT
        if not np.isfinite(ratio).all():
            return "nonfinite request"
        self.request_streak = (self.request_streak+1)*(ratio > self.torque_scale)
        self.request_peak = np.maximum(ratio, self.request_peak)
        self.saturated += ratio >= 1.
        self.requests += 1
        if self.request_streak.max() >= self.torque_streak_limit:
            return "requested torque"
        return None

    def check(self, s, depth, cmd, active, estimate=None):
        if not all(np.isfinite(x).all() for x in (s.q, s.qd, s.quat, s.gyro,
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
        from .onnx_runner import rotation
        if active:
            if rotation(s.quat)[2, 2] < math.cos(math.radians(self.cfg["tilt_deg"])):
                return "tilt"
            if estimate is not None:
                straight = (cmd[3] or cmd[5]) and cmd[7] > .60
                if estimate.update(s) < (self.cfg["stand_floor"] if straight else self.cfg["hard_floor"]):
                    return "pelvis"
        return None

    def outputs(self, actions, z, raw_finite=True, raw_max_abs=0.):
        if not raw_finite or not np.isfinite(raw_max_abs) or not np.isfinite(actions).all() or not np.isfinite(z).all():
            self.nonfinite += 1
            return "nonfinite policy"
        if not 0 <= raw_max_abs <= 20 or np.max(np.abs(actions)) > 20:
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
