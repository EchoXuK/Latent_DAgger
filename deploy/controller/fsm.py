"""Deployment state machine. All clocks use seconds supplied by the caller."""
import numpy as np

from deploy.config import Q0, KP, KD, MODES
from deploy.protocol.messages import LowCmd
from .command_manager import CommandManager, quintic
from .safety import SafetySupervisor, damping
from .zero_lock import ZeroLock


class Controller:
    def __init__(self, runner, cfg, log_dir=None, auto_engage=False):
        self.runner = runner
        self.safety = SafetySupervisor(cfg["safety"], log_dir)
        self.auto_engage = auto_engage
        self.manager = CommandManager(cfg["velocity"], cfg.get("planner"))
        self.zero_lock = ZeroLock(MODES[cfg["physics_mode"]]) if cfg.get("zero_lock", False) else None
        self.state = "PASSIVE"
        self.transitions = [self.state]
        self.low = LowCmd(Q0, np.zeros(29), np.full(29, 2.))
        self.cmd = np.array([0., 0, 0, 1, 0, 0, 0, .76, 0, 0], np.float32)
        self.depth = None
        self.reason = None
        self.start = 0.
        self.inferences = 0
        self.resetting = False
        self.reset_prev_sim_time = 0.

    def enter(self, state, now, s):
        if self.state == "ESTOP":
            return
        if self.zero_lock is not None:
            self.zero_lock.reset()
        self.state, self.start = state, now
        self.transitions.append(state)
        if state == "PASSIVE":
            self.low = LowCmd(Q0, np.zeros(29), np.full(29, 2.))
            self.safety.reset_streaks()
        if state in ("DAMPING", "ESTOP"):
            self.low = damping()
            self.resetting = False
        if state == "LOCK_DEFAULT_POSE":
            self.initial = s.q.copy()
            self.manager = CommandManager(self.manager.config, self.manager.planner_cfg)
            self.reason = None
            self.resetting = False
            self.safety.reset_streaks()
            self.runner.reset(s)
        if state == "POLICY_ACTIVE":
            self.runner.reset(s)

    def fault(self, reason, now, s):
        if self.state not in ("DAMPING", "ESTOP"):
            self.reason = reason
            self.enter("DAMPING", now, s)

    def tick(self, now, s, keys=(), policy_tick=False):
        if self.state == "ESTOP":
            return self.low
        if "O" in keys or "o" in keys:
            self.enter("ESTOP", now, s)
        elif "[" in keys:
            self.enter("DAMPING", now, s)
        else:
            for key in keys:
                if key == "0":
                    # Stay compliant until the peer confirms the post-reset hoisted state.
                    self.reset_prev_sim_time = float(s.time)
                    self.resetting = True
                    self.reason = None
                    self.manager = CommandManager(self.manager.config, self.manager.planner_cfg)
                    self.enter("PASSIVE", now, s)
                elif key == "]" and self.state in ("PASSIVE", "DAMPING") and not self.resetting:
                    self.enter("LOCK_DEFAULT_POSE", now, s)
                elif self.state == "POLICY_ACTIVE":
                    self.manager.key(key)
            if self.resetting:
                if s.gantry == "HOISTED" and (s.time < self.reset_prev_sim_time or s.time <= .02):
                    self.enter("LOCK_DEFAULT_POSE", now, s)
            if self.state == "LOCK_DEFAULT_POSE":
                t = (now-self.start)/2
                self.low = LowCmd(self.initial+(Q0-self.initial)*quintic(t), KP, KD)
                if t >= 1-1e-9 and (self.auto_engage or "ENTER" in keys):
                    self.enter("POLICY_ACTIVE", now, s)
                    policy_tick = True
        if self.zero_lock is not None:
            self.zero_lock.update(s, self.state == "POLICY_ACTIVE" and self.manager.zero_requested())
        if s.depth is not None:
            self.depth = s.depth
        if policy_tick and self.state != "ESTOP" and self.depth is not None and not self.resetting:
            active = self.state == "POLICY_ACTIVE"
            if active:
                self.cmd = self.manager.step(self.depth, s.contacts, self.zero_lock)
            reason = self.safety.check(s, self.depth, self.cmd, active)
            if not reason and active:
                target, actions, z = self.runner.step(s, self.depth, self.cmd)
                self.inferences += 1
                reason = self.safety.outputs(actions, z)
                if not reason:
                    self.low = LowCmd(target, KP, KD)
            if reason:
                self.fault(reason, now, s)
        if policy_tick or self.state == "ESTOP":
            record = dict(time=now, state=self.state, gantry=s.gantry, reason=self.reason)
            if np.isfinite(s.pelvis_z) and np.isfinite(s.q).all() and np.isfinite(self.cmd).all():
                record.update(pelvis_z=float(s.pelvis_z), q=s.q.tolist(), cmd=self.cmd.tolist(),
                              target=self.low.q_des.tolist())
            self.safety.frames.append(record)
            if self.reason and self.start == now and self.state == "DAMPING":
                self.safety.dump()
        return self.low

    def done(self, now):
        return self.state == "ESTOP" and now-self.start >= .3-1e-9

    def finish(self):
        if self.state == "ESTOP" or self.reason:
            self.safety.dump()
