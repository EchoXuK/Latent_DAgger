"""Deployment state machine. All clocks use seconds supplied by the caller."""
import numpy as np

from deploy.config import Q0, KP, KD
from deploy.protocol.messages import LowCmd
from .perception import RobotEstimate
from .command_manager import CommandManager, quintic
from .safety import SafetySupervisor, damping


class Controller:
    def __init__(self, runner, cfg, log_dir=None, auto_engage=False):
        self.runner = runner
        self.estimate = RobotEstimate(cfg.get("planner", {}), getattr(runner, "actor_sha256", None))
        self.safety = SafetySupervisor(cfg["safety"], log_dir)
        self.auto_engage = auto_engage
        self.manager = CommandManager(cfg["velocity"], cfg.get("planner"))
        self.state = "PASSIVE"
        self.transitions = [self.state]
        self.low = LowCmd(Q0, np.zeros(29), np.full(29, 2.))
        self.cmd = np.array([0., 0, 0, 1, 0, 0, 0, .76, 0, 0], np.float32)
        self.depth = None
        self.reason = None
        self.start = 0.
        self.inferences = 0
        self.resetting = False
        self.reset_previous_id = 0.
        self.last_policy = None
        self.session_id = None

    def delivered(self):
        if self.state == "POLICY_ACTIVE":
            self.runner.commit()

    def abort(self, now, s):
        self.runner.pending = None
        self.fault("command delivery", now, s)

    def enter(self, state, now, s):
        if self.state == "ESTOP":
            return
        self.state, self.start = state, now
        self.transitions.append(state)
        if state == "PASSIVE":
            self.low = LowCmd(Q0, np.zeros(29), np.full(29, 2.))
            self.safety.reset_streaks()
        if state in ("DAMPING", "ESTOP"):
            self.runner.pending = None
            self.low = damping()
            self.resetting = False
        if state == "LOCK_DEFAULT_POSE":
            self.initial = s.q.copy()
            self.estimate.prev = None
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
        old = self.last_policy
        changed = self.session_id is not None and s.reset_id > self.session_id
        if self.session_id is None or changed:
            self.session_id = s.reset_id
        if changed or "B" in keys or "0" in keys:
            self.depth = self.estimate.prev = None
            self.manager = CommandManager(self.manager.config, self.manager.planner_cfg)
            self.runner.reset()
            self.cmd[:] = (0., 0., 0., 1., 0., 0., 0., .76, 0., 0.)
            self.safety.reset_streaks()
        if "O" in keys or "o" in keys:
            self.enter("ESTOP", now, s)
        elif "[" in keys:
            self.enter("DAMPING", now, s)
        else:
            for key in keys:
                if key == "0":
                    # Only a new reset identifier acknowledges the request.
                    self.depth = None
                    self.estimate.prev = None
                    self.reset_previous_id = s.reset_id
                    self.resetting = True
                    self.reason = None
                    self.manager = CommandManager(self.manager.config, self.manager.planner_cfg)
                    self.enter("PASSIVE", now, s)
                elif key == "]" and self.state in ("PASSIVE", "DAMPING") and not self.resetting:
                    self.enter("LOCK_DEFAULT_POSE", now, s)
                elif self.state == "POLICY_ACTIVE":
                    if self.manager.auto and key in ("2", "3", "4") and self.estimate.session is None:
                        self.manager.request[:] = 0.
                        self.manager.fault = "automatic manipulation unavailable"
                        continue
                    self.manager.key(key)
                    if self.manager.auto and self.estimate.session is None and self.manager.mode:
                        self.manager.recover()
            if self.resetting:
                if s.reset_id != self.reset_previous_id:
                    self.enter("LOCK_DEFAULT_POSE", now, s)
            if self.state == "LOCK_DEFAULT_POSE":
                t = (now-self.start)/2
                self.low = LowCmd(self.initial+(Q0-self.initial)*quintic(t), KP, KD)
                if t >= 1-1e-9 and (self.auto_engage or "ENTER" in keys):
                    self.enter("POLICY_ACTIVE", now, s)
                    policy_tick = True
        fresh = s.reset_id == self.session_id and np.isfinite(s.time) and (old is None or s.reset_id > old[0] or
                    (s.reset_id == old[0] and s.sequence > old[1] and s.time > old[2]))
        policy_tick = policy_tick and fresh and "B" not in keys
        if policy_tick:
            self.last_policy = s.reset_id, s.sequence, s.time
        if fresh and s.depth is not None and not self.resetting and "B" not in keys and (
                self.depth is None or s.depth.timestamp > self.depth.timestamp):
            self.depth = s.depth
        if policy_tick and self.state == "POLICY_ACTIVE" and not self.resetting:
            if (self.depth is None or not np.isfinite([s.time, self.depth.timestamp]).all()
                    or not -1e-6 <= s.time-self.depth.timestamp <= .25):
                self.fault("depth heartbeat", now, s)
        if policy_tick and self.state != "ESTOP" and self.depth is not None and not self.resetting:
            active = self.state == "POLICY_ACTIVE"
            reason = self.safety.check(s, self.depth, self.cmd, active, self.estimate)
            if active and not reason:
                self.cmd = self.manager.step(self.estimate.measure(s, self.depth), s.time)
            if not reason and active:
                try:
                    target, actions, z, finite, peak = self.runner.candidate(s, self.depth, self.cmd)
                    self.inferences += 1
                    reason = self.safety.outputs(actions, z, finite, peak)
                except Exception as exc:
                    reason = f"policy inference failed ({type(exc).__name__})"
                if not reason:
                    candidate = LowCmd(target, KP, KD)
                    reason = self.safety.demand(s, candidate)
                    if not reason:
                        self.low = candidate
            if reason:
                self.fault(reason, now, s)
        if policy_tick or self.state == "ESTOP":
            record = dict(time=now, sim_time=float(s.time) if np.isfinite(s.time) else None,
                          session=int(s.reset_id), sequence=int(s.sequence), state=self.state, perception=self.manager.status, reason=self.reason,
                          planner_fault=self.manager.fault, held=self.manager.held)
            if np.isfinite(s.q).all() and np.isfinite(self.cmd).all():
                record.update(request_streak=self.safety.request_streak.tolist(),
                              request_peak=self.safety.request_peak.tolist(),
                              saturation_duty=(self.safety.saturated/max(1,self.safety.requests)).tolist(), q=s.q.tolist(), cmd=self.cmd.tolist(),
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
