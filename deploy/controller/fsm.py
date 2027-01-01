"""Deployment state machine. All clocks use seconds supplied by the caller."""
import numpy as np

from deploy.config import Q0, KP, KD, MODES
from deploy.protocol.messages import LowCmd
from .command_manager import CommandManager, RESET_SPEED, SPEED_KEYS, quintic
from .hand_fk import HandFK
from .onnx_runner import rotation
from .safety import SafetySupervisor, _validated_kd, damping
from .zero_lock import ZeroLock


class Controller:
    def __init__(self, runner, cfg, log_dir=None, auto_engage=False):
        self.runner = runner
        self.safety = SafetySupervisor(cfg["safety"], log_dir)
        self.auto_engage = auto_engage
        half_height = cfg.get("box", {}).get("half_size", (.10, .10, .10))[2]
        self.manager = CommandManager(cfg["velocity"], cfg.get("planner"), box_half_height=half_height)
        self.zero_lock = ZeroLock(MODES[cfg["physics_mode"]]) if cfg.get("zero_lock", False) else None
        self.hand_fk = HandFK()
        self.hand_distance = None
        self.state = "PASSIVE"
        self.transitions = [self.state]
        damping_kd = cfg["safety"].get("damping_kd")
        self.damping_kd = None if damping_kd is None else _validated_kd(damping_kd, "damping_kd")
        passive_kd = cfg["safety"].get("passive_kd")
        self.passive_kd = (np.full(29, 2.) if passive_kd is None
                           else _validated_kd(passive_kd, "passive_kd"))
        self.low = LowCmd(Q0, np.zeros(29), self.passive_kd.copy())
        self.lock_ready = False
        self._fault_dumped = False
        self.cmd = np.array([0., 0, 0, 1, 0, 0, 0, .76, 0, 0], np.float32)
        self.depth = None
        self.reason = None
        self.start = 0.
        self.inferences = 0
        self.resetting = False
        self.reset_prev_sim_time = 0.

    def _reset_commands(self):
        # Keep the operator's speed settings, never carry pressed keys across a reset.
        previous = self.manager
        self.manager = CommandManager(previous.config, previous.planner_cfg,
                                      box_half_height=previous.box_half_height)
        self.manager.hold_speed[:] = previous.hold_speed

    @property
    def display_status(self):
        if self.state == "LOCK_DEFAULT_POSE" and self.lock_ready:
            return "LOCK_DEFAULT_POSE    READY (press A / Enter)"
        detail = self.manager.status if self.state == "POLICY_ACTIVE" else self.reason
        return f"{self.state}    {detail}" if detail else self.state

    def enter(self, state, now, s):
        if self.state == "ESTOP":
            return
        if self.zero_lock is not None:
            self.zero_lock.reset()
        self.state, self.start = state, now
        self.lock_ready = False
        self.transitions.append(state)
        if state == "PASSIVE":
            self.low = LowCmd(Q0, np.zeros(29), self.passive_kd.copy())
            self._fault_dumped = False
            self.safety.reset_streaks()
        if state in ("DAMPING", "ESTOP"):
            self.low = damping(self.damping_kd)
            self.resetting = False
        if state == "LOCK_DEFAULT_POSE":
            self.initial = s.q.copy()
            self._reset_commands()
            self.reason = None
            self._fault_dumped = False
            self.resetting = False
            self.safety.reset_streaks()
            self.runner.reset(s)
        if state == "POLICY_ACTIVE":
            self.runner.reset(s)

    def fault(self, reason, now, s):
        if self.state not in ("DAMPING", "ESTOP"):
            self.reason = reason
            self._fault_dumped = False
            self.enter("DAMPING", now, s)

    def tick(self, now, s, keys=(), policy_tick=False, extra=None):
        if self.state == "ESTOP":
            return self.low
        slack = s.gantry == "SLACK"
        if "O" in keys or "o" in keys:
            self.enter("ESTOP", now, s)
        elif "[" in keys:
            self.enter("DAMPING", now, s)
        else:
            # A key may arrive between policy ticks. Refresh the guard without
            # counting an extra stable sample or delaying emergency controls.
            if keys and self.state == "POLICY_ACTIVE":
                self.manager.observe(s.contacts, upright=self._upright(s), slack=slack)
            for key in keys:
                if key == "0":
                    # Stay compliant until the peer confirms the post-reset hoisted state.
                    self.reset_prev_sim_time = float(s.time)
                    self.resetting = True
                    self.reason = None
                    self._reset_commands()
                    self.enter("PASSIVE", now, s)
                elif key == "]" and self.state in ("PASSIVE", "DAMPING") and not self.resetting:
                    self.enter("LOCK_DEFAULT_POSE", now, s)
                elif key == "A_ENGAGE":
                    continue
                elif key in ("B", "N", "M"):
                    self.manager.clear_box_memory()
                elif self.state == "POLICY_ACTIVE" or key in SPEED_KEYS or key == RESET_SPEED:
                    self.manager.key(key)
            if self.resetting:
                if s.gantry == "HOISTED" and (s.time < self.reset_prev_sim_time or s.time <= .02):
                    self.enter("LOCK_DEFAULT_POSE", now, s)
            if self.state == "LOCK_DEFAULT_POSE":
                t = (now-self.start)/2
                self.low = LowCmd(self.initial+(Q0-self.initial)*quintic(t), KP, KD)
                self.lock_ready = t >= 1-1e-9
                if self.lock_ready and (self.auto_engage or "ENTER" in keys or "A_ENGAGE" in keys):
                    self.enter("POLICY_ACTIVE", now, s)
                    policy_tick = True
        if self.zero_lock is not None:
            self.zero_lock.update(s, self.state == "POLICY_ACTIVE" and self.manager.zero_requested())
        if s.depth is not None:
            self.depth = s.depth
        if policy_tick and self.state != "ESTOP" and self.depth is not None and not self.resetting:
            active = self.state == "POLICY_ACTIVE"
            self.hand_distance = self.hand_fk.distance(s.q)
            if active:
                self.cmd = self.manager.step(self.depth, s.contacts, self.zero_lock,
                                             upright=self._upright(s), slack=slack,
                                             hand_distance=self.hand_distance)
            reason = self.safety.check(s, self.depth, self.cmd, active,
                                       placing=self.manager.placing_box,
                                       picking=self.manager.picking_floor,
                                       approaching=self.manager.approaching_crouch,
                                       bend_phase=self.manager.bend_phase)
            if not reason and active:
                target, actions, z = self.runner.step(s, self.depth, self.cmd,
                                                      arm_return=self.manager.arm_return)
                self.inferences += 1
                reason = self.safety.outputs(actions, z)
                if not reason:
                    self.low = LowCmd(target, KP, KD)
            if reason:
                self.fault(reason, now, s)
        need_fault_dump = bool(self.reason and self.state == "DAMPING" and not self._fault_dumped)
        if policy_tick or self.state == "ESTOP" or need_fault_dump:
            record = dict(time=now, state=self.state, gantry=s.gantry, reason=self.reason)
            record.update(mode=self.manager.mode+1, phase=self.manager.phase, notice=self.manager.notice,
                          placing_box=self.manager.placing_box, picking_floor=self.manager.picking_floor,
                          approaching_crouch=self.manager.approaching_crouch,
                          bend_phase=self.manager.bend_phase,
                          arm_return=self.manager.arm_return if self.state == "POLICY_ACTIVE" else 0.,
                          contacts={k: bool(v) for k, v in vars(s.contacts).items()})
            if self.hand_distance is not None and np.isfinite(self.hand_distance):
                record["hand_distance"] = float(self.hand_distance)
            if (self.depth is not None and self.depth.box_visible
                    and np.isfinite([self.depth.box_height, self.depth.box_range]).all()):
                record.update(box_height=float(self.depth.box_height), box_range=float(self.depth.box_range))
            if np.isfinite(s.quat).all():
                record["quat"] = s.quat.tolist()
                record["tilt_deg"] = float(np.degrees(np.arccos(np.clip(rotation(s.quat)[2, 2], -1., 1.))))
            if np.isfinite(s.pelvis_z) and np.isfinite(s.q).all() and np.isfinite(self.cmd).all():
                record.update(pelvis_z=float(s.pelvis_z), q=s.q.tolist(), cmd=self.cmd.tolist(),
                              target=self.low.q_des.tolist())
            if extra:
                record.update(extra)
            self.safety.frames.append(record)
            if need_fault_dump:
                self.safety.dump()
                self._fault_dumped = True
        return self.low

    @staticmethod
    def _upright(s):
        # Same pelvis height and orientation as CarryStudentTask.upright.
        return s.pelvis_z >= .60 and rotation(s.quat)[2, 2] >= .80

    def done(self, now):
        return self.state == "ESTOP" and now-self.start >= .3-1e-9

    def finish(self):
        if self.state == "ESTOP" or (self.reason and not self._fault_dumped):
            self.safety.dump()
