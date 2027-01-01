import numpy as np

from .keyboard_input import MODE_KEYS, MOVE_KEYS

FREE_MOVE, APPROACH_LIFT, CARRY_MOVE, LOWER_PLACE = range(4)
STAND = np.array([.76, 0., 0.])
CARRY = np.array([.76, 0., .05])
LIMIT = np.array([.015, .065, .025])
SPEED_KEYS = {"U": (0, 1), "J": (0, -1), "I": (1, 1), "K": (1, -1),
              "=": (2, 1), "+": (2, 1), "-": (2, -1)}
RESET_SPEED = "L"
ARM_RETURN_TICKS = 50  # One second at the fixed policy rate.
ARM_RAMP_TICKS = 20
FLOOR_MEMORY_TICKS = 150  # Three seconds to cover blind-zone entry under Gemini 335.


def quintic(u):
    t = min(1., max(0., u))
    return t**3*(10+t*(-15+6*t))


def replay_quintic_pose(start, target, pose, age, duration=60):
    desired = start+(target-start)*quintic(age/duration)
    return pose+np.clip(desired-pose, -LIMIT, LIMIT)


class CommandManager:
    """Guard the 1 -> 2 -> 3 -> 4 -> 1 cycle at the policy rate.

    Before pickup or lowering starts, an operator can back out to 1 or 3.
    Once committed, both Auto and Manual must satisfy the same sensor checks.
    """

    def __init__(self, config, planner_cfg=None, *, box_half_height=.10):
        self.config = config
        self.planner_cfg = dict(planner_cfg or {})
        self.approach_range_m = float(self.planner_cfg.get("approach_range_m", .85))
        self.approach_stop_range_m = float(self.planner_cfg.get("approach_stop_range_m", .38))
        self.place_range_m = float(self.planner_cfg.get("place_range_m", .90))
        self.box_half_height = float(box_half_height)
        self.active_box_half_height = self.box_half_height
        self.place_settle_ticks = int(self.planner_cfg.get("place_settle_ticks", 15))
        self.lift_ticks = int(self.planner_cfg.get("lift_ticks", 60))
        self.lift_stable_ticks = int(self.planner_cfg.get("lift_stable_ticks", 30))
        self.stand_stable_ticks = int(self.planner_cfg.get("stand_stable_ticks", 25))
        self.drop_ticks = int(self.planner_cfg.get("drop_ticks", 15))
        self.release_ticks = int(self.planner_cfg.get("release_ticks", 4))
        self.min_hand_distance_m = float(self.planner_cfg.get("min_hand_distance_m", .15))
        self.missed_grasp_ticks = int(self.planner_cfg.get("missed_grasp_ticks", 15))
        self.direct_mode_select = bool(self.planner_cfg.get("direct_mode_select", False))
        self.ramp_motion = bool(config.get("ramp_motion", False))
        if not np.isfinite(self.min_hand_distance_m) or self.min_hand_distance_m < 0.:
            raise ValueError("min_hand_distance_m must be finite and nonnegative")
        if min(self.lift_ticks, self.lift_stable_ticks, self.stand_stable_ticks,
               self.drop_ticks, self.release_ticks, self.place_settle_ticks,
               self.missed_grasp_ticks) < 1:
            raise ValueError("planner tick counts must be positive")
        self.velocity = np.zeros(3)
        self.request = np.zeros(3)
        self.default_speed = np.clip(config.get("hold", (.22, .25, .50)), 0., config["limit"])
        self.hold_speed = self.default_speed.copy()
        self.speed_step = config.get("adjust", (.02, .05, .10))
        back_limit = config.get("backward_limit")
        if back_limit is None:
            self.backward_limit = None
        else:
            back_limit = float(back_limit)
            if not np.isfinite(back_limit) or back_limit <= 0.:
                raise ValueError("backward_limit must be finite and positive")
            self.backward_limit = back_limit
        self._down = set()
        self.auto = True
        self.pose = STAND.copy()
        self.hands = 0
        self.upright = self.slack = False
        self.released = False
        self.surface = None
        self.clear_box_memory()
        self._enter(FREE_MOVE)

    def clear_box_memory(self):
        self.box_height = self.box_range = self.box_support = self.box_seen_age = None
        self.recent_floor_samples = 0
        self.floor_samples = 0
        self.floor_latched = False
        self.planned_height = None
        self.active_box_half_height = self.box_half_height

    def _is_floor_box(self, box_height, box_range, support_height):
        max_floor_z = max(self.active_box_half_height * 1.8, self.active_box_half_height + .08)
        return (box_height is not None and box_range is not None
                and 0. < box_range <= self.approach_range_m
                and (support_height or 0.) <= .02
                and 0. < box_height <= max_floor_z)

    def _has_recent_floor(self):
        return (self.recent_floor_samples >= 2
                and self.box_seen_age is not None
                and self.box_seen_age <= FLOOR_MEMORY_TICKS
                and self._is_floor_box(self.box_height, self.box_range, self.box_support))

    def goal(self, target):
        self.start, self.target, self.age = self.pose.copy(), np.array(target), 0

    def zero_requested(self):
        return self.mode in (FREE_MOVE, CARRY_MOVE) and not self.request.any() and not self.velocity.any()

    @property
    def waiting_to_place(self):
        return self.mode == LOWER_PLACE and not (self.crouching or self.released)

    @property
    def placing_box(self):
        """Confirmed grasp in this lowering sequence, through the rise after release."""
        return self.auto and self.mode == LOWER_PLACE and self.place_grip >= 2

    @property
    def approaching_crouch(self):
        """Active Auto approach crouch or initial lift (moderate lean allowance)."""
        return bool(self.auto and self.slack and self.mode == APPROACH_LIFT
                    and (self.crouching or self.lifting))

    @property
    def picking_floor(self):
        """A latched low target, during the deep reach and lift recovery."""
        return bool(self.approaching_crouch and self.floor_latched
                    and (self.lifting or self.pose[1] >= .45 or self.target[1] >= 1.0))

    @property
    def bend_phase(self):
        if self.mode == APPROACH_LIFT:
            if self.lifting:
                return "lift"
            if self.crouching:
                return "approach"
        elif self.mode == LOWER_PLACE:
            if self.released:
                return "rise"
            if self.crouching:
                return "lower"
        return None

    def observe(self, contacts, *, upright, slack):
        """Refresh key guards without advancing the 50 Hz stability counters."""
        self.hands = int(contacts.left_wrist) + int(contacts.right_wrist)
        self.upright, self.slack = upright, slack

    @property
    def lift_ready(self):
        return (self.lifting and self.lift_age >= self.lift_ticks
                and self.stable >= self.lift_stable_ticks and self.hands == 2 and self.upright)

    @property
    def stand_ready(self):
        return (self.released and self.release_age >= self.lift_ticks
                and self.stable >= self.stand_stable_ticks and not self.hands and self.upright)

    @property
    def phase(self):
        if self.mode == FREE_MOVE:
            return "FREE"
        if self.mode == APPROACH_LIFT:
            if self.lift_ready:
                return "READY [3]"
            return "LIFTING" if self.lifting else "APPROACH"
        if self.mode == CARRY_MOVE:
            return "CARRY"
        if self.stand_ready:
            return "READY [1]"
        if self.released:
            return "RISING"
        return f"LOWERING {self.surface}" if self.crouching else "STOPPING [3 cancel]"

    @property
    def status(self):
        mode = "Auto" if self.auto else "Manual"
        return f"{mode} mode={self.mode+1} {self.phase} {self.notice}".rstrip()

    def _notify(self, message):
        self.notice, self.notice_ticks = message, 75  # 1.5 s at policy rate
        self._notice_phase = self.phase

    def _blocked(self, mode):
        if not self.slack:
            return "wait for SLACK"
        if self.direct_mode_select:
            if mode != FREE_MOVE and not self.upright:
                return "stand upright first"
            return None
        if self.mode == FREE_MOVE:
            if mode != APPROACH_LIFT:
                return "use 2 to pick up"
            if not self.upright:
                return "stand upright first"
        elif self.mode == APPROACH_LIFT:
            if self.lift_ready:
                return None if mode == CARRY_MOVE else "confirm with 3"
            if self.lifting:
                return "finish lift"
            if mode != FREE_MOVE:
                return "need grip and lift"
            if self.hands:
                return "wrist contact"
        elif self.mode == CARRY_MOVE:
            if mode != LOWER_PLACE:
                return "use 4 to place"
            if not self.upright:
                return "stand upright first"
            if self.hands != 2 or self.grip < 2:
                return "need steady grip"
        elif self.released:
            if self.stand_ready:
                return None if mode == FREE_MOVE else "confirm with 1"
            return "finish rise"
        elif self.crouching:
            return "finish lowering"
        elif mode != CARRY_MOVE or self.hands != 2 or self.grip < 2:
            return "3 cancels with grip"
        return None

    def select(self, mode):
        """All operator requests go through the same guards, including Manual."""
        if mode == self.mode:
            return
        reason = self._blocked(mode)
        if reason:
            self._notify(f"LOCK {mode+1} - {reason}")
            return
        self._enter(mode)

    def _enter(self, mode):
        # Seed recent floor memory right after releasing a box onto the floor
        # so an immediate re-pickup works even inside the camera's close blind zone.
        if mode == FREE_MOVE and self.released and self.surface == "FLOOR":
            self.box_height = self.active_box_half_height
            self.box_support = 0.
            self.box_range = min(self.box_range or .45, self.approach_range_m)
            self.box_seen_age = 0
            self.recent_floor_samples = 2
        # Only a completed release starts this transition, in Auto or Manual.
        # Keep its clock independent of pose edits, key repeat and movement.
        self._arm_ticks = ARM_RETURN_TICKS if mode == FREE_MOVE and self.released else 0
        self.arm_return = 0.
        self.mode = mode
        self.notice, self.notice_ticks = "", 0
        self.planned = False
        self.planned_height = None
        self.stable = self.lost = self.close_hands = self.lift_age = self.release = self.release_age = 0
        self.place_grip = 0
        self.floor_samples = 0
        self.floor_latched = False
        self.surface = None
        if mode in (FREE_MOVE, APPROACH_LIFT):
            self.grip = 0
        self.lifting = self.released = self.crouching = False
        if mode == FREE_MOVE:
            self.goal(STAND)
        elif mode == CARRY_MOVE:
            self.goal(CARRY)
        elif mode == LOWER_PLACE:
            self._stop()
            self.goal(CARRY)
        elif self.box_range is None or self.box_range <= self.approach_range_m:
            self.crouch(self.box_height)
            if self.auto and self.planned and self._has_recent_floor():
                self.floor_samples = 2
                self.floor_latched = True
        else:
            self.goal(STAND)

    def crouch(self, height):
        self.crouching = True
        self.planned = height is not None
        self.planned_height = float(height) if self.planned else None
        h = height if self.planned else .42
        z = np.clip(h+.12, .28, .70)
        self.goal([z, np.clip((.8-h)*2.2, .25, 1.20), h-z])

    def _motion_key(self, k):
        """Apply a press or release to one axis, independent of key repeat."""
        key = k[-1]
        if k.startswith("-"):
            self._down.discard(key)
        elif not self.lifting and self.mode != LOWER_PLACE:
            self._down.add(key)
        self._apply_axis(MOVE_KEYS.index(key) // 2)

    def _apply_axis(self, axis):
        positive, negative = MOVE_KEYS[2*axis:2*axis+2]
        sign = (positive in self._down) - (negative in self._down)
        # The next policy tick sees the fixed target, including zero on release.
        target = sign*self.hold_speed[axis]
        if axis == 0 and target < 0. and self.backward_limit is not None:
            target = max(target, -self.backward_limit)
        if self.ramp_motion:
            self.request[axis] = target
        else:
            self.request[axis] = self.velocity[axis] = target

    def _adjust_speed(self, k):
        if k == RESET_SPEED:
            self.hold_speed[:] = self.default_speed
        else:
            axis, direction = SPEED_KEYS[k]
            step = self.speed_step[axis]
            speed = round(self.hold_speed[axis] + direction*step, 8)
            self.hold_speed[axis] = np.clip(speed, step, self.config["limit"][axis])
        # Tuning at rest must never initiate movement or interrupt a scripted stop.
        for axis in range(3):
            if not self._down.isdisjoint(MOVE_KEYS[2*axis:2*axis+2]):
                self._apply_axis(axis)

    def key(self, k):
        if k in SPEED_KEYS or k == RESET_SPEED:
            self._adjust_speed(k)
        elif k == "ENTER":
            if self.mode in (APPROACH_LIFT, LOWER_PLACE):
                self._notify("LOCK Enter - finish action")
            else:
                self.auto = not self.auto
                if self.auto:
                    self.goal(STAND if self.mode == FREE_MOVE else CARRY)
        elif k in MODE_KEYS:
            self.select(int(k)-1)
        elif k in ("X", " "):
            self._down.clear()
            self.request[:] = 0
        elif k in MOVE_KEYS or (k.startswith("-") and k[1:] in MOVE_KEYS):
            self._motion_key(k)
        elif not self.auto and not (self.lifting or self.released) and k in "RFTGYH":
            i, sign = divmod("RFTGYH".index(k), 2)
            target = self.target.copy()
            target[i] += (1-2*sign)*(.03, .08, .02)[i]
            self.goal(np.clip(target, [.28, -.3, -.4], [.82, 1.5, .4]))

    def _stop(self):
        self._down.clear()
        self.request[:] = 0.
        self.velocity[:] = 0.

    def _approach(self, depth):
        if not self.lifting:
            if (self.auto and self.approach_stop_range_m > 0
                    and self.box_range is not None and 0. < self.box_range <= self.approach_stop_range_m
                    and self.request[0] > 0.):
                self.request[0] = 0.
            if not self.crouching and (self.box_range is None or self.box_range <= self.approach_range_m):
                self.crouch(self.box_height)
            elif (self.auto and self.crouching and not self.hands and depth.box_visible
                  and 0. < depth.box_range <= self.approach_range_m
                  and (not self.planned
                       or (self.planned_height is not None
                           and abs(depth.box_height - self.planned_height) > .08))):
                self.crouch(depth.box_height)
            # Confirm the floor target from live sight or recent pre-blind-zone memory,
            # then latch it so wrist tipping or arm occlusion cannot drop the allowance.
            if self.auto and self.crouching and self.planned:
                if depth.box_visible:
                    if self._is_floor_box(depth.box_height, depth.box_range, depth.support_height):
                        self.floor_samples = min(2, self.floor_samples+1)
                        if self.floor_samples >= 2:
                            self.floor_latched = True
                    elif not self.floor_latched:
                        self.floor_samples = 0
                    elif (not self.hands and self.pose[1] < .55
                          and ((depth.support_height or 0.) > .02
                               or depth.box_range > self.approach_range_m)):
                        self.floor_latched = False
                        self.floor_samples = 0
                elif not self.floor_latched:
                    if self._has_recent_floor():
                        self.floor_samples = 2
                        self.floor_latched = True
                    else:
                        self.floor_samples = 0
            if self.grip >= 2:
                self.lifting, self.crouching = True, False
                self._stop()
                self.goal(CARRY)
            return
        self.lift_age += 1
        self.stable = self.stable+1 if self.hands == 2 and self.upright else 0
        if self.auto and self.lift_ready:
            self._enter(CARRY_MOVE)

    def _place(self, depth):
        if not self.released:
            if not self.crouching:
                self.stable = self.stable+1 if self.grip >= 2 and self.upright else 0
                if self.stable < self.place_settle_ticks:
                    return
                self.stable = 0
                # Latch the surface for the whole bend. The box can obscure the
                # pickup table, and a table seen earlier may now be behind us.
                height = self.active_box_half_height
                if depth.support_height > 0:
                    height += depth.support_height
                elif depth.table_visible and 0 < depth.place_table_range <= self.place_range_m:
                    # The arms also reach forward while lowering near a table edge.
                    height = max(height, depth.place_table_height)
                self.surface = "TABLE" if height > self.active_box_half_height else "FLOOR"
                self.crouch(height)
            # Only a fresh grip while lowering can open the bend safety window.
            if self.place_grip < 2:
                self.place_grip = self.place_grip+1 if self.hands == 2 else 0
            if self.direct_mode_select:
                return
            self.release = self.release+1 if not self.hands else 0
            if self.release >= self.release_ticks:
                self.released, self.crouching = True, False
                self._stop()
                self.goal(STAND)
            return
        self.release_age += 1
        self.stable = self.stable+1 if not self.hands and self.upright else 0
        if self.auto and self.stand_ready:
            self._enter(FREE_MOVE)

    def _advance(self, depth, hand_distance=None):
        checking_grasp = ((self.mode == APPROACH_LIFT and (self.crouching or self.lifting))
                          or self.mode == CARRY_MOVE
                          or self.waiting_to_place)
        if (self.min_hand_distance_m > 0. and checking_grasp
                and hand_distance is not None and np.isfinite(hand_distance)):
            self.close_hands = self.close_hands + 1 if hand_distance < self.min_hand_distance_m else 0
            if self.close_hands >= self.missed_grasp_ticks:
                self._stop()
                self._enter(FREE_MOVE)
                self._notify(f"Missed box (hands {hand_distance:.2f}m) - FREE")
                return
        else:
            self.close_hands = 0
        self.grip = min(2, self.grip+1) if self.hands == 2 else 0
        # A brief gap in wrist contact is common when taking the box off a table.
        if not self.direct_mode_select and (self.lifting or self.mode == CARRY_MOVE or self.waiting_to_place):
            self.lost = self.lost+1 if not self.hands else 0
            if self.lost >= self.drop_ticks:
                self._stop()
                self._enter(FREE_MOVE)
                self._notify("Grip lost - stopped")
                return
        if self.mode == APPROACH_LIFT:
            self._approach(depth)
        elif self.mode == LOWER_PLACE:
            self._place(depth)

    def step(self, depth, contacts, zero_lock=None, *, upright=False, slack=True, hand_distance=None):
        self.observe(contacts, upright=upright, slack=slack)
        if depth.box_visible:
            self.box_height, self.box_range = depth.box_height, depth.box_range
            self.box_support = depth.support_height
            if getattr(depth, "box_half_height", 0.) > 0.:
                self.active_box_half_height = float(depth.box_half_height)
            self.box_seen_age = 0
            if self._is_floor_box(depth.box_height, depth.box_range, depth.support_height):
                self.recent_floor_samples = min(2, self.recent_floor_samples+1)
            elif self.mode != APPROACH_LIFT or not self.floor_latched:
                self.recent_floor_samples = 0
        elif self.box_seen_age is not None:
            self.box_seen_age += 1
            if self.box_seen_age > FLOOR_MEMORY_TICKS and not self.floor_latched:
                self.recent_floor_samples = 0
        if self.slack:
            self._advance(depth, hand_distance=hand_distance)
        else:
            # Stable intervals cannot span a re-hoist.
            self.stable = self.lost = self.close_hands = self.release = self.grip = self.place_grip = 0
            self.floor_samples = 0
            self.floor_latched = False
            self.recent_floor_samples = 0
            self._arm_ticks = 0
        # Fade smoothly toward the empty-handed arm pose and back to the policy.
        t = min(self._arm_ticks, ARM_RETURN_TICKS-self._arm_ticks)
        self.arm_return = .60*quintic(t/ARM_RAMP_TICKS)
        if self._arm_ticks:
            self._arm_ticks -= 1
        if self.notice_ticks:
            self.notice_ticks -= 1
            if not self.notice_ticks or self.phase != self._notice_phase:
                self.notice, self.notice_ticks = "", 0
        delta = np.array(self.config["acceleration"])*.02
        self.velocity += np.clip(self.request-self.velocity, -delta, delta)
        v = self.velocity.copy()
        if np.hypot(*v[:2]) < .015:
            v[:2] = 0
        if abs(v[2]) < .02:
            v[2] = 0
        # A sub-deadzone correction must never enter the operator request or ramp.
        if zero_lock is not None and zero_lock.locked and self.zero_requested():
            v += zero_lock.correction
        self.age += 1
        self.pose = replay_quintic_pose(self.start, self.target, self.pose, self.age)
        # The policy can start bending from the mode alone, even with a carry
        # pose. Keep holding the box until the robot settles.
        policy_mode = CARRY_MOVE if self.waiting_to_place else self.mode
        return np.concatenate((v, np.eye(4)[policy_mode], self.pose)).astype(np.float32)
