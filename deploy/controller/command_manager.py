import numpy as np

FREE_MOVE, APPROACH_LIFT, CARRY_MOVE, LOWER_PLACE = range(4)
STAND = np.array([.76, 0., 0.])
CARRY = np.array([.76, 0., .05])
LIMIT = np.array([.015, .065, .025])


def quintic(u):
    t = min(1., max(0., u))
    return t**3*(10+t*(-15+6*t))


def replay_quintic_pose(start, target, pose, age, duration=60):
    desired = start+(target-start)*quintic(age/duration)
    return pose+np.clip(desired-pose, -LIMIT, LIMIT)


class CommandManager:
    def __init__(self, config, planner_cfg=None):
        self.config = config
        self.planner_cfg = dict(planner_cfg or {})
        self.approach_range_m = float(self.planner_cfg.get("approach_range_m", .85))
        self.approach_stop_range_m = float(self.planner_cfg.get("approach_stop_range_m", 0.38))
        self.place_range_m = float(self.planner_cfg.get("place_range_m", .90))
        self.lift_ticks = int(self.planner_cfg.get("lift_ticks", 60))
        self.release_ticks = int(self.planner_cfg.get("release_ticks", 4))
        self.velocity = np.zeros(3)
        self.request = np.zeros(3)
        self.mode, self.auto = FREE_MOVE, True
        self.pose = STAND.copy()
        self.goal(STAND)
        self.grip = self.lift_age = self.release = self.release_age = 0
        self.lifting = self.held = self.released = self.crouching = False
        self.roi = [None, None]
        self.roi_range = [None, None]
        self.planned = False

    def goal(self, target):
        self.start, self.target, self.age = self.pose.copy(), np.array(target), 0

    def select(self, mode):
        self.mode = mode
        self.planned = False
        self.grip = self.lift_age = self.release = self.release_age = 0
        self.lifting = self.released = self.crouching = False
        if mode == FREE_MOVE:
            self.held = False
            self.goal(STAND)
        elif mode == CARRY_MOVE:
            self.goal(CARRY)
        elif mode == APPROACH_LIFT:
            if self.roi_range[0] is not None and self.roi_range[0] > self.approach_range_m:
                self.crouching = False
                self.goal(STAND)
            else:
                self.crouching = True
                self.crouch()
        else:
            if self.roi_range[1] is not None and self.roi_range[1] > self.place_range_m:
                self.crouching = False
                self.goal(CARRY)
            else:
                self.crouching = True
                self.crouch()

    def crouch(self):
        i = int(self.mode == LOWER_PLACE)
        h = self.roi[i] if self.roi[i] is not None else (.42, .45)[i]
        z = np.clip(h+.12, .42, .70)
        self.goal([z, np.clip((.8-h)*2.2, .25, 1.5), h-z])
        self.planned = self.roi[i] is not None

    def key(self, k):
        if k == "ENTER":
            self.auto = not self.auto
            if self.auto:
                self.select(self.mode)
        elif k in ("1", "2", "3", "4"):
            self.select(int(k)-1)
        elif k in ("X", " "):
            self.request[:] = 0
        elif k in "WSADQE":
            i, sign = divmod("WSADQE".index(k), 2)
            limit = self.config["limit"][i]
            self.request[i] = np.clip(self.request[i]+(1-2*sign)*self.config["step"][i], -limit, limit)
        elif not self.auto and k in "RFTGYH":
            i, sign = divmod("RFTGYH".index(k), 2)
            target = self.target.copy()
            target[i] += (1-2*sign)*(.03, .08, .02)[i]
            self.goal(np.clip(target, [.42, -.3, -.4], [.82, 1.5, .4]))

    def zero_requested(self):
        return self.mode in (FREE_MOVE, CARRY_MOVE) and not self.request.any() and not self.velocity.any()

    def step(self, depth, contacts, zero_lock=None):
        if depth.box_visible:
            self.roi[0] = depth.box_height
            self.roi_range[0] = depth.box_range
        if depth.table_visible:
            self.roi[1] = depth.place_table_height
            self.roi_range[1] = depth.place_table_range
        left, right = contacts.left_wrist, contacts.right_wrist
        both = left and right
        any_hand = left or right
        if self.mode != FREE_MOVE and any_hand:
            self.held = True
        if self.auto and self.mode == APPROACH_LIFT:
            if not self.lifting:
                if (self.approach_stop_range_m > 0 and self.roi_range[0] is not None
                        and self.roi_range[0] <= self.approach_stop_range_m and self.request[0] > 0.):
                    self.request[0] = 0.
                box_near = self.roi_range[0] is None or self.roi_range[0] <= self.approach_range_m
                if not self.crouching and box_near:
                    self.crouching = True
                    self.crouch()
                elif self.crouching and not self.planned and self.roi[0] is not None:
                    self.crouch()
                self.grip = self.grip+1 if both else 0
                if self.grip >= 2:
                    self.lifting = True
                    self.lift_age = 0
                    self.crouching = False
                    self.request[:] = 0.
                    self.velocity[:] = 0.
                    self.goal(CARRY)
            else:
                self.lift_age += 1
                if self.lift_age >= self.lift_ticks:
                    self.select(CARRY_MOVE)
        elif self.auto and self.mode == LOWER_PLACE:
            if not self.released:
                table_near = self.roi_range[1] is None or self.roi_range[1] <= self.place_range_m
                if not self.crouching and table_near:
                    self.crouching = True
                    self.crouch()
                elif self.crouching and not self.planned and self.roi[1] is not None:
                    self.crouch()
                ready_release = self.held and self.crouching and not any_hand
                self.release = self.release+1 if ready_release else 0
                if self.release >= self.release_ticks:
                    self.released = True
                    self.release_age = 0
                    self.crouching = False
                    self.request[:] = 0.
                    self.velocity[:] = 0.
                    self.goal(STAND)
            else:
                self.release_age += 1
                if self.release_age >= self.lift_ticks:
                    self.select(FREE_MOVE)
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
        return np.concatenate((v, np.eye(4)[self.mode], self.pose)).astype(np.float32)
