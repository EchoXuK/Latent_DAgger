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
        self.status = "UNKNOWN"
        self.last_valid = self.last_frame = -np.inf
        self.lost = 0
        self.baseline = None
        self.fault = None

    def goal(self, target):
        self.start, self.target, self.age = self.pose.copy(), np.array(target), 0

    def select(self, mode):
        if self.auto and mode in (CARRY_MOVE, LOWER_PLACE) and not self.held:
            return
        self.mode = mode
        self.fault = None
        self.grip = self.lift_age = self.release = self.release_age = self.lost = 0
        self.lifting = self.released = self.crouching = False
        self.status, self.last_valid = "UNKNOWN", -np.inf
        self.baseline = None
        if mode == FREE_MOVE:
            self.held = False
        self.goal(CARRY if mode in (CARRY_MOVE, LOWER_PLACE) else STAND)

    def recover(self):
        self.request[:] = 0.
        self.velocity[:] = 0.
        self.held = False
        self.select(FREE_MOVE)
        self.fault = "load lost"

    def key(self, k):
        if k == "ENTER":
            self.auto = not self.auto
            if self.auto:
                self.select(FREE_MOVE if self.mode in (CARRY_MOVE, LOWER_PLACE) and not self.held else self.mode)
        elif k in ("1", "2", "3", "4"):
            if not (self.auto and self.lifting and k != "1"):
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

    def step(self, measurement, now):
        pick, place = self.mode == APPROACH_LIFT, self.mode == LOWER_PLACE
        roi = measurement.table if place else measurement.box
        fresh = self.last_frame < measurement.stamp <= now + 1e-6 and now - measurement.stamp <= .160001
        if fresh:
            self.last_frame = measurement.stamp
        valid = fresh and roi is not None and np.isfinite(roi).all() and 0.02 < roi[0] < 1.25 and roi[1] > .05
        load = measurement.load
        if load is None or not np.isfinite(load).all():
            load = None
            valid = False
        if valid:
            self.last_valid = measurement.stamp
        self.status = "VALID" if valid else "STALE" if now-self.last_valid <= .160001 else "UNKNOWN"
        both = load is not None and load[0] and load[1]
        neither = load is not None and not (load[0] or load[1])
        freeze = False
        if self.auto and (pick or place) and not self.released and not self.lifting:
            near = valid and roi[1] <= (self.place_range_m if place else self.approach_range_m)
            if near and not self.crouching and load is not None and (not place or self.held):
                self.crouching = True
                h = roi[0]
                z = np.clip(h+.12, .42, .70)
                self.goal([z, np.clip((.8-h)*2.2, .25, 1.5), h-z])
                if pick:
                    self.baseline = roi[2]
            elif self.crouching and not near:
                freeze = self.status == "STALE"
                if not freeze:
                    self.crouching = False
                    self.goal(CARRY if self.held else STAND)
            if not valid:
                self.request[:] = 0.
            if pick:
                self.grip = self.grip+1 if both and near and self.crouching else 0
                if self.grip >= 2:
                    self.lifting, self.crouching = True, False
                    self.grip_height = load[2]
                    self.request[:] = self.velocity[:] = 0.
                    self.goal(CARRY)
            elif place:
                supported = self.crouching and near and measurement.supported and neither
                self.release = self.release+1 if supported else 0
                if self.release >= self.release_ticks:
                    self.released, self.held, self.crouching = True, False, False
                    self.request[:] = self.velocity[:] = 0.
                    self.goal(STAND)
        if self.auto and (self.lifting or self.held):
            self.lost = self.lost + 1 if (neither or load is None) and not self.release else 0
            if self.lost >= 3:
                self.recover()
            elif self.lifting:
                self.lift_age += 1
                if both and valid and roi[2] >= self.baseline + .05 and load[2] >= self.grip_height + .05:
                    self.held = True
                if self.lift_age >= self.lift_ticks and both and self.held:
                    self.select(CARRY_MOVE)
                elif self.lift_age >= 2*self.lift_ticks:
                    self.recover()
        if self.auto and self.released:
            self.release_age += 1
            if self.release_age >= self.lift_ticks:
                self.select(FREE_MOVE)
        accel = np.asarray(self.config["acceleration"], dtype=float)
        decel = np.asarray(self.config.get("deceleration", accel), dtype=float)
        change = self.request - self.velocity
        braking = (self.velocity != 0) & (change * self.velocity < 0)
        # Finish braking at zero before accelerating in the opposite direction.
        delta = np.where(braking, np.minimum(decel * .02, np.abs(self.velocity)), accel * .02)
        self.velocity += np.clip(change, -delta, delta)
        v = self.velocity.copy()
        if np.hypot(*v[:2]) < .015:
            v[:2] = 0
        if abs(v[2]) < .02:
            v[2] = 0
        if not freeze:
            self.age += 1
            self.pose = replay_quintic_pose(self.start, self.target, self.pose, self.age)
        mode = self.mode
        if self.auto and not self.crouching and not self.lifting and not self.released and not valid:
            mode = CARRY_MOVE if self.held else FREE_MOVE
        return np.concatenate((v, np.eye(4)[mode], self.pose)).astype(np.float32)
