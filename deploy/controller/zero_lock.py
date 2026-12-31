"""Double-support dead reckoning. The controller never receives the simulated root XY."""
import math

import mujoco as mj
import numpy as np

from deploy.config import G1_JOINT_NAMES, ROOT


class ZeroLock:
    def __init__(self, hz):
        self.max_gap = 3. / hz
        model = self.model = mj.MjModel.from_xml_path(str(ROOT.parent / "data/g1_carry/g1_29dof.xml"))
        self.data = mj.MjData(model)
        self.q_idx = [model.joint(name).qposadr[0] for name in G1_JOINT_NAMES]
        self.v_idx = [model.joint(name).dofadr[0] for name in G1_JOINT_NAMES]
        self.feet = [model.body(side + "_ankle_roll_link").id for side in ("left", "right")]
        self.jac = np.empty((3, model.nv))
        self.correction = np.zeros(3)
        self.reset()

    def reset(self):
        self.locked = False
        self.anchor = self.start = self.last = None
        self.yaw_lock = 0.
        self.correction.fill(0.)

    def _kinematics(self, state):
        d, m = self.data, self.model
        # The free root stays at the origin. Gyro is in free-joint (pelvis) coordinates.
        d.qpos[3:7] = state.quat / np.linalg.norm(state.quat)
        d.qpos[self.q_idx] = state.q
        d.qvel[3:6] = state.gyro
        d.qvel[self.v_idx] = state.qd
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        points, velocities = [], []
        for foot in self.feet:
            # Midpoint of the four sole spheres at the ground contact plane.
            point = d.xpos[foot] + d.xmat[foot].reshape(3, 3) @ (.035, 0., -.035)
            mj.mj_jac(m, d, self.jac, None, point, foot)
            points.append(point[:2])
            velocities.append(self.jac[:2] @ d.qvel)
        yaw = math.atan2(d.xmat[1, 3], d.xmat[1, 0])
        return np.mean(points, axis=0), np.asarray(velocities), yaw

    def update(self, state, enabled):
        t = state.time
        if not (enabled and state.gantry == "SLACK" and state.contacts.left_foot and state.contacts.right_foot
                and math.isfinite(t) and np.isfinite(state.q).all() and np.isfinite(state.qd).all()
                and np.isfinite(state.gyro).all() and .9 <= np.linalg.norm(state.quat) <= 1.1):
            self.reset()
            return
        if self.last is not None:
            if t == self.last:
                return
            if t < self.last or t - self.last > self.max_gap + 1e-9:
                self.reset()
        self.last = t
        mid, velocity, yaw = self._kinematics(state)
        # Inconsistent supports cannot supply a displacement measurement.
        if np.linalg.norm(velocity[0] - velocity[1]) > .06:
            self.reset()
            return
        if not self.locked:
            if np.linalg.norm(velocity, axis=1).max() >= .03:
                self.start = None
                return
            if self.start is None:
                self.start = t
            if t - self.start < .30 - 1e-9:
                return
            self.locked = True
            self.anchor, self.yaw_lock = mid.copy(), yaw
        # Stationary world feet imply delta_pelvis = -(mid - anchor).
        c, s = math.cos(yaw), math.sin(yaw)
        local = np.array([[c, s], [-s, c]]) @ (self.anchor - mid)
        self.correction[:2] = -1.3 * local
        norm = np.linalg.norm(self.correction[:2])
        if norm > .06:
            self.correction[:2] *= .06 / norm
        self.correction[2] = np.clip(-1.5 * math.remainder(yaw - self.yaw_lock, math.tau), -.10, .10)
