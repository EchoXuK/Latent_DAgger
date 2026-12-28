"""World-frame pelvis suspension with independent horizontal and lift release."""
import math

import mujoco as mj
import numpy as np


class Gantry:
    def __init__(self, m, d, cfg):
        self.cfg = cfg
        self.body = m.body("pelvis").id
        self.weight = -m.body_subtreemass[self.body]*m.opt.gravity[2]
        self.anchor(d)
        self.enter("HOISTED", d)
        self.z_ref = cfg["height"]
        self.alpha = self.lateral = 1.

    def anchor(self, d):
        self.xy = d.qpos[:2].copy()
        mat = d.xmat[self.body]
        yaw = math.atan2(mat[3], mat[0])
        self.ref = np.array([math.cos(yaw/2), 0., 0., math.sin(yaw/2)])

    def enter(self, state, d):
        self.state, self.start = state, d.time

    def key(self, key, d):
        if key == "9" and self.state == "HOISTED":
            self.enter("LOWERING", d)
        if key == "8" and self.state not in ("HOISTED", "HOISTING"):
            self.anchor(d)
            self.initial = d.qpos[2], self.alpha, self.lateral
            self.enter("HOISTING", d)

    def catch(self, d, wrench):
        c = self.cfg
        rot = np.empty(9)
        mj.mju_quat2Mat(rot, d.qpos[3:7])
        rot = rot.reshape(3, 3)
        tilted = rot[2, 2] < math.cos(math.radians(50))
        if tilted or d.qpos[2] < .40:
            anchor = .62 if tilted else .45
            lift = c["kz"]*max(0., anchor-d.qpos[2]) - c["dz"]*d.qvel[2]
            wrench[2] = np.clip(lift, 0, 1500)
        if tilted:
            # Align pelvis up with world up. Leave yaw unconstrained.
            axis = np.cross(rot[:, 2], [0., 0., 1.])
            omega = rot @ d.qvel[3:6]
            torque = .1*c["krot"]*axis[:2] - .25*c["drot"]*omega[:2]
            wrench[3:5] = np.clip(torque, -300, 300)

    def apply(self, d, contacts):
        c = self.cfg
        t = max(0., d.time-self.start)
        pos, vel = d.qpos[:3], d.qvel[:3]
        wrench = d.xfrc_applied[self.body]
        wrench[:] = 0
        if self.state == "LOWERING":
            u = .5-.5*math.cos(math.pi*min(1., t/1.5))
            self.z_ref = c["height"] + (c["lowered"]-c["height"])*u
            if t >= 1.5 or (contacts.left_foot and contacts.right_foot):
                self.enter("RELEASING", d)
        elif self.state == "RELEASING":
            self.alpha, self.lateral = max(0., 1-t/.8), max(0., 1-t/.5)
            if t >= .8:
                self.enter("SLACK", d)
        elif self.state == "HOISTING":
            z, a, b = self.initial
            u = .5-.5*math.cos(math.pi*min(1., t/.5))
            self.z_ref = z+(c["height"]-z)*u
            self.alpha, self.lateral = a+(1-a)*u, b+(1-b)*u
            if t >= .5:
                self.enter("HOISTED", d)
        if self.state == "SLACK":
            if c["safety_harness"]:
                self.catch(d, wrench)
            return
        wrench[:2] = self.lateral*(c["kxy"]*(self.xy-pos[:2])-c["dxy"]*vel[:2])
        wrench[2] = self.alpha*(c["kz"]*(self.z_ref-pos[2])-c["dz"]*vel[2]+self.weight)
        # MuJoCo's free-joint rotation increments are local. Rotate the PD vector to world.
        err = np.empty(3)
        mj.mju_subQuat(err, self.ref, d.qpos[3:7])
        r = np.empty(9)
        mj.mju_quat2Mat(r, d.qpos[3:7])
        wrench[3:] = self.lateral*(r.reshape(3, 3) @ (c["krot"]*err-c["drot"]*d.qvel[3:6]))
        np.clip(wrench[:3], -1500, 1500, out=wrench[:3])
        np.clip(wrench[3:], -300, 300, out=wrench[3:])
