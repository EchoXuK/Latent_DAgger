"""Differentiable forward kinematics of the robot in torch, built from its MJCF.

The same FK computes tracked-body poses and velocities for the reference motion, for logged
simulator states, and for world-model predictions, so the analytic reward head matches the
reward the simulator transitions are labeled with.
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch

from .robot import RobotSpec
from .rotations import axis_angle_to_mat, mm3, mv3, quat_to_mat


class Kinematics:
    def __init__(self, robot: RobotSpec, device: str):
        m = mujoco.MjModel.from_xml_path(robot.mjcf_path)
        self.device = device
        tracked = robot.tracked_bodies
        jname_to_idx = {n: i for i, n in enumerate(robot.joint_names)}
        # Include tracked fixed links such as the palms, and any parents needed by the FK.
        included = set()
        for b in range(1, m.nbody):
            if m.body_jntnum[b] or m.body(b).name in tracked:
                while b and b not in included:
                    included.add(b)
                    b = int(m.body_parentid[b])
        bodies, parent, joint_idx, axes, offs_p, offs_R = [], [], [], [], [], []
        mj_to_local = {}
        for b in sorted(included):  # MuJoCo orders parents first
            name = m.body(b).name
            fixed = m.body_jntnum[b] == 0
            jid = -1 if fixed else m.body_jntadr[b]
            mj_to_local[b] = len(bodies)
            bodies.append(name)
            if not fixed and m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                parent.append(-1)
                joint_idx.append(-1)
            else:
                parent.append(mj_to_local[m.body_parentid[b]])
                joint_idx.append(-1 if fixed else jname_to_idx[m.joint(jid).name])
            axes.append(np.zeros(3) if fixed else m.jnt_axis[jid].copy())
            offs_p.append(m.body_pos[b].copy())
            offs_R.append(m.body_quat[b].copy())
        self.body_names = bodies
        self.parent = parent
        self.joint_idx = joint_idx
        self.axes = torch.tensor(np.array(axes), dtype=torch.float32, device=device)
        self.off_p = torch.tensor(np.array(offs_p), dtype=torch.float32, device=device)
        self.off_R = quat_to_mat(torch.tensor(np.array(offs_R), dtype=torch.float32, device=device))
        self.tracked_idx = [bodies.index(n) for n in tracked]
        self.num_bodies = len(bodies)
        # joint limits (in joint_names order)
        lo, hi = np.zeros(robot.num_joints), np.zeros(robot.num_joints)
        for j in range(m.njnt):
            n = m.joint(j).name
            if n in jname_to_idx:
                lo[jname_to_idx[n]], hi[jname_to_idx[n]] = m.jnt_range[j]
        self.q_lo = torch.tensor(lo, dtype=torch.float32, device=device)
        self.q_hi = torch.tensor(hi, dtype=torch.float32, device=device)

    def body_chain(self, names: tuple[str, ...]):
        """Output bodies and the ordered ancestor set needed by their FK."""
        outputs = tuple(self.body_names.index(name) for name in names)
        required = set()
        for body in outputs:
            while body >= 0 and body not in required:
                required.add(body)
                body = self.parent[body]
        return outputs, tuple(sorted(required))

    def forward(self, p, R, v, w, q, qd, all_bodies: bool = False, *, body_chain=None):
        """Tracked-body world positions, rotations, linear (link-origin) and angular velocities.

        Args:
            p, R, v, w: root position (B,3), rotation (B,3,3), world lin/ang velocity (B,3).
            q, qd: joint positions/velocities (B,J) in joint_names order.
        """
        P, Rs, V, W = [None] * self.num_bodies, [None] * self.num_bodies, [None] * self.num_bodies, [None] * self.num_bodies
        required = range(self.num_bodies)
        idx = required if all_bodies else self.tracked_idx
        if body_chain is not None:
            idx, required = body_chain
        for i in required:
            par = self.parent[i]
            if par < 0:
                P[i], Rs[i], V[i], W[i] = p, R, v, w
                continue
            j = self.joint_idx[i]
            Rp = Rs[par]
            pi = P[par] + mv3(Rp, self.off_p[i])
            R_off = mm3(Rp, self.off_R[i])
            if j < 0:
                Ri, wi = R_off, W[par]
            else:
                Ri = mm3(R_off, axis_angle_to_mat(self.axes[i], q[..., j]))
                axis_w = mv3(R_off, self.axes[i])
                wi = W[par] + axis_w * qd[..., j : j + 1]
            vi = V[par] + torch.cross(W[par], pi - P[par], dim=-1)
            P[i], Rs[i], V[i], W[i] = pi, Ri, vi, wi
        return (
            torch.stack([P[i] for i in idx], -2),
            torch.stack([Rs[i] for i in idx], -3),
            torch.stack([V[i] for i in idx], -2),
            torch.stack([W[i] for i in idx], -2),
        )
