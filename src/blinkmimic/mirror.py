"""Left-right (sagittal-plane) mirror of states, actions and sim context, for world-model data augmentation.

The mirror is the reflection M = diag(1, -1, 1) of the world y axis. Robot and table rotations
map to M R M. Boxes use M R N, where N = diag(1, 1, -1) preserves their local up axis (+Y).
Positions and linear velocities map to M x, angular velocities to -M w, and joints swap sides
with a sign change for roll and yaw.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .robot import RobotSpec

_FLIP_TYPES = ("roll", "yaw")


class Mirror:
    def __init__(self, robot: RobotSpec, xi_slices: dict, device: str, link_bodies: Sequence[str] = ()):
        names = list(robot.joint_names)
        perm, sign = [], []
        for n in names:
            partner = n.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
            perm.append(names.index(partner))
            sign.append(-1.0 if any(f"_{t}_" in n for t in _FLIP_TYPES) else 1.0)
        self.perm = torch.tensor(perm, device=device)
        self.sign = torch.tensor(sign, device=device)
        self.M = torch.diag(torch.tensor([1.0, -1.0, 1.0], device=device))
        self.polar = self.M.diag()
        box_reflection = torch.tensor((1.0, 1.0, -1.0), device=device)
        self.N = torch.diag(box_reflection)
        self.quat_sign = torch.tensor((1., -1., 1., -1.), device=device)
        self.contact_perm = torch.tensor((1, 0, 3, 2), device=device)
        self.rotation6 = (self.polar[:, None] * self.polar[None, :2]).reshape(6)
        self.box_rotation6 = (self.polar[:, None] * box_reflection[None, :2]).reshape(6)
        self.xi_slices = xi_slices
        self.joint_scales = ("kp", "kd", "armature", "damping", "effort_scale")
        if "link_mass" in xi_slices:
            sl = xi_slices["link_mass"]
            if len(link_bodies) != sl.stop - sl.start:
                raise ValueError("link_mass needs the ordered XiLayout.link_bodies")
            partners = [n.replace("left_", "@").replace("right_", "left_").replace("@", "right_") for n in link_bodies]
            self.link_perm = torch.tensor([link_bodies.index(n) for n in partners], device=device)
        unknown = set(xi_slices) - {
            "friction", "joint_offset", "com", "com_mass", "link_mass", "solref", *self.joint_scales,
            "box_mass", "box_friction", "table_friction", "box_com", "action_lag", "imu_tilt", "gyro_bias", "qd_tau_scale",
        }
        if unknown:
            raise ValueError(f"mirror of sim-context entries {unknown} not defined")

    def joints(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., self.perm] * self.sign

    def carry_body(self, body):
        """Mirror deployable body features and the optional relative-root rotation."""
        relative = ()
        if body.shape[-1] == 99:
            body, rel_root = body.split((93, 6), -1)
            relative = (rel_root * self.rotation6,)
        q, qd, omega, gravity, prev_action = body.split((29, 29, 3, 3, 29), -1)
        return torch.cat((self.joints(q), self.joints(qd), -omega * self.polar, gravity * self.polar,
                          self.joints(prev_action), *relative), -1)

    def cmd_aux_14d(self, aux):
        presence, center, yaw, up_z, half_size, contacts = aux.split((1, 3, 2, 1, 3, 4), -1)
        return torch.cat((presence, center * self.polar, yaw * self.polar[:2], up_z, half_size,
                          contacts[..., self.contact_perm]), -1)

    def cmd_aux_18d(self, aux):
        base, table_logit, table_xyz = aux.split((14, 1, 3), -1)
        return torch.cat((self.cmd_aux_14d(base), table_logit, table_xyz * self.polar), -1)

    @staticmethod
    def box_quat(quat):
        """Quaternion for M R N in MuJoCo's scalar-first convention."""
        w, x, y, z = quat.unbind(-1)
        return torch.stack((x, w, -z, -y), dim=-1)

    def state(self, S, box_present=None):
        p, R, v, w, q, qd = S[:6]
        M = self.M
        out = (p @ M, M @ R @ M, v @ M, -(w @ M), self.joints(q), self.joints(qd))
        if len(S) > 6:
            p, R, v, w = S[6:]
            rotation = M @ R @ self.N
            if box_present is not None:
                rotation = torch.where(box_present[..., None, None], rotation, R)
            out += (p @ M, rotation, v @ M, -(w @ M))
        return out

    def table_meta(self, meta):
        from dataclasses import replace
        return replace(meta, center=meta.center @ self.M, yaw=-meta.yaw,
                       pedestal_center=meta.pedestal_center @ self.M)

    def box_scene(self, scene):
        tables = scene[..., 4:].unflatten(-1, (2, 3)) @ self.M
        return torch.cat((scene[..., :4], tables.flatten(-2)), -1)

    def xi(self, xi: torch.Tensor) -> torch.Tensor:
        out = xi.clone()
        sl = self.xi_slices["joint_offset"]
        out[..., sl] = self.joints(xi[..., sl])
        for name in self.joint_scales:
            if name in self.xi_slices:
                sl = self.xi_slices[name]
                out[..., sl] = xi[..., sl][..., self.perm]
        if "link_mass" in self.xi_slices:
            sl = self.xi_slices["link_mass"]
            out[..., sl] = xi[..., sl][..., self.link_perm]
        # Robot translation uses M, box-local translation N, axial vectors -M.
        for name, axes in (("com", (1,)), ("box_com", (2,)), ("imu_tilt", (0,)), ("gyro_bias", (0, 2))):
            if name in self.xi_slices:
                for axis in axes:
                    col = self.xi_slices[name].start + axis
                    out[..., col] = -xi[..., col]
        return out

    def goal(self, g):
        """Ten future robot frames, presence, then ten box frames. Transform before normalization."""
        robot, present, box = g.split((730, 1, 150), -1)
        dp, R, v, w, q, qd = robot.unflatten(-1, (10, 73)).split((3, 6, 3, 3, 29, 29), -1)
        robot = torch.cat((dp * self.polar, R * self.rotation6, v * self.polar, -w * self.polar,
                           self.joints(q), self.joints(qd)), -1)
        p, R, v, w = box.unflatten(-1, (10, 15)).split((3, 6, 3, 3), -1)
        box = torch.cat((p * self.polar, R * self.box_rotation6, v * self.polar, -w * self.polar), -1)
        return torch.cat((robot.flatten(-2), present, box.flatten(-2)), -1)

    def flat_state(self, s, box_present=None):
        p, q, v, w, j, jd, bp, bq, bv, bw = s.split((3, 4, 3, 3, 29, 29, 3, 4, 3, 3), -1)
        box_rotation = self.box_quat(bq)
        if box_present is not None:
            box_rotation = torch.where(box_present[..., None], box_rotation, bq)
        return torch.cat((p * self.polar, q * self.quat_sign, v * self.polar, -w * self.polar, self.joints(j),
                          self.joints(jd), bp * self.polar, box_rotation, bv * self.polar, -bw * self.polar), -1)
