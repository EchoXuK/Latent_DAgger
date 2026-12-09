"""Left-right (sagittal-plane) mirror of states, actions and sim context, for world-model data augmentation.

The mirror is the reflection M = diag(1, -1, 1) of the world y axis: positions and linear velocities
map to M x, rotations to M R M, angular velocities (pseudo-vectors) to -M w, and joints to their
left/right partner, with the sign flipped for roll and yaw joints (and the waist's roll and yaw).
"""

from __future__ import annotations

import torch

from .robot import RobotSpec

_FLIP_TYPES = ("roll", "yaw")


class Mirror:
    def __init__(self, robot: RobotSpec, xi_slices: dict, device: str):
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
        self.quat_sign = torch.tensor((1., -1., 1., -1.), device=device)
        self.contact_perm = torch.tensor((1, 0, 3, 2), device=device)
        self.rotation6 = (self.polar[:, None] * self.polar[None, :2]).reshape(6)
        self.xi_slices = xi_slices
        unknown = set(xi_slices) - {"friction", "joint_offset", "com"}
        assert not unknown, f"mirror of sim-context entries {unknown} not defined"

    def joints(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., self.perm] * self.sign

    def state(self, S):
        p, R, v, w, q, qd = S[:6]
        M = self.M
        out = (p @ M, M @ R @ M, v @ M, -(w @ M), self.joints(q), self.joints(qd))
        if len(S) > 6:
            p, R, v, w = S[6:]
            out += (p @ M, M @ R @ M, v @ M, -(w @ M))
        return out

    def box_scene(self, scene):
        tables = scene[..., 4:].unflatten(-1, (2, 3)) @ self.M
        return torch.cat((scene[..., :4], tables.flatten(-2)), -1)

    def xi(self, xi: torch.Tensor) -> torch.Tensor:
        out = xi.clone()
        sl = self.xi_slices["joint_offset"]
        out[..., sl] = self.joints(xi[..., sl])
        c = self.xi_slices["com"]
        out[..., c.start + 1] = -xi[..., c.start + 1]  # lateral COM offset
        return out

    def goal(self, g):
        """Ten future robot frames, presence, then ten box frames. Transform before normalization."""
        robot, present, box = g.split((730, 1, 150), -1)
        dp, R, v, w, q, qd = robot.unflatten(-1, (10, 73)).split((3, 6, 3, 3, 29, 29), -1)
        robot = torch.cat((dp * self.polar, R * self.rotation6, v * self.polar, -w * self.polar,
                           self.joints(q), self.joints(qd)), -1)
        p, R, v, w = box.unflatten(-1, (10, 15)).split((3, 6, 3, 3), -1)
        box = torch.cat((p * self.polar, R * self.rotation6, v * self.polar, -w * self.polar), -1)
        return torch.cat((robot.flatten(-2), present, box.flatten(-2)), -1)

    def flat_state(self, s):
        p, q, v, w, j, jd, bp, bq, bv, bw = s.split((3, 4, 3, 3, 29, 29, 3, 4, 3, 3), -1)
        return torch.cat((p * self.polar, q * self.quat_sign, v * self.polar, -w * self.polar, self.joints(j),
                          self.joints(jd), bp * self.polar, bq * self.quat_sign, bv * self.polar, -bw * self.polar), -1)
