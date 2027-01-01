"""Self-contained hand forward kinematics using only live joint angles."""
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from deploy.config import G1_JOINT_NAMES, ROOT


@dataclass(frozen=True)
class HandPose:
    left_pad: np.ndarray
    right_pad: np.ndarray
    distance: float
    left_palm: np.ndarray
    right_palm: np.ndarray
    palm_distance: float


class HandFK:
    """Compute pelvis-frame hand pad and palm positions from 29-DoF joint angles."""

    def __init__(self):
        model = self.model = mj.MjModel.from_xml_path(str(ROOT.parent / "data/g1_carry/g1_29dof.xml"))
        self.data = mj.MjData(model)
        self.q_idx = [model.joint(name).qposadr[0] for name in G1_JOINT_NAMES]
        self.left_pad = model.geom("left_hand_box_2").id
        self.right_pad = model.geom("right_hand_box_2").id
        self.left_palm = model.body("left_palm_link").id
        self.right_palm = model.body("right_palm_link").id

    def pose(self, q) -> HandPose | None:
        joints = np.asarray(q, dtype=float)
        if joints.shape != (29,) or not np.isfinite(joints).all():
            return None
        d = self.data
        d.qpos[:3] = 0.
        d.qpos[3:7] = (1., 0., 0., 0.)
        d.qpos[self.q_idx] = joints
        mj.mj_kinematics(self.model, d)
        left_pad = d.geom_xpos[self.left_pad].copy()
        right_pad = d.geom_xpos[self.right_pad].copy()
        left_palm = d.xpos[self.left_palm].copy()
        right_palm = d.xpos[self.right_palm].copy()
        return HandPose(left_pad, right_pad, float(np.linalg.norm(left_pad - right_pad)),
                        left_palm, right_palm, float(np.linalg.norm(left_palm - right_palm)))

    def distance(self, q) -> float | None:
        result = self.pose(q)
        return None if result is None else result.distance
