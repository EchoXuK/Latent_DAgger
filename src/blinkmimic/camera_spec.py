"""Gemini 335 raw depth, optical XYZ = right, down, forward."""

import numpy as np
import mujoco as mj

SRC_W, SRC_H = 848, 480
FX = FY = 411.457367
CX, CY = 423.006256, 239.337524
HEIGHT, WIDTH = 27, 48
NEAR, SENSOR_NEAR, SENSOR_FAR = .03, .15, 2.
FOV_XY = np.degrees(2 * np.arctan([SRC_W / (2 * FX), SRC_H / (2 * FY)])).tolist()
R_TC = np.array([[0, -.5735761644, .8191522347], [-1, 0, 0], [0, -.8191522347, -.5735761644]])
R_CD = np.array([[.999992490, .000836696, -.003780913],
                 [-.000841403, .999998868, -.001243481],
                 [.003779868, .001246653, .999992073]])
P = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
MOUNT_POS = tuple((np.array([.101633, 0., .402900]) + R_TC @ [-.014053206, .000026480, -.001867472]).tolist())
MOUNT_ROT = R_TC @ R_CD @ P
_quat = np.empty(4)
mj.mju_mat2Quat(_quat, MOUNT_ROT.ravel())
MOUNT_QUAT = tuple(_quat.tolist())  # Export metadata only. Tracing uses the full product.


def camera_rays():
    u, v = np.meshgrid((np.arange(WIDTH) + .5) * (SRC_W / WIDTH),
                       (np.arange(HEIGHT) + .5) * (SRC_H / HEIGHT))
    rays = np.stack((np.ones_like(u), (CX - u) / FX, (CY - v) / FY), -1).reshape(-1, 3)
    return rays / np.linalg.norm(rays, axis=1, keepdims=True), MOUNT_ROT.copy()
