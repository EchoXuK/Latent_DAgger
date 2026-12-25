"""Robot-only estimation. The FK instance has no objects, scene, or simulator state."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import onnxruntime as ort

from deploy.config import ROOT, G1_JOINT_NAMES
from deploy.sim.depth_sensor import HALF_FOV_X, HALF_FOV_Y, MOUNT_POS, camera_rays


@dataclass(frozen=True)
class Measurement:
    stamp: float
    box: tuple | None = None       # center height above sole plane, horizontal range, bottom
    table: tuple | None = None     # desired box center height, horizontal range
    load: tuple | None = None      # left, right, FK height of palm midpoint
    supported: bool = False


class RobotEstimate:
    def __init__(self, cfg, actor_sha256=None):
        self.model = m = mj.MjModel.from_xml_path(str(ROOT.parent/"data/g1_carry/g1_29dof.xml"))
        if [m.joint(i+1).name for i in range(29)] != G1_JOINT_NAMES:
            raise ValueError("invalid FK joint order")
        self.data = mj.MjData(m)
        self.ankle = [m.body(side+"_ankle_roll_link").id for side in ("left", "right")]
        self.wrist = [m.body(side+"_wrist_yaw_link").id for side in ("left", "right")]
        self.torso = m.body("torso_link").id
        self.mount = camera_rays()[1]
        # Bilinear pixel centers after the 2-pixel crop of the 27x48 optical-axis image.
        x, y = np.meshgrid(2 + (np.arange(32)+.5)*44/32, 2 + (np.arange(18)+.5)*23/18)
        self.rays = np.stack((np.ones_like(x), (1-2*x/48)*HALF_FOV_X, (1-2*y/27)*HALF_FOV_Y), -1)
        self.session = None
        self.prev = None
        self.last_box_half_z = None
        if cfg.get("calibration") and cfg.get("perception_onnx"):
            path = Path(cfg["perception_onnx"])
            cal = json.loads(Path(cfg["calibration"]).read_text())
            if cal.get("sha256") != hashlib.sha256(path.read_bytes()).hexdigest():
                raise ValueError("perception calibration mismatch")
            self.threshold = float(cal["residual_nm"])
            self.gap = np.asarray(cal["wrist_distance_m"], dtype=float)
            if not (0 < self.threshold < 5 and self.gap.shape == (2,) and 0 < self.gap[0] < self.gap[1] < 1):
                raise ValueError("invalid load calibration")
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

            meta = self.session.get_modelmeta().custom_metadata_map
            if not actor_sha256 or meta.get("actor_sha256") != actor_sha256:
                raise ValueError("perception and actor are from different exports")
            image, = self.session.get_inputs()
            geometry, = self.session.get_outputs()
            if (image.name != "depth_image" or image.shape != [1, 1, 18, 32] or geometry.name != "geometry"
                    or geometry.shape != [1, 14] or image.type != geometry.type or image.type != "tensor(float)"):
                raise ValueError("invalid perception contract")

    def update(self, s):
        m, d = self.model, self.data
        d.qpos[:3] = 0.
        d.qpos[3:7], d.qpos[7:] = s.quat, s.q
        d.qvel[3:6], d.qvel[6:] = s.gyro, s.qd
        mj.mj_kinematics(m, d)
        sole = np.array([[-.05,.025,-.03], [-.05,-.025,-.03], [.12,.03,-.03], [.12,-.03,-.03]])
        z = d.xpos[self.ankle, 2:3] + d.xmat[self.ankle, 6:9] @ sole.T - .005
        self.height = float(-z.min())
        return self.height

    def points(self, image):
        d = self.data
        z = image.reshape(18, 32) * 2.
        orientation = d.xmat[self.torso].reshape(3, 3)
        origin = d.xpos[self.torso] + orientation @ MOUNT_POS
        points = origin + (self.rays*z[..., None]) @ (orientation @ self.mount).T
        axis = d.xmat[1, :6:3]
        yaw = np.arctan2(axis[1], axis[0])
        c, s = np.cos(yaw), np.sin(yaw)
        points = points @ np.array([[c,-s,0],[s,c,0],[0,0,1]])
        points[..., 2] += self.height
        return points[(z >= .12) & (z < 1.99)]

    @staticmethod
    def plane(points, xy, height, radius):
        cluster = points[(np.linalg.norm(points[:, :2]-xy, axis=1) <= radius)
                         & (np.abs(points[:, 2]-height) <= .035)]
        if len(cluster) < 5:
            return False
        plane = np.median(cluster[:, 2])
        inliers = cluster[np.abs(cluster[:, 2]-plane) < .015]
        return len(inliers) >= 5 and np.all(np.ptp(inliers[:, :2], axis=0) > .035)

    def measure(self, s, depth):
        self.update(s)
        stamp = depth.timestamp
        if self.session is None:
            return Measurement(stamp)
        m, d = self.model, self.data
        # Inverse-dynamics bias from the robot model alone, no external forces.
        mj.mj_comPos(m, d)
        mj.mj_comVel(m, d)
        mj.mj_rne(m, d, 0, d.qfrc_bias)
        residual = (s.torque - d.qfrc_bias[6:])[[20, 21, 27, 28]].reshape(2, 2)
        wrists = d.xpos[self.wrist]
        dist = np.linalg.norm(wrists[0]-wrists[1])
        bearing = np.linalg.norm(residual, axis=1) > self.threshold
        h = float(self.height + wrists[:, 2].mean())
        load = (bool(bearing[0]), bool(bearing[1]), h) if self.gap[0] <= dist <= self.gap[1] else (False, False, h)
        p = self.session.run(["geometry"], {"depth_image": depth.image})[0][0]
        box = table = None
        supported = False
        if p.shape != (14,) or not np.isfinite(p).all() or not np.isfinite(residual).all():
            self.prev = self.last_box_half_z = None
            return Measurement(stamp)
        threshold = np.log(4.)
        half_ok = np.all((p[6:9] > .015) & (p[6:9] < .5))
        box_cand = half_ok and p[0] >= threshold and p[13] >= threshold and p[1] > 0
        table_cand = p[10] >= threshold and p[11] > 0 and (self.last_box_half_z is not None or half_ok)
        if box_cand or table_cand:
            points = self.points(depth.image)
            z = float(p[3]+self.height)
            box_half_z = float(p[8])
            if box_cand and self.plane(points, p[1:3], z+box_half_z, max(p[6], p[7])):
                box = (z, float(np.linalg.norm(p[1:3])), z-box_half_z)
                self.last_box_half_z = box_half_z
            surface = float(p[9]+self.height+d.xpos[self.ankle, 2].mean())
            if table_cand and self.plane(points, p[11:13], surface, .23):
                # Without a verified box, table_cand already requires plausible current dimensions.
                table_half_z = self.last_box_half_z if self.last_box_half_z is not None else box_half_z
                table = (surface+table_half_z, float(np.linalg.norm(p[11:13])))
                if box and self.prev and 0 < stamp-self.prev[0] <= .16:
                    vz = (box[2]-self.prev[1])/(stamp-self.prev[0])
                    supported = (abs(box[2]-surface) <= .04 and abs(vz) <= .15
                                 and np.linalg.norm(p[1:3]-p[11:13]) < .20)
        if self.prev is None or stamp > self.prev[0]:
            self.prev = (stamp, box[2]) if box else None
        return Measurement(stamp, box, table, load, supported)
