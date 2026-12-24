"""CPU optical-axis depth. A private ray model preserves the physics geom IDs."""
import copy
import math

import mujoco as mj
import numpy as np

from deploy.protocol.messages import DepthFrame

HEIGHT, WIDTH = 27, 48
NEAR, SENSOR_NEAR, SENSOR_FAR = .05, .12, 2.
HALF_FOV_X, HALF_FOV_Y = [math.tan(math.radians(a)/2) for a in (87, 58)]
PITCH, ROLL = math.radians(48), math.radians(.5)
MOUNT_POS = (.04764571478 + .0039635 - .0042 * math.cos(PITCH), .015,
             .46268178553 - .044 + .0042 * math.sin(PITCH) + .016)
MOUNT_QUAT = (math.cos(ROLL/2)*math.cos(PITCH/2), math.sin(ROLL/2), math.sin(PITCH/2), 0.)
GROUP = np.array([1, 1, 1, 0, 0, 0], np.uint8)


def camera_rays():
    u, v = np.meshgrid(np.arange(WIDTH)+.5, np.arange(HEIGHT)+.5)
    rays = np.stack((np.ones_like(u), (1-2*u/WIDTH)*HALF_FOV_X,
                     (1-2*v/HEIGHT)*HALF_FOV_Y), -1).reshape(-1, 3)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    rot = np.empty(9)
    mj.mju_quat2Mat(rot, MOUNT_QUAT / np.linalg.norm(MOUNT_QUAT))
    return rays, rot.reshape(3, 3)


def _weights(n, out):
    src = np.clip((np.arange(out, dtype=np.float32)+.5)*(n/out)-.5, 0, n-1)
    return src.astype(int), src - np.floor(src)


Y, WY = _weights(23, 18)
X, WX = _weights(44, 32)


def clean_depth(meters):
    a = (np.clip(meters.astype(np.float32), 0, 2)/2)[2:-2, 2:-2]
    b = a[:, X]*(1-WX) + a[:, X+1]*WX
    return (b[Y]*(1-WY[:, None]) + b[Y+1]*WY[:, None])[None, None]


def render_copy(model):
    render = copy.deepcopy(model)
    seen = set()
    for i in range(model.ngeom):
        if (model.geom_group[i] not in (0, 1, 2) or model.geom_type[i] != mj.mjtGeom.mjGEOM_MESH
                or model.geom_matid[i] != -1 or model.geom_rgba[i, 3] != 1):
            continue
        key = (model.geom_bodyid[i], model.geom_dataid[i], *model.geom_pos[i],
               *model.geom_quat[i], *model.geom_size[i])
        if key in seen:
            render.geom_group[i] = 5
        seen.add(key)
    return render


class DepthSensor:
    def __init__(self, model):
        self.model = render_copy(model)
        self.torso = model.body("torso_link").id
        self.box, self.place, self.pickup = (model.geom(s+"_geom").id
                                            for s in ("box", "place_table", "pickup_table"))
        self.rays, self.mount = camera_rays()

    def raw(self, data):
        m = self.model
        torso = data.xmat[self.torso].reshape(3, 3)
        self.origin = data.xpos[self.torso] + torso @ MOUNT_POS
        self.rotation = torso @ self.mount
        dirs = np.ascontiguousarray(self.rays @ self.rotation.T)
        forward = self.rays[:, 0]
        ids = np.full(len(dirs), -1, np.int32)
        d = np.empty(len(dirs))
        mj.mj_multiRay(m, data, self.origin, dirs.ravel(), GROUP, True, -1,
                       ids, d, None, len(dirs), 1e6)
        close = (m.geom_bodyid[ids] == self.torso) & (d*forward < SENSOR_NEAR)
        for i in np.flatnonzero((d >= 0) & ((d < NEAR) | close)):
            p = self.origin + NEAR*dirs[i]
            hit = ids[i:i+1]
            dist = mj.mj_ray(m, data, p, dirs[i], GROUP, True, -1, hit)
            if (dist >= 0 and m.geom_bodyid[ids[i]] == self.torso
                    and (dist+NEAR)*forward[i] < SENSOR_NEAR):
                dist = mj.mj_ray(m, data, p, dirs[i], GROUP, True, self.torso, hit)
            d[i] = dist+NEAR if dist >= 0 else -1
        meters = np.where((ids >= 0) & (d >= 0), d*forward, 1e6)
        return meters.reshape(HEIGHT, WIDTH), ids.reshape(HEIGHT, WIDTH)

    def capture(self, data):
        meters, hits = self.raw(data)
        valid = (meters >= SENSOR_NEAR) & (meters <= SENSOR_FAR)
        roi = np.where(valid, hits, -1)[2:-2, 2:-2]
        box, table = data.geom_xpos[[self.box, self.place]]
        x, y, z = self.rotation.T @ (box-self.origin)
        center = SENSOR_NEAR <= x <= SENSOR_FAR and abs(y) <= x*HALF_FOV_X and abs(z) <= x*HALF_FOV_Y
        half = self.model.geom_size[self.box]
        extent = float(np.abs(data.geom_xmat[self.box].reshape(3, 3)[2]) @ half)
        return DepthFrame(clean_depth(meters), bool(center and self.box in roi), self.place in roi,
                          box[2], np.linalg.norm(box[:2]-data.qpos[:2]), table[2]+.01+extent,
                          np.linalg.norm(table[:2]-data.qpos[:2]), self.pickup in roi)
