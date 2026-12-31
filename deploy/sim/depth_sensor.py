"""CPU optical-axis depth. A private ray model preserves the physics geom IDs."""
import copy

import mujoco as mj
import numpy as np

from deploy.protocol.messages import DepthFrame

from src.blinkmimic.camera_spec import HEIGHT, WIDTH, NEAR, SENSOR_NEAR, SENSOR_FAR, MOUNT_POS, camera_rays

GROUP = np.array([1, 1, 1, 0, 0, 0], np.uint8)


def _weights(n, out):
    src = np.clip((np.arange(out, dtype=np.float32)+.5)*(n/out)-.5, 0, n-1)
    return src.astype(int), src - np.floor(src)


Y, WY = _weights(HEIGHT, 18)
X, WX = _weights(WIDTH, 32)


def clean_depth(meters):
    a = np.clip(meters.astype(np.float32), 0, SENSOR_FAR)/SENSOR_FAR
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
        self.posts = [model.geom(s+"_pedestal_geom").id for s in ("place_table", "pickup_table")]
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
        hit_body = np.where(ids >= 0, m.geom_bodyid[np.maximum(ids, 0)], -1)
        close = (hit_body == self.torso) & (d*forward < SENSOR_NEAR)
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
        roi = np.where(valid, hits, -1)
        box, table = data.geom_xpos[[self.box, self.place]]
        half = self.model.geom_size[self.box]
        extent = float(np.abs(data.geom_xmat[self.box].reshape(3, 3)[2]) @ half)
        top = max(0., table[2] + self.model.geom_size[self.place, 2])
        return DepthFrame(clean_depth(meters), bool(np.count_nonzero(roi == self.box) >= 2),
                          self.place in roi or self.posts[0] in roi, box[2],
                          np.linalg.norm(box[:2]-data.qpos[:2]), top + extent,
                          np.linalg.norm(table[:2]-data.qpos[:2]) if top else 0.,
                          self.pickup in roi or self.posts[1] in roi)
