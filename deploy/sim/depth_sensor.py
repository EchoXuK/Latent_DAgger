"""CPU optical-axis depth. A private ray model preserves the physics geom IDs."""
import copy

import mujoco as mj
import numpy as np

from deploy.protocol.messages import DepthFrame
from .scene_builder import box_geoms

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
        self.boxes = box_geoms(model)
        self.box = self.boxes[0]
        try:
            self.place = model.geom("place_table_geom").id
            self.pickup = model.geom("pickup_table_geom").id
            self.posts = [model.geom(s+"_pedestal_geom").id for s in ("place_table", "pickup_table")]
            self.tables = [self.pickup, self.place]
            self.table_posts = {self.pickup: [self.posts[1]], self.place: [self.posts[0]]}
            self.multi_table = False
        except KeyError:
            self.tables = []
            self.table_posts = {}
            self.posts = []
            for gid in range(model.ngeom):
                name = model.geom(gid).name
                if name.startswith("table_") and name.endswith("_geom") and "_pedestal" not in name:
                    self.tables.append(gid)
                    base = name[:-len("_geom")]
                    post_ids = [
                        pid for pid in range(model.ngeom)
                        if model.geom(pid).name == base + "_pedestal_geom"
                        or (model.geom(pid).name.startswith(base + "_pedestal_")
                            and model.geom(pid).name.endswith("_geom"))
                    ]
                    self.table_posts[gid] = sorted(post_ids)
                    self.posts.extend(sorted(post_ids))
            self.tables.sort()
            self.place = self.pickup = self.tables[0] if self.tables else -1
            self.multi_table = True
        self.rays, self.mount = camera_rays()
        self._report_box_half = len(self.boxes) > 1

    def sync_geometry(self, model):
        ids = [*self.boxes, *self.tables, *self.posts]
        for gid in ids:
            self.model.geom_size[gid] = model.geom_size[gid]
            self.model.geom_rbound[gid] = model.geom_rbound[gid]
            self.model.geom_aabb[gid] = model.geom_aabb[gid]
        self._report_box_half = True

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

    def support_height(self, data, box_geom=None):
        """Height under the box in flat scenes with yaw-rotated tables."""
        box = data.geom_xpos[self.box if box_geom is None else box_geom]
        height = 0.
        for geom in self.tables:
            pos = data.geom_xpos[geom]
            half = self.model.geom_size[geom]
            top = pos[2]+half[2]
            if height < top < box[2]:
                local = data.geom_xmat[geom].reshape(3, 3).T @ (box-pos)
                if np.all(np.abs(local[:2]) <= half[:2]):
                    height = top
        return height

    def capture(self, data, *, held_box=None):
        meters, hits = self.raw(data)
        valid = (meters >= SENSOR_NEAR) & (meters <= SENSOR_FAR)
        roi = np.where(valid, hits, -1)
        robot_xy = data.qpos[:2]
        if held_box is not None and held_box in self.boxes:
            active = held_box
            box_visible = bool(np.count_nonzero(roi == active) >= 2)
        else:
            visible_boxes = [g for g in self.boxes if np.count_nonzero(roi == g) >= 2]
            if visible_boxes:
                active = min(visible_boxes, key=lambda g: float(np.linalg.norm(data.geom_xpos[g, :2] - robot_xy)))
                box_visible = True
            else:
                active = min(self.boxes, key=lambda g: float(np.linalg.norm(data.geom_xpos[g, :2] - robot_xy)))
                box_visible = False
        box = data.geom_xpos[active]
        half = self.model.geom_size[active]
        extent = float(np.abs(data.geom_xmat[active].reshape(3, 3)[2]) @ half)
        if not self.multi_table:
            table = data.geom_xpos[self.place]
            top = max(0., table[2] + self.model.geom_size[self.place, 2])
            table_visible = self.place in roi or self.posts[0] in roi
            place_table_height = top + extent
            place_table_range = float(np.linalg.norm(table[:2] - robot_xy)) if top else 0.
            pickup_visible = self.pickup in roi or self.posts[1] in roi
        else:
            visible_tables = [t for t in self.tables
                              if (t in roi or any(p in roi for p in self.table_posts[t]))
                              and data.geom_xpos[t, 2] + self.model.geom_size[t, 2] > 0.]
            if visible_tables:
                nearest = min(visible_tables, key=lambda t: float(np.linalg.norm(data.geom_xpos[t, :2] - robot_xy)))
                table = data.geom_xpos[nearest]
                top = max(0., table[2] + self.model.geom_size[nearest, 2])
                table_visible = True
                place_table_height = top + extent
                place_table_range = float(np.linalg.norm(table[:2] - robot_xy))
            else:
                table_visible = False
                place_table_height = 0.
                place_table_range = 0.
            pickup_visible = table_visible
        return DepthFrame(clean_depth(meters), box_visible, table_visible, float(box[2]),
                          float(np.linalg.norm(box[:2] - robot_xy)), place_table_height,
                          place_table_range, pickup_visible,
                          self.support_height(data, active),
                          float(half[2]) if self._report_box_half else 0.)
