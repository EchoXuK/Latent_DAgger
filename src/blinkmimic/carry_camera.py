"""G1 torso depth, on the same GPU worlds and per-episode geometry as the carry simulator."""

import copy
import math
from dataclasses import dataclass

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import torch.nn.functional as F
import warp as wp
from mujoco_warp._src.ray import _ray_geom_mesh_bvh
from mujoco_warp._src.types import vec6


HEIGHT, WIDTH = 27, 48
NEAR = 0.05
SENSOR_NEAR, SENSOR_FAR = 0.12, 2.0
HALF_FOV_X = math.tan(math.radians(87) / 2)
HALF_FOV_Y = math.tan(math.radians(58) / 2)
PITCH = math.radians(48)
ROLL = math.radians(0.5)
MOUNT_POS = (0.04764571478 + 0.0039635 - 0.0042 * math.cos(PITCH), 0.015,
             0.46268178553 - 0.044 + 0.0042 * math.sin(PITCH) + 0.016)
MOUNT_QUAT = (math.cos(ROLL / 2) * math.cos(PITCH / 2), math.sin(ROLL / 2), math.sin(PITCH / 2), 0.0)
FK_INPUTS = ("qpos", "mocap_pos", "mocap_quat")
# Warp leaves the world body and fixed geom poses at their initialized values.
FK_FIXED_POSES = ("xpos", "xquat", "geom_xpos", "geom_xmat")
FK_OUTPUTS = ("xanchor", "xaxis", "xmat", "xipos", "ximat", "site_xpos", "site_xmat")
RENDER_MODEL_FIELDS = (
    "qpos0", "body_pos", "body_quat", "body_ipos", "body_iquat", "jnt_pos", "jnt_axis",
    "geom_pos", "geom_quat", "site_pos", "site_quat", "geom_size", "geom_dataid", "geom_matid", "geom_rgba", "mat_rgba",
)


def camera_rays():
    """Pixel centers in the optical frame (+X forward), and the mount rotation in the torso."""
    u, v = np.meshgrid(np.arange(WIDTH) + 0.5, np.arange(HEIGHT) + 0.5)
    y = (1 - 2 * u / WIDTH) * HALF_FOV_X
    z = (1 - 2 * v / HEIGHT) * HALF_FOV_Y
    rays = np.stack((np.ones_like(y), y, z), -1).reshape(-1, 3)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    rotation = np.empty(9)
    quat = np.asarray(MOUNT_QUAT) / np.linalg.norm(MOUNT_QUAT)
    mujoco.mju_quat2Mat(rotation, quat)
    return rays, rotation.reshape(3, 3)


@wp.kernel(enable_backward=False)
def _depth_rays(
    worlds: wp.array[int], torso: int, xpos: wp.array2d[wp.vec3], xmat: wp.array2d[wp.mat33],
    offset: wp.vec3, directions: wp.array[wp.vec3], forward: wp.array[float],
    ngeom: int, weld: wp.array[int], kinds: wp.array[int], bodies: wp.array[int],
    meshes: wp.array2d[int], materials: wp.array2d[int], groups: wp.array[int],
    sizes: wp.array2d[wp.vec3], colors: wp.array2d[wp.vec4], mat_colors: wp.array2d[wp.vec4],
    geom_pos: wp.array2d[wp.vec3], geom_rot: wp.array2d[wp.mat33], allowed: vec6,
    bvh: wp.uint64, roots: wp.array[int], enabled: wp.array[int],
    mesh_bvh: wp.array[wp.uint64], field_bvh: wp.array[wp.uint64], image: wp.array2d[float],
    box_geom: int, table_geom: int, hits: wp.array2d[wp.uint8],
):
    row, pixel = wp.tid()
    world = worlds[row]
    rot = xmat[world, torso]
    direction = rot @ directions[pixel]
    origin = xpos[world, torso] + rot @ offset + 0.05 * direction
    query = wp.bvh_query_ray(bvh, origin, direction, roots[world])
    bound = int(0)
    closest = float(1.0e6)
    hit_geom = int(-1)
    while wp.bvh_query_next(query, bound, closest):
        geom = enabled[bound - world * ngeom]
        dist, _ = _ray_geom_mesh_bvh(weld, kinds, bodies, meshes, materials, groups, sizes, colors,
                                    mat_colors, geom_pos, geom_rot, world, origin, direction, allowed,
                                    True, -1, geom, mesh_bvh, field_bvh, closest)
        if dist >= 0.0 and dist < closest:
            closest = dist
            hit_geom = geom
    depth = wp.where(closest < 1.0e6, (closest + 0.05) * forward[pixel], 1.0e6)
    image[row, pixel] = depth
    if box_geom >= 0:
        label = int(0)
        if depth >= SENSOR_NEAR and depth <= SENSOR_FAR:
            if hit_geom == box_geom:
                label = 1
            elif hit_geom == table_geom:
                label = 2
        hits[row, pixel] = wp.uint8(label)


def _binomial_cdf(p, device):
    n = HEIGHT * WIDTH
    prob = (1 - p) ** n
    cdf = [prob]
    while cdf[-1] < 1 - 1e-7:
        j = len(cdf)
        prob *= (n - j + 1) * p / (j * (1 - p))
        cdf.append(cdf[-1] + prob)
    return torch.tensor(cdf, device=device)


def _patch_profile(center, size, length):
    lo = (center - size / 2).clamp(0, length)
    hi = (center + size / 2).clamp(0, length)
    extent = (hi - lo).unsqueeze(-1)
    grid = torch.linspace(-1, 1, length, device=center.device)
    coord = (grid * length + length - (lo + hi).unsqueeze(-1)) / extent.clamp_min(1e-8)
    pixel = (coord + 1) * 12.5 - 0.5
    base = pixel.floor()
    inside = lambda index: ((index >= 1) & (index <= 23)).float()
    return torch.where(extent > 0, (1 - (pixel - base)) * inside(base) + (pixel - base) * inside(base + 1), 0)


def _artifacts(depth, cdf, height, width, valid=None):
    n, k = len(depth), len(cdf)
    dev = depth.device
    count = (torch.rand(n, 1, device=dev) > cdf).sum(-1, keepdim=True)
    active = torch.arange(k, device=dev) < count
    cy = torch.randint(HEIGHT, (n, k), device=dev)
    cx = torch.randint(WIDTH, (n, k), device=dev)
    if valid is not None:
        active = active & valid.flatten(1).gather(1, cy * WIDTH + cx)
    h = (height[0] + height[1] * torch.randn(n, k, device=dev)).clamp(0, HEIGHT)
    w = (width[0] + width[1] * torch.randn(n, k, device=dev)).clamp(0, WIDTH)
    ys = _patch_profile(cy, h, HEIGHT) * active.unsqueeze(-1)
    xs = _patch_profile(cx, w, WIDTH)
    return torch.bmm(ys.transpose(1, 2), xs).clamp(0, 1)


def _crop_resize(image):
    cropped = image[:, None, 2:-2, 2:-2]
    return F.interpolate(cropped, size=(18, 32), mode="bilinear", align_corners=False)


def clean_depth(meters):
    return _crop_resize(meters.clamp(0, SENSOR_FAR) / SENSOR_FAR)


def noisy_depth(meters, artifact_cdf, close_cdf, values):
    padded = F.pad(meters, (1, 1, 1, 1))
    contour = torch.zeros_like(meters)
    for y, x, weight in ((0, 0, .5), (0, 1, .1), (0, 2, .5), (1, 0, 1.2),
                         (1, 2, 1.2), (2, 0, .5), (2, 1, .1), (2, 2, .5)):
        contour = torch.maximum(contour, (meters - padded[:, y:y + HEIGHT, x:x + WIDTH]).abs() * weight)
    d = torch.where(contour > 1.8, 0., meters)
    d = d * (1 - _artifacts(d, artifact_cdf, (2, .5), (2, .5), d > 0))
    d = d + torch.randn_like(d) * .02 * ((d >= .12) & (d <= 1.2))
    padded = F.pad(d[:, None], (1, 1, 1, 1), mode="reflect")[:, 0]
    side = math.exp(-2) / (1 + 2 * math.exp(-2))
    blurred = side * padded[:, :, :-2] + (1 - 2 * side) * padded[:, :, 1:-1] + side * padded[:, :, 2:]
    d = side * blurred[:, :-2] + (1 - 2 * side) * blurred[:, 1:-1] + side * blurred[:, 2:]
    close = d < .12
    vertical = close.sum(1, keepdim=True) > HEIGHT * .6
    strips = _artifacts(d, close_cdf, (62, 1.5), (3, .01))
    value = values[torch.randint(len(values), (len(d), 1, 1), device=d.device)]
    d = torch.where(close & vertical, strips * value, d)
    d = torch.where(close & ~vertical, (torch.rand_like(d) < .02).float() * 30, d)
    return clean_depth(d)


@wp.kernel(enable_backward=False)
def _contacts(count: wp.array[int], pairs: wp.array[wp.vec2i], distances: wp.array[float],
              margins: wp.array[float], worlds: wp.array[int], lookup: wp.array2d[int], result: wp.array2d[int]):
    i = wp.tid()
    if i < count[0] and distances[i] <= margins[i]:
        pair = pairs[i]
        if pair[0] >= 0 and pair[1] >= 0:
            label = lookup[pair[0], pair[1]]
            if label >= 0:
                wp.atomic_max(result, worlds[i], label, 1)


@dataclass
class DepthTargets:
    visible: torch.Tensor
    foreground: torch.Tensor
    ankle_height: torch.Tensor
    table_visible: torch.Tensor


class _RenderSubset:
    """Independent FK and BVH workspace for a fixed-capacity batch of worlds."""

    def __init__(self, env, capacity, rc):
        sim = env.sim
        self.rc = rc
        self.model = copy.copy(sim.wp_model)
        self.data = copy.copy(sim.wp_data)
        self.data.nworld = capacity
        self.copies = []
        self.ids = torch.arange(capacity, device=env.device, dtype=torch.int32)
        self.source_ids = torch.empty(capacity, device=env.device, dtype=torch.long)
        self.origins = env.scene.env_origins.new_empty((capacity, 3))
        with wp.ScopedDevice(sim.wp_device):
            for name in RENDER_MODEL_FIELDS:
                source = getattr(sim.wp_model, name)
                if source.shape[0] > 1:
                    self._allocate(self.model, name, source, capacity, gather=True)
            for name in (*FK_INPUTS, *FK_FIXED_POSES):
                self._allocate(self.data, name, getattr(sim.wp_data, name), capacity, gather=True)
            for name in FK_OUTPUTS:
                self._allocate(self.data, name, getattr(sim.wp_data, name), capacity, gather=False)
        self.pose = tuple(wp.to_torch(getattr(self.data, name)) for name in FK_INPUTS)

    def _allocate(self, owner, name, source, capacity, *, gather):
        dest = wp.empty((capacity, *source.shape[1:]), dtype=source.dtype, device=source.device)
        setattr(owner, name, dest)
        if gather:
            self.copies.append((wp.to_torch(source), wp.to_torch(dest)))

    def gather(self, env, ids):
        count = len(ids)
        self.source_ids[:count].copy_(ids)
        self.source_ids[count:].copy_(self.source_ids[:1].expand(len(self.ids) - count))
        torch.index_select(env.scene.env_origins, 0, self.source_ids, out=self.origins)
        for source, dest in self.copies:
            rows = self.source_ids if len(source) == env.N else self.source_ids.remainder(len(source))
            torch.index_select(source, 0, rows, out=dest)


class CarryCamera:
    def __init__(self, env, compile_noise=False, *, deduplicate_meshes=False, render_reset_subset=False):
        self.env = env
        sim = env.sim
        model = sim.mj_model
        self.torso = model.body("robot/torso_link").id
        self.table_geom = int(env.scene["table2"].indexing.geom_ids[0])
        rays, rotation = camera_rays()
        self.directions = wp.array(rays @ rotation.T, dtype=wp.vec3, device=sim.wp_device)
        self.forward = wp.array(rays[:, 0].copy(), dtype=float, device=sim.wp_device)
        self.ids = torch.arange(env.N, device=env.device, dtype=torch.int32)
        self.mount_pos = torch.tensor(MOUNT_POS, device=env.device)
        self.mount_rotation = torch.as_tensor(rotation, dtype=torch.float32, device=env.device)
        self.ankles = tuple(model.body("robot/" + name).id for name in ("left_ankle_roll_link", "right_ankle_roll_link"))
        self.no_hits = wp.empty((1, 1), dtype=wp.uint8, device=sim.wp_device)
        self.fast_mirror = False
        self.render_model = self._without_duplicate_meshes(model) if deduplicate_meshes else model
        self.rc = self._render_context(env.N)
        self.subset_limit = min(512, env.N // 4) if render_reset_subset and sim.wp_model.nflex == 0 else 0
        self.subsets = {}
        self.allowed = vec6(1., 1., 1., 0., 0., 0.)
        self.artifact_cdf = _binomial_cdf(.0001, env.device)
        self.close_cdf = _binomial_cdf(.008, env.device)
        self.values = torch.tensor([0., .25, .5, 1., 3.], device=env.device)
        self.full_noise = torch.compile(noisy_depth) if compile_noise else noisy_depth
        lookup = np.full((model.ngeom, model.ngeom), -1, dtype=np.int32)
        floor = np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
        for i, link in enumerate(("left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link")):
            body = model.body("robot/" + link).id
            limb = np.flatnonzero((model.geom_bodyid == body) & (model.geom_contype != 0))
            other = floor if i < 2 else [env.box_geom]
            lookup[np.ix_(limb, other)] = lookup[np.ix_(other, limb)] = i
        self.contact_lookup = wp.array(lookup, dtype=int, device=sim.wp_device)

    def _render_context(self, count):
        with wp.ScopedDevice(self.env.sim.wp_device):
            return mjw.create_render_context(mjm=self.render_model, nworld=count, cam_res=None, render_rgb=None,
                                             render_depth=None, use_textures=False, use_shadows=False,
                                             enabled_geom_groups=[0, 1, 2], cam_active=[False] * self.render_model.ncam)

    def _gather_subset(self, ids):
        if ids is None or self.fast_mirror or not 0 < len(ids) <= self.subset_limit:
            return None
        # Pad to a reusable power-of-two capacity. Rays and noise are generated only for the requested rows.
        capacity = 1 << max(5, (len(ids) - 1).bit_length())
        if capacity not in self.subsets:
            self.subsets[capacity] = _RenderSubset(self.env, capacity, self._render_context(capacity))
        subset = self.subsets[capacity]
        subset.gather(self.env, ids)
        return subset

    @staticmethod
    def _without_duplicate_meshes(model):
        """Cull coincident opaque copies from the render context, keeping their simulator geom IDs."""
        render_model = copy.copy(model)
        seen = set()
        for geom in range(model.ngeom):
            # Materials can change ray visibility. Only deduplicate meshes with known opaque geom colors.
            if (model.geom_group[geom] not in (0, 1, 2) or model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH
                    or model.geom_matid[geom] != -1 or model.geom_rgba[geom, 3] != 1.):
                continue
            key = (model.geom_bodyid[geom], model.geom_dataid[geom], tuple(model.geom_pos[geom]),
                   tuple(model.geom_quat[geom]), tuple(model.geom_size[geom]))
            if key in seen:
                render_model.geom_group[geom] = 5  # invisible in this depth-only context
            seen.add(key)
        return render_model

    def contacts(self):
        sim = self.env.sim
        data = sim.wp_data
        out = torch.zeros(self.env.N, 4, dtype=torch.int32, device=self.env.device)
        c = data.contact
        wp.launch(_contacts, dim=c.geom.shape[0], inputs=[data.nacon, c.geom, c.dist, c.includemargin,
                  c.worldid, self.contact_lookup, wp.from_torch(out)], stream=wp.stream_from_torch(torch.cuda.current_stream()))
        return out.bool()

    def prepare_mirror(self, mirror):
        """Independent FK output buffers for reflecting a pose without advancing or altering the simulator."""
        self.mirror = mirror
        sim = self.env.sim
        self.mirror_data = copy.copy(sim.wp_data)
        with wp.ScopedDevice(sim.wp_device):
            for name in (*FK_INPUTS, *FK_FIXED_POSES, *FK_OUTPUTS):
                setattr(self.mirror_data, name, wp.clone(getattr(sim.wp_data, name)))
        self.mirror_pose = tuple(wp.to_torch(getattr(self.mirror_data, name)) for name in FK_INPUTS)
        self.pos_sign = self.mount_pos.new_tensor((1., -1., 1.))
        self.quat_sign = self.mount_pos.new_tensor((1., -1., 1., -1.))
        # Express reflected-camera rays in the original scene, outputting mirrored pixel coordinates directly.
        rays, rotation = camera_rays()
        self.reflected_directions = wp.array((rays @ rotation.T) * (1., -1., 1.), dtype=wp.vec3, device=sim.wp_device)
        self.reflected_pos = (MOUNT_POS[0], -MOUNT_POS[1], MOUNT_POS[2])
        self.fast_mirror = False

    def _mirror_pose(self, source, dest, origin):
        env = self.env
        q, mp, mq = source
        mirror_q, mirror_mp, mirror_mq = dest
        if q is not mirror_q:
            mirror_q.copy_(q)
        robot = env.robot.indexing.free_joint_q_adr
        box = env.box.indexing.free_joint_q_adr
        for index in (robot, box):
            mirror_q[:, index[:3]] = origin + (q[:, index[:3]] - origin) * self.pos_sign
        mirror_q[:, robot[3:7]] = q[:, robot[3:7]] * self.quat_sign
        mirror_q[:, box[3:7]] = self.mirror.box_quat(q[:, box[3:7]])
        joints = env.robot.indexing.joint_q_adr
        mirror_q[:, joints] = self.mirror.joints(q[:, joints])
        mirror_mp.copy_(origin[:, None] + (mp - origin[:, None]) * self.pos_sign)
        mirror_mq.copy_(mq * self.quat_sign)

    def raw(self, ids=None, *, mirrored=False, reuse_bvh=False, with_targets=False):
        subset = None if reuse_bvh else self._gather_subset(ids)
        return self._raw(ids, subset, mirrored=mirrored, reuse_bvh=reuse_bvh, with_targets=with_targets)

    def _raw(self, ids, subset, *, mirrored=False, reuse_bvh=False, with_targets=False, visibility_only=False):
        if subset is not None:
            if mirrored:
                self._mirror_pose(subset.pose, subset.pose, subset.origins)
            rows = slice(len(ids))
            return self._render(subset.model, subset.data, subset.rc, subset.ids[rows], rows, self.directions, MOUNT_POS,
                                with_targets=with_targets, visibility_only=visibility_only, origins=subset.origins)
        ids = self.ids if ids is None else ids.int().contiguous()
        sim = self.env.sim
        data = sim.wp_data
        directions, offset = self.directions, MOUNT_POS
        if mirrored:
            if self.fast_mirror:
                directions, offset = self.reflected_directions, self.reflected_pos
            else:
                source = tuple(wp.to_torch(getattr(data, name)) for name in FK_INPUTS)
                self._mirror_pose(source, self.mirror_pose, self.env.scene.env_origins)
                data = self.mirror_data
        rows = slice(None) if ids is self.ids else ids
        return self._render(sim.wp_model, data, self.rc, ids, rows, directions, offset,
                            reuse_bvh=reuse_bvh, with_targets=with_targets, visibility_only=visibility_only,
                            reflect_labels=mirrored and self.fast_mirror)

    def _render(self, model, data, rc, ids, rows, directions, offset, *, reuse_bvh=False, with_targets=False,
                visibility_only=False, reflect_labels=False, origins=None):
        out = torch.empty((len(ids), HEIGHT * WIDTH), device=self.env.device)
        label_hits = with_targets or visibility_only
        hits = torch.empty_like(out, dtype=torch.uint8) if label_hits else None
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.env.device))):
            if not reuse_bvh:
                mjw.kinematics(model, data)
                mjw.refit_bvh(model, data, rc)
            wp.launch(_depth_rays, dim=out.shape, inputs=[
                wp.from_torch(ids), self.torso, data.xpos, data.xmat, wp.vec3(*offset),
                directions, self.forward, rc.bvh_ngeom, model.body_weldid, model.geom_type, model.geom_bodyid,
                model.geom_dataid, model.geom_matid, model.geom_group, model.geom_size, model.geom_rgba, model.mat_rgba,
                data.geom_xpos, data.geom_xmat, self.allowed, rc.bvh_id, rc.group_root, rc.enabled_geom_ids,
                rc.mesh_bvh_id, rc.hfield_bvh_id, wp.from_torch(out),
                self.env.box_geom if label_hits else -1, self.table_geom if with_targets else -1,
                wp.from_torch(hits) if label_hits else self.no_hits])
        meters = out.view(-1, HEIGHT, WIDTH)
        if not label_hits:
            return meters
        positions = wp.to_torch(data.xpos)[rows]
        rotation = wp.to_torch(data.xmat)[rows, self.torso]
        box = wp.to_torch(data.geom_xpos)[rows, self.env.box_geom]
        local = ((box - positions[:, self.torso]).unsqueeze(1) @ rotation).squeeze(1)
        if reflect_labels:
            local = local * self.pos_sign
        x, y, z = ((local - self.mount_pos) @ self.mount_rotation).unbind(-1)
        center_in_view = ((x >= SENSOR_NEAR) & (x <= SENSOR_FAR) &
                          (y.abs() <= x * HALF_FOV_X) & (z.abs() <= x * HALF_FOV_Y))
        hit_labels = hits.view_as(meters)
        if visibility_only:
            # Every cropped input pixel can contribute a nonzero uint8 value to the 18x32 bilinear mask.
            box_hit = (hit_labels[:, 2:-2, 2:-2] == 1).flatten(1).any(-1)
            return meters, center_in_view & box_hit
        foreground = (_crop_resize((hit_labels == 1).float()) * 255).round().to(torch.uint8)
        visible = center_in_view & foreground.flatten(1).any(-1).bool()
        table_visible = _crop_resize((hit_labels == 2).float()).flatten(1).any(-1)
        ankles = (positions[:, self.ankles[0], 2] + positions[:, self.ankles[1], 2]) * 0.5
        origins = self.env.scene.env_origins if origins is None else origins
        ankle_height = ankles - origins[rows, 2]
        return meters, DepthTargets(visible, foreground, ankle_height, table_visible)

    def eval_depth(self):
        return clean_depth(self.raw())

    def images(self, ids=None, paired=False, *, with_targets=False, mirror_targets=False):
        if mirror_targets and not paired:
            raise ValueError("mirror_targets requires paired images")
        subset = self._gather_subset(ids)
        raw = self._raw(ids, subset, with_targets=with_targets)
        meters, targets = raw if with_targets else (raw, None)
        clean = clean_depth(meters)
        noise = self.full_noise if ids is None else noisy_depth
        noisy = noise(meters, self.artifact_cdf, self.close_cdf, self.values) if self.env.randomize else clean
        images = (noisy, clean)
        if paired:
            reflected = self._raw(ids, subset, mirrored=True, reuse_bvh=self.fast_mirror, visibility_only=mirror_targets)
            if mirror_targets:
                reflected, mirror_visible = reflected
            images += (noise(reflected, self.artifact_cdf, self.close_cdf, self.values)
                       if self.env.randomize else clean_depth(reflected),)
            if mirror_targets:
                images += (mirror_visible,)
        return (*images, targets) if with_targets else images
