"""G1 torso depth, on the same GPU worlds and per-episode geometry as the carry simulator."""

import copy
import math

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
PITCH = math.radians(48)
ROLL = math.radians(0.5)
MOUNT_POS = (0.04764571478 + 0.0039635 - 0.0042 * math.cos(PITCH), 0.015,
             0.46268178553 - 0.044 + 0.0042 * math.sin(PITCH) + 0.016)
MOUNT_QUAT = (math.cos(ROLL / 2) * math.cos(PITCH / 2), math.sin(ROLL / 2), math.sin(PITCH / 2), 0.0)


def camera_rays():
    """Pixel centers in the optical frame (+X forward), and the mount rotation in the torso."""
    u, v = np.meshgrid(np.arange(WIDTH) + 0.5, np.arange(HEIGHT) + 0.5)
    y = (1 - 2 * u / WIDTH) * math.tan(math.radians(87) / 2)
    z = (1 - 2 * v / HEIGHT) * math.tan(math.radians(58) / 2)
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
):
    row, pixel = wp.tid()
    world = worlds[row]
    rot = xmat[world, torso]
    direction = rot @ directions[pixel]
    origin = xpos[world, torso] + rot @ offset + 0.05 * direction
    query = wp.bvh_query_ray(bvh, origin, direction, roots[world])
    bound = int(0)
    closest = float(1.0e6)
    while wp.bvh_query_next(query, bound, closest):
        geom = enabled[bound - world * ngeom]
        dist, _ = _ray_geom_mesh_bvh(weld, kinds, bodies, meshes, materials, groups, sizes, colors,
                                    mat_colors, geom_pos, geom_rot, world, origin, direction, allowed,
                                    True, -1, geom, mesh_bvh, field_bvh, closest)
        if dist >= 0.0 and dist < closest:
            closest = dist
    image[row, pixel] = wp.where(closest < 1.0e6, (closest + 0.05) * forward[pixel], 1.0e6)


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


def clean_depth(meters):
    cropped = meters[:, None, 2:-2, 2:-2].clamp(0, 2) * 0.5
    return F.interpolate(cropped, size=(18, 32), mode="bilinear", align_corners=False)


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


class CarryCamera:
    def __init__(self, env, compile_noise=False):
        self.env = env
        sim = env.sim
        model = sim.mj_model
        self.torso = model.body("robot/torso_link").id
        rays, rotation = camera_rays()
        self.directions = wp.array(rays @ rotation.T, dtype=wp.vec3, device=sim.wp_device)
        self.forward = wp.array(rays[:, 0].copy(), dtype=float, device=sim.wp_device)
        self.ids = torch.arange(env.N, device=env.device, dtype=torch.int32)
        with wp.ScopedDevice(sim.wp_device):
            self.rc = mjw.create_render_context(mjm=model, nworld=env.N, cam_res=None, render_rgb=None,
                                                render_depth=None, use_textures=False, use_shadows=False,
                                                enabled_geom_groups=[0, 1, 2], cam_active=[False] * model.ncam)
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
        names = ("qpos", "mocap_pos", "mocap_quat", "xpos", "xquat", "xanchor", "xaxis", "xmat",
                 "xipos", "ximat", "geom_xpos", "geom_xmat", "site_xpos", "site_xmat")
        with wp.ScopedDevice(sim.wp_device):
            for name in names:
                # Warp leaves world and fixed geoms at their initialized poses during FK.
                setattr(self.mirror_data, name, wp.clone(getattr(sim.wp_data, name)))
        self.mirror_q = wp.to_torch(self.mirror_data.qpos)
        self.mirror_mp = wp.to_torch(self.mirror_data.mocap_pos)
        self.mirror_mq = wp.to_torch(self.mirror_data.mocap_quat)
        self.pos_sign = self.mirror_q.new_tensor((1., -1., 1.))
        self.quat_sign = self.mirror_q.new_tensor((1., -1., 1., -1.))
        # Express reflected-camera rays in the original scene, outputting mirrored pixel coordinates directly.
        rays, rotation = camera_rays()
        self.reflected_directions = wp.array((rays @ rotation.T) * (1., -1., 1.), dtype=wp.vec3, device=sim.wp_device)
        self.reflected_pos = (MOUNT_POS[0], -MOUNT_POS[1], MOUNT_POS[2])
        self.fast_mirror = False

    def _mirror_pose(self):
        env, sim = self.env, self.env.sim
        origin = env.scene.env_origins
        q = wp.to_torch(sim.wp_data.qpos)
        self.mirror_q.copy_(q)
        for entity in (env.robot, env.box):
            index = entity.indexing.free_joint_q_adr
            self.mirror_q[:, index[:3]] = origin + (q[:, index[:3]] - origin) * self.pos_sign
            self.mirror_q[:, index[3:7]] = q[:, index[3:7]] * self.quat_sign
        joints = env.robot.indexing.joint_q_adr
        self.mirror_q[:, joints] = self.mirror.joints(q[:, joints])
        self.mirror_mp.copy_(origin[:, None] + (wp.to_torch(sim.wp_data.mocap_pos) - origin[:, None]) * self.pos_sign)
        self.mirror_mq.copy_(wp.to_torch(sim.wp_data.mocap_quat) * self.quat_sign)

    def raw(self, ids=None, *, mirrored=False, reuse_bvh=False):
        ids = self.ids if ids is None else ids.int().contiguous()
        sim = self.env.sim
        model, data, rc = sim.wp_model, sim.wp_data, self.rc
        out = torch.empty((len(ids), HEIGHT * WIDTH), device=self.env.device)
        directions, offset = self.directions, MOUNT_POS
        if mirrored:
            if self.fast_mirror:
                directions, offset = self.reflected_directions, self.reflected_pos
            else:
                self._mirror_pose()
                data = self.mirror_data
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
            if not reuse_bvh:
                mjw.kinematics(model, data)
                mjw.refit_bvh(model, data, rc)
            wp.launch(_depth_rays, dim=out.shape, inputs=[
                wp.from_torch(ids), self.torso, data.xpos, data.xmat, wp.vec3(*offset),
                directions, self.forward, rc.bvh_ngeom, model.body_weldid, model.geom_type, model.geom_bodyid,
                model.geom_dataid, model.geom_matid, model.geom_group, model.geom_size, model.geom_rgba, model.mat_rgba,
                data.geom_xpos, data.geom_xmat, self.allowed, rc.bvh_id, rc.group_root, rc.enabled_geom_ids,
                rc.mesh_bvh_id, rc.hfield_bvh_id, wp.from_torch(out)])
        return out.view(-1, HEIGHT, WIDTH)

    def images(self, ids=None, paired=False):
        meters = self.raw(ids)
        clean = clean_depth(meters)
        noise = self.full_noise if ids is None else noisy_depth
        noisy = noise(meters, self.artifact_cdf, self.close_cdf, self.values) if self.env.randomize else clean
        if paired:
            reflected = self.raw(ids, mirrored=True, reuse_bvh=self.fast_mirror)
            mirror_image = (noise(reflected, self.artifact_cdf, self.close_cdf, self.values)
                            if self.env.randomize else clean_depth(reflected))
            return noisy, clean, mirror_image
        return noisy, clean
