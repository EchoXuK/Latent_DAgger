"""Build the G1 carry model without the training environment."""
import math

import mujoco as mj
import numpy as np

from src.blinkmimic.table_geom import make_tables, SLAB_HZ, TABLE_PARK
from deploy.config import ROOT, G1_JOINT_NAMES, ARMATURE, EFFORT, KP, KD, MODES, Q0, SCENES
from deploy.protocol.messages import ContactState

FRICTION = [1., .005, .0001]
DEFAULT_BOX_HALF = (.10, .10, .10)
DEFAULT_BOX_MASS = 2.
DEFAULT_BOX_RGBA = (.80, .55, .25, 1.0)
DEFAULT_TABLE_RGBA = (.30, .50, .60, 1.0)

BOX_PRESETS = {
    "default": dict(half_size=(0.10, 0.10, 0.10), mass=2.0, rgba=(0.80, 0.55, 0.25, 1.0)),
    "small": dict(half_size=(0.08, 0.08, 0.08), mass=1.2, rgba=(0.88, 0.68, 0.28, 1.0)),
    "wide": dict(half_size=(0.10, 0.15, 0.10), mass=2.5, rgba=(0.78, 0.42, 0.24, 1.0)),
    "tall": dict(half_size=(0.10, 0.12, 0.15), mass=2.5, rgba=(0.72, 0.58, 0.22, 1.0)),
    "large": dict(half_size=(0.13, 0.14, 0.12), mass=3.2, rgba=(0.65, 0.38, 0.20, 1.0)),
    "box34_w30": dict(half_size=(0.170, 0.150, 0.145), mass=1.5, rgba=(0.84, 0.56, 0.24, 1.0)),
    "box34_w34": dict(half_size=(0.150, 0.170, 0.145), mass=1.5, rgba=(0.85, 0.42, 0.22, 1.0)),
    "box34_w29": dict(half_size=(0.150, 0.145, 0.170), mass=1.5, rgba=(0.76, 0.62, 0.26, 1.0)),
}

TABLE_PRESETS = {
    "default": (0.43, 0.46),
    "low": (0.22, 0.28),
    "mid_low": (0.32, 0.38),
    "mid_high": (0.52, 0.56),
    "high": (0.62, 0.66),
}
DEFAULT_TABLE_HEIGHTS = TABLE_PRESETS["default"]

# (xy, table_top or None for floor, box_preset or None for empty table, table_rgba)
MULTI_BOX_STATIONS = (
    ((0.75, 0.00), 0.43, "default", (0.30, 0.50, 0.60, 1.0)),
    ((1.20, 1.35), 0.24, "small", (0.28, 0.58, 0.52, 1.0)),
    ((1.20, -1.35), 0.62, "tall", (0.35, 0.42, 0.66, 1.0)),
    ((2.60, 1.05), 0.33, "wide", (0.30, 0.54, 0.58, 1.0)),
    ((2.60, -1.05), 0.54, "large", (0.34, 0.46, 0.64, 1.0)),
    ((2.10, 0.00), 0.46, None, (0.24, 0.46, 0.54, 1.0)),
    ((0.15, 1.40), None, "default", None),
)

BOX_34_30_29_STATIONS = (
    ((0.75, 0.00), 0.54, "box34_w30", (0.34, 0.46, 0.64, 1.0)),   # front: 0.54m table, W=30 H=29
    ((1.30, 1.45), 0.43, "box34_w34", (0.30, 0.50, 0.60, 1.0)),   # left-front: 0.43m table, W=34 H=29
    ((1.30, -1.45), 0.62, "box34_w29", (0.35, 0.42, 0.66, 1.0)),  # right-front: 0.62m table, W=29 H=34
    ((2.75, 1.35), 0.33, "box34_w30", (0.30, 0.54, 0.58, 1.0)),   # far-left: 0.33m low table, W=30 H=29
    ((2.75, -1.35), 0.43, "box34_w29", (0.30, 0.50, 0.60, 1.0)),  # far-right: 0.43m table, W=29 H=34
    ((2.85, 0.00), 0.62, "box34_w34", (0.35, 0.42, 0.66, 1.0)),   # far-center: 0.62m table, W=34 H=29
    ((2.00, 0.00), 0.50, None, (0.24, 0.46, 0.54, 1.0)),          # center empty 0.50m place table
    ((4.15, 0.00), 0.75, None, (0.36, 0.44, 0.52, 1.0), {         # 75cm 4-corner-leg long table
        "legs": "four_corner",
        "size": (0.70, 1.80),
        "leg_half": 0.025,
        "inset": 0.045,
        "boxes": ((-0.16, -0.25, "box34_w30"),),
    }),
    ((0.10, 1.50), None, "box34_w30", None),                      # left floor, W=30 H=29
    ((0.10, -1.50), None, "box34_w34", None),                     # right floor, W=34 H=29
    ((-1.05, 0.00), None, "box34_w29", None),                     # rear floor, W=29 H=34
)

LONG_TABLE_STATIONS = (
    ((0.91, 0.00), 0.75, None, (0.36, 0.44, 0.52, 1.0), {         # front edge x=0.56m, 4 corner legs
        "legs": "four_corner",
        "size": (0.70, 1.80),
        "leg_half": 0.025,
        "inset": 0.045,
        "boxes": (
            (-0.16, 0.00, "box34_w30"),
            (-0.18, 0.56, "box34_w34"),
            (-0.18, -0.56, "box34_w29"),
        ),
    }),
)

MULTI_SCENE_STATIONS = {
    "multi_box": MULTI_BOX_STATIONS,
    "box_34_30_29": BOX_34_30_29_STATIONS,
    "long_table": LONG_TABLE_STATIONS,
}


def _unpack_station(entry):
    if len(entry) == 4:
        return (*entry, None)
    return entry


def _four_leg_offsets(size_xy, leg_half=0.025, inset=0.045):
    lx = max(float(leg_half), 0.5 * float(size_xy[0]) - float(inset))
    ly = max(float(leg_half), 0.5 * float(size_xy[1]) - float(inset))
    return ((lx, ly), (lx, -ly), (-lx, ly), (-lx, -ly))


def _table_part(xy, top, half_xy):
    slab_xy = np.clip(np.asarray(half_xy, dtype=float) + .015, .10, .22)
    slab_half = np.array([slab_xy[0], slab_xy[1], SLAB_HZ])
    slab_center = np.array([xy[0], xy[1], top - SLAB_HZ])
    ped_active = top > 2 * SLAB_HZ + .02
    ped_hz = .5 * (top - 2 * SLAB_HZ) if ped_active else .01
    ped_half = np.array([min(.055, .45 * slab_xy[0]), min(.055, .45 * slab_xy[1]), ped_hz])
    ped_center = np.array([xy[0], xy[1], ped_hz]) if ped_active else np.array(TABLE_PARK, dtype=float)
    return (slab_center, slab_half), (ped_active, ped_center, ped_half)


def _box_inertia(half, mass):
    hx, hy, hz = map(float, half)
    m = float(mass)
    return np.array([hy*hy + hz*hz, hx*hx + hz*hz, hx*hx + hy*hy]) * (m / 3.0)


def _update_box_geom_bounds(m, gid, half):
    half = np.asarray(half, dtype=float)
    m.geom_size[gid] = half
    m.geom_rbound[gid] = float(np.linalg.norm(half))
    m.geom_aabb[gid] = [0., 0., 0., *half]


def _add_table_exclusions(spec, table_name):
    for side in ("left", "right"):
        for axis in ("yaw", "pitch"):
            spec.add_exclude(bodyname1=f"{side}_wrist_{axis}_link", bodyname2=table_name)


def placements(scene, box_half=DEFAULT_BOX_HALF, table_heights=DEFAULT_TABLE_HEIGHTS):
    if scene not in SCENES:
        raise ValueError(scene)
    half_z = float(box_half[2])
    pickup_top, place_top = float(table_heights[0]), float(table_heights[1])
    parked = [100., 100., -5.]
    if scene == "table_carry":
        return [.70, 0, pickup_top + half_z], [.70, 0, pickup_top - SLAB_HZ], [1.80, 0, place_top - SLAB_HZ]
    return ([.70, 0, half_z] if scene == "floor_box" else [100., 100., half_z]), parked, parked


def build_scene(physics_mode="hardware_500hz", scene="table_carry",
                box_half=DEFAULT_BOX_HALF, box_mass=DEFAULT_BOX_MASS,
                table_heights=DEFAULT_TABLE_HEIGHTS, box_rgba=None):
    if scene not in SCENES:
        raise ValueError(scene)
    s = mj.MjSpec.from_file(str(ROOT.parent / "data/g1_carry/g1_29dof.xml"))
    for elem in [*s.actuators, *s.keys]:
        s.delete(elem)
    o = s.option
    o.timestep = 1 / MODES[physics_mode]
    o.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    o.cone = mj.mjtCone.mjCONE_PYRAMIDAL
    o.solver = mj.mjtSolver.mjSOL_NEWTON
    o.iterations, o.ls_iterations, o.tolerance = 100, 50, 1e-6
    for i, name in enumerate(G1_JOINT_NAMES):
        s.joint(name).armature = ARMATURE[i]
        a = s.add_actuator(name=name+"_drive", target=name, trntype=mj.mjtTrn.mjTRN_JOINT)
        limit = [-EFFORT[i], EFFORT[i]]
        if physics_mode == "hardware_500hz":
            a.gainprm[0] = 1
            a.ctrllimited, a.ctrlrange = True, limit
        else:
            a.biastype = mj.mjtBias.mjBIAS_AFFINE
            a.gainprm[0] = KP[i]
            a.biasprm[1:3] = [-KP[i], -KD[i]]
            a.forcelimited, a.forcerange = True, limit
    w = s.worldbody
    w.add_geom(name="ground", type=mj.mjtGeom.mjGEOM_PLANE, size=[0, 0, .1],
               contype=1, conaffinity=102, condim=1, friction=FRICTION, rgba=[.5, .55, .58, 1])
    if scene in MULTI_SCENE_STATIONS:
        box_idx = table_idx = 0
        for entry in MULTI_SCENE_STATIONS[scene]:
            xy, top, b_preset, t_rgba, table_spec = _unpack_station(entry)
            if table_spec is not None and table_spec.get("boxes"):
                box_items = table_spec["boxes"]
            elif b_preset is not None:
                box_items = ((0.0, 0.0, b_preset),)
            else:
                box_items = ()
            table_half_xy = DEFAULT_BOX_HALF[:2]
            for dx_off, dy_off, preset_name in box_items:
                spec = BOX_PRESETS[preset_name]
                half = spec["half_size"]
                mass = spec["mass"]
                rgba = spec["rgba"]
                bname = "box" if box_idx == 0 else f"box_{box_idx}"
                bz = (0.0 if top is None else float(top)) + float(half[2])
                b = w.add_body(name=bname, pos=[xy[0] + dx_off, xy[1] + dy_off, bz])
                b.add_freejoint(name=bname + "_joint")
                b.add_geom(name=bname + "_geom", type=mj.mjtGeom.mjGEOM_BOX, size=list(half), mass=float(mass),
                           condim=4, contype=4, conaffinity=91, friction=FRICTION, rgba=list(rgba))
                box_idx += 1
                table_half_xy = half[:2]
            if top is not None:
                rgba = list(DEFAULT_TABLE_RGBA if t_rgba is None else t_rgba)
                if table_spec is not None and table_spec.get("legs") == "four_corner":
                    size_xy = table_spec["size"]
                    leg_half = float(table_spec.get("leg_half", 0.025))
                    inset = float(table_spec.get("inset", 0.045))
                    slab_h = np.array([0.5 * float(size_xy[0]), 0.5 * float(size_xy[1]), SLAB_HZ])
                    slab_c = np.array([xy[0], xy[1], float(top) - SLAB_HZ])
                    tname = f"table_{table_idx}"
                    t = w.add_body(name=tname, pos=slab_c.tolist(), mocap=True)
                    t.add_geom(name=tname + "_geom", type=mj.mjtGeom.mjGEOM_BOX, size=slab_h.tolist(),
                               contype=8, conaffinity=22, condim=1, friction=FRICTION, rgba=rgba)
                    _add_table_exclusions(s, tname)
                    leg_hz = 0.5 * (float(top) - 2.0 * SLAB_HZ)
                    leg_h = np.array([leg_half, leg_half, leg_hz])
                    for li, (ox, oy) in enumerate(_four_leg_offsets(size_xy, leg_half, inset)):
                        lname = f"table_{table_idx}_pedestal_{li}"
                        lb = w.add_body(name=lname, pos=[xy[0] + ox, xy[1] + oy, leg_hz], mocap=True)
                        lb.add_geom(name=lname + "_geom", type=mj.mjtGeom.mjGEOM_BOX, size=leg_h.tolist(),
                                    contype=8, conaffinity=22, condim=1, friction=FRICTION, rgba=rgba)
                        _add_table_exclusions(s, lname)
                else:
                    (slab_c, slab_h), (_, ped_c, ped_h) = _table_part(xy, float(top), table_half_xy)
                    for suffix, pos, halves in (("", slab_c, slab_h), ("_pedestal", ped_c, ped_h)):
                        tname = f"table_{table_idx}{suffix}"
                        t = w.add_body(name=tname, pos=pos.tolist(), mocap=True)
                        t.add_geom(name=tname + "_geom", type=mj.mjtGeom.mjGEOM_BOX, size=halves.tolist(),
                                   contype=8, conaffinity=22, condim=1, friction=FRICTION, rgba=rgba)
                        _add_table_exclusions(s, tname)
                table_idx += 1
    else:
        rgba = list(DEFAULT_BOX_RGBA if box_rgba is None else box_rgba)
        box, pickup, place = placements(scene, box_half, table_heights)
        b = w.add_body(name="box", pos=box)
        b.add_freejoint(name="box_joint")
        b.add_geom(name="box_geom", type=mj.mjtGeom.mjGEOM_BOX, size=list(box_half), mass=float(box_mass),
                   condim=4, contype=4, conaffinity=91, friction=FRICTION, rgba=rgba)
        # Size the parked supports too, so an empty scene can later respawn them.
        tables = make_tables([[.70, 0], [1.80, 0]], [float(table_heights[0]), float(table_heights[1])],
                             box_half[:2], [0., 0.], [True, True])
        for suffix, (_, centers, halves) in zip(("", "_pedestal"), tables.parts()):
            for k, base in enumerate(("pickup_table", "place_table")):
                name = base + suffix
                pos = centers[k] if scene == "table_carry" else TABLE_PARK
                t = w.add_body(name=name, pos=pos, mocap=True)
                t.add_geom(name=name+"_geom", type=mj.mjtGeom.mjGEOM_BOX, size=halves[k],
                           contype=8, conaffinity=22, condim=1, friction=FRICTION, rgba=list(DEFAULT_TABLE_RGBA))
                _add_table_exclusions(s, name)
    m = s.compile()
    if [m.joint(i+1).name for i in range(29)] != G1_JOINT_NAMES:
        raise ValueError("unexpected robot DOF order")
    return m


def box_geoms(m):
    ids = []
    for gid in range(m.ngeom):
        name = m.geom(gid).name
        if name == "box_geom" or (name.startswith("box_") and name.endswith("_geom")):
            ids.append(gid)
    return sorted(ids, key=lambda g: (0 if m.geom(g).name == "box_geom" else 1, m.geom(g).name))


def reset(m, d, height=.88):
    mj.mj_resetData(m, d)
    d.qpos[2] = height
    d.qpos[7:36] = Q0
    mj.mj_forward(m, d)


def _robot_frame(m, d):
    r = d.xmat[m.body("pelvis").id].reshape(3, 3)
    yaw = math.atan2(r[1, 0], r[0, 0])
    c, s = math.cos(yaw), math.sin(yaw)
    return d.qpos[:2].copy(), np.array([[c, -s], [s, c]]), [math.cos(yaw/2), 0, 0, math.sin(yaw/2)]


def respawn(m, d, scene, table_heights=DEFAULT_TABLE_HEIGHTS):
    origin, rot2, quat = _robot_frame(m, d)
    if scene in MULTI_SCENE_STATIONS:
        box_idx = table_idx = 0
        for entry in MULTI_SCENE_STATIONS[scene]:
            xy, top, b_preset, _, table_spec = _unpack_station(entry)
            world_xy = origin + rot2 @ np.asarray(xy, dtype=float)
            if table_spec is not None and table_spec.get("boxes"):
                box_items = table_spec["boxes"]
            elif b_preset is not None:
                box_items = ((0.0, 0.0, b_preset),)
            else:
                box_items = ()
            for dx_off, dy_off, _ in box_items:
                bname = "box" if box_idx == 0 else f"box_{box_idx}"
                qadr = m.joint(bname + "_joint").qposadr[0]
                half_z = float(m.geom_size[m.geom(bname + "_geom").id, 2])
                bz = (0.0 if top is None else float(top)) + half_z
                b_xy = origin + rot2 @ (np.asarray(xy, dtype=float) + np.array([dx_off, dy_off]))
                d.qpos[qadr:qadr+2] = b_xy
                d.qpos[qadr+2] = bz
                d.qpos[qadr+3:qadr+7] = quat
                box_idx += 1
            if top is not None:
                if table_spec is not None and table_spec.get("legs") == "four_corner":
                    tname = f"table_{table_idx}"
                    mid = int(m.body_mocapid[m.body(tname).id])
                    d.mocap_pos[mid, :2] = world_xy
                    d.mocap_pos[mid, 2] = float(top) - SLAB_HZ
                    d.mocap_quat[mid] = quat
                    size_xy = table_spec["size"]
                    leg_half = float(table_spec.get("leg_half", 0.025))
                    inset = float(table_spec.get("inset", 0.045))
                    leg_hz = 0.5 * (float(top) - 2.0 * SLAB_HZ)
                    for li, (ox, oy) in enumerate(_four_leg_offsets(size_xy, leg_half, inset)):
                        lname = f"table_{table_idx}_pedestal_{li}"
                        lmid = int(m.body_mocapid[m.body(lname).id])
                        l_xy = origin + rot2 @ (np.asarray(xy, dtype=float) + np.array([ox, oy]))
                        d.mocap_pos[lmid, :2] = l_xy
                        d.mocap_pos[lmid, 2] = leg_hz
                        d.mocap_quat[lmid] = quat
                else:
                    for suffix in ("", "_pedestal"):
                        tname = f"table_{table_idx}{suffix}"
                        mid = int(m.body_mocapid[m.body(tname).id])
                        if suffix == "":
                            tz = float(top) - SLAB_HZ
                        else:
                            tz = float(m.geom_size[m.geom(tname + "_geom").id, 2])
                        d.mocap_pos[mid, :2] = world_xy
                        d.mocap_pos[mid, 2] = tz
                        d.mocap_quat[mid] = quat
                table_idx += 1
        d.qvel[35:] = 0
        mj.mj_forward(m, d)
        return
    box_half = tuple(m.geom_size[m.geom("box_geom").id])
    box, pickup, place = placements("table_carry" if scene == "empty" else scene, box_half, table_heights)
    direction = rot2[:, 0]
    d.qpos[36:38] = origin + box[0]*direction
    d.qpos[38], d.qpos[39:43] = box[2], quat
    d.qvel[35:] = 0
    if scene != "floor_box":
        for i, p in enumerate((pickup, place)):
            d.mocap_pos[i, :2] = origin + p[0]*direction
            d.mocap_pos[i, 2], d.mocap_quat[i] = p[2], quat
            d.mocap_pos[i+2, :2] = d.mocap_pos[i, :2]
            d.mocap_pos[i+2, 2], d.mocap_quat[i+2] = (p[2] - SLAB_HZ)/2, quat
    else:
        d.mocap_pos[:] = TABLE_PARK
    mj.mj_forward(m, d)


def apply_single_scene_preset(m, d, scene, box_half, box_mass,
                              table_heights=DEFAULT_TABLE_HEIGHTS, box_rgba=None):
    """Update box size/mass and table heights in place on a single-box scene."""
    if scene in MULTI_SCENE_STATIONS:
        raise ValueError("apply_single_scene_preset is only for single-box scenes")
    half = np.asarray(box_half, dtype=float)
    mass = float(box_mass)
    bid = m.body("box").id
    gid = m.geom("box_geom").id
    _update_box_geom_bounds(m, gid, half)
    m.body_mass[bid] = mass
    m.body_inertia[bid] = _box_inertia(half, mass)
    if box_rgba is not None:
        m.geom_rgba[gid] = np.asarray(box_rgba, dtype=float)
    tables = make_tables([[.70, 0], [1.80, 0]], [float(table_heights[0]), float(table_heights[1])],
                         half[:2], [0., 0.], [True, True])
    for suffix, (_, _, halves) in zip(("", "_pedestal"), tables.parts()):
        for k, base in enumerate(("pickup_table", "place_table")):
            tgid = m.geom(base + suffix + "_geom").id
            _update_box_geom_bounds(m, tgid, halves[k])
    # Recompute derived inertial constants on a scratch MjData so live robot state stays intact.
    mj.mj_setConst(m, mj.MjData(m))
    respawn(m, d, scene, table_heights=table_heights)


def contact_lookup(m):
    lookup = {}
    boxes = box_geoms(m)
    for i, link in enumerate(("left_ankle_roll_link", "right_ankle_roll_link",
                              "left_wrist_yaw_link", "right_wrist_yaw_link")):
        others = (m.geom("ground").id,) if i < 2 else boxes
        kind = mj.mjtGeom.mjGEOM_SPHERE if i < 2 else mj.mjtGeom.mjGEOM_BOX
        for g in np.flatnonzero((m.geom_type == kind) & (m.geom_bodyid == m.body(link).id) & (m.geom_contype != 0)):
            for other in others:
                lookup[g, other] = lookup[other, g] = i
    return lookup


def held_box_geom(d, lookup, box_geom_ids):
    if not box_geom_ids:
        return None
    box_set = set(box_geom_ids)
    touched = {}
    for a, b in d.contact.geom:
        if (a, b) not in lookup:
            continue
        side = lookup[a, b]
        if side < 2:
            continue
        bgid = int(a) if int(a) in box_set else int(b) if int(b) in box_set else None
        if bgid is not None:
            touched[bgid] = touched.get(bgid, 0) | (1 << (side - 2))
    if not touched:
        return None
    both = [g for g, mask in touched.items() if mask == 3]
    if both:
        return both[0]
    return next(iter(touched))


def contacts(d, lookup):
    flags = [False]*4
    for a, b in d.contact.geom:
        if (a, b) in lookup:
            flags[lookup[a, b]] = True
    return ContactState(*flags)
