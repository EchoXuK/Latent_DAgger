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


def placements(scene, box_half=DEFAULT_BOX_HALF):
    if scene not in SCENES:
        raise ValueError(scene)
    half_z = float(box_half[2])
    parked = [100., 100., -5.]
    if scene == "table_carry":
        return [.70, 0, .43 + half_z], [.70, 0, .43 - SLAB_HZ], [1.80, 0, .46 - SLAB_HZ]
    return ([.70, 0, half_z] if scene == "floor_box" else [100., 100., half_z]), parked, parked


def build_scene(physics_mode="hardware_500hz", scene="table_carry",
                box_half=DEFAULT_BOX_HALF, box_mass=DEFAULT_BOX_MASS):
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
    box, pickup, place = placements(scene, box_half)
    b = w.add_body(name="box", pos=box)
    b.add_freejoint(name="box_joint")
    b.add_geom(name="box_geom", type=mj.mjtGeom.mjGEOM_BOX, size=list(box_half), mass=float(box_mass),
               condim=4, contype=4, conaffinity=91, friction=FRICTION, rgba=[.8, .55, .25, 1])
    # Size the parked supports too, so an empty scene can later respawn them.
    tables = make_tables([[.70, 0], [1.80, 0]], [.43, .46], box_half[:2], [0., 0.], [True, True])
    for suffix, (_, centers, halves) in zip(("", "_pedestal"), tables.parts()):
        for k, base in enumerate(("pickup_table", "place_table")):
            name = base + suffix
            pos = centers[k] if scene == "table_carry" else TABLE_PARK
            t = w.add_body(name=name, pos=pos, mocap=True)
            t.add_geom(name=name+"_geom", type=mj.mjtGeom.mjGEOM_BOX, size=halves[k],
                       contype=8, conaffinity=22, condim=1, friction=FRICTION, rgba=[.3, .5, .6, 1])
            for side in ("left", "right"):
                for axis in ("yaw", "pitch"):
                    s.add_exclude(bodyname1=f"{side}_wrist_{axis}_link", bodyname2=name)
    m = s.compile()
    if [m.joint(i+1).name for i in range(29)] != G1_JOINT_NAMES:
        raise ValueError("unexpected robot DOF order")
    return m


def reset(m, d, height=.88):
    mj.mj_resetData(m, d)
    d.qpos[2] = height
    d.qpos[7:36] = Q0
    mj.mj_forward(m, d)


def respawn(m, d, scene):
    box_half = tuple(m.geom_size[m.geom("box_geom").id])
    box, pickup, place = placements("table_carry" if scene == "empty" else scene, box_half)
    r = d.xmat[m.body("pelvis").id].reshape(3, 3)
    yaw = math.atan2(r[1, 0], r[0, 0])
    direction = np.array([math.cos(yaw), math.sin(yaw)])
    quat = [math.cos(yaw/2), 0, 0, math.sin(yaw/2)]
    d.qpos[36:38] = d.qpos[:2]+box[0]*direction
    d.qpos[38], d.qpos[39:43] = box[2], quat
    d.qvel[35:] = 0
    if scene != "floor_box":
        for i, p in enumerate((pickup, place)):
            d.mocap_pos[i, :2] = d.qpos[:2]+p[0]*direction
            d.mocap_pos[i, 2], d.mocap_quat[i] = p[2], quat
            d.mocap_pos[i+2, :2] = d.mocap_pos[i, :2]
            d.mocap_pos[i+2, 2], d.mocap_quat[i+2] = (p[2] - SLAB_HZ)/2, quat
    else:
        d.mocap_pos[:] = TABLE_PARK
    mj.mj_forward(m, d)


def contact_lookup(m):
    lookup = {}
    for i, link in enumerate(("left_ankle_roll_link", "right_ankle_roll_link",
                              "left_wrist_yaw_link", "right_wrist_yaw_link")):
        other = m.geom("ground" if i < 2 else "box_geom").id
        kind = mj.mjtGeom.mjGEOM_SPHERE if i < 2 else mj.mjtGeom.mjGEOM_BOX
        for g in np.flatnonzero((m.geom_type == kind) & (m.geom_bodyid == m.body(link).id) & (m.geom_contype != 0)):
            lookup[g, other] = lookup[other, g] = i
    return lookup


def contacts(d, lookup):
    flags = [False]*4
    for a, b in d.contact.geom:
        if (a, b) in lookup:
            flags[lookup[a, b]] = True
    return ContactState(*flags)
