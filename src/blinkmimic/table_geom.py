"""Offline distance queries on a private copy of the G1 collision model."""

import csv
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import mujoco as mj
import numpy as np

from .box_carry import CARRY_ASSET, OMNICONTACT_JOINTS, TABLE_HALF_SIZE, parse_has_box, reference_tables, task_robot


@dataclass(frozen=True)
class TableDistance:
    min_dist_m: float
    body_name: str | None
    hit_part: str | None
    table_index: int | None
    violated_margin: bool


class TableGeom:
    """State q follows robot.joint_names. Table coordinates are slab centers."""

    def __init__(self, margin_m=.025, slab_only=False):
        self.margin_m = margin_m
        spec = mj.MjSpec.from_file(str(CARRY_ASSET))
        self.parts = ["slab"]
        if not slab_only:
            self.parts.extend(f"leg{i}" for i in range(4))
        for part in self.parts:
            spec.worldbody.add_geom(name=part, type=mj.mjtGeom.mjGEOM_BOX, size=TABLE_HALF_SIZE,
                                    contype=0, conaffinity=0)
        self.model = m = spec.compile()
        self.data = mj.MjData(m)
        self.geoms = [m.geom(part).id for part in self.parts]
        self.robot_geoms = np.flatnonzero((m.geom_bodyid != 0) & ((m.geom_contype | m.geom_conaffinity) != 0))
        self.joints = task_robot("g1", "box_carry").joint_names
        ids = [m.joint(name).id for name in self.joints]
        self.qadr = m.jnt_qposadr[ids]
        self.limits = m.jnt_range[ids].T

    def query(self, root_p, root_R, q, tables):
        m, d = self.model, self.data
        d.qpos[:3] = root_p
        mj.mju_mat2Quat(d.qpos[3:7], np.ascontiguousarray(root_R, dtype=float).reshape(9))
        d.qpos[self.qadr] = q
        tables = np.asarray(tables, dtype=float).reshape(-1, 3)
        if not np.isfinite(d.qpos).all() or not np.isfinite(tables).all():
            raise ValueError("nonfinite robot or table pose")
        mj.mj_fwdPosition(m, d)
        witness = np.empty(6)
        best = TableDistance(float("inf"), None, None, None, False)
        hx, hy, hz = TABLE_HALF_SIZE
        for index, (x, y, z) in enumerate(tables):
            if z + hz <= .04:
                continue
            # Direct distance queries use geom_xpos/xmat and size. No contact filtering or dynamics.
            d.geom_xpos[self.geoms[0]] = (x, y, z)
            h = (z - hz) / 2
            for g, (sx, sy) in zip(self.geoms[1:], product((-1, 1), repeat=2)):
                d.geom_xpos[g] = (x + sx * (hx - .02), y + sy * (hy - .02), h)
                m.geom_size[g] = (.02, .02, h)
                m.geom_rbound[g] = np.linalg.norm(m.geom_size[g])
            for g in self.geoms:
                for robot in self.robot_geoms:
                    dist = mj.mj_geomDistance(m, d, robot, g, mj.mjMAXVAL, witness)
                    # Some native CCD degeneracies return zero with separated witness points.
                    # Translate both shapes identically to change roundoff without changing the gap.
                    if dist == 0. and np.linalg.norm(witness[:3] - witness[3:]) > 1e-7:
                        pair = [robot, g]
                        original = d.geom_xpos[pair]
                        try:
                            for offset in (.03125, -.357, .861, -1.277):
                                d.geom_xpos[pair] = original + offset
                                dist = mj.mj_geomDistance(m, d, robot, g, mj.mjMAXVAL, witness)
                                if dist != 0.:
                                    break
                        finally:
                            d.geom_xpos[pair] = original
                    if dist < best.min_dist_m:
                        part = "slab" if g == self.geoms[0] else "leg"
                        best = TableDistance(dist, m.body(m.geom_bodyid[robot]).name, part, index,
                                             dist < self.margin_m)
        return best


def audit_reference_table_feasibility(manifest_dir, margin_m=.025, include_legs=True, *, stage=None, max_frames=None):
    """Return the worst frame and violation count per reference with an active table."""
    root = Path(manifest_dir)
    detector = TableGeom(margin_m, slab_only=not include_legs)
    order = [OMNICONTACT_JOINTS.index(name) for name in detector.joints]
    results = {}
    with (root / "manifest.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if (stage and row["stage"] != stage) or not parse_has_box(row):
                continue
            key = row["clip_npz"]
            with np.load(root / key, allow_pickle=False) as data:
                tables = reference_tables(row, data)
                if not (tables[:, 2] + TABLE_HALF_SIZE[2] > .04).any():
                    if stage is not None:
                        results[key] = dict(frame=None, violated_frames=0, min_dist_m=None, violated_margin=False)
                    continue
                joints = np.clip(data["joint_pos"][:, order], *detector.limits)
                worst, count = None, 0
                for i, (p, quat, q) in enumerate(zip(data["base_pos_w"], data["base_quat_w"], joints)):
                    if max_frames and i >= max_frames:
                        break
                    R = np.empty(9)
                    mj.mju_quat2Mat(R, quat / np.linalg.norm(quat))
                    hit = detector.query(p, R, q, tables)
                    count += hit.violated_margin
                    if worst is None or hit.min_dist_m < worst.min_dist_m:
                        worst, frame = hit, i
                results[key] = dict(frame=frame, violated_frames=count, **asdict(worst))
    return results
