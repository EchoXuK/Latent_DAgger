"""Summarize G1 sole motion over identical surviving prefixes of matched walking clips."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from blinkmimic.box_carry import task_robot
from blinkmimic.carry_reset import ANKLES, sole_collision_spheres
from blinkmimic.kinematics import Kinematics
from blinkmimic.motion import CONTROL_DT
from blinkmimic.sole import sole_motion


def longest(binary):
    edges = np.diff(np.r_[0, binary.astype(int), 0])
    return int((np.flatnonzero(edges == -1)-np.flatnonzero(edges == 1)).max(initial=0))


def gait(directory):
    robot = task_robot("g1", "box_carry", dr_profile="deploy_v1")
    kin = Kinematics(robot, "cpu")
    spheres = sole_collision_spheres(mj.MjModel.from_xml_path(str(robot.mjcf_path)), kin)
    feet = [robot.tracked_bodies.index(name) for name in ANKLES]

    def read(branch):
        with np.load(directory / (branch+'.npz')) as a:
            return {k: a[k] for k in a.files}
    teacher, student = read('teacher'), read('student')
    for key in ('names', 'n', 'joints', 'ref_p', 'ref_R', 'ref_q'):
        np.testing.assert_array_equal(teacher[key], student[key], err_msg=key)
    # Standalone teachers and students use slightly different FP32 heading calculations.
    np.testing.assert_array_equal(teacher['cmd'][..., 2:], student['cmd'][..., 2:])
    np.testing.assert_allclose(teacher['cmd'][..., :2], student['cmd'][..., :2], atol=2e-5, rtol=0)
    np.testing.assert_array_equal(student['joints'], robot.joint_names)

    def score(data, i, n, ref=False):
        def tensor(k):
            return torch.from_numpy(data[k][:n, i]).float()
        p, R, q = [tensor(('ref_' if ref else '')+k) for k in ('p', 'R', 'q')]
        v, w, qd = (0*p, 0*p, 0*q) if ref else (tensor('v'), tensor('w'), tensor('qd'))
        fk = kin.forward(p, R, v, w, q, qd)
        gap, sq = sole_motion(*(x[:,feet] for x in fk), spheres)
        amp = np.diff(np.percentile(gap.numpy()*1000, [5,95], axis=0), axis=0)[0]
        result = dict(amp_mm=float(amp.mean()), left_mm=float(amp[0]), right_mm=float(amp[1]))
        if not ref:
            contact = data['ct'][:n, i, :2].astype(bool)
            onset = contact & ~np.roll(contact, 1, axis=0)
            onset[0] = False
            slip = sq[..., :2].sum(-1).sqrt().numpy()
            hit = sq[..., 2].sqrt().numpy()
            action = data['action'][:n, i]
            result.update(touchdowns_hz=float(onset.sum()*1./(n*CONTROL_DT)),
                          max_left_s=longest(contact[:,0])*CONTROL_DT,
                          max_right_s=longest(contact[:,1])*CONTROL_DT,
                          ds=float(contact.all(1).mean()), flight=float((~contact.any(1)).mean()),
                          stance_slip_mps=float(slip[contact].mean()) if contact.any() else None,
                          touchdown_vz_abs_mps=float(hit[onset].mean()) if onset.any() else None,
                          action_delta_rms=float(np.sqrt(np.mean(np.diff(action, axis=0)**2))))
        return result

    rows = []
    for i, name in enumerate(student['names']):
        label = name.casefold().replace('-', '_').replace(' ', '_')
        if not (label.startswith('04_') and 'run' not in label and ('walk' in label or 'side_step' in label)):
            continue
        total = int(student['n'][i])
        valid = np.logical_and(teacher['alive'][:total, i], student['alive'][:total, i])
        n = int(np.logical_and.accumulate(valid).sum())
        if n < 2:
            raise ValueError(f"{name} has no usable common prefix")
        rows.append(dict(clip=str(name), frames=n, full=total, reference=score(student, i, n, True),
                         teacher=score(teacher, i, n), student=score(student, i, n)))
    result = dict(clips=len(rows), complete=sum(r['frames']==r['full'] for r in rows))
    for branch in ('reference', 'teacher', 'student'):
        summary = {}
        for key in rows[0][branch]:
            values = [r[branch][key] for r in rows if r[branch][key] is not None]
            if values:
                summary[key] = float(np.mean(values))
        summary['median_amp_mm'] = float(np.median([r[branch]['amp_mm'] for r in rows]))
        result[branch] = summary
    return dict(summary=result, clips=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(gait(args.directory), indent=2, allow_nan=False))
