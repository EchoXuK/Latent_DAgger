"""Compare gravity-relative torso sway and gait tracking on matching physical frames."""
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

OUT = Path(__file__).resolve().parent
EXP = OUT.parents[2]
ROOT = EXP.parents[1]
WORK = EXP / "stage_video_work"
model = mujoco.MjModel.from_xml_path(str(ROOT / "data/g1_carry/g1_29dof.xml"))
waist = [int(model.joint("waist_" + axis + "_joint").qposadr[0]) for axis in ("yaw", "roll", "pitch")]
filter3 = butter(2, 3, btype="highpass", fs=50, output="sos")
data = mujoco.MjData(model)


def orientation(pose):
    root = Rotation.from_quat(pose[:, [4, 5, 6, 3]])
    torso = (root * Rotation.from_euler("ZXY", pose[:, waist])).as_matrix()
    # Check the composition against the renderer's original MuJoCo articulated robot.
    data.qpos[:] = pose[len(pose)//2, :36]
    mujoco.mj_kinematics(model, data)
    assert np.allclose(torso[len(pose)//2], data.body("torso_link").xmat.reshape(3, 3), atol=2e-6)
    roll = np.arctan2(torso[:, 2, 1], torso[:, 2, 2])
    pitch = np.arcsin(np.clip(-torso[:, 2, 0], -1, 1))
    r = root.as_matrix()
    return np.column_stack((roll, pitch)), np.arctan2(r[:, 1, 0], r[:, 0, 0])


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def metrics(pose, ref):
    tilt, _ = orientation(pose)
    ref_tilt, yaw = orientation(ref)
    error = np.rad2deg(np.unwrap(tilt-ref_tilt, axis=0))
    drift = pose[:, :2] - ref[:, :2]
    lateral = 100 * (drift[:, 1]*np.cos(yaw) - drift[:, 0]*np.sin(yaw))
    keep = slice(10, -10)
    err = error[keep]
    fast = sosfiltfilt(filter3, error, axis=0)[keep]
    return dict(torso_roll_deg=float(err[:, 0].std()), torso_pitch_deg=float(err[:, 1].std()),
                torso_roll_fast_deg=rms(fast[:, 0]), torso_pitch_fast_deg=rms(fast[:, 1]),
                pelvis_lateral_cm=float(lateral[keep].std()),
                joint_tracking_rad=rms(pose[keep, 7:36] - ref[keep, 7:36]))


def summarize(rows):
    policies = rows[0]['metrics']
    return dict(clips=len(rows), mean={p:{k:float(np.mean([row['metrics'][p][k] for row in rows]))
                                           for k in policies[p]} for p in policies})


def main():
    ref = np.load(WORK/'final/reference.npy', mmap_mode='r')
    arr = {n:np.load(WORK/folder/'real.npy', mmap_mode='r') for n,folder in [('A','final'),('B','baseline')]}
    steps = {n:np.load(WORK/folder/'steps.npy') for n,folder in [('A','final'),('B','baseline')]}
    failed = {n:np.load(WORK/folder/'failed.npy') for n,folder in [('A','final'),('B','baseline')]}
    meta = np.load(WORK/'final/clips.npz')
    report = dict(definition="50 Hz real robot states. Match the reference at the same frame; remove the first/last 0.2 seconds. Torso roll/pitch and reference-heading lateral position are measured as within-clip standard deviations of tracking residual. Fast roll/pitch is RMS of the zero-phase 3 Hz high-pass residual. Average clips equally.", archive={})
    for stage in ('04_locomotion','02_carry_move'):
        rows = []
        for i in np.flatnonzero(meta['stages']==stage):
            start = int(meta['starts'][i])
            length = int(min(steps['A'][i],steps['B'][i])) + 1
            if length < 50:
                continue
            sl = slice(start, start + length)
            rows.append(dict(name=str(meta['names'][i]),both_finished=bool(not (failed['A'][i] or failed['B'][i])),
                             metrics={name:metrics(poses[sl],ref[sl]) for name,poses in arr.items()}))
        complete = [row for row in rows if row['both_finished']]
        report['archive'][stage] = dict(common_complete=summarize(complete), common_live=summarize(rows),
                                        paired_worse={k:sum(r['metrics']['A'][k] > r['metrics']['B'][k] for r in complete)
                                                      for k in complete[0]['metrics']['A']}, per_clip=rows)
    (OUT/'gait_archive.json').write_text(json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False)+'\n')
    iterations = (3280,6574,9855,12007,13087)
    if not all((OUT/f'walk_{it:06}.npz').is_file() for it in iterations):
        return
    snapshots = {}
    walk = np.flatnonzero(meta['stages']=='04_locomotion')
    expected_joints = [model.joint(i).name for i in range(1, model.njnt)]
    for it in iterations:
        with np.load(OUT/f'walk_{it:06}.npz') as tape:
            assert tape['names'].tolist() == meta['names'][walk].tolist() and tape['joints'].tolist() == expected_joints
            snapshots[str(round(float(tape['minutes'])))] = (tape['poses'],tape['steps'],tape['failed'])
    all_rows = []
    for j, i in enumerate(walk):
        length = min(int(v[1][j]) for v in snapshots.values())+1
        if length < 50:
            continue
        start=int(meta['starts'][i])
        check = {k:metrics(v[0][j,:length],ref[start:start+length]) for k,v in snapshots.items()}
        all_rows.append(dict(name=str(meta['names'][i]),all_finished=all(not v[2][j] for v in snapshots.values()),metrics=check))
    report['replay'] = dict(common_complete=summarize([r for r in all_rows if r['all_finished']]),
                            common_live=summarize(all_rows),per_clip=all_rows)
    (OUT/'gait_summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
