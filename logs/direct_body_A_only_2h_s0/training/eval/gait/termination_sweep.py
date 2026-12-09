"""Replay termination tests on the observed poses from the A and B video recordings."""
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

OUT = Path(__file__).resolve().parent
EXP = OUT.parents[2]
ROOT = EXP.parents[1]
RECORDS = EXP / "stage_video_work"
MODEL = mujoco.MjModel.from_xml_path(str(ROOT / "data/g1_carry/g1_29dof.xml"))
DATA = mujoco.MjData(MODEL)
KEY = ("torso_link", "left_knee_link", "right_knee_link", "left_ankle_roll_link", "right_ankle_roll_link",
       "left_palm_link", "right_palm_link")
OTHER = ("pelvis", "left_hip_roll_link", "right_hip_roll_link", "left_shoulder_roll_link",
         "right_shoulder_roll_link", "left_elbow_link", "right_elbow_link")
BODY_IDS = [MODEL.body(n).id for n in KEY + OTHER]
ORIGINAL = np.array([.25, .8, .5, .5, .25, .8])
FIELDS = ("height_m", "vertical_axis_difference", "root_m", "key7_m", "box_m", "box_rad",
          "all14_m", "lateral_5frames_m", "roll_5frames_deg", "leg_joint_rms_5frames_deg")


def matrices(quat):
    return Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()


def body_pose(poses):
    position = np.empty((len(poses), len(BODY_IDS), 3))
    roll = np.empty(len(poses))
    for i, pose in enumerate(poses):
        DATA.qpos[:] = pose[:36]
        mujoco.mj_kinematics(MODEL, DATA)
        position[i] = DATA.xpos[BODY_IDS]
        r = DATA.xmat[BODY_IDS[0]]
        roll[i] = np.arctan2(r[7], r[8])
    return position, roll


def sustained(values, frames=5):
    if len(values) < frames:
        return 0.0
    return np.lib.stride_tricks.sliding_window_view(values, frames).min(axis=1).max()


def measure(observed, ref, ref_links, ref_roll, ref_rot, has_box):
    n = len(observed)
    ref, ref_links, ref_roll, ref_rot = ref[:n], ref_links[:n], ref_roll[:n], ref_rot[:n]
    delta = observed[:, :3] - ref[:, :3]
    rot = matrices(observed[:, 3:7])
    link, roll = body_pose(observed)
    # Same alignment as MDP._aligned_body_positions, including its relative-rotation yaw.
    relative = rot @ ref_rot.transpose(0, 2, 1)
    xy = relative[:, :2, 0]
    c, s = (xy / np.sqrt(np.square(xy).sum(axis=1, keepdims=True) + 1e-9)).T
    offsets = ref_links - ref[:, None, :3]
    ref_aligned = np.empty_like(ref_links)
    ref_aligned[:, :, 0] = observed[:, None, 0] + c[:, None] * offsets[:, :, 0] - s[:, None] * offsets[:, :, 1]
    ref_aligned[:, :, 1] = observed[:, None, 1] + s[:, None] * offsets[:, :, 0] + c[:, None] * offsets[:, :, 1]
    ref_aligned[:, :, 2] = ref_links[:, :, 2]
    body_error = np.linalg.norm(link - ref_aligned, axis=2)
    box_pos, box_angle = np.zeros(n), np.zeros(n)
    if has_box:
        box_pos = np.linalg.norm(observed[:, 36:39] - ref[:, 36:39], axis=1)
        a, b = matrices(observed[:, 39:43]), matrices(ref[:, 39:43])
        cos_angle = ((a*b).sum((1, 2)) - 1) / 2
        box_angle = np.arccos(np.clip(cos_angle, -1 + 1e-6, 1 - 1e-6))
    gates = np.column_stack((abs(delta[:, 2]), abs(rot[:, 2, 2] - ref_rot[:, 2, 2]),
                            np.linalg.norm(delta, axis=1), body_error[:, :len(KEY)].max(axis=1), box_pos, box_angle))
    ref_yaw = np.arctan2(ref_rot[:, 1, 0], ref_rot[:, 0, 0])
    lateral = np.abs(delta[:, 1] * np.cos(ref_yaw) - delta[:, 0] * np.sin(ref_yaw))
    roll_err = np.rad2deg(np.abs(np.angle(np.exp(1j * (roll - ref_roll)))))
    leg_rms = np.rad2deg(np.sqrt(np.square(observed[:, 7:19] - ref[:, 7:19]).mean(axis=1)))
    peak = np.r_[gates.max(axis=0), body_error.max(), sustained(lateral), sustained(roll_err), sustained(leg_rms)]
    return peak, np.flatnonzero((gates > ORIGINAL).any(axis=1)) + 1


def main():
    ref = np.load(RECORDS / "final/reference.npy", mmap_mode="r")
    with np.load(RECORDS / "final/clips.npz") as meta:
        names, stages, starts, lengths, scenes = (meta[k] for k in ("names", "stages", "starts", "lengths", "scenes"))
    recordings = []
    result = dict(names=names, stages=stages, fields=FIELDS, original_thresholds=ORIGINAL)
    for policy, folder in (("A", "final"), ("B", "baseline")):
        path = RECORDS / folder
        with np.load(path / "clips.npz") as info:
            assert np.array_equal(info["names"], names) and np.array_equal(info["scenes"], scenes)
        poses = np.load(path / "real.npy", mmap_mode="r")
        steps, failed = np.load(path / "steps.npy"), np.load(path / "failed.npy")
        assert np.all(steps[~failed] == lengths[~failed] - 1)
        result[policy + "_failed"] = failed
        result[policy] = np.zeros((len(names), len(FIELDS)))
        recordings.append((policy, poses, steps, failed))
    for i, start in enumerate(starts):
        length = max(r[2][i] for r in recordings)
        # The official evaluator tests s1 against f+1 after every real action, including the final step.
        reference = ref[start+1:start+length+1]
        ref_links, ref_roll = body_pose(reference)
        ref_rot = matrices(reference[:, 3:7])
        for policy, poses, steps, failed in recordings:
            observed = poses[start+1:start+steps[i]+1]
            peak, hits = measure(observed, reference, ref_links, ref_roll, ref_rot, bool(scenes[i, 0]))
            if bool(len(hits)) != failed[i] or (len(hits) and hits[0] != steps[i]):
                raise ValueError(f"Original termination mismatch: {policy} {names[i]}, first {hits[:1]}, step {steps[i]}, peaks {peak[:6]}")
            result[policy][i] = peak
    np.savez_compressed(OUT / "termination_peaks.npz", **result)
    print(f"Original gate and first failing step verified for {len(names)} clips in each recording.")


if __name__ == "__main__":
    main()
