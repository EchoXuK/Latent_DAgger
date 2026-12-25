import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import onnxruntime as ort

from deploy.config import MODEL, G1_JOINT_NAMES, MOTORS, Q0, SCALE


def rotation(quat):
    r = np.empty(9)
    mj.mju_quat2Mat(r, np.asarray(quat, dtype=float))
    return r.reshape(3, 3)


def proprioception(state, previous):
    r = rotation(state.quat)
    return np.concatenate((state.q-Q0, state.qd, state.gyro, -r[2], previous)).astype(np.float32)


class OnnxRunner:
    def __init__(self, path=MODEL):
        self.actor_sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        if json.loads(meta["joint_names"]) != G1_JOINT_NAMES or any(
                not np.allclose(json.loads(meta[k]), v) for k, v in MOTORS.items()):
            raise ValueError("ONNX motor contract mismatch")
        spec = [(a.name, a.type, a.shape) for a in self.session.get_outputs()]
        if spec != [("actions", "tensor(float)", [1,29]), ("latent_z_b", "tensor(float)", [1,256]),
                    ("raw_finite", "tensor(bool)", [1,1]), ("raw_max_abs", "tensor(float)", [1,1])]:
            raise ValueError("V3 requires four policy outputs with pre-clamp diagnostics")
        self.history = np.empty((1, 10, 93), np.float32)
        self.reset()

    def reset(self, state=None):
        self.pending = None
        self.alpha_d = None
        self.previous = np.zeros(29, np.float32)
        self.history[:] = 0 if state is None else proprioception(state, self.previous)

    def inputs(self, state, depth, cmd):
        frame = proprioception(state, self.previous)
        free = float(cmd[3] > .5)
        history = np.empty_like(self.history)
        if self.alpha_d is None:
            history[:] = frame
            alpha = 1.-free
        else:
            history[:, :-1] = self.history[:, 1:]
            history[:, -1] = frame
            alpha = float(np.clip(self.alpha_d + .1*(1-2*free), 0, 1))
        return dict(body_history=history, depth_image=depth.image,
                    command=np.asarray(cmd, np.float32).reshape(1, 10),
                    alpha_d=np.array([[alpha]], np.float32))

    def evaluate(self, feed):
        return self.session.run(None, feed)

    def candidate(self, state, depth, cmd):
        self.pending = None
        feed = self.inputs(state, depth, cmd)
        actions, z, finite, peak = self.evaluate(feed)
        self.pending = (feed["body_history"], float(feed["alpha_d"].item()), actions[0].copy())
        return Q0+SCALE*actions[0], actions[0], z[0], bool(finite.item()), float(peak.item())

    def commit(self):
        if self.pending is not None:
            history, alpha, self.previous = self.pending
            self.history[:] = history
            self.alpha_d = round(alpha, 6)
            self.pending = None

    def step(self, state, depth, cmd):
        """Local synchronous diagnostic only. Live controllers explicitly acknowledge delivery."""
        result = self.candidate(state, depth, cmd)
        if (not result[3] or not 0 <= result[4] <= 20 or not np.isfinite(result[2]).all()
                or not np.isfinite(result[1]).all() or np.abs(result[1]).max() > 20):
            self.pending = None
            raise ValueError("unsafe raw output")
        self.commit()
        return result[:3]
