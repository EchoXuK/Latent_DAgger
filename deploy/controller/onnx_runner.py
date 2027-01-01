import json

import mujoco as mj
import numpy as np
import onnxruntime as ort

from deploy.config import MODEL, G1_JOINT_NAMES, MOTORS, Q0, SCALE

ARMS = slice(G1_JOINT_NAMES.index("left_shoulder_pitch_joint"), None)


def rotation(quat):
    r = np.empty(9)
    mj.mju_quat2Mat(r, np.asarray(quat, dtype=float))
    return r.reshape(3, 3)


def proprioception(state, previous):
    r = rotation(state.quat)
    return np.concatenate((state.q-Q0, state.qd, state.gyro, -r[2], previous)).astype(np.float32)


class OnnxRunner:
    def __init__(self, path=MODEL):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.output_names = [output.name for output in self.session.get_outputs()]
        self.has_roi = "roi" in self.output_names
        meta = self.session.get_modelmeta().custom_metadata_map
        if json.loads(meta["joint_names"]) != G1_JOINT_NAMES or any(
                not np.allclose(json.loads(meta[k]), v) for k, v in MOTORS.items()):
            raise ValueError("ONNX motor contract mismatch")
        self.history = np.empty((1, 10, 93), np.float32)
        self.reset()

    def reset(self, state=None):
        self.last_roi = None
        self.alpha_d = None
        self.previous = np.zeros(29, np.float32)
        self.history[:] = 0 if state is None else proprioception(state, self.previous)

    def inputs(self, state, depth, cmd):
        frame = proprioception(state, self.previous)
        free = float(cmd[3] > .5)
        if self.alpha_d is None:
            self.history[:] = frame
            self.alpha_d = 1. - free
        else:
            self.history[:, :-1] = self.history[:, 1:]
            self.history[:, -1] = frame
            self.alpha_d = float(np.clip(self.alpha_d + .1 * (1 - 2 * free), 0, 1))
        return dict(body_history=self.history, depth_image=depth.image,
                    command=np.asarray(cmd, np.float32).reshape(1, 10),
                    alpha_d=np.array([[self.alpha_d]], np.float32))

    def step(self, state, depth, cmd, *, arm_return=0.):
        inputs = self.inputs(state, depth, cmd)
        if self.has_roi:
            actions, z, roi = self.session.run(["actions", "latent_z_b", "roi"], inputs)
            self.last_roi = roi[0].astype(np.float32, copy=True)
        else:
            actions, z = self.session.run(["actions", "latent_z_b"], inputs)
            self.last_roi = None
        self.previous = actions[0]
        if arm_return:
            # Actions are offsets from Q0. Keep balance and gait under policy
            # control, and feed the applied arm offsets into the next frame.
            self.previous = self.previous.copy()
            self.previous[ARMS] *= 1.-arm_return
        # The safety supervisor must always see the unmodified network output.
        return Q0+SCALE*self.previous, actions[0], z[0]
