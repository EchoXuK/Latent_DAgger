"""Export a trusted P2 training checkpoint and verify the exact saved graph."""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

# Keep training imports and their optional plotting cache out of the source tree.
sys.dont_write_bytecode = True
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".cache/mpl"))

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from blinkmimic import networks
from blinkmimic.tri_latent import TriLatentPolicy, policy_arch_options, student_depth
from deploy.config import ROOT, MODEL, MOTORS, G1_JOINT_NAMES
from blinkmimic.camera_spec import FOV_XY, MOUNT_POS, MOUNT_QUAT, SENSOR_NEAR, SENSOR_FAR

CHECKPOINT = ROOT.parent / "logs/v4_student_s1/ckpt_009450.pt"
INPUTS = ["body_history", "depth_image", "command", "alpha_d"]


class StudentDeployONNXWrapper(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, body_history, depth_image, command, alpha_d):
        p = self.policy
        z_d = p.encode_depth(depth_image)
        depth = student_depth(z_d, command, alpha_d)
        z = p.encode_cmd(body_history, depth, command)
        body = p.student_actor_body(body_history, z)
        actions = p.actor_from_student_latent(body, depth, z).clamp(-20., 20.)
        if getattr(p, "v4_depth_encoder", False):
            return actions, z, p.predict_roi(z_d, probs=True)
        return actions, z


def training_contract():
    """Independent metadata reference from the installed training code."""
    from blinkmimic.g1 import g1_constants as g
    names = g.G1_JOINT_NAMES
    efforts, _, arms = np.array([g.motor_of(n) for n in names]).T
    pose = [next((v for k, v in g.DEFAULT_JOINT_POS.items() if re.fullmatch(k, n)), 0.)
            for n in names]
    return names, dict(default_joint_pos=pose, armature=arms, effort_limit=efforts,
                       joint_stiffness=[g._drive(n)[3] for n in names], joint_damping=[g._drive(n)[4] for n in names],
                       action_scale=list(map(g.action_scale, names)))


def reference_depth(pixels):
    """PyTorch reference for CPU preprocessing parity tests."""
    a = torch.tensor(pixels, dtype=torch.float32).clamp(0, 2)/2
    return nn.functional.interpolate(a[None, None], (18, 32),
                                     mode="bilinear", align_corners=False).numpy()


def reference_proprioception(qpos, qvel, world_omega, previous, joint_limits):
    """Run the training observation head on an independently measured world velocity."""
    from types import SimpleNamespace
    from blinkmimic.mdp import MDP
    from blinkmimic.rotations import quat_to_mat

    def batch(x):
        return torch.tensor(x, dtype=torch.float32).unsqueeze(0)

    # Root reference and optional box features only affect entries after index 92.
    motion = SimpleNamespace(object_state=False, root_R=torch.eye(3)[None])
    lo, hi = torch.tensor(joint_limits.T, dtype=torch.float32)
    kin = SimpleNamespace(q_lo=lo, q_hi=hi, tracked_idx=[])
    default = torch.tensor(training_contract()[1]["default_joint_pos"], dtype=torch.float32)
    mdp = MDP(kin, motion, default, xi_dim=30)
    state = (batch(qpos[:3]), quat_to_mat(batch(qpos[3:7])), batch(qvel[:3]),
             batch(world_omega), batch(qpos[7:36]), batch(qvel[6:35]))
    obs = mdp.obs(state, batch(previous), torch.zeros(1, 30), torch.zeros(1, dtype=torch.long))
    return obs[0, :93].numpy()


def load(ckpt, best=False):
    names, reference = training_contract()
    if names != G1_JOINT_NAMES or not all(np.allclose(reference[k], v, rtol=1e-9)
                                         for k, v in MOTORS.items()):
        raise ValueError("training and deployment motor contracts differ")
    torch.set_num_threads(1)
    networks.AMP_DTYPE = None
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    entry = ck.get("best_deploy_policy") if best else None
    if best and not entry:
        raise ValueError("checkpoint contains no best_deploy_policy")
    weights = entry["weights"] if entry else ck["pi"]
    arch = policy_arch_options(weights)
    saved = ck.get("args", {})
    for key, enabled in arch.items():
        if key in saved and bool(saved[key]) != enabled:
            raise ValueError(f"checkpoint {key} contradicts its policy weights")
    p = TriLatentPolicy(hist=10, variant="direct_body_p2", with_commands=True,
                        predict_rel_root=True, cmd_dim=10, **arch)
    p.load_state_dict(weights, strict=True)
    iteration = (entry or ck).get("iteration", ck.get("it", ck.get("iter", -1)))
    return StudentDeployONNXWrapper(p.float()).eval(), int(iteration)


def samples():
    rng = np.random.default_rng(8500)
    for i in range(64):
        cmd = np.zeros((1, 10), np.float32)
        cmd[0, 3+i%4] = 1
        cmd[0, :3] = rng.uniform(-.5, .5, 3)
        cmd[0, 7:] = rng.uniform([.42, 0, -.15], [.8, 1.5, .25])
        body = rng.standard_normal((1, 10, 93), dtype=np.float32)
        body[:, :, :29] *= .35
        body[:, :, 61:64] = [0, 0, -1]
        yield (body, rng.random((1, 1, 18, 32), dtype=np.float32), cmd,
               np.array([[i/63]], np.float32))


@torch.no_grad()
def verify(wrapper, path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    names = ["actions", "latent_z_b"] + (["roi"] if wrapper.policy.v4_depth_encoder else [])
    if [output.name for output in session.get_outputs()] != names:
        raise ValueError(f"expected ONNX outputs {names}")
    errors, times = np.zeros(len(names)), []
    for sample in samples():
        ref = wrapper(*map(torch.from_numpy, sample))
        inputs = dict(zip(INPUTS, sample))
        start = time.perf_counter_ns()
        out = session.run(None, inputs)
        times.append((time.perf_counter_ns()-start)*1e-6)
        if len(out) != len(ref) or any(t.shape != x.shape for t, x in zip(ref, out)):
            raise ValueError("ONNX output shape mismatch")
        if any(x.dtype != np.float32 or not np.isfinite(x).all()
               for x in (*sample, *out, *(t.numpy() for t in ref))):
            raise ValueError("non-finite or non-FP32 I/O")
        errors = np.maximum(errors, [np.max(np.abs(t.numpy()-x)) for t, x in zip(ref, out)])
    summary = " ".join(f"{name}={error:.9g}" for name, error in zip(names, errors))
    print(f"64 samples max_abs_diff {summary} "
          f"CPU median={np.median(times):.4f}ms mean={np.mean(times):.4f}ms")
    if errors.max() >= 1e-5:
        raise AssertionError(errors)
    return errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=CHECKPOINT)
    parser.add_argument("--out", type=Path, default=MODEL)
    parser.add_argument("--use-best-deploy", action="store_true")
    args = parser.parse_args()
    wrapper, iteration = load(args.ckpt, args.use_best_deploy)
    has_roi = bool(wrapper.policy.v4_depth_encoder)
    output_names = ["actions", "latent_z_b"] + (["roi"] if has_roi else [])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(wrapper, tuple(map(torch.from_numpy, next(samples()))), str(args.out),
                      input_names=INPUTS, output_names=output_names,
                      opset_version=18, dynamo=False)
    model = onnx.load(args.out)
    meta = dict(joint_names=G1_JOINT_NAMES, **{k: v.tolist() for k, v in MOTORS.items()},
                control_dt=.02, hist=10, body_dim=93, cmd_dim=10, camera_mount_pos=MOUNT_POS,
                camera_mount_quat=MOUNT_QUAT, camera_fov_xy=FOV_XY, sensor_near=SENSOR_NEAR,
                sensor_far=SENSOR_FAR, source_ckpt=str(args.ckpt), iteration=iteration,
                tri_variant="direct_body_p2", predict_rel_root=True, depth_crop_pad=0,
                v4_depth_encoder=has_roi, v4_actor_layernorm=bool(wrapper.policy.v4_actor_layernorm),
                has_roi_head=has_roi,
                depth_raw_hw=[27, 48], depth_out_hw=[18, 32], use_best_deploy=args.use_best_deploy)
    onnx.helper.set_model_props(model, {k: v if isinstance(v, str) else json.dumps(v)
                                        for k, v in meta.items()})
    onnx.checker.check_model(model)
    onnx.save(model, args.out)
    print(args.out, iteration)
    verify(wrapper, args.out)


if __name__ == "__main__":
    main()
