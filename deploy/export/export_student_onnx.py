"""Export a trusted P2 training checkpoint and verify the exact saved graph."""
import argparse
import hashlib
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
from blinkmimic.tri_latent import ReconstructionHeads, TriLatentPolicy, student_depth
from deploy.config import ROOT, MODEL, MOTORS, G1_JOINT_NAMES
from deploy.sim.depth_sensor import MOUNT_POS, MOUNT_QUAT, SENSOR_NEAR, SENSOR_FAR

CHECKPOINT = ROOT.parent / "logs/alternating_p2_deploy_v2_r3_s0/ckpt_008500.pt"
INPUTS = ["body_history", "depth_image", "command", "alpha_d"]


class StudentDeployONNXWrapper(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, body_history, depth_image, command, alpha_d):
        p = self.policy
        depth = student_depth(p.encode_depth(depth_image), command, alpha_d)
        z = p.encode_cmd(body_history, depth, command)
        body = p.student_actor_body(body_history, z)
        raw = p.actor_from_student_latent(body, depth, z)
        finite = torch.isfinite(raw).all(-1, keepdim=True) & torch.isfinite(z).all(-1, keepdim=True)
        return raw.clamp(-20., 20.), z, finite, raw.abs().amax(-1, keepdim=True)


def training_contract():
    """Independent metadata reference from the installed training code."""
    from blinkmimic.g1 import g1_constants as g
    names = g.G1_JOINT_NAMES
    efforts, _, arms = np.array([g.motor_of(n) for n in names]).T
    pose = [next((v for k, v in g.DEFAULT_JOINT_POS.items() if re.fullmatch(k, n)), 0.)
            for n in names]
    return names, dict(default_joint_pos=pose, armature=arms, effort_limit=efforts,
                       joint_stiffness=g._kp(arms), joint_damping=g._kd(arms),
                       action_scale=list(map(g.action_scale, names)))


def reference_depth(pixels):
    """PyTorch reference for CPU preprocessing parity tests."""
    a = torch.tensor(pixels, dtype=torch.float32).clamp(0, 2)/2
    return nn.functional.interpolate(a[None, None, 2:-2, 2:-2], (18, 32),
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
    if best and ck.get("args", {}).get("parent_split") and (
            not entry.get("eligible") or entry.get("split_digest") != ck["args"].get("split_digest")
            or ck["args"].get("diagnostic_fork")):
        raise ValueError("best deployment snapshot lacks isolated validation evidence")
    p = TriLatentPolicy(hist=10, variant="direct_body_p2", with_commands=True,
                        predict_rel_root=True, cmd_dim=10)
    p.load_state_dict(entry["weights"] if entry else ck["pi"], strict=True)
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
def verify(wrapper, path, legacy_path=None):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    legacy = (ort.InferenceSession(str(legacy_path), options, providers=["CPUExecutionProvider"])
              if legacy_path is not None else None)
    errors, times = np.zeros(3), []
    for sample in samples():
        ref = wrapper(*map(torch.from_numpy, sample))
        inputs = dict(zip(INPUTS, sample))
        start = time.perf_counter_ns()
        out = session.run(None, inputs)
        times.append((time.perf_counter_ns()-start)*1e-6)
        if len(out) != 4 or out[2].dtype != np.bool_ or not np.array_equal(out[2], ref[2].numpy()):
            raise ValueError("invalid raw_finite")
        if legacy is not None:
            for old, current in zip(legacy.run(None, inputs), out[:2], strict=True):
                np.testing.assert_allclose(current, old, rtol=0, atol=1.e-5)
        floats = (0, 1, 3)
        if not out[2].all() or any(x.dtype != np.float32 or not np.isfinite(x).all()
                                    for x in (*sample, *(out[i] for i in floats))):
            raise ValueError("non-finite or non-FP32 I/O")
        errors = np.maximum(errors, [np.max(np.abs(ref[i].numpy()-out[i])) for i in floats])
    print(f"64 samples max_abs_diff actions={errors[0]:.9g} latent_z_b={errors[1]:.9g} "
          f"raw_max_abs={errors[2]:.9g} legacy_checked={legacy is not None} CPU median={np.median(times):.4f}ms mean={np.mean(times):.4f}ms")
    if errors.max() >= 1e-5:
        raise AssertionError(errors)
    return errors


class PerceptionONNX(nn.Module):
    def __init__(self, policy, weights):
        super().__init__()
        self.policy = policy
        self.head = ReconstructionHeads(10, "direct_body_p2", geometry_dim=14).depth_box_head
        prefix = "depth_box_head."
        self.head.load_state_dict({k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)})

    def forward(self, depth_image):
        return self.head(self.policy.encode_depth(depth_image))


@torch.no_grad()
def export_perception(wrapper, ckpt, path, iteration, actor, best=False):
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    weights = ck["best_deploy_policy"] if best else ck
    model = PerceptionONNX(wrapper.policy, weights["decoders"]).eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, (torch.from_numpy(next(samples())[1]),), str(path), input_names=["depth_image"],
                      output_names=["geometry"], opset_version=18, dynamo=False)
    graph = onnx.load(path)
    onnx.helper.set_model_props(graph, dict(layout="box_logit,xyz,yaw2,half_size[h0,h1,z_up],table_height,"
                                            "table_logit,table_xy,box_confidence_logit",
                                            half_size_vertical_index="2", iteration=str(iteration),
                                            actor_sha256=hashlib.sha256(actor.read_bytes()).hexdigest()))
    onnx.checker.check_model(graph)
    onnx.save(graph, path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    control = ort.InferenceSession(str(actor), options, providers=["CPUExecutionProvider"])
    elapsed, errors = [], []
    for sample in samples():
        image = sample[1]
        ref = model(torch.from_numpy(image)).numpy()
        start = time.perf_counter_ns()
        out, = session.run(["geometry"], {"depth_image": image})
        control.run(None, dict(zip(INPUTS, sample)))
        elapsed.append((time.perf_counter_ns()-start)*1e-6)
        assert out.shape == (1, 14) and out.dtype == np.float32
        errors.append(np.abs(out-ref).max())
    if not np.isfinite(errors).all() or max(errors) >= 1e-5:
        raise ValueError(f"perception parity failed: {max(errors)}")
    print(f"{path} sha256={hashlib.sha256(path.read_bytes()).hexdigest()} 64 samples "
          f"max_abs_diff={max(errors):.9g} combined_p50_ms={np.median(elapsed):.3f} "
          f"combined_p99_ms={np.percentile(elapsed, 99):.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=CHECKPOINT)
    parser.add_argument("--out", type=Path, default=MODEL)
    parser.add_argument("--perception-out", type=Path)
    parser.add_argument("--use-best-deploy", action="store_true")
    parser.add_argument("--compare-legacy", action="store_true", help="offline release parity on the two original outputs")
    args = parser.parse_args()
    from deploy.config import LEGACY_MODEL
    if any(p and p.resolve() == LEGACY_MODEL.resolve() for p in (args.out, args.perception_out)):
        parser.error("protected release model")
    if args.perception_out and args.perception_out.resolve() == args.out.resolve():
        parser.error("export the current paired actor and decoder to two distinct paths")
    wrapper, iteration = load(args.ckpt, args.use_best_deploy)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(wrapper, tuple(map(torch.from_numpy, next(samples()))), str(args.out),
                      input_names=INPUTS, output_names=["actions", "latent_z_b", "raw_finite", "raw_max_abs"],
                      opset_version=18, dynamo=False)
    model = onnx.load(args.out)
    meta = dict(joint_names=G1_JOINT_NAMES, **{k: v.tolist() for k, v in MOTORS.items()},
                control_dt=.02, hist=10, body_dim=93, cmd_dim=10, camera_mount_pos=MOUNT_POS,
                camera_mount_quat=MOUNT_QUAT, camera_fov_xy=[87, 58], sensor_near=SENSOR_NEAR,
                sensor_far=SENSOR_FAR, source_ckpt=str(args.ckpt), iteration=iteration,
                tri_variant="direct_body_p2", predict_rel_root=True, depth_crop_pad=2,
                depth_raw_hw=[27, 48], depth_out_hw=[18, 32], use_best_deploy=args.use_best_deploy)
    onnx.helper.set_model_props(model, {k: v if isinstance(v, str) else json.dumps(v)
                                        for k, v in meta.items()})
    onnx.checker.check_model(model)
    onnx.save(model, args.out)
    print(args.out, iteration)
    verify(wrapper, args.out, LEGACY_MODEL if args.compare_legacy else None)
    if args.perception_out:
        export_perception(wrapper, args.ckpt, args.perception_out, iteration, args.out, args.use_best_deploy)


if __name__ == "__main__":
    main()
