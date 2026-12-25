"""Measure parity and the gradient omitted by detaching the relative-root prediction."""
import argparse
import json
from pathlib import Path

import torch

from blinkmimic.box_carry import task_robot
from blinkmimic.dr import XiLayout
from blinkmimic.mirror import Mirror
from blinkmimic.tri_latent import student_depth
from deploy.export.export_student_onnx import CHECKPOINT, load


def measure(checkpoint, height):
    wrapper, iteration = load(checkpoint)
    pi = wrapper.policy.requires_grad_(False)
    robot = task_robot("g1", "box_carry", dr_profile="deploy_v1")
    layout = XiLayout(robot, "cpu")
    mirror = Mirror(robot, layout.slices, "cpu", link_bodies=layout.link_bodies)
    h = torch.zeros(1, 10, 93)
    h[..., 63] = -1.
    cmd = h.new_tensor([[0., 0., 0., 1., 0., 0., 0., height, 0., 0.]])
    alpha, image = torch.zeros(1, 1), torch.zeros(1, 1, 18, 32)
    depth = student_depth(pi.encode_depth(image), cmd, alpha)
    assert not depth.any() and torch.equal(h, mirror.carry_body(h))

    def policy(x, detach=False):
        z = pi.encode_cmd(x, depth, cmd)
        body = pi.student_actor_body(x, z, detach_latent=detach)
        return pi.actor_from_student_latent(body, depth, z).clamp(-20, 20)[0]

    def projected(x):
        return .5 * (policy(x) + mirror.joints(policy(mirror.carry_body(x))))

    def jacobian(fn):
        return torch.autograd.functional.jacobian(fn, h).reshape(29, 10, 93)

    def blocks(J):
        result = {}
        out = mirror.joints(J.movedim(0, -1)).movedim(-1, 0)
        for key, a in zip('+-', (1, -1)):
            part = (J + a*out) * .5
            for side, b in zip('+-', (1, -1)):
                result[key+side] = .5 * (part + b * mirror.carry_body(part))
        return result

    torch.testing.assert_close(policy(h), wrapper(h, image, cmd, alpha)[0][0])
    full, proxy, probe = jacobian(policy), jacobian(lambda x: policy(x, True)), jacobian(projected)
    raw, sym = blocks(full), blocks(probe)
    for key, value in sym.items():
        torch.testing.assert_close(value, raw[key] if key[0] == key[1] else torch.zeros_like(value),
                                   atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(projected(h), mirror.joints(projected(h)))
    # Finite differences through the actual wrapper include the forward-only detach branch.
    direction = torch.randn(h.shape, generator=torch.Generator().manual_seed(8500))
    direction /= direction.norm()
    eps = .001
    def infer(x):
        return wrapper(x, image, cmd, alpha)[0][0]
    fd = (infer(h + eps*direction) - infer(h - eps*direction)) / (2*eps)
    prediction = (full * direction).sum((1, 2))
    fd_error = float((fd - prediction).norm() / prediction.norm())
    assert fd_error < .02, fd_error
    return dict(iteration=iteration, height=height, antisym_norm=float((policy(h)-projected(h)).norm()),
                raw={k: float(t.norm()) for k, t in raw.items()}, projected={k: float(t.norm()) for k, t in sym.items()},
                proxy_relative_error=float((full-proxy).norm()/full.norm()), fd_relative_error=fd_error,
                squared_norm_reduction=float(1.-probe.square().sum()/full.square().sum()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt', type=Path, default=CHECKPOINT)
    parser.add_argument('--height', type=float, default=.76)
    args = parser.parse_args()
    print(json.dumps(measure(args.ckpt, args.height), indent=2))
