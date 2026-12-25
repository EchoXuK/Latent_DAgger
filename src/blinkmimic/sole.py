"""Geometry shared by calibrated reference labels, differentiable rewards and diagnostics."""
import math

import torch

from .rotations import mv3


def sphere_gaps(p, R, centers, radii):
    # World ground is z=0. The MJCF centers are in the ankle-roll frame.
    offsets = mv3(R.unsqueeze(-3), centers)
    return p[..., 2:3] + offsets[..., 2] - radii, offsets


def straight_through_min(gaps, tau=.003):
    # Detach the hard minimum too. Otherwise the derivative of a common lift is 2.
    hard = gaps.amin(-1)
    soft = -tau * torch.logsumexp(-gaps / tau, -1) + tau * math.log(4.)
    return hard.detach() + (soft - soft.detach())


def sole_motion(p, R, v, w, spheres, *, smooth=False):
    centers, radii = spheres
    gaps, offsets = sphere_gaps(p, R, centers, radii)
    gap = straight_through_min(gaps) if smooth else gaps.amin(-1)
    # The lowest surface point lies vertically under the center, even on a tilted foot.
    arm = torch.cat((offsets[..., :2], (offsets[..., 2] - radii).unsqueeze(-1)), -1)
    velocity = v.unsqueeze(-2) + torch.linalg.cross(w.unsqueeze(-2).expand_as(arm), arm)
    # Average squared speeds, not vectors: ties must neither cancel nor pick a side.
    lowest = (gaps == gaps.amin(-1, keepdim=True)).to(v.dtype)
    speed_sq = (velocity.square() * lowest.unsqueeze(-1)).sum(-2) / lowest.sum(-1, keepdim=True).clamp_min(1)
    return gap, speed_sq


def velocity_errors(dR, ref_v, ref_w, ref_root_v, v, w, root_v):
    R = dR.unsqueeze(-3)
    lv = mv3(R, ref_v - ref_root_v.unsqueeze(-2)) - (v - root_v.unsqueeze(-2))
    av = mv3(R, ref_w) - w
    return lv.square().sum(-1).mean(-1), av.square().sum(-1).mean(-1)
