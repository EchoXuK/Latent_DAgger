"""Paired student actions and independent mirrored value targets for Joint16."""
import copy

import torch

from .cmd_gen import mirror_cmd
from .optim import clean_rows
from .tri_latent import student_depth


def equivariant_error(pi, mirror, history, cmd, gate, depth, paired_depth, valid):
    """Use raw inputs, one policy version and the complete deployed relative-root dependence."""
    gate = gate.reshape(-1, 1)
    free = (cmd[:, 3] > .5) & (gate[:, 0] == 0)
    paired = torch.zeros_like(valid)
    if paired_depth is not None:
        paired = paired_depth.isfinite().flatten(1).all(1) & depth.isfinite().flatten(1).all(1)
    mask = valid & (paired | free)
    body = clean_rows(history[..., :93], mask)
    cmd, gate = clean_rows(cmd, mask), clean_rows(gate, mask)
    depth = clean_rows(depth, mask & ~free)
    other = torch.zeros_like(depth) if paired_depth is None else clean_rows(paired_depth, mask & ~free)

    def act(h, c, z):
        gated = student_depth(z, c, gate)
        latent = pi.encode_cmd(h, gated, c)
        actor_body = pi.student_actor_body(h, latent, detach_latent=False)
        return pi.actor_from_student_latent(actor_body, gated, latent).clamp(-20, 20)

    pred = act(body, cmd, depth)
    reflected = act(mirror.carry_body(body), mirror_cmd(cmd), other)
    return (pred - mirror.joints(reflected)).square().mean(-1), mask


def reduce_eq(error, mask, survival):
    weight = torch.where(mask, survival.detach(), 0.)
    return (torch.where(mask, error, 0.) * weight).sum() / weight.sum().clamp_min(1.)


def supervised_eq(pi, mirror, w):
    valid = w["sample_mask"]
    z, other = (pi.encode_depth(clean_rows(w[k], valid)) for k in ("policy_depth", "policy_mirror_depth"))
    error, mask = equivariant_error(pi, mirror, w["body"], w["cmd"], w["depth_gate"], z, other, valid)
    return reduce_eq(error, mask, torch.ones_like(error))


@torch.no_grad()
def mirrored_mdp(mdp, mirror):
    """Read-only reference view. Preserve clip indices, times and exogenous command draws."""
    result = copy.copy(mdp)
    m = mdp.motion
    r = result.motion = copy.copy(m)
    r.scenes = mirror.box_scene(m.scenes)
    r.root_p, r.root_R, r.root_v, r.root_w, r.q, r.qd = mirror.state(
        (m.root_p, m.root_R, m.root_v, m.root_w, m.q, m.qd))
    r.causal_yaw = mirror.M @ m.causal_yaw @ mirror.M
    r.root_v_local, r.root_w_local = m.root_v_local * mirror.polar, -m.root_w_local * mirror.polar
    names = [mdp.kin.body_names[i] for i in mdp.kin.tracked_idx]
    def partner(n):
        return n.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
    order = torch.tensor([names.index(partner(n)) for n in names], device=m.q.device)
    r.body_p = m.body_p.index_select(1, order) * mirror.polar
    r.body_v = m.body_v.index_select(1, order) * mirror.polar
    r.body_w = -m.body_w.index_select(1, order) * mirror.polar
    r.body_R = mirror.M @ m.body_R.index_select(1, order) @ mirror.M
    r.ref_contact, r.ref_foot_offset = m.ref_contact.flip(-1), m.ref_foot_offset.flip(-1)
    r.box_pos = m.box_pos * mirror.polar
    present = m.scenes[m.clip_id, 0].bool()
    r.box_rot = torch.where(present[:, None, None], mirror.M @ m.box_rot @ mirror.N, m.box_rot)
    r.box_lin_vel, r.box_ang_vel = m.box_lin_vel * mirror.polar, -m.box_ang_vel * mirror.polar
    return result


def mirror_start(s, h, mirror, motion, n):
    """Transforms a fixed prefix, including policy-side delays. Never overwrite a replay tensor."""
    a, b = ({k: v[:n] for k, v in data.items()} for data in (s, h))
    for data in (a, b):
        present = motion.scene(data["f"])[..., 0].bool()
        data["s"] = mirror.flat_state(data["s"], present)
        data["a_prev"] = mirror.joints(data["a_prev"])
        data["xi"] = mirror.xi(data["xi"])
        if "relative" in data:
            data["relative"] = data["relative"] * mirror.rotation6
        for key in ("body", "prev_body", "held_body"):
            if key in data:
                data[key] = mirror.carry_body(data[key])
    a["depth"], a["mirror_depth"] = a["mirror_depth"], a["depth"]
    if "policy_depth" in a:
        a["policy_depth"], a["policy_mirror_depth"] = a["policy_mirror_depth"], a["policy_depth"]
    if "depth_ring" in a:
        a["depth_ring"], a["mirror_ring"] = a["mirror_ring"], a["depth_ring"]
        a["held_depth"] = a["policy_depth"]
    if "cmd" in a:
        a["cmd"] = mirror_cmd(a["cmd"])
    for k in ("yaw_u", "stand_xy"):
        if k in a:
            a[k] = a[k] * mirror.polar[:2]
    if "stand_turn" in a:
        a["stand_turn"] = -a["stand_turn"]
        a["swing_history"] = a["swing_history"].flip(-1)
    return a, b


def pair_rollouts(original, reflected):
    """Critic gets B/2 matched pairs. The Actor still optimizes all B natural trajectories."""
    n = reflected[2].shape[0]
    def first(x, y):
        return torch.cat((x[:n], y), 0)
    def sequence(x, y):
        return torch.cat((x[:, :n], y), 1)
    def flat(x, y):
        return sequence(x.unflatten(0, (-1, 2*n)), y.unflatten(0, (-1, n))).flatten(0, 1)
    ops = (first, flat, first, flat, sequence, first, sequence, sequence, sequence, first, sequence, sequence)
    def merge(op, x, y):
        if x is None:
            return None
        if isinstance(x, tuple):
            return tuple(op(a, b) for a, b in zip(x, y, strict=True))
        return op(x, y)
    return tuple(merge(op, x, y) for op, x, y in zip(ops, original, reflected, strict=True))
