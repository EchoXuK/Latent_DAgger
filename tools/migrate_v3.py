"""Explicit, non-destructive Joint16 V2/P12 to P34 checkpoint upgrade."""
import argparse
from pathlib import Path

import torch

from blinkmimic.deploy_gate import file_sha256, wm_tensor_sha256


def expand(x):
    if x.shape[0] != 10:
        raise ValueError("expected a legacy 10-row depth projection")
    # V2 OmniContact used local Y up. V3 puts vertical extent last, including Adam moments.
    return torch.cat((x[:7], x[8:9], x[7:8], x[9:], x.new_zeros((4, *x.shape[1:]))))


def prior(w):
    if w["dynamics_head.weight"].shape[0] != 16 * 82 or "prior_head.weight" in w:
        raise ValueError("expected original Joint16 architecture")
    matrix = w["dynamics_head.weight"]
    w["prior_head.weight"] = matrix.new_zeros((16, matrix.shape[1]))
    w["prior_head.bias"] = matrix.new_zeros(16)


def upgrade(ck):
    a = ck["args"]
    if not a.get("wm_joint_contact_modes") or a.get("wm_aux_event_weight") or a.get("wm_joint_prior_head"):
        raise ValueError("expected a Joint16 release without prior or event head")
    d = ck["decoders"]
    for suffix in ("weight", "bias"):
        key = "depth_box_head.2." + suffix
        d[key] = expand(d[key])
    weight = d["depth_box_head.2.weight"]
    generator = torch.Generator(device=weight.device).manual_seed(0)
    weight[10:14].normal_(std=.05 / weight.shape[1]**.5, generator=generator)
    d["depth_box_head.2.bias"][[10, 13]] = -1.5
    a.update(v3_carry=True, eta_smoke=False, pd_leak_slope=.05, wrist_geom_eta=None,
             wm_joint_prior_head=True, wm_prior_loss_weight=.30, wm_mode_supervision_weight=.1,
             wm_aux_event_weight=.1, wm_aux_event_detach=False, actor_wrist_geom_grad=True,
             teacher_pd_agg="mean",
             paired_critic=True, exact_soles=True, local_velocity=True, anisotropic_feet=True,
             foot_xy_std=.09, foot_z_std=.045)
    student = a.get("student_mode") == "alternating"
    if student:
        a.update(branch_a_pd_agg="mean", student_wrist_pd_agg="mean", student_local_term_stages="01,02,04", adaptive_stand_height=True, eq_weight=.1,
                 zero_cmd_stab_weight=0., zero_cmd_cont_stab_weight=.25, sole_stability=True,
                 acceleration_weight=1., position_weight=.25, swing_weight=.2)
    if "wm" not in ck:
        ck["inference_only"] = True
        return
    prior(ck["wm"])
    ck["wm_arch_version"] = 2
    width = ck["wm"]["prior_head.weight"].shape[1]
    d["contact_event_head.weight"] = torch.zeros(3, width)
    d["contact_event_head.bias"] = torch.zeros(3)
    if "teacher_wm_ref" in ck:
        r = ck["teacher_wm_ref"]
        if wm_tensor_sha256(r["wm"]) != r["wm_tensor_sha256"]:
            raise ValueError("invalid embedded teacher digest")
        r["source_wm_tensor_sha256"] = r["wm_tensor_sha256"]
        prior(r["wm"])
        r.update(wm_arch_version=2, wm_tensor_sha256=wm_tensor_sha256(r["wm"]))
    if "opt_wm" not in ck:
        return
    # Module traversal is WM, encoders, then decoders for the independent teacher.
    # Only the hidden WM matrices belong to Muon and neither changes shape.
    opt = ck["opt_wm"]
    adam = opt.get("adam", opt)
    groups = adam["param_groups"]
    ids = groups[0]["params"]
    width = 28 if "muon" in opt else 30
    if len(ids) != width + (0 if student else 18):
        raise ValueError("unknown optimizer layout, refusing positional migration")
    if not student:
        for i, shape in zip(ids[-2:], ((10, 128), (10,))):
            for key, x in adam["state"].get(i, {}).items():
                if torch.is_tensor(x) and x.ndim:
                    if tuple(x.shape) != shape:
                        raise ValueError("unexpected depth moment")
                    adam["state"][i][key] = expand(x)
    n = 1 + max(i for group in groups for i in group["params"])
    # New prior and event moments are lazily initialized on the first update.
    groups[0]["params"] = [n, n+1, *ids[:width], n+2, n+3, *ids[width:]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    ck = torch.load(args.source, map_location="cpu", weights_only=True)
    ck["migration_source_sha256"] = file_sha256(args.source)
    upgrade(ck)
    with args.out.open("xb") as stream:
        torch.save(ck, stream)
    print(args.out, "inference_only" if ck.get("inference_only") else "full", file_sha256(args.out))
