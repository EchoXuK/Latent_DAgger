"""EXP-05 to EXP-07. Replay fixed G1 inputs and rescore already collected paired trajectories."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from blinkmimic import carry_events as events
from blinkmimic.box_carry import OMNICONTACT_JOINTS, task_robot
from blinkmimic.dr import XiLayout
from blinkmimic.kinematics import Kinematics
from blinkmimic.networks import WorldModel, run_mlp
from blinkmimic.rotations import quat_to_mat
from blinkmimic.tri_latent import tri_world_kwargs

MOTIONS = Path("box_carry_three_stage_v2/augmented_zero_stand_v2")
ARCHIVED = Path("logs/alternating_p2_deploy_v2_r3_s0/offline_1062/008500_deploy_cal_g1.json")


def sample(file, robot):
    with np.load(file) as d:
        if "object_pos_w" not in d:
            return None
        joint = d["joint_pos"][0, [OMNICONTACT_JOINTS.index(k) for k in robot.joint_names]]
        return [d["base_pos_w"][0], d["base_quat_w"][0], joint, d["object_pos_w"][0],
                d["object_quat_w"][0], np.r_[1, d["carry_box_selected_size_cm"]/200.,
                                             d["table1_pos_w"][0], d["table2_pos_w"][0]]]


def unpack(rows):
    p, r, q, b, g, scene = [torch.tensor(np.stack(v), dtype=torch.float32) for v in zip(*rows)]
    zeros = torch.zeros_like(p)
    return (p, quat_to_mat(r), zeros, zeros, q, torch.zeros_like(q), b, quat_to_mat(g), zeros, zeros), scene


def geometry(checkpoint):
    robot = task_robot("g1", "box_carry", dr_profile="deploy_v1")
    kin = Kinematics(robot, "cpu")
    layout = XiLayout(robot, "cpu")
    weights = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)["wm"]
    world = WorldModel(29, layout.dim, use_prev_action=True, hidden=(1024,)*3, structured=True, dt=.02,
                       object_state=True, **tri_world_kwargs("direct_body_p2", kin, wm_weights=weights))
    world.load_state_dict(weights)
    world.requires_grad_(False).eval()
    world.selective_wrist_geometry = True
    rows = [sample(f, robot) for f in sorted((MOTIONS/"05_zero_stand/train").glob("*.npz"))]
    state, scene = unpack([r for r in rows if r is not None])
    assert len(scene) == 16
    a = (state[4]-torch.tensor(robot.default_joint_pos_list()))/torch.tensor(robot.action_scale_list())
    xi = torch.zeros(len(a), layout.dim)

    def hidden(s):
        return run_mlp(world.net, world._features(s, a, a, xi, scene))

    def both(logits):
        return world.contact_probabilities(logits)[1][:, 3]

    h = hidden(state)
    modes = run_mlp(world.dynamics_head, h).unflatten(-1, (16, 82))
    inc = modes.mean(1) if not hasattr(world, "prior_head") else (
        modes*world.prior_head(h).softmax(-1)[..., None]).sum(1)

    def frozen(model, z, dtype):
        s = [x.to(dtype) for x in state]
        sc = scene.to(dtype)
        action = a.to(dtype)
        s[6] = s[6].clone()
        s[6][:, 2] += z
        geom = model.wrist_geometry(model._next_state(s, inc.to(dtype), sc), sc, detach_state=False)
        feat = model._features(s, action, action, xi.to(dtype), sc)
        h = run_mlp(model.net, feat)
        return model.contact_probabilities(run_mlp(model.wrist_head, torch.cat((h, geom), -1)))[1][:, 3]

    # The finite difference holds the predicted increment fixed, as prescribed by Eq. 8.
    eps = .0001
    # Avoid cancellation when the probability change is only a few float32 ULPs.
    # Keep the original float32 diagnostic, the same epsilon and the same production adjoint.
    import copy
    oracle = copy.deepcopy(world).double()
    for key, value in vars(oracle.wrist_kin).items():
        if torch.is_tensor(value) and value.is_floating_point():
            setattr(oracle.wrist_kin, key, value.double())
    target = (frozen(oracle, eps, torch.double)-frozen(oracle, -eps, torch.double))/(2*eps)
    fp32 = (frozen(world, eps, torch.float)-frozen(world, -eps, torch.float))/(2*eps)
    result = {}
    for eta in (0., .1, .25, 1.):
        world.wrist_geom_eta.fill_(eta)
        s = list(state)
        s[6] = s[6].clone().requires_grad_(True)
        _, logits = world.step_carry(s, a, a, xi, scene)
        grad = torch.autograd.grad(both(logits).sum(), s[6])[0][:, 2]
        error = (grad-target).norm()/target.norm()
        states, losses, joint = [], [], []
        s = tuple(x.detach().clone().requires_grad_() for x in state)
        for _ in range(32):
            states.extend(s)
            s, logits = world.step_carry(s, a, a, xi, scene)
            wrist = world.contact_probabilities(logits)[1]
            joint.append(wrist.detach())
            losses.append(.9*(1-wrist[:, 3]) + .5*wrist[:, 0])
        gradients = torch.autograd.grad(torch.stack(losses).sum()*.02, states)
        scaled = [sum(g.flatten(1).square().sum(1)*scale**2 for g, scale in zip(gradients[i:i+10],
                  (.01, .1, .1, 1., .1, 1., .01, .1, .1, 1.))).sqrt() for i in range(0, len(gradients), 10)]
        joint = torch.stack(joint)
        p99 = torch.stack(scaled).quantile(.99)
        if not result:
            reference = joint
            baseline = p99
        torch.testing.assert_close(joint, reference, rtol=0., atol=0.)
        lost = joint.argmax(-1) == 0
        result[str(eta)] = dict(relative_error=error.item(),
                                fp32_relative_error=float((grad-fp32).norm()/fp32.norm()), p99=p99.item(), ratio=(p99/baseline).item(),
                                lost3=int(lost.unfold(0, 3, 1).all(-1).any(0).sum()))
    assert result["1.0"]["relative_error"] < .02, result["1.0"]
    return result


def archived_f2(d):
    rows = json.loads(ARCHIVED.read_text())["stage0_event_taxonomy"]["per_clip"]
    names = [r["clip"] for r in rows if r["category"].startswith("F2") and r["t_carry_mode"] > 0
             and abs(r["t_carry_mode"]-r["t_first_phys_fail"]) <= 2]
    assert len(names) == 17
    robot = task_robot("g1", "box_carry", dr_profile="deploy_v1")
    paths = {f.stem: f for f in (MOTIONS/"01_approach_lift").rglob("*.npz")}
    state, scene = unpack([sample(paths[Path(k).name], robot) for k in names])
    support = events.bottom(state, scene)
    stage = torch.zeros(len(scene), dtype=torch.long)
    off = stage.bool()
    ev = events.initial(stage, scene, support, off)
    # Counterfactual perturbation, not a reconstruction of missing historical frames.
    state[6][:, 2] -= .051
    fall = events.advance(ev, state, scene, stage, off, ~off)
    torch.testing.assert_close(fall.prelift_drop_failed, support > .05)
    idx = d["eval_disturbance_audit"]["clips"]
    pw = d["unified_tasks"]["per_world"]
    return [dict(clip=k, support0=float(support[i]), injected=bool(fall.prelift_drop_failed[i]),
                 **{f: pw[f][idx.index(k)] for f in ("t_grip", "t_lift", "t_carry", "t_prelift_drop", "hard_failure")})
            for i, k in enumerate(names)]


def library(root):
    result = {}
    reference = None
    robot = task_robot("g1", "box_carry", dr_profile="deploy_v1")
    paths = {f.stem: f for f in (MOTIONS/"01_approach_lift").rglob("*.npz")}
    for p in sorted(root.glob("*.json")):
        d = json.loads(p.read_text())
        names = d["eval_disturbance_audit"]["clips"]
        assert d["n_rollouts"] == len(names) == len(set(names)) == 1062
        assert d["nonfinite_failed"] == d["evaluation_seed"] == 0
        if reference is None:
            reference = names
            pick = [i for i,k in enumerate(names) if k.startswith("01_")]
            state, scene = unpack([sample(paths[Path(names[i]).name], robot) for i in pick])
            floor = [i for i, h in zip(pick, events.bottom(state, scene)) if h <= .05]
        assert reference == names and len(pick) == 156 and len(floor) > 0
        u = d["unified_tasks"]
        pw, groups = u["per_world"], u["per_stage"]
        assert u["complete"] and len(pw["P"]) == len(names)
        assert all(not x or y for x, y in zip(pw["prelift_drop_failed"], pw["hard_failure"]))
        assert all(not x or (y and z <= .04+1e-7 and r <= 2) for x, y, z, r in
                   zip(pw["C_S2"], pw["P"], pw["max_cmd_comp_drop_m"], pw["max_dual_streak"]))
        old = d["legacy_unified_tasks"]["per_world"]
        ids = [i for i, k in enumerate(names) if k.startswith("02_")]
        def total(field):
            return sum(pw[field][i] for i in ids)
        result[p.stem] = dict(floor_n=len(floor), floor_survived=sum(not pw["hard_failure"][i] for i in floor),
            old_floor_survived=sum(not old["hard_failure"][i] for i in floor),
            contact=d["safety_audit"]["carry_continuous_contact_rate"], physical=d["physical_success_count"], safety=d["safety_survival"],
            old_P=sum(old["P"]), new_P=sum(pw["P"]), Y=sum(pw["Y"]), strict02=sum(pw["C_S2"]),
            detach_per_1000=1000*total("dual_detach_events")/total("post_acquire_steps"),
            losses=sum(pw["loss_failed"]), prelift=sum(pw["prelift_drop_failed"]),
            lifted=groups["01_approach_lift"]["true_lifted"], loaded=groups["loaded05"]["P"],
            per_stage={k:[v["P"], v["n"]] for k,v in groups.items()})
        if p.stem == "student_deploy_cal_g1":
            paired = archived_f2(d)
    assert len(result) == 6
    return dict(profiles=result, archived_F2=paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--library", type=Path)
    args = parser.parse_args()
    stats = library(args.library) if args.library else {}
    if args.teacher:
        stats["geometry"] = geometry(args.teacher)
    print(json.dumps(stats, indent=2, allow_nan=False))
