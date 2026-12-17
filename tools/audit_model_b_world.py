"""Compare the final world model to MuJoCo on the student's visited carry states."""
import argparse
import csv
from pathlib import Path

import torch

from blinkmimic import networks
from blinkmimic.box_carry import STAGES, task_motion, task_robot
from blinkmimic.carry_gate import CarryGateProbe
from blinkmimic.dr import XiLayout
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP
from blinkmimic.motion import CONTROL_DT
from blinkmimic.rotations import rot_angle_sq, yaw_mat
from blinkmimic.tri_latent import TriLatentPolicy, tri_world_kwargs


def heading_error(rot, target):
    return rot_angle_sq(yaw_mat(rot), yaw_mat(target)).sqrt()


def compare_window(probe, pi, wm, layout, start):
    """One window. All variants share the initial state, image, history and command sequence."""
    m, env, mdp = probe.motion, probe.env, probe.mdp
    f = env.f.clone()
    valid = ~env.done_eval & (probe.ends - f >= 32)
    scene = m.scene(f)
    xi = layout.normalize(env.xi)
    state = env.state()
    results = dict(clip_id=m.clip_id[f], start=torch.full_like(f, start),
                   init_xy=(state[0] - m.root_p[f])[:, :2].norm(dim=-1),
                   init_box=(state[6] - m.box_pos[f]).norm(dim=-1),
                   init_yaw=heading_error(state[1], m.root_R[f]))
    previous = [env.a_prev.clone()] * 2
    predicted = [state, state]
    maxima = {k: torch.zeros_like(f, dtype=torch.float32) for k in ("sim", "replay", "closed")}
    for tick in range(1, 33):
        probe._predict(pi, deploy=True, alignment=False)
        cmd = probe.commands
        if tick == 1:
            history = probe.history.clone()
            depth = pi.encode_depth(probe.camera.eval_depth())
            # REL_ROOT_FRAMES saves estimates of the first two rotation columns.
            z = pi.encode_cmd(history, depth, cmd)
            est = pi.student_relative_root(history, z)[:, -1].reshape(-1, 3, 2)
            # Left-multiply the predicted first column by actual root rotation to
            # recover predicted reference heading. Only used for scoring.
            col = (state[1] @ est)[:, :, 0]
            ref = m.root_R[f, :, 0]
            err = torch.atan2(col[:, 1], col[:, 0]) - torch.atan2(ref[:, 1], ref[:, 0])
            results["hat_heading_abs"] = torch.atan2(err.sin(), err.cos()).abs()
            dot = torch.nn.functional.cosine_similarity(z, pi.encode_priv(
                pi.privileged(env.observe(), m.goal(f, 10))))
            results["latent_cos"] = dot
        # Actual student acts on rendered depth. The second model path acts on predicted depth.
        sim_action = probe.actions.clone()
        closed_action = pi.command_encoded(history, depth, cmd, probe.alpha).clamp(-20, 20)
        if tick == 1:
            assert torch.allclose(sim_action[valid], closed_action[valid], atol=1e-5)
        probe._simulate()
        actual = env.state()
        dest = (f + tick).minimum(probe.ends)
        ref_box = m.box_pos[dest]
        maxima["sim"] = torch.maximum(maxima["sim"], (actual[6] - ref_box).norm(dim=-1))
        for i, (key, act) in enumerate((("replay", sim_action), ("closed", closed_action))):
            prev = predicted[i]
            nxt, logits = wm.step_carry(prev, act, previous[i], xi, scene)
            predicted[i], previous[i] = nxt, act
            if i:
                depth = wm.step_depth(prev, nxt, scene, depth)
                obs = mdp.obs(nxt, act, env.xi, dest)
                history = torch.cat((history[:, 1:], obs[:, None, :pi.body_dim]), 1)
            maxima[key] = torch.maximum(maxima[key], (nxt[6] - ref_box).norm(dim=-1))
            if tick in (8, 32):
                results[f"{key}_root_xy_{tick}"] = (nxt[0] - actual[0])[:, :2].norm(dim=-1)
                results[f"{key}_yaw_{tick}"] = heading_error(nxt[1], actual[1])
                results[f"{key}_box_{tick}"] = (nxt[6] - actual[6]).norm(dim=-1)
                results[f"{key}_ori_{tick}"] = rot_angle_sq(nxt[7], actual[7]).sqrt()
                label = probe.camera.contacts()[:, 2:].float()
                results[f"{key}_wrist_brier_{tick}"] = (logits[:, 2:].sigmoid() - label).square().mean(-1)
    results.update({f"{key}_max_box": val for key, val in maxima.items()})
    results["sim_strict_fail"] = env.failed_eval.long()
    return {key: val[valid] for key, val in results.items()}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ck = torch.load(args.run / "last.pt", map_location="cpu", weights_only=True, mmap=True)
    cfg = ck["args"]
    assert ck["iteration"] == 7704 and cfg["cmd_dim"] == 10 and cfg["horizon"] == 32
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    networks.AMP_DTYPE = torch.bfloat16 if cfg["amp"] == "bf16" else None
    dev = "cuda:0"
    robot = task_robot(cfg["robot"], cfg["task"])
    kin, layout = Kinematics(robot, dev), XiLayout(robot, dev)
    motion = task_motion(cfg["task"], cfg["motion_dir"], robot, kin, dev, with_commands=True, cmd_dim=10)
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), layout.dim, robot.sensing)
    clips = torch.tensor([i for i, s in enumerate(motion.stages) if s == STAGES[1]], device=dev)
    assert (motion.commands.mode_id[motion.clip_stage[motion.clip_id] == 1] == 2).all()
    pi = TriLatentPolicy(cfg["hist"], cfg["tri_variant"], with_commands=True,
                         predict_rel_root=cfg["predict_rel_root"], cmd_dim=10).to(dev).eval()
    pi.load_state_dict(networks.evaluation_weights(ck))
    wm = networks.WorldModel(robot.num_joints, layout.dim, use_prev_action=robot.has_action_delay,
                             hidden=tuple(map(int, cfg["wm_hidden"].split(","))), structured=cfg["wm_structured"],
                             dt=CONTROL_DT, object_state=True,
                             **tri_world_kwargs(cfg["tri_variant"], kin, wm_weights=ck["wm"])).to(dev).eval()
    wm.load_state_dict(ck["wm"])
    probe = CarryGateProbe(robot, motion, mdp, dev, cfg["goal_frames"], cfg["hist"], chunk_envs=len(clips))
    try:
        probe._initialize(pi)
        probe._reset(clips, True)
        windows = [compare_window(probe, pi, wm, layout, t) for t in range(0, 800, 32)]
        data = {k: torch.cat([w[k] for w in windows]).cpu() for k in windows[0]}
        assert all(torch.isfinite(x).all() for x in data.values())
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(data)
            for row in zip(*(x.tolist() for x in data.values())):
                writer.writerow(round(v, 7) for v in row)
        print("eligible windows", len(data["clip_id"]), "strict failures", int(data["sim_strict_fail"].sum()))
    finally:
        probe.close()


if __name__ == "__main__":
    main()
