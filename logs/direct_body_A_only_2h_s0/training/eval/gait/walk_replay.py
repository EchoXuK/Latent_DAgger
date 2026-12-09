"""Replay the 30 locomotion clips for the saved EMA policies, without training."""
from pathlib import Path

import numpy as np
import torch
import blinkmimic.networks as networks
from blinkmimic.box_carry import task_motion, task_robot
from blinkmimic.carry_camera import CarryCamera
from blinkmimic.dr import XiLayout
from blinkmimic.env import TrackingSim, make_sim
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP, flatten_state
from blinkmimic.tri_latent import BODY, TriLatentPolicy, privileged

OUT = Path(__file__).resolve().parent
TRAIN = OUT.parents[1]


@torch.inference_mode()
def main():
    device = 'cuda:0'
    torch.backends.cuda.matmul.allow_tf32 = True
    robot = task_robot('g1', 'box_carry')
    kin = Kinematics(robot, device)
    motion = task_motion('box_carry', None, robot, kin, device)
    clips = torch.tensor([i for i, stage in enumerate(motion.stages) if stage == '04_locomotion'], device=device)
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=device), XiLayout(robot, device).dim, robot.sensing)
    env = TrackingSim(make_sim(robot), len(clips), robot, motion, mdp, device, eval_mode=True)
    camera = CarryCamera(env)
    worlds = torch.arange(len(clips), device=device)
    starts, ends = motion.clip_start[clips], motion.clip_end[clips]
    max_steps = int((ends - starts).max())
    names = np.array(motion.names)[clips.cpu().numpy()]
    for iteration in (3280, 6574, 9855, 12007, 13087):
        ck = torch.load(TRAIN / f'ckpt_{iteration:06}.pt', weights_only=False, map_location='cpu', mmap=True)
        cfg = ck['args']
        networks.AMP_DTYPE = torch.bfloat16 if cfg['amp'] == 'bf16' else None
        policy = TriLatentPolicy(cfg['hist'], cfg['tri_variant']).to(device).eval()
        policy.load_state_dict(ck['pi'])
        torch.manual_seed(0)
        env.done_eval.zero_()
        env.failed_eval.zero_()
        env.reset(worlds, starts.clone())
        current = flatten_state(env.state())
        records = torch.full((len(clips), max_steps + 1, 7 + robot.num_joints), torch.nan, device=device)
        steps = torch.zeros_like(clips)
        history = None
        def capture(frame, flat):
            records[:, frame] = torch.cat((flat[:, :7], flat[:, 13:13 + robot.num_joints]), dim=1)
        capture(0, current)
        for t in range(max_steps):
            alive = ~env.done_eval.clone()
            if not alive.any():
                break
            o = env.observe()
            body = o[:, :BODY]
            history = (body[:, None].expand(-1, cfg['hist'], -1) if history is None
                       else torch.cat((history[:, 1:], body[:, None]), dim=1))
            a = policy(history, camera.images()[0], privileged(o, motion.goal(env.f, cfg['goal_frames']))).clamp(-20, 20)
            out = env.step(a)
            capture(t + 1, out['s1'])
            steps += alive.long()
            env.f = torch.minimum(env.f, ends - 1)
        assert env.done_eval.all()
        records.masked_fill_((torch.arange(max_steps + 1, device=device)[None] > steps[:, None])[:, :, None], torch.nan)
        np.savez_compressed(OUT / f'walk_{iteration:06}.npz', poses=records.cpu().numpy(),
                            steps=steps.cpu().numpy(), failed=env.failed_eval.cpu().numpy(), names=names,
                            minutes=ck['wall_time']/60, joints=robot.joint_names)
        print(iteration, int((~env.failed_eval).sum()), 'complete', flush=True)


if __name__ == '__main__':
    main()
