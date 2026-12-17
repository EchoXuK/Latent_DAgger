"""Re-evaluate deployed students with the training gate, saving paired clip outcomes."""
import csv
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from blinkmimic import networks
from blinkmimic.box_carry import STAGES, task_motion, task_robot
from blinkmimic.carry_gate import CarryGateProbe
from blinkmimic.dr import XiLayout
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP
from blinkmimic.tri_latent import TriLatentPolicy

OUT = Path(__file__).resolve().parent
RUN = OUT.parent


@torch.inference_mode()
def main():
    cfg = json.loads((RUN / "args.json").read_text())
    assert cfg["seed"] == 0 and cfg["cmd_dim"] == 10 and cfg["gate_chunk_envs"] == 512
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    networks.AMP_DTYPE = torch.bfloat16 if cfg["amp"] == "bf16" else None
    dev = "cuda:0"
    robot = task_robot(cfg["robot"], cfg["task"])
    kin = Kinematics(robot, dev)
    motion = task_motion(cfg["task"], cfg["motion_dir"], robot, kin, dev, with_commands=True, cmd_dim=cfg["cmd_dim"])
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), XiLayout(robot, dev).dim, robot.sensing)
    pi = TriLatentPolicy(cfg["hist"], cfg["tri_variant"], with_commands=True,
                         predict_rel_root=cfg["predict_rel_root"], cmd_dim=cfg["cmd_dim"]).to(dev).eval()
    probe = CarryGateProbe(robot, motion, mdp, dev, cfg["goal_frames"], cfg["hist"], chunk_envs=cfg["gate_chunk_envs"])
    original = CarryGateProbe._run_chunks
    count = len(motion.names)
    assert count == 1036
    lengths = motion.clip_len.tolist()
    with (OUT / "clips.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["clip_id", "name", "stage", "length"])
        writer.writerows(zip(range(count), motion.names, motion.stages, lengths))

    def observe(self, chunks, *args):
        # Reuse every gate chunk unchanged. Read flags before the next reset.
        total = 0
        for clips, ticks in chunks:
            total += original(self, [(clips, ticks)], *args)
            n = len(clips)
            assert self.valid.sum().item() == n and self.env.done_eval[:n].all()
            assert not self.physical.active[:n].any()
            results = torch.stack((~self.env.failed_eval, self.physical.completed,
                                  ~self.physical.failed, self.tracking_failed), dim=1)[:n].tolist()
            for k, (tracking, physical, surviving, fail_frame) in zip(clips.tolist(), results):
                assert outcomes[k] is None
                outcomes[k] = [tracking,physical,surviving,-1 if tracking else fail_frame]
        return total

    try:
        for tag in sys.argv[1:]:
            dest = OUT / (tag + ".json")
            if dest.exists():
                continue
            i = int(tag.split("_")[0])
            ck = torch.load(RUN / f"ckpt_{i:06}.pt", map_location="cpu", weights_only=True, mmap=True)
            assert ck["iteration"] == i and ck["gate"]["stage"] == 3 and ck["gate"]["entered"] == 4600
            pi.load_state_dict(networks.evaluation_weights(ck))
            torch.manual_seed(0)
            outcomes = [None] * count
            print("start", tag, flush=True)
            with patch.object(CarryGateProbe, "_run_chunks", observe):
                stats = probe.run(pi, "student")
            assert all(outcomes)
            for offset, key in enumerate(("success","physical_success","physical_survival")):
                assert sum(r[offset] for r in outcomes) == round(count * stats[key])
            per_stage = {}
            for name in STAGES:
                subset = [r for k, r in enumerate(outcomes) if motion.stages[k] == name]
                per_stage[name] = [len(subset), *[sum(row[j] for row in subset) for j in range(3)]]
            print(tag, stats, per_stage, flush=True)
            result = dict(iteration=i, wall_s=ck["wall_time"], branch="student", weights="deployed",
                          seed=0, gate_chunk_envs=cfg["gate_chunk_envs"], held_commands=False, **stats,
                          per_stage=per_stage, outcome_fields=["tracking", "physical", "survival", "failure_step"],
                          outcomes=outcomes)
            pending = dest.with_suffix(".tmp")
            pending.write_text(json.dumps(result, ensure_ascii=False))
            pending.replace(dest)
    finally:
        probe.close()


if __name__ == "__main__":
    main()
