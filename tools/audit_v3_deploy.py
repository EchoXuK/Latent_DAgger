"""EXP-08. Run fixed 50 Hz input sequences in both simulators against a paired ONNX export.

The temporary sensor fixture only exercises the inference and fail-closed paths.
It is never saved as a deployment calibration.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from deploy.config import MODES, config
from deploy.controller.fsm import Controller
from deploy.controller.onnx_runner import OnnxRunner
from deploy.protocol.transport import decode, encode
from deploy.sim.run_sim_loop import Simulator


def trace(mode, args, directory, variant, wire):
    cfg = config()
    cfg["physics_mode"] = mode
    cfg["planner"].update(perception_onnx=args.perception, calibration=directory/"fixture.json")
    sim = Simulator(cfg)
    ctrl = Controller(OnnxRunner(args.actor), cfg, directory)
    ctrl.enter("POLICY_ACTIVE", 0., sim.observe(True))
    assert ctrl.estimate.session is not None
    rows = []
    rng = np.random.default_rng(12)
    for i in range(50):
        s = sim.observe(True)
        if variant:
            # Poison shadow fields only after the physical observation is fixed.
            fake = rng.uniform(-2, 2, 9) if variant == 2 else np.zeros(9)
            s.geom_xpos, s.geom_xmat = fake[:3], fake
            s.gantry, s.pelvis_z = ("SLACK" if variant == 2 else ""), fake[0]
            s.contacts = s.sim_contacts = fake[:4]
            s.depth.geom_xpos, s.depth.geom_xmat = fake[:3], fake
            s.depth.box_height, s.depth.box_visible, s.depth.table_visible = fake[1], True, True
        if wire:
            s = decode(encode(s))
        keys = {0:["2"], 15:["3"], 20:["4"], 30:["1"], 35:["W"], 42:["X"]}.get(i, [])
        cmd = ctrl.tick(s.time, s, keys, True)
        ctrl.delivered()
        m = ctrl.manager
        assert ctrl.state == "POLICY_ACTIVE" and np.isfinite(cmd.q_des).all(), ctrl.reason
        rows.append((cmd.q_des.tobytes(), ctrl.cmd.tobytes(), ctrl.runner.previous.tobytes(),
                     m.mode, m.status, m.grip, m.lost, m.release, m.lifting, m.held, m.crouching, m.fault))
        for _ in range(sim.decimation):
            sim.step(sim.d.time, cmd)
    assert ctrl.inferences == len(rows)
    return rows, sim.wrist_demand()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actor", type=Path)
    parser.add_argument("perception", type=Path)
    args = parser.parse_args()
    result = {}
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        (directory/"fixture.json").write_text(json.dumps(dict(
            sha256=hashlib.sha256(args.perception.read_bytes()).hexdigest(),
            residual_nm=2., wrist_distance_m=[.1, .55])))
        for mode in MODES:
            for wire in (False, True):
                ref, demand = trace(mode, args, directory, 0, wire)
                diffs = []
                for variant in (1, 2):
                    changed, _ = trace(mode, args, directory, variant, wire)
                    diffs.append(sum(a != b for a, b in zip(ref, changed)))
                assert diffs == [0, 0], diffs
                result[mode+("_wire" if wire else "_inproc")] = dict(frames=len(ref), differences=diffs,
                   valid=sum(row[4] == "VALID" for row in ref), crouching=sum(row[10] for row in ref),
                   wrist_demand=demand)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
