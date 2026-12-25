"""Plan0 command checks, with optional verification of the full expert corpus."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from blinkmimic.cmd_gen import CommandFSM, CommandLib, CommandMode as Mode, CommandState, mirror_cmd, reference_modes
from blinkmimic.tri_latent import init_depth_gate, step_depth_gate, student_depth


def synthetic_commands(rotation, velocity, mode_ids):
    device = rotation.device
    lengths = torch.tensor([100, 3], device=device)
    motion = SimpleNamespace(
        root_R=rotation, root_v=torch.cat((velocity[:, :2], torch.zeros_like(velocity[:, :1])), dim=-1),
        root_w=torch.cat((2.0 * torch.ones_like(velocity[:, :2]), velocity[:, 2:]), dim=-1),
        clip_len=lengths, clip_start=torch.tensor([0, 100], device=device), clip_end=lengths.cumsum(0) - 1,
        clip_id=torch.repeat_interleave(torch.arange(2, device=device), lengths, output_size=103), num_frames=103,
    )
    return CommandLib(motion, mode_ids)


def check_velocity(device):
    frame = torch.arange(100, device=device)
    moving = torch.stack((0.2 + frame / 100, -0.2 + frame / 500, 0.2 + frame / 200), dim=-1)
    rest = torch.tensor([[0.04, 0, 0.07], [0.02, -0.03, -0.07], [0.02, 0.02, 0.07]], device=device)
    velocity = torch.cat((moving, rest))
    rotation = torch.eye(3, device=device).repeat(103, 1, 1)
    # The first frame has both yaw and roll. The rest have identity rotations.
    rotation[0] = torch.tensor([[0, 0, 1], [1, 0, 0], [0, 1, 0]], device=device)
    modes = torch.zeros(103, dtype=torch.uint8, device=device)
    modes[:20], modes[20:100] = Mode.APPROACH_LIFT, Mode.CARRY_MOVE
    commands = synthetic_commands(rotation, velocity, modes)
    f = torch.tensor([0, 2, 99, 100, 102], device=device)
    window = torch.tensor([25, 40, 40, 40, 25], device=device)
    first_local = moving[0, [1, 0, 2]] * moving.new_tensor([1, -1, 1])
    first_mean = (first_local + moving[1:25].sum(dim=0)) / 25
    expected = torch.stack((first_mean, moving[2:42].mean(0), moving[-1], rest.mean(0), rest[-1]))
    torch.testing.assert_close(commands.lookahead_velocity(f, window), expected, atol=1e-5, rtol=1e-5)

    f = torch.tensor([0, 19, 20, 40, 41, 100, 102], device=device)
    clean = commands.sample_cmd(f, train=False)
    state = commands.new_state(len(f))
    torch.testing.assert_close(commands.sample_cmd(f, state, train=False), clean, atol=0, rtol=0)
    assert state.last_frame.eq(-1).all()
    assert clean.dtype == torch.float32 and clean.shape == (len(f), 7)
    assert clean[-2:, :3].eq(0).all()
    hold = commands.sample_cmd(f, train=False, eval_hold=True)
    anchor = clean[torch.tensor([0, 0, 2, 2, 2, 5, 5], device=device), :3]
    torch.testing.assert_close(hold[:, :3], anchor, atol=0, rtol=0)
    torch.testing.assert_close(hold[:, 3:], clean[:, 3:], atol=0, rtol=0)
    assert hold[:, 3:].argmax(-1).tolist() == [1, 1, 2, 2, 2, 0, 0]

    signs = velocity.new_tensor([1, -1, 1])
    mirrored_rotation = signs[:, None] * rotation * signs
    reflected = synthetic_commands(mirrored_rotation, velocity * velocity.new_tensor([1, -1, -1]), modes)
    torch.testing.assert_close(mirror_cmd(clean), reflected.sample_cmd(f, train=False), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mirror_cmd(mirror_cmd(clean)), clean, atol=0, rtol=0)
    angle = torch.arange(103, device=device) * 0.05
    c, s = angle.cos(), angle.sin()
    z, one = torch.zeros_like(c), torch.ones_like(c)
    turning = torch.stack((c, -s, z, s, c, z, z, z, one), -1).reshape(-1, 3, 3)
    forward = torch.stack((2 * c, 2 * s, 2.5 * one), -1)
    turn_commands = synthetic_commands(turning, forward, modes)
    velocity = turn_commands.lookahead_velocity(f, 40)
    torch.testing.assert_close(velocity, velocity.new_tensor([2., 0., 2.5]).expand_as(velocity), atol=1e-5, rtol=1e-5)
    print("OK: continuous-turn body velocity, clip boundaries, deterministic holds, deadzone and mirror equivariance")
    return commands


def check_augmentation(commands):
    device = commands.device
    f = torch.full((4096,), 3, device=device, dtype=torch.long)
    state = commands.new_state(len(f))
    sampled = commands.sample_cmd(f, state)
    assert state.window.min() == 25 and state.window.max() == 40
    assert 0.55 < state.use_hold.float().mean() < 0.65
    assert 0.16 < state.use_quantization.float().mean() < 0.24
    hold_left = state.hold_left[state.use_hold]
    assert hold_left.min() >= 14 and hold_left.max() <= 34
    assert state.hold_left[~state.use_hold].eq(0).all()
    carry_state = commands.new_state(len(f))
    commands.sample_cmd(torch.full_like(f, 30), carry_state)
    carry_hold = carry_state.hold_left[carry_state.use_hold]
    assert carry_hold.min() >= 14 and 40 < carry_hold.max() <= 74
    grid = sampled.new_tensor([0.10, 0.10, 0.15])
    grid_units = sampled[state.use_quantization, :3] / grid
    torch.testing.assert_close(grid_units, grid_units.round())
    base = commands.lookahead_velocity(f, state.window)
    for use_hold in (False, True):
        plain = (state.use_hold == use_hold) & ~state.use_quantization
        noise = (sampled[:, :3] - base)[plain]
        torch.testing.assert_close(noise.std(dim=0), noise.new_tensor([0.03, 0.03, 0.05]), atol=0.006, rtol=0)
    torch.testing.assert_close(commands.sample_cmd(f + 1, state)[state.use_hold, :3], sampled[state.use_hold, :3],
                               atol=0, rtol=0)
    rest = commands.sample_cmd(f.fill_(100), state)
    assert state.use_hold.any() and rest[:, :3].eq(0).all()

    state = commands.new_state(1)
    state.last_frame.fill_(18)
    state.use_hold.fill_(True)
    state.window.fill_(34)
    state.hold_left.fill_(12)
    state.held_velocity.fill_(19.0)
    before = commands.sample_cmd(f[:1].fill_(19), state)
    assert before[0, :3].eq(19.0).all()
    first = commands.sample_cmd(f[:1].fill_(20), state)
    assert first[0, :3].ne(19.0).all() and state.use_hold.item() and state.window.item() == 34
    assert not state.use_quantization.item()
    assert first[0, 3 + Mode.CARRY_MOVE] == 1
    duration = int(state.hold_left[0]) + 1
    assert 15 <= duration <= 75
    for frame in range(21, 20 + duration):
        held = commands.sample_cmd(f[:1].fill_(frame), state)
        torch.testing.assert_close(held[:, :3], first[:, :3], atol=0, rtol=0)
        assert int(held[0, 3:].argmax()) == Mode.CARRY_MOVE
    assert state.hold_left.item() == 0
    renewed = commands.sample_cmd(f[:1].fill_(20 + duration), state)
    assert state.hold_left.item() >= 14
    assert not torch.equal(renewed[:, :3], first[:, :3])

    def tensor(values):
        return torch.tensor(values, device=device)

    state = commands.new_state(5)
    state.last_frame.copy_(tensor([10, 12, 99, 8, 102]))
    state.use_hold.fill_(True)
    state.hold_left.fill_(12)
    state.held_velocity.fill_(19.0)
    f = tensor([11, 13, 100, 5, 102])
    sampled = commands.sample_cmd(f, state, reset_mask=tensor([False, True, False, False, False]))
    assert sampled[[0, 4], :3].eq(19.0).all() and state.hold_left[[0, 4]].eq(11).all()
    assert sampled[[1, 2, 3], :3].ne(19.0).all()
    assert sampled[2, :3].eq(0).all() and torch.equal(state.last_frame, f)
    print("OK: both noise branches, independent resets, quantization and immediate mode-change refresh")


def check_label_boundaries():
    data = {"source_frame_index": np.array([100.4, 102.2, 104.0, 105.8])}
    row = dict(stage="01_approach_lift", clip_npz="fixture.npz", start_frame="100", stable_window_start="104.1")
    assert reference_modes(row, data, 4).tolist() == [1, 1, 1, 2]
    row.update(stage="03_lower_place", recovery_complete="True", recovery_stable_window_start="105.8",
               recovery_stable_window_start_exact="103")
    assert reference_modes(row, data, 4).tolist() == [3, 3, 0, 0]
    for key in ("source_frame_index", "recovery_stable_window_start_exact"):
        invalid_data = {} if key == "source_frame_index" else data
        invalid_row = dict(row, recovery_stable_window_start_exact="106") if invalid_data else row
        try:
            reference_modes(invalid_row, invalid_data, 4)
        except ValueError as exc:
            assert key in str(exc) and row["clip_npz"] in str(exc)
        else:
            raise AssertionError(f"Invalid {key} must identify the affected clip")
    assert reference_modes(dict(row, recovery_complete="False"), {}, 4).tolist() == [3] * 4
    assert reference_modes(dict(row, stage="02_carry_move"), {}, 4).tolist() == [2] * 4
    zero = dict(stage="05_zero_stand")
    for flag, has_object, expected in (("yes", False, Mode.CARRY_MOVE), ("1", False, Mode.CARRY_MOVE),
                                       ("False", True, Mode.FREE_MOVE), ("", True, Mode.CARRY_MOVE),
                                       (None, False, Mode.FREE_MOVE)):
        data = {"object_pos_w": np.zeros((4, 3))} if has_object else {}
        record = zero if flag is None else dict(zero, has_box=flag)
        assert (reference_modes(record, data, 4) == expected).all()
    print("OK: zero-stand free/carry labels and manifest priority")
    print("OK: source-frame mapping, precise recovery boundary and incomplete recovery")


def check_stage_depth_commands(device):
    transition = 44
    placed = reference_modes(
        dict(stage="03_lower_place", clip_npz="place.npz", recovery_complete="True",
             recovery_stable_window_start=str(transition)),
        {"source_frame_index": np.arange(100)}, 100,
    )
    rotation = torch.eye(3, device=device).expand(103, 3, 3)
    velocity = torch.zeros(103, 3, device=device)
    velocity[:100, 0] = torch.linspace(0.3, 1.0, 100, device=device)
    depth = torch.tensor([[1.0, -2.0], [-3.0, 4.0]], device=device)
    place_frames = torch.arange(transition - 1, transition + 11, device=device)
    no_box_frames = (100 + torch.arange(len(place_frames), device=device)).clamp_max(102)
    frames = torch.stack((place_frames, no_box_frames), -1)

    for stage in ("04_locomotion", "05_stand_up"):
        no_box = reference_modes(dict(stage=stage, clip_npz="no_box.npz"), {}, 3)
        modes = torch.as_tensor(np.concatenate((placed, no_box)), device=device)
        commands = synthetic_commands(rotation, velocity, modes)
        cmd = commands.sample_cmd(frames.flatten(), train=False, eval_hold=True).reshape(len(frames), 2, 7)
        assert cmd[0, 0, 3 + Mode.LOWER_PLACE] == 1
        assert cmd[1:, 0, 3 + Mode.FREE_MOVE].eq(1).all()
        assert cmd[:, 1, 3 + Mode.FREE_MOVE].eq(1).all()
        hard_depth = student_depth(depth, cmd)
        torch.testing.assert_close(hard_depth[0, 0], depth[0], atol=0, rtol=0)
        assert hard_depth[:, 1].eq(0).all() and hard_depth[1:, 0].eq(0).all()

        alpha = init_depth_gate(cmd[0])
        torch.testing.assert_close(alpha, depth.new_tensor([[1.0], [0.0]]), atol=0, rtol=0)
        for tick, current in enumerate(cmd[1:], 1):
            alpha = step_depth_gate(alpha, current)
            expected = depth.new_tensor([[max(0.0, 1.0 - tick / 10)], [0.0]])
            torch.testing.assert_close(alpha, expected, atol=2e-7, rtol=0)
            soft_depth = student_depth(depth, current, alpha)
            torch.testing.assert_close(soft_depth, depth * expected, atol=4e-7, rtol=0)
            assert soft_depth[1].eq(0).all()
            if tick >= 10:
                assert alpha.eq(0).all() and soft_depth.eq(0).all()

        state = commands.new_state(1)
        state.last_frame.fill_(transition - 1)
        state.use_hold.fill_(True)
        state.hold_left.fill_(12)
        state.held_velocity.fill_(19.0)
        switched = commands.sample_cmd(frames[1, :1], state)
        assert switched[0, 3 + Mode.FREE_MOVE] == 1
        assert switched[0, :3].ne(19.0).all() and state.hold_left.item() >= 14
    print("OK: place recovery refreshes the command hold and ramps depth down, both no-box stages start at zero")


def check_fsm(device):
    fsm = CommandFSM()
    vel = torch.tensor([0.05, 0, -0.08], dtype=torch.float64, device=device)

    def tick(expected, *, lift=False, place=False, ready=False, released=False, upright=False, dropped=False):
        cmd = fsm.step(vel, btn_lift=lift, btn_place=place, lift_ready=ready,
                       hands_released=released, upright_ready=upright, box_dropped=dropped)
        expected_mode = cmd.new_zeros((4,))
        expected_mode[expected] = 1.0
        torch.testing.assert_close(cmd[3:], expected_mode, atol=0, rtol=0)
        assert fsm.mode == expected and cmd.dtype == torch.float32
        torch.testing.assert_close(cmd[:3], vel.float(), atol=0, rtol=0)

    tick(Mode.FREE_MOVE, place=True)
    tick(Mode.APPROACH_LIFT, lift=True, place=True, ready=True)
    for _ in range(29):
        tick(Mode.APPROACH_LIFT, lift=True, place=True, ready=True)
    tick(Mode.APPROACH_LIFT, lift=True, place=True)
    for _ in range(29):
        tick(Mode.APPROACH_LIFT, lift=True, place=True, ready=True)
    tick(Mode.CARRY_MOVE, lift=True, place=True, ready=True)
    tick(Mode.CARRY_MOVE, lift=True, place=True, released=True)
    tick(Mode.CARRY_MOVE, lift=True)
    tick(Mode.LOWER_PLACE, lift=True, place=True, released=True, upright=True)
    for _ in range(24):
        tick(Mode.LOWER_PLACE, lift=True, released=True, upright=True)
    tick(Mode.LOWER_PLACE, lift=True, released=True)
    for _ in range(24):
        tick(Mode.LOWER_PLACE, lift=True, released=True, upright=True)
    tick(Mode.FREE_MOVE, lift=True, released=True, upright=True)
    tick(Mode.FREE_MOVE, lift=True)
    tick(Mode.FREE_MOVE)
    tick(Mode.APPROACH_LIFT, lift=True)
    tick(Mode.FREE_MOVE, lift=True, place=True, ready=True)
    tick(Mode.FREE_MOVE)
    tick(Mode.APPROACH_LIFT, lift=True)
    for _ in range(29):
        tick(Mode.APPROACH_LIFT, lift=True, ready=True)
    tick(Mode.CARRY_MOVE, lift=True, ready=True)
    tick(Mode.FREE_MOVE, place=True, dropped=True)
    fsm.reset()
    tick(Mode.FREE_MOVE)
    print("OK: four-state sequence, button edges, stability windows, cancel and confirmed drop")


def check_cuda_graph(commands):
    device = commands.device
    f = torch.tensor([19, 100], device=device)
    reset = torch.tensor([False, True], device=device)
    state = commands.new_state(len(f))
    with torch.cuda.device(device):
        current = torch.cuda.current_stream()
        warmup = torch.cuda.Stream()
        warmup.wait_stream(current)
        with torch.cuda.stream(warmup):
            commands.sample_cmd(f, state, reset_mask=reset)
        current.wait_stream(warmup)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cmd = commands.sample_cmd(f, state, reset_mask=reset)
            reflected = mirror_cmd(cmd)

        state.last_frame.copy_(torch.tensor([18, 99], device=device))
        state.use_hold.fill_(True)
        state.hold_left.fill_(5)
        held = f.new_tensor([0.4, 0.2, -0.3], dtype=torch.float32)
        state.held_velocity.copy_(held)
        graph.replay()
        torch.testing.assert_close(cmd[0, :3], held, atol=0, rtol=0)
        assert cmd[1, :3].eq(0).all() and cmd[0, 3 + Mode.APPROACH_LIFT] == 1
        f.add_(1)
        reset.fill_(False)
        graph.replay()
        assert (cmd[0, :3] - held).abs().sum() > 0
        torch.testing.assert_close(reflected, mirror_cmd(cmd), atol=0, rtol=0)
        assert cmd[0, 3 + Mode.CARRY_MOVE] == 1 and state.hold_left[0] >= 14
        assert torch.equal(state.last_frame, f)
    print("OK: training sampler and mirror under CUDA Graph replay")


def check_spectrum(motion, rows):
    rng = np.random.default_rng(0)
    windows = (1, 25, 30, 40)
    metrics = {window: [] for window in windows}
    for stage in sorted({row["stage"] for row in rows})[:3]:
        clips = [idx for idx, row in enumerate(rows) if row["stage"] == stage]
        for clip in rng.choice(clips, 15, replace=False):
            f = torch.arange(motion.clip_start[clip], motion.clip_end[clip] + 1, device=motion.device)
            taper = np.hanning(len(f))[:, None]
            frequencies = np.fft.rfftfreq(len(f), d=0.02)
            raw = motion.commands.lookahead_velocity(f, 1).cpu().numpy()
            for window in windows:
                vel = motion.commands.lookahead_velocity(f, window).cpu().numpy()
                signal = (vel - vel.mean(axis=0)) * taper
                power = np.abs(np.fft.rfft(signal, axis=0)) ** 2
                high = power[frequencies >= 1.2].sum(0) / power[frequencies > 0].sum(0).clip(1e-20)
                offset = np.sqrt(np.mean((vel[:, 0] - raw[:, 0]) ** 2))
                metrics[window].append((high[0], high[2], offset))
    means = {window: np.mean(values, axis=0) for window, values in metrics.items()}
    assert (means[30][:2] < means[1][:2]).all()
    for window, (vx, yaw_rate, offset) in means.items():
        print(f"W={window:2d} frames  >=1.2 Hz  vx={vx:.1%}  yaw={yaw_rate:.1%}  vx RMSE={offset:.3f} m/s")


def check_corpus(device):
    from blinkmimic.box_carry import DEFAULT_MOTIONS, STAGES, task_motion, task_robot
    from blinkmimic.kinematics import Kinematics

    root = Path(DEFAULT_MOTIONS)
    with (root / "manifest.csv").open(newline="") as manifest:
        rows = [r for r in csv.DictReader(manifest) if r["split"] == "train" and r["stage"] in STAGES]
    rows.sort(key=lambda row: (row["stage"], row["clip_npz"]))
    robot = task_robot("g1", "box_carry")
    kin = Kinematics(robot, device)
    motion = task_motion("box_carry", root, robot, kin, device, with_commands=True)
    assert len(motion.names) == len(rows) == 1036 and motion.num_frames == 351958

    commands = motion.commands
    f = torch.arange(motion.num_frames, device=device)
    cmd = commands.sample_cmd(f, train=False)
    assert torch.isfinite(cmd).all() and cmd[:, 3:].sum(-1).eq(1).all()
    actual_modes = cmd[:, 3:].argmax(-1).cpu().numpy()
    assert np.bincount(actual_modes).tolist() == [59891, 38864, 194247, 58956]
    checked = Counter()
    for row, name, start, end in zip(rows, motion.names, motion.clip_start.tolist(), motion.clip_end.tolist()):
        stage = row["stage"]
        assert name == f"{stage}/{Path(row['clip_npz']).stem}"
        clip_modes = actual_modes[start:end + 1]
        if stage == STAGES[0] or stage == STAGES[2] and row["recovery_complete"] == "True":
            lift = stage == STAGES[0]
            marker = row["stable_window_start"] if lift else (
                row["recovery_stable_window_start_exact"] or row["recovery_stable_window_start"]
            )
            before, after = (Mode.APPROACH_LIFT, Mode.CARRY_MOVE) if lift else (Mode.LOWER_PLACE, Mode.FREE_MOVE)
            with np.load(root / row["clip_npz"], allow_pickle=False) as data:
                tail = data["source_frame_index"] >= float(marker) - 1e-8
                hands = data["contact_info"][tail, 2:4, 0]
            assert tail.any() and (~tail).any()
            assert (hands == int(lift)).all(), row["clip_npz"]
            np.testing.assert_array_equal(clip_modes, np.where(tail, after, before))
            checked["lift" if lift else "recovery"] += 1
        else:
            mode = {STAGES[1]: Mode.CARRY_MOVE, STAGES[2]: Mode.LOWER_PLACE}.get(stage, Mode.FREE_MOVE)
            assert (clip_modes == mode).all(), row["clip_npz"]
            checked["incomplete"] += stage == STAGES[2]
    assert checked == {"lift": 156, "recovery": 217, "incomplete": 126}
    tables = (commands.smooth_vel, commands.mode_id, commands._velocity_prefix, commands._mode_starts,
              commands._onehot, commands._noise_std, commands._quant_step)
    size = sum(table.numel() * table.element_size() for table in tables)
    assert size < 10_000_000
    print(f"OK: {len(rows):,} clips, {len(f):,} frames, four mode counts, contact windows and {size / 1e6:.2f} MB of tables")
    check_spectrum(motion, rows)

    base = task_motion("box_carry", root, robot, kin, device)
    assert base.commands is None and motion.names == base.names
    probes = torch.stack((motion.clip_start, (motion.clip_start + motion.clip_end) // 2, motion.clip_end)).flatten()
    for enabled, plain in zip(motion.ref_state(probes), base.ref_state(probes)):
        torch.testing.assert_close(enabled, plain, rtol=0, atol=0)
    torch.testing.assert_close(motion.goal(probes, 10), base.goal(probes, 10), rtol=0, atol=0)
    torch.testing.assert_close(motion.scene(probes), base.scene(probes), rtol=0, atol=0)
    print("OK: opt-in preserves reference observations and scene at every clip's start, midpoint and end")

    motion10 = task_motion("box_carry", root, robot, kin, device, with_commands=True, cmd_dim=10)
    cmd10 = motion10.commands.sample_cmd(f, train=False)
    assert cmd10.shape == (motion.num_frames, 10) and torch.isfinite(cmd10).all()
    assert cmd10[:, 3:7].sum(-1).eq(1).all()
    np.testing.assert_array_equal(cmd10[:, 3:7].argmax(-1).cpu().numpy(), actual_modes)
    has_box = motion10.scene(f)[:, 0].bool()
    assert cmd10[~has_box, 9].eq(0).all()
    assert (cmd10[:, 7] > -0.05).all() and (cmd10[:, 7] < 1.60).all()
    assert (cmd10[:, 8].abs() <= np.pi + 1e-5).all()
    print("OK: 10D corpus commands finite, mode-identical, no-box masked and physically bounded")


def check_10d_commands(device):
    n = 40
    lengths = torch.tensor([32, 8], device=device)
    pitch_angles = torch.linspace(-0.2, 0.5, n, device=device)
    yaw_angles = torch.linspace(-0.8, 0.9, n, device=device)
    cp, sp = pitch_angles.cos(), pitch_angles.sin()
    cy, sy = yaw_angles.cos(), yaw_angles.sin()
    zero, one = torch.zeros_like(cp), torch.ones_like(cp)
    rot_y = torch.stack((cp, zero, sp, zero, one, zero, -sp, zero, cp), -1).reshape(n, 3, 3)
    rot_z = torch.stack((cy, -sy, zero, sy, cy, zero, zero, zero, one), -1).reshape(n, 3, 3)
    rotation = rot_z @ rot_y
    root_p = torch.stack((zero, zero, 0.55 + 0.005 * torch.arange(n, device=device)), -1)
    box_pos = torch.stack((0.30 * one, zero, root_p[:, 2] + 0.08), -1)
    velocity = torch.stack((0.4 * cy, 0.4 * sy, zero), -1)
    velocity[-8:, :2] = 0.008  # below 0.015 deadzone, while posture channels remain active
    omega = torch.stack((zero, zero, 0.3 * one), -1)
    omega[-8:, 2] = 0.01
    scenes = torch.zeros(n, 10, device=device)
    scenes[:32, 0] = 1.0
    modes = torch.zeros(n, dtype=torch.uint8, device=device)
    modes[:16], modes[16:32] = Mode.APPROACH_LIFT, Mode.CARRY_MOVE

    def make_lib(rot, vel, omg, sc):
        mot = SimpleNamespace(
            root_R=rot, root_p=root_p, root_v=vel, root_w=omg, box_pos=box_pos,
            object_state=True, scene=lambda f: sc[f],
            clip_len=lengths, clip_start=torch.tensor([0, 32], device=device), clip_end=lengths.cumsum(0) - 1,
            clip_id=torch.repeat_interleave(torch.arange(2, device=device), lengths, output_size=n), num_frames=n,
        )
        return CommandLib(mot, modes, cmd_dim=10)

    lib10 = make_lib(rotation, velocity, omega, scenes)
    f = torch.tensor([0, 15, 16, 31, 32, 39], device=device)
    clean = lib10.sample_cmd(f, train=False)
    assert clean.shape == (len(f), 10)
    assert clean[-2:, :3].eq(0).all()
    assert clean[-2:, 9].eq(0).all()  # no-box clip masks box_z_rel_cmd to 0
    assert (clean[-2:, 7] > 0.70).all() and (clean[-2:, 8] > 0.30).all()  # posture has no deadzone
    torch.testing.assert_close(clean[:4, 9], torch.full((4,), 0.08, device=device), atol=1e-5, rtol=0)
    # Pitch is yaw-invariant and symmetric under sagittal reflection M = diag(1, -1, 1).
    expected_pitch31 = pitch_angles[31]
    torch.testing.assert_close(clean[3, 8], expected_pitch31, atol=1e-5, rtol=1e-5)

    signs = velocity.new_tensor([1, -1, 1])
    ref_lib10 = make_lib(signs[:, None] * rotation * signs, velocity * signs, omega * velocity.new_tensor([-1, 1, -1]), scenes)
    torch.testing.assert_close(mirror_cmd(clean), ref_lib10.sample_cmd(f, train=False), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mirror_cmd(mirror_cmd(clean)), clean, atol=0, rtol=0)

    hold = lib10.sample_cmd(torch.arange(16, 32, device=device), train=False, eval_hold=True)
    torch.testing.assert_close(hold[:10, 7:10], hold[0:1, 7:10].expand(10, -1), atol=0, rtol=0)
    assert (hold[10, 7] - hold[0, 7]).abs() > 1e-3

    f_train = torch.full((512,), 2, device=device, dtype=torch.long)
    st = lib10.new_state(len(f_train))
    sampled = lib10.sample_cmd(f_train, st)
    assert sampled.shape == (512, 10) and st.held_velocity.shape == (512, 6)
    assert st.window.min() >= 5 and st.window.max() <= 12
    replayed = CommandState.from_replay(f_train, sampled, st.replay_parameters())
    assert replayed.held_velocity.shape == (512, 6)
    torch.testing.assert_close(replayed.held_velocity[:, :3], sampled[:, :3], atol=0, rtol=0)
    torch.testing.assert_close(replayed.held_velocity[:, 3:], sampled[:, 7:10], atol=0, rtol=0)

    fsm = CommandFSM()
    cmd_fsm = fsm.step(torch.tensor([0.2, -0.1, 0.3], device=device), btn_lift=True, btn_place=False,
                       lift_ready=False, hands_released=False, upright_ready=False, posture=(0.74, 0.18, 0.06))
    assert cmd_fsm.shape == (10,) and int(cmd_fsm[3:7].argmax()) == Mode.APPROACH_LIFT
    torch.testing.assert_close(cmd_fsm[7:10], cmd_fsm.new_tensor([0.74, 0.18, 0.06]))
    print("OK: 10D yaw-invariant pitch, tight deadzone, sagittal mirror, replay 6D state and 10D FSM")


def test_command_sampling():
    torch.manual_seed(0)
    check_augmentation(check_velocity("cpu"))


def test_reference_and_operator_modes():
    check_label_boundaries()
    check_fsm("cpu")
    check_stage_depth_commands("cpu")
    check_10d_commands("cpu")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--full", action="store_true", help="also check all 1,036 expert clips")
    args = parser.parse_args()
    torch.manual_seed(0)
    commands = check_velocity(args.device)
    check_augmentation(commands)
    check_label_boundaries()
    check_fsm(args.device)
    check_stage_depth_commands(args.device)
    check_10d_commands(args.device)
    if commands.device.type == "cuda":
        check_cuda_graph(commands)
    if args.full:
        check_corpus(args.device)
