#!/usr/bin/env python3
"""Read a local Latent_DAgger experiment archive, write only ai_review_evidence.

Run with the training environment from this branch. The source is the full checkout.
No environment, simulator, training process or network connection is started.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import statistics
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np
import onnx
import onnxruntime as ort
import torch
import yaml
from deploy import config as hw
from deploy.export.export_student_onnx import samples, training_contract, TriLatentPolicy

LIVE = "teacher_joint16_v3_f0_s0"
STUDENT = "alternating_p2_deploy_v2_r3_s0"
RUNS = {
    "T2": "teacher_joint16_v2_s0",
    "S1": "alternating_p2_deploy_v2_s0",
    "S2": "alternating_p2_deploy_v2_r2_s0",
    "S3": STUDENT,
    "T_before": "p56_teacher3", "B_before": "p56_final_base",
    "T_after": "p56_r2_teacher", "B_after": "p56_r2_base",
    "T3": LIVE,
    **{"fixture_" + s.removeprefix("fixture_"): "student_p56_final/" + s for s in
       ("fresh", "resume", "fixture_s1.5", "fixture_s2", "fixture_s3")},
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    # A trainer may still be appending its last record.
    body = path.read_bytes()
    return body[:body.rfind(b"\n") + 1].decode().splitlines()


def jsonl(path):
    return [json.loads(line) for line in lines(path) if line.strip()]


def fmt(x):
    if x is None or x == "":
        return ""
    if isinstance(x, bool):
        return int(x)
    try:
        return f"{float(x):.7g}"
    except ValueError:
        return x


def pct(x):
    return f"{x:.2%}" if x is not None else "—"


def table(out, header, rows):
    out.extend(["", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)])
    for row in rows:
        check(len(row) == len(header), f"Bad row {row}")
        out.append("| " + " | ".join(str(fmt(v) if isinstance(v, float) else v)
                                     .replace("|", r"\|") for v in row) + " |")
    out.append("")


def span(t):
    return [float(t.min()), float(t.max())]


class Inline(dict):
    """One layer per YAML line."""


yaml.SafeDumper.add_representer(Inline, lambda d, data: d.represent_mapping(
    "tag:yaml.org,2002:map", data, flow_style=True))


def state_summary(state):
    groups = defaultdict(dict)
    norms, buffers = {}, {}
    for key, t in state.items():
        if key.endswith((".weight", ".bias")):
            groups[key.split(".")[0]][key] = t
        elif key.endswith(".mean"):
            prefix = key[:-5]
            var = state[prefix + ".var"]
            norms[prefix] = Inline(size=t.numel(), count=float(state[prefix + ".count"]),
                                   mean_range=span(t), mean_avg=float(t.double().mean()),
                                   variance_range=span(var), variance_avg=float(var.double().mean()))
        elif not key.endswith((".var", ".count")):
            buffers[key] = span(t)
    parts = {}
    for name, tensors in groups.items():
        layers = {}
        for key, t in tensors.items():
            layers[key] = Inline(shape=list(t.shape), l2=round(float(t.double().norm()), 9),
                                 finite=bool(torch.isfinite(t).all()))
        weights = [v["l2"] for k, v in layers.items() if k.endswith(".weight")]
        parts[name] = dict(parameters=sum(t.numel() for t in tensors.values()),
                           weight_l2_range=[min(weights), max(weights)], layers=layers)
    return dict(parameters=sum(p["parameters"] for p in parts.values()),
                finite=all(bool(torch.isfinite(t).all()) for t in state.values()),
                running_norm=norms, buffers=buffers, modules=parts)


def checkpoint(source, path):
    # Snapshot one open file descriptor, even if the trainer atomically rotates last.pt.
    payload = (source / path).read_bytes()
    data = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    parts = {k: state_summary(data[k]) for k in
             ("wm", "pi", "teacher_pi", "critic", "decoders", "fail_head") if k in data}
    result = dict(path=path, bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest(),
                  iteration=data["iteration"], saved_at=str(data.get("saved_at", "")),
                  sim_steps=data.get("sim_steps"), nonfinite_counter=data.get("nonfinite"),
                  has_nan_or_inf=any(not part["finite"] for part in parts.values()), networks=parts)
    if "pi" in data:
        modules = parts["pi"]["modules"]
        result["policy_parameter_counts"] = {
            name: sum(modules[k]["parameters"] for k in keys if k in modules)
            for name, keys in dict(privileged=["priv_encoder", "priv_ln"],
                                   command=["cmd_encoder", "cmd_ln"],
                                   depth=["depth_encoder", "depth_ln"],
                                   shared_actor=["actor"], relative_root=["hat_rel"]).items()}
    if path.endswith("ckpt_008500.pt"):
        # A controlled probe for the residual head, separate from training metrics.
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            policy = TriLatentPolicy(10, "direct_body_p2", with_commands=True,
                                     predict_rel_root=True, cmd_dim=10).eval()
            policy.load_state_dict(data["pi"], strict=True)
            body, depth, cmd, alpha = (torch.from_numpy(np.concatenate(x)) for x in zip(*samples()))
            z = policy.encode_cmd(body, policy.encode_depth(depth) * alpha, cmd)
            r = policy.student_relative_root(body, z) - policy.rel_root_identity6
            result["synthetic_relative_root_residual"] = dict(
                shape=list(r.shape), mean=float(r.mean()), rms=float(r.square().mean().sqrt()),
                abs_max=float(r.abs().max()), range=span(r))
    return result


def graph(source, path):
    payload = (source / path).read_bytes()
    model = onnx.load_model_from_string(payload)
    onnx.checker.check_model(model)
    meta = {p.key: json.loads(p.value) if p.key in hw.MOTORS or p.key == "joint_names"
            else p.value for p in model.metadata_props}
    check(meta["joint_names"] == hw.G1_JOINT_NAMES, "ONNX joint mismatch")
    for name, expected in hw.MOTORS.items():
        np.testing.assert_allclose(meta[name], expected, rtol=1e-7, atol=1e-8)
    meta["source_ckpt"] = "logs/" + meta["source_ckpt"].split("logs/")[-1]
    init = [onnx.numpy_helper.to_array(t) for t in model.graph.initializer]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    sess = ort.InferenceSession(payload, options, providers=["CPUExecutionProvider"])
    check([x.name for x in sess.get_inputs()] == ["body_history", "depth_image", "command", "alpha_d"],
          "Unexpected ONNX input order")
    seen = defaultdict(list)
    for values in samples():
        feed = dict(zip([x.name for x in sess.get_inputs()], values, strict=True))
        for key, v in feed.items():
            seen[key].append(v)
        for t, v in zip(sess.get_outputs(), sess.run(None, feed), strict=True):
            seen[t.name].append(v)

    def signature(tensors):
        return {t.name: Inline(shape=t.shape, dtype=t.type,
                               synthetic_range=span(np.stack(seen[t.name])),
                               all_finite=bool(np.isfinite(seen[t.name]).all())) for t in tensors}

    return dict(path=path, sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload),
                ir=model.ir_version, opset={o.domain or "ai.onnx": o.version for o in model.opset_import},
                nodes=len(model.graph.node), initializers=len(init), checker_passed=True,
                initializers_finite=all(bool(np.isfinite(t).all()) for t in init),
                inputs=signature(sess.get_inputs()), outputs=signature(sess.get_outputs()),
                metadata={k: v for k, v in meta.items() if k not in hw.MOTORS and k != "joint_names"},
                joint_order_and_motors_match_deploy_config=True)


def manifest(source):
    paths = {"fold0_teacher_snapshot": f"logs/{LIVE}/last.pt",
             "paired_teacher": "logs/p56_r2_teacher/last.pt",
             "paired_student": "logs/p56_r2_base/last.pt",
             "deployed_source": f"logs/{STUDENT}/ckpt_008500.pt"}
    checks = {k: checkpoint(source, p) for k, p in paths.items()}
    live = checks["fold0_teacher_snapshot"]
    milestone = f"logs/{LIVE}/full_I{live['iteration']:06d}.pt"
    if (source / milestone).is_file() and hashlib.sha256((source / milestone).read_bytes()).hexdigest() == live["sha256"]:
        live["matching_milestone"] = milestone
    graphs = {name: graph(source, "deploy/models/" + path.name)
              for name, path in [("v3", hw.MODEL), ("legacy", hw.LEGACY_MODEL)]}
    for g in graphs.values():
        check(g["metadata"]["source_ckpt"] == paths["deployed_source"], "export provenance")
    obj = dict(
        scope=[
            "本机静态快照。参数量按各网络 weight 和 bias 计，含 LayerNorm，逐张量 L2 使用 FP64。",
            "检查所列网络全部张量。pi 为部署视图，未重复统计 pi_live、EMA 缓存、优化器或历史最佳副本。",
            "teacher_pi 为学生文件内的冻结参考，和独立教师分列。缺失的网络未随该权重保存。",
            "RunningNorm 记录各维均值和方差的范围及平均值。深度门控为外部标量乘法，参数量 0。",
            "ONNX 检查器核对图，CPU ORT 运行导出脚本 samples() 的 64 组固定探针，种子 8500。",
            "synthetic_range 为探针极值，布尔量按 0/1 记。相对根残差为相对单位旋转 6D 表示的预测增量，非真实误差。",
            "关节顺序与六组电机元数据已逐项比对，数值见 04。两图均源于旧学生 8500。",
        ],
        interface={
            "body_history": "10 × 93，原始本体帧没有统一硬边界",
            "depth_image": "0..1，近远裁剪和归一化见 deploy/sim/depth_sensor.py",
            "command": "三速度、四模式位、三姿态量，速度人工输入限幅见 04",
            "alpha_d": "0..1，每个策略周期步进 0.1",
            "actions": "截幅 -20..20，目标弧度为 Q0 + SCALE * actions",
            "latent_z_b": "cmd_ln 后 tanh，-1..1",
            "raw_finite": "原始动作与潜变量全部有限时为真",
            "raw_max_abs": "未截幅动作绝对峰值，允许 0..20",
        }, checkpoints=checks, onnx=graphs)
    return yaml.safe_dump(obj, allow_unicode=True, sort_keys=False, width=220), checks


def telemetry(logs, live_iteration):
    data, gates, counts, args = {}, [], [], {}
    for run, folder in RUNS.items():
        loc = logs / folder
        args[run] = read(loc / "args.json")
        raw = list(csv.DictReader(lines(loc / "train_log.csv")))
        if run == "T3":
            raw = [r for r in raw if int(r["iteration"]) <= live_iteration]
        rows = {int(r["iteration"]): dict(run=run, **r) for r in raw}
        check(len(rows) == len(raw) and rows, folder)
        for name in ["tri_metrics", "alternating_metrics", "shadow_metrics", "depth_geometry",
                     "joint_replay", "v3_metrics", "alternating_gate"]:
            file = loc / (name + (".jsonl" if name in ("joint_replay", "v3_metrics", "alternating_gate") else ".csv"))
            if not file.exists():
                continue
            entries = jsonl(file) if file.suffix == ".jsonl" else csv.DictReader(lines(file))
            for rec in entries:
                it = int(rec["iteration"])
                if name == "alternating_gate":
                    a, b = (f"{rec[k]['stage']}/{rec[k]['rung']}" for k in ("before", "after"))
                    keys = "latent_loss cosine action_rms depth_cosine student_tracking_success safety_survival"
                    gates.append([run, it, a, b, rec["reason"], *(fmt(rec["metrics"].get(k)) for k in keys.split())])
                    if it in rows:
                        rows[it].update(gate=rec["reason"], next_stage_rung=b)
                elif it in rows:
                    for k, v in rec.items():
                        if k != "iteration" and v not in (None, ""):
                            rows[it][k] = v
        if not (loc / "shadow_metrics.csv").exists() and (loc / "stdout.log").exists():
            pattern = r"shadow it (\d+) \| latent (\S+) \| cosine (\S+) \| action RMS (\S+) \| depth cosine (\S+)"
            for line in lines(loc / "stdout.log"):
                m = re.search(pattern, line)
                if m and int(m[1]) in rows:
                    rows[int(m[1])].update(latent_loss=m[2], cosine=m[3], action_rms=m[4], depth_cosine=m[5])
        # fit_cmd copies these metrics together from its last update (no averaging).
        config = args[run]
        for row in rows.values():
            if not config.get("predict_rel_root") or not row.get("cmd_loss"):
                continue
            eq = float(config.get("eq_weight") or 0) if row.get("stage") in ("1", "1.0") else 0.
            if eq and row.get("stage1_eq_mse") is None:
                continue
            residual = (float(row["cmd_loss"]) - float(row["latent_loss"])
                        - config["cmd_action_weight"] * float(row["action_rms"])**2
                        - .25 * float(row["cmd_aux_loss"]) - eq * row.get("stage1_eq_mse", 0.)) / 2
            check(residual >= -1e-5, "inconsistent loss components")
            row["inferred_rel_root_mse"] = max(0., residual)
        # Keep logged windows and all exact gate decisions. Repeated iterations across resumes stay distinct.
        idx = sorted(rows)
        if len(idx) > 90:
            idx = sorted({idx[i] for i in np.linspace(0, len(idx)-1, 88, dtype=int)}
                         | {i for i in idx if "gate" in rows[i]})
        data[run] = [rows[i] for i in idx]
        counts.append([run, f"`logs/{folder}`", len(raw), len(idx), idx[0], idx[-1]])
    scalar = """run iteration stage rung gate next_stage_rung sim_steps wm_loss wm_err8 wm_err8_in_domain
        pi_loss v_loss actor_rl_loss dagger_loss dagger_weight anchor_loss anchor_weight pi_gradnorm
        imag_rew imag_survival sim_rew ep_len ep_ret_norm term_frac nonfinite lr pi_lr wm_lr cmd_lr
        priv_loss depth_l1 contact_ce16 fail_bce depth_latent_mse_scaled cmd_loss latent_loss cosine
        action_rms cmd_aux_loss inferred_rel_root_mse cmd_grad_norm depth_cosine visibility_bce box_center_mae_m box_yaw_double_angle_mae
        box_half_size_mae_m table_height_mae_m table_bce table_xy_mae_m support_bce weighted_depth_l1
        sampled_wm_updates ess unique_window_ratio weight_min weight_max natural_nll natural_brier switch_nll
        switch_brier prior_ce mode_anchor event_bce eta_next eta_updates eta_rejected adjoint_p99_mean
        imagined_hold_loss3 eta_invalid zero_share drift_m turn_abs_rad action_d2 swing_quality gap_m
        stance_vxy_sq foot_xy_sq foot_z_sq eq_mse eq_share paired_gae_mae stage1_eq_mse peak_allocated_gib""".split()
    vectors = dict(drawn_modes=20, pool_modes=20, unique_modes=20, mode_mass=20, mode_ess=20,
                   reset_share=5, frame_share=5, wm_step_share=5, actor_start_share=5, critic_share=5)
    nested = dict(first_grip=["initial", "kept"], box_calibration=["total", "boxed", "weight"],
                  reset_candidates=["present", "grasp", "full", "half", "fallback"])
    stream = io.StringIO()
    csvout = csv.writer(stream, lineterminator="\n")
    csvout.writerow(scalar + [f"{k}_{i:02}" for k, n in vectors.items() for i in range(n)]
                    + [f"{k}_{s}" for k in nested for s in nested[k]])
    short = []
    for group in data.values():
        for r in group:
            row = [fmt(r.get(k)) for k in scalar]
            for k, n in vectors.items():
                v = r.get(k, [])
                check(len(v) <= n, k)
                row.extend([fmt(x) for x in v] + [""] * (n - len(v)))
            row.extend(fmt(r.get(k, {}).get(s)) for k in nested for s in nested[k])
            csvout.writerow(row)
            short.append([fmt(r.get(k)) for k in
                          "run iteration stage rung wm_loss wm_err8 pi_loss v_loss dagger_loss pi_gradnorm imag_rew sim_rew contact_ce16 latent_loss cosine action_rms adjoint_p99_mean".split()])
    md = ["# 训练与蒸馏窗口", "",
          "CSV 按 run 与 iteration 左连接。train_log.csv 是时间轴，标量保留七位有效数字。空白代表缺失，0 保留原义。",
          "保留原有日志窗口。每段超过 90 个窗口时等距取 88 个并补入门控点。缺少 shadow_metrics.csv 时从 stdout.log 的 shadow it 行补齐四位小数的对齐读数。",
          "T2 和 S1～S3 是 V2 教师和三段连续学生训练。S 编号指目录顺序。阶段看 stage，课程看 rung。",
          "T/B 的 before 和 after 是两轮短训。T3 为主折教师训练快照，取不晚于权重轮次的完整窗口。fixture 为人为指定阶段的冒烟和恢复。",
          "tri_metrics.csv、alternating_metrics.csv、shadow_metrics.csv、depth_geometry.csv 与 joint_replay.jsonl、v3_metrics.jsonl 提供同轮分项。",
          "几何指标优先记录 v3_metrics 的同名字段。depth_latent_mse_scaled 是 WM 的深度预测项。",
          "stage 与 rung 对应窗口日志，门控决定见后表。决策可能位于两个采样点之间。"]
    table(md, ["代号", "数据源", "原窗口", "入表", "首轮", "末轮"], counts)
    md += ["## 全部门控记录", "",
           "取 alternating_gate.jsonl 的 before、after 和 metrics。阶段/级别中 1.5 是过渡期。缺失的门控标量留空。",
           "latent_loss 是经尺度归一的均方差加 0.25 × (1 − cosine)。action_rms 单独反映动作差异。",
           "depth_cosine 可来自共享深度编码器。参见 tri_latent.py::command_alignment。"]
    table(md, "段 轮 前 后 原因 latent cos 动作RMS 深度cos 跟踪 安全".split(), gates)
    md += ["## 想象梯度与接触", "",
           "pi_gradnorm 是 train.py 的 actor_update 裁剪前总范数经窗口平均，表中统计只含正值窗口。",
           "阈值 1 来自 clip_grad_norm_。窗口均值超过 1 的占比无法替代逐更新 Clip 比例。原始梯度峰值及逐次 Clip 计数未记录。",
           "adjoint_p99_mean 是腕部几何调度的伴随分位统计，和命令编码器 cmd_grad_norm 分列。",
           "以下计数取 CSV 中的 drawn_modes 各列。V3 0～15 是有箱四位码，16～19 是无箱足态。旧版 16 类重放按有箱有效窗口统计。",
           "位权为左足 8、右足 4、左腕 2、右腕 1。pool 为候选，drawn 为抽取，unique 为去重，mode_mass 为加权质量，ESS 为有效样本量。",
           "五元素 share 数组下标 00～04 依次对应任务 01～05。抽样分布仅覆盖记录的 WM 更新，不能代表自然接触概率。"]
    norms, modes = [], []
    for run, group in data.items():
        v = [float(r["pi_gradnorm"]) for r in group if float(r["pi_gradnorm"] or 0) > 0]
        if v:
            norms.append([run, args[run].get("horizon"), len(v), statistics.mean(v),
                          max(v), pct(sum(n > 1 for n in v) / len(v))])
        hits = [r["drawn_modes"] for r in group if r.get("drawn_modes")]
        if hits:
            modes.append([run, len(hits), *map(int, np.sum(hits, axis=0)), *([""] * (20-len(hits[0])))])
    table(md, "运行 H 窗口数 均值 最大窗口均值 窗口均值超限".split(), norms)
    table(md, ["运行", "窗口数", *map(str, range(20))], modes)
    md += ["## 奖励与残差的可观测范围", "",
           "日志给出 imag_rew、sim_rew 和辅助损失，未见可用于还原 A/B 实际子奖励占比的逐项累积值。下列配置仅用于核查实现。",
           "train.py::_causal_alternating_reward 调用分支保持和手腕 PD 项。carry_task.py::reward 对高度、俯仰和有箱相对高度分别给 0.5 的高斯项。",
           "匹配正奖励上限仍允许接触风险、正则与场景分布不同。请勿用系数估算奖励占比。",
           "教师特权与学生指令的对齐见 latent_loss、cosine。深度另见 depth_cosine。未找到逐步 hat_rel 真值残差日志，03 有独立合成探针。"]
    table(md, ["参数", "T_after", "B_after", "T3"],
          [[k, *(args[r].get(k, "—") for r in ("T_after", "B_after", "T3"))] for k in
           "student_reward_blend student_cap_mode student_soft_reg_mode teacher_hold_scale teacher_pd_scale branch_a_hold_scale branch_a_pd_scale student_wrist_pd_scale student_wrist_pd_u0 student_wrist_pd_tail_cap table_pen_weight moving_command_override".split()])
    md += ["## 相对根姿态推算", "",
           "TriLatentUpdates._command_supervision 使用末五帧的 6D 旋转目标。fit_cmd 同步保存各项，train.py::cmd_update 只在阶段 1 加等变监督。",
           "inferred_rel_root_mse = (cmd_loss − latent_loss − cmd_action_weight × action_rms² − 0.25 × cmd_aux_loss − 阶段一等变项) / 2。",
           "这是日志分项反推的批量 MSE，受 FP32 舍入影响。缺分项留空。仅将舍入导致的极小负值归零。不能解释为角度或单样本峰值。"]
    derived = []
    for run, group in data.items():
        values = [r["inferred_rel_root_mse"] for r in group if "inferred_rel_root_mse" in r]
        if values:
            derived.append([run, len(values), statistics.mean(values), max(values), values[-1]])
    table(md, "段 样本数 平均MSE 最大MSE 末次MSE".split(), derived)
    md += ["## 逐窗口简表", "", "WM8 表示第八步误差，CE16 表示接触交叉熵。完整字段、采样计数与阶段占比在同名 CSV。"]
    table(md, "运行 轮 阶段 级 WM WM8 π V DAgger 梯度 想象奖 仿真奖 CE16 latent cos 动作RMS 伴随P99均值".split(), short)
    check(200 <= len(short) < 600 and len(md) <= 600, "telemetry row budget")
    return stream.getvalue(), md, data, args


def paired(results):
    from types import SimpleNamespace
    from blinkmimic.release_gate import cohort, score
    from tools.p56_results import summarize

    roots = [results / "p56_v3", results / "p56_v3_r2"]
    summaries = [read(r / "paired_summary.json") for r in roots]
    ci = read(roots[1] / "cross_compare_ci.json")
    check(len(ci) == 14 and ci.keys() == summaries[0].keys() == summaries[1].keys(), "trial list")
    base = read(roots[1] / "paired/base.json")
    audit = base["eval_disturbance_audit"]
    groups, _ = cohort(SimpleNamespace(
        motion_dir=ROOT / "box_carry_three_stage_v2/augmented_zero_stand_v2",
        parent_split=ROOT / "scripts/parent_folds_v3.json", fold=0, split_digest=base["split_digest"]))
    check(len(groups) == 122, "unexpected validation size")
    rows, metrics, training = [], [], []
    for arm in ci:
        old, new = [s[arm] for s in summaries]
        delta, lo, hi = ci[arm]["strict"]
        check(math.isclose(delta, (new["strict"] - old["strict"]) / len(groups), abs_tol=1e-10), arm)
        rows.append([arm, *(f"{old[k]} → {new[k]}" for k in ("P", "strict", "Y", "unsafe")),
                     f"{100*delta:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"])
        for root, s in zip(roots, (old, new)):
            r = read(root / "paired" / f"{arm}.json")
            check(r["eval_disturbance_audit"] == audit and r["solid_tables"] and r["eval_clutter"]
                  and r["split_digest"] == base["split_digest"], f"unpaired {root}/{arm}")
            recomputed, _ = summarize(r, groups)
            for k in ("P", "strict", "Y", "unsafe", "by_group"):
                check(recomputed[k] == s[k], f"{root.name}/{arm} {k}")
            metrics.append([arm, r["iteration"], s["opt_pi"], s["opt_wm"],
                            pct(r["physical_success_rate"]), pct(r["physical_survival_rate"]),
                            pct(r["safety_survival"]), pct(r["safety_audit"]["carry_continuous_contact_rate"]),
                            r["nonfinite_failed"], *s["rmse"]])
        v = new["v3_tail"]
        training.append([arm, *[f"{n}/{d}" for n, d in new["by_group"].values()],
                         v["eta_next"], v["table_bce"], v["support_bce"]])
    doc = ["# 修复与本地验证", "",
           "## 读数边界", "",
           "源码基线为 main 2fa614d 加本地修改。仓库没有为每个旧实验提供逐文件源码哈希。下文用目录、轮数、数据分区与模型来源定位。",
           "P5/P6 前后取 results/p56_v3 与 results/p56_v3_r2。每轮均从已见全库的旧权重迁移。两轮追加 Actor 更新分别为 200 和 400，WM 为 1000 和 2000。",
           "两轮 14 个分支的验证片段顺序、起始随机化、外力及其时序记录相同。所有分支用独立 JSON 重算 P、严格通过、Y、unsafe 和六组计数。",
           f"主折签名为 `{base['split_digest']}`。122 个验证片段，22 个父组。当前结果只适合诊断，未完成从头隔离训练后的独立外测。",
           "学生 base 严格通过变化的区间跨零。学生不安全数上升。去掉教师传感队列的 no_delay 降幅较大，需同时考虑训练长度、配套深度回放与单种子波动。",
           "", "## 修复与检查路径", ""]
    for label, what, how in [
        ("P1/P2", "连续零速稳定、足底滑移与抬脚、镜像等变", "sole.py、v3_control.py、v3_mirror.py 与 tools/test_v3.py"),
        ("P3", "支撑初值与起箱事件锁存，区分起箱前掉落和持箱后失握", "carry_events.py、carry_task.py、evaluate.py"),
        ("P4", "Joint16 先验和条件增量监督，腕部几何梯度调度与保持风险", "networks.py、tri_training.py、wrist_schedule.py"),
        ("P5", "对齐奖励上限，速度改用因果滤波，运动增强屏蔽冲突监督，Critic 加入停止与锚点上下文", "cmd_gen.py、online_cmd.py、carry_task.py、train.py"),
        ("P6", "实体薄板碰撞、保握重置、20 类分层重放、教师感知延迟队列，隔离父组与选模", "box_carry.py、carry_reset.py、joint_replay.py、buffer.py、parent_splits.py、release_gate.py"),
        ("感知", "检查可见性和支撑标签，独立感知更新，恢复相对根梯度路径", "tri_latent.py、tri_training.py、tools/test_v3_p56.py、tools/migrate_v3.py"),
        ("部署", "导出原始有限性与峰值，先核对未截幅请求，发送成功后再提交历史", "deploy/export、deploy/controller、deploy/protocol 与 deploy/tests"),
    ]:
        doc.append(f"- **{label}**  {what}。检查 {how}。")
    doc += ["", "## 配对比较", "",
            "左为前轮，右为后轮，分母均为 122。P 为五任务事件达成。严格通过还要求安全、02 的 C_S2 和负重 05 的 S2。严格 Y 另需 T_B。",
            "CI 来自 cross_compare_ci.json，按父组配对重采样 10000 次，单位为百分点。参见 tools/p56_results.py::paired。区间只反映父组抽样差异。"]
    table(doc, ["分支", "P", "严格通过", "严格 Y", "unsafe", "严格差及 95% CI"], rows)
    doc += ["## 物理指标与跟踪误差", "",
            "来源为 paired/*.json。每分支前后各一行。物理完成来自 physical_success_rate，安全存活来自 safety_survival。后者和五任务 unsafe 使用不同条件。",
            "持续接触按搬运有效帧统计双腕接触。速度为逐片段 RMSE 的均值，平移单位 m/s，偏航单位 rad/s。"]
    table(doc, "分支 轮次 新增π 新增WM 物理完成 物理存活 安全存活 持续接触 非有限 vx vy wz".split(), metrics)
    doc += ["## 后轮严格通过分组及末次感知读数", "",
            "η 是下一窗口采用的腕部几何系数。BCE 来自 paired_summary.json 的 v3_tail。"]
    table(doc, "分支 01 02 03 04 空05 负05 η table_BCE support_BCE".split(), training)
    doc += ["## 用当前发布门槛复核后轮 base", "",
            "release_gate.py::score 还检查 02 与负重 05 的最大连续双脱手 ≤ 2 和指令补偿落差 ≤ 4 cm。每组通过率和安全率均须至少 90%。"]
    s = score(base, groups)
    table(doc, "组 n 通过 Y 安全 通过率 安全率".split(),
          [[k, g["n"], g["P"], g["Y"], g["safe"], pct(g["P"]/g["n"]), pct(g["safe"]/g["n"])]
           for k, g in sorted(s["counts"].items())])
    doc += [f"数值门槛 physics_pass = `{s['physics_pass']}`。diagnostic_fork 本身不具发布资格。04 的逐片段表可复核失败项。"]
    return doc, base, groups


def summary(source, doc, data, args, checks):
    doc += ["", "## 冻结权重在两种桌板条件下的全库比较", "",
            "来源为 results/p56_v3/{legacy,solid}/*.json。相同教师 8000 和学生 8500，分别跑 1062 条。用于识别场景敏感性，不能解释为重训带来的改进。",
            "旧表与实体表的碰撞和审计方式有差异。持续接触使用 safety_audit，任务成功按 unified_tasks 逐条求和。"]
    rows = []
    for path in sorted((source / "results/p56_v3/solid").glob("*.json")):
        for folder in ("legacy", "solid"):
            r = read(path.parent.parent / folder / path.name)
            check(r["n_rollouts"] == 1062, path)
            p = r["unified_tasks"]["per_world"]
            rows.append([path.stem, folder, r["physical_success_count"], pct(r["physical_success_rate"]),
                         pct(r["safety_survival"]), pct(r["safety_audit"]["carry_continuous_contact_rate"]),
                         sum(p["P"]), sum(p["Y"]), sum(p["C_S2"]), r["nonfinite_failed"]])
    check(len(rows) == 12, "library")
    table(doc, "配置 桌板 完成数 物理完成 安全存活 双腕接触 P Y C_S2 非有限".split(), rows)
    doc += ["## 各段末次训练窗口", "",
            "取 train_log 与同轮附表。代号及逐窗口值见 02。训练损失只描述最后读数，未据此判定收敛。V2 的续训分段列示。"]
    rows = []
    for run, group in data.items():
        for stage in dict.fromkeys(r.get("stage") for r in group):
            r = next(x for x in reversed(group) if x.get("stage") == stage)
            rows.append([run, stage or "—", *(fmt(r.get(k)) for k in
                         "iteration wm_loss wm_err8 pi_loss v_loss dagger_loss cmd_loss latent_loss cosine action_rms nonfinite".split())])
    table(doc, "段 阶段 轮 WM WM8 π V DAgger cmd latent cos RMS 非有限".split(), rows)
    ck = checks["fold0_teacher_snapshot"]
    doc += ["## 主折教师快照", "",
            f"`logs/{LIVE}` 的 CSV 已采至第 {data['T3'][-1]['iteration']} 轮。读取 last.pt 得第 {ck['iteration']} 轮，保存时间 {ck['saved_at']}。",
            "日志更新与检查点轮换相互独立。WM 预热窗口的策略和价值零值不可作为收敛证据。未把旧学生或短训成绩记给本次教师。"]
    table(doc, ["args.json 参数", "教师 T3", "短训教师", "短训学生"],
          [[key, *(args[r].get(key, "—") for r in ("T3", "T_after", "B_after"))]
           for key in "seed fold num_envs iterations wm_only_iters horizon wm_batches wm_batch pi_batch buffer_steps dr_profile wm_lag_mode replay_classes teacher_sensor_queue replay_policy_depth diagnostic_fork solid_tables grip_reset".split()])
    doc += ["## 最近一次预检", "", "来自 results/v3_preflight/verified/status 和相应日志。空栏表示该入口没有标准 unittest 汇总。退出码 0 允许条件跳过。"]
    folder = source / "results/v3_preflight/verified"
    rows = []
    for line in lines(folder / "status"):
        task, status = line.split()
        body = (folder / f"{task}.log").read_text()
        n, skip = re.search(r"Ran (\d+) tests?", body), re.search(r"skipped=(\d+)", body)
        rows.append([task, status, n[1] if n else "", skip[1] if skip else ("0" if n else "")])
    table(doc, "入口 退出码 用例 跳过".split(), rows)
    jac = read(folder / "jacobian.log")
    doc += [f"8500 雅可比有限差分相对误差 {pct(jac['fd_relative_error'])}。投影后交叉块范数为 {jac['projected']['+-']:.4g} 和 {jac['projected']['-+']:.4g}。",
            "该局部检查不能外推为闭环稳定。驻留、力矩请求和失败切片见 04。"]
    return doc


def torque(path):
    # Each world includes thousands of substeps. Decode one object at a time.
    decoder = json.JSONDecoder()
    forces = defaultdict(list)
    worlds = 0
    with path.open() as src:
        head, marker, buf = src.read(1 << 20).partition('"worlds": [')
        check(marker and '"kind": "torque"' in head, path)
        while True:
            buf = buf.lstrip(", \r\n\t")
            if buf.startswith("]"):
                break
            try:
                world, end = decoder.raw_decode(buf)
            except json.JSONDecodeError:
                more = src.read(1 << 20)
                check(more, "truncated torque JSON")
                buf += more
                continue
            worlds += 1
            buf = buf[end:]
            for event in world["events"]:
                if event.get("peak_normal_n") is not None:
                    forces[world["stage"]].append(event["peak_normal_n"])
            if len(buf) < 128:
                buf += src.read(1 << 20)
        stats = json.loads('{"worlds": [' + buf + src.read())["per_stage_summary"]
    check(worlds == 517, "torque cohort")
    for name, record in stats.items():
        peaks = forces[name]
        yield [path.stem, name, record["all_n"], pct(record["actuator_all_rate"]),
               pct(record["joint_all_rate"]), record["overspeed_22_all_count"], record["events"],
               len(peaks), float(np.median(peaks)), float(np.quantile(peaks, .95)), max(peaks),
               sum(p > 150 for p in peaks)]


def hardware(source, base, groups):
    names, motors = training_contract()
    check(len(names) == 29 and names == hw.G1_JOINT_NAMES, "G1 order")
    for key in hw.MOTORS:
        np.testing.assert_allclose(hw.MOTORS[key], motors[key], rtol=1e-7, atol=1e-8)
    for p in ["g1_carry", "g1_description"]:
        joints = ET.parse(ROOT / "data" / p / "g1_29dof.xml").findall(".//worldbody//joint")
        hinges = [j for j in joints if j.get("type") != "free"]
        check([j.get("name") for j in hinges] == names, "MJCF order")
    urdf = ET.parse(ROOT / "data/g1_description/g1_29dof_rev_1_0.urdf")
    check(set(names) == {j.get("name") for j in urdf.findall("joint") if j.get("type") != "fixed"},
          "URDF joint set")
    cfg = hw.config()
    safety = cfg["safety"]
    doc = ["# G1 控制与闭环切片", "",
           "本表是仿真契约。未验证实机时延或安全性。关节编号从 0 起，角度为 rad，速度为 rad/s，力矩为 N·m。",
           "两份 MJCF 的非自由关节顺序、URDF 的可动关节集合、训练常量、部署数组与 ONNX 元数据已比对。",
           "Warp 列是机器人内部顺序。MJCF 自由基座占一个 joint，部署场景用 qpos[7:36]、qvel[6:35]。并行环境索引按场景映射读取。",
           "G1 训练增益来自 g1/g1_constants.py，deploy/config.py 复算。名义 Kp = armature × (20π)²，Kd = 4 × armature × 20π。",
           "Q0 为中立位，Scale 为每单位动作的弧度增量。训练 DR 可叠加零偏和改变力矩上限。速度规格不能当成引擎硬限速。"]
    table(doc, "Warp Policy SONIC 名称 qpos qvel Kp Kd 力矩上限 Q0 Scale MJCF角范围".split(),
          [[i, i, i, name, 7+i, 6+i, *[round(float(t[i]), 7) for t in
            (hw.KP, hw.KD, hw.EFFORT, hw.Q0, hw.SCALE)], hinges[i].get("range")] for i, name in enumerate(names)])
    doc += ["## 时间与保护", "",
            f"默认 `{cfg['physics_mode']}`，策略 {cfg['rates']['policy']} Hz，心跳 {cfg['rates']['heartbeat']} Hz。"
            f"手动速度命令限幅 {cfg['velocity']['limit']}，依次为前向、横向及偏航。",
            "训练每 20 ms 执行 4 个 5 ms 物理子步。deploy_v1 在启用随机化时抽取 0～4 子步延迟，前 lag 步沿用上一目标。",
            "来源为 box_carry.py::task_robot、dr.py 的 torch.randint 与 env.py::TrackingSim.step_core。layer2_structural 的世界模型还接收上一动作。",
            "显式 PD 每 2 ms 求 Kp(q_des−q) + Kd(dq_des−dq) + τ_ff 并裁至 ±EFFORT。200 Hz 模式用隐式驱动。部署未据此设为随机 0～20 ms 延迟。",
            "策略历史单帧是关节偏差 29、关节速度 29、陀螺 3、投影重力 3、前动作 29。ONNX 返回动作，控制器生成 q_des。",
            f"看门狗 {safety['watchdog']} s，倾角阈值 {safety['tilt_deg']}°。任一关节未截幅请求比连续 {safety['torque_streak']} 次大于 {safety['torque_scale']} 触发保护。",
            "参见 deploy/controller/{safety,onnx_runner}.py、deploy/sim/{scene_builder,run_sim_loop}.py 和 configs/g1_box_carry_sim2sim.yaml。",
            "", "## 旧学生 8500 的验证集驻留", ""]
    r = source / "results/p56_v3"
    holds = jsonl(r / "val_hold.jsonl")
    check(len(holds) == 22, "hold cohort")
    doc += [f"results/p56_v3/val_hold.jsonl 中通过 {sum(h['pass_hold'] for h in holds)}/{len(holds)}。两种频率各 6 个静止片段加 5 个制动工况。提前退出保留实际时长。",
            "tools/eval_v3_stability.py 要求 180 s 完整窗口、峰值漂移 ≤ 5 cm、净偏航绝对值 ≤ 5°、双支撑 ≥ 99%，另检查滑降、脱手与负载保持。",
            "请求比为未截幅 PD 需求绝对值除以名义力矩上限。腕峰列取关节 20、21、27、28 的峰值，超限占比取同组中最大的单关节比例，门槛 ≥ 1。"]
    rows = []
    for h in sorted(holds, key=lambda x: (-x["hz"], x["case"])):
        ids = [20, 21, 27, 28]
        j = max(ids, key=lambda i: h["request_peak"][i])
        rows.append([h["hz"], Path(h["case"]).stem, h["duration"], h.get("peak_m", "—"),
                     h.get("net_deg", "—"), pct(h.get("ds")), pct(h.get("grip")), j,
                     h["request_peak"][j], pct(max(h["saturation_duty"][i] for i in ids)),
                     h["max_cmd_comp_drop_m"], h["max_dual_streak"], h["fault"] or "—", int(h["pass_hold"])])
    table(doc, "Hz 案例 秒 漂移m 偏航° 双支撑 双腕 峰值关节 腕峰 超限占比 滑降m 双脱手最长 故障 通过".split(), rows)
    doc += ["## 腕部实际力矩与接触力", "",
            "来自 results/p56_v3/torque.json 和 solid_torque.json，分别为旧桌板和实体桌板，各 517 个场景。统计两个手腕的 pitch 和 yaw。",
            "torque_audit.py 以 98% 有效上限统计任一关节饱和的子步，分别读取执行器与关节力。超速为任一绝对速度大于 22 rad/s 的子步数。",
            "事件指机器人对箱体净竖直力低于 1 N。仅对有 peak_normal_n 的恢复窗口统计法向力峰值，单位 N。低竖直力也可能出现在仍有接触时。"]
    table(doc, "文件 组 子步数 执行器饱和 关节饱和 超速 事件 峰值样本 P50 P95 最大 >150N".split(),
          [*torque(r / "torque.json"), *torque(r / "solid_torque.json")])
    doc += ["## 修复后短训学生 8900 的全验证集切片", "",
            "来源为 results/p56_v3_r2/paired/base.json。以下顺序与扰动审计 clips 完全相同。以片段为单位，和上述旧学生驻留测试分开。",
            "P 来自 unified_tasks。严格列按 tools/p56_results.py 计算。Y 再要求因果跟踪。01 列示抓持和起箱帧，负值表示未触发。",
            "02 与负重 05 列示最大滑降、最长连续双脱手和双脱手占比。空栏表示不适用。箱体误差单位 m。",
            "表中可对照 P 通过但严格失败的边缘样本与成功样本。检查 P 后仍须核对 unsafe 与 C_S2 或 S2。",
            "审计 JSON 的 table_volume_mode 保留 solid_column 字符串。carry_task.py::safety_summary 另写 table_geometry，本次为 "
            + base["safety_audit"]["table_geometry"] + "。请按实际几何和代码解释。"]
    w = base["unified_tasks"]["per_world"]
    rows = []
    for i, name in enumerate(base["eval_disturbance_audit"]["clips"]):
        group = groups[name]
        key = {"02": "C_S2", "loaded05": "S2"}.get(group)
        strict = w["P"][i] and not w["unsafe"][i] and (not key or w[key][i])
        rows.append([group, Path(name).name, int(w["P"][i]), int(w["unsafe"][i]), int(w[key][i]) if key else "",
                     int(strict), int(w["T_B"][i]), int(strict and w["T_B"][i]),
                     *(w[k][i] if group == "01" else "" for k in ("t_grip", "t_lift")),
                     *(w[k][i] if key else "" for k in ("max_cmd_comp_drop_m", "max_dual_streak", "dual_detach_fraction")),
                     fmt(w["box_pos_rmse_m"][i]) if group not in ("04", "empty05") else ""])
    table(doc, "组 片段 P unsafe C_S2或S2 严格 T_B 严格Y 抓持 起箱 滑降m 双脱手最长 双脱手占比 箱位RMSE".split(), rows)
    return doc


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True, help="Full checkout with logs and results")
    source = cli.parse_args().source.resolve(strict=True)
    torch.set_num_threads(2)
    yml, checks = manifest(source)
    stream, md, data, args = telemetry(source / "logs", checks["fold0_teacher_snapshot"]["iteration"])
    doc, base, groups = paired(source / "results")
    check(base["iteration"] == checks["paired_student"]["iteration"], "student snapshot")
    doc = summary(source, doc, data, args, checks)
    hwdoc = hardware(source, base, groups)
    output = {
        "01_fix_verification_summary.md": "\n".join(doc) + "\n",
        "02_training_telemetry_sampled.csv": stream,
        "02_training_telemetry_sampled.md": "\n".join(md).rstrip() + "\n",
        "03_checkpoint_and_onnx_manifest.yaml": yml,
        "04_eval_rollout_and_hardware_spec.md": "\n".join(hwdoc).rstrip() + "\n",
    }
    dest = ROOT / "ai_review_evidence"
    check(not dest.is_symlink(), "refuse symlink destination")
    dest.mkdir(exist_ok=True)
    for name, contents in output.items():
        check(len(contents.encode()) < 500_000, name)
        check(not (dest / name).is_symlink(), name)
    for name, contents in output.items():
        import tempfile
        with tempfile.NamedTemporaryFile(dir=dest, mode="w", encoding="utf-8", delete=False) as tmp:
            tmp.write(contents)
        Path(tmp.name).replace(dest / name)
        print(name, len(contents.encode()), "bytes", len(contents.splitlines()), "lines")


if __name__ == "__main__":
    main()
