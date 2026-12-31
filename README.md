# Latent_DAgger · Unitree G1 人形机器人搬箱与全身控制

基于 **BlinkMimic + MuJoCo Warp + PyTorch** 构建的 Unitree G1（29 DoF）全身运动控制与视觉运动蒸馏框架。部署部分仅用于仿真。

当前发布版本为 **Joint16 v3**（保留完整 **Joint16 v2** 基线权重与日志）：

1. **一阶段特权教师（`teacher_joint16_v3_s1`）**：16 态双手/双脚联合接触模式世界模型 + 结构性动作延迟 + **新 G1 Option-A 激进力矩/PD** + **Orbbec Gemini 335（35° 下倾）深度相机** + **刚体桌面/中心立柱碰撞与可微 L3 自碰约束** + **SUGAR 步态**（选用未退化稳态快照 `full_I003500.pt`）。
2. **二/三阶段共享 Actor 交替 Latent DAgger 学生（`alternating_p2_deploy_v3_s1`）**：仅依赖 10 帧本体感知历史（93D）、躯干深度图（`18×32`，无裁剪 `depth_crop_pad=0`）与 `10D` 因果对齐指令（`cmd_causal_align` + `student_local_ref_reward` + `soft_dagger_domain_exit` + `critic_target` Polyak / AdamW + Stage 2 Rung 2+ 零指令解耦），全量 1,062 条轨迹与 500 Hz Sim2Sim 闭环综合优选 `ckpt_007985.pt`。
3. **SONIC 范式 `deploy/` Sim2Sim 部署栈**：零 PyTorch / 零训练代码依赖（`ONNXRuntime` + `CPU MuJoCo`），默认加载 `deploy/models/g1_student_v3_7985.onnx`，支持虚拟龙门架悬挂启动/放绳/重吊、零指令双足运动学锁锚（`zero_lock`）、键盘状态机遥控、500 Hz 显式 PD 控制、双进程 TCP/Unix 通信及 `O` 键全局硬急停。

---

## 一、 核心评估结果（Joint16 v3 首选学生 `ckpt_007985.pt`）

### 1.1 全量 `1,062` 条轨迹离线闭环评测（`unified_v4` 新口径，`nonfinite = 0`，指令饱和 `0.000%`）

| 评测工况 | 物理完成率 (`Legacy P`) | 安全存活率 (`Safety`) | 因果指令跟踪 (`T_B`) | 全局参考跟踪 (`T_A`) | 统一准则 (`Unified P / Y`) | 搬运持续接触率 | 桌碰率 (`>1 cm`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clean** | **89.74%** (953/1062) | **95.39%** (49 败) | **86.06%** (914) | 59.51% | **76.65% / 72.03%** | **98.87%** | 6.50% (69) |
| **Deploy Calibrated G1** | **84.46%** (897/1062) | **92.94%** (75 败) | **81.54%** (866) | 52.45% | **68.93% / 62.90%** | **98.27%** | 8.29% (88) |

> 完整对比（含 `ckpt_005600 / 007068 / 007985 / 008500`）见 [summary.csv](logs/alternating_p2_deploy_v3_s1/offline_1062/summary.csv) 及同目录下 `007985_*.json`。备选 `ckpt_008500.pt` 在 `02_carry_move`（`333/501`）与连续接触率（`98.39%`）略优，但 500 Hz Sim2Sim `full_cycle` 抓箱失败，故首选 `ckpt_007985.pt`。
> 历史基线 `v2_r3_s0`（旧相机 / 旧力矩 / 旧桌面口径，`deploy_cal_g1`：`Legacy P=88.98%`, `Safety=94.44%`, `Unified Y=69.30%`, `carry=98.32%`）完整保留于 [logs/alternating_p2_deploy_v2_r3_s0/offline_1062/summary.csv](logs/alternating_p2_deploy_v2_r3_s0/offline_1062/summary.csv)。

**分阶段表现（`ckpt_007985.pt`，`deploy_cal_g1`）**

| 子任务 (`n`) | `Unified P` | `T_B` | `Unified Y` | 说明 |
| :--- | :---: | :---: | :---: | :--- |
| `01_approach_lift` (`156`) | 64.7% (101) | 62.2% (97) | 59.6% (93) | 新 35° 下倾相机下接近起箱基本持平 `v2` |
| `02_carry_move` (`501`) | 63.3% (317) | **97.0%** (486) | 62.7% (314) | 全程 `0` 桌碰，连续接触率 **98.27%** |
| `03_lower_place` (`343`) | 77.0% (264) | 78.7% (270) | 72.6% (249) | 新刚体桌面 + 立柱下 39 条存在 `>1 cm` 桌碰 |
| `04_locomotion` (`30`) | 90.0% (27) | 43.3% (13) | 40.0% (12) | `physical_survival` 96.7% |
| `05_zero_stand` (`32`) | 71.9% (23) | 0.0% (0) | 0.0% (0) | `clean` 下 `A` 漂移 **0.85 cm**、`D` 满分 `4/4`；强 DR 噪声下卡在 `rms` / `unsettled` 与 `loaded05` 滑脱 |

### 1.2 `500 Hz` Sim2Sim 部署验证（`deploy/models/g1_student_v3_7985.onnx`）

- **ONNX 导出一致性**：64 组 FP32 随机输入最大绝对误差 `actions = 3.10e-6`、`latent_z_b = 2.21e-6`，单核 CPU 推理中位耗时 **`3.69 ms`**。
- **`full_cycle` 自动闭环**（`hardware_500hz`、`table_carry`、`20×20×20 cm / 2.0 kg` 箱体）：零摔倒、零非有限值、`fault = null`、`estop_latency_ms = 0.0`。`approach_lift` 双手抓箱净抬升 **+0.330 m**（最高 **`0.860 m`**，双腕同时接触 `1380` 步），`carry_move` 全程 **`1500/1500` 步（100%）** 双腕稳固夹持（最大倾角仅 **`1.8°`**），`lower_place` 全程 **`1750/1750` 步（100%）** 受控下降至 `0.731 m`。
- **`empty_stand` 说明**（`falls = 0`、`nonfinite = 0`）：吊架放绳触地瞬态会向前迈出约半步刹停（`brake_m = 0.514 m`、`tilt_max_rad = 0.479`、`settle_time_s = 1.04 s`、`drift_deg = 3.71°`，故严格 `unified_v4` `stand.passed = false`）；随后 `zero_lock` 稳定锁锚 **`8.678 s`**，停稳后位置漂移仅 **`1.53 cm`**、速度抖动 **`0.00083 m/s`**。

---

## 二、 发布权重与下载校验（Git LFS）

**当前推荐：Joint16 v3（~347 MB）**

| 文件 | 大小 | 用途 |
| :--- | :---: | :--- |
| [logs/teacher_joint16_v3_s1/full_I003500.pt](logs/teacher_joint16_v3_s1/full_I003500.pt) | 213 MB | 一阶段 Joint16 v3 特权教师完整检查点（未退化稳态快照，可直接用于重新蒸馏） |
| [logs/alternating_p2_deploy_v3_s1/ckpt_007985.pt](logs/alternating_p2_deploy_v3_s1/ckpt_007985.pt) | 95 MB | 二/三阶段 Stage 3 优选学生 EMA 权重（离线全量评估与 ONNX 导出源） |
| [deploy/models/g1_student_v3_7985.onnx](deploy/models/g1_student_v3_7985.onnx) | 39 MB | 导出的 FP32 自描述学生策略 ONNX（默认驱动 `deploy/` Sim2Sim） |

**保留基线：Joint16 v2（~347 MB）**

| 文件 | 大小 | 用途 |
| :--- | :---: | :--- |
| [logs/teacher_joint16_v2_s0/full_I008000.pt](logs/teacher_joint16_v2_s0/full_I008000.pt) | 213 MB | 历史 Joint16 v2 特权教师完整检查点 |
| [logs/alternating_p2_deploy_v2_r3_s0/ckpt_008500.pt](logs/alternating_p2_deploy_v2_r3_s0/ckpt_008500.pt) | 95 MB | 历史 Joint16 v2 收官学生 EMA 权重 |
| [deploy/models/g1_student_8500.onnx](deploy/models/g1_student_8500.onnx) | 39 MB | 历史 Joint16 v2 学生策略 ONNX |

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone git@github.com:EchoXuK/Latent_DAgger.git
cd Latent_DAgger
git lfs install --local
git lfs pull
sha256sum -c SHA256SUMS
```

---

## 三、 快速开始

### 3.1 环境安装

已验证的环境为 Linux x86_64、Python 3.12、PyTorch `2.10.0+cu128`、torchvision `0.25.0+cu128`、mjlab `1.6.0`、MuJoCo / mujoco-warp `3.11.0`、warp-lang `1.14.0`、numpy `2.4.2`、pyyaml `6.0.3`、onnx `1.20.1`、onnxruntime `1.24.2`。

```bash
uv sync --locked --python 3.12
```

### 3.2 `deploy/` Sim2Sim 交互与无头验证

```bash
# 1. 单终端搬箱交互（默认加载 g1_student_v3_7985.onnx，table_carry，500 Hz 显式 PD）
bash deploy/deploy.sh sim --transport inproc --input-type keyboard

# 2. 空地自由行走试手感（按 ] 等 2s 自动激活 -> 按 9 放绳 -> SLACK 后 WASDQE/X）
bash deploy/deploy.sh sim --transport inproc --scene empty --auto-engage --input-type keyboard

# 3. SONIC 标准双终端隔离模式（TCP）
.venv/bin/python -m deploy.sim.run_sim_loop --transport tcp --endpoint tcp://127.0.0.1:8765
bash deploy/deploy.sh sim --transport tcp --endpoint tcp://127.0.0.1:8765 --input-type keyboard

# 4. 运行部署栈回归与闭环测试
.venv/bin/python -m unittest deploy.tests.test_deploy_sim2sim -v
```

### 3.3 离线 1,062 条轨迹评测

检查点保留了训练机的动作库路径。换机器或目录后，使用 `--motion_dir` 指定仓库中的动作库。

```bash
mkdir -p results
PYTHONPATH=src .venv/bin/python -u -m blinkmimic.evaluate \
  --run_dir logs/alternating_p2_deploy_v3_s1 \
  --ckpt logs/alternating_p2_deploy_v3_s1/ckpt_007985.pt \
  --motion_dir box_carry_three_stage_v2/augmented_zero_stand_v2 \
  --eval_branch student --eval_split all --seed 0 --repeats 1 --pair_details \
  --dr_from self --eval_clutter --eval_sensor_profile deploy_cal_g1 \
  --output results/student_v3_7985_deploy_cal_g1.json
```

### 3.4 启动训练

训练脚本要求已配置 `trainreg` 并使用独立的输出目录。如直接用随仓库发布的教师训练学生，可跳过教师训练。请将 GPU 编号替换为可用设备。

```bash
# 一阶段 Joint16 v3 教师（新 G1 Option-A 力矩 + Gemini 335 35° + 自碰/桌碰惩罚）
GPU_ID=0 OUT_DIR=logs/teacher_joint16_v3_repro trainreg run -- bash scripts/train_teacher_joint16_v3.sh --confirm-registered

# 二/三阶段 Joint16 v3 学生（默认复用 full_I003500.pt；48G 共享卡建议追加 --carry_nconmax 128）
GPU_ID=0 OUT_DIR=logs/alternating_p2_deploy_v3_repro TEACHER_CKPT=logs/teacher_joint16_v3_s1/full_I003500.pt \
  trainreg run -- bash scripts/train_student_v3.sh --confirm-registered
```

历史 `v2` 基线训练配置与说明仍保留在 [logs/alternating_p2_deploy_v2_s0/args.json](logs/alternating_p2_deploy_v2_s0/args.json)、[r2](logs/alternating_p2_deploy_v2_r2_s0/args.json)、[r3](logs/alternating_p2_deploy_v2_r3_s0/args.json)；`v3` 训练配置见 [teacher_joint16_v3_s1/args.json](logs/teacher_joint16_v3_s1/args.json) 与 [alternating_p2_deploy_v3_s1/args.json](logs/alternating_p2_deploy_v3_s1/args.json)。

---

## 四、 仓库结构

```text
Latent_DAgger/
├── src/blinkmimic/                   # 核心训练、世界模型、自碰/桌碰、Latent DAgger 与评测代码
├── src/g1_stand/                     # unified_v4 零指令静稳 ABCD 判据
├── deploy/                           # SONIC 范式 Sim2Sim 部署栈（export/protocol/sim/controller/tests）
├── scripts/                          # 训练脚本与预设 (train.sh / presets.sh / train_*_v3.sh)
├── tools/                            # 数据准备、导出、评测、渲染与核心回归测试
├── data/                             # Unitree G1 URDF/MJCF 与网格资产（含 Gemini 335 35° 支架）
├── box_carry_three_stage_v2/         # 参考动作库（augmented/ + augmented_zero_stand_v2/）
├── logs/                             # Joint16 v3 与 v2 实验日志、配置、评测结果与发布权重
├── docs/                             # 全栈深度审计与修复优化方案 HTML 及静态资源
└── SHA256SUMS                        # 6 个发布 LFS 模型文件校验和（v3 + v2）
```

- 详细部署说明：[deploy/README.md](deploy/README.md)
- 全栈审计与修复方案：[docs/Latent_DAgger_师生全栈深度审计与修复优化方案.html](docs/Latent_DAgger_师生全栈深度审计与修复优化方案.html)
- 历史版本（旧版 Model B / Model A / 三路潜变量快照）保留在 Git 历史提交 `2fa614d` / `c818047` / `88ff302` / `7de0d29` 中，可按需检出。
- 原项目说明与第三方声明：[README.blinkmimic.md](README.blinkmimic.md) · [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) · [LICENSE](LICENSE)
