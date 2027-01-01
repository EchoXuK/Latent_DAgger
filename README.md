# Latent_DAgger · Unitree G1 人形机器人搬箱与全身控制

基于 **BlinkMimic + MuJoCo Warp + PyTorch** 构建的 Unitree G1（29 DoF）全身运动控制与视觉运动蒸馏框架。部署部分仅用于仿真。

当前发布版本为 **Joint16 v4**（保留完整 **Joint16 v3** 与 **Joint16 v2** 基线权重与日志）：

1. **一阶段特权教师（`v4_teacher_s0`）**：16 态双手/双脚联合接触模式世界模型 + `wm_joint_prior_head` + `wm_table_meta` + 全阶段步态（`v4_all_stage_gait`）+ 余量桌碰约束（`v4_table_clearance`，`5 mm / 3 mm`）+ Critic Polyak 目标网络 + 结构性动作延迟 + **新 G1 Option-A 激进力矩/PD** + **Orbbec Gemini 335（35° 下倾）深度相机**（稳态快照 `full_I003500.pt`）。
2. **二/三阶段共享 Actor 交替 Latent DAgger 学生（`v4_student_s1`）**：在 V3 基础上合入因果 Critic（`v4_causal_critic`）、分层起点采样（`v4_stratified_starts`）、Stage 3 物理重置与训练期域随机化（`stage3_phys_reset` + `v4_train_dr`）及零指令静止姿态约束（`v4_idle_posture`，消除静止抱胸退化与前倾），优选收官权重 `ckpt_009450.pt`。
3. **SONIC 范式 `deploy/` Sim2Sim 部署栈**：零 PyTorch / 零训练代码依赖（`ONNXRuntime` + `CPU MuJoCo`），默认加载 `deploy/models/g1_student_v4_9450.onnx`，新增接近自动停步门控（`approach_stop_range_m = 0.38`），支持虚拟龙门架悬挂启动/放绳/重吊、零指令双足运动学锁锚（`zero_lock`）、键盘状态机遥控、500 Hz 显式 PD 控制、双进程 TCP/Unix 通信及 `O` 键全局硬急停。

---

## 一、 核心评估结果（Joint16 v4 首选学生 `ckpt_009450.pt`）

### 1.1 全量 `1,062` 条轨迹离线闭环评测（`nonfinite = 0`）

| 评测工况 | 物理完成率 (`Legacy P`) | 不摔倒安全存活（自碰/桌碰未摔倒） | 严格物理存活 (`psurv`) | 严格安全存活 (`Safety`) | 搬运持续接触率 | 桌碰率 (`>1 cm`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clean** | **88.14%** (936/1062) | **99.72%** (1059/1062) | **96.99%** | **96.52%** (37 败) | **99.00%** | **4.90%** (52) |
| **Deploy Calibrated G1 + Clutter** | **82.77%** (879/1062) | **99.44%** (1056/1062) | **94.07%** | **93.41%** (70 败) | **98.12%** | **7.25%** (77) |
| **Deploy 因果规划闭环 (`Scheme B`)** | **82.96%** (881/1062) | **98.31%** (1044/1062) | **94.54%** | **93.97%** | **98.17%** | **6.40%** (68) |
| **Depth Stress（极端噪声/空洞/杂波）** | 68.83% (731/1062) | — | 85.22% | 84.37% | 97.25% | 3.20% (34) |

> 完整对比（含 `ckpt_007950 / 008950 / 009450`）见 [logs/v4_student_s1/offline_1062/summary.csv](logs/v4_student_s1/offline_1062/summary.csv) 及同目录下 `009450_*.json`。相比 V3 `ckpt_007985.pt`，V4 `ckpt_009450.pt` 在 `Clean` 与 `Deploy+Clutter` 上将严格安全存活率提升至 `96.52% / 93.41%`、桌碰率分别下降 **-24.6%（69→52） / -12.5%（88→77）**、`loaded05` 提升至 **`11/16` / `9/16`**；但极端深度压力下 `01_approach_lift` 明显退化，后续由 V4.5/V4.6 视觉增强继续优化。

**历史基线 Joint16 v3 首选学生 `ckpt_007985.pt`（保留于仓库）**

| 评测工况 | 物理完成率 (`Legacy P`) | 安全存活率 (`Safety`) | 因果指令跟踪 (`T_B`) | 全局参考跟踪 (`T_A`) | 统一准则 (`Unified P / Y`) | 搬运持续接触率 | 桌碰率 (`>1 cm`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clean** | **89.74%** (953/1062) | **95.39%** (49 败) | **86.06%** (914) | 59.51% | **76.65% / 72.03%** | **98.87%** | 6.50% (69) |
| **Deploy Calibrated G1** | **84.46%** (897/1062) | **92.94%** (75 败) | **81.54%** (866) | 52.45% | **68.93% / 62.90%** | **98.27%** | 8.29% (88) |

> 完整对比（含 `ckpt_005600 / 007068 / 007985 / 008500`）见 [logs/alternating_p2_deploy_v3_s1/offline_1062/summary.csv](logs/alternating_p2_deploy_v3_s1/offline_1062/summary.csv) 及同目录下 `007985_*.json`。
> 历史基线 `v2_r3_s0`（旧相机 / 旧力矩 / 旧桌面口径，`deploy_cal_g1`：`Legacy P=88.98%`, `Safety=94.44%`, `Unified Y=69.30%`, `carry=98.32%`）完整保留于 [logs/alternating_p2_deploy_v2_r3_s0/offline_1062/summary.csv](logs/alternating_p2_deploy_v2_r3_s0/offline_1062/summary.csv)。

**V4 `ckpt_009450.pt` 分阶段表现（`deploy_cal_g1 + clutter`）**

| 子任务 (`n`) | `Legacy P` | `Unified P` | `T_B` | `Unified Y` | 说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `01_approach_lift` (`156`) | **65.4%** (102) | 64.1% (100) | 60.9% (95) | 59.6% (93) | 不摔倒存活 `98.1%` |
| `02_carry_move` (`501`) | **94.4%** (473) | 53.3% (267) | **95.8%** (480) | 53.1% (266) | 全程 `0` 桌碰，连续接触率 **98.12%** |
| `03_lower_place` (`343`) | **72.6%** (249) | 67.1% (230) | 71.1% (244) | 59.8% (205) | 新刚体桌面 + 立柱下 38 条存在 `>1 cm` 桌碰 |
| `04_locomotion` (`30`) | **100.0%** (30) | 100.0% (30) | 50.0% (15) | 50.0% (15) | 不摔倒存活 **100%** |
| `05_zero_stand` (`32`) | **78.1%** (25) | 78.1% (25) | 3.1% (1) | 3.1% (1) | `empty05` `16/16` 全通；`loaded05` **`9/16`**；不摔倒存活 **100%** |

### 1.2 `500 Hz` Sim2Sim 部署验证（`deploy/models/g1_student_v4_9450.onnx`）

- **ONNX 导出一致性**：64 组 FP32 随机输入最大绝对误差 `actions = 2.26e-6`、`latent_z_b = 3.43e-6`，单核 CPU 推理中位耗时 **`3.22 ms`**（均值 `4.20 ms`）。
- **`empty_stand` 实测**（`falls = 0`、`nonfinite = 0`、`fault = null`）：吊架放绳触地平稳，**`settle_time_s = 0.20 s`**、**`brake_m = 0.0127 m`**、**`brake_deg = 0.14°`**、**`drift_m = 0.0264 m`**、**`drift_deg = 1.60°`**、**`rms_mps = 0.00035 m/s`**、**`zero_lock` 锁锚 `9.70 s`**，彻底消除 V3 静止抱胸与前倾（躯干倾角 `15.64° → 1.14°`，手臂静姿 RMS `0.883 → 0.183 rad`）。
- **`full_cycle` 自动闭环**（`hardware_500hz`、`table_carry`、`20×20×20 cm / 2.0 kg` 箱体，含 `approach_stop_range_m = 0.38`）：零摔倒、零非有限值、`fault = null`、`estop_latency_ms = 0.0`。`approach_lift` 双手抓箱净抬升 **+0.271 m**（最高 **`0.801 m`**，双腕同时接触 `901` 步）；`carry_move` 双腕稳固夹持 **`1463/1500` 步（97.5%）**（最高 **`0.820 m`**，最大倾角 `8.7°`）；`lower_place` 全程 **`1750/1750` 步（100%）** 受控下降至 `0.702 m`。
- **任务级 26 场景专项验证**（17 项任务 + 9 档全向速度扫描）：**`26/26 = 100%` 零摔倒/零故障**，1/2/3 kg 搬运、持箱转向、持箱受 5 N·s 侧推全部闭环完成；已知限制为低速/原地转向存在死区（`vx ≤ 0.4`、`vy = +0.5`、`wz = ±0.9` 不迈步）且 2~3 kg 持箱时双臂有轻微高频抖动。

---

## 二、 发布权重与下载校验（Git LFS）

**当前推荐：Joint16 v4（~134 MB，教师 215 MB 权重未纳入 LFS）**

| 文件 | 大小 | 用途 |
| :--- | :---: | :--- |
| [logs/v4_student_s1/ckpt_009450.pt](logs/v4_student_s1/ckpt_009450.pt) | 95 MB | 二/三阶段 Stage 3 优选学生 EMA 权重（离线全量评估与 ONNX 导出源） |
| [deploy/models/g1_student_v4_9450.onnx](deploy/models/g1_student_v4_9450.onnx) | 39 MB | 导出的 FP32 自描述学生策略 ONNX（默认驱动 `deploy/` Sim2Sim） |

> V4 教师完整训练日志与参数配置保留于 [logs/v4_teacher_s0/](logs/v4_teacher_s0/)（其 215 MB 权重 `full_I003500.pt` 未上传 Git LFS，可按 `scripts/train_teacher_v4.sh` 复现）。

**保留基线：Joint16 v3（~347 MB）**

| 文件 | 大小 | 用途 |
| :--- | :---: | :--- |
| [logs/teacher_joint16_v3_s1/full_I003500.pt](logs/teacher_joint16_v3_s1/full_I003500.pt) | 213 MB | 一阶段 Joint16 v3 特权教师完整检查点 |
| [logs/alternating_p2_deploy_v3_s1/ckpt_007985.pt](logs/alternating_p2_deploy_v3_s1/ckpt_007985.pt) | 95 MB | 二/三阶段 Joint16 v3 优选学生 EMA 权重 |
| [deploy/models/g1_student_v3_7985.onnx](deploy/models/g1_student_v3_7985.onnx) | 39 MB | 历史 Joint16 v3 学生策略 ONNX |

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
# 1. 单终端搬箱交互（默认加载 g1_student_v4_9450.onnx，table_carry，500 Hz 显式 PD）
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
  --run_dir logs/v4_student_s1 \
  --ckpt logs/v4_student_s1/ckpt_009450.pt \
  --motion_dir box_carry_three_stage_v2/augmented_zero_stand_v2 \
  --eval_branch student --eval_split all --seed 0 --repeats 1 --pair_details \
  --dr_from self --eval_clutter --eval_sensor_profile deploy_cal_g1 \
  --output results/student_v4_9450_deploy_cal_g1.json
```

### 3.4 启动训练

训练脚本要求已配置 `trainreg` 并使用独立的输出目录。如直接用随仓库发布的教师训练学生，可跳过教师训练。请将 GPU 编号替换为可用设备。

```bash
# 一阶段 Joint16 v4 教师（新 G1 Option-A 力矩 + Gemini 335 35° + 全阶段步态 + 余量桌碰 + Critic Polyak）
GPU_ID=0 OUT_DIR=logs/v4_teacher_repro trainreg run -- bash scripts/train_teacher_v4.sh --confirm-registered

# 二/三阶段 Joint16 v4 学生（默认复用 logs/v4_teacher_s0/full_I003500.pt）
GPU_ID=0 OUT_DIR=logs/v4_student_repro TEACHER_CKPT=logs/v4_teacher_s0/full_I003500.pt \
  trainreg run -- bash scripts/train_student_v4.sh --confirm-registered

# 历史 v3 脚本仍保留：scripts/train_teacher_joint16_v3.sh / scripts/train_student_v3.sh
```

历史 `v2` 基线训练配置与说明仍保留在 [logs/alternating_p2_deploy_v2_s0/args.json](logs/alternating_p2_deploy_v2_s0/args.json)、[r2](logs/alternating_p2_deploy_v2_r2_s0/args.json)、[r3](logs/alternating_p2_deploy_v2_r3_s0/args.json)；`v3` 训练配置见 [teacher_joint16_v3_s1/args.json](logs/teacher_joint16_v3_s1/args.json) 与 [alternating_p2_deploy_v3_s1/args.json](logs/alternating_p2_deploy_v3_s1/args.json)；`v4` 训练配置见 [v4_teacher_s0/args.json](logs/v4_teacher_s0/args.json) 与 [v4_student_s1/args.json](logs/v4_student_s1/args.json)。

---

## 四、 仓库结构

```text
Latent_DAgger/
├── src/blinkmimic/                   # 核心训练、世界模型、自碰/桌碰、Latent DAgger 与评测代码
├── src/g1_stand/                     # unified_v4 零指令静稳 ABCD 判据
├── deploy/                           # SONIC 范式 Sim2Sim 部署栈（export/protocol/sim/controller/tests）
├── scripts/                          # 训练脚本与预设 (train.sh / presets.sh / train_*_v4.sh / train_*_v3.sh)
├── tools/                            # 数据准备、导出、评测、渲染与核心回归测试
├── data/                             # Unitree G1 URDF/MJCF 与网格资产（含 Gemini 335 35° 支架）
├── box_carry_three_stage_v2/         # 参考动作库（augmented/ + augmented_zero_stand_v2/）
├── logs/                             # Joint16 v4 / v3 / v2 实验日志、配置、评测结果与发布权重
├── docs/                             # 全栈深度审计与修复优化方案 HTML 及静态资源
└── SHA256SUMS                        # 8 个发布 LFS 模型文件校验和（v4 学生/ONNX + v3 + v2）
```

- 详细部署说明：[deploy/README.md](deploy/README.md)
- 全栈审计与修复方案：[docs/Latent_DAgger_师生全栈深度审计与修复优化方案.html](docs/Latent_DAgger_师生全栈深度审计与修复优化方案.html)
- 历史版本（旧版 Model B / Model A / 三路潜变量快照）保留在 Git 历史提交 `2fa614d` / `c818047` / `88ff302` / `7de0d29` 中，可按需检出。
- 原项目说明与第三方声明：[README.blinkmimic.md](README.blinkmimic.md) · [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) · [LICENSE](LICENSE)
