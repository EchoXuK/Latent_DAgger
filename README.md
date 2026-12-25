# Latent_DAgger · Unitree G1 人形机器人搬箱与全身控制

基于 **BlinkMimic + MuJoCo Warp + PyTorch** 构建的 Unitree G1（29 DoF）全身运动控制与视觉运动蒸馏框架。部署部分仅用于仿真。

1. **一阶段特权教师（`teacher_joint16_v2_s0`）**：16 态双手/双脚联合接触模式世界模型 + 结构性动作延迟 + 腕部 PD / 抓持保持奖励。
2. **二阶段共享 Actor 交替 Latent DAgger 学生（`alternating_p2_deploy_v2_r3_s0`）**：仅依赖 10 帧本体感知历史（93D）、躯干深度图（`18×32`）与 `10D` 因果指令（速度 + 四模态 + 姿态引导），经多阶段联合微调得到收官权重 `ckpt_008500.pt`。
3. **SONIC 范式 `deploy/` Sim2Sim 部署栈**：零 PyTorch / 零训练代码依赖（`ONNXRuntime` + `CPU MuJoCo`），支持虚拟龙门架悬挂启动/放绳/重吊、键盘状态机遥控、500 Hz 显式 PD 控制、双进程 TCP/Unix 通信及 `O` 键全局硬急停。

---

## 一、 核心评估结果（收官学生 `ckpt_008500.pt`）

### 1.1 全量 `1,062` 条轨迹离线闭环评测（`nonfinite = 0`，指令饱和 `0 / 6,634,620` 步）

| 评测工况 | 物理完成率 (`Legacy P`) | 安全存活率 (`Safety`) | 物理存活率 | 因果指令跟踪 (`T_B`) | 全局参考跟踪 (`T_A`) | 统一准则 (`Unified P / Y`) | 搬运持续接触率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clean** | **94.54%** (1004/1062) | **97.36%** (28 败) | 97.65% | **93.13%** (989) | 77.12% | **83.05% / 80.70%** | **99.18%** |
| **Deploy DR + Clutter** | **87.57%** (930/1062) | **93.41%** (70 败) | 94.44% | **87.19%** (926) | 66.48% | **70.90% / 66.76%** | **98.26%** |
| **Deploy Calibrated G1** | **88.98%** (945/1062) | **94.44%** (59 败) | 95.39% | **88.32%** (938) | 68.36% | **73.35% / 69.30%** | **98.32%** |

> 评测启用 `--student_local_term_stages 02,04` 训练口径（`02_carry_move` 与 `04_locomotion` 使用因果局部速度指令），详细分阶段与逐条记录见 [summary.csv](logs/alternating_p2_deploy_v2_r3_s0/offline_1062/summary.csv) 及同目录下 `008500_*.json`。

**分阶段表现（`deploy_cal_g1`）**

| 子任务 (`n`) | `Legacy P` | `Unified P` | `T_B` | 说明 |
| :--- | :---: | :---: | :---: | :--- |
| `01_approach_lift` (`156`) | 67.95% (106) | 65.4% | 62.8% | 起箱后倾覆极少 |
| `02_carry_move` (`501`) | 94.61% (474) | 62.5% | **98.0%** | 8/501 硬失败，169/501 标记为 `unsafe` |
| `03_lower_place` (`343`) | 91.25% (313) | 90.7% | 88.6% | 全程 `0` 次 `unsafe` / `hard_failure` |
| `04_locomotion` (`30`) | **100.0%** (30) | **100.0%** | 50.0% | 零跌倒满分存活 |
| `05_zero_stand` (`32`) | 68.75% (22) | 71.9% (23) | 93.8% | 按 `P` 统计，空载 16/16、负载 7/16 |

### 1.2 历史 `500 Hz` Sim2Sim 部署验证（`deploy/models/g1_student_8500.onnx`）

- **历史 `full_cycle` 自动闭环（旧仿真真值规划器，V3 未标定时关闭）**（`hardware_500hz`、`table_carry`、`20×20×20 cm / 2.0 kg` 箱体）：零摔倒、零非有限值。`approach_lift` 双手抓箱净抬升 **+0.291 m**（`0.530 → 0.821 m`），`carry_move` 全程 **1500/1500 步（100%）** 双腕稳固夹持（最大倾角 `4.5°`）。

---

## 二、 发布权重与下载校验（Git LFS，合计 ~347 MB）

| 文件 | 大小 | 用途 |
| :--- | :---: | :--- |
| [logs/teacher_joint16_v2_s0/full_I008000.pt](logs/teacher_joint16_v2_s0/full_I008000.pt) | 213 MB | 一阶段 Joint16 v2 特权教师完整检查点（含 WM / Critic / 优化器，可直接用于重新蒸馏） |
| [logs/alternating_p2_deploy_v2_r3_s0/ckpt_008500.pt](logs/alternating_p2_deploy_v2_r3_s0/ckpt_008500.pt) | 95 MB | 二阶段 Stage 3 收官学生 EMA 权重（离线全量评估与 ONNX 导出源） |
| [deploy/models/g1_student_8500.onnx](deploy/models/g1_student_8500.onnx) | 39 MB | 原始两输出图，仅用于离线校验 |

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
# 1. 单终端搬箱交互（默认 table_carry，500 Hz 显式 PD）
bash deploy/deploy.sh sim --transport inproc --input-type keyboard

# 2. 空地自由行走试手感（按 ] 等 2s 自动激活 -> 按 9 放绳 -> 确认松绳后 WASDQE/X）
bash deploy/deploy.sh sim --transport inproc --scene empty --auto-engage --input-type keyboard

# 3. SONIC 标准双终端隔离模式（TCP）
.venv/bin/python -m deploy.sim.run_sim_loop --transport tcp --endpoint tcp://127.0.0.1:8765
bash deploy/deploy.sh sim --transport tcp --endpoint tcp://127.0.0.1:8765 --input-type keyboard

# 4. 运行部署栈 25 项回归与闭环测试
.venv/bin/python -m unittest deploy.tests.test_deploy_sim2sim -v
```

### 3.3 离线 1,062 条轨迹评测

两份检查点均保留了训练机的动作库路径。换机器或目录后，使用 `--motion_dir` 指定仓库中的动作库。

```bash
mkdir -p results
PYTHONPATH=src .venv/bin/python -u -m blinkmimic.evaluate \
  --run_dir logs/alternating_p2_deploy_v2_r3_s0 \
  --ckpt logs/alternating_p2_deploy_v2_r3_s0/ckpt_008500.pt \
  --motion_dir box_carry_three_stage_v2/augmented_zero_stand_v2 \
  --eval_branch student --eval_split all --seed 0 --repeats 1 --pair_details \
  --dr_from self --eval_clutter --eval_sensor_profile deploy_cal_g1 \
  --output results/student_8500_deploy_cal_g1.json
```

### 3.4 启动训练

教师脚本要求已配置 `trainreg` 并使用独立的输出目录。如直接用随仓库发布的教师训练学生，可跳过教师训练。请将 GPU 编号替换为可用设备。

```bash
# 一阶段 Joint16 v2 教师，输出到新的目录，避免覆盖发布权重
GPU_ID=0 OUT_DIR=logs/teacher_joint16_v2_repro trainreg run -- bash scripts/train_teacher_joint16_v2.sh --confirm-registered

# 二阶段学生示例，使用发布的教师和最后一段训练的超参数
CUDA_VISIBLE_DEVICES=0 bash scripts/train.sh logs/repro_student \
  --preset alternating_p2_deploy_v2 \
  --teacher_ckpt logs/teacher_joint16_v2_s0/full_I008000.pt \
  --buffer_steps 160 --gate_chunk_envs 192 \
  --tracking_gate_min 0.62 --anchor_weight 0.35
```

原始学生训练经历了两次续训。首次续训将 `buffer_steps` 从 320 改为 160、`gate_chunk_envs` 从 512 改为 192。第二次续训将 `tracking_gate_min` 从 0.70 改为 0.62、`anchor_weight` 从 0.20 改为 0.35。各段配置见 [初始训练](logs/alternating_p2_deploy_v2_s0/args.json)、[第一次续训](logs/alternating_p2_deploy_v2_r2_s0/args.json) 和 [第二次续训](logs/alternating_p2_deploy_v2_r3_s0/args.json)。仓库只发布表中列出的检查点。

### 3.5 V3 训练和回归

`direct_body_p2_deploy_v3` 与 `alternating_p2_deploy_v3` 默认启用 P1～P6。主折使用 `scripts/parent_folds_v3.json` 的第 0 折。切换折时，教师与学生须使用相同的 `--fold`，旧版对照可用 `_v3_p12` 或 `_v3_p34` 预设。父组隔离、短训和发布门控见 [P5/P6 审计与验证](docs/P5_P6_V3_审计与验证.md)。V3 的起箱事件、双评分、Joint16 与感知导出见 [P3/P4 审计与验证](docs/P3_P4_V3_审计与验证.md)。旧检查点须显式迁移到新文件，轻量权重只能推理。迁移不会补出训练经验或传感器标定。

```bash
PYTHONPATH=src:. .venv/bin/python tools/migrate_v3.py "$SOURCE" "$NEW_FILE"
```

[P1/P2 实现说明与验证记录](docs/P1_P2_V3_审计与验证.md)列出了新增配置、足底与镜像测试、旧权重全库复测及双频 180 秒闭环结果。原始检查点和两输出 ONNX 保留。当前 Sim2Sim 默认使用单独导出的四输出 `deploy/models/g1_student_8500_v3.onnx`，仍为原 8500 权重。该模型未通过 V3 长驻留门控。

```bash
# 教师冒烟。正式训练使用 MODE=train 和新的 OUT_DIR
GPU_ID=0 MODE=smoke OUT_DIR=logs/teacher_joint16_v3_smoke trainreg run -- \
  bash scripts/train_teacher_joint16_v3.sh --confirm-registered

# 学生正式训练使用已完成的 V3 教师，默认教师正式训练目录为 logs/teacher_joint16_v3_s0
CUDA_VISIBLE_DEVICES=0 PYTHON=.venv/bin/python trainreg run -- \
  bash scripts/train.sh logs/alternating_v3_s0 --preset alternating_p2_deploy_v3 \
  --teacher_ckpt logs/teacher_joint16_v3_s0/full_I008000.pt

# 新增回归与发布学生的雅可比诊断
export PYTHONPATH=src:.
.venv/bin/python -m unittest tools.test_v3 tools.test_v3_carry tools.test_v3_p56 -v
.venv/bin/python tools/audit_v3_equivariance.py
```

---

## 四、 仓库结构

```text
Latent_DAgger/
├── src/blinkmimic/                   # 核心训练、世界模型、Latent DAgger、规划器与评测代码
├── deploy/                           # SONIC 范式 Sim2Sim 部署栈（export/protocol/sim/controller/tests）
├── scripts/                          # 核心训练脚本与预设 (train.sh / presets.sh / train_teacher_joint16_v2.sh)
├── tools/                            # 数据准备、导出、评测、渲染与核心回归测试
├── data/                             # Unitree G1 URDF/MJCF 与网格资产（g1_description / g1_carry）
├── box_carry_three_stage_v2/         # 参考动作库（augmented/ + augmented_zero_stand_v2/）
├── logs/                             # 本次实验训练日志、配置、8500 步评测结果与两份发布权重
├── docs/                             # 全栈深度审计与修复优化方案 HTML 及静态资源
└── SHA256SUMS                        # 3 个发布 LFS 模型文件校验和
```

- 详细部署说明：[deploy/README.md](deploy/README.md)
- 全栈审计与修复方案：[docs/Latent_DAgger_师生全栈深度审计与修复优化方案.html](docs/Latent_DAgger_师生全栈深度审计与修复优化方案.html)
- 历史版本（旧版 Model B / Model A / 三路潜变量快照）保留在 Git 历史提交 `c818047` / `88ff302` / `7de0d29` 中，可按需检出。
- 原项目说明与第三方声明：[README.blinkmimic.md](README.blinkmimic.md) · [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) · [LICENSE](LICENSE)
