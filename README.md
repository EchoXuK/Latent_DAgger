# Latent_DAgger · G1 搬箱与全身控制

## 12 月 16 日 · Model B 学生策略

学生策略以 10 帧本体历史、深度图和 10 维指令为输入。默认评估第 **7,704** 轮的 EMA 权重，对应[原始全库评估](logs/model_b_alternating_10d_2h_s0_20261216_1352/eval_student_full.json)中 **965/1,036** 条物理完成（93.15%）和 **846/1,036** 条严格跟踪成功（81.66%）。这是对训练参考库的闭环仿真结果。不同 GPU 和重复运行的通过条数可能有差异。

### 在新机器上运行

使用 Linux x86_64、支持 CUDA 12.8 和 BF16 的 NVIDIA 环境，预装 Git、Git LFS 和 uv。新机器需要对仓库有读取权限。以下命令只下载本次学生和教师所需的 5 个 LFS 文件，合计约 772 MB。G1 资产与参考动作已由 Git 跟踪。

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone git@github.com:EchoXuK/Latent_DAgger.git
cd Latent_DAgger
git lfs install --local
run=logs/model_b_alternating_10d_2h_s0_20261216_1352
git lfs pull --include="$run/*.pt,logs/direct_body_p2_2h_s0/last.pt"
uv sync --locked --python 3.12
bash scripts/model_b.sh verify
CUDA_VISIBLE_DEVICES=0 bash scripts/model_b.sh smoke
CUDA_VISIBLE_DEVICES=0 bash scripts/model_b.sh eval
```

- `verify` 在 CPU 上校验源码和权重的 SHA-256、动作清单、教师与学生参数，并让三份学生权重各执行一次前向推理。
- `smoke` 使用学生分支运行前 8 步，用于检查 GPU 仿真、深度渲染和控制链路。首次运行需要编译 Warp 内核。
- `eval` 从每条参考的起点进行全长评测。默认使用种子 0、一次重复、实时指令。结果写入 `results/model_b_7704_eval.json`。可以指定轮次和新的输出文件，例如 `bash scripts/model_b.sh eval 7276 results/recheck_7276.json`。
- 仅评估单份学生权重时，可用 `git lfs pull --include="$run/ckpt_007704.pt"` 替换上面的下载命令，跳过需要全套文件的 `verify`。直接使用 `blinkmimic.evaluate` 时请传入 `--eval_branch student`，默认分支是教师。

[依赖锁](uv.lock)以 Python 3.12、PyTorch 2.10.0+cu128、torchvision 0.25.0+cu128、mjlab 1.6.0、MuJoCo 和 mujoco-warp 3.11.0、warp-lang 1.14.0 为复现环境。训练与评测从仓库根目录执行，无需在旁边另建 mjlab 工程。开发机器的虚拟环境、SSH 密钥和代理配置不随项目分发。

### 从远端复测

在同一台服务器的独立目录中检出提交 `5464501`，重新下载五个 LFS 文件并核对 SHA-256。Python 3.12.14 环境按锁文件安装，直接使用 mjlab 1.6.0 发行包。用上面的 `eval` 命令评估第 7,704 轮学生策略，两次评估均使用种子 0。

| 记录 | 物理任务完成 | 严格跟踪通过 |
| --- | ---: | ---: |
| [原始评估](logs/model_b_alternating_10d_2h_s0_20261216_1352/eval_student_full.json) | 965 / 1,036（93.15%） | 846 / 1,036（81.66%） |
| [远端检出后复测](logs/model_b_alternating_10d_2h_s0_20261216_1352/eval_student_reproduction.json) | 965 / 1,036（93.15%） | 838 / 1,036（80.89%） |

严格跟踪中有 21 条从通过变为失败，13 条从失败变为通过。两份结果均保留逐条记录，单次复测无法确定变化原因。训练与续训只验证参数解析，未重新执行两小时训练。

### 选用哪份权重

| 权重 | 用途 | 选取依据 |
| --- | --- | --- |
| [ckpt_007704.pt](logs/model_b_alternating_10d_2h_s0_20261216_1352/ckpt_007704.pt) | 默认学生策略 | 与正式全库评估和 `last.pt` 的 EMA 一致 |
| [ckpt_007276.pt](logs/model_b_alternating_10d_2h_s0_20261216_1352/ckpt_007276.pt) | 比较严格跟踪 | 已重复测量的候选中，门控评测的严格通过均值最高，两次为 841 和 836 条 |
| [ckpt_005202.pt](logs/model_b_alternating_10d_2h_s0_20261216_1352/ckpt_005202.pt) | 比较物理完成 | 所测门控记录中单次物理完成最多，975 条，仅测一次 |
| [last.pt](logs/model_b_alternating_10d_2h_s0_20261216_1352/last.pt) | 续训 | 第 7,704 轮，保留在线策略、EMA、教师、世界模型、优化器和交替控制状态 |
| [P2 教师](logs/direct_body_p2_2h_s0/last.pt) | 重新蒸馏 | 第 11,861 轮，来自本次实际使用的教师运行 |

[跨轮次门控记录](logs/model_b_alternating_10d_2h_s0_20261216_1352/student_trend/checkpoint_results.csv)使用分批仿真。A、B 表示同一种子下的两次运行。正式评估使用 `blinkmimic.evaluate`，两套数据分开比较。历史扫描中其余轮次仅保留评测结果。审计里的同步反馈实验沿用原权重，未启用在默认评估中。

### 重新训练与续训

下面两个命令按需要任选其一。目标日志目录必须尚未创建。原始实验使用 4,096 个并行环境，种子为 0，训练上限 12,000 轮，两小时到时停在第 7,704 轮。不同设备的两小时预算可能对应不同轮数。

```bash
# 从归档的 P2 教师开始训练 Model B，限时两小时
CUDA_VISIBLE_DEVICES=0 bash scripts/model_b.sh train logs/new_model_b
# 从 Model B 的 last.pt 继续至原定 12,000 轮，沿用学习率进度
CUDA_VISIBLE_DEVICES=0 bash scripts/model_b.sh resume logs/resume_model_b
```

续训时检查点已累计约两小时，脚本移除了原来的两小时截止条件。仿真和采样会重新初始化，不保证逐步重现同一批轨迹。原始二进制检查点内的教师路径是训练机元数据。评估和续训读取内嵌参数，重新蒸馏使用仓库内的相对路径。[训练参数](logs/model_b_alternating_10d_2h_s0_20261216_1352/args.json)与文本日志中的本机路径已做相对化处理，二进制权重保持原样。

发布时修复了 [train.sh](scripts/train.sh) 读取续训指令维数时的 Python 引号错误。训练和评估算法保持原样。[训练启动时的脚本](logs/model_b_alternating_10d_2h_s0_20261216_1352/train.sh.original)与[原始哈希清单](logs/model_b_alternating_10d_2h_s0_20261216_1352/start.original.sha256)可用于核对这处修复。下方校验表针对发布版本。

### 数据、日志和复核材料

- [动作清单](box_carry_three_stage_v2/augmented/manifest.csv)包含 351,958 帧，50 Hz。抬箱 156 条、持箱移动 501 条、放箱 343 条、行走 30 条、起身 6 条。[G1 仿真资产](data/g1_carry/)
- [训练源码清单](logs/model_b_alternating_10d_2h_s0_20261216_1352/start.sha256) · [权重校验表](logs/model_b_alternating_10d_2h_s0_20261216_1352/SHA256SUMS) · [训练曲线数据](logs/model_b_alternating_10d_2h_s0_20261216_1352/train_log.csv) · [阶段切换记录](logs/model_b_alternating_10d_2h_s0_20261216_1352/alternating_gate.jsonl) · [交替控制指标](logs/model_b_alternating_10d_2h_s0_20261216_1352/alternating_metrics.csv) · [训练输出](logs/model_b_alternating_10d_2h_s0_20261216_1352/stdout.log)
- [学生跟踪审计](docs/model_b_audit/README.md) · [复现实验与统计](docs/model_b_audit/METHODS.md) · [逐条结果](docs/model_b_audit/clips.csv) · [原始测量](docs/model_b_audit/measurements.zip)
- 下方保留早期 Model A 的实验记录。若需对应的原版代码，可分别检出 `88ff302`（12 月 9 日）或 `7de0d29`（12 月 7 日）。

---

## 12 月 9 日 · 本体直连 A

本轮 G1 策略将十帧本体观测直接送入 actor，同时学习 64 维深度与 256 维参考＋特权表示。WM 使用带重要性权重的腕箱接触采样。训练种子为 0，4,096 个环境运行两小时，完成 13,087 次 actor 更新。代码采用训练启动时的快照。[训练参数](logs/direct_body_A_only_2h_s0/training/args.json) · [训练日志](logs/direct_body_A_only_2h_s0/training/train_log.csv) · [训练与评测报告](logs/direct_body_A_only_2h_s0/A两小时训练结果.md)

第 13,087 轮的末轮 EMA 是已评测的 16 个检查点中成绩最高的一份。评测种子 0、1 分别完成 994/1,036 和 991/1,036 段，搬运分别完成 481/501 和 482/501 段。部署文件与完整检查点保存相同的 EMA 权重，完整检查点还包含在线策略、WM、critic 和优化器状态。[部署权重](logs/direct_body_A_only_2h_s0/training/ckpt_013087.pt) · [完整检查点](logs/direct_body_A_only_2h_s0/training/last.pt) · [选模记录](logs/direct_body_A_only_2h_s0/stage_video_work/ranking/selection.json)

从仓库根目录校验权重并复现种子 0 的严格评测。

```bash
run=logs/direct_body_A_only_2h_s0/training
git lfs pull --include="$run/*.pt"
(cd "$run" && sha256sum -c SHA256SUMS)
PYTHONPATH=src .venv/bin/python -m blinkmimic.evaluate --run_dir "$run" \
  --ckpt "$run/ckpt_013087.pt" --pair_details --seed 0 --repeats 1 --output /tmp/direct_body_A_seed0.json
```

当次从头训练使用下列参数，输出写入新的运行目录。

```bash
PYTHON=.venv/bin/python OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=3 \
  bash scripts/train.sh logs/reproduce_direct_body_2h --task box_carry --policy_mode tri_latent \
  --tri_variant direct_body --seed 0 --num_envs 4096 --buffer_steps 320 --utd 0.4 --warmup_steps 64 \
  --wm_window 8 --wm_batch 2048 --wm_batches 5 --actor_updates 1 --critic_cadence actor \
  --pi_batch 2048 --horizon 32 --log_every 100 --iterations 100000 \
  --full_at_updates 8582 18828 100000 --ckpt_minutes 5 --rolling_full --max_hours 2
```

## 12 月 7 日 · 三路潜变量 A

本仓库保存了 G1 三路潜变量策略的两小时训练快照，包含训练与评估代码、G1 仿真资产、实际使用的五类参考动作、最优与末轮权重。配置为 `expanded` / `reencoded`，本体、视觉、参考与特权三路分别为 128、64、256 维。训练种子为 0，并行环境数为 8,192，每轮更新世界模型 10 次、actor 2 次。[训练参数](logs/box_carry_tri_expanded_reencoded_s0_2h/args.json) · [模型实现](src/blinkmimic/tri_latent.py) · [更新逻辑](src/blinkmimic/tri_training.py)

## 权重与闭环评估

每个评估种子均从每条参考动作的第一帧开始，在 1,036 条训练参考上各运行一次。“最优”按已做全量评估的检查点中种子 0 的完成条数选取。种子 1 是同一权重的重复评估。

| 权重 | 训练轮数 | 训练时间 | 种子 0 完成 | 种子 1 完成 | 用途 |
| --- | ---: | ---: | ---: | ---: | --- |
| [ckpt_004291.pt](logs/box_carry_tri_expanded_reencoded_s0_2h/ckpt_004291.pt) | 4,291 | 55.01 分钟 | 943/1,036（91.02%） | 945/1,036（91.22%） | 最优策略，推理与闭环评估 |
| [last.pt](logs/box_carry_tri_expanded_reencoded_s0_2h/last.pt) | 9,414 | 120.00 分钟 | 810/1,036（78.19%） | 800/1,036（77.22%） | 末轮策略、世界模型、训练头和优化器，可续训 |

`stdout.log` 是训练原始输出。`train_log.csv` 记录回报、梯度、损失及吞吐，`tri_metrics.csv` 记录各路重建误差、潜变量预测误差及分项耗时。`eval_new_*.json` 和 `eval_repeat_*_seed1.json` 含逐条结果及分阶段汇总。[本次实验目录](logs/box_carry_tri_expanded_reencoded_s0_2h)

## 获取数据与模型

仓库内的 1,036 个 NPZ 共 351,958 帧，采样率为 50 Hz。其中抬箱 156 条、搬运 501 条、放箱 343 条、行走 30 条、起身 6 条。训练从 `manifest.csv` 读取相对路径。G1 的 XML、URDF 与网格位于 `data/`。权重通过 Git LFS 分发。[动作清单](box_carry_three_stage_v2/augmented/manifest.csv) · [数据说明](box_carry_three_stage_v2/augmented/README.md) · [仿真资产](data/)

```bash
git lfs install
git clone git@github.com:EchoXuK/Latent_DAgger.git
cd Latent_DAgger
git lfs pull
run=logs/box_carry_tri_expanded_reencoded_s0_2h
(cd "$run" && sha256sum -c SHA256SUMS)
```

## 运行

在 Linux / NVIDIA CUDA 环境中从仓库根目录运行。训练服务器使用 Python 3.12、PyTorch 2.10.0+cu128、MuJoCo 与 MuJoCo Warp 3.11.0、Warp 1.14.0。若使用历史提交，可按下列命令安装当时记录的依赖。[实验依赖](logs/box_carry_tri_expanded_reencoded_s0_2h/requirements-runtime.txt)

```bash
run=logs/box_carry_tri_expanded_reencoded_s0_2h
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu128 'torch==2.10.0+cu128' 'torchvision==0.25.0+cu128'
uv pip install --python .venv/bin/python -r "$run/requirements-runtime.txt"
export PYTHON=.venv/bin/python PYTHONPATH=src OMP_NUM_THREADS=4

# 评估最优策略。将 ckpt_004291.pt 换为 last.pt 即可评估末轮
"$PYTHON" -m blinkmimic.evaluate --run_dir "$run" --ckpt "$run/ckpt_004291.pt" \
  --seed 0 --output /tmp/blinkmimic-best-eval.json

# 从头训练两小时，输出写入新目录
bash scripts/train.sh logs/reproduce_2h --task box_carry --policy_mode tri_latent \
  --tri_variant expanded --tri_actor_input reencoded --num_envs 8192 --carry_nconmax 128 \
  --buffer_steps 125 --wm_batch 2048 --pi_batch 1024 --wm_window 8 --horizon 32 \
  --wm_batches 10 --actor_updates 2 --wm_only_iters 0 --seed 0 \
  --iterations 100000 --max_hours 2 --ckpt_minutes 5
```

代码基于 BlinkMimic 提交 `d264658d6c9ce61fb52f9f0f8985a369f3ccc409` 及本次实验工作区修改。原项目说明和第三方署名随代码保留。[BlinkMimic 说明](README.blinkmimic.md) · [第三方声明](THIRD_PARTY_NOTICES.md)
