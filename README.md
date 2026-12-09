# Latent_DAgger · BlinkMimic 搬箱实验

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

在 Linux / NVIDIA CUDA 环境中从仓库根目录运行。训练服务器使用 Python 3.12、PyTorch 2.10.0+cu128、MuJoCo 与 MuJoCo Warp 3.11.0、Warp 1.14.0。项目原有的 `uv.lock` 固定了另一组 Torch 和 Warp 版本，复现实验可使用本次记录的依赖。[实验依赖](logs/box_carry_tri_expanded_reencoded_s0_2h/requirements-runtime.txt)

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
