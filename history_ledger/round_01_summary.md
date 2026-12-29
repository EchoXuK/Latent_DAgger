# 第 1 轮历史摘要

原始 trainlog 提交 `6c45d6f6c82596637526405bb2738968afe6104c`，本机收据 `refs/gemini/trainlog/round-1`。以下报告描述上一轮。

# Joint16 V2 全库推理与训练记录

gemini-round-1 · [配套源码](https://github.com/EchoXuK/Latent_DAgger/tree/763d1a5907c6452f8ecb7f4d819899578ba21381) · main `2fa614d45d7148f8c5bd9d6bdc655466816d30c6` · 本机源码锚点 `f870f8e950f6f080b959dd2555d31484365b122a`。

本轮用已有的教师 8000 和学生 8500 权重各自推理。未启动新训练。全库共 1,062 条参考轨迹、314,807 帧。五组共 5,310 段，包含参考、教师、学生安全终止、学生训练终止与学生漂移修正。相同未修正学生状态分别应用两套判定。漂移修正依赖仿真位姿与参考。桌板统计表示几何穿透，未模拟身体与桌板之间的接触力。

## 结果入口

- [字段、终止规则与重现步骤](https://github.com/EchoXuK/Latent_DAgger/tree/6c45d6f6c82596637526405bb2738968afe6104c/current_round/results/full_library_8000_8500/README.md) 和 [全库及各阶段汇总](https://github.com/EchoXuK/Latent_DAgger/tree/6c45d6f6c82596637526405bb2738968afe6104c/current_round/results/full_library_8000_8500/summary.csv)
- [参考轨迹问题清单](https://github.com/EchoXuK/Latent_DAgger/tree/6c45d6f6c82596637526405bb2738968afe6104c/current_round/results/full_library_8000_8500/reference.csv) 和 [逐条结果、共同帧段及碰撞分卷](https://github.com/EchoXuK/Latent_DAgger/tree/6c45d6f6c82596637526405bb2738968afe6104c/current_round/results/full_library_8000_8500)
- [本地 NPZ 索引](https://github.com/EchoXuK/Latent_DAgger/tree/6c45d6f6c82596637526405bb2738968afe6104c/current_round/results/full_library_8000_8500/npz_index.csv) 包含 1,062 个逐帧文件和 4 个原始批次的相对路径、字节数及 SHA-256。相对目录为 `results/full_library_8000_8500`。NPZ 留在原实验工作区，未上传。
- [原训练记录](https://github.com/EchoXuK/Latent_DAgger/tree/6c45d6f6c82596637526405bb2738968afe6104c/current_round/logs) 有教师 8000、初始学生 1700、续训 4100、末段 8500 的最后完整日志窗口。对应检查点仅发布了 8000 和 8500，权重与 ONNX 的校验值见 [model_SHA256SUMS](https://github.com/EchoXuK/Latent_DAgger/tree/6c45d6f6c82596637526405bb2738968afe6104c/current_round/model_SHA256SUMS)。仓库没有 last.pt。
- [学生历史离线评测](https://github.com/EchoXuK/Latent_DAgger/tree/6c45d6f6c82596637526405bb2738968afe6104c/current_round/logs/alternating_p2_deploy_v2_r3_s0/offline_1062) 包含此前三种工况的报告，与本次五组 Clean 推理分开。
- [旧版 V3 教师诊断](https://github.com/EchoXuK/Latent_DAgger/tree/6c45d6f6c82596637526405bb2738968afe6104c/history_ledger/legacy_v3/README.md) 来自原 trainlog `10bac615415d2c90f973614d7cacf6c87e82f099`，与本轮 V2 结果分开。当前工作区没有 V3 四折、P5/P6 两轮配对及部署驻留原件，未生成 V3 五件套。
