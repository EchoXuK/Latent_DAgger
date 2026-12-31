# 搬箱与 G1 专家动作训练集

当前训练集位于 [augmented](augmented/README.md)，含五个阶段共 1,036 条轨迹，全部分配至 train。

以下为原始 OmniContact 搬箱数据的制备说明。原始双版本数据共 2,246 条，其中 266 条放置轨迹清除了再次 init 尾段。 第三类 812 条中，546 条有完整稳定站姿，266 条保留尽可能多的起身动作并按实际标记未完整收尾。下文 v1 → v2 的起身要求记录原始切分方法；当前边界以 manifest、recovery_status 和最新 validation 为准。


**只保留三类：接近并抬起、持箱移动、放下、松手并起身。** 由本地 210 条源轨迹和 623 个发布/增强片段自动切分，所有输出统一为 50 Hz。原数据保留。

| 类别 | 源轨迹切出的段数 | 时长/分钟 | 发布增强版切出的段数 | 时长/分钟 |
| --- | ---: | ---: | ---: | ---: |
| 接近并抬起 | 184 | 17.14 | 156 | 14.49 |
| 持箱移动 | 593 | 72.49 | 501 | 63.21 |
| 放下、松手并起身 | 469 | 28.32 | 343 | 21.43 |

共 2,246 个 NPZ，约 1.27 GiB。增强版与源轨迹有共同来源，不能把两列相加当作独立演示次数。这里是参考运动阶段，不是经过仿真执行验证的成功轨迹，也没有新增控制动作或接触力。


**第三类补齐起身：v1 → v2**

完整顺序是：**稳定持箱 → 降低箱子 → 箱子固定 → 双手松开 → 起身直立 → 短暂稳定站姿**。旧版只到箱体稳定或短暂松手，不能代表机器人完成放置并恢复待机状态。新版沿同一条原始轨迹延长第三类，未拼接其他动作；前两类的源帧边界保持不变。

当前第三类来自原始轨迹 469 段、发布增强片段 343 段。相对旧截点，延长时间中位数为 **1.14 秒**。另有 386 个旧第三类片段未满足完整收尾，记录在 [incomplete_recoveries.csv](incomplete_recoveries.csv)，旧版数据仍可查阅。

| 起身终止判据 | 当前阈值 |
| --- | --- |
| 站立高度 | 骨盆相对双脚踝平均高度 ≥ 本轨迹参考站高的 95%，且 ≥0.65 m |
| 参考站高 | 优先使用双手离箱、躯干倾斜 ≤15° 的帧，取其高度 90 分位；不足时使用直立帧 |
| 躯干直立 | 躯干局部 z 轴与世界竖直方向夹角 ≤15° |
| 稳定窗口 | 连续 0.5 秒；高度范围 ≤2 cm；平均绝对竖直速度 ≤4 cm/s；平均水平速度 ≤15 cm/s |
| 接触与箱体 | 稳定窗口内双手原始接触标签均为 0；箱体从放稳到起身末端保持高度偏差 ≤2.5 cm、水平偏差 ≤3.5 cm |

以上高度、倾角和速度使用 0.25 秒平滑信号；原始 NPZ 只做 50 Hz 重采样，不用平滑信号覆盖轨迹。阈值针对当前 G1 数据。高处放置时可能主要是躯干伸直，不强制骨盆必须上升固定距离。

最多向后寻找 6 秒，遇到箱子重新移动、下一段靠近动作或文件结束即停止。末端稳定窗口必须落在同一次连续松手区间内；因此无法补齐起身的裁剪片段不会借用其他文件的尾部。这里只检查站姿，尚未把双臂回收到固定待机姿态作为要求。

清单记录 `placement_end_frame_exclusive`（旧截点）、`release_frame`、`recovery_stable_window_start`、`recovery_added_s` 和站姿指标；这些帧号均属源文件。NPZ 内对应帧字段带 `source_` 前缀。

![起身边界检查](previews/recovery_review.png)

橙色虚线是旧截点，灰色虚线是最终松手，绿色区域是新增的站姿稳定窗口。中、右图分别显示骨盆相对脚踝高度与躯干倾角，可以核对旧截点是否仍在弯腰或起身途中。

复现：在 `Demo/Supermimic` 执行：

```bash
uv run --no-sync python ../tools/prepare_box_carry_stages.py --require-recovery --output ../box_carry_three_stage_v2 --export
uv run --no-sync python ../tools/inspect_box_carry_stages.py --root ../box_carry_three_stage_v2
```


**三个阶段的边界**

| 类别/目录 | 开始 | 结束 | 主要筛选条件 |
| --- | --- | --- | --- |
| `01_approach_lift` | 双手未接触时向箱子靠近的运动开始附近 | 抬高后首次满足持续 0.6 秒高度稳定 | 接近路径至少 15 cm、与箱子距离净缩短至少 10 cm；箱子升高至少 10 cm；稳定窗口内手接触占比 ≥90% |
| `02_carry_move` | 抬起高度稳定之后；少数已持箱开头的片段可用后续降低事件确认上下文 | 放下前的稳定高位附近，或该运动区间结束 | 持续 ≥0.6 秒、手接触占比 ≥90%，且机器人平移路径 ≥20 cm 或转向范围 ≥20°；保留转弯与短暂停顿 |
| `03_lower_place` | 明显下降前的稳定高位附近 | 正常轨迹保留稳定站姿；再次 init 的轨迹在张臂前截尾，尽量保留起身 | 放置与松手保留；完整稳定起身与未完整收尾由 `recovery_complete` / `recovery_status` 区分 |

“稳定”在 0.25 秒平滑后的信号上判定。抬起寻找稳定点限于上升触发后 6 秒；下降只接受终点前 6 秒内的高位稳定上下文，避免把整段搬运行走误归为抬起/放下。第一类要求真实的接近过程，原地抬箱不会混入。前进在这里按“接近箱子”定义，具体行进方向由标签保留。

原始双版本的第三类共 812 段：546 段保留完整稳定站姿，标记 `recovery_complete=True`；266 段因再次 init 截尾，保留尽可能多的起身动作并标记 `recovery_complete=False`，详见 `recovery_status`。固定高度仍是运动学证据；箱子承重与整段物理可执行性需要仿真验证。

没有把箱体中心高度为 0 当作落地标准。起点/终点的实际箱体中心高度写在清单中；缺少可靠支撑几何时不擅自标为地面或桌面。

降低事件需要局部稳定高位与低位成对出现，搬运途中略低处的暂停不应阻止寻找后续真正的放下。若始终找不到合格的放下终点，持箱移动仍在明显下降或持续失去手接触前截断，避免把未通过筛选的放下动作归入搬运。

**当前目录与清单**

```text
box_carry_three_stage_v2/augmented/
├── 01_approach_lift/train/
├── 02_carry_move/train/
├── 03_lower_place/train/
├── 04_locomotion/train/
├── 05_stand_up/train/
├── manifest.csv
└── manifest.json
```

放置段继续记录支撑面高度与赋值方法。现有放置高度分析表覆盖三个 OmniContact 阶段。[放置高度分析](placement_height_analysis.md)

**速度、角度和高度作为标签，不增设动作类别**

速度与转角在同一搬运段内连续变化，保留完整阶段更适合后续接触流训练。清单提供连续数值和粗标签，便于条件输入与分层采样：

| 字段 | 含义 |
| --- | --- |
| `mean_speed_mps` / `p95_speed_mps` | 机器人根部水平速度的均值/95 分位 |
| `speed_band` | slow <0.20 m/s；medium 0.20–0.50；fast ≥0.50；这是筛选标签，不是独立动作 |
| `direction` | 相对机器人朝向的 forward / backward / sideways / mixed / stationary |
| `yaw_net_deg` / `yaw_range_deg` | 净转角/朝向变化范围 |
| `turn_band` | straight <15°；turning 15–45°；large_turn ≥45° |
| `robot_path_m` / `robot_displacement_m` | 累计平移路径/起终点位移 |
| `start_box_center_z_m` / `end_box_center_z_m` | 原世界坐标中的箱体起终点中心高度 |
| `endpoint_evidence` | 高度稳定、松手及阶段末端的证据类型 |
| `box_size_cm` | 增强版的箱体尺寸；源数据缺失时留空 |

这些统计覆盖整段，抬起/放下段平均速度包含其静止部分。接近段另有 `approach_path_m` 与 `approach_closing_m`。

**读取格式与时间处理**

已按你提供的 [NPZmotion_reference.py](../OmniContact_sim2sim/policy/omnicontact/NPZmotion_reference.py) 核对：根部 body 0，手腕 body 37/38，脚踝 body 25/26，四元数为 wxyz。该读取器每个 50 Hz 控制周期推进一帧，所以本库按真实时间从 90 Hz 重采样到 50 Hz，避免直接逐帧播放导致变慢。

位置、关节角和已有速度用时间插值；四元数用最短弧 SLERP 并归一化；接触标签用最近邻，保持 0/1。原始世界坐标、关节顺序与箱体姿态约定保持一致。没有把三类轨迹拼成不连续的新运动。

每个 NPZ 保留机器人、箱体、接触、末端与已有桌面字段，补充 `base_*` 别名与来源元数据：`source_npz`、`source_capture_id`、`source_start_frame`、`source_end_frame_exclusive`、`source_fps`、逐帧 `source_frame_index`、`segment_stage`。清单中的 `start_frame/end_frame_exclusive` 是源文件帧号，使用 `source_fps`；输出使用 `output_fps`。

源文件中缺少的桌面位置按照官方 [MotionLoader](../OmniContact/source/omnicontact/omnicontact/tasks/omnicontact/mdp/commands.py) 约定填为 z=−5 m（隐藏），同时标记 `tables_available=False`，这不是对原场景桌面的重建。原始尺寸缺失时也不填造尺寸。增强文件保留尺寸文件名格式，可被官方资产标签解析器识别。

参考读取：

```python
import csv
from pathlib import Path
import numpy as np

root = Path('box_carry_three_stage_v2/augmented')  # 从 Carry_Box_AMP 根目录运行
rows = list(csv.DictReader((root / 'manifest.csv').open()))
selected = [r for r in rows if r['stage'] == '02_carry_move'
            and r['split'] == 'train']
with np.load(root / selected[0]['clip_npz'], allow_pickle=False) as motion:
    print(motion['fps'], motion['joint_pos'].shape, motion['object_pos_w'].shape)
```

**验证结果与可视化**

11 项合成运动测试覆盖完整三阶段、行走高度抖动、原地抬箱排除、平面滑动歧义、不收敛抬升、放下被拒绝时的搬运边界、中间暂停后的真正放下、时间/四元数/接触重采样，以及完整起身、未松手和不完整收尾。收尾反例包括仍弯腰、仍蹲伏、箱子重新移动、轨迹过早结束和重新抓握。全部 2,246 个导出文件通过帧长、有限值、四元数、接触标签、采样时间与 split 一致性检查；18 个分层样例用原始 NPZ 读取器实际加载，并与原文件首帧比对。

![阶段边界与机器人路径](previews/boundary_review.png)

图中蓝色为接近抬起，绿色为持箱移动，橙色为放下、松手并起身。选取了每类最长、最接近高度阈值、典型时长和曾发生边界错误的源轨迹进行检查，仍属于基于运动与接触标注的自动规整；未运行策略训练或物理成功率评估。

实现：[切分脚本](../tools/prepare_box_carry_stages.py)、[行为测试](../tools/test_prepare_box_carry_stages.py)、[数据检查与报告](../tools/inspect_box_carry_stages.py)。完整参数见 [summary.json](summary.json)，所有文件来源与 SHA-256 见清单。


## 2026-11-11：去除开局 init

已删除命中轨迹开头双臂张开的 init 动作，以及它之前的等待/无用动作；从双臂收回并稳定后的第一帧开始。机器人、箱体、接触、桌面及来源时间索引同步裁剪，保留 50 Hz。训练直接读取本目录即可使用清理后的数据。

全库裁剪 179 条，删除 551.92 秒前缀。[裁剪报告](../logs/box_carry_init_cleanup_20261111/README.md)；原始文件备份：`/home/daji/users/Xukuan/Engineer/blinkmimic/logs/box_carry_init_cleanup_20261111/backup`。


## 2026-11-11：清除放置后的再次 init

全库逐帧复扫后，266 条放置轨迹已裁掉再次张臂的尾段，共 195.54 秒。按用户要求保留轨迹及尽可能多的起身动作；当前本入口仍有 2246 条。起身与张臂重叠时，在满足站高、躯干倾斜不超过 25° 后结束，或在手臂外展限幅前结束；无 init 前连续 0.5 秒稳定站姿的轨迹标记 recovery_complete=False，不再沿用完整起身标签。原 NPZ 保存在 `/home/daji/users/Xukuan/Engineer/blinkmimic/logs/box_carry_terminal_init_cleanup_20261111/backup`。

[全库清理与验证报告](../logs/box_carry_terminal_init_cleanup_20261111/README.md) · [全部候选边界图](../logs/box_carry_terminal_init_cleanup_20261111/review.html)
