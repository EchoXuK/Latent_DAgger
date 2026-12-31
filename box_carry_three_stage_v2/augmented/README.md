# augmented 训练数据

五个阶段的轨迹都位于 `augmented/<阶段>/train/*.npz`。清单中的 `clip_npz` 相对此目录，`canonical_clip_npz` 相对数据集根目录。

| 阶段 | 来源 | 条数 |
| --- | --- | ---: |
| `01_approach_lift` | OmniContact 接近并抬箱 | 156 |
| `02_carry_move` | OmniContact 持箱移动 | 501 |
| `03_lower_place` | OmniContact 放箱、松手与起身 | 343 |
| `04_locomotion` | InstantAMP 步态参考 | 30 |
| `05_stand_up` | InstantAMP LAFAN1 跌倒与起身参考 | 6 |
| 合计 | | 1,036 |

新增阶段使用 InstantAMP 的原始 50 Hz NPZ 字段。`root_quat` 按 xyzw 保存，关节状态为 `dof_pos` 和 `dof_vel`。起身阶段保留完整的六条录制。前三个阶段沿用 OmniContact 字段，放置段的清单继续提供 `support_surface_z_m`、`support_surface_level` 和 `support_surface_assignment`。

## 2026-11-11：去除开局 init

已删除命中轨迹开头双臂张开的 init 动作，以及它之前的等待/无用动作；从双臂收回并稳定后的第一帧开始。机器人、箱体、接触、桌面及来源时间索引同步裁剪，保留 50 Hz。训练直接读取本目录即可使用清理后的数据。

全库裁剪 179 条，删除 551.92 秒前缀。[裁剪报告](../../logs/box_carry_init_cleanup_20261111/README.md)；原始文件备份：`/home/daji/users/Xukuan/Engineer/blinkmimic/logs/box_carry_init_cleanup_20261111/backup`。


## 2026-11-11：清除放置后的再次 init

全库逐帧复扫后，266 条放置轨迹已裁掉再次张臂的尾段，共 195.54 秒。按用户要求保留轨迹及尽可能多的起身动作；本入口的三个搬箱阶段共 1,000 条。起身与张臂重叠时，在满足站高、躯干倾斜不超过 25° 后结束，或在手臂外展限幅前结束；无 init 前连续 0.5 秒稳定站姿的轨迹标记 recovery_complete=False，不再沿用完整起身标签。原 NPZ 保存在 `/home/daji/users/Xukuan/Engineer/blinkmimic/logs/box_carry_terminal_init_cleanup_20261111/backup`。

[全库清理与验证报告](../../logs/box_carry_terminal_init_cleanup_20261111/README.md) · [全部候选边界图](../../logs/box_carry_terminal_init_cleanup_20261111/review.html)
