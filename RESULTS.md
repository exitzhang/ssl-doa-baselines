# 外部基线结果入口

正式跨模型比较由具体专题报告维护，逐次运行的事实由 runs/<run>/ 中的 config、validation、eval 与 checkpoint 记录。这里提供导航，不独立维护第二张主表或临时队列状态。

## 正式专题

本机 SSL 外层存在时访问 [全部报告](../Record/reports/README.md)：

- [DICIT 主汇报](../Record/reports/dicit_181_seed42/comparison.md)：报告选定的模型与 checkpoint，测试集峰值和验证锁定点分别解释。
- 普通仿真主测试（2026-12-19 起）：新 dev-clean VAD≥0.1 edge10 的 [clean](../Record/reports/sim_dev_clean_16k_vad_thr0.1_edge10_181_seed42/comparison.md) 与 [10 dB](../Record/reports/sim_dev_clean_16k_vad_thr0.1_edge10_noise10_181_seed42/comparison.md)，两条件成对使用，选定数据与覆盖范围见 [当前选择](../Record/reports/ordinary_simulation.json)。
- [旧最小方位间隔15° clean](../Record/reports/sim_dicitgeom_16k_vad_thr0.1_azgap15_181_seed42/comparison.md) 与 [10 dB](../Record/reports/sim_dicitgeom_16k_vad_thr0.1_azgap15_noise10_181_seed42/comparison.md) 保留为历史对照。

这些专题的训练配方、前端与阈值来源按各自报告解释，不能把不同测试集或选点方法混成单一排行榜。

新普通仿真主报告当前覆盖两份LearnedQuery与四个外部基线，主表使用各条件测试前冻结的验证F1@5阈值；测试峰值单列。切换只使用已有评测结果，尚未评测的模型或10°/15°容差按报告注明，不沿用旧集成绩。

## 原始运行与历史

以下两份旧报告已于 2026-12-15 归档，不再作为当前汇报：

- [早期 DICIT 几何仿真](../Record/archive/reports/16k_vad_181/comparison.md)。
- [中心 VAD 下限版本](../Record/archive/reports/16k_vad_thr0.1/comparison.md)。

本机 [runs/](runs/) 是持续变化的产物目录，不随 Git 克隆。查询具体运行时核对实际文件和进程/结束状态；有日志不等于已完成。运行产物字段与计时边界见 [指南](docs/guides/locata.md)。

[2026-11-17 结果与运行日志](docs/archive/RESULTS_2026-11-17.md) 保存整理前的完整汇总，含当时队列、性能调查与中止尝试。它描述那个时点，不能用旧 pending 判定当前训练状态。
[原 README](docs/archive/README_before_documentation_2026-12-01.md) 保存旧状态表与前端对照。未删除任何运行、权重或原始评测文件。
