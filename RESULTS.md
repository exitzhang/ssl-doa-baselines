# 外部基线结果入口

## 论文对比报告

在 SSL 工作区查看[双声源报告](../Record/reports/maxsource2/comparison.md)和[三声源报告](../Record/reports/maxsource3/comparison.md)。每份报告用主表、完整指标和 PR 曲线比较 DICIT 真实录音、仿真 clean 和仿真 10 dB，使用对应验证集锁定的 F1@5° 阈值。缺项保持空缺，两个数据集分别评测。

[专题研究](../Record/studies/README.md)记录历史条件、权重和指标来源。[默认仿真选择](../Record/benchmarks/ordinary_simulation.json)记录全角度 1,000 帧的固定输入。报告生成方法见[评测基准](../Record/benchmarks/README.md)。每次运行的配置、验证和测试结果见本仓库 `runs/<run>/`。

## 原始运行与历史

以下两份旧报告已于 2026-12-15 归档，不再作为当前汇报：

- [早期 DICIT 几何仿真](../Record/archive/reports/16k_vad_181/comparison.md)。
- [中心 VAD 下限版本](../Record/archive/reports/16k_vad_thr0.1/comparison.md)。

本机 [runs/](runs/) 是持续变化的产物目录，不随 Git 克隆。查询具体运行时核对实际文件和进程/结束状态；有日志不等于已完成。运行产物字段与计时边界见 [指南](docs/guides/locata.md)。

[2026-11-17 结果与运行日志](docs/archive/RESULTS_2026-11-17.md) 保存整理前的完整汇总，含当时队列、性能调查与中止尝试。它描述那个时点，不能用旧 pending 判定当前训练状态。
[原 README](docs/archive/README_before_documentation_2026-12-01.md) 保存旧状态表与前端对照。未删除任何运行、权重或原始评测文件。
