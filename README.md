# ssl-doa-baselines

五个外部多源 DOA 基线的独立实现，通过 integrations/locata 薄适配层复用指定版本的 LOCATA 数据与评分能力。包自身不 import LOCATA。

| 需要什么 | 入口 |
|---|---|
| 全部技术资料 | [文档导航](docs/README.md) |
| 安装、加载与独立预测 | [API 参考](docs/reference/api.md) |
| 模型输出、前端采样率与坐标 | [前端参考](docs/reference/frontends.md) |
| 训练、验证锁点、评测与产物 | [LOCATA 运行指南](docs/guides/locata.md) |
| 模型配方 | [TOML 目录](integrations/locata/configs/) |
| 实验结果与运行来源 | [RESULTS](RESULTS.md) |
| 上游出处、许可与移植范围 | [THIRD_PARTY](THIRD_PARTY.md) |
| 接入计划、整改与旧状态记录 | [历史导航](docs/archive/README.md) |

模型键、原生输出和解码语义在前端参考中维护；具体预算和超参数在 TOML 中维护；运行是否完成以该次产物和结束记录为准。
README 不保存队列状态或另一份实验结果表。仓库外报告和本机 runs 在独立克隆时可能不存在，使用接口不依赖这些资料。
