# 外部基线文档导航

| 主题 | 正文 |
|---|---|
| 安装与独立预测 API | [API 参考](reference/api.md) |
| 前端采样率、输出与坐标 | [前端参考](reference/frontends.md) |
| LOCATA 适配、训练、验证锁点与评测产物 | [运行指南](guides/locata.md) |
| 结果、已保存运行与跨模型比较 | [结果入口](../RESULTS.md) |
| 上游出处与许可 | [THIRD_PARTY](../THIRD_PARTY.md) |
| 原接入计划、整改方案与历史状态 | [历史导航](archive/README.md) |

参考随本仓库实现更新；历史报告绑定当时的源码与实际产物。LOCATA 是显式指定路径的外部依赖，不假设其目录名称或默认分支。
机器数据路径放被忽略的 `data_local.toml`，模型配方放 [configs](../integrations/locata/configs/)，每次运行的实际配置放输出目录。

新增当前说明放 reference/guides；新决策写明状态与依据；根 README 和 RESULTS 只保留入口，不复制结果表、队列状态或训练预算。
工作区存在时，文档总归属和跨仓库维护规则见 [SSL 文档体系](../../docs/README.md)。独立克隆不依赖外层资料。
