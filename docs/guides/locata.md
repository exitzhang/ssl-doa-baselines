# LOCATA 接入与运行产物

范围：本仓库 [run.py](../../integrations/locata/run.py)、[train_then_eval.py](../../integrations/locata/train_then_eval.py) 和 [adapter.py](../../integrations/locata/adapter.py)。执行前匹配指定 LOCATA 版本与模型配方；以下训练命令仅在训练已获授权时运行。

## 数据路径与源码版本

```bash
cp integrations/locata/configs/data_local.example.toml \
   integrations/locata/configs/data_local.toml
```

编辑本机数据路径后显式传 `--data-config`；模型配方另用 `--config`，不要把两类配置混写。
长任务从专用源码 worktree/快照启动，`--locata-root` 固定到兼容 commit，运行期间不切换或修改依赖源码。
固定依赖源码的提交、分支和 dirty 状态写入运行配置，不把历史文档里的某个绝对路径当作本机默认。

## 冒烟与训练

```bash
python integrations/locata/run.py \
  --locata-root /path/to/pinned-LOCATA \
  --config integrations/locata/configs/ipdnet_dicit.toml \
  --data-config integrations/locata/configs/data_local.toml \
  --output /tmp/ipdnet_smoke --device cuda:0 smoke
```

```bash
python integrations/locata/train_then_eval.py \
  --locata-root /path/to/pinned-LOCATA \
  --config integrations/locata/configs/ipdnet_dicit.toml \
  --data-config integrations/locata/configs/data_local.toml \
  --output runs/example --seed 42 --device-index 0
```

包装器前台串联训练、验证锁点和评测；如使用队列，同一作业槽位覆盖完整流程。没有本机队列时，按已授权任务使用独立后台作业，不凭历史队列说明自动提交旧清单。
训练预算、batch、worker、早停和验证频次读取选中 TOML/覆盖参数，不从历史 README 状态表推断。

## 中间与最终产物

| 产物 | 含义 |
|---|---|
| checkpoint.pth | 最佳验证权重，含本包模型配置 |
| config.json | 生效配置与相关源码版本 |
| validation.json | 验证曲线与带 checkpoint 身份的锁定点 |
| train.log | 支持该日志的训练路径输出；具体模型还会写控制台记录 |
| eval_dicit.json | DICIT 测试指标、曲线、分组、预测及计时字段 |

只有这些文件与结束状态实际核实后才报告完成。正在写入的 train.log、PID 或旧队列清单不能证明运行已完成。

## 阈值与结果解释

IPDnet/IPDnet2 的 DICIT 评测必须给 `--validation`；文件身份与 checkpoint 匹配，测试阈值沿用验证集锁定点。
仅重新生成验证曲线可用 `run.py ... eval --split val`，结果用于匹配该权重的锁点，不等于重新训练。
`working_point` 描述验证选择，DICIT 数字读取 `metrics/curve`；报告测试集峰值时单独标明选点来源。

评分调用所固定 LOCATA 版本的评分接口；匹配语义参照该源码。当前工作区公共定义可查可选的 [LOCATA 评测参考](../../../LOCATA/docs/reference/evaluation.md)。
按源数分组使用同一评分规则；静音帧误峰保留为虚警。

`inference_ms_per_clip` 从设备上已有 waveform 到阈值过滤后的角度集合，包含模型自身前端、骨干和解码；不含磁盘读取、公共评分和完整阈值扫描。
历史 `forward_ms_per_frame` 与前端/模板分解口径分别保留，不能将不同计时边界放进一列直接排序。

结果入口见 [RESULTS](../../RESULTS.md)，正式跨模型报告位于可选的 SSL 外层 Record。新增或替换 checkpoint 时更新报告来源与选定快照，不修改旧运行的 JSON。
