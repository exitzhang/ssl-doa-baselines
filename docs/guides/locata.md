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

## 数据目录整理后的配置

2026-12-19 起，本机已完成的 30000/6000 原生 16 kHz 配方位于
`mssl_data/zhangchaoqin/sim/dicit/16k/az10-170-v1/{train,val}`。
`data_native16k_30k.example.toml` 使用这个分层结构；复制模板后仍需填写本机根路径。

最新全角度 90000/10000 数据按用户要求保持原位置；正在使用的旧 48 kHz
train/val、DICIT 主帧集和噪声目录也暂未移动。`data_local.example.toml`
中的对应入口继续按现位置填写，不随目录整理切换数据配方。

已迁移的数据没有旧路径兼容软链，实际位置及暂缓项以数据目录下
`zhangchaoqin/catalog.csv` 与 `migrations/20261219/paths.csv` 为准。
历史运行的 TOML、日志、快照保持原内容，重新执行时显式映射旧路径。

## 原生16 kHz的IPDnet-h256配方

`ipdnet_h256_dicit_native16k_30k.toml` 保留报告中 h256 模型的骨干和
Adam 5e-4 / exponential 0.975 配方，输入及分析采样率均为16000 Hz，
片段5334点，麦克风顺序 `[5,6,8]`。最多100 epoch，batch/workers=8/8，
FP32，验证间隔5 epoch，patience=6次验证；现有循环从第1 epoch开始验证。
机器路径仍由独立 data-config 提供，训练与验证数据根目录均使用 `split=all`。

此配方需要支持数据层重采样和当前评测公共接口的LOCATA版本；
2026-12-15已核对 `c9bdb8e` 的数据读取及评分边界。适配器仍支持旧评测接口。
DICIT原始WAV按48 kHz/16000点检查，按1/3秒读取后重采样为16 kHz/5334点，
不先裁成5334个原始采样点。旧48 kHz配方保持原来的读取路径。

验证加噪以 `val_noise_seed + 样本索引` 固定 NumPy、Python 和噪声增强器的随机状态，
读取后恢复原状态；不随batch、worker分配或访问顺序变化。
训练仍使用在线增强和5–30 dB混合噪声。`config.json` 在优化前保存生效配置和源码身份；
`train.log` 记录首个及每100个batch的累计损失，便于核实启动和后续进度。

## IPDnet2-Small与TF-Mamba原生16 kHz配方

配方分别为 `ipdnet2_small_dicit_native16k_30k.toml` 和
`tf_mamba_dicit_native16k_30k.toml`；数据路径模板为
[data_native16k_30k.example.toml](../../integrations/locata/configs/data_native16k_30k.example.toml)。
沿用上述IPDnet的5334点、三麦顺序、固定验证噪声及DICIT数据层重采样方式。
训练和评测都核对模型输入采样率与数据配置，防止16 kHz波形送入48 kHz前端。

| 项目 | IPDnet2-Small | TF-Mamba |
|---|---|---|
| 分析前端 | 16 kHz，FFT512/hop320 | 16 kHz，FFT512/hop160 |
| 骨干 | hidden96，8层，mamba(16,4) | d_model64，5块，expand=[2,2,4,4,8] |
| 训练目标 | 片段DP-IPD PIT | LOCATA mse_kl_loss，热图sigma=3 |
| 解码 | 负模板MSE，原14档阈值 | 峰值ratio，原13档阈值 |
| 优化器 | AdamW 5e-4，wd0.01，exponential0.975 | AdamW 1e-4，wd0.01，cosine最低1e-6 |

两者均为seed42、最多100 epoch、batch/workers=8/8、FP32、eval_every=5、patience=6。
IPDnet2从第1 epoch开始每5轮验证，TF-Mamba使用LOCATA Trainer在第5/10/…轮验证；
保留各自训练循环的验证时机，不将其描述为完全相同的checkpoint候选集合。

验证层级：2026-12-15在RTX3090上，两个完整模型均用真实训练/验证数据完成
batch2、2个训练batch及2个验证batch，检查了有限梯度、权重更新、checkpoint恢复、
共享验证波形，以及各4帧验证/DICIT的全部阈值扫描。
这是适配检查，不是100 epoch正式训练或精度报告。正式batch8的显存与训练时长
需按启动时资源核实；适配检查的共享GPU耗时不作为速度结论。

## TF-Mamba训练步基准

优化实现及单独配方见[短序列训练优化](../reference/frontends.md#tf-mamba短序列训练优化)。
48→16 kHz 的 FP32 打包配方为 `tf_mamba_dicit_16k_packed.toml`。
下面的有界探针比较两个后端的严格权重加载、输出、全部参数梯度及训练步耗时：

```bash
python integrations/locata/benchmark_tf_mamba.py \
  --locata-root /path/to/pinned-LOCATA \
  --config integrations/locata/configs/tf_mamba_dicit_16k_packed.toml \
  --data-config /path/to/data_local.toml \
  --checkpoint /path/to/best.pth \
  --device cuda:0 --batch-size 8 --output /tmp/tf_mamba_benchmark.json
```

输入为同一批真实、增强后的训练波形；包含模型前端、loss、反向、梯度裁剪和优化器更新，
不含DataLoader等待和H2D。只输出指定JSON，不保存或覆盖训练checkpoint。
默认预热3步、计时8步，FP32；`--channels-last` 可匹配当前LOCATA Trainer的卷积内存格式。
JSON记录计时样本、梯度误差、配置、checkpoint哈希和源码身份。

### 原生 16 kHz 的 BF16 配方

原生 16 kHz 数据使用 [tf_mamba_dicit_native16k_bf16.toml](../../integrations/locata/configs/tf_mamba_dicit_native16k_bf16.toml)。
选择支持 BF16 的 CUDA 设备和提供 `Trainer(training_objective=...)` 的 LOCATA 版本
（已测 `7b64f96`）。正式运行使用新输出目录。已启动的任务继续使用启动时的源码和配置。

- `[train]` 下 `amp=true` 与 `amp_dtype="bf16"` 一起启用 BF16 前向。适配器用
  training_objective 控制精度，关闭 Trainer 的 FP16 autocast 和 GradScaler。
  损失与验证均用 FP32。仅设 `amp=true` 仍沿用旧 FP16 行为。
- 保留对齐打包且全程 FP32 时，设 `amp=false` 并移除 `amp_dtype`。
- 复测时替换上例的配置和数据路径，加 `--channels-last`。可省略 checkpoint，
  或使用相同原生前端的权重。新配方依次测原版 FP32、对齐打包 FP32、对齐打包 BF16。
  严格输出及梯度对照使用 FP32，速度比为原版与末组的中位耗时之比。
  对比不同 batch 时按 `samples_per_second` 判断吞吐。

### TF-Mamba 论文训练配方（三麦适配）

单独选择 [tf_mamba_dicit_native16k_paper.toml](../../integrations/locata/configs/tf_mamba_dicit_native16k_paper.toml)
作为 `--config`，配合与原生 16 kHz BF16 对照相同的 `--data-config`。首次运行从头初始化，
使用独立输出目录。旧配方继续使用 sigmoid、MSE + KL 和余弦退火。

论文配方默认在 CUDA 训练时使用[双轴 256 对齐](../reference/frontends.md#论文配方的双轴-256-对齐)。
重放旧训练时可直接使用该次运行保存的 `model.toml`，或将配方副本中的
`scan_backend` 设回 `"aligned_short"`。使用上述训练步基准时，将 `--config` 指向论文配方，
加入 `--channels-last`，并使用原生 16 kHz 的数据配置与匹配权重。基准会在相同 BF16
精度下比较 `aligned_short` 与 `aligned_256` 的中位耗时，另做 FP32 一致性检查并在
`checks.bf16` 中记录 BF16 的输出、损失和梯度差。

- 按 [Xiao 和 Das，Interspeech 2025，§3.2.3、§4.2](https://www.isca-archive.org/interspeech_2025/xiao25_interspeech.pdf#page=3)
  使用 tanh、181 点空间谱纯 MSE、AdamW、初始学习率 0.001、StepLR 和最多 100 轮。
  沿用每 5 轮验证一次的节奏，连续 4 次验证 MSE 未下降即早停，对应 20 轮。
- 论文未报告 StepLR 的间隔和系数。本地设 `step_size=20`、`scheduler_gamma=0.5`，
  在每轮结束后推进，第 21 轮学习率首次降为 0.0005。续训时核对调度器参数和已完成轮数。
- 沿用三麦多源、片段级读出、σ=3°、5–30 dB 增强以及 batch 8、权重衰减 0.01 和 BF16 前向。
  训练损失和验证使用 FP32。与论文双麦、−10 至 10 dB 数据设置有区别。
  用验证集 F1@5 锁定峰值比例，DICIT 复用该阈值。对比旧结果时也应按 5° 重新选验证点。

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

### TF-Mamba 按整轮续训

在 `train_then_eval.py` 或 `run.py ... train` 上增加 `--resume /previous/run/last.pth`。
使用新输出目录，保留原数据、模型结构、优化器、seed 和总轮数。原目录中的
`best.pth` 随历史最佳验证损失一起继承，后续只有验证改善才替换。
例如已完成 5 轮、计划共 100 轮时仍传 `--epochs 100`，从第 6 轮起最多再跑 95 轮。
恢复 Adam 状态、调度器和早停计数。切换 BF16 时保留 FP32 权重及优化器状态。
原 checkpoint 未保存数据加载和增强的随机数状态，重启后的样本序列可能变化。
