# 外部模型前端与输出契约

范围：当前本仓库实现及所列配置。2026-12-01 核对 [共享 DP-IPD 前端](../../src/ssl_doa_baselines/dpipd_frontend.py)、[配置目录](../../integrations/locata/configs/) 和 [LOCATA adapter](../../integrations/locata/adapter.py)。可训练配方存在不等于已经完成训练。

| 模型键 | 原生输出 | 决策形式 |
|---|---|---|
| tf_mamba | 方位谱 | 峰值解码 |
| icocnn | ACCDOA 槽位 | 活动度阈值与源数限制 |
| srp_dnn | 混合 DP-IPD | 迭代检测定位、绝对分数 |
| ipdnet | 逐轨 DP-IPD | 投影比分数 |
| ipdnet2_small | 逐轨 DP-IPD | 负模板 MSE |

## 采样率与配方

`input_sample_rate` 描述模型收到的波形；`stft_sample_rate`（DP-IPD）或 `sample_rate`（TF-Mamba）描述实际分析采样率。
共享 DP-IPD 前端在两者相同时使用 Identity，否则使用通道共享重采样；不能只看外部数据集是 16 kHz 就认定没有往返转换。

| 配方文件 | 输入与分析关系 | 解释 |
|---|---|---|
| [ipdnet2_small_dicit_native16k_30k.toml](../../integrations/locata/configs/ipdnet2_small_dicit_native16k_30k.toml) | 输入与 STFT 都为 16 kHz | Small骨干，FFT512/hop320，5334点，负模板MSE解码 |
| [tf_mamba_dicit_native16k_30k.toml](../../integrations/locata/configs/tf_mamba_dicit_native16k_30k.toml) | 输入与 STFT 都为 16 kHz | FFT512/hop160，32 ms窗、10 ms hop，5334点，181-bin谱 |
| [ipdnet_h256_dicit_native16k_30k.toml](../../integrations/locata/configs/ipdnet_h256_dicit_native16k_30k.toml) | 输入与 STFT 都为 16 kHz | hidden=256，5334 点；保持 FFT512/hop256，训练30k/验证6k的独立配方 |
| [ipdnet_dicit.toml](../../integrations/locata/configs/ipdnet_dicit.toml) | 输入 48 kHz → STFT 16 kHz | 原 DP-IPD 配方 |
| [ipdnet2_small_dicit.toml](../../integrations/locata/configs/ipdnet2_small_dicit.toml) | 输入 48 kHz → STFT 16 kHz | 原 DP-IPD 配方 |
| [ipdnet_dicit_48k.toml](../../integrations/locata/configs/ipdnet_dicit_48k.toml)、[ipdnet2_small_dicit_48k.toml](../../integrations/locata/configs/ipdnet2_small_dicit_48k.toml) | 输入与 STFT 都为 48 kHz | 独立全正频段设置；保留原 FFT 点数会改变物理窗长/帧移 |
| [tf_mamba_dicit.toml](../../integrations/locata/configs/tf_mamba_dicit.toml) | 输入与 STFT 都为 48 kHz | 原配方 |
| [tf_mamba_dicit_16k.toml](../../integrations/locata/configs/tf_mamba_dicit_16k.toml) | 输入 48 kHz → STFT 16 kHz | 保持原 32 ms 窗和 10 ms 帧移的独立配方 |
| [tf_mamba_dicit_512.toml](../../integrations/locata/configs/tf_mamba_dicit_512.toml) | 48 kHz、FFT512 | 另一项实验，不能当作保持物理窗长的对照 |

所有具体窗长、hop、频带、batch、预算和扫描范围以选中 TOML 和运行生效配置为准。表格描述配置定义，不宣称其训练完成状态。
DP-IPD 的频率轴、目标、Bessel 空轨和解码模板随实际 STFT 频率构建；IPDnet 投影比和 IPDnet2 负 MSE 阈值不能按数值直接比较。
负 MSE 阈值 -0.4 表示 MSE≤0.4，仍统一用 `score >= threshold` 判断。

## 坐标与适配边界

包侧用天顶角：水平源 el=90°，`u=[sin(el)cos(az),sin(el)sin(az),cos(el)]`。
DICIT 元数据按该约定处理；仿真相对水平面的仰角在适配层转换为 `90-el_sim`。
前端导向遵守项目标签坐标系，不能不经符号检查就直接套用房间坐标。

`integrations/locata/` 是唯一 LOCATA 边界。不同运行可能固定不同 LOCATA commit，应读取 `config.json` 中的身份；本机当前 LOCATA 参考不反向改变旧运行所用接口。

## 原生16 kHz接入范围（2026-12-15）

三份 `*_native16k_30k.toml` 配方对应原生16 kHz/5334点的30k训练、6k验证数据，
不再先升到48 kHz。IPDnet与IPDnet2的共享DP-IPD前端、TF-Mamba前端均走Identity。
DICIT保留48 kHz源WAV，以1/3秒读取后由LOCATA数据层重采样为16 kHz/5334点。

TF-Mamba原生配方沿用 `tf_mamba_dicit_16k.toml` 的分析尺度和骨干，特征为
`(B,6,34,253)`、频带125–8000 Hz。报告主行的48 kHz/FFT512/hop480对应更短的窗和
84个频率bin；它与新配方存在前端差异，新结果应单独标注。
原有 `tf_mamba_dicit_16k.toml` 仍表示48 kHz输入、模型内转16 kHz。

## TF-Mamba短序列训练优化

`[model].scan_backend="packed_short"`、`scan_pack_size=16` 启用时间轴短序列打包。
独立配方为 [tf_mamba_dicit_16k_packed.toml](../../integrations/locata/configs/tf_mamba_dicit_16k_packed.toml)，
其余前端、数据、优化器及预算与 `tf_mamba_dicit_16k.toml` 相同；原配方保持不变。
默认后端 `cuda` 保留原实现。

旧后端 `packed_short` 仅用于 CUDA、FP32、有梯度且时间序列长度不超过 64 的训练调用。
频率轴、eval/no_grad、AMP及增量推理沿用原Mamba路径。
每条序列后插入FP32状态复位token，防止跨序列传播；复位条件不成立时回退普通scan。
前端网格、参数数量、state_dict键及张量形状保持不变，新checkpoint额外保存后端配置。
旧checkpoint缺少配置时仍按原后端加载，可将其state_dict严格加载到选择新后端的模型。

2026-12-19正式实现用RTX3090、真实batch8、已保存best权重及channels_last复测：
459.7→358.2ms/训练步（1.28×），峰值allocated显存6.81→9.07GiB；
输出最大绝对差1.2e-7、整体参数梯度相对L2误差1.7e-5。
这是固定真实batch上的短程测量，不是完整训练或精度结论。
复测入口和计时边界见[运行指南](../guides/locata.md#tf-mamba训练步基准)。

### 原生 16 kHz 的对齐打包与 BF16

[独立配方](../../integrations/locata/configs/tf_mamba_dicit_native16k_bf16.toml)
使用 `scan_backend="aligned_short"` 和 `scan_pack_size=7`。保留 batch 8、
34 帧、253 频点以及全部有效位置。每条序列先在末尾补到下一个 4 的倍数，
再独立做通道连续的因果卷积。卷积后清零补位，在这些位置让状态转移系数归零。
仅扫描时合并各行。每组最多 256 个位置，本配方每组 7×36=252，输出丢弃全部补位。
`scan_pack_size` 是每组行数上限。长轴、验证、增量推理、无法表示有效复位值等情况走原实现。

该后端可用 FP32 或 AMP。新配方的 BF16 只作用于训练前向，损失与验证用 FP32。
参数、输入输出约定和 checkpoint 键保持不变。混合精度有舍入差异，需独立评估收敛和精度。

### 论文配方的双轴 256 对齐

[原生 16 kHz 论文配方](../../integrations/locata/configs/tf_mamba_dicit_native16k_paper.toml)
启用 `scan_backend="aligned_256"`，沿用每组 7 行的复位规则。仅 CUDA 训练且开启梯度时补齐。

- 频率轴先按有效频点确定正向或逆向顺序。每个方向各自在 253 个位置末尾补 3 个零，
  执行因果 Mamba，裁回 253 个位置后再恢复顺序、合并双向输出。
- 时间轴仍逐行做因果卷积。仅在打包长度为 252 时，给整组的扫描输入末尾补 4 个零，
  扫描后先裁回 252，再投影和拆行。每行的边界和复位位置不变。

其他长度沿用 `aligned_short` 的处理。前端仍输出 34×253，验证、无梯度调用及增量推理使用原路径。
两种后端的权重可以严格互载。旧配置和已保存的 `aligned_short` checkpoint 仍按旧长度运行。
扫描内核的浮点归约顺序可能变化，连续更新的参数不保证逐位一致。
