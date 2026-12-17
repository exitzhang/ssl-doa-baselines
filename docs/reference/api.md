# 安装与独立预测 API

范围：本仓库包 API。2026-12-01 核对 [api.py](../../src/ssl_doa_baselines/api.py)、[CLI](../../src/ssl_doa_baselines/cli.py)、[pyproject.toml](../../pyproject.toml) 与原使用说明。

在匹配 torch/CUDA 的环境安装：

```bash
pip install -e ".[all]"
pip install mamba-ssm==2.1.0 --no-build-isolation
```

模型可选依赖以 pyproject extras 为准；TF-Mamba/IPDnet2-Small 需要 CUDA 构建的 Mamba，IPDnet 系列需要 torchaudio。包本身不 import LOCATA；适配层才依赖所指定的 LOCATA 源码。

```python
from ssl_doa_baselines.api import build_model, load_model, predict, predict_native

model = load_model("runs/example/checkpoint.pth", device="cuda")
detections = predict(model, waveform, decode={"threshold_abs": -0.4})
```

`waveform` 形状为 `(T,C)` 或 `(B,T,C)`，采样率必须符合该模型的输入配置；API 不从裸数组自动识别实际采样率。
checkpoint 内嵌模型配置，按此重建模型；这与 LOCATA 主仓库保留旧容器格式的约定不同。
`predict` 返回每片段检测集合，`predict_native` 返回原生输出。

IPDnet/IPDnet2-Small 的 `predict` 要求显式有限的 `threshold_abs`，不提供安全默认工作点。
模型分数类型见 [前端参考](frontends.md)。示例中的 -0.4 只说明负 MSE 语义，不代表所有 checkpoint 的正式阈值。

```bash
ssl-doa-baselines predict \
  --checkpoint runs/example/checkpoint.pth --audio clip.wav \
  --validation runs/example/validation.json
```

或用 `--threshold-abs=...`，两种方式互斥。验证文件按 checkpoint SHA-256、模型键、分数类型与比较方向检查身份，移动文件不改变其权重身份。

```bash
python -m pytest tests -q
```

CPU 单元检查与 CUDA/Mamba 端到端检查分别解释；旧记录中的通过状态仅适用于对应代码和环境，不等于此次已重新验证模型。
