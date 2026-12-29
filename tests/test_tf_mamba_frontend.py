"""CPU coverage of the real TF-Mamba front end without CUDA-only Mamba blocks."""

from pathlib import Path

import pytest
import torch

from ssl_doa_baselines.api import build_model, load_model, save_checkpoint
from ssl_doa_baselines.config import load_toml


def _model(**overrides):
    return build_model("tf_mamba", {
        "num_mics": 3, "sample_rate": 16000, "input_sample_rate": 48000,
        "n_fft": 512, "hop_length": 160, "d_model": 4,
        "num_blocks": 0, "expand_factors": [], **overrides,
    })


def _capture_features(model, waveform):
    captured = {}
    hook = model.encoder.register_forward_pre_hook(
        lambda module, inputs: captured.update(features=inputs[0].detach()))
    try:
        output = model(waveform)
    finally:
        hook.remove()
    return output, captured["features"]


def test_matched_physical_grid_duration_and_channel_order():
    original = _model(sample_rate=48000, n_fft=1536, hop_length=480).eval()
    resampled = _model().eval()
    wave = torch.randn(1, 16000, 1).repeat(1, 1, 3)
    with torch.no_grad():
        _, old_features = _capture_features(original, wave)
        output, features = _capture_features(resampled, wave)
    assert output.shape == (1, 181)
    # 34 time frames and 253 bins from 125 through 8000 Hz in both recipes.
    assert features.shape == old_features.shape == (1, 6, 34, 253)
    assert torch.equal(original.freqs[original.freq_slice],
                       resampled.freqs[resampled.freq_slice])
    for channel in (1, 2):
        assert torch.equal(features[:, 0], features[:, channel])
        assert torch.equal(features[:, 3], features[:, 3 + channel])


def test_resampling_preserves_tone_frequency_and_suppresses_aliasing():
    model = _model().eval()
    time = torch.arange(16000) / 48000.0
    low = torch.sin(2 * torch.pi * 1000 * time)
    high = torch.sin(2 * torch.pi * 12000 * time)
    wave = torch.stack([low, high, low], dim=-1)[None]
    with torch.no_grad():
        _, features = _capture_features(model, wave)
    magnitude = torch.complex(features[:, :3], features[:, 3:]).abs()
    # Ignore the reflection-padding/filter transients at the clip boundaries.
    spectrum = magnitude[0, :, 2:-2].mean(dim=1)
    freqs = model.freqs[model.freq_slice]
    assert freqs[spectrum[0].argmax()].item() == 1000.0
    assert spectrum[1].max() < 0.01 * spectrum[0].max()


def test_backward_through_resampler_and_encoder():
    model = _model()
    wave = torch.randn(2, 16000, 3, requires_grad=True)
    output = model(wave)
    output.square().mean().backward()
    assert torch.isfinite(output).all()
    assert wave.grad is not None and torch.isfinite(wave.grad).all()
    assert wave.grad.abs().sum() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in model.parameters())


@pytest.mark.parametrize("legacy", [False, True])
def test_checkpoint_roundtrip_and_legacy_48khz(tmp_path, legacy):
    model = (_model(sample_rate=48000, n_fft=1536, hop_length=480)
             if legacy else _model()).eval()
    if legacy:
        # Historical checkpoints have no input_sample_rate or resampler buffers.
        model.config.pop("input_sample_rate")
        assert isinstance(model.resampler, torch.nn.Identity)
    path = tmp_path / "checkpoint.pth"
    save_checkpoint(path, model)
    loaded = load_model(path)
    assert loaded.input_sample_rate == 48000
    assert loaded.sample_rate == (48000 if legacy else 16000)
    wave = torch.randn(1, 16000, 3)
    with torch.no_grad():
        assert torch.allclose(model(wave), loaded(wave), atol=1e-6)


def test_16khz_recipe_preserves_training_and_data_protocol():
    root = Path(__file__).resolve().parents[1] / "integrations/locata/configs"
    original = load_toml(root / "tf_mamba_dicit.toml")
    new = load_toml(root / "tf_mamba_dicit_16k.toml")
    for section in ("run", "train", "data", "decode"):
        assert new[section] == original[section]
    expected = dict(original["model"], input_sample_rate=48000,
                    sample_rate=16000, n_fft=512, hop_length=160)
    assert new["model"] == expected


def test_packed_recipe_only_changes_scan_backend():
    root = Path(__file__).resolve().parents[1] / "integrations/locata/configs"
    original = load_toml(root / "tf_mamba_dicit_16k.toml")
    packed = load_toml(root / "tf_mamba_dicit_16k_packed.toml")
    for section in ("run", "train", "data", "decode"):
        assert packed[section] == original[section]
    assert packed["model"] == dict(original["model"], scan_backend="packed_short",
                                    scan_pack_size=16)


@pytest.mark.parametrize("options", [
    {"scan_backend": "unknown"}, {"scan_pack_size": 0},
    {"scan_pack_size": 1.5}, {"scan_pack_size": True},
])
def test_invalid_scan_options_are_rejected(options):
    with pytest.raises(ValueError):
        _model(**options)


@pytest.mark.parametrize("backend", ["packed_short", "aligned_short", "aligned_256"])
def test_scan_config_roundtrip_and_legacy_defaults(tmp_path, backend):
    packed = _model(scan_backend=backend, scan_pack_size=8)
    path = tmp_path / "packed.pth"
    save_checkpoint(path, packed)
    loaded = load_model(path)
    assert loaded.scan_backend == backend
    assert loaded.scan_pack_size == 8
    legacy = _model()
    legacy.config.pop("scan_backend")
    legacy.config.pop("scan_pack_size")
    save_checkpoint(tmp_path / "legacy.pth", legacy)
    assert load_model(tmp_path / "legacy.pth").scan_backend == "cuda"


def test_native_aligned_bf16_recipe_and_legacy_precision():
    from integrations.locata.adapter import tf_mamba_precision
    root = Path(__file__).resolve().parents[1] / "integrations/locata/configs"
    expected = load_toml(root / "tf_mamba_dicit_native16k_30k.toml")
    expected["model"].update(scan_backend="aligned_short", scan_pack_size=7)
    expected["train"].update(amp=True, amp_dtype="bf16")
    assert load_toml(root / "tf_mamba_dicit_native16k_bf16.toml") == expected
    for flag in (True, False):
        assert tf_mamba_precision(dict(amp=flag), None) == {"use_amp": flag}
    for cfg in [dict(amp=False, amp_dtype="bf16"), dict(amp=True, amp_dtype="bad")]:
        with pytest.raises(ValueError):
            tf_mamba_precision(cfg, None)
