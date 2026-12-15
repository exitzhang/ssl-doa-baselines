import json
import random

import numpy as np
import pytest
import torch

from integrations.locata import adapter
from ssl_doa_baselines.api import build_model


@pytest.mark.parametrize("rate,length", [(48000, 16000), (16000, 5334)])
def test_audio_contract_uses_declared_rate(tmp_path, rate, length):
    (tmp_path / "dataset_meta.json").write_text(json.dumps({
        "fs": rate, "source_num_samples": length,
        "mic_output_num_samples": length,
    }))
    cfg = {"train_root": str(tmp_path), "sample_rate": rate,
           "target_num_samples": length}
    assert adapter.check_audio_contract(cfg, split="train")["sample_rate"] == rate
    with pytest.raises(ValueError, match="expected"):
        adapter.check_audio_contract(dict(cfg, sample_rate=8000), split="train")


def test_dicit_checks_source_headers_and_passes_output_contract(tmp_path, monkeypatch):
    import soundfile as sf

    (tmp_path / "wavs").mkdir()
    (tmp_path / "metadata").mkdir()
    sf.write(tmp_path / "wavs/clip.wav", np.zeros((16000, 9)), 48000)
    (tmp_path / "metadata/clip.json").write_text("{}")
    cfg = {"dicit_root": str(tmp_path), "sample_rate": 16000,
           "target_num_samples": 5334, "segment_duration": 1 / 3,
           "dicit_source_sample_rate": 48000, "dicit_source_num_samples": 16000}
    record = adapter.check_audio_contract(cfg, split="dicit")
    assert record["sample_rate"] == 48000 and record["num_samples"] == 16000
    captured = {}

    def create(**kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(adapter, "locata_symbols", lambda: {
        "create_locata_dataset": create, "angle_collate": lambda batch: batch})
    adapter.build_dicit_loader(str(tmp_path), cfg, batch_size=1, num_workers=0)
    assert captured["output_sample_rate"] == 16000
    assert captured["segment_duration"] == 1 / 3


class _RandomAudio(torch.utils.data.Dataset):
    def __init__(self):
        from types import SimpleNamespace
        self.noise_fn = SimpleNamespace(rng=np.random.RandomState(123))

    def __len__(self):
        return 3

    def __getitem__(self, index):
        return np.array([np.random.rand(), random.random(), self.noise_fn.rng.rand()])


def test_validation_noise_is_stable_across_order_workers_and_preserves_rng():
    base = _RandomAudio()
    ds = adapter._FixedValidationNoise(base, 42)
    np.random.seed(321)
    random.seed(321)
    expected_np = np.random.rand()
    expected_py = random.random()
    expected_local = base.noise_fn.rng.rand()
    np.random.seed(321)
    random.seed(321)
    base.noise_fn.rng.seed(123)
    first = ds[0]
    ds[2]
    assert np.array_equal(first, ds[0])
    assert not np.array_equal(first, ds[1])
    assert np.random.rand() == expected_np
    assert random.random() == expected_py
    assert base.noise_fn.rng.rand() == expected_local


def test_ipdnet_native16k_loss_and_identity_frontend():
    model = build_model("ipdnet", {
        "mic_positions": [[.04, 0, 0], [0, 0, 0], [-.04, 0, 0]],
        "input_sample_rate": 16000, "stft_sample_rate": 16000,
        "hidden_size": 8, "n_az": 37,
    })
    assert isinstance(model.frontend.resampler, torch.nn.Identity)
    loss = model.training_loss(torch.randn(2, 5334, 3), [
        np.array([[30., 90.]]), np.array([[80., 90.], [120., 90.]])])
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
