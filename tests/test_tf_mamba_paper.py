"""The paper recipe changes TF-Mamba training, preserving the benchmark data."""
from pathlib import Path

import pytest
import torch

from integrations.locata import adapter
from ssl_doa_baselines.config import load_toml

CONFIGS = Path(__file__).resolve().parents[1] / "integrations/locata/configs"
PAPER = load_toml(CONFIGS / "tf_mamba_dicit_native16k_paper.toml")
CONTROL = load_toml(CONFIGS / "tf_mamba_dicit_native16k_bf16.toml")


def test_paper_recipe_and_step_boundaries():
    assert PAPER["model"] == dict(CONTROL["model"], activation="tanh",
                                  scan_backend="aligned_256")
    assert PAPER["data"] == CONTROL["data"]
    assert PAPER["decode"] == dict(CONTROL["decode"], source_column=5)
    cfg = PAPER["train"]
    assert cfg["loss"] == "mse" and cfg["epochs"] == 100
    assert cfg["eval_every"] * cfg["patience"] == 20
    opt, schedule = adapter._optimizer_and_scheduler(torch.nn.Linear(1, 1), cfg, 100)
    assert isinstance(opt, torch.optim.AdamW)
    assert isinstance(schedule, torch.optim.lr_scheduler.StepLR)
    for epoch in range(100):
        assert opt.param_groups[0]["lr"] == pytest.approx(1e-3 * 0.5 ** (epoch // 20))
        opt.step()
        schedule.step()


@pytest.mark.parametrize("change", [
    {"step_size": 0}, {"step_size": 1.5}, {"scheduler_gamma": 1.0},
    {"scheduler_gamma": None}, {"scheduler": "typo"},
])
def test_invalid_schedule_fails_closed(change):
    with pytest.raises(ValueError):
        adapter._optimizer_and_scheduler(
            torch.nn.Linear(1, 1), dict(PAPER["train"], **change), 100)


@pytest.mark.parametrize("paper", [False, True])
def test_trainer_and_bf16_objective_receive_same_loss(tmp_path, monkeypatch, paper):
    recipe = PAPER if paper else CONTROL
    legacy_loss = torch.nn.functional.l1_loss  # stand-in for LOCATA's composite loss
    expected = torch.nn.functional.mse_loss if paper else legacy_loss
    captured = {}

    def precision(cfg, loss_fn):
        assert cfg["amp_dtype"] == "bf16"
        captured["objective"] = loss_fn
        return {"use_amp": False}

    class Trainer:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def train(self):
            torch.save({"model_state_dict": model.state_dict()}, tmp_path / "best.pth")

        def close(self):
            pass

    monkeypatch.setattr(adapter, "locata_symbols", lambda: {
        "Trainer": Trainer, "mse_kl_loss": legacy_loss})
    monkeypatch.setattr(adapter, "tf_mamba_precision", precision)
    monkeypatch.setattr(adapter, "build_heatmap_dataset", lambda *a, **kw: [0])
    model = torch.nn.Linear(1, 1)
    model.model_name = "tf_mamba"
    model.config = recipe["model"]
    adapter.train_tf_mamba(
        model, dict(recipe["data"], train_root="train", val_root="val"),
        recipe["train"], device_index=0, out_dir=str(tmp_path),
        seed=42, log_dir=str(tmp_path), log_path=str(tmp_path / "train.log"))
    assert captured["objective"] is captured["loss_fn"] is expected
    scheduler = torch.optim.lr_scheduler
    assert isinstance(captured["scheduler"], scheduler.StepLR if paper
                      else scheduler.CosineAnnealingLR)
    assert captured["patience"] == (4 if paper else 6)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
                    reason="BF16 CUDA required")
def test_paper_bf16_update_and_checkpoint(tmp_path):
    pytest.importorskip("mamba_ssm")
    from integrations.locata.run import _model_from_cfg
    from ssl_doa_baselines.api import load_model, save_checkpoint

    model = _model_from_cfg(PAPER, "cuda")
    wave = torch.randn(1, 5334, 3, device="cuda")
    labels = torch.zeros(1, 181, device="cuda")
    labels[0, 90] = 1
    opt, _ = adapter._optimizer_and_scheduler(model, PAPER["train"], 100)
    objective = adapter.tf_mamba_precision(
        PAPER["train"], adapter.tf_mamba_loss(PAPER["train"]))["training_objective"]
    before = model.decoder.fc.weight.detach().clone()
    loss, _ = objective(model, wave, labels)
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    opt.step()
    assert not torch.equal(before, model.decoder.fc.weight)
    path = tmp_path / "paper.pth"
    save_checkpoint(path, model, config=PAPER)
    loaded = load_model(path, device="cuda")
    assert loaded.decoder.activation == "tanh"
    assert loaded.scan_backend == "aligned_256"
    with torch.no_grad():
        torch.testing.assert_close(loaded(wave), model.eval()(wave))
