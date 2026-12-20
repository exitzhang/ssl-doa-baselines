"""Epoch-boundary resume must keep optimizer, schedule and prior best."""
import logging
from types import SimpleNamespace

import pytest
import torch

from integrations.locata.adapter import _optimizer_and_scheduler, _resume_tf_mamba
from integrations.locata.run import build_parser


def test_resume_keeps_epoch_budget_moments_and_previous_best(tmp_path):
    def make_trainer():
        model = torch.nn.Linear(3, 1)
        opt, schedule = _optimizer_and_scheduler(model, {"scheduler": "cosine"}, 100)
        return SimpleNamespace(model=model, optimizer=opt, scheduler=schedule,
                               scaler=torch.cuda.amp.GradScaler(enabled=False),
                               logger=logging.getLogger("test"), best_path=tmp_path / "copy.pth")

    old = make_trainer()
    for _ in range(5):
        old.optimizer.zero_grad()
        old.model(torch.ones(2, 3)).sum().backward()
        old.optimizer.step()
        old.scheduler.step()
    state = dict(model_state_dict=old.model.state_dict(), epoch=4, next_epoch=5,
                 total_epochs=100, seed=42, trigger_times=1, best_val_loss=2.5,
                 scheduler_state_dict=old.scheduler.state_dict(), scaler_state_dict={},
                 optimizer_state_dict=old.optimizer.state_dict())
    last = tmp_path / "last.pth"
    torch.save(state, last)
    torch.save(dict(epoch=2, val_loss=2.5, model_state_dict=old.model.state_dict()),
               tmp_path / "best.pth")
    new = make_trainer()
    with pytest.raises(ValueError, match="budget"):
        _resume_tf_mamba(new, last, 95, 42)
    _resume_tf_mamba(new, last, 100, 42)
    assert (new.start_epoch, new.epochs, new.total_epochs) == (5, 95, 100)
    assert new.scheduler.state_dict() == old.scheduler.state_dict()
    assert new.best_val_loss == 2.5 and new.trigger_times == 1
    assert new.best_path.read_bytes() == (tmp_path / "best.pth").read_bytes()
    for trainer in (old, new):
        trainer.optimizer.zero_grad()
        trainer.model(torch.ones(2, 3)).sum().backward()
        trainer.optimizer.step()
    for a, b in zip(new.model.parameters(), old.model.parameters()):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    args = build_parser().parse_args(["--config", "recipe.toml", "train",
                                      "--resume", str(last), "--epochs", "100"])
    assert args.resume == str(last) and args.epochs == 100
