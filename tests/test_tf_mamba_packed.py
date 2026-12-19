"""CUDA contracts for short-sequence packing, isolation and checkpoint reuse."""
import pytest
import torch

pytest.importorskip("mamba_ssm")
from mamba_ssm import Mamba
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
from ssl_doa_baselines.api import build_model, load_model, save_checkpoint
from ssl_doa_baselines.tf_mamba.packed_scan import PackedShortMamba, packed_selective_scan

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Mamba required")


def _scan_inputs(batch, length, *, a_scale=1.0, bias=-3.0):
    channels, state = 8, 8
    return [torch.randn(batch, channels, length, device="cuda") * 0.2,
            torch.randn(batch, channels, length, device="cuda") * 0.3,
            -torch.arange(1, state + 1, device="cuda").float()[None].repeat(channels, 1) * a_scale,
            torch.randn(batch, state, length, device="cuda") * 0.3,
            torch.randn(batch, state, length, device="cuda") * 0.3,
            torch.ones(channels, device="cuda"),
            torch.randn(batch, channels, length, device="cuda") * 0.2,
            torch.full((channels,), float(bias), device="cuda")]


def _ordinary(values):
    u, delta, A, B, C, D, z, bias = values
    return selective_scan_fn(u, delta, A, B, C, D, z=z,
                             delta_bias=bias, delta_softplus=True)


@pytest.mark.parametrize("batch,length,scale,bias", [
    (1, 1, 1.0, -3.0), (3, 7, 1.0, -3.0), (17, 34, 1.0, -3.0),
    (17, 64, 0.001, -3.0), (3, 34, 1.0, 10000.0),
])
def test_scan_outputs_and_all_input_gradients(batch, length, scale, bias):
    torch.manual_seed(42)
    values = _scan_inputs(batch, length, a_scale=scale, bias=bias)
    ref = [x.detach().clone().requires_grad_() for x in values]
    new = [x.detach().clone().requires_grad_() for x in values]
    expected = _ordinary(ref)
    actual = packed_selective_scan(*new, pack_size=16)
    gradient = torch.randn_like(expected)
    expected.backward(gradient)
    actual.backward(gradient)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    for first, second in zip(ref, new):
        torch.testing.assert_close(second.grad, first.grad, atol=2e-5, rtol=2e-4)


def test_scan_reset_blocks_cross_row_outputs_and_gradients():
    values = _scan_inputs(17, 34)
    values[0][0] = 10000.0
    values[0].requires_grad_()
    before = packed_selective_scan(*values)
    before[1].sum().backward()
    assert torch.count_nonzero(values[0].grad[0]) == 0
    changed = [x.detach().clone() for x in values]
    changed[0][0] *= -100.0
    after = packed_selective_scan(*changed)
    torch.testing.assert_close(after[1:], before[1:], atol=0, rtol=0)


def test_zero_A_uses_ordinary_scan_without_cross_row_leakage():
    values = _scan_inputs(3, 34)
    values[2].zero_()
    torch.testing.assert_close(packed_selective_scan(*values), _ordinary(values),
                                atol=0, rtol=0)


def test_mamba_parameters_noncontiguous_inputs_and_gradients():
    reference = Mamba(16, d_state=8).cuda().train()
    packed = PackedShortMamba(16, d_state=8).cuda().train()
    assert list(reference.state_dict()) == list(packed.state_dict())
    packed.load_state_dict(reference.state_dict(), strict=True)
    x = torch.randn(17, 16, 34, device="cuda").transpose(1, 2)
    first = x.detach().requires_grad_()
    second = x.detach().clone().requires_grad_()
    a = reference(first)
    b = packed(second)
    gradient = torch.randn_like(a)
    a.backward(gradient)
    b.backward(gradient)
    torch.testing.assert_close(b, a, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(second.grad, first.grad, atol=2e-5, rtol=2e-4)
    for p, q in zip(reference.parameters(), packed.parameters()):
        torch.testing.assert_close(q.grad, p.grad, atol=2e-4, rtol=2e-3)


@pytest.mark.parametrize("mode", ["eval", "no_grad", "amp", "long", "incremental"])
def test_unsupported_calls_use_original_forward(monkeypatch, mode):
    model = PackedShortMamba(8, d_state=8).cuda().train()
    x = torch.randn(3, 65 if mode == "long" else 34, 8, device="cuda")
    calls = []

    def original(self, hidden_states, inference_params=None):
        calls.append(inference_params)
        return hidden_states

    monkeypatch.setattr(Mamba, "forward", original)
    if mode == "eval":
        model.eval()
    with torch.no_grad() if mode == "no_grad" else torch.enable_grad():
        with torch.cuda.amp.autocast(enabled=mode == "amp"):
            token = object() if mode == "incremental" else None
            assert model(x, inference_params=token) is x
    assert calls == [token]


def test_model_axis_routing_checkpoint_and_no_global_mutation(tmp_path):
    from mamba_ssm.modules import mamba_simple
    scan = mamba_simple.selective_scan_fn
    original_forward = Mamba.forward
    cfg = dict(sample_rate=16000, input_sample_rate=16000, n_fft=512,
               hop_length=160, d_model=8, num_blocks=2, expand_factors=[2, 2], d_state=8)
    reference = build_model("tf_mamba", cfg).cuda().eval()
    packed = build_model("tf_mamba", dict(cfg, scan_backend="packed_short")).cuda().train()
    packed.load_state_dict(reference.state_dict(), strict=True)
    for block in packed.blocks:
        assert type(block.temporal_mamba.bimamba.forward_mamba) is Mamba
        assert isinstance(block.frequency_mamba.bimamba.forward_mamba, PackedShortMamba)
    packed(torch.randn(2, 5334, 3, device="cuda")).mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in packed.parameters())
    assert mamba_simple.selective_scan_fn is scan and Mamba.forward is original_forward
    path = tmp_path / "packed.pth"
    save_checkpoint(path, packed)
    loaded = load_model(path, device="cuda")
    assert loaded.config["scan_backend"] == "packed_short"
    assert list(loaded.state_dict()) == list(reference.state_dict())
    packed.eval()
    wave = torch.randn(1, 5334, 3, device="cuda")
    with torch.no_grad():
        torch.testing.assert_close(loaded(wave), packed(wave), atol=0, rtol=0)
    # Both checkpoint directions keep the original parameter names and shapes.
    reference.load_state_dict(loaded.state_dict(), strict=True)
