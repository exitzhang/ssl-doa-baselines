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


@pytest.mark.parametrize("backend", ["packed_short", "aligned_short", "aligned_256"])
def test_model_axis_routing_checkpoint_and_no_global_mutation(tmp_path, backend):
    from ssl_doa_baselines.tf_mamba.packed_scan import AlignedShortMamba, PaddedFrequencyMamba
    expected = PackedShortMamba if backend == "packed_short" else AlignedShortMamba
    frequency = PaddedFrequencyMamba if backend == "aligned_256" else Mamba
    from mamba_ssm.modules import mamba_simple
    scan = mamba_simple.selective_scan_fn
    original_forward = Mamba.forward
    cfg = dict(sample_rate=16000, input_sample_rate=16000, n_fft=512,
               hop_length=160, d_model=8, num_blocks=2, expand_factors=[2, 2], d_state=8)
    reference = build_model("tf_mamba", cfg).cuda().eval()
    packed = build_model("tf_mamba", dict(cfg, scan_backend=backend)).cuda().train()
    packed.load_state_dict(reference.state_dict(), strict=True)
    for block in packed.blocks:
        for direction in ("forward_mamba", "backward_mamba"):
            assert type(getattr(block.temporal_mamba.bimamba, direction)) is frequency
            short = getattr(block.frequency_mamba.bimamba, direction)
            assert isinstance(short, expected)
            if isinstance(short, AlignedShortMamba):
                assert short.pad_to_256 == (backend == "aligned_256")
    packed(torch.randn(2, 5334, 3, device="cuda")).mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in packed.parameters())
    assert mamba_simple.selective_scan_fn is scan and Mamba.forward is original_forward
    path = tmp_path / "packed.pth"
    save_checkpoint(path, packed)
    loaded = load_model(path, device="cuda")
    assert loaded.config["scan_backend"] == backend
    assert list(loaded.state_dict()) == list(reference.state_dict())
    packed.eval()
    wave = torch.randn(1, 5334, 3, device="cuda")
    with torch.no_grad():
        torch.testing.assert_close(loaded(wave), packed(wave), atol=0, rtol=0)
    # Both checkpoint directions keep the original parameter names and shapes.
    reference.load_state_dict(loaded.state_dict(), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(reference(wave), loaded(wave), atol=0, rtol=0)


def test_frequency_padding_follows_reversal_and_skips_inference(monkeypatch):
    from ssl_doa_baselines.tf_mamba.model import TemporalMambaBlock

    layer = TemporalMambaBlock(16, scan_backend="aligned_256").cuda()
    calls = []

    def record(self, hidden_states, inference_params=None):
        calls.append((hidden_states, inference_params))
        return hidden_states

    monkeypatch.setattr(Mamba, "forward", record)
    x = torch.randn(2, 253, 16, device="cuda")
    assert torch.equal(layer.bimamba(x), x)
    assert len(calls) == 2
    for (padded, _), original in zip(calls, (x, x.flip(1))):
        assert padded.shape == (2, 256, 16)
        assert torch.equal(padded[:, :253], original)
        assert torch.count_nonzero(padded[:, 253:]) == 0

    direction = layer.bimamba.forward_mamba
    with torch.no_grad():
        assert direction(x) is x
    token = object()
    assert direction(x, inference_params=token) is x and calls[-1][1] is token
    other = x[:, :84]
    assert direction(other) is other
    assert direction.eval()(x) is x


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_frequency_padding_outputs_and_gradients(dtype):
    from ssl_doa_baselines.tf_mamba.model import TemporalMambaBlock
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 CUDA required")
    torch.manual_seed(42)
    ref = TemporalMambaBlock(64).cuda()
    fast = TemporalMambaBlock(64, scan_backend="aligned_256").cuda()
    fast.load_state_dict(ref.state_dict(), strict=True)
    x = torch.randn(2, 64, 3, 253, device="cuda", requires_grad=True)
    y = x.detach().clone().requires_grad_()
    with torch.cuda.amp.autocast(enabled=dtype != torch.float32, dtype=dtype):
        a, b = ref(x), fast(y)
    upstream = torch.randn_like(a)
    a.backward(upstream)
    b.backward(upstream)
    tol = 2e-5 if dtype == torch.float32 else 0.03
    for actual, expected in [(b, a), (y.grad, x.grad)] + [
            (q.grad, p.grad) for p, q in zip(ref.parameters(), fast.parameters())]:
        assert (actual - expected).norm() <= tol * expected.norm()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("length,pad_to_256,shape", [
    (34, False, (3, 128, 252)), (34, True, (3, 128, 256)),
    (64, False, (6, 128, 204)), (64, True, (6, 128, 204)),
])
def test_aligned_short_equivalence_and_isolation(dtype, length, pad_to_256, shape, monkeypatch):
    from ssl_doa_baselines.tf_mamba import packed_scan
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 CUDA required")
    torch.manual_seed(42)
    ref = Mamba(64).cuda()
    fast = packed_scan.AlignedShortMamba(64, pad_to_256=pad_to_256).cuda()
    fast.load_state_dict(ref.state_dict(), strict=True)
    shapes = []

    def record(u, *args, **kwargs):
        shapes.append(tuple(u.shape))
        return selective_scan_fn(u, *args, **kwargs)

    monkeypatch.setattr(packed_scan, "selective_scan_fn", record)
    x = torch.randn(17, 64, length, device="cuda").transpose(1, 2).requires_grad_()
    y = x.detach().clone().requires_grad_()
    other = y.detach().clone()
    other[:5] *= 100
    with torch.cuda.amp.autocast(enabled=dtype != torch.float32, dtype=dtype):
        a, b = ref(x), fast(y)
        changed = fast(other)
    assert shapes == [shape] * 2
    assert torch.equal(b[5:], changed[5:])
    grad = torch.autograd.grad(b[5].float().sum(), y, retain_graph=True)[0]
    assert grad[5].norm() > 0
    assert torch.count_nonzero(grad[:5]) == torch.count_nonzero(grad[6:]) == 0
    upstream = torch.randn_like(a)
    a.backward(upstream)
    b.backward(upstream)
    tol = {torch.float32: 2e-5, torch.float16: 0.005, torch.bfloat16: 0.03}[dtype]
    for actual, expected in [(b, a), (y.grad, x.grad)] + [
            (q.grad, p.grad) for p, q in zip(ref.parameters(), fast.parameters())]:
        assert (actual.float() - expected.float()).norm() <= tol * expected.float().norm()


@pytest.mark.parametrize("pad_to_256", [False, True])
def test_aligned_fallback_on_unrepresentable_reset(monkeypatch, pad_to_256):
    from ssl_doa_baselines.tf_mamba.packed_scan import AlignedShortMamba
    layer = AlignedShortMamba(16, pad_to_256=pad_to_256).cuda()
    layer.A_log.data.fill_(-20.)
    monkeypatch.setattr(Mamba, "forward", lambda self, x: x)
    x = torch.randn(17, 34, 16, device="cuda")
    with torch.cuda.amp.autocast(dtype=torch.float16):
        assert layer(x) is x


def test_bf16_trainer_objective_and_fp32_loss():
    from integrations.locata.adapter import tf_mamba_precision
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 CUDA required")

    def loss_fn(pred, target):
        assert not torch.is_autocast_enabled() and pred.dtype == torch.float32
        return (pred - target).square().mean()

    options = tf_mamba_precision(dict(amp=True, amp_dtype="bf16"), loss_fn)
    assert not options["use_amp"]
    model = build_model("tf_mamba", dict(sample_rate=16000, n_fft=512, hop_length=160,
                        num_blocks=1, expand_factors=[2], scan_backend="aligned_short")).cuda()
    dtypes = []
    model.register_forward_hook(lambda m, args, out: dtypes.append(out.dtype))
    x = torch.randn(1, 5334, 3, device="cuda")
    loss, terms = options["training_objective"](model, x, torch.zeros(1, 181, device="cuda"))
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    assert not terms
    with torch.no_grad():
        model.eval()(x)
    assert dtypes == [torch.bfloat16, torch.float32]
