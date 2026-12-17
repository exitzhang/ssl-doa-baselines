"""Native 16 kHz ingress, frontend equivalence and production-model smoke tests."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from integrations.locata import run as runner
from ssl_doa_baselines.api import build_model, load_model, save_checkpoint
from ssl_doa_baselines.config import load_toml

CONFIGS = Path(__file__).resolve().parents[1] / 'integrations/locata/configs'
MIC = [[0.04, 0, 1.2], [0, 0, 1.2], [-0.04, 0, 1.2]]
RECIPES = ['ipdnet2_small_dicit_native16k_30k.toml',
           'tf_mamba_dicit_native16k_30k.toml']


def recipe_model(filename):
    cfg = load_toml(CONFIGS / filename)
    kwargs = dict(cfg['model'])
    name = kwargs.pop('name')
    if name == 'ipdnet2_small':
        kwargs['mic_positions'] = MIC
    return cfg, build_model(name, kwargs)


@pytest.mark.parametrize('filename', RECIPES)
def test_native_recipe_model_checkpoint_and_input_rate(tmp_path, filename):
    pytest.importorskip('mamba_ssm')
    cfg, model = recipe_model(filename)
    runner._check_model_input_rate(model, cfg['data'])
    with pytest.raises(ValueError, match='input_sample_rate'):
        runner._check_model_input_rate(model, dict(cfg['data'], sample_rate=48000))
    frontend = model.frontend if model.model_name == 'ipdnet2_small' else model
    assert isinstance(frontend.resampler, torch.nn.Identity)
    checkpoint = tmp_path / 'checkpoint.pth'
    save_checkpoint(checkpoint, model, config=cfg)
    reloaded = load_model(checkpoint)
    assert reloaded.config == model.config
    assert all(torch.equal(value, reloaded.state_dict()[key])
               for key, value in model.state_dict().items())


def test_legacy_tf_mamba_input_rate_defaults_to_analysis_rate():
    model = SimpleNamespace(config={'sample_rate': 48000})
    runner._check_model_input_rate(model, {})
    with pytest.raises(ValueError, match='input_sample_rate'):
        runner._check_model_input_rate(model, {'sample_rate': 16000})


def test_native_tf_mamba_matches_external_resampling_and_physical_grid():
    cfg = load_toml(CONFIGS / RECIPES[1])
    kwargs = dict(cfg['model'])
    kwargs.pop('name')
    kwargs.update(d_model=4, num_blocks=0, expand_factors=[])
    native = build_model('tf_mamba', kwargs).eval()
    old = build_model('tf_mamba', dict(kwargs, input_sample_rate=48000)).eval()
    native.load_state_dict({k: v for k, v in old.state_dict().items()
                            if not k.startswith('resampler.')})
    wave48 = torch.randn(1, 16000, 3)
    wave16 = old.resampler(wave48.transpose(1, 2)).transpose(1, 2).contiguous()
    assert wave16.shape == (1, 5334, 3)
    features = {}
    hook = native.encoder.register_forward_pre_hook(
        lambda _module, args: features.update(shape=tuple(args[0].shape)))
    try:
        with torch.no_grad():
            assert torch.allclose(old(wave48), native(wave16), atol=1e-6)
    finally:
        hook.remove()
    assert features['shape'] == (1, 6, 34, 253)
    freqs = native.freqs[native.freq_slice]
    assert freqs[0] == 125 and freqs[-1] == 8000


@pytest.mark.skipif(not torch.cuda.is_available(), reason='full Mamba requires CUDA')
@pytest.mark.parametrize('filename', RECIPES)
def test_native_production_model_cuda_update_decode_and_reload(tmp_path, filename):
    pytest.importorskip('mamba_ssm')
    from ssl_doa_baselines.api import predict

    cfg, model = recipe_model(filename)
    model.cuda()
    wave = torch.randn(1, 5334, 3, device='cuda')
    angles = [np.array([[30., 90.], [100., 90.]])]
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    if model.model_name == 'tf_mamba':
        loss = model.training_loss(wave, angles, sigma_bins=cfg['data']['label_sigma'])
        decode = {'threshold_ratio': .3, 'max_sources': 3}
    else:
        loss = model.training_loss(wave, angles)
        decode = {'threshold_abs': -.15, 'max_sources': 3}
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(grad).all() for grad in grads)
    assert sum(grad.abs().sum().item() for grad in grads) > 0
    optimizer.step()
    model.eval()
    detections = predict(model, wave, decode=decode, device='cuda')
    assert len(detections) == 1 and len(detections[0]) <= 3
    checkpoint = tmp_path / 'checkpoint.pth'
    save_checkpoint(checkpoint, model, config=cfg)
    reloaded = load_model(checkpoint, device='cuda').eval()
    assert predict(reloaded, wave, decode=decode, device='cuda') == detections
