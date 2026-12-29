#!/usr/bin/env python
"""Compare original and packed TF-Mamba training steps on one real-data batch.

This is a bounded performance/correctness probe, not a training launcher.
Only the requested JSON output is written; existing runs are read-only.
"""
import argparse
import gc
import hashlib
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import torch
from integrations.locata import adapter
from ssl_doa_baselines.api import build_model
from ssl_doa_baselines.config import load_configs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--locata-root", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-config", required=True)
    parser.add_argument("--checkpoint", help="Optional Trainer or package checkpoint")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.warmup < 0 or args.steps < 1:
        parser.error("warmup must be nonnegative and steps must be positive")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("CUDA is required")
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    adapter.ensure_locata(args.locata_root)
    cfg = load_configs([args.config, args.data_config])
    if cfg["model"]["name"] != "tf_mamba":
        parser.error("the selected recipe must use tf_mamba")
    batch_size = (int(cfg["train"].get("batch_size", 8))
                  if args.batch_size is None else args.batch_size)
    if batch_size < 1:
        parser.error("batch-size must be positive")
    seed = int(cfg["train"].get("seed", 42))
    adapter.seed_everything(seed)
    dataset = adapter.build_heatmap_dataset(
        cfg["data"]["train_root"], cfg["data"], n_mics=cfg["model"]["num_mics"])
    rows = [dataset[i] for i in range(batch_size)]
    wave = torch.stack([row[0] for row in rows]).to(device)
    target = torch.stack([row[1] for row in rows]).to(device)
    loss_fn = adapter.tf_mamba_loss(cfg["train"])
    original = build_model("tf_mamba", dict(cfg["model"], scan_backend="cuda"))
    initial = original.state_dict()
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        initial = ckpt.get("model_state_dict", ckpt.get("state_dict"))
        if initial is None:
            parser.error("checkpoint has neither model_state_dict nor state_dict")
        original.load_state_dict(initial, strict=True)
    del original

    def make_model(backend):
        model = build_model("tf_mamba", dict(cfg["model"], scan_backend=backend))
        model.load_state_dict(initial, strict=True)
        model.to(device).train()
        if args.channels_last:
            model.to(memory_format=torch.channels_last)
        return model

    candidate = cfg["model"].get("scan_backend", "cuda")
    if candidate == "cuda":
        candidate = "packed_short"
    reference = "aligned_short" if candidate == "aligned_256" else "cuda"
    use_bf16 = cfg["train"].get("amp_dtype") == "bf16"
    objective = None
    if use_bf16:
        if candidate not in {"aligned_short", "aligned_256"}:
            parser.error("BF16 timing requires 'aligned_short' or 'aligned_256'")
        objective = adapter.tf_mamba_precision(cfg["train"], loss_fn)["training_objective"]

    def forward_backward(backend, bf16):
        model = make_model(backend)
        with torch.autocast("cuda", enabled=bf16, dtype=torch.bfloat16):
            pred = model(wave)
        loss = loss_fn(pred.float(), target)
        loss.backward()
        grad = torch.cat([p.grad.flatten() for p in model.parameters()])
        return pred.detach().float(), loss.detach(), grad

    def check_correctness(bf16=False):
        pred_ref, loss_ref, first = forward_backward(reference, bf16)
        pred_new, loss_new, second = forward_backward(candidate, bf16)
        assert torch.isfinite(first).all() and torch.isfinite(second).all()
        assert torch.isfinite(loss_ref) and torch.isfinite(loss_new)
        relative = ((first - second).norm() / first.norm().clamp_min(1e-12)).item()
        if not bf16:
            torch.testing.assert_close(pred_new, pred_ref, atol=2e-6, rtol=2e-5)
            assert relative < 1e-3, relative
        return {"dtype": "bfloat16" if bf16 else "float32", "strict_checkpoint_load": True,
                "output_max_abs_difference": (pred_new - pred_ref).abs().max().item(),
                "loss_abs_difference": (loss_new - loss_ref).abs().item(),
                "gradient_relative_l2_difference": relative,
                "gradient_max_abs_difference": (first - second).abs().max().item(),
                "finite_gradients": True}

    checks = check_correctness()
    if use_bf16 and candidate == "aligned_256":
        checks["bf16"] = check_correctness(bf16=True)
    gc.collect()
    torch.cuda.empty_cache()
    timings = []
    cases = [(reference, "float32"), (candidate, "float32")]
    if use_bf16 and candidate == "aligned_256":
        # Isolate padding from the pre-existing short-scan packing and AMP gains.
        cases = [(reference, "bfloat16"), (candidate, "bfloat16")]
    elif use_bf16:
        cases.append((candidate, "bfloat16"))
    for backend, dtype in cases:
        model = make_model(backend)
        optimizer, _ = adapter._optimizer_and_scheduler(
            model, cfg["train"], int(cfg["train"].get("epochs", 100)))

        def step():
            optimizer.zero_grad(set_to_none=True)
            if dtype == "bfloat16":
                loss, _ = objective(model, wave, target)
            else:
                loss = loss_fn(model(wave), target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            return loss

        for _ in range(args.warmup):
            step()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        elapsed = []
        for _ in range(args.steps):
            start = time.perf_counter()
            loss = step()
            torch.cuda.synchronize(device)
            elapsed.append((time.perf_counter() - start) * 1000)
        assert torch.isfinite(loss)
        assert all(p.grad is not None and torch.isfinite(p.grad).all()
                   for p in model.parameters())
        timings.append({"backend": backend, "dtype": dtype, "batch_ms": elapsed,
                        "samples_per_second": batch_size * 1000 / statistics.median(elapsed),
                        "median_ms": statistics.median(elapsed),
                        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024 ** 3,
                        "finite_gradients": True, "last_loss": loss.item()})
        del step, loss, optimizer, model
        gc.collect()
        torch.cuda.empty_cache()

    source = ROOT / "src/ssl_doa_baselines/tf_mamba/packed_scan.py"
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(device),
        "device": str(device), "dtype": cases[0][1] if cases[0][1] == cases[-1][1] else "mixed",
        "wave_shape": list(wave.shape),
        "seed": seed, "warmup": args.warmup, "steps": args.steps,
        "channels_last": args.channels_last,
        "timing_boundary": "GPU-resident real batch: model, loss, backward, clip_grad, optimizer; excludes data loading and H2D",
        "config": cfg, "checkpoint": args.checkpoint,
        "checkpoint_sha256": (hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
                              if args.checkpoint else None),
        "baselines_source": adapter.git_state(str(ROOT)),
        "locata_source": adapter.git_state(args.locata_root),
        "packed_scan_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "checks": checks, "timings": timings,
        "speedup": timings[0]["median_ms"] / timings[-1]["median_ms"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"checks": checks, "timings": timings,
                      "speedup": payload["speedup"], "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
