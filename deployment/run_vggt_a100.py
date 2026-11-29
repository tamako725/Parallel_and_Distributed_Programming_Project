#!/usr/bin/env python3
"""Run and benchmark VGGT-1B inference on one NVIDIA CUDA GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images

DEFAULT_REVISION = "860abec7937da0a4c03c41d3c269c366e82abdf9"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_summary(value: torch.Tensor) -> dict:
    value = value.detach()
    floating = value.float().cpu()
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "device": str(value.device),
        "min": float(floating.min()),
        "max": float(floating.max()),
        "mean": float(floating.mean()),
        "finite": bool(torch.isfinite(floating).all()),
    }


def latency_summary(values: list[float]) -> dict:
    ordered = sorted(values)
    p95_index = max(0, min(len(ordered) - 1, int(np.ceil(0.95 * len(ordered))) - 1))
    return {
        "runs": len(values),
        "mean_seconds": statistics.fmean(values),
        "median_seconds": statistics.median(values),
        "min_seconds": min(values),
        "max_seconds": max(values),
        "p95_seconds": ordered[p95_index],
        "std_seconds": statistics.pstdev(values),
    }


def run_once(model: VGGT, images: torch.Tensor, device: torch.device) -> tuple[dict, float]:
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
        predictions = model(images)
    torch.cuda.synchronize(device)
    return predictions, time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+", help="One or more scene images")
    parser.add_argument("--model-id", default="facebook/VGGT-1B")
    parser.add_argument("--model-revision", default=DEFAULT_REVISION)
    parser.add_argument("--output-dir", default="outputs/a100-deployment")
    parser.add_argument("--warmup-runs", type=int, default=3)
    parser.add_argument("--benchmark-runs", type=int, default=10)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if args.warmup_runs < 0 or args.benchmark_runs < 1:
        raise ValueError("warmup-runs must be >= 0 and benchmark-runs must be >= 1")

    torch.manual_seed(1234)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = [Path(path).resolve() for path in args.images]
    device = torch.device("cuda:0")
    dtype = torch.float16

    started = time.perf_counter()
    model = VGGT.from_pretrained(
        args.model_id,
        revision=args.model_revision,
    ).eval().to(device)
    torch.cuda.synchronize(device)
    load_seconds = time.perf_counter() - started

    images = load_and_preprocess_images([str(path) for path in image_paths]).to(device)
    torch.cuda.reset_peak_memory_stats(device)

    predictions, cold_forward_seconds = run_once(model, images, device)
    for _ in range(args.warmup_runs):
        predictions, _ = run_once(model, images, device)

    measured_seconds = []
    for _ in range(args.benchmark_runs):
        predictions, elapsed = run_once(model, images, device)
        measured_seconds.append(elapsed)

    tensor_outputs = {
        key: value
        for key, value in predictions.items()
        if isinstance(value, torch.Tensor) and key != "images"
    }
    prediction_path = output_dir / "predictions.pt"
    torch.save(
        {key: value.detach().cpu() for key, value in tensor_outputs.items()},
        prediction_path,
    )

    properties = torch.cuda.get_device_properties(device)
    summary = {
        "model_id": args.model_id,
        "model_revision": args.model_revision,
        "vggt_source_revision": "a288dd0f14786c93483e45524328726ab7b1b4ce",
        "input_images": [str(path) for path in image_paths],
        "input_sha256": {str(path): sha256_file(path) for path in image_paths},
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_runtime": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(device),
        "device_total_memory_mib": properties.total_memory / 1024**2,
        "dtype": str(dtype),
        "tf32_enabled": False,
        "load_seconds": load_seconds,
        "forward_seconds": cold_forward_seconds,
        "cold_forward_seconds": cold_forward_seconds,
        "warmup_runs": args.warmup_runs,
        "benchmark": latency_summary(measured_seconds),
        "peak_memory_mib": torch.cuda.max_memory_allocated(device) / 1024**2,
        "predictions_sha256": sha256_file(prediction_path),
        "outputs": {key: tensor_summary(value) for key, value in tensor_outputs.items()},
    }

    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
