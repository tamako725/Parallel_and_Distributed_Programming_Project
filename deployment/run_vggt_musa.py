#!/usr/bin/env python3
"""Run one real VGGT-1B forward pass on a Moore Threads MUSA GPU."""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import torch
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+", help="One or more scene images")
    parser.add_argument("--model-id", default="facebook/VGGT-1B")
    parser.add_argument("--output-dir", default="outputs/deployment-smoke")
    args = parser.parse_args()

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        raise RuntimeError("MUSA is unavailable; check LD_LIBRARY_PATH and LD_PRELOAD")

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("musa:0")
    dtype = torch.float16

    started = time.perf_counter()
    model = VGGT.from_pretrained(args.model_id).eval().to(device)
    load_seconds = time.perf_counter() - started
    images = load_and_preprocess_images(args.images).to(device)

    torch.musa.reset_peak_memory_stats(device)
    torch.musa.synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode(), torch.autocast(device_type="musa", dtype=dtype):
        predictions = model(images)
    torch.musa.synchronize(device)
    forward_seconds = time.perf_counter() - started

    tensor_outputs = {
        key: value
        for key, value in predictions.items()
        if isinstance(value, torch.Tensor) and key != "images"
    }
    summary = {
        "model_id": args.model_id,
        "input_images": [str(Path(path).resolve()) for path in args.images],
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device_name": torch.musa.get_device_name(0),
        "dtype": str(dtype),
        "load_seconds": load_seconds,
        "forward_seconds": forward_seconds,
        "peak_memory_mib": torch.musa.max_memory_allocated(device) / 1024**2,
        "outputs": {key: tensor_summary(value) for key, value in tensor_outputs.items()},
    }

    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    torch.save(
        {key: value.detach().cpu() for key, value in tensor_outputs.items()},
        output_dir / "predictions.pt",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
