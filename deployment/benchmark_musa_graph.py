#!/usr/bin/env python3
"""Compare eager VGGT inference with fixed-shape MUSA Graph replay."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images


def sync() -> None:
    torch.musa.synchronize()


def summarize(values: list[float], views: int) -> dict:
    ordered = sorted(values)
    rank = (len(ordered) - 1) * 0.9
    lo, hi = math.floor(rank), math.ceil(rank)
    p90 = ordered[lo] if lo == hi else ordered[lo] * (hi - rank) + ordered[hi] * (rank - lo)
    median = statistics.median(values)
    return {
        "samples_seconds": values,
        "mean_seconds": statistics.mean(values),
        "median_seconds": median,
        "p90_seconds": p90,
        "views_per_second": views / median,
    }


def measure(fn, warmup: int, iterations: int, views: int):
    output = None
    for _ in range(warmup):
        output = fn()
    sync()
    values = []
    for _ in range(iterations):
        sync()
        started = time.perf_counter()
        output = fn()
        sync()
        values.append(time.perf_counter() - started)
    return summarize(values, views), output


def difference(reference: torch.Tensor, candidate: torch.Tensor) -> dict:
    ref = reference.detach().float()
    cand = candidate.detach().float()
    delta = cand - ref
    return {
        "mae": float(delta.abs().mean().cpu()),
        "max_abs": float(delta.abs().max().cpu()),
        "relative_l2": float(
            (torch.linalg.vector_norm(delta.reshape(-1)) /
             torch.linalg.vector_norm(ref.reshape(-1)).clamp_min(1e-12)).cpu()
        ),
        "finite": bool(torch.isfinite(cand).all().cpu()),
    }


class TensorOutputVGGT(torch.nn.Module):
    def __init__(self, model: VGGT):
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor):
        output = self.model(images)
        return (
            output["pose_enc"],
            output["depth"],
            output["depth_conf"],
            output["world_points"],
            output["world_points_conf"],
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+")
    parser.add_argument("--model-id", default="facebook/VGGT-1B")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--capture-warmup", type=int, default=3)
    parser.add_argument("--output", default="optimization/results/mtt-s4000-musa-graph.json")
    args = parser.parse_args()

    device = torch.device("musa:0")
    images = load_and_preprocess_images(args.images).to(device)
    if images.ndim == 4:
        images = images.unsqueeze(0)
    views = images.shape[1]

    model = VGGT.from_pretrained(args.model_id).eval().to(device)
    model.requires_grad_(False)
    wrapper = TensorOutputVGGT(model).eval()
    autocast = lambda: torch.autocast(
        device_type="musa", dtype=torch.float16, cache_enabled=False
    )

    def eager_forward():
        with torch.inference_mode(), autocast():
            return wrapper(images)

    eager_timing, eager_output = measure(
        eager_forward, args.warmup, args.iterations, views
    )

    sync()
    capture_started = time.perf_counter()
    with autocast():
        graphed = torch.musa.make_graphed_callables(
            wrapper, (images,), num_warmup_iters=args.capture_warmup
        )
    sync()
    capture_seconds = time.perf_counter() - capture_started

    def graph_forward():
        with torch.inference_mode(), autocast():
            return graphed(images)

    graph_timing, graph_output = measure(
        graph_forward, args.warmup, args.iterations, views
    )
    keys = ("pose_enc", "depth", "depth_conf", "world_points", "world_points_conf")
    result = {
        "device": torch.musa.get_device_name(0),
        "torch": torch.__version__,
        "views": views,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "capture_seconds": capture_seconds,
        "eager": eager_timing,
        "musa_graph": graph_timing,
        "speedup": eager_timing["median_seconds"] / graph_timing["median_seconds"],
        "latency_reduction_percent": 100.0 * (
            1.0 - graph_timing["median_seconds"] / eager_timing["median_seconds"]
        ),
        "numeric_comparison": {
            key: difference(ref, candidate)
            for key, ref, candidate in zip(keys, eager_output, graph_output)
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
