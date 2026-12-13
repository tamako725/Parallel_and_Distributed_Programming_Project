#!/usr/bin/env python3
"""Benchmark and profile VGGT-1B inference on Moore Threads MUSA."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Callable

import torch
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


def sync() -> None:
    torch.musa.synchronize()


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    lo = math.floor(index)
    hi = math.ceil(index)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - index) + ordered[hi] * (index - lo)


def summarize(values: list[float], views: int) -> dict:
    median = statistics.median(values)
    return {
        "samples_seconds": values,
        "mean_seconds": statistics.mean(values),
        "median_seconds": median,
        "p90_seconds": percentile(values, 0.90),
        "min_seconds": min(values),
        "max_seconds": max(values),
        "views_per_second": views / median,
    }


def measure(
    fn: Callable[[], object], warmup: int, iterations: int, views: int
) -> tuple[dict, object]:
    output = None
    for _ in range(warmup):
        output = fn()
    sync()
    times = []
    for _ in range(iterations):
        sync()
        started = time.perf_counter()
        output = fn()
        sync()
        times.append(time.perf_counter() - started)
    return summarize(times, views), output


def unproject_depth_torch(
    depth: torch.Tensor, pose_enc: torch.Tensor
) -> torch.Tensor:
    """Turn depth and camera predictions into world points without CPU transfer."""
    batch, views, height, width, _ = depth.shape
    extrinsics, intrinsics = pose_encoding_to_extri_intri(
        pose_enc.float(), image_size_hw=(height, width)
    )
    z = depth[..., 0].float()
    v, u = torch.meshgrid(
        torch.arange(height, device=depth.device, dtype=torch.float32),
        torch.arange(width, device=depth.device, dtype=torch.float32),
        indexing="ij",
    )
    u = u.view(1, 1, height, width)
    v = v.view(1, 1, height, width)
    fx = intrinsics[..., 0, 0, None, None]
    fy = intrinsics[..., 1, 1, None, None]
    cx = intrinsics[..., 0, 2, None, None]
    cy = intrinsics[..., 1, 2, None, None]
    camera_points = torch.stack(
        ((u - cx) * z / fx, (v - cy) * z / fy, z), dim=-1
    )

    rotation_world_to_cam = extrinsics[..., :3, :3]
    translation_world_to_cam = extrinsics[..., :3, 3]
    centered = camera_points - translation_world_to_cam[..., None, None, :]
    flat = centered.reshape(batch, views, height * width, 3)
    world = torch.matmul(flat, rotation_world_to_cam)
    return world.reshape(batch, views, height, width, 3)


def numeric_difference(reference: torch.Tensor, candidate: torch.Tensor) -> dict:
    ref = reference.detach().float()
    cand = candidate.detach().float()
    diff = cand - ref
    ref_flat = ref.reshape(-1)
    cand_flat = cand.reshape(-1)
    denom = torch.linalg.vector_norm(ref_flat).clamp_min(1e-12)
    return {
        "mae": float(diff.abs().mean().cpu()),
        "rmse": float(diff.square().mean().sqrt().cpu()),
        "max_abs": float(diff.abs().max().cpu()),
        "relative_l2": float((torch.linalg.vector_norm(diff.reshape(-1)) / denom).cpu()),
        "cosine_similarity": float(
            torch.nn.functional.cosine_similarity(ref_flat, cand_flat, dim=0).cpu()
        ),
        "reference_finite": bool(torch.isfinite(ref).all().cpu()),
        "candidate_finite": bool(torch.isfinite(cand).all().cpu()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+")
    parser.add_argument("--model-id", default="facebook/VGGT-1B")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--profile-iterations", type=int, default=10)
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--output", default="optimization/results/mtt-s4000-benchmark.json")
    args = parser.parse_args()

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        raise RuntimeError("MUSA is unavailable")

    device = torch.device("musa:0")
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    images = load_and_preprocess_images(args.images).to(device)
    if images.ndim == 4:
        images = images.unsqueeze(0)
    views = images.shape[1]

    load_started = time.perf_counter()
    model = VGGT.from_pretrained(args.model_id).eval().to(device)
    sync()
    load_seconds = time.perf_counter() - load_started

    autocast = lambda: torch.autocast(device_type="musa", dtype=dtype)

    def baseline_forward() -> dict:
        with torch.inference_mode(), autocast():
            return model(images)

    def optimized_forward() -> dict:
        with torch.inference_mode(), autocast():
            tokens, patch_start_idx = model.aggregator(images)
            pose_enc_list = model.camera_head(tokens)
            pose_enc = pose_enc_list[-1]
            depth, depth_conf = model.depth_head(
                tokens, images=images, patch_start_idx=patch_start_idx
            )
            world_points = unproject_depth_torch(depth, pose_enc)
            return {
                "pose_enc": pose_enc,
                "depth": depth,
                "depth_conf": depth_conf,
                "world_points": world_points,
                "world_points_conf": depth_conf,
            }

    results = {
        "device": torch.musa.get_device_name(0),
        "torch": torch.__version__,
        "dtype": str(dtype),
        "views": views,
        "input_images": [str(Path(path).resolve()) for path in args.images],
        "load_seconds": load_seconds,
        "warmup": args.warmup,
        "iterations": args.iterations,
    }

    torch.musa.reset_peak_memory_stats(device)
    baseline_timing, baseline = measure(
        baseline_forward, args.warmup, args.iterations, views
    )
    baseline_timing["peak_memory_mib"] = torch.musa.max_memory_allocated(device) / 1024**2
    results["baseline_full_model"] = baseline_timing

    torch.musa.reset_peak_memory_stats(device)
    optimized_timing, optimized = measure(
        optimized_forward, args.warmup, args.iterations, views
    )
    optimized_timing["peak_memory_mib"] = torch.musa.max_memory_allocated(device) / 1024**2
    results["optimized_depth_unproject"] = optimized_timing
    results["speedup"] = (
        baseline_timing["median_seconds"] / optimized_timing["median_seconds"]
    )
    results["latency_reduction_percent"] = 100.0 * (
        1.0 - optimized_timing["median_seconds"] / baseline_timing["median_seconds"]
    )

    results["numeric_comparison"] = {
        "pose_enc": numeric_difference(baseline["pose_enc"], optimized["pose_enc"]),
        "depth": numeric_difference(baseline["depth"], optimized["depth"]),
        "depth_conf": numeric_difference(
            baseline["depth_conf"], optimized["depth_conf"]
        ),
        "world_points_direct_vs_unprojected": numeric_difference(
            baseline["world_points"], optimized["world_points"]
        ),
        "world_points_conf_direct_vs_depth_conf": numeric_difference(
            baseline["world_points_conf"], optimized["world_points_conf"]
        ),
    }

    # Profile components with synchronized wall-clock timing. Each head reuses
    # precomputed tokens so these values are diagnostic, not an additive model.
    with torch.inference_mode(), autocast():
        profile, tokens_output = measure(
            lambda: model.aggregator(images),
            2,
            args.profile_iterations,
            views,
        )
        tokens, patch_start_idx = tokens_output
        camera_profile, _ = measure(
            lambda: model.camera_head(tokens), 2, args.profile_iterations, views
        )
        depth_profile, _ = measure(
            lambda: model.depth_head(
                tokens, images=images, patch_start_idx=patch_start_idx
            ),
            2,
            args.profile_iterations,
            views,
        )
        point_profile, _ = measure(
            lambda: model.point_head(
                tokens, images=images, patch_start_idx=patch_start_idx
            ),
            2,
            args.profile_iterations,
            views,
        )
        pose = model.camera_head(tokens)[-1]
        depth = model.depth_head(
            tokens, images=images, patch_start_idx=patch_start_idx
        )[0]
        unproject_profile, _ = measure(
            lambda: unproject_depth_torch(depth, pose),
            2,
            args.profile_iterations,
            views,
        )
    results["component_profile"] = {
        "aggregator": profile,
        "camera_head": camera_profile,
        "depth_head": depth_profile,
        "point_head": point_profile,
        "depth_unproject": unproject_profile,
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
