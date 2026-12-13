#!/usr/bin/env python3
"""Measure VGGT steady-state scaling across multiple real input views on MUSA."""
from __future__ import annotations
import argparse, json, math, statistics, time
from pathlib import Path
import torch
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images

def sync():
    torch.musa.synchronize()

def percentile(values, q):
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    lo, hi = math.floor(index), math.ceil(index)
    return ordered[lo] if lo == hi else ordered[lo] * (hi - index) + ordered[hi] * (index - lo)

def summarize(values, views):
    median = statistics.median(values)
    return {"samples_seconds": values, "mean_seconds": statistics.mean(values),
            "median_seconds": median, "p90_seconds": percentile(values, 0.90),
            "min_seconds": min(values), "max_seconds": max(values),
            "views_per_second": views / median}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+")
    parser.add_argument("--label", required=True)
    parser.add_argument("--views", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--model-id", default="facebook/VGGT-1B")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    max_views = max(args.views)
    if len(args.images) < max_views:
        raise ValueError(f"need at least {max_views} images")
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        raise RuntimeError("MUSA is unavailable")
    device = torch.device("musa:0")
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    all_images = load_and_preprocess_images(args.images[:max_views]).to(device)
    if all_images.ndim == 4:
        all_images = all_images.unsqueeze(0)
    load_started = time.perf_counter()
    model = VGGT.from_pretrained(args.model_id).eval().to(device)
    sync()
    load_seconds = time.perf_counter() - load_started
    def forward(images):
        with torch.inference_mode(), torch.autocast(device_type="musa", dtype=dtype):
            return model(images)
    base_orders = [list(args.views), list(reversed(args.views)),
                   list(args.views[1:]) + list(args.views[:1])]
    records = {str(v): [] for v in args.views}
    for repeat in range(args.repeats):
        for views in base_orders[repeat % len(base_orders)]:
            images = all_images[:, :views]
            output = None
            for _ in range(args.warmup):
                output = forward(images)
            sync()
            torch.musa.reset_peak_memory_stats(device)
            times = []
            for _ in range(args.iterations):
                sync()
                started = time.perf_counter()
                output = forward(images)
                sync()
                times.append(time.perf_counter() - started)
            row = summarize(times, views)
            row["repeat"] = repeat + 1
            row["peak_memory_mib"] = torch.musa.max_memory_allocated(device) / 1024**2
            records[str(views)].append(row)
            print(f"{args.label}: views={views} repeat={repeat + 1} "
                  f"median={row['median_seconds']:.6f}s "
                  f"throughput={row['views_per_second']:.3f} views/s "
                  f"peak={row['peak_memory_mib']:.1f} MiB", flush=True)
            del output
    aggregate = {}
    for views in args.views:
        rows = records[str(views)]
        samples = [x for row in rows for x in row["samples_seconds"]]
        medians = [row["median_seconds"] for row in rows]
        combined = summarize(samples, views)
        combined.update({
            "repeat_medians_seconds": medians,
            "repeat_median_mean_seconds": statistics.mean(medians),
            "repeat_median_stdev_seconds": statistics.stdev(medians) if len(medians) > 1 else 0.0,
            "repeat_median_cv_percent": 100.0 * statistics.stdev(medians) / statistics.mean(medians) if len(medians) > 1 else 0.0,
            "peak_memory_mib": max(row["peak_memory_mib"] for row in rows)})
        aggregate[str(views)] = combined
    result = {"label": args.label, "device": torch.musa.get_device_name(0),
              "torch": torch.__version__, "dtype": str(dtype),
              "input_images": [str(Path(p).resolve()) for p in args.images[:max_views]],
              "load_seconds": load_seconds, "views_tested": args.views,
              "repeats": args.repeats, "warmup_per_repeat": args.warmup,
              "iterations_per_repeat": args.iterations,
              "records": records, "aggregate": aggregate}
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {output_path}", flush=True)

if __name__ == "__main__":
    main()
