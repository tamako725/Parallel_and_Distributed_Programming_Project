#!/usr/bin/env python3
"""Compare two saved VGGT prediction dictionaries element by element."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch


ABSOLUTE_THRESHOLDS = (1e-4, 1e-3, 1e-2)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def finite_float(value: torch.Tensor) -> float:
    result = float(value.item())
    if not math.isfinite(result):
        raise ValueError(f"Non-finite comparison metric: {result}")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--reference-label", required=True)
    parser.add_argument("--candidate-label", required=True)
    parser.add_argument("--json-output", type=Path, required=True)
    parser.add_argument("--csv-output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reference: dict[str, Any] = torch.load(args.reference, map_location="cpu")
    candidate: dict[str, Any] = torch.load(args.candidate, map_location="cpu")

    if not isinstance(reference, dict) or not isinstance(candidate, dict):
        raise TypeError("Both prediction files must contain dictionaries.")

    reference_keys = set(reference)
    candidate_keys = set(candidate)
    if reference_keys != candidate_keys:
        raise ValueError(
            f"Output keys differ: reference-only={sorted(reference_keys - candidate_keys)}, "
            f"candidate-only={sorted(candidate_keys - reference_keys)}"
        )

    outputs: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []

    for name in sorted(reference_keys):
        ref_tensor = reference[name]
        cand_tensor = candidate[name]
        if not torch.is_tensor(ref_tensor) or not torch.is_tensor(cand_tensor):
            raise TypeError(f"{name}: both values must be tensors.")
        if tuple(ref_tensor.shape) != tuple(cand_tensor.shape):
            raise ValueError(
                f"{name}: shape mismatch {tuple(ref_tensor.shape)} != "
                f"{tuple(cand_tensor.shape)}"
            )
        if not bool(torch.isfinite(ref_tensor).all()):
            raise ValueError(f"{name}: reference contains non-finite values.")
        if not bool(torch.isfinite(cand_tensor).all()):
            raise ValueError(f"{name}: candidate contains non-finite values.")

        ref = ref_tensor.detach().cpu().to(torch.float64).reshape(-1)
        cand = cand_tensor.detach().cpu().to(torch.float64).reshape(-1)
        signed_error = cand - ref
        absolute_error = signed_error.abs()
        ref_norm = torch.linalg.vector_norm(ref)
        cand_norm = torch.linalg.vector_norm(cand)
        error_norm = torch.linalg.vector_norm(signed_error)
        denominator = ref_norm.clamp_min(torch.finfo(torch.float64).tiny)

        threshold_rates = {
            f"fraction_abs_error_le_{threshold:g}": finite_float(
                (absolute_error <= threshold).to(torch.float64).mean()
            )
            for threshold in ABSOLUTE_THRESHOLDS
        }

        metrics = {
            "shape": list(ref_tensor.shape),
            "num_elements": ref.numel(),
            "reference_dtype": str(ref_tensor.dtype),
            "candidate_dtype": str(cand_tensor.dtype),
            "reference_mean": finite_float(ref.mean()),
            "candidate_mean": finite_float(cand.mean()),
            "mean_signed_error": finite_float(signed_error.mean()),
            "mae": finite_float(absolute_error.mean()),
            "rmse": finite_float(signed_error.square().mean().sqrt()),
            "max_abs_error": finite_float(absolute_error.max()),
            "max_abs_error_flat_index": int(absolute_error.argmax().item()),
            "p50_abs_error": finite_float(torch.quantile(absolute_error, 0.50)),
            "p95_abs_error": finite_float(torch.quantile(absolute_error, 0.95)),
            "p99_abs_error": finite_float(torch.quantile(absolute_error, 0.99)),
            "relative_l2_error": finite_float(error_norm / denominator),
            "cosine_similarity": finite_float(
                torch.nn.functional.cosine_similarity(ref, cand, dim=0)
            ),
            **threshold_rates,
        }
        outputs[name] = metrics
        rows.append({"output": name, **metrics})

    result = {
        "schema_version": 1,
        "torch_version": torch.__version__,
        "reference": {
            "label": args.reference_label,
            "path": str(args.reference),
            "sha256": file_sha256(args.reference),
        },
        "candidate": {
            "label": args.candidate_label,
            "path": str(args.candidate),
            "sha256": file_sha256(args.candidate),
        },
        "absolute_error_thresholds": list(ABSOLUTE_THRESHOLDS),
        "outputs": outputs,
    }

    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    args.csv_output.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + chr(10),
        encoding="utf-8",
    )

    fieldnames = [
        "output",
        "shape",
        "num_elements",
        "reference_dtype",
        "candidate_dtype",
        "reference_mean",
        "candidate_mean",
        "mean_signed_error",
        "mae",
        "rmse",
        "max_abs_error",
        "max_abs_error_flat_index",
        "p50_abs_error",
        "p95_abs_error",
        "p99_abs_error",
        "relative_l2_error",
        "cosine_similarity",
        *(f"fraction_abs_error_le_{threshold:g}" for threshold in ABSOLUTE_THRESHOLDS),
    ]
    with args.csv_output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator=chr(10))
        writer.writeheader()
        for row in rows:
            row = dict(row)
            row["shape"] = "x".join(map(str, row["shape"]))
            writer.writerow(row)


if __name__ == "__main__":
    main()
