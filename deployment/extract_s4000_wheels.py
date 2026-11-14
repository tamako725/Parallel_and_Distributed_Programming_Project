#!/usr/bin/env python3
"""Extract S4000 PyTorch wheels from selected layers of the official image."""

from __future__ import annotations

import json
import os
import shutil
import tarfile
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REGISTRY = "https://registry.mthreads.com"
REPOSITORY = "mcconline/inference/vllm"
TAG = "v0.31.0-amd64-qy-musa5.2.0"
TARGET_LAYERS = {29, 30, 31}
ROOT = Path("/root/autodl-tmp/vggt-group2")
LAYER_DIR = ROOT / "s4000-image-layers"
WHEEL_DIR = ROOT / "s4000-wheels"


def json_request(url: str, token: str | None = None, accept: str | None = None) -> dict:
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if accept:
        headers["Accept"] = accept
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
        return json.load(response)


def download(url: str, destination: Path, token: str, expected_size: int) -> None:
    partial = destination.with_suffix(destination.suffix + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset == expected_size:
        partial.replace(destination)
        return

    workers = 8
    remaining = expected_size - offset
    chunk_size = (remaining + workers - 1) // workers
    ranges = []
    for index in range(workers):
        start = offset + index * chunk_size
        end = min(expected_size - 1, start + chunk_size - 1)
        if start <= end:
            ranges.append((index, start, end))

    def fetch(part: tuple[int, int, int]) -> Path:
        index, start, end = part
        chunk = partial.with_suffix(partial.suffix + f".{index:02d}")
        expected = end - start + 1
        if chunk.exists() and chunk.stat().st_size == expected:
            return chunk
        for attempt in range(5):
            try:
                headers = {
                    "Authorization": f"Bearer {token}",
                    "Range": f"bytes={start}-{end}",
                }
                request = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(request, timeout=300) as response, chunk.open("wb") as output:
                    if response.status != 206:
                        raise RuntimeError(f"range request returned HTTP {response.status}")
                    shutil.copyfileobj(response, output, length=8 * 1024 * 1024)
                if chunk.stat().st_size != expected:
                    raise RuntimeError(f"short range: {chunk.stat().st_size} != {expected}")
                return chunk
            except Exception:
                if attempt == 4:
                    raise
        raise AssertionError("unreachable")

    with ThreadPoolExecutor(max_workers=workers) as executor:
        chunks = list(executor.map(fetch, ranges))
    with partial.open("ab") as output:
        for chunk in chunks:
            with chunk.open("rb") as source:
                shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
            chunk.unlink()
    if partial.stat().st_size != expected_size:
        raise RuntimeError(f"size mismatch for {destination.name}: {partial.stat().st_size} != {expected_size}")
    partial.replace(destination)


def main() -> None:
    LAYER_DIR.mkdir(parents=True, exist_ok=True)
    WHEEL_DIR.mkdir(parents=True, exist_ok=True)
    query = urllib.parse.urlencode(
        {"service": "harbor-registry", "scope": f"repository:{REPOSITORY}:pull"}
    )
    token = json_request(f"{REGISTRY}/service/token?{query}")["token"]
    manifest = json_request(
        f"{REGISTRY}/v2/{REPOSITORY}/manifests/{TAG}",
        token,
        "application/vnd.docker.distribution.manifest.v2+json",
    )

    for index, layer in enumerate(manifest["layers"], start=1):
        if index not in TARGET_LAYERS:
            continue
        digest = layer["digest"]
        layer_path = LAYER_DIR / f"layer-{index:02d}-{digest.split(':', 1)[1]}.tar.gz"
        if not layer_path.exists():
            print(f"downloading layer {index}: {layer['size'] / 1e6:.1f} MB", flush=True)
            download(
                f"{REGISTRY}/v2/{REPOSITORY}/blobs/{digest}",
                layer_path,
                token,
                layer["size"],
            )
        with tarfile.open(layer_path, "r:*") as archive:
            wheels = [member for member in archive.getmembers() if member.isfile() and member.name.endswith(".whl")]
            print(f"layer {index} wheels: {[Path(member.name).name for member in wheels]}", flush=True)
            for member in wheels:
                source = archive.extractfile(member)
                if source is None:
                    continue
                destination = WHEEL_DIR / Path(member.name).name
                with destination.open("wb") as output:
                    shutil.copyfileobj(source, output)

    print("extracted:")
    for wheel in sorted(WHEEL_DIR.glob("*.whl")):
        print(f"  {wheel.name} ({wheel.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
