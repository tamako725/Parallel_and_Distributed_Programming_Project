#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT=/root/autodl-tmp/vggt-group2
ENV_PREFIX=$ROOT/env211
WHEEL_DIR=$ROOT/s4000-wheels
VGGT_COMMIT=a288dd0f14786c93483e45524328726ab7b1b4ce

mkdir -p "$ROOT" /root/autodl-tmp/pip-cache

if [ ! -x "$ENV_PREFIX/bin/python" ]; then
  /root/miniconda3/bin/conda create -y -p "$ENV_PREFIX" python=3.10 pip
fi

# Public PyPI wheels currently contain only mp_31 kernels. Extract the mp_22
# wheels built in Moore Threads' official S4000 image instead.
python3 "$ROOT/extract_s4000_wheels.py"

PIP_CACHE_DIR=/root/autodl-tmp/pip-cache "$ENV_PREFIX/bin/python" -m pip install \
  --force-reinstall --no-deps \
  "$WHEEL_DIR/torch-2.11.0.post1-cp310-cp310-linux_x86_64.whl" \
  "$WHEEL_DIR/torch_musa-2.11.0.post1-cp310-cp310-linux_x86_64.whl" \
  "$WHEEL_DIR/torchvision-0.26.0.post1+2e3d7d6-cp310-cp310-linux_x86_64.whl"

PIP_CACHE_DIR=/root/autodl-tmp/pip-cache "$ENV_PREFIX/bin/python" -m pip install \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  numpy==1.26.1 Pillow==12.3.0 huggingface_hub==2.4.0 \
  einops==0.8.2 safetensors==0.8.0

if [ ! -d "$ROOT/vggt" ]; then
  curl -fL --retry 5 \
    "https://codeload.github.com/facebookresearch/vggt/tar.gz/$VGGT_COMMIT" \
    -o "$ROOT/vggt-$VGGT_COMMIT.tar.gz"
  tar -xzf "$ROOT/vggt-$VGGT_COMMIT.tar.gz" -C "$ROOT"
  mv "$ROOT/vggt-$VGGT_COMMIT" "$ROOT/vggt"
fi
"$ENV_PREFIX/bin/python" -m pip install --no-deps -e "$ROOT/vggt"

OPT_PATCH=$SCRIPT_DIR/vggt_musa_inference_optimization.patch
if patch --dry-run -d "$ROOT/vggt" -p1 < "$OPT_PATCH" >/dev/null 2>&1; then
  patch -d "$ROOT/vggt" -p1 < "$OPT_PATCH"
elif patch --dry-run -R -d "$ROOT/vggt" -p1 < "$OPT_PATCH" >/dev/null 2>&1; then
  echo "VGGT MUSA inference optimization patch already applied"
else
  echo "Cannot apply or verify $OPT_PATCH" >&2
  exit 1
fi

# The host MCCL 2.1.3 lacks symbols referenced at import time by the wheel.
# VGGT is single-GPU and never calls MCCL; the shim deliberately returns errors
# if any of these distributed-only symbols are invoked.
cc -shared -fPIC -O2 \
  -o "$ROOT/libmccl_single_gpu_compat.so" \
  "$ROOT/mccl_single_gpu_compat.c"

echo "Setup complete. Run: . $ROOT/env_musa.sh"
