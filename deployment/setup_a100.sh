#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UV_BIN="/home/group2/.local/bin/uv"
VGGT_COMMIT="a288dd0f14786c93483e45524328726ab7b1b4ce"

cd "${REPO_ROOT}"

if [[ ! -x "${UV_BIN}" ]]; then
  curl -LsSf https://astral.sh/uv/install.sh |
    env UV_INSTALL_DIR=/home/group2/.local/bin sh
fi

if [[ ! -d vggt/.git ]]; then
  git clone https://github.com/facebookresearch/vggt.git vggt
fi

git -C vggt fetch origin "${VGGT_COMMIT}"
git -C vggt checkout --detach "${VGGT_COMMIT}"

if [[ ! -x env-a100/bin/python ]]; then
  "${UV_BIN}" venv --python /usr/bin/python3 env-a100
fi

"${UV_BIN}" pip install --python env-a100/bin/python \
  --index https://download.pytorch.org/whl/cu121 \
  --requirement deployment/requirements-a100-lock.txt
"${UV_BIN}" pip install --python env-a100/bin/python \
  --no-deps --editable ./vggt

HF_HOME="${REPO_ROOT}/hf-cache" ./deployment/download_vggt_weights.sh

echo "A100 environment is ready."
echo "Run the command documented in deployment/ENVIRONMENT_A100.md."
