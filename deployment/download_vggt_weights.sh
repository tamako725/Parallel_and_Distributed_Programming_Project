#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HF_HOME="${HF_HOME:-${REPO_ROOT}/hf-cache}"
MODEL_REVISION="860abec7937da0a4c03c41d3c269c366e82abdf9"
MODEL_SHA256="f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e"
MODEL_SIZE=5026367224
MODEL_URL="https://www.modelscope.cn/models/facebook/VGGT-1B/resolve/master/model.safetensors"
CHUNK_SIZE=$((64 * 1024 * 1024))
JOBS="${JOBS:-16}"

MODEL_CACHE="${HF_HOME}/hub/models--facebook--VGGT-1B"
BLOB_DIR="${MODEL_CACHE}/blobs"
SNAPSHOT_DIR="${MODEL_CACHE}/snapshots/${MODEL_REVISION}"
PART_DIR="${HF_HOME}/vggt-model-parts"
ASSEMBLED="${BLOB_DIR}/${MODEL_SHA256}.assembling"
FINAL_BLOB="${BLOB_DIR}/${MODEL_SHA256}"

mkdir -p "${BLOB_DIR}" "${SNAPSHOT_DIR}" "${PART_DIR}"

if [[ -f "${FINAL_BLOB}" ]]; then
  echo "Verifying existing model blob..."
  echo "${MODEL_SHA256}  ${FINAL_BLOB}" | sha256sum --check
  ln -sfn "../../blobs/${MODEL_SHA256}" "${SNAPSHOT_DIR}/model.safetensors"
  exit 0
fi

download_chunk() {
  local index="$1"
  local start=$((index * CHUNK_SIZE))
  local end=$((start + CHUNK_SIZE - 1))
  if ((end >= MODEL_SIZE)); then
    end=$((MODEL_SIZE - 1))
  fi
  local expected=$((end - start + 1))
  local part
  printf -v part '%s/part-%05d' "${PART_DIR}" "${index}"

  if [[ -f "${part}" ]] && [[ "$(stat -c %s "${part}")" -eq "${expected}" ]]; then
    echo "chunk ${index} already complete"
    return
  fi

  rm -f "${part}.tmp"
  curl --fail --location --silent --show-error \
    --retry 20 --retry-all-errors --retry-delay 2 \
    --connect-timeout 20 --speed-time 60 --speed-limit 1024 \
    --range "${start}-${end}" --output "${part}.tmp" "${MODEL_URL}"

  local actual
  actual="$(stat -c %s "${part}.tmp")"
  if [[ "${actual}" -ne "${expected}" ]]; then
    echo "chunk ${index} has ${actual} bytes, expected ${expected}" >&2
    return 1
  fi
  mv "${part}.tmp" "${part}"
  echo "chunk ${index} complete (${actual} bytes)"
}

chunk_count=$(((MODEL_SIZE + CHUNK_SIZE - 1) / CHUNK_SIZE))
echo "Downloading ${MODEL_SIZE} bytes in ${chunk_count} chunks with ${JOBS} workers"

for ((index = 0; index < chunk_count; index++)); do
  download_chunk "${index}" &
  while (( $(jobs -rp | wc -l) >= JOBS )); do
    wait -n
  done
done
wait

rm -f "${ASSEMBLED}"
for ((index = 0; index < chunk_count; index++)); do
  printf -v part '%s/part-%05d' "${PART_DIR}" "${index}"
  cat "${part}" >> "${ASSEMBLED}"
done

actual_size="$(stat -c %s "${ASSEMBLED}")"
if [[ "${actual_size}" -ne "${MODEL_SIZE}" ]]; then
  echo "assembled file has ${actual_size} bytes, expected ${MODEL_SIZE}" >&2
  exit 1
fi

echo "${MODEL_SHA256}  ${ASSEMBLED}" | sha256sum --check
mv "${ASSEMBLED}" "${FINAL_BLOB}"
ln -sfn "../../blobs/${MODEL_SHA256}" "${SNAPSHOT_DIR}/model.safetensors"

find "${PART_DIR}" -type f -delete
rmdir "${PART_DIR}"
rm -f "${BLOB_DIR}/${MODEL_SHA256}."*.incomplete

echo "Installed verified model blob at ${FINAL_BLOB}"
