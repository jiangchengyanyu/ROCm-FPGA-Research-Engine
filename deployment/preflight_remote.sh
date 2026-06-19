#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

CONFIG="${CONFIG:-configs/rocm_platform.yaml}"
MODEL_PATH_ARG=()
ENDPOINT_ARG=()

if [[ -n "${MODEL_PATH:-}" ]]; then
  MODEL_PATH_ARG=(--model-path "$MODEL_PATH")
fi

if [[ -n "${LLM_BASE_URL:-}" ]]; then
  ENDPOINT_ARG=(--base-url "$LLM_BASE_URL" --check-endpoint)
fi

python scripts/check_remote_env.py \
  --config "$CONFIG" \
  "${MODEL_PATH_ARG[@]}" \
  "${ENDPOINT_ARG[@]}" \
  --require-model
