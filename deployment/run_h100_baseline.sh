#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

OUT_DIR="${OUT_DIR:-benchmark/results/platform_compare/h100_baseline}"
MODEL_PATH="${MODEL_PATH:-/app/agent/models/Qwen2.5-14B-Instruct}"
MODEL_NAME="${MODEL_NAME:-Qwen2.5-14B-Instruct}"
LLM_BASE_URL="${LLM_BASE_URL:-http://H100_LAN_SERVER:9000/v1}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
START_SERVER="${START_SERVER:-0}"
PORT="${PORT:-9000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.88}"
GPU_NAME="${GPU_NAME:-H100}"

mkdir -p "$OUT_DIR"

if [[ "$START_SERVER" == "1" ]] && ! command -v nvidia-smi >/dev/null 2>&1; then
  cat > "$OUT_DIR/h100_preflight_failed.md" <<'EOF'
# H100 Preflight Failed

`nvidia-smi` was not found. This machine is not a confirmed H100/CUDA baseline environment.

When START_SERVER=1, this script must run on the H100/CUDA server itself.
This is not a failure of the ROCm project. H100 is only a high-end CUDA reference baseline and must be run on a suitable CUDA server.
EOF
  exit 0
fi

if [[ "$START_SERVER" != "1" ]] && ! command -v nvidia-smi >/dev/null 2>&1; then
  cat > "$OUT_DIR/h100_endpoint_mode_note.md" <<EOF
# H100 Endpoint Mode

This run is using an existing H100/CUDA vLLM endpoint over the local LAN:

\`\`\`text
LLM_BASE_URL=$LLM_BASE_URL
\`\`\`

\`nvidia-smi\` is not available on this client machine, which is acceptable in endpoint mode.
GPU evidence should be collected on the H100 server if needed.
EOF
fi

SERVER_PID=""
if [[ "$START_SERVER" == "1" ]]; then
  export CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
  python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_PATH" \
    --served-model-name "$MODEL_NAME" \
    --host 0.0.0.0 \
    --port "$PORT" \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    > "$OUT_DIR/vllm_h100.log" 2>&1 &
  SERVER_PID="$!"
  echo "$SERVER_PID" > "$OUT_DIR/vllm_h100.pid"
  sleep "${SERVER_WAIT_SEC:-60}"
fi

python scripts/benchmark_cross_platform.py \
  --base-url "$LLM_BASE_URL" \
  --model "$MODEL_NAME" \
  --platform cuda \
  --gpu-name "$GPU_NAME" \
  --backend vllm_cuda \
  --dtype float16 \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --concurrency "${CONCURRENCY:-4}" \
  --max-tokens "${MAX_TOKENS:-256}" \
  --num-requests "${NUM_REQUESTS:-16}" \
  --prompt-type "${PROMPT_TYPE:-short_hls}" \
  --output-dir "$OUT_DIR"

python scripts/compare_rocm_h100.py
python scripts/plot_platform_results.py

if [[ -n "$SERVER_PID" ]]; then
  kill "$SERVER_PID" || true
fi
