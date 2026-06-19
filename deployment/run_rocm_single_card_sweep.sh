#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

OUT_DIR="${OUT_DIR:-benchmark/results/platform_compare/rocm_single_card}"
LLM_BASE_URL="${LLM_BASE_URL:-http://127.0.0.1:8000/v1}"
MODEL_NAME="${MODEL_NAME:-Qwen2.5-14B-Instruct}"
ROCM_GPU_NAME="${ROCM_GPU_NAME:-remote_ROCm_GPU}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
CONCURRENCY_LIST="${CONCURRENCY_LIST:-1,2,4,8,16}"
MAX_TOKENS_LIST="${MAX_TOKENS_LIST:-128,256,512}"
PROMPT_TYPES="${PROMPT_TYPES:-short_hls,code_generation,long_doc_qa,shared_prefix_evidence_pack}"
NUM_REQUESTS="${NUM_REQUESTS:-16}"

mkdir -p "$OUT_DIR"

IFS=',' read -ra CONCURRENCIES <<< "$CONCURRENCY_LIST"
IFS=',' read -ra TOKEN_VALUES <<< "$MAX_TOKENS_LIST"
IFS=',' read -ra PROMPTS <<< "$PROMPT_TYPES"

for prompt_type in "${PROMPTS[@]}"; do
  for concurrency in "${CONCURRENCIES[@]}"; do
    for max_tokens in "${TOKEN_VALUES[@]}"; do
      python scripts/benchmark_cross_platform.py \
        --base-url "$LLM_BASE_URL" \
        --model "$MODEL_NAME" \
        --platform rocm \
        --gpu-name "$ROCM_GPU_NAME" \
        --backend vllm_rocm \
        --dtype float16 \
        --max-model-len "$MAX_MODEL_LEN" \
        --max-num-seqs "$MAX_NUM_SEQS" \
        --concurrency "$concurrency" \
        --max-tokens "$max_tokens" \
        --num-requests "$NUM_REQUESTS" \
        --prompt-type "$prompt_type" \
        --output-dir "$OUT_DIR"
    done
  done
done

python scripts/compare_rocm_h100.py
python scripts/plot_platform_results.py
