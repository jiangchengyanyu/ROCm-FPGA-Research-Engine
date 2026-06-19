#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

LLM_BASE_URL="${LLM_BASE_URL:-http://127.0.0.1:8000/v1}"
MODEL_NAME="${MODEL_NAME:-Qwen2.5-14B-Instruct}"
CONCURRENCY="${CONCURRENCY:-1,2,4}"
PROMPT_WORDS="${PROMPT_WORDS:-512,2048,4096}"
MAX_TOKENS="${MAX_TOKENS:-512}"

python scripts/run_vram_stress.py \
  --base-url "$LLM_BASE_URL" \
  --model "$MODEL_NAME" \
  --concurrency "$CONCURRENCY" \
  --prompt-words "$PROMPT_WORDS" \
  --max-tokens "$MAX_TOKENS"

python scripts/collect_rocm_results.py
python scripts/make_paper_tables.py
python scripts/generate_final_report.py
