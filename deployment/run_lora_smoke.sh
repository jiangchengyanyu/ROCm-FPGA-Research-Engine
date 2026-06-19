#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

MODEL_PATH="${MODEL_PATH:-/app/agent/models/Qwen2.5-14B-Instruct}"
DATASET="${DATASET:-data/sft/fpga_hls_sft_train.jsonl}"
SAMPLES="${SAMPLES:-32}"
MAX_STEPS="${MAX_STEPS:-5}"

python scripts/run_lora_smoke.py \
  --model-path "$MODEL_PATH" \
  --dataset "$DATASET" \
  --samples "$SAMPLES" \
  --max-steps "$MAX_STEPS"

python scripts/collect_rocm_results.py
python scripts/make_paper_tables.py
python scripts/generate_final_report.py
