#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

WORKERS="${WORKERS:-8}"
START_PORT="${START_PORT:-8000}"
INPUT="${INPUT:-data/benchmark/fpga_hls_tasks.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-benchmark/results/8gpu_parallel}"
MODEL_NAME="${MODEL_NAME:-Qwen2.5-14B-Instruct}"

python scripts/run_8gpu_benchmark.py \
  --input "$INPUT" \
  --base-config configs/rocm_platform.yaml \
  --output-dir "$OUTPUT_DIR" \
  --workers "$WORKERS" \
  --start-port "$START_PORT" \
  --model-name "$MODEL_NAME"

python scripts/analyze_failed_tasks.py \
  --input "$OUTPUT_DIR/e2e_8gpu_merged.csv" \
  --output-dir "$OUTPUT_DIR"

python scripts/validate_run_artifacts.py \
  --input "$OUTPUT_DIR/e2e_8gpu_merged.csv" \
  --output-dir "$OUTPUT_DIR"
