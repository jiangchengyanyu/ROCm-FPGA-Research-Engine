#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

CONFIG="${CONFIG:-configs/rocm_platform.yaml}"
INPUT="${INPUT:-data/benchmark/fpga_hls_tasks.jsonl}"
OUTPUT_CSV="${OUTPUT_CSV:-benchmark/results/profile/e2e_profiled.csv}"
PROFILE_DIR="${PROFILE_DIR:-benchmark/results/profile}"
LIMIT_ARG=()

if [[ -n "${LIMIT:-}" ]]; then
  LIMIT_ARG=(--limit "$LIMIT")
fi

ROCPROF_ARG=()
if [[ "${USE_ROCPROF:-0}" == "1" ]]; then
  ROCPROF_ARG=(--use-rocprof)
fi

python scripts/run_profile_suite.py \
  --config "$CONFIG" \
  --input "$INPUT" \
  --output-csv "$OUTPUT_CSV" \
  --profile-dir "$PROFILE_DIR" \
  "${LIMIT_ARG[@]}" \
  "${ROCPROF_ARG[@]}"

python scripts/analyze_failed_tasks.py \
  --input "$OUTPUT_CSV" \
  --output-dir "$PROFILE_DIR"

python scripts/validate_run_artifacts.py \
  --input "$OUTPUT_CSV" \
  --output-dir "$PROFILE_DIR"

python scripts/collect_rocm_results.py
python scripts/make_paper_tables.py
python scripts/generate_final_report.py
