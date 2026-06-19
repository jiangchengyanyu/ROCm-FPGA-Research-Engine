#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

python -m src.benchmark.run_end2end \
  --config configs/rocm_platform.yaml \
  --input data/benchmark/fpga_hls_tasks.jsonl \
  --output benchmark/results/e2e_results.csv \
  --continue-on-error

python -m src.benchmark.summarize_csv \
  --input benchmark/results/e2e_results.csv

python scripts/analyze_failed_tasks.py \
  --input benchmark/results/e2e_results.csv \
  --output-dir benchmark/results

python scripts/validate_run_artifacts.py \
  --input benchmark/results/e2e_results.csv \
  --output-dir benchmark/results
