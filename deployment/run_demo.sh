#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

python -m src.benchmark.run_end2end \
  --config configs/rocm_platform.yaml \
  --input data/benchmark/demo_cases.jsonl \
  --output benchmark/results/demo_results.csv \
  --continue-on-error

python -m src.benchmark.summarize_csv \
  --input benchmark/results/demo_results.csv

python scripts/analyze_failed_tasks.py \
  --input benchmark/results/demo_results.csv \
  --output-dir benchmark/results/demo_analysis

python scripts/validate_run_artifacts.py \
  --input benchmark/results/demo_results.csv \
  --output-dir benchmark/results/demo_analysis
