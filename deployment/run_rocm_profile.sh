#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p outputs/profiling

if command -v rocprof >/dev/null 2>&1; then
  rocprof --hip-trace -o outputs/profiling/rocprof_benchmark.csv \
    python scripts/run_benchmark.py \
      --input data/benchmark/demo_cases.jsonl \
      --output outputs/profiling/demo_results_profiled.jsonl \
      --repair-rounds 1
else
  echo "rocprof not found; running benchmark and capturing rocm-smi if available."
  if command -v rocm-smi >/dev/null 2>&1; then
    rocm-smi > outputs/profiling/rocm_smi_before.txt || true
  fi
  python scripts/run_benchmark.py \
    --input data/benchmark/demo_cases.jsonl \
    --output outputs/profiling/demo_results_profiled.jsonl \
    --repair-rounds 1
  if command -v rocm-smi >/dev/null 2>&1; then
    rocm-smi > outputs/profiling/rocm_smi_after.txt || true
  fi
fi
