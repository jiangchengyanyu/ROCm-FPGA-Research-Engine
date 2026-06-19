#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

MAXSIM_DEVICE="${MAXSIM_DEVICE:-auto}"
MAXSIM_DTYPE="${MAXSIM_DTYPE:-float16}"
MAXSIM_BATCH_DOCS="${MAXSIM_BATCH_DOCS:-32,128,512}"
MAXSIM_QUERY_TOKENS="${MAXSIM_QUERY_TOKENS:-16,32}"
MAXSIM_DOC_TOKENS="${MAXSIM_DOC_TOKENS:-128,256}"

python scripts/run_maxsim_benchmark.py \
  --device "$MAXSIM_DEVICE" \
  --dtype "$MAXSIM_DTYPE" \
  --batch-docs "$MAXSIM_BATCH_DOCS" \
  --query-tokens "$MAXSIM_QUERY_TOKENS" \
  --doc-tokens "$MAXSIM_DOC_TOKENS"

if [[ "${BUILD_HIP_MAXSIM:-0}" == "1" ]]; then
  (
    cd extensions/maxsim_hip
    bash build.sh
  )
fi

python scripts/collect_rocm_results.py
python scripts/make_paper_tables.py
python scripts/generate_final_report.py
