#!/usr/bin/env bash
set -euo pipefail

mkdir -p build

if ! command -v hipcc >/dev/null 2>&1; then
  echo "hipcc not found; MaxSim HIP prototype build is blocked on this environment." | tee build/build.log
  exit 0
fi

hipcc -O2 maxsim_hip.cpp -o build/maxsim_hip_smoke 2>&1 | tee build/build.log
./build/maxsim_hip_smoke 2>&1 | tee build/run.log

