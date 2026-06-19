#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

MODEL_PATH="${MODEL_PATH:-/app/agent/models/Qwen2.5-14B-Instruct}"
MODEL_NAME="${MODEL_NAME:-Qwen2.5-14B-Instruct}"
GPUS="${GPUS:-8}"
START_PORT="${START_PORT:-8000}"
INPUT="${INPUT:-data/benchmark/fpga_hls_tasks.jsonl}"
VLLM_SPEED_PROFILE="${VLLM_SPEED_PROFILE:-prefix_prefill}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.88}"
SERVER_WAIT_SEC="${SERVER_WAIT_SEC:-90}"
OUTPUT_DIR="${OUTPUT_DIR:-benchmark/results/8gpu_parallel_14b_full50_accel_$(date +%Y%m%d_%H%M%S)}"

mkdir -p "$OUTPUT_DIR/logs"

cat > "$OUTPUT_DIR/run_manifest.md" <<EOF
# ROCm 8GPU Full50 Accelerated Agent Run

- MODEL_NAME: $MODEL_NAME
- MODEL_PATH: $MODEL_PATH
- GPUS: $GPUS
- START_PORT: $START_PORT
- INPUT: $INPUT
- VLLM_SPEED_PROFILE: $VLLM_SPEED_PROFILE
- MAX_MODEL_LEN: $MAX_MODEL_LEN
- MAX_NUM_SEQS: $MAX_NUM_SEQS
- MAX_NUM_BATCHED_TOKENS: $MAX_NUM_BATCHED_TOKENS
- GPU_MEMORY_UTILIZATION: $GPU_MEMORY_UTILIZATION

This run is intended to compare against the previous 14B full50 ROCm Agent run.
Use it as end-to-end evidence only when endpoint startup succeeds and
\`e2e_8gpu_summary.json\` reports 50 tasks with valid artifacts.
EOF

wait_for_all_endpoints() {
  local start_port="$1"
  local workers="$2"
  local model="$3"
  local timeout_sec="${4:-300}"
  python - "$start_port" "$workers" "$model" "$timeout_sec" <<'PY'
import json
import sys
import time
import urllib.request

start_port = int(sys.argv[1])
workers = int(sys.argv[2])
model = sys.argv[3]
timeout = int(sys.argv[4])
deadline = time.time() + timeout
ready = set()
last_error = {}

while time.time() < deadline:
    for idx in range(workers):
        port = start_port + idx
        if port in ready:
            continue
        base = f"http://127.0.0.1:{port}/v1"
        try:
            with urllib.request.urlopen(f"{base}/models", timeout=5) as resp:
                if resp.status >= 500:
                    continue
            payload = json.dumps({
                "model": model,
                "messages": [{"role": "user", "content": "Say OK."}],
                "temperature": 0,
                "max_tokens": 8,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"{base}/chat/completions",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=30) as chat:
                if chat.status < 500:
                    ready.add(port)
        except Exception as exc:
            last_error[port] = repr(exc)
    if len(ready) == workers:
        print(f"ready: {sorted(ready)}")
        raise SystemExit(0)
    time.sleep(5)

print(json.dumps({"ready": sorted(ready), "last_error": last_error}, ensure_ascii=False, indent=2))
raise SystemExit(1)
PY
}

cleanup() {
  PID_FILE="$OUTPUT_DIR/vllm_pids.txt" bash deployment/stop_vllm_8gpu.sh || true
}
trap cleanup EXIT

GPUS="$GPUS" \
START_PORT="$START_PORT" \
MODEL_PATH="$MODEL_PATH" \
MODEL_NAME="$MODEL_NAME" \
MAX_MODEL_LEN="$MAX_MODEL_LEN" \
MAX_NUM_SEQS="$MAX_NUM_SEQS" \
MAX_NUM_BATCHED_TOKENS="$MAX_NUM_BATCHED_TOKENS" \
GPU_MEMORY_UTILIZATION="$GPU_MEMORY_UTILIZATION" \
VLLM_SPEED_PROFILE="$VLLM_SPEED_PROFILE" \
LOG_DIR="$OUTPUT_DIR/logs" \
PID_FILE="$OUTPUT_DIR/vllm_pids.txt" \
  bash deployment/start_vllm_8gpu.sh

sleep "$SERVER_WAIT_SEC"

wait_for_all_endpoints "$START_PORT" "$GPUS" "$MODEL_NAME" 300 > "$OUTPUT_DIR/endpoint_ready.log" 2>&1

WORKERS="$GPUS" \
START_PORT="$START_PORT" \
INPUT="$INPUT" \
OUTPUT_DIR="$OUTPUT_DIR" \
MODEL_NAME="$MODEL_NAME" \
  bash deployment/run_8gpu_benchmark.sh

echo "Wrote $OUTPUT_DIR"
