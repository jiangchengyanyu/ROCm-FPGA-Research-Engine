#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

MODEL_PATH="${MODEL_PATH:-${MODEL_14B_PATH:-/app/agent/models/Qwen2.5-14B-Instruct}}"
MODEL_NAME="${MODEL_NAME:-${MODEL_14B_NAME:-Qwen2.5-14B-Instruct}}"
MODEL_KEY="${MODEL_KEY:-qwen14b}"
MODEL_SIZE_LABEL="${MODEL_SIZE_LABEL:-14B}"
TP_SIZE="${TP_SIZE:-8}"
GPU_LIST="${GPU_LIST:-0,1,2,3,4,5,6,7}"
PORT_BASE="${PORT_BASE:-8120}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
DTYPE="${DTYPE:-float16}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.88}"
PROFILES="${PROFILES:-baseline,prefix,prefix_prefill}"
SERVER_WAIT_SEC="${SERVER_WAIT_SEC:-90}"
REQUESTS_PER_PHASE="${REQUESTS_PER_PHASE:-6}"
PREFIX_REPEAT="${PREFIX_REPEAT:-80}"
SWEEP_CONCURRENCY="${SWEEP_CONCURRENCY:-1,2,4,8}"
SWEEP_MAX_TOKENS="${SWEEP_MAX_TOKENS:-128,256}"
OUTPUT_ROOT="${OUTPUT_ROOT:-benchmark/results/inference_accel/$(date +%Y%m%d_%H%M%S)}"

mkdir -p "$OUTPUT_ROOT"

echo "# ROCm/vLLM Inference Acceleration Suite" > "$OUTPUT_ROOT/run_manifest.md"
{
  echo ""
  echo "- MODEL_NAME: $MODEL_NAME"
  echo "- MODEL_PATH: $MODEL_PATH"
  echo "- MODEL_KEY: $MODEL_KEY"
  echo "- MODEL_SIZE_LABEL: $MODEL_SIZE_LABEL"
  echo "- TP_SIZE: $TP_SIZE"
  echo "- GPU_LIST: $GPU_LIST"
  echo "- MAX_MODEL_LEN: $MAX_MODEL_LEN"
  echo "- PROFILES: $PROFILES"
  echo "- OUTPUT_ROOT: $OUTPUT_ROOT"
} >> "$OUTPUT_ROOT/run_manifest.md"

wait_for_endpoint() {
  local port="$1"
  local model="$2"
  local timeout_sec="${3:-180}"
  python - "$port" "$model" "$timeout_sec" <<'PY'
import json
import sys
import time
import urllib.request

port = int(sys.argv[1])
model = sys.argv[2]
timeout = int(sys.argv[3])
base = f"http://127.0.0.1:{port}/v1"
deadline = time.time() + timeout
last_error = ""
while time.time() < deadline:
    try:
        with urllib.request.urlopen(f"{base}/models", timeout=5) as resp:
            if resp.status < 500:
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
                        print("ready")
                        raise SystemExit(0)
    except Exception as exc:
        last_error = repr(exc)
    time.sleep(5)
print(last_error)
raise SystemExit(1)
PY
}

IFS=',' read -ra PROFILE_VALUES <<< "$PROFILES"

idx=0
for profile in "${PROFILE_VALUES[@]}"; do
  port=$((PORT_BASE + idx))
  profile_dir="$OUTPUT_ROOT/$profile"
  startup_dir="$profile_dir/startup"
  mkdir -p "$profile_dir" "$startup_dir"

  case "$profile" in
    baseline)
      max_num_seqs="${MAX_NUM_SEQS_BASELINE:-1}"
      max_num_batched_tokens=""
      kv_cache_dtype=""
      ;;
    prefix)
      max_num_seqs="${MAX_NUM_SEQS_PREFIX:-4}"
      max_num_batched_tokens=""
      kv_cache_dtype=""
      ;;
    prefix_prefill|prefill|throughput)
      max_num_seqs="${MAX_NUM_SEQS_PREFILL:-8}"
      max_num_batched_tokens="${MAX_NUM_BATCHED_TOKENS_PREFILL:-8192}"
      kv_cache_dtype=""
      ;;
    long_context)
      max_num_seqs="${MAX_NUM_SEQS_LONG_CONTEXT:-4}"
      max_num_batched_tokens="${MAX_NUM_BATCHED_TOKENS_LONG_CONTEXT:-16384}"
      kv_cache_dtype=""
      ;;
    fp8_kv|kv_fp8)
      max_num_seqs="${MAX_NUM_SEQS_FP8:-8}"
      max_num_batched_tokens="${MAX_NUM_BATCHED_TOKENS_FP8:-8192}"
      kv_cache_dtype="${KV_CACHE_DTYPE_FP8:-fp8}"
      ;;
    *)
      max_num_seqs="${MAX_NUM_SEQS_DEFAULT:-4}"
      max_num_batched_tokens="${MAX_NUM_BATCHED_TOKENS:-}"
      kv_cache_dtype="${KV_CACHE_DTYPE:-}"
      ;;
  esac

  cat > "$profile_dir/startup.json" <<JSON
{
  "schema": "inference_accel_profile_startup_v1",
  "profile": "$profile",
  "speed_profile": "$profile",
  "model_name": "$MODEL_NAME",
  "model_path": "$MODEL_PATH",
  "tp_size": $TP_SIZE,
  "gpu_list": "$GPU_LIST",
  "port": $port,
  "max_model_len": $MAX_MODEL_LEN,
  "max_num_seqs": "$max_num_seqs",
  "max_num_batched_tokens": "$max_num_batched_tokens",
  "kv_cache_dtype": "$kv_cache_dtype",
  "gpu_memory_utilization": "$GPU_MEMORY_UTILIZATION",
  "dtype": "$DTYPE"
}
JSON

  echo "=== profile=$profile port=$port ===" | tee -a "$OUTPUT_ROOT/run.log"

  set +e
  MODEL_PATH="$MODEL_PATH" MODEL_NAME="$MODEL_NAME" MODEL_KEY="${MODEL_KEY}_${profile}" MODEL_SIZE_LABEL="$MODEL_SIZE_LABEL" \
  TP_SIZE="$TP_SIZE" GPU_LIST="$GPU_LIST" PORT="$port" MAX_MODEL_LEN="$MAX_MODEL_LEN" MAX_NUM_SEQS="$max_num_seqs" \
  GPU_MEMORY_UTILIZATION="$GPU_MEMORY_UTILIZATION" DTYPE="$DTYPE" OUTPUT_DIR="$startup_dir" \
  VLLM_SPEED_PROFILE="$profile" MAX_NUM_BATCHED_TOKENS="$max_num_batched_tokens" KV_CACHE_DTYPE="$kv_cache_dtype" \
    bash deployment/start_vllm_tp.sh
  start_rc=$?
  set -e

  if [[ "$start_rc" != "0" ]]; then
    echo "profile=$profile startup failed with rc=$start_rc" | tee -a "$OUTPUT_ROOT/run.log"
    idx=$((idx + 1))
    continue
  fi

  sleep "$SERVER_WAIT_SEC"

  if ! wait_for_endpoint "$port" "$MODEL_NAME" 180 > "$profile_dir/endpoint_ready.log" 2>&1; then
    echo "profile=$profile endpoint not ready; see $profile_dir/endpoint_ready.log" | tee -a "$OUTPUT_ROOT/run.log"
    PORTS="$port" PID_DIR="$startup_dir/pids" bash deployment/stop_vllm_ports.sh || true
    idx=$((idx + 1))
    continue
  fi

  BASE_URL="http://127.0.0.1:${port}/v1"

  python scripts/run_vllm_sweep.py \
    --base-url "$BASE_URL" \
    --model "$MODEL_NAME" \
    --concurrency "$SWEEP_CONCURRENCY" \
    --max-tokens "$SWEEP_MAX_TOKENS" \
    --output-csv "$profile_dir/vllm_sweep_detail.csv" \
    --output-md "$profile_dir/vllm_sweep_summary.md"

  python scripts/run_prefix_cache_benchmark.py \
    --base-url "$BASE_URL" \
    --model "$MODEL_NAME" \
    --requests "$REQUESTS_PER_PHASE" \
    --prefix-repeat "$PREFIX_REPEAT" \
    --max-tokens 128 \
    --output-dir "$profile_dir/prefix_cache"

  PORTS="$port" PID_DIR="$startup_dir/pids" bash deployment/stop_vllm_ports.sh || true
  idx=$((idx + 1))
done

python scripts/summarize_inference_accel.py \
  --input-root "$OUTPUT_ROOT" \
  --output-csv "$OUTPUT_ROOT/inference_accel_summary.csv" \
  --output-md "$OUTPUT_ROOT/inference_accel_summary.md"

echo "Wrote $OUTPUT_ROOT"
