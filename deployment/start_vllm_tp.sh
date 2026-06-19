#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

MODEL_PATH="${MODEL_PATH:-${MODEL_14B_PATH:-/app/agent/models/Qwen2.5-14B-Instruct}}"
MODEL_NAME="${MODEL_NAME:-${MODEL_14B_NAME:-Qwen2.5-14B-Instruct}}"
MODEL_KEY="${MODEL_KEY:-qwen14b}"
MODEL_SIZE_LABEL="${MODEL_SIZE_LABEL:-14B}"
TP_SIZE="${TP_SIZE:-8}"
GPU_LIST="${GPU_LIST:-0,1,2,3,4,5,6,7}"
PORT="${PORT:-8028}"
HOST="${HOST:-0.0.0.0}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.88}"
DTYPE="${DTYPE:-float16}"
OUTPUT_DIR="${OUTPUT_DIR:-benchmark/results/model_parallel}"
LOG_DIR="${LOG_DIR:-$OUTPUT_DIR/logs}"
PID_DIR="${PID_DIR:-$OUTPUT_DIR/pids}"
EXTRA_VLLM_ARGS="${EXTRA_VLLM_ARGS:-}"
VLLM_SPEED_PROFILE="${VLLM_SPEED_PROFILE:-baseline}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-}"
ENABLE_CHUNKED_PREFILL="${ENABLE_CHUNKED_PREFILL:-}"
DISABLE_LOG_REQUESTS="${DISABLE_LOG_REQUESTS:-}"

mkdir -p "$LOG_DIR" "$PID_DIR" "$OUTPUT_DIR/summaries"

python - "$PORT" <<'PY'
import socket
import sys

port = int(sys.argv[1])
sock = socket.socket()
sock.settimeout(1)
try:
    sock.connect(("127.0.0.1", port))
except OSError:
    sock.close()
    raise SystemExit(0)
sock.close()
raise SystemExit(f"Port {port} is already in use. Stop the existing service or choose another port.")
PY

if [[ ! -e "$MODEL_PATH" ]]; then
  echo "MODEL_PATH does not exist: $MODEL_PATH" >&2
  echo "Set MODEL_PATH, MODEL_14B_PATH, or LARGE_MODEL_PATH on the remote ROCm platform." >&2
  exit 2
fi

hip_list="$(python - "$TP_SIZE" <<'PY'
import sys
n = int(sys.argv[1])
print(",".join(str(i) for i in range(n)))
PY
)"

log_file="$LOG_DIR/vllm_${MODEL_KEY}_tp${TP_SIZE}_port${PORT}.log"
pid_file="$PID_DIR/port_${PORT}.pid"
meta_file="$OUTPUT_DIR/summaries/vllm_${MODEL_KEY}_tp${TP_SIZE}_port${PORT}_startup.json"
resolved_meta_file="$OUTPUT_DIR/summaries/vllm_${MODEL_KEY}_tp${TP_SIZE}_port${PORT}_resolved.json"

cat > "$meta_file" <<JSON
{
  "schema": "vllm_tp_startup_v1",
  "model_key": "$MODEL_KEY",
  "model_size_label": "$MODEL_SIZE_LABEL",
  "model_name": "$MODEL_NAME",
  "model_path": "$MODEL_PATH",
  "tp_size": $TP_SIZE,
  "gpu_list": "$GPU_LIST",
  "rocr_visible_devices": "$GPU_LIST",
  "hip_visible_devices": "$hip_list",
  "port": $PORT,
  "max_model_len": $MAX_MODEL_LEN,
  "max_num_seqs": $MAX_NUM_SEQS,
  "gpu_memory_utilization": $GPU_MEMORY_UTILIZATION,
  "dtype": "$DTYPE",
  "speed_profile": "$VLLM_SPEED_PROFILE",
  "max_num_batched_tokens": "$MAX_NUM_BATCHED_TOKENS",
  "kv_cache_dtype": "$KV_CACHE_DTYPE",
  "enable_prefix_caching": "$ENABLE_PREFIX_CACHING",
  "enable_chunked_prefill": "$ENABLE_CHUNKED_PREFILL",
  "disable_log_requests": "$DISABLE_LOG_REQUESTS",
  "extra_vllm_args": "$EXTRA_VLLM_ARGS",
  "log_file": "$log_file"
}
JSON

echo "Starting vLLM TP service"
echo "MODEL_NAME=$MODEL_NAME"
echo "MODEL_PATH=$MODEL_PATH"
echo "TP_SIZE=$TP_SIZE GPU_LIST=$GPU_LIST HIP_VISIBLE_DEVICES=$hip_list PORT=$PORT"
echo "VLLM_SPEED_PROFILE=$VLLM_SPEED_PROFILE"
echo "log=$log_file"

vllm_args=(
  --model "$MODEL_PATH"
  --served-model-name "$MODEL_NAME"
  --host "$HOST"
  --port "$PORT"
  --tensor-parallel-size "$TP_SIZE"
  --dtype "$DTYPE"
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-seqs "$MAX_NUM_SEQS"
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
)

case "$VLLM_SPEED_PROFILE" in
  baseline)
    ;;
  prefix|prefix_cache)
    ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-1}"
    DISABLE_LOG_REQUESTS="${DISABLE_LOG_REQUESTS:-1}"
    ;;
  prefill|prefix_prefill|throughput)
    ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-1}"
    ENABLE_CHUNKED_PREFILL="${ENABLE_CHUNKED_PREFILL:-1}"
    DISABLE_LOG_REQUESTS="${DISABLE_LOG_REQUESTS:-1}"
    MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
    ;;
  long_context)
    ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-1}"
    ENABLE_CHUNKED_PREFILL="${ENABLE_CHUNKED_PREFILL:-1}"
    DISABLE_LOG_REQUESTS="${DISABLE_LOG_REQUESTS:-1}"
    MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}"
    ;;
  fp8_kv|kv_fp8)
    ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-1}"
    ENABLE_CHUNKED_PREFILL="${ENABLE_CHUNKED_PREFILL:-1}"
    DISABLE_LOG_REQUESTS="${DISABLE_LOG_REQUESTS:-1}"
    MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
    KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"
    ;;
  *)
    echo "Unknown VLLM_SPEED_PROFILE=$VLLM_SPEED_PROFILE. Using explicit env/EXTRA_VLLM_ARGS only." >&2
    ;;
esac

if [[ "$ENABLE_PREFIX_CACHING" == "1" || "$ENABLE_PREFIX_CACHING" == "true" ]]; then
  vllm_args+=(--enable-prefix-caching)
fi
if [[ "$ENABLE_CHUNKED_PREFILL" == "1" || "$ENABLE_CHUNKED_PREFILL" == "true" ]]; then
  vllm_args+=(--enable-chunked-prefill)
fi
if [[ -n "$MAX_NUM_BATCHED_TOKENS" ]]; then
  vllm_args+=(--max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS")
fi
if [[ -n "$KV_CACHE_DTYPE" ]]; then
  vllm_args+=(--kv-cache-dtype "$KV_CACHE_DTYPE")
fi
if [[ "$DISABLE_LOG_REQUESTS" == "1" || "$DISABLE_LOG_REQUESTS" == "true" ]]; then
  vllm_args+=(--disable-log-requests)
fi

if [[ -n "$EXTRA_VLLM_ARGS" ]]; then
  # shellcheck disable=SC2206
  extra_args=( $EXTRA_VLLM_ARGS )
  vllm_args+=("${extra_args[@]}")
fi

printf 'Resolved vLLM args:'
printf ' %q' "${vllm_args[@]}"
printf '\n'

python - "$resolved_meta_file" \
  "$MODEL_KEY" "$MODEL_SIZE_LABEL" "$MODEL_NAME" "$MODEL_PATH" "$TP_SIZE" "$GPU_LIST" "$hip_list" \
  "$PORT" "$MAX_MODEL_LEN" "$MAX_NUM_SEQS" "$GPU_MEMORY_UTILIZATION" "$DTYPE" "$VLLM_SPEED_PROFILE" \
  "$MAX_NUM_BATCHED_TOKENS" "$KV_CACHE_DTYPE" "$ENABLE_PREFIX_CACHING" "$ENABLE_CHUNKED_PREFILL" \
  "$DISABLE_LOG_REQUESTS" "$EXTRA_VLLM_ARGS" "$log_file" "${vllm_args[@]}" <<'PY'
import json
import sys
from pathlib import Path

(
    path,
    model_key,
    model_size_label,
    model_name,
    model_path,
    tp_size,
    gpu_list,
    hip_visible_devices,
    port,
    max_model_len,
    max_num_seqs,
    gpu_memory_utilization,
    dtype,
    speed_profile,
    max_num_batched_tokens,
    kv_cache_dtype,
    enable_prefix_caching,
    enable_chunked_prefill,
    disable_log_requests,
    extra_vllm_args,
    log_file,
) = sys.argv[1:22]

payload = {
    "schema": "vllm_tp_resolved_startup_v1",
    "model_key": model_key,
    "model_size_label": model_size_label,
    "model_name": model_name,
    "model_path": model_path,
    "tp_size": int(tp_size),
    "gpu_list": gpu_list,
    "rocr_visible_devices": gpu_list,
    "hip_visible_devices": hip_visible_devices,
    "port": int(port),
    "max_model_len": int(max_model_len),
    "max_num_seqs": int(max_num_seqs),
    "gpu_memory_utilization": float(gpu_memory_utilization),
    "dtype": dtype,
    "speed_profile": speed_profile,
    "max_num_batched_tokens": max_num_batched_tokens,
    "kv_cache_dtype": kv_cache_dtype,
    "enable_prefix_caching": enable_prefix_caching,
    "enable_chunked_prefill": enable_chunked_prefill,
    "disable_log_requests": disable_log_requests,
    "extra_vllm_args": extra_vllm_args,
    "resolved_vllm_args": sys.argv[22:],
    "log_file": log_file,
}
Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
PY

(
  export ROCR_VISIBLE_DEVICES="$GPU_LIST"
  export HIP_VISIBLE_DEVICES="$hip_list"
  exec python -m vllm.entrypoints.openai.api_server "${vllm_args[@]}"
) > "$log_file" 2>&1 &

echo "$!" > "$pid_file"
echo "PID written to $pid_file"
echo "Startup metadata written to $meta_file"
echo "Resolved startup metadata written to $resolved_meta_file"
