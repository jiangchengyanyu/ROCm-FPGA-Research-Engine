#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PORTS="${PORTS:-8020,8028,8050,8054,8058}"
MODEL_NAME="${MODEL_NAME:-${MODEL_14B_NAME:-Qwen2.5-14B-Instruct}}"
OUTPUT_DIR="${OUTPUT_DIR:-benchmark/results/model_parallel/summaries}"
mkdir -p "$OUTPUT_DIR"

python - "$PORTS" "$MODEL_NAME" "$OUTPUT_DIR" <<'PY'
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ports = [int(x) for x in sys.argv[1].split(",") if x.strip()]
model = sys.argv[2]
out = Path(sys.argv[3])
rows = []
for port in ports:
    base = f"http://127.0.0.1:{port}/v1"
    item = {"port": port, "base_url": base, "models_status": "missing, need rerun", "chat_status": "missing, need rerun"}
    try:
        with urllib.request.urlopen(f"{base}/models", timeout=5) as resp:
            item["models_status"] = f"available:{resp.status}"
    except Exception as exc:
        item["models_error"] = repr(exc)[:500]
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": "Say OK for endpoint check."}],
        "max_tokens": 8,
        "temperature": 0,
    }).encode("utf-8")
    req = urllib.request.Request(f"{base}/chat/completions", data=payload, headers={"Content-Type": "application/json"})
    start = time.time()
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            item["chat_status"] = f"available:{resp.status}"
            item["latency_s"] = round(time.time() - start, 4)
    except Exception as exc:
        item["chat_error"] = repr(exc)[:500]
    rows.append(item)

json_path = out / "vllm_port_check.json"
md_path = out / "vllm_port_check.md"
json_path.write_text(json.dumps({"schema": "vllm_port_check_v1", "ports": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
lines = ["# vLLM Port Check", "", "| Port | Models | Chat | Latency |", "|---:|---|---|---:|"]
for row in rows:
    lines.append(f"| {row['port']} | {row['models_status']} | {row['chat_status']} | {row.get('latency_s', '')} |")
md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Wrote {json_path}")
print(f"Wrote {md_path}")
PY
