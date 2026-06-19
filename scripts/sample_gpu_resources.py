"""Sample ROCm GPU resource usage while an experiment is running."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any


FIELDS = ["timestamp_s", "tool", "returncode", "raw"]


def run_tool() -> tuple[str, int, str]:
    if shutil.which("amd-smi"):
        cmd = ["amd-smi", "metric", "--json"]
        tool = "amd-smi"
    elif shutil.which("rocm-smi"):
        cmd = ["rocm-smi", "--showuse", "--showmemuse", "--showtemp", "--json"]
        tool = "rocm-smi"
    else:
        return "missing", 127, "No amd-smi or rocm-smi found"
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    return tool, proc.returncode, proc.stdout[:5000]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="benchmark/results/model_parallel/gpu_samples/gpu_resource_samples.csv")
    parser.add_argument("--summary-json", default="benchmark/results/model_parallel/gpu_samples/gpu_resource_samples_summary.json")
    parser.add_argument("--interval-sec", type=float, default=1.0)
    parser.add_argument("--duration-sec", type=float, default=60.0)
    args = parser.parse_args()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    samples: list[dict[str, Any]] = []
    start = time.time()
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        while time.time() - start <= args.duration_sec:
            tool, returncode, raw = run_tool()
            row = {
                "timestamp_s": round(time.time() - start, 3),
                "tool": tool,
                "returncode": returncode,
                "raw": raw.replace("\n", "\\n"),
            }
            samples.append(row)
            writer.writerow(row)
            f.flush()
            if tool == "missing":
                break
            time.sleep(args.interval_sec)

    summary = {
        "schema": "gpu_resource_sampling_summary_v1",
        "output_csv": str(out),
        "samples": len(samples),
        "tool": samples[0]["tool"] if samples else "none",
        "status": "available" if samples and samples[0]["tool"] != "missing" else "tool_missing",
    }
    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
