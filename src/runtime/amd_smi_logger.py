"""Periodic amd-smi logger for ROCm benchmark runs."""

from __future__ import annotations

import csv
from pathlib import Path
import shutil
import subprocess
import time


def log_amd_smi(output: str | Path, duration_sec: int, interval_sec: float = 1.0) -> None:
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    amd_smi = shutil.which("amd-smi")
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["timestamp", "available", "stdout", "stderr"])
        writer.writeheader()
        deadline = time.time() + duration_sec
        while time.time() < deadline:
            if not amd_smi:
                writer.writerow({"timestamp": time.time(), "available": False, "stdout": "", "stderr": "amd-smi not found"})
                return
            proc = subprocess.run([amd_smi, "metric"], capture_output=True, text=True, timeout=20)
            writer.writerow({
                "timestamp": time.time(),
                "available": True,
                "stdout": proc.stdout[-4000:],
                "stderr": proc.stderr[-1000:],
            })
            time.sleep(interval_sec)

