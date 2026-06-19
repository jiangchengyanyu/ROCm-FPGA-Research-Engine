"""rocprof command wrapper."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess


def run_with_rocprof(command: list[str], output_dir: str | Path = "benchmark/results/profile") -> int:
    rocprof = shutil.which("rocprof")
    if not rocprof:
        raise RuntimeError("rocprof not found. Please confirm ROCm profiling tools are installed on the ROCm server.")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    full_cmd = [rocprof, "-d", str(out), "--hip-trace", "--stats", *command]
    proc = subprocess.run(full_cmd)
    return proc.returncode

