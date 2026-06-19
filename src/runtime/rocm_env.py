"""Collect ROCm environment information without requiring ROCm locally."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any


def _run(cmd: list[str], timeout: int = 20) -> dict[str, Any]:
    exe = shutil.which(cmd[0])
    if not exe:
        return {"cmd": cmd, "available": False, "returncode": None, "stdout": "", "stderr": f"{cmd[0]} not found"}
    try:
        proc = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        return {
            "cmd": cmd,
            "available": True,
            "returncode": None,
            "stdout": (exc.stdout or "")[-8000:] if isinstance(exc.stdout, str) else "",
            "stderr": f"command timed out after {timeout}s",
        }
    return {
        "cmd": cmd,
        "available": True,
        "returncode": proc.returncode,
        "stdout": proc.stdout[-8000:],
        "stderr": proc.stderr[-4000:],
    }


def collect_rocm_env() -> dict[str, Any]:
    torch_probe = [
        "python",
        "-c",
        "import torch; print(torch.__version__); print(getattr(torch.version, 'hip', None)); print(torch.cuda.is_available())",
    ]
    return {
        "rocminfo": _run(["rocminfo"]),
        "amd_smi_list": _run(["amd-smi", "list"]),
        "torch": _run(torch_probe),
    }


def save_rocm_env(output: str | Path = "benchmark/results/rocm_env.json") -> dict[str, Any]:
    payload = collect_rocm_env()
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    save_rocm_env()
    print("Wrote ROCm environment report to benchmark/results/rocm_env.json")
