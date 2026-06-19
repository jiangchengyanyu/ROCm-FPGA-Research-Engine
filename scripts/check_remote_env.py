"""Preflight checks for the remote ROCm competition platform.

The remote ROCm server is treated as a preconfigured environment. This script
only detects and records the environment; it does not install or modify
packages.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import yaml


PACKAGE_NAMES = [
    "torch",
    "vllm",
    "ray",
    "transformers",
    "huggingface_hub",
    "setuptools",
    "httpx",
    "pyyaml",
]

ROCM_COMMANDS = [
    ["amd-smi", "list"],
    ["amd-smi", "metric"],
    ["rocminfo"],
    ["rocm-smi"],
    ["hipcc", "--version"],
]


def command_probe(cmd: list[str], timeout: int = 20) -> dict[str, Any]:
    exe = shutil.which(cmd[0])
    if not exe:
        return {
            "cmd": cmd,
            "available": False,
            "usable": False,
            "returncode": None,
            "stdout": "",
            "stderr": f"{cmd[0]} not found",
        }
    try:
        proc = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        return {
            "cmd": cmd,
            "available": True,
            "usable": False,
            "returncode": None,
            "stdout": (exc.stdout or "")[-8000:] if isinstance(exc.stdout, str) else "",
            "stderr": f"command timed out after {timeout}s",
        }
    combined = f"{proc.stdout}\n{proc.stderr}".lower()
    usable = proc.returncode == 0 and "invalid platform" not in combined and "access is denied" not in combined
    return {
        "cmd": cmd,
        "available": True,
        "usable": usable,
        "returncode": proc.returncode,
        "stdout": proc.stdout[-8000:],
        "stderr": proc.stderr[-4000:],
    }


def package_versions() -> dict[str, Any]:
    versions: dict[str, Any] = {}
    for name in PACKAGE_NAMES:
        try:
            versions[name] = {"installed": True, "version": importlib.metadata.version(name)}
        except importlib.metadata.PackageNotFoundError:
            versions[name] = {"installed": False, "version": None}
    return versions


def torch_probe() -> dict[str, Any]:
    try:
        import torch  # type: ignore

        device_count = torch.cuda.device_count() if hasattr(torch, "cuda") else 0
        devices = []
        for idx in range(device_count):
            try:
                props = torch.cuda.get_device_properties(idx)
                devices.append({
                    "index": idx,
                    "name": getattr(props, "name", ""),
                    "total_memory_gib": round(getattr(props, "total_memory", 0) / (1024**3), 3),
                })
            except Exception as exc:
                devices.append({"index": idx, "error": str(exc)})
        return {
            "imported": True,
            "version": torch.__version__,
            "hip": getattr(torch.version, "hip", None),
            "cuda_available": bool(torch.cuda.is_available()) if hasattr(torch, "cuda") else False,
            "device_count": device_count,
            "devices": devices,
        }
    except Exception as exc:
        return {"imported": False, "error": str(exc)}


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def resolve_model_path(args: argparse.Namespace, config: dict[str, Any]) -> Path:
    model_cfg = config.get("model", {}) if isinstance(config, dict) else {}
    candidates = [
        args.model_path,
        os.getenv("MODEL_PATH"),
        model_cfg.get("model_path"),
        "/app/agent/models/Qwen2.5-14B-Instruct",
        "/models/Qwen2.5-14B-Instruct",
    ]
    for item in candidates:
        if item:
            return Path(str(item))
    return Path("/app/agent/models/Qwen2.5-14B-Instruct")


def model_probe(model_path: Path) -> dict[str, Any]:
    exists = model_path.exists()
    files = []
    total_size = 0
    if exists and model_path.is_dir():
        for item in model_path.iterdir():
            if item.is_file():
                size = item.stat().st_size
                total_size += size
                if item.suffix in {".json", ".safetensors", ".txt", ".model"}:
                    files.append({"name": item.name, "size_bytes": size})
    return {
        "path": str(model_path),
        "exists": exists,
        "is_dir": model_path.is_dir() if exists else False,
        "file_count": len(files),
        "listed_files": files[:40],
        "listed_size_gib": round(total_size / (1024**3), 3),
        "has_safetensors": any(item["name"].endswith(".safetensors") for item in files),
        "has_config_json": any(item["name"] == "config.json" for item in files),
        "has_tokenizer": any("tokenizer" in item["name"] for item in files),
    }


def endpoint_probe(base_url: str, timeout: int = 5) -> dict[str, Any]:
    try:
        import httpx

        url = base_url.rstrip("/") + "/models"
        response = httpx.get(url, timeout=timeout)
        return {
            "base_url": base_url,
            "checked": True,
            "reachable": response.status_code < 500,
            "status_code": response.status_code,
            "body_head": response.text[:1000],
        }
    except Exception as exc:
        return {"base_url": base_url, "checked": True, "reachable": False, "error": str(exc)}


def compute_status(payload: dict[str, Any], require_model: bool) -> tuple[str, list[str]]:
    issues: list[str] = []
    packages = payload["packages"]
    for name in ["torch", "vllm", "transformers", "httpx"]:
        if not packages.get(name, {}).get("installed"):
            issues.append(f"missing package: {name}")
    torch_info = payload["torch"]
    if not torch_info.get("imported"):
        issues.append("torch import failed")
    elif not torch_info.get("hip"):
        issues.append("torch.version.hip is empty")
    if require_model and not payload["model"].get("exists"):
        issues.append(f"model path not found: {payload['model'].get('path')}")
    usable_rocm = any(item.get("usable") for item in payload["rocm_commands"].values())
    if not usable_rocm:
        issues.append("no usable ROCm command output detected")
    return ("pass" if not issues else "warning"), issues


def to_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Remote ROCm Preflight Report",
        "",
        f"- Status: {payload['status']}",
        f"- Python: `{payload['python']}`",
        f"- Working directory: `{payload['cwd']}`",
        f"- Config: `{payload['config_path']}`",
        f"- Model path: `{payload['model']['path']}`",
        "",
        "## Issues",
        "",
    ]
    if payload["issues"]:
        lines.extend(f"- {issue}" for issue in payload["issues"])
    else:
        lines.append("- none")

    lines.extend([
        "",
        "## Python Packages",
        "",
        "| Package | Installed | Version |",
        "|---|---|---|",
    ])
    for name, info in payload["packages"].items():
        lines.append(f"| {name} | {info.get('installed')} | {info.get('version') or '-'} |")

    torch_info = payload["torch"]
    lines.extend([
        "",
        "## Torch / HIP",
        "",
        f"- Imported: {torch_info.get('imported')}",
        f"- Version: {torch_info.get('version', '-')}",
        f"- HIP: {torch_info.get('hip', '-')}",
        f"- CUDA/HIP available through torch.cuda: {torch_info.get('cuda_available', '-')}",
        f"- Device count: {torch_info.get('device_count', '-')}",
        "",
        "## ROCm Commands",
        "",
        "| Command | Available | Usable | Return code |",
        "|---|---|---|---:|",
    ])
    for name, info in payload["rocm_commands"].items():
        lines.append(f"| `{name}` | {info.get('available')} | {info.get('usable')} | {info.get('returncode')} |")

    model = payload["model"]
    lines.extend([
        "",
        "## Model Files",
        "",
        f"- Exists: {model.get('exists')}",
        f"- Directory: {model.get('is_dir')}",
        f"- Listed size: {model.get('listed_size_gib')} GiB",
        f"- Has safetensors: {model.get('has_safetensors')}",
        f"- Has config.json: {model.get('has_config_json')}",
        f"- Has tokenizer: {model.get('has_tokenizer')}",
    ])
    if payload.get("endpoint"):
        endpoint = payload["endpoint"]
        lines.extend([
            "",
            "## vLLM Endpoint",
            "",
            f"- Base URL: `{endpoint.get('base_url')}`",
            f"- Reachable: {endpoint.get('reachable')}",
            f"- Status code: {endpoint.get('status_code', '-')}",
        ])
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Check preconfigured remote ROCm environment.")
    parser.add_argument("--config", default="configs/rocm_platform.yaml")
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--check-endpoint", action="store_true")
    parser.add_argument("--require-model", action="store_true")
    parser.add_argument("--output-json", default="benchmark/results/remote_env_preflight.json")
    parser.add_argument("--output-md", default="benchmark/results/remote_env_preflight.md")
    args = parser.parse_args()

    config_path = Path(args.config)
    config = load_yaml(config_path)
    model_path = resolve_model_path(args, config)
    model_cfg = config.get("model", {}) if isinstance(config, dict) else {}
    base_url = args.base_url or os.getenv("LLM_BASE_URL") or model_cfg.get("base_url") or "http://127.0.0.1:8000/v1"
    payload = {
        "schema": "remote_rocm_preflight_v1",
        "cwd": str(Path.cwd()),
        "python": sys.version,
        "config_path": str(config_path),
        "environment_variables": {
            key: os.getenv(key)
            for key in ["HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "MODEL_PATH", "LLM_BASE_URL"]
            if os.getenv(key) is not None
        },
        "packages": package_versions(),
        "torch": torch_probe(),
        "rocm_commands": {" ".join(cmd): command_probe(cmd) for cmd in ROCM_COMMANDS},
        "model": model_probe(model_path),
        "endpoint": endpoint_probe(base_url) if args.check_endpoint else None,
    }
    status, issues = compute_status(payload, require_model=args.require_model)
    payload["status"] = status
    payload["issues"] = issues

    out_json = Path(args.output_json)
    out_md = Path(args.output_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text(to_markdown(payload), encoding="utf-8")
    print(f"Wrote {out_json}")
    print(f"Wrote {out_md}")
    if status != "pass":
        print("Preflight completed with warnings; inspect the Markdown report before running benchmarks.")


if __name__ == "__main__":
    main()
