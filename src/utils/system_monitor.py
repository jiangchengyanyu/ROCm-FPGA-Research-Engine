"""System and platform status helpers for the competition cockpit.

The functions are intentionally defensive: missing AMD tools, drivers, or
Python packages should become explicit fallback states instead of UI crashes.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import socket
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _run(command: list[str], timeout: int = 4) -> tuple[int, str]:
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
        return result.returncode, (result.stdout or result.stderr or "").strip()
    except Exception as exc:
        return -1, str(exc)


def _bytes_to_gb(value: float) -> float:
    return round(value / (1024 ** 3), 2)


def get_cpu_status() -> dict[str, Any]:
    status: dict[str, Any] = {
        "name": platform.processor() or platform.machine(),
        "cores_logical": os.cpu_count() or 0,
        "utilization_percent": None,
        "frequency_mhz": None,
        "status": "available",
    }
    try:
        import psutil  # type: ignore
        status["utilization_percent"] = psutil.cpu_percent(interval=0.1)
        freq = psutil.cpu_freq()
        if freq:
            status["frequency_mhz"] = round(freq.current, 1)
        status["cores_physical"] = psutil.cpu_count(logical=False)
    except Exception as exc:
        status["status"] = "limited"
        status["note"] = f"psutil unavailable: {exc}"
    return status


def get_memory_status() -> dict[str, Any]:
    status: dict[str, Any] = {
        "total_gb": None,
        "used_gb": None,
        "available_gb": None,
        "percent": None,
        "uma": "AMD AI MAX+ uses unified memory when running on target hardware",
        "status": "unknown",
    }
    try:
        import psutil  # type: ignore
        mem = psutil.virtual_memory()
        status.update({
            "total_gb": _bytes_to_gb(mem.total),
            "used_gb": _bytes_to_gb(mem.used),
            "available_gb": _bytes_to_gb(mem.available),
            "percent": mem.percent,
            "status": "available",
        })
    except Exception as exc:
        status["note"] = f"psutil unavailable: {exc}"
    return status


def get_gpu_status() -> dict[str, Any]:
    probes = []
    rocm = shutil.which("rocm-smi")
    if rocm:
        code, out = _run([rocm, "--showproductname", "--showuse", "--showmemuse"])
        probes.append({"tool": "rocm-smi", "code": code, "output": out[:1200]})
        if code == 0:
            return {"status": "detected", "backend": "ROCm", "tool": "rocm-smi", "detail": out[:1200]}

    vulkan = shutil.which("vulkaninfo")
    if vulkan:
        code, out = _run([vulkan], timeout=6)
        probes.append({"tool": "vulkaninfo", "code": code, "output": out[:1200]})
        if code == 0:
            lines = [line.strip() for line in out.splitlines() if "deviceName" in line or "GPU" in line]
            return {"status": "detected", "backend": "Vulkan", "tool": "vulkaninfo", "detail": lines[:8] or out[:1200]}

    clinfo = shutil.which("clinfo")
    if clinfo:
        code, out = _run([clinfo], timeout=6)
        probes.append({"tool": "clinfo", "code": code, "output": out[:1200]})
        if code == 0:
            lines = [line.strip() for line in out.splitlines() if "Device Name" in line or "Platform Name" in line]
            return {"status": "detected", "backend": "OpenCL", "tool": "clinfo", "detail": lines[:8] or out[:1200]}

    return {"status": "not_detected", "backend": "pending", "detail": "ROCm/Vulkan/OpenCL tools not detected", "probes": probes}


def get_npu_status() -> dict[str, Any]:
    probes = []
    for tool in ("xrt-smi", "xbutil"):
        exe = shutil.which(tool)
        if exe:
            code, out = _run([exe], timeout=6)
            probes.append({"tool": tool, "code": code, "output": out[:1200]})
            if code == 0 and any(token in out.lower() for token in ("npu", "xdna", "ryzen ai", "aie")):
                return {"status": "detected", "backend": "Ryzen AI/XDNA", "tool": tool, "detail": out[:1200]}

    try:
        import onnxruntime as ort  # type: ignore
        providers = ort.get_available_providers()
        probes.append({"tool": "onnxruntime", "providers": providers})
        vitis = [p for p in providers if "Vitis" in p or "Dml" in p or "NPU" in p]
        if vitis:
            return {"status": "detected", "backend": "ONNX Runtime", "providers": providers, "detail": vitis}
    except Exception as exc:
        probes.append({"tool": "onnxruntime", "error": str(exc)})

    return {
        "status": "fallback",
        "backend": "simulation",
        "detail": "Ryzen AI NPU not detected in current environment; UI marks this as demo/future deployment.",
        "probes": probes,
    }


def _read_settings() -> dict[str, Any]:
    try:
        import yaml
        with open(PROJECT_ROOT / "config" / "settings.yaml", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return {}


def get_llm_status() -> dict[str, Any]:
    cfg = _read_settings().get("llm", {})
    base_url = str(cfg.get("base_url", ""))
    model = str(cfg.get("model_name", ""))
    mode = "remote"
    if "127.0.0.1" in base_url or "localhost" in base_url:
        mode = "local"
    elif not base_url:
        mode = "unknown"

    online = False
    detail = ""
    if base_url:
        health_url = base_url.rstrip("/").replace("/v1", "") + "/health"
        try:
            with urllib.request.urlopen(health_url, timeout=2) as resp:
                online = 200 <= resp.status < 500
                detail = f"health={resp.status}"
        except Exception as exc:
            detail = str(exc)
    return {
        "base_url": base_url,
        "model": model,
        "mode": mode,
        "online": online,
        "backend": "OpenAI-compatible API",
        "detail": detail,
    }


def get_embedding_status() -> dict[str, Any]:
    cfg = _read_settings().get("embedding", {})
    local_path = cfg.get("local_path", "")
    resolved = PROJECT_ROOT / local_path if local_path and not Path(local_path).is_absolute() else Path(local_path or "")
    return {
        "model": cfg.get("model_name", "unknown"),
        "backend": cfg.get("device", "cpu"),
        "local_path": str(resolved) if local_path else "",
        "local_available": bool(local_path and resolved.exists()),
        "fallback_model": cfg.get("fallback_model", ""),
    }


def get_rag_status() -> dict[str, Any]:
    chroma_path = PROJECT_ROOT / "data" / "chroma"
    status: dict[str, Any] = {
        "path": str(chroma_path),
        "collections": 0,
        "chunks": 0,
        "collection_details": [],
        "last_update": None,
        "status": "unknown",
    }
    try:
        import chromadb  # type: ignore
        client = chromadb.PersistentClient(path=str(chroma_path))
        collections = client.list_collections()
        details = []
        total = 0
        for col in collections:
            count = col.count()
            total += count
            details.append({"name": col.name, "chunks": count})
        status.update({
            "collections": len(collections),
            "chunks": total,
            "collection_details": details,
            "status": "available",
        })
    except Exception as exc:
        status["status"] = "unavailable"
        status["note"] = str(exc)

    candidates = [
        PROJECT_ROOT / "data" / "update_report.json",
        PROJECT_ROOT / "data" / "chroma" / "ingestion_log.json",
    ]
    times = [p.stat().st_mtime for p in candidates if p.exists()]
    if times:
        status["last_update"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(max(times)))
    return status


def get_system_status() -> dict[str, Any]:
    llm = get_llm_status()
    embedding = get_embedding_status()
    privacy_mode = "local_only"
    if llm.get("mode") == "remote":
        privacy_mode = "remote_api"
    elif llm.get("mode") == "unknown":
        privacy_mode = "hybrid_api"
    return {
        "cpu": get_cpu_status(),
        "memory": get_memory_status(),
        "gpu": get_gpu_status(),
        "npu": get_npu_status(),
        "llm": llm,
        "embedding": embedding,
        "reranker": _read_settings().get("reranker", {}),
        "rag": get_rag_status(),
        "local_inference": llm.get("mode") == "local",
        "privacy_mode": privacy_mode,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def hardware_partition_markdown() -> str:
    return (
        "## AMD AI MAX+ 硬件分工与设计理由\n\n"
        "- **CPU**：Agent 调度、意图路由、BM25、RRF 融合、结果合成、UI 服务。\n"
        "- **GPU**：本地 LLM 推理、reranker 或 dense retrieval 加速、批量向量计算。\n"
        "- **NPU**：embedding 模型 ONNX INT8 推理、小模型持续在线监控、低功耗后台任务。\n"
        "- **UMA**：大模型权重、向量索引、文档缓存共享统一内存空间，减少数据搬运。\n"
    )


def privacy_markdown(status: dict[str, Any] | None = None) -> str:
    status = status or get_system_status()
    return (
        "## 隐私与安全说明\n\n"
        f"- 当前隐私模式：`{status.get('privacy_mode')}`。\n"
        "- 用户上传的论文、代码和文档默认写入本地知识库或本地会话文件。\n"
        "- 若 LLM endpoint 为远程地址，问题文本可能发送到该 OpenAI-compatible 服务。\n"
        "- 建议比赛正式演示时切换到本地 llama.cpp/ROCm/Vulkan 服务，并清空临时日志。\n"
        "- 可删除 `data/sessions.json`、`data/feedback.jsonl`、上传临时文件以清理演示数据。\n"
    )
