"""Lightweight task routing for FPGA/HLS requests."""

from __future__ import annotations

from enum import Enum


class TaskType(str, Enum):
    MANUAL_RULE = "manual_rule_query"
    PAPER_METHOD = "paper_method_query"
    CODE_EXAMPLE = "code_example_query"
    ERROR_DIAGNOSIS = "error_diagnosis_query"
    ROCM_PLATFORM = "rocm_platform_query"
    MIXED_DESIGN = "mixed_design_query"


def route_task(text: str) -> TaskType:
    q = text.lower()
    if any(k in q for k in ["error", "failed", "unknown", "报错", "失败", "诊断", "修复"]):
        return TaskType.ERROR_DIAGNOSIS
    if any(k in q for k in ["rocm", "amd-smi", "rocprof", "w7900", "显存", "gpu"]):
        return TaskType.ROCM_PLATFORM
    if any(k in q for k in ["paper", "论文", "method", "architecture", "算法"]):
        return TaskType.PAPER_METHOD
    if any(k in q for k in ["pragma", "interface", "pipeline", "dataflow", "unroll", "array_partition"]):
        return TaskType.CODE_EXAMPLE
    if any(k in q for k in ["manual", "ug1399", "ug902", "规则", "手册"]):
        return TaskType.MANUAL_RULE
    return TaskType.MIXED_DESIGN
