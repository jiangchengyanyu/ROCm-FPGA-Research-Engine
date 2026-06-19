"""Verification and repair-loop helpers for the ROCm preparation workflow."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
import json
from typing import Any

from src.agent.tools.code_verifier import CodeVerifier, VerificationReport


@dataclass
class RepairRound:
    round: int
    passed: bool
    errors: list[str]
    output_path: str | None = None


def summarize_errors(report: VerificationReport) -> list[str]:
    errors: list[str] = []
    for issue in report.lint.get("issues", []):
        if issue.get("severity") in {"error", "warning"}:
            errors.append(f"{issue.get('code')}: {issue.get('message')}")
    if report.compile_passed is False and report.compile_stderr:
        errors.append("COMPILE_ERROR: " + report.compile_stderr.strip().splitlines()[-1])
    return errors


def build_repair_prompt(original_prompt: str, generated_code: str, report: VerificationReport) -> str:
    errors = "\n".join(f"- {e}" for e in summarize_errors(report)) or "- no explicit errors"
    return f"""请修复下面的 HLS/C++ 代码。只修复检查器指出的问题，不做无关重写。

原始任务：
{original_prompt}

检查器发现的问题：
{errors}

待修复代码：
```cpp
{generated_code}
```

请按以下格式输出：
## 修复说明
## 修复后 HLS C/C++ 代码
```cpp
// fixed code here
```
## 仍需人工确认
"""


def write_verification_log(path: str | Path, payload: dict[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def verify_code(code: str, enable_compile: bool = True) -> VerificationReport:
    return CodeVerifier(enable_compile=enable_compile).verify(code)


def round_to_dict(round_info: RepairRound) -> dict[str, Any]:
    return asdict(round_info)
