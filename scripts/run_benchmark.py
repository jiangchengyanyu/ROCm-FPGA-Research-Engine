"""Run local/ROCm benchmark cases for the FPGA-HLS workflow.

Use --dry-run locally to validate the pipeline without a model server.
On ROCm, start the Qwen2.5-14B-Instruct OpenAI-compatible server first.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.tools.hls_lint import extract_cpp_code
from src.agent.verifier import build_repair_prompt, summarize_errors, verify_code
from src.models.llm import LLM, LLMError


PROMPT_DIR = PROJECT_ROOT / "config" / "prompts"


def load_prompt(task_type: str) -> str:
    mapping = {
        "code_generation": "hls_codegen.md",
        "repair": "hls_repair.md",
        "error_diagnosis": "error_diagnosis.md",
        "design_advice": "design_advice.md",
        "pragma_explanation": "design_advice.md",
        "doc_qa": "design_advice.md",
    }
    path = PROMPT_DIR / mapping.get(task_type, "design_advice.md")
    return path.read_text(encoding="utf-8")


def load_cases(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        cases.append(json.loads(line))
        if limit and len(cases) >= limit:
            break
    return cases


def dry_response(case: dict[str, Any]) -> str:
    task_type = case.get("task_type")
    if task_type in {"code_generation", "repair"}:
        return """## 设计思路
使用简单顶层函数和 pipeline 循环作为本地 dry-run 输出。

## HLS C/C++ 代码
```cpp
#include <ap_int.h>

void top(const ap_int<16> a[16], ap_int<16> b[16]) {
#pragma HLS ARRAY_PARTITION variable=a complete dim=1
  for (int i = 0; i < 16; ++i) {
#pragma HLS PIPELINE II=1
    b[i] = a[i] + 1;
  }
}
```

## pragma 解释
ARRAY_PARTITION 增加并行访问端口，PIPELINE 提升循环吞吐。

## 引用依据
UG1399, Vitis HLS introductory examples.
"""
    return "## 回答\n这是 dry-run 响应。请在 ROCm 上接入 Qwen2.5-14B-Instruct 生成正式结果。\n\n## 引用依据\nUG1399 / local examples"


def run_case(case: dict[str, Any], llm: LLM | None, dry_run: bool, repair_rounds: int) -> dict[str, Any]:
    start = time.perf_counter()
    task_type = case.get("task_type", "design_advice")
    system = load_prompt(task_type)
    user_prompt = case["input"]
    response = ""
    llm_error = None

    gen_start = time.perf_counter()
    if dry_run:
        response = dry_response(case)
    else:
        try:
            response = llm.generate(user_prompt, system=system, temperature=0.2, max_tokens=2048)
        except LLMError as exc:
            llm_error = str(exc)
            response = ""
    gen_ms = round((time.perf_counter() - gen_start) * 1000, 3)

    final_text = response
    verification = None
    repair_logs = []
    if task_type in {"code_generation", "repair"} or "syntax" in case.get("check_type", []):
        current_code = extract_cpp_code(response)
        for idx in range(repair_rounds + 1):
            report = verify_code(current_code)
            verification = report.to_dict()
            repair_logs.append({
                "round": idx,
                "passed": report.passed,
                "errors": summarize_errors(report),
            })
            if report.passed or idx == repair_rounds:
                break
            repair_prompt = build_repair_prompt(user_prompt, current_code, report)
            if dry_run:
                fixed = dry_response({"task_type": "repair", "input": repair_prompt})
            else:
                try:
                    fixed = llm.generate(repair_prompt, system=load_prompt("repair"), temperature=0.2, max_tokens=2048)
                except LLMError as exc:
                    repair_logs[-1]["llm_error"] = str(exc)
                    break
            current_code = extract_cpp_code(fixed)
            final_text = fixed

    total_ms = round((time.perf_counter() - start) * 1000, 3)
    output_chars = len(response)
    approx_tokens = max(1, output_chars // 2)
    return {
        "id": case.get("id"),
        "task_type": task_type,
        "difficulty": case.get("difficulty"),
        "llm_error": llm_error,
        "generation_ms": gen_ms,
        "total_ms": total_ms,
        "output_chars": output_chars,
        "approx_output_tokens": approx_tokens,
        "approx_tokens_per_s": round(approx_tokens / max(gen_ms / 1000, 1e-6), 3),
        "verification_passed": verification.get("passed") if verification else None,
        "repair_rounds": repair_logs,
        "response": response,
        "final_text": final_text,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/benchmark/fpga_hls_tasks.jsonl")
    parser.add_argument("--output", default="outputs/benchmark_results.jsonl")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--repair-rounds", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cases = load_cases(PROJECT_ROOT / args.input, args.limit)
    llm = None if args.dry_run else LLM.from_yaml()
    out_path = PROJECT_ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = []
    with out_path.open("w", encoding="utf-8") as f:
        for case in cases:
            result = run_case(case, llm, args.dry_run, args.repair_rounds)
            results.append(result)
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            print(f"{case.get('id')}: total_ms={result['total_ms']} verification={result['verification_passed']}")

    summary = {
        "cases": len(results),
        "avg_total_ms": round(sum(r["total_ms"] for r in results) / max(len(results), 1), 3),
        "verification_pass_count": sum(1 for r in results if r["verification_passed"] is True),
        "llm_error_count": sum(1 for r in results if r["llm_error"]),
        "output": str(out_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
