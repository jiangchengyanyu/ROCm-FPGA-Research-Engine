"""Run a local verification/repair prompt loop around generated HLS code.

This script can run without an LLM server by using --dry-run. On ROCm, point
config/settings.yaml to the Qwen2.5-14B-Instruct OpenAI-compatible endpoint.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.tools.hls_lint import extract_cpp_code
from src.agent.verifier import build_repair_prompt, summarize_errors, verify_code, write_verification_log
from src.models.llm import LLM, LLMError


def _dry_fix(code: str) -> str:
    fixed = code
    if "hls::stream" in fixed and "hls_stream.h" not in fixed:
        fixed = '#include <hls_stream.h>\n' + fixed
    if ("ap_uint" in fixed or "ap_int" in fixed) and "ap_int.h" not in fixed:
        fixed = '#include <ap_int.h>\n' + fixed
    fixed = fixed.replace("{ #pragma HLS PIPELINE", "{\n#pragma HLS PIPELINE")
    fixed = fixed.replace("; }", ";\n}")
    return "```cpp\n" + fixed + "\n```"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, help="Original user task")
    parser.add_argument("--code-file", required=True, help="Generated code or model output file")
    parser.add_argument("--output", default="outputs/repair_log.json")
    parser.add_argument("--max-rounds", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    text = Path(args.code_file).read_text(encoding="utf-8")
    current = extract_cpp_code(text)
    rounds = []

    llm = None if args.dry_run else LLM.from_yaml()
    for idx in range(args.max_rounds + 1):
        report = verify_code(current)
        errors = summarize_errors(report)
        rounds.append({
            "round": idx,
            "passed": report.passed,
            "errors": errors,
            "report": report.to_dict(),
        })
        if report.passed or idx == args.max_rounds:
            break

        repair_prompt = build_repair_prompt(args.task, current, report)
        if args.dry_run:
            repaired = _dry_fix(current)
        else:
            try:
                repaired = llm.generate(repair_prompt, max_tokens=2048, temperature=0.2)
            except LLMError as exc:
                rounds[-1]["llm_error"] = str(exc)
                break
        current = extract_cpp_code(repaired)

    payload = {
        "task": args.task,
        "final_passed": rounds[-1]["passed"] if rounds else False,
        "rounds": rounds,
        "final_code": current,
    }
    write_verification_log(args.output, payload)
    print(json.dumps({"output": args.output, "final_passed": payload["final_passed"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
