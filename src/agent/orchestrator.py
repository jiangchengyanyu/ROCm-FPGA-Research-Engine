"""End-to-end agent orchestration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Any

from src.agent.generator import Generator
from src.agent.planner import Planner
from src.agent.repairer import Repairer
from src.agent.reporter import Reporter
from src.agent.tools.hls_lint import extract_cpp_code
from src.common.hashing import sha1_text
from src.common.io import ensure_dir, write_json, write_text
from src.llm.factory import build_llm_client
from src.retrieval.hybrid_retriever import build_evidence_retriever
from src.verifier.hls_rule_checker import HLSRuleChecker


@dataclass
class AgentRunResult:
    task_id: str
    task_type: str
    final_answer: str
    generated_code: str | None
    evidence_pack: dict[str, Any]
    verifier_report: dict[str, Any] | None
    repair_history: list[dict[str, Any]]
    metrics: dict[str, Any]
    run_dir: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AgentOrchestrator:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        model_cfg = config.get("model", {})
        verifier_cfg = config.get("verifier", {})
        self.planner = Planner()
        self.retriever = build_evidence_retriever(config)
        llm = build_llm_client(config)
        self.generator = Generator(
            llm,
            temperature=float(model_cfg.get("temperature", 0.0)),
            max_tokens=int(model_cfg.get("max_tokens", 2048)),
        )
        self.repairer = Repairer(
            llm,
            temperature=float(model_cfg.get("temperature", 0.0)),
            max_tokens=int(model_cfg.get("max_tokens", 2048)),
        )
        self.verifier = HLSRuleChecker(enable_compile=bool(verifier_cfg.get("enable_compile_check", False)))
        self.reporter = Reporter()

    def run(self, user_input: str, task_id: str | None = None) -> AgentRunResult:
        start = time.perf_counter()
        task_id = task_id or f"task_{sha1_text(user_input)}"
        run_dir = self._make_run_dir(task_id)
        write_json(run_dir / "input.json", {"task_id": task_id, "user_input": user_input})

        t0 = time.perf_counter()
        task_type = self.planner.plan(user_input)
        planning_latency = time.perf_counter() - t0

        t0 = time.perf_counter()
        evidence_pack = self.retriever.retrieve(user_input, task_type)
        retrieval_latency = time.perf_counter() - t0
        write_json(run_dir / "evidence_pack.json", evidence_pack.to_dict())

        t0 = time.perf_counter()
        generation = self.generator.generate(user_input, evidence_pack)
        generation_latency = time.perf_counter() - t0
        answer = generation.text
        write_text(run_dir / "model_output.md", answer)

        generated_code = extract_cpp_code(answer)
        write_text(run_dir / "generated_code.cpp", generated_code)

        verifier_report = self.verifier.verify(generated_code)
        write_json(run_dir / "initial_verifier_report.json", verifier_report.to_dict())
        repair_history: list[dict[str, Any]] = []
        max_rounds = int(self.config.get("verifier", {}).get("max_repair_rounds", 1))
        current_answer = answer
        current_code = generated_code
        current_report = verifier_report

        for round_idx in range(1, max_rounds + 1):
            if current_report.passed:
                break
            repair_hint = current_report.repair_hint or "Please fix HLS syntax and pragma issues."
            repaired = self.repairer.repair(user_input, current_code, repair_hint)
            current_answer = repaired.text
            current_code = extract_cpp_code(current_answer)
            current_report = self.verifier.verify(current_code)
            repair_record = {
                "round": round_idx,
                "passed": current_report.passed,
                "latency_s": repaired.latency_s,
                "output_tokens": repaired.output_tokens,
                "backend": repaired.backend,
                "repair_hint": repair_hint,
                "error_count": len(current_report.errors),
                "warning_count": len(current_report.warnings),
            }
            repair_history.append(repair_record)
            write_text(run_dir / f"repair_round_{round_idx}.md", current_answer)
            write_json(run_dir / f"repair_round_{round_idx}_verifier_report.json", current_report.to_dict())

        final_answer = self.reporter.build(current_answer, evidence_pack, current_report, repair_history)
        write_text(run_dir / "final_output.md", final_answer)
        write_text(run_dir / "generated_code.cpp", current_code)
        write_json(run_dir / "verifier_report.json", current_report.to_dict())
        write_json(run_dir / "repair_history.json", repair_history)

        metrics = {
            "planning_latency_s": planning_latency,
            "retrieval_latency_s": retrieval_latency,
            "generation_latency_s": generation_latency,
            "latency_s": time.perf_counter() - start,
            "input_tokens": generation.input_tokens,
            "output_tokens": generation.output_tokens,
            "tokens_per_second": generation.tokens_per_second,
            "backend": generation.backend,
            "repair_rounds": len(repair_history),
            **evidence_pack.counts(),
        }
        write_json(run_dir / "metrics.json", metrics)
        write_json(run_dir / "run_manifest.json", {
            "schema": "rocm_fpga_agent_run_v1",
            "task_id": task_id,
            "task_type": task_type,
            "passed": current_report.passed,
            "backend": generation.backend,
            "repair_rounds": len(repair_history),
            "artifact_files": [
                "input.json",
                "evidence_pack.json",
                "model_output.md",
                "generated_code.cpp",
                "initial_verifier_report.json",
                "verifier_report.json",
                "repair_history.json",
                "final_output.md",
                "metrics.json",
            ],
        })

        return AgentRunResult(
            task_id=task_id,
            task_type=task_type,
            final_answer=final_answer,
            generated_code=current_code,
            evidence_pack=evidence_pack.to_dict(),
            verifier_report=current_report.to_dict(),
            repair_history=repair_history,
            metrics=metrics,
            run_dir=str(run_dir),
        )

    def _make_run_dir(self, task_id: str) -> Path:
        runs_root = Path(self.config.get("paths", {}).get("runs", "runs"))
        ensure_dir(runs_root)
        return ensure_dir(runs_root / task_id)
