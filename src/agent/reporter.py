"""Final answer assembly."""

from __future__ import annotations

from src.retrieval.evidence_pack import EvidencePack
from src.verifier.base import VerifierReport


class Reporter:
    def build(
        self,
        answer: str,
        evidence_pack: EvidencePack,
        verifier_report: VerifierReport | None,
        repair_history: list[dict],
    ) -> str:
        lines = [answer.strip(), "", "## Evidence Pack 摘要"]
        counts = evidence_pack.counts()
        lines.extend(f"- {key}: {value}" for key, value in counts.items())
        if verifier_report:
            lines.append("")
            lines.append("## Verifier 结果")
            lines.append(f"- passed: {verifier_report.passed}")
            lines.append(f"- errors: {len(verifier_report.errors)}")
            lines.append(f"- warnings: {len(verifier_report.warnings)}")
        if repair_history:
            lines.append("")
            lines.append("## Repair History")
            for item in repair_history:
                lines.append(f"- round {item.get('round')}: passed={item.get('passed')}")
        return "\n".join(lines)

