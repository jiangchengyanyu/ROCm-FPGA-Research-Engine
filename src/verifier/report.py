"""Verifier report serialization helpers."""

from __future__ import annotations

from pathlib import Path

from src.common.io import write_json
from src.verifier.base import VerifierReport


def save_verifier_report(path: str | Path, report: VerifierReport) -> None:
    write_json(path, report.to_dict())
