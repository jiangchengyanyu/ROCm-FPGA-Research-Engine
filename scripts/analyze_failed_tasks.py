"""Generate failed-task analysis from a benchmark CSV."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.benchmark.failure_analysis import analyze_failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze failed ROCm-FPGA benchmark tasks.")
    parser.add_argument("--input", default="benchmark/results/e2e_results.csv")
    parser.add_argument("--output-dir", default="benchmark/results")
    args = parser.parse_args()

    summary = analyze_failures(args.input, args.output_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
