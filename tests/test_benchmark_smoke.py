from pathlib import Path

from src.benchmark.run_end2end import run_benchmark
from src.common.config import load_config


def test_benchmark_smoke(tmp_path):
    cfg = load_config("configs/benchmark.yaml", overrides={"paths": {"runs": str(tmp_path / "runs")}})
    output = tmp_path / "sample_results.csv"
    rows = run_benchmark(cfg, "data/benchmark/sample_tasks.jsonl", output)
    assert len(rows) == 2
    assert output.exists()
    assert Path(rows[0]["run_dir"]).exists()
