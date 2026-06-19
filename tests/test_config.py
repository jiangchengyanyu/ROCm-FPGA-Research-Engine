from src.common.config import load_config


def test_load_benchmark_config():
    cfg = load_config("configs/benchmark.yaml")
    assert cfg["model"]["backend"] == "mock"
    assert cfg["paths"]["runs"] == "runs"

