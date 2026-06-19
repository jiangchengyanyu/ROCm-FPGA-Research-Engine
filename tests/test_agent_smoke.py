from src.agent.orchestrator import AgentOrchestrator
from src.common.config import load_config


def test_agent_mock_flow(tmp_path):
    cfg = load_config("configs/benchmark.yaml", overrides={"paths": {"runs": str(tmp_path / "runs")}})
    result = AgentOrchestrator(cfg).run(
        "Generate a Vitis HLS vector add kernel with PIPELINE.",
        task_id="smoke_agent",
    )
    assert result.task_id == "smoke_agent"
    assert result.generated_code
    assert result.verifier_report is not None
    assert "Evidence Pack" in result.final_answer

