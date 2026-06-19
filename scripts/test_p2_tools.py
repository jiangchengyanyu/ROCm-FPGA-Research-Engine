"""Quick end-to-end test of P2 tools."""
import asyncio
import sys
sys.path.insert(0, "d:/agent/fpga-knowledge-agent")

from src.agent.tools.code_compare import CodeCompareTool
from src.agent.tools.synthesis_diagnosis import SynthesisDiagnosisTool
from src.agent.tools.paper_compare import PaperCompareTool
from src.rag.query_rewriter import expand_query, QueryRewriter
from src.rag.retriever import Retriever


async def test_code_compare():
    print("=== Code Compare ===")
    tool = CodeCompareTool()
    result = await tool.execute(
        code_a="""
void matmul(float A[32][32], float B[32][32], float C[32][32]) {
    for (int i = 0; i < 32; i++)
        for (int j = 0; j < 32; j++)
            for (int k = 0; k < 32; k++)
                C[i][j] += A[i][k] * B[k][j];
}
""",
        code_b="""
void matmul(float A[32][32], float B[32][32], float C[32][32]) {
#pragma HLS ARRAY_PARTITION variable=A block factor=4 dim=2
#pragma HLS ARRAY_PARTITION variable=B block factor=4 dim=1
    for (int i = 0; i < 32; i++)
#pragma HLS PIPELINE II=1
        for (int j = 0; j < 32; j++) {
            float sum = 0;
            for (int k = 0; k < 32; k++)
#pragma HLS UNROLL factor=4
                sum += A[i][k] * B[k][j];
            C[i][j] = sum;
        }
}
"""
    )
    print(f"  Success: {result.success}")
    print(f"  Metadata: {result.metadata}")
    print(f"  Content: {len(result.content)} chars")
    assert "PIPELINE" in result.content
    assert "ARRAY_PARTITION" in result.content
    print("  PASS")


async def test_synthesis_diagnosis():
    print("=== Synthesis Diagnosis ===")
    tool = SynthesisDiagnosisTool()
    # Test with a known error pattern
    result = await tool.execute(query="ERROR:[HLS 200-...] II violation at loop L1, target II=1 but actual II=4")
    print(f"  Success: {result.success}")
    print(f"  Metadata: {result.metadata}")
    assert "II Violation" in result.content or "启动间隔" in result.content
    print("  PASS")


async def test_paper_compare():
    print("=== Paper Compare ===")
    tool = PaperCompareTool()
    result = await tool.execute(paper_a="Transformer FPGA acceleration quantization", paper_b="CNN FPGA pruning optimization")
    print(f"  Success: {result.success}")
    print(f"  Metadata: {result.metadata}")
    assert "论文对比" in result.content
    print("  PASS")


async def test_query_rewriter():
    print("=== Query Rewriter ===")
    # Test domain expansion
    q = "矩阵乘法加速"
    expanded = expand_query(q)
    print(f"  Input: {q}")
    print(f"  Expanded: {expanded}")
    assert len(expanded) > len(q)
    assert "GEMM" in expanded or "matrix" in expanded.lower()
    print("  PASS")


async def main():
    await test_code_compare()
    await test_synthesis_diagnosis()
    await test_paper_compare()
    await test_query_rewriter()
    print("\nAll P2 tests passed!")

asyncio.run(main())
