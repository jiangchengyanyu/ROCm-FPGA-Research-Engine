"""Test code explainer tool."""
import asyncio, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agent.tools.code_explainer import CodeExplainerTool


async def test():
    tool = CodeExplainerTool()
    code = '''
void gemm(int A[16][16], int B[16][16], int C[16][16]) {
#pragma HLS ARRAY_PARTITION variable=A complete dim=2
#pragma HLS ARRAY_PARTITION variable=B complete dim=1
#pragma HLS PIPELINE II=1
    for (int i = 0; i < 16; i++) {
        for (int j = 0; j < 16; j++) {
            int sum = 0;
            for (int k = 0; k < 16; k++) {
                sum += A[i][k] * B[k][j];
            }
            C[i][j] = sum;
        }
    }
}
'''
    result = await tool.execute(query=code)
    print(f"success={result.success}")
    print(f"pragmas={result.metadata.get('pragmas', [])}")
    print(f"language={result.metadata.get('language', '')}")
    print(f"content length={len(result.content)}")
    print("--- content ---")
    print(result.content[:800])

asyncio.run(test())
