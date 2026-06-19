"""Integration test: agent with P2 tools."""
import asyncio
import sys
sys.path.insert(0, "d:/agent/fpga-knowledge-agent")
from src.agent.agent import Agent


async def main():
    agent = Agent()
    print("=== Agent with synthesis diagnosis ===")
    result = await agent.run("综合时出现II violation错误怎么办？pipeline target II=1 but actual II=3")
    print(f"Result len: {len(result)}")
    print(result[:500])
    print()

    agent.new_session()
    print("=== Agent with code comparison ===")
    result = await agent.run(
        "帮我比较这两段代码哪个更好。"
        "Code A: for(i=0;i<N;i++) for(j=0;j<M;j++) C[i][j]=A[i][j]*B[i][j]; "
        "Code B: 加了 #pragma HLS PIPELINE 和 #pragma HLS ARRAY_PARTITION 的版本"
    )
    print(f"Result len: {len(result)}")
    print(result[:500])
    print()

    agent.new_session()
    print("=== Agent with intent routing ===")
    result = await agent.run("FPGA加速方面pipeline和dataflow的区别是什么")
    print(f"Result len: {len(result)}")
    print(result[:500])

asyncio.run(main())
