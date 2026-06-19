from src.agent.intent_router import route

queries = [
    ("写一个流水线化的矩阵乘法HLS代码", "synthesize_code"),
    ("展示FPGA加速Transformer的研究脉络", "explore_knowledge_graph"),
    ("这段代码的pipeline pragma是什么意思", "explain_code"),
    ("设计一个低延迟的BERT推理加速器", "generate_design_advice"),
    ("有没有矩阵乘法的示例代码", "analyze_code"),
    ("FPGA加速CNN的最新论文有哪些", "search_papers"),
    ("pipeline和dataflow的区别是什么", "ask_documentation"),
    ("这两段HLS代码有什么区别", "compare_code"),
    ("综合报错了：II violation at loop L1", "diagnose_synthesis_error"),
    ("这两篇论文有什么不同，对比一下", "compare_papers"),
]

print("Intent Router Tests:")
print("=" * 70)
ok = 0
for q, expected in queries:
    r = route(q)
    if r:
        status = "OK" if r.tool == expected else f"MISMATCH (got {r.tool})"
        print(f"[{r.confidence:.2f}] {r.tool:30s} {status:20s} <- {q[:50]}")
        if r.tool == expected:
            ok += 1
    else:
        print(f"[----] {'no match':30s} {'MISS':20s} <- {q[:50]}")

print(f"\nAccuracy: {ok}/{len(queries)}")
