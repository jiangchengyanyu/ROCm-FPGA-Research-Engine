"""Intent router — fast keyword-based tool routing before LLM reasoning.

Saves LLM calls for obvious queries by pattern-matching against
keyword rules, allowing the agent to skip the Thought/Action loop.
"""

import re
from dataclasses import dataclass, field


@dataclass
class IntentResult:
    tool: str
    confidence: float  # 0.0–1.0
    reason: str = ""
    evidence: list[str] = field(default_factory=list)


# ── Routing rules ──────────────────────────────────────────────────

# Each rule: (pattern, tool, confidence, reason)
# Patterns are OR'd regex fragments matched case-insensitively.
# Rules are checked in order; first match with confidence >= threshold wins.

RULES: list[tuple[str, str, float, str]] = [
    # ── Code Synthesis (strongest signals first) ──
    (
        r"写.*(代码|HLS|Verilog|VHDL)|"
        r"生成.*(代码|HLS|Verilog|实现|kernel|module)|"
        r"(帮我|给我|请).*(写|生成|实现|设计).*(代码|HLS|kernel|module|IP核)|"
        r"实现.*(矩阵|卷积|FFT|FIR|排序|流水线|数据流)",
        "synthesize_code", 0.92,
        "代码生成请求",
    ),
    # ── Code Comparison ──
    (
        r"(这两?[段个]|下面|上面|以下).*(代码|HLS|verilog|实现).*(什么|哪).*(区别|不同|差异|对比|比较)|"
        r"(对比|比较|diff).*(代码|HLS|verilog|snippet)|"
        r"(哪个|哪种).*(实现|写法|代码).*(更好|更优|更快|更省)",
        "compare_code", 0.87,
        "代码对比请求",
    ),
    # ── Synthesis Error Diagnosis ──
    (
        r"(综合|synthesis|编译|compile).*(报错|错误|error|失败|fail|violation|violated)|"
        r"(II|initiation|interval|timing|resource|dataflow).*(violation|error|fail|issue|问题|错误|超|违规)|"
        r"(ERROR|WARNING).*(\[HLS|\[Synth|\[Vivado|\[Vitis)|"
        r"(资源|时序|接口).*(超|违规|不匹配|错误|问题)",
        "diagnose_synthesis_error", 0.88,
        "综合错误诊断请求",
    ),
    # ── Paper Comparison ──
    (
        r"(这两?篇|哪篇|什么).*(论文|paper|文献|工作).*(什么|哪).*(区别|不同|差异|对比|比较)|"
        r"(对比|比较|vs).*(论文|paper|文献|方法|approach)|"
        r"(论文|paper|文献).*(对比|比较|vs|difference)",
        "compare_papers", 0.84,
        "论文对比请求",
    ),
    # ── Knowledge Graph ──
    (
        r"知识图谱|研究脉络|研究现状|技术图谱|关系图|"
        r"(梳理|展示|画出|可视化).*(关系|脉络|结构|图谱|演进|进展)",
        "explore_knowledge_graph", 0.90,
        "知识图谱/研究脉络请求",
    ),
    # ── Code Explanation ──
    (
        r"(解释|分析|讲解|说明|注释).*(这段|下面|以下|这个|代码|HLS|pragma|#pragma)|"
        r"(这段|这个|下面).*代码.*(什么意思|什么作用|做什么|干嘛|怎么理解)",
        "explain_code", 0.88,
        "代码解释请求",
    ),
    # ── Design Advice ──
    (
        r"(设计|规划|方案|架构).*(加速器|FPGA|系统|集群|整体|顶层|SoC|"
        r"低(延迟|功耗|时延)|高(吞吐|性能|带宽|并行))|"
        r"(如何|怎么)(设计|搭建|构建|实现).*(加速器|系统|平台|集群)",
        "generate_design_advice", 0.85,
        "设计方案请求",
    ),
    # ── Code Search ──
    (
        r"(有?没有|给个|找个|搜.*下|参考).*(例子|示例|example|代码|参考|实现|sample)|"
        r"(看看|查.*下|搜.*下).*(代码|官方.*例|Xilinx.*例|Vitis.*例)|"
        r"show.*(example|code|sample)",
        "analyze_code", 0.82,
        "代码示例搜索请求",
    ),
    # ── Paper Search ──
    (
        r"(论文|paper|文献|研究|学术|state.of.the.art|SOTA|相关.?工作|"
        r"有人.?做|最新.*进展|前沿|综述|survey|benchmark)|"
        r"(什么|哪些|有什么).*(论文|文献|研究|方法|工作)",
        "search_papers", 0.80,
        "学术论文搜索请求",
    ),
    # ── Documentation Q&A ──
    (
        r"(pragma|#pragma|HLS\s+(pipeline|dataflow|unroll|partition|"
        r"stream|inline|array|loop|function|interface|resource|"
        r"latency|throughput|clock|reset|ap_))|"
        r"(pipeline|dataflow|unroll|inline|array.partition)\S*.*\S+.*(区别|不同|差异|vs|比较|是什么|什么意思|怎么用|如何)|"
        r"(手册|文档|manual|ug\d+|user.guide|reference|怎么.*设置|怎么.*配置|"
        r"选项|参数|选项.*意思)",
        "ask_documentation", 0.78,
        "文档/ pragma查询请求",
    ),
]


TOOL_ALIASES = {
    "search_papers": "paper",
    "analyze_code": "code",
    "ask_documentation": "doc",
    "generate_design_advice": "design",
    "synthesize_code": "code",
    "explain_code": "code",
    "compare_code": "code",
    "diagnose_synthesis_error": "doc",
    "compare_papers": "paper",
    "explore_knowledge_graph": "paper",
}

INTENT_TOOL_CHAIN = {
    "paper_search": ["search_papers"],
    "doc_qa": ["ask_documentation"],
    "code_analysis": ["analyze_code"],
    "code_generation": ["synthesize_code"],
    "design_advice": ["generate_design_advice"],
    "synthesis_diagnosis": ["diagnose_synthesis_error"],
    "report_generation": ["generate_design_advice", "synthesize_code"],
    "benchmark_query": [],
    "knowledge_update": [],
    "multi_tool_research": [
        "search_papers",
        "ask_documentation",
        "generate_design_advice",
        "synthesize_code",
    ],
}

TOOL_TO_INTENT = {
    "search_papers": "paper_search",
    "ask_documentation": "doc_qa",
    "analyze_code": "code_analysis",
    "synthesize_code": "code_generation",
    "generate_design_advice": "design_advice",
    "diagnose_synthesis_error": "synthesis_diagnosis",
    "compare_papers": "paper_search",
    "compare_code": "code_analysis",
    "explore_knowledge_graph": "paper_search",
    "explain_code": "code_analysis",
}

DOMAIN_BOOSTS: list[tuple[str, str, float, str]] = [
    (r"最新|recent|202[4-9]|近(两|三|几)年|前沿|SOTA|state.of.the.art", "search_papers", 0.08, "需要最新研究证据"),
    (r"完整方案|技术路线|架构|端到端|系统设计|落地", "generate_design_advice", 0.07, "需要系统方案"),
    (r"代码|实现|kernel|module|pragma|#pragma|Verilog|HLS", "analyze_code", 0.05, "涉及代码/实现"),
    (r"手册|文档|UG\d+|Vitis|Vivado|参数|配置|怎么用", "ask_documentation", 0.06, "涉及官方文档"),
    (r"报错|错误|warning|error|violation|II\s*=", "diagnose_synthesis_error", 0.08, "涉及综合诊断"),
    (r"比较|对比|区别|差异|vs", "compare_code", 0.04, "涉及对比判断"),
]

INTENT_RULES: list[tuple[str, str, float, str]] = [
    (
        r"(设计|方案|架构|加速器).*(论文|文献|依据).*(代码|HLS|实现)|"
        r"(论文|文献).*(代码|HLS).*(设计|方案)|"
        r"(Self-Attention|attention|ViT|BERT|Transformer).*(方案|设计).*(代码|资源|延迟|估计)",
        "multi_tool_research", 0.94,
        "复杂研究任务，需要论文、文档、方案与代码多工具协同",
    ),
    (r"benchmark|评测|性能测试|延迟统计|P90|P95|吞吐", "benchmark_query", 0.90, "性能/benchmark 查询"),
    (r"更新知识库|更新论文|最新论文入库|Update KB|自动更新", "knowledge_update", 0.90, "知识库更新请求"),
    (r"生成报告|完整报告|导出报告|技术分析报告", "report_generation", 0.88, "报告生成请求"),
]


def route(query: str, threshold: float = 0.70) -> IntentResult | None:
    """Return the best tool suggestion using score-ranked rules."""
    suggestions = suggest_tools(query, top_n=1)
    if suggestions and suggestions[0].confidence >= threshold:
        return suggestions[0]
    return None


def _boost(query: str, tool: str) -> float:
    """Small boost for short, unambiguous queries."""
    if len(query) <= 20:
        return 0.03
    if len(query) <= 40:
        return 0.01
    return 0.0


def suggest_tools(query: str, top_n: int = 2) -> list[IntentResult]:
    """Return multiple tool suggestions sorted by confidence.

    The router intentionally returns candidates instead of a hard command.
    The Agent still reasons with the LLM, but the UI and prompt can show why
    a tool was suggested. This makes routing errors debuggable during demos.
    """
    q = query.strip().lower()
    scored: dict[str, IntentResult] = {}

    for pattern, intent, confidence, reason in INTENT_RULES:
        matches = [m.group(0)[:32] for m in re.finditer(pattern, q, re.IGNORECASE)]
        if matches:
            tool = intent
            scored[tool] = IntentResult(
                tool=tool,
                confidence=min(confidence + _boost(q, tool), 0.98),
                reason=reason,
                evidence=matches[:3],
            )

    for pattern, tool, confidence, reason in RULES:
        matches = [m.group(0)[:32] for m in re.finditer(pattern, q, re.IGNORECASE)]
        if not matches:
            continue
        boosted = confidence + _boost(q, tool)
        current = scored.get(tool)
        evidence = matches[:3]
        if current is None or boosted > current.confidence:
            scored[tool] = IntentResult(
                tool=tool,
                confidence=min(boosted, 0.98),
                reason=reason,
                evidence=evidence,
            )
        else:
            current.evidence.extend(evidence)

    for pattern, tool, boost, reason in DOMAIN_BOOSTS:
        matches = [m.group(0)[:32] for m in re.finditer(pattern, q, re.IGNORECASE)]
        if not matches:
            continue
        current = scored.get(tool)
        if current is None:
            scored[tool] = IntentResult(
                tool=tool,
                confidence=min(0.62 + boost + _boost(q, tool), 0.92),
                reason=reason,
                evidence=matches[:3],
            )
        else:
            current.confidence = min(current.confidence + boost, 0.98)
            current.evidence.extend(matches[:3])
            if reason not in current.reason:
                current.reason = f"{current.reason}; {reason}"

    results = list(scored.values())
    results.sort(key=lambda r: r.confidence, reverse=True)
    return results[:top_n]


def intent_candidates(query: str, top_n: int = 3) -> list[dict]:
    """Return normalized intent candidates for UI/reporting."""
    candidates = []
    for item in suggest_tools(query, top_n=top_n):
        intent = item.tool if item.tool in INTENT_TOOL_CHAIN else TOOL_TO_INTENT.get(item.tool, item.tool)
        candidates.append({
            "intent": intent,
            "tool": item.tool,
            "confidence": round(item.confidence, 3),
            "reason": item.reason,
            "evidence": list(dict.fromkeys(item.evidence)),
            "tool_chain": INTENT_TOOL_CHAIN.get(intent, [item.tool]),
        })
    return candidates


def recommended_tool_chain(query: str) -> list[str]:
    candidates = intent_candidates(query, top_n=1)
    if not candidates:
        return []
    return candidates[0].get("tool_chain", [])


def canonical_tool(tool: str) -> str:
    """Map concrete tool names to evaluation categories."""
    return TOOL_ALIASES.get(tool, tool)


def explain_route(query: str, top_n: int = 3) -> str:
    """Human-readable route explanation for the UI/report."""
    suggestions = suggest_tools(query, top_n=top_n)
    if not suggestions:
        return "Intent router: no high-confidence route; falling back to LLM reasoning."
    parts = ["Intent router candidates:"]
    for item in suggestions:
        ev = ", ".join(dict.fromkeys(item.evidence)) if item.evidence else "-"
        parts.append(f"- {item.tool} ({item.confidence:.2f}): {item.reason}; evidence: {ev}")
    return "\n".join(parts)
