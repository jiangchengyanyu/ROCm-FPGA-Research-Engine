"""Synthesis error diagnosis tool — diagnose common HLS synthesis errors."""

import re

from src.agent.tools.base import BaseTool, ToolResult
from src.rag.retriever import Retriever

# ── Error pattern database ─────────────────────────────────────────

ERROR_PATTERNS: list[dict] = [
    {
        "pattern": r"II\s+violation|initiation\s+interval|II\s*=\s*\d+|"
                   r"无法.*启动间隔|cannot.*meet.*II|pipeline.*II",
        "title": "II Violation (启动间隔违规)",
        "causes": [
            "循环体内存在跨迭代的数据依赖 (loop-carried dependency)",
            "资源争用：多个操作竞争同一个硬件单元",
            "内存端口限制：数组分区不足导致端口冲突",
            "反馈路径过长导致组合逻辑延迟过大",
        ],
        "solutions": [
            "使用 `#pragma HLS ARRAY_PARTITION` 将数组完全分区以消除端口冲突",
            "对依赖链使用 `#pragma HLS DEPENDENCE` 标注假依赖",
            "增大 PIPELINE II 参数：`#pragma HLS PIPELINE II=<value>`",
            "使用 `#pragma HLS UNROLL` 展开内层循环以暴露更多并行性",
            "重构代码：将复杂循环拆分为多个简单循环",
        ],
    },
    {
        "pattern": r"resource\s+limit|resource.*exceed|LUT.*over|FF.*over|DSP.*over|"
                   r"BRAM.*over|URAM.*over|资源.*超|资源.*不足",
        "title": "Resource Over-utilization (资源超限)",
        "causes": [
            "循环过度展开 (UNROLL factor 过大)",
            "数组过度分区 (PARTITION complete 导致复制过多)",
            "数据类型过大（如 double 代替 float）",
            "函数被多次内联实例化",
        ],
        "solutions": [
            "降低 UNROLL factor 或使用 partial unroll",
            "使用 block 或 cyclic partition 代替 complete partition",
            "使用 `ap_fixed<W,I>` 代替 float/double 减少资源",
            "使用 `#pragma HLS ALLOCATION` 限制资源实例数",
            "使用 `#pragma HLS RESOURCE` 指定特定硬件实现",
            "考虑使用流水线复用代替空间展开",
        ],
    },
    {
        "pattern": r"timing|timing\s+violation|clock\s+period|critical\s+path|"
                   r"时序.*违|时序.*收敛|setup.*violation",
        "title": "Timing Violation (时序违规)",
        "causes": [
            "关键路径组合逻辑层级过深",
            "大位宽乘法器或除法器造成长延迟",
            "多级嵌套 if-else 或 switch 语句",
            "未注册的输出导致下一级路径过长",
        ],
        "solutions": [
            "使用 `#pragma HLS PIPELINE` 插入寄存器打破长路径",
            "使用 `#pragma HLS LATENCY` 允许多周期操作",
            "对乘法器使用 `#pragma HLS RESOURCE variable=mult core=mul`",
            "插入显式流水线寄存器",
            "降低目标时钟频率或增大时钟周期约束",
        ],
    },
    {
        "pattern": r"dataflow|deadlock|stall|通道.*满|FIFO.*满|"
                   r"DATAFLOW.*fail|数据流.*失败",
        "title": "Dataflow Deadlock/Stall (数据流死锁/停滞)",
        "causes": [
            "DATAFLOW 区域中生产者-消费者速率不匹配",
            "通道 (FIFO) 深度不足导致阻塞",
            "条件分支导致某个路径未消费所有数据",
            "多个消费者读取同一流数据",
        ],
        "solutions": [
            "使用 `#pragma HLS STREAM variable=<name> depth=<N>` 调整 FIFO 深度",
            "确保生产者和消费者的吞吐率匹配",
            "检查条件分支：所有路径必须消费/生产等量数据",
            "使用 ping-pong buffer 解耦生产者和消费者",
            "考虑使用 `#pragma HLS DATAFLOW disable_start_propagation`",
        ],
    },
    {
        "pattern": r"uninitialized|undefined|unknown|X|x-state|未初始化",
        "title": "Uninitialized Signals (未初始化信号)",
        "causes": [
            "变量声明时未赋初值",
            "条件分支中某些路径未赋值",
            "复位逻辑不完整",
        ],
        "solutions": [
            "所有变量声明时赋予初始值",
            "在条件分支开始前设置默认值",
            "确保复位信号覆盖所有寄存器和状态",
            "使用 `static` 变量时注意 C 仿真与综合的差异",
        ],
    },
    {
        "pattern": r"m_axi|s_axilite|interface.*mismatch|接口.*不匹配|"
                   r"INTERFACE.*error|port.*mismatch",
        "title": "Interface Mismatch (接口不匹配)",
        "causes": [
            "顶层函数参数类型与 INTERFACE pragma 不兼容",
            "AXI Master 接口缺少 offset 参数",
            "数组参数未指定 INTERFACE 类型导致默认 BRAM 接口",
            "多端口访问同一内存区域时缺少 m_axi bundle 区分",
        ],
        "solutions": [
            "检查顶层参数类型与 #pragma HLS INTERFACE 的对应关系",
            "AXI Master 接口需要 `offset=...` 参数指定地址偏移",
            "使用 `bundle=<name>` 将多个参数绑定到同一 AXI 接口",
            "确保数组参数指定为 `ap_memory`, `bram`, 或 `m_axi`",
        ],
    },
    {
        "pattern": r"loop|unroll|flatten|tripcount|循环.*边界|不可.*静态",
        "title": "Loop Optimization Issues (循环优化问题)",
        "causes": [
            "循环边界不是编译时常量",
            "嵌套循环的 UNROLL factor 与边界不匹配",
            "LOOP_FLATTEN 应用于不规则的嵌套循环",
            "循环内部包含不可综合的操作（如动态内存分配）",
        ],
        "solutions": [
            "使用 `#pragma HLS LOOP_TRIPCOUNT` 提供估计的迭代次数",
            "确保循环边界是可以静态确定的常量",
            "LOOP_FLATTEN 之前确保内层循环边界是外层循环参数的常数倍",
            "将不可综合操作移出循环体",
        ],
    },
    {
        "pattern": r"synthesis|C?S?ynthesis.*fail|综合.*失败|elaborat|"
                   r"ERROR.*synthesis|synthesis.*error",
        "title": "General Synthesis Failure (综合失败)",
        "causes": [
            "代码包含不可综合的 C/C++ 结构（如 printf, malloc, new）",
            "递归函数调用",
            "动态内存分配",
            "使用了不被 HLS 支持的标准库函数",
        ],
        "solutions": [
            "移除所有不可综合的代码：printf, cout, malloc, free, new, delete",
            "将递归改为迭代实现",
            "使用 `ap_uint<N>`, `ap_fixed<W,I>` 等可综合类型",
            "检查 HLS 支持的标准库列表：<hls_math.h>, <hls_stream.h>",
            "使用 `__SYNTHESIS__` 宏隔离仿真与综合代码",
        ],
    },
]


class SynthesisDiagnosisTool(BaseTool):
    name = "diagnose_synthesis_error"
    description = (
        "诊断HLS/FPGA综合错误并提供解决方案。当用户遇到综合错误、时序违规、"
        "资源超限、II violation、dataflow死锁等问题时使用。"
        "用户提供错误日志或描述错误现象，工具返回诊断结果和修复建议。"
        "覆盖：II violation、资源超限、时序违规、接口不匹配、循环优化问题等。"
    )

    def __init__(self, retriever: Retriever | None = None) -> None:
        self._retriever = retriever

    @property
    def retriever(self) -> Retriever:
        if self._retriever is None:
            self._retriever = Retriever(collection_name="fpga_docs", top_k=3)
        return self._retriever

    async def execute(self, query: str = "", **kwargs) -> ToolResult:
        if not query.strip():
            return ToolResult(
                success=False, content="",
                error="diagnose_synthesis_error requires an error message or description.",
            )

        # 1. Match against error patterns
        matches = self._match_errors(query)

        # 2. Search docs for related solutions
        doc_hints = await self._search_docs(query)

        # 3. Build diagnosis report
        report = self._build_report(query, matches, doc_hints)

        return ToolResult(
            success=True,
            content=report,
            metadata={
                "matched_patterns": len(matches),
                "doc_hints": len(doc_hints.split("\n")) if doc_hints else 0,
            },
        )

    @staticmethod
    def _match_errors(query: str) -> list[dict]:
        """Match error log/description against known patterns."""
        matches = []
        for ep in ERROR_PATTERNS:
            if re.search(ep["pattern"], query, re.IGNORECASE):
                matches.append(ep)
        return matches

    async def _search_docs(self, query: str) -> str:
        """Search docs for relevant error solutions."""
        try:
            results = self.retriever.search(query, top_k=2, use_rerank=True)
        except Exception:
            return ""

        if not results:
            return ""

        lines = []
        for r in results:
            src = r.metadata.get("source_file", "?")
            lines.append(f"参考文档 ({src}):")
            lines.append(r.text[:300])
            lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _build_report(query: str, matches: list[dict], doc_hints: str) -> str:
        """Build a comprehensive diagnosis report."""
        lines = ["## 综合错误诊断报告\n"]

        if not matches:
            lines.append(
                "### 自动诊断\n"
                "未能匹配到已知的错误模式。请提供更详细的错误日志，包括：\n"
                "- Vivado/Vitis HLS 的错误代码 (如 `ERROR:[HLS 200-...]`)\n"
                "- 完整的控制台输出\n"
                "- 相关的 HLS 代码片段\n"
            )
            if doc_hints:
                lines.append(f"\n### 相关文档参考\n{doc_hints}")
            return "\n".join(lines)

        for i, m in enumerate(matches, 1):
            lines.append(f"### 诊断 {i}: {m['title']}\n")
            lines.append("**可能原因:**")
            for cause in m["causes"]:
                lines.append(f"  - {cause}")
            lines.append("")
            lines.append("**解决方案:**")
            for sol in m["solutions"]:
                lines.append(f"  - {sol}")
            lines.append("")

        if doc_hints:
            lines.append(f"### 相关文档\n{doc_hints}")

        lines.append(
            "### 下一步\n"
            "1. 按顺序尝试上述解决方案，每次修改后重新综合\n"
            "2. 如果问题持续，请提供完整的综合报告 (.rpt) 以进行更深入分析\n"
            "3. 检查是否使用了最新版本的 Vitis HLS 工具链"
        )

        return "\n".join(lines)
