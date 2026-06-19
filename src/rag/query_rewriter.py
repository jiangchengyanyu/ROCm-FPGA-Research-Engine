"""Query rewriter — expand user queries for better retrieval recall.

Transforms short/ambiguous queries into keyword-rich search queries
using FPGA domain terminology mapping + optional LLM rewriting.
"""

import re

# ── Domain keyword expansion ───────────────────────────────────────

# Map common user terms to FPGA-domain search terms
DOMAIN_EXPANSIONS: dict[str, list[str]] = {
    # Operations → FPGA implementations
    "矩阵乘": ["矩阵乘法", "matrix multiply", "GEMM", "systolic array", "脉动阵列"],
    "矩阵乘法": ["matrix multiply", "GEMM", "systolic array", "脉动阵列", "block matrix"],
    "卷积": ["convolution", "CONV", "sliding window", "im2col", "滑窗"],
    "FFT": ["快速傅里叶变换", "Fast Fourier Transform", "FFT", "蝶形运算"],
    "FIR": ["有限脉冲响应", "FIR filter", "乘累加", "MAC"],
    "排序": ["sorting", "bitonic sort", "双调排序", "merge sort", "归并排序"],
    "量化": ["quantization", "INT8", "INT4", "mixed precision", "混合精度"],
    "稀疏": ["sparse", "pruning", "剪枝", "sparsity", "稀疏矩阵"],
    "池化": ["pooling", "max pooling", "average pooling", "下采样"],

    # Architectures
    "Transformer": ["Transformer", "attention", "self-attention", "多头注意力", "MHA", "FFN"],
    "BERT": ["BERT", "Transformer", "encoder", "attention"],
    "CNN": ["CNN", "卷积神经网络", "convolutional", "LeNet", "ResNet", "VGG"],
    "RNN": ["RNN", "LSTM", "GRU", "recurrent"],
    "MLP": ["MLP", "多层感知机", "fully connected", "全连接"],

    # Optimizations
    "加速": ["加速", "acceleration", "speedup", "optimization", "优化", "高性能"],
    "低延迟": ["低延迟", "low latency", "real-time", "实时", "pipeline"],
    "低功耗": ["低功耗", "low power", "energy efficient", "能效"],
    "高吞吐": ["高吞吐", "high throughput", "bandwidth", "带宽"],
    "流水线": ["pipeline", "pipelining", "流水线", "dataflow", "task-level"],
    "并行": ["parallel", "并行", "unroll", "array partition", "dataflow"],

    # FPGA-specific
    "AXI": ["AXI4", "AXI4-Stream", "AXI4-Lite", "AXI Master", "AXI Slave", "DMA"],
    "HBM": ["HBM", "High Bandwidth Memory", "高带宽内存"],
    "DDR": ["DDR", "DDR4", "off-chip memory", "external memory", "片外存储"],
    "HLS": ["HLS", "High Level Synthesis", "Vitis HLS", "Vivado HLS"],
    "Verilog": ["Verilog", "SystemVerilog", "RTL", "register transfer level"],
    "OpenCL": ["OpenCL", "SYCL", "oneAPI", "heterogeneous computing"],
}


def expand_query(query: str, max_terms: int = 8) -> str:
    """Expand a query with domain-specific keywords for better retrieval.

    Preserves the original query and appends relevant FPGA terms.
    """
    terms: list[str] = [query]
    seen: set[str] = set()

    for key, expansions in DOMAIN_EXPANSIONS.items():
        if key.lower() in query.lower():
            for exp in expansions:
                if exp.lower() not in seen and exp.lower() != key.lower():
                    seen.add(exp.lower())
                    terms.append(exp)

    # Deduplicate while preserving order
    result = query
    added = 0
    for t in terms[1:]:
        if added >= max_terms:
            break
        if t.lower() not in query.lower():
            result += " " + t
            added += 1

    return result


# ── LLM-based rewriting ────────────────────────────────────────────

REWRITE_PROMPT = """你是一个FPGA领域的搜索查询优化器。将用户的自然语言问题改写成更适合检索的关键词查询。

规则：
- 提取核心概念和技术术语
- 添加相关的同义词和缩写
- 保持中英文混合（FPGA领域术语常用英文）
- 输出不超过50个字
- 直接输出改写后的查询，不要解释

原始问题：{query}
改写查询："""


class QueryRewriter:
    """Optional LLM-based query rewriting for complex queries."""

    def __init__(self, llm=None) -> None:
        self._llm = llm

    @property
    def llm(self):
        if self._llm is None:
            from src.models.llm import LLM
            self._llm = LLM.from_yaml()
        return self._llm

    async def rewrite(self, query: str) -> str:
        """Rewrite a query using the LLM for better retrieval."""
        # Skip rewriting for already keyword-rich queries
        if len(query) > 80 or _is_keyword_rich(query):
            return expand_query(query)

        try:
            prompt = REWRITE_PROMPT.format(query=query)
            result = self.llm.chat(
                [{"role": "user", "content": prompt}],
                temperature=0.1, max_tokens=80,
            )
            rewritten = result.strip().strip('"').strip("'")
            # Combine: expanded original + LLM rewrite
            base = expand_query(query, max_terms=5)
            return f"{base} {rewritten}"
        except Exception:
            return expand_query(query)


def _is_keyword_rich(query: str) -> bool:
    """Check if the query already contains enough technical keywords."""
    tech_terms = [
        "FPGA", "HLS", "Verilog", "VHDL", "AXI", "pipeline", "dataflow",
        "unroll", "partition", "DDR", "HBM", "BRAM", "LUT", "DSP",
        "matrix", "convolution", "FFT", "FIR", "quantization", "pruning",
        "attention", "Transformer", "BERT", "CNN", "RNN",
    ]
    count = sum(1 for t in tech_terms if t.lower() in query.lower())
    return count >= 3
