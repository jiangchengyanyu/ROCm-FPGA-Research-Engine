"""Prompt builders for the ROCm-FPGA agent."""

from __future__ import annotations

from src.retrieval.evidence_pack import EvidencePack


SYSTEM_PROMPT = """你是 ROCm-FPGA Research Engine，面向 FPGA/HLS 科研和工程验证任务。
回答必须基于 Evidence Pack，生成 HLS/C++ 时要输出完整代码块，并说明需要验证的工程点。"""


def build_generation_messages(user_input: str, evidence_pack: EvidencePack) -> list[dict[str, str]]:
    context = evidence_pack.as_prompt_context()
    user = f"""任务类型：{evidence_pack.task_type}

用户问题：
{user_input}

Evidence Pack：
{context}

请输出：
1. 设计或诊断结论
2. 必要时给出完整 HLS C/C++ 代码块
3. 使用到的关键 pragma 或接口说明
4. 仍需在 Vitis HLS/ROCm benchmark 中验证的内容
"""
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def build_repair_messages(user_input: str, generated_code: str, repair_hint: str) -> list[dict[str, str]]:
    user = f"""原始任务：
{user_input}

检查器发现的问题：
{repair_hint}

待修复代码：
```cpp
{generated_code}
```

请只修复检查器指出的问题，输出修复说明和完整 HLS C/C++ 代码块。
"""
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]

