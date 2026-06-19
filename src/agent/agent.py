"""FPGA Knowledge Agent — ReAct loop orchestrating LLM + tools.

Supports:
  - Multi-tool orchestration (can call multiple tools per query)
  - Multi-turn conversation (follow-up questions reference prior context)
  - Hybrid retrieval (dense + BM25 → RRF fusion, auto-enabled)
"""

import asyncio
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from src.models.llm import LLM, LLMError
from src.agent.tools.base import BaseTool, ToolResult
from src.agent.tools.paper_search import PaperSearchTool
from src.agent.tools.code_analyzer import CodeAnalyzerTool
from src.agent.tools.doc_qa import DocQATool
from src.agent.tools.design_advisor import DesignAdvisorTool
from src.agent.tools.code_explainer import CodeExplainerTool
from src.agent.tools.code_synthesizer import CodeSynthesizerTool
from src.agent.tools.knowledge_graph import KnowledgeGraphTool
from src.agent.tools.code_compare import CodeCompareTool
from src.agent.tools.synthesis_diagnosis import SynthesisDiagnosisTool
from src.agent.tools.paper_compare import PaperCompareTool
from src.agent.intent_router import route as route_intent
from src.agent.intent_router import recommended_tool_chain
from src.agent.memory import ConversationMemory
from src.rag.retriever import Retriever, BM25Manager
from src.rag.reranker import Reranker


# ── System prompt builder ────────────────────────────────────────

def build_system_prompt(tools: list[BaseTool], intent_hint: str = "", force_tool: str = "") -> str:
    tool_descriptions = "\n".join(
        f"- {t.name}(query: str) — {t.description}" for t in tools
    )

    hint_block = ""
    if force_tool:
        hint_block = (
            f"\n[系统指令] 本次对话必须使用 `{force_tool}` 工具。"
            "请直接调用该工具，不要使用其他工具。\n"
        )
    elif intent_hint:
        hint_block = (
            f"\n[系统建议] 根据查询关键词分析，建议优先使用 `{intent_hint}` 工具。"
            "如果觉得不合适，可以选择其他工具。\n"
        )

    return f"""你是一个FPGA知识助手，帮助研究者解答FPGA加速相关的问题。

你可以使用以下工具（根据用户的问题选择最合适的）：

{tool_descriptions}
{hint_block}
如何调用工具（严格按此格式）：

每次调用一个工具时，输出：
Thought: <选择哪个工具及原因>
Action: <工具名>
Action Input: {{"query": "<搜索内容>"}}

然后停下来等待系统返回 Observation。禁止自己编造 Observation。

收到 Observation 后：
- 如果信息已经足够回答用户问题 → 输出 Final Answer: 基于结果的中文回答
- 如果还需要其他信息（比如查了论文还想看代码、查了文档还想看论文）→ 继续调用下一个工具
- 最多调用 3 次工具，调用完必须给出 Final Answer

规则：
- 每次只调用一个工具，等Observation返回后再决定下一步
- 不写Observation，系统会自动返回
- 基于Observation中的真实信息回答，引用 source_file
- 用中文回答
- 如果用户追问之前讨论过的话题，可以不再调工具直接回答"""


# ── Agent ────────────────────────────────────────────────────────

@dataclass
class AgentConfig:
    max_iterations: int = 6   # enough for 2-3 tool calls + final answer
    timeout_seconds: int = 60


class Agent:
    """ReAct agent — LLM reasons, calls tools, synthesizes answer.

    Supports multi-tool orchestration within a single query and multi-turn
    conversation across queries.
    """

    def __init__(
        self,
        llm: LLM | None = None,
        tools: list[BaseTool] | None = None,
        config: AgentConfig | None = None,
    ) -> None:
        self.llm = llm or LLM.from_yaml()
        self.config = config or AgentConfig()
        self.memory = ConversationMemory()

        # Shared reranker for all tools
        try:
            _reranker = Reranker.from_yaml()
        except Exception:
            _reranker = None

        # Shared BM25 manager for hybrid retrieval (dense + sparse → RRF)
        _chroma_path = str(Path(__file__).resolve().parent.parent.parent / "data" / "chroma")
        _bm25 = BM25Manager(_chroma_path)

        self.tools = tools or [
            PaperSearchTool(Retriever(collection_name="fpga_papers", reranker=_reranker, top_k=3, bm25_manager=_bm25)),
            CodeAnalyzerTool(Retriever(collection_name="fpga_code", reranker=_reranker, top_k=3, bm25_manager=_bm25)),
            DocQATool(Retriever(collection_name="fpga_docs", reranker=_reranker, top_k=3, bm25_manager=_bm25)),
            DesignAdvisorTool(Retriever(collection_name="fpga_papers", reranker=_reranker, top_k=2, bm25_manager=_bm25)),
            CodeExplainerTool(Retriever(collection_name="fpga_docs", reranker=_reranker, top_k=3, bm25_manager=_bm25)),
            CodeSynthesizerTool(Retriever(collection_name="fpga_code", reranker=_reranker, top_k=3, bm25_manager=_bm25)),
            KnowledgeGraphTool(Retriever(collection_name="fpga_papers", reranker=_reranker, top_k=3, bm25_manager=_bm25)),
            CodeCompareTool(Retriever(collection_name="fpga_code", reranker=_reranker, top_k=3, bm25_manager=_bm25)),
            SynthesisDiagnosisTool(Retriever(collection_name="fpga_docs", reranker=_reranker, top_k=3, bm25_manager=_bm25)),
            PaperCompareTool(Retriever(collection_name="fpga_papers", reranker=_reranker, top_k=5, bm25_manager=_bm25)),
        ]
        self._tool_map = {t.name: t for t in self.tools}
        self._session_active = False

    # ── Public API ──────────────────────────────────────────────

    async def run(self, query: str, verbose: bool = False) -> str:
        """Run the agent for a single query.

        Maintains conversation context across calls — use new_session() to reset.
        """
        if not self._session_active:
            # Intent routing: suggest the best tool for this query
            intent = route_intent(query)
            intent_hint = intent.tool if intent and intent.confidence >= 0.80 else ""
            if intent_hint and intent_hint not in self._tool_map:
                chain = [tool for tool in recommended_tool_chain(query) if tool in self._tool_map]
                intent_hint = chain[0] if chain else ""
            system_prompt = build_system_prompt(self.tools, intent_hint)
            self.memory.add("system", system_prompt)
            self._session_active = True

        self.memory.add("user", query)

        for i in range(self.config.max_iterations):
            messages = self.memory.to_context()

            try:
                response = self.llm.chat(messages, temperature=0.1, max_tokens=768)
            except LLMError as e:
                self.memory.add("assistant", f"[ERROR] LLM: {e}")
                return f"[ERROR] LLM: {e}"

            self.memory.add("assistant", response)

            if verbose:
                print(f"\n--- Iter {i+1}/{self.config.max_iterations} ---")
                print(response[:600])

            action, action_input = self._parse_action(response)

            if action and action_input:
                result_text, result_meta = await self._execute_tool(action, action_input)
                if result_text is None:
                    result_text = f"Tool '{action}' not found. Available: {list(self._tool_map.keys())}"
                    result_meta = None
                observation = f"Observation: {result_text}"
                self.memory.add("system", observation)
                if verbose:
                    print(f"[Tool: {action}] → {len(result_text)} chars")
                continue

            # No action parsed → assume this is the final answer
            final = self._extract_final_answer(response)
            self.memory.add("assistant", response)
            return final

        # Max iterations reached — force synthesis
        try:
            self.memory.add(
                "system",
                "已达到最大工具调用次数。现在必须直接输出 Final Answer: 开头的中文回答，"
                "综合已有的检索结果回答用户问题。"
            )
            final = self.llm.chat(self.memory.to_context(), temperature=0.3, max_tokens=512)
            self.memory.add("assistant", final)
            return self._extract_final_answer(final)
        except LLMError:
            return "[ERROR] Agent could not produce a final answer."

    async def stream_run(self, query: str, force_tool: str = ""):
        """Run the agent with streaming events for the UI.

        Yields event dicts:
            {"type": "thought", "content": "..."}
            {"type": "action", "tool": "...", "input": {...}}
            {"type": "observation", "content": "..."}
            {"type": "token", "content": "..."}   (streaming final answer)
            {"type": "done", "answer": "...", "sources": [...], "tools": [...]}
            {"type": "error", "content": "..."}
        """
        if not self._session_active:
            intent = route_intent(query)
            intent_hint = intent.tool if intent and intent.confidence >= 0.80 else ""
            if intent_hint and intent_hint not in self._tool_map:
                chain = [tool for tool in recommended_tool_chain(query) if tool in self._tool_map]
                intent_hint = chain[0] if chain else ""
            system_prompt = build_system_prompt(self.tools, intent_hint, force_tool=force_tool)
            self.memory.add("system", system_prompt)
            self._session_active = True

        self.memory.add("user", query)

        for i in range(self.config.max_iterations):
            messages = self.memory.to_context()

            # Stream the LLM thought/action/final-answer
            full_response = ""
            try:
                for token in self.llm.stream_chat(messages, temperature=0.1, max_tokens=768):
                    full_response += token
                    yield {"type": "token", "content": token}
            except LLMError as e:
                yield {"type": "error", "content": f"LLM error: {e}"}
                return

            self.memory.add("assistant", full_response)

            action, action_input = self._parse_action(full_response)

            if action and action_input:
                yield {"type": "action", "tool": action, "input": action_input}

                result_text, result_meta = await self._execute_tool(action, action_input)
                if result_text is None:
                    result_text = f"Tool '{action}' not found. Available: {list(self._tool_map.keys())}"
                    result_meta = None
                observation = f"Observation: {result_text}"
                self.memory.add("system", observation)
                yield {"type": "observation", "content": result_text, "metadata": result_meta}
                continue

            # No action → final answer extracted
            final = self._extract_final_answer(full_response)
            sources = list(_extract_source_files(self.memory.messages))
            tools_used = _extract_tools_used(self.memory.messages)

            # Self-reflection step
            yield {"type": "reflection_start"}
            reflection_prompt = (
                "请检查你上面的回答：(1)是否完整覆盖了用户问题？"
                "(2)有遗漏的重要信息或数据吗？(3)需要补充代码示例吗？"
                "如果有需要补充的，请用1-2句话简要补充。如果已经完整，回复'✓ 回答已完整。'"
            )
            self.memory.add("user", reflection_prompt)
            reflection_text = ""
            try:
                for token in self.llm.stream_chat(self.memory.to_context(), temperature=0.2, max_tokens=256):
                    reflection_text += token
                    yield {"type": "token", "content": token}
            except LLMError:
                pass
            if reflection_text and "回答已完整" not in reflection_text:
                final = final + "\n\n---\n**补充**: " + reflection_text.strip()
            self.memory.add("assistant", reflection_text)
            yield {"type": "done", "answer": final, "sources": sources, "tools": tools_used}
            return

        # Max iterations — force final
        try:
            self.memory.add(
                "system",
                "已达到最大工具调用次数。现在必须直接输出 Final Answer: 开头的中文回答，"
                "综合已有的检索结果回答用户问题。"
            )
            full = ""
            for token in self.llm.stream_chat(self.memory.to_context(), temperature=0.3, max_tokens=512):
                full += token
                yield {"type": "token", "content": token}
            self.memory.add("assistant", full)
            final = self._extract_final_answer(full)
            sources = list(_extract_source_files(self.memory.messages))
            tools_used = _extract_tools_used(self.memory.messages)

            # Self-reflection step
            yield {"type": "reflection_start"}
            reflection_prompt = (
                "请检查你上面的回答：(1)是否完整覆盖了用户问题？"
                "(2)有遗漏的重要信息或数据吗？(3)需要补充代码示例吗？"
                "如果有需要补充的，请用1-2句话简要补充。如果已经完整，回复'✓ 回答已完整。'"
            )
            self.memory.add("user", reflection_prompt)
            reflection_text = ""
            try:
                for token in self.llm.stream_chat(self.memory.to_context(), temperature=0.2, max_tokens=256):
                    reflection_text += token
                    yield {"type": "token", "content": token}
            except LLMError:
                pass
            if reflection_text and "回答已完整" not in reflection_text:
                final = final + "\n\n---\n**补充**: " + reflection_text.strip()
            self.memory.add("assistant", reflection_text)
            yield {"type": "done", "answer": final, "sources": sources, "tools": tools_used}
        except LLMError:
            yield {"type": "error", "content": "Agent could not produce a final answer."}

    def new_session(self) -> None:
        """Start a new conversation session, clearing all history."""
        self.memory.clear()
        self._session_active = False

    # ── Internal ────────────────────────────────────────────────

    async def _execute_tool(self, action: str, action_input: dict) -> tuple[str | None, dict | None]:
        tool = self._tool_map.get(action)
        if tool is None:
            return None, None
        try:
            result: ToolResult = await asyncio.wait_for(
                tool.execute(**action_input),
                timeout=self.config.timeout_seconds,
            )
        except asyncio.TimeoutError:
            return "[Error: timeout]", None
        except Exception as e:
            return f"[Error: {e}]", None
        if result.success:
            return result.content, result.metadata
        return f"[Error: {result.error}]", result.metadata

    @staticmethod
    def _parse_action(text: str) -> tuple[str | None, dict]:
        action_match = re.search(r"Action:\s*(\w+)", text, re.IGNORECASE)
        if not action_match:
            return None, {}
        action_name = action_match.group(1).strip()
        kwargs = {}
        input_match = re.search(r"Action Input:\s*(\{.+?\})", text, re.DOTALL)
        if input_match:
            try:
                kwargs = json.loads(input_match.group(1).strip())
            except json.JSONDecodeError:
                kwargs = {"query": input_match.group(1).strip().strip('"')}
        return action_name, kwargs

    @staticmethod
    def _extract_final_answer(text: str) -> str:
        pat = r"Final Answer:\s*(.+?)$"
        match = re.search(pat, text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        # Fallback: everything after the last Observation reference
        parts = re.split(r"Observation:", text, flags=re.IGNORECASE)
        return parts[-1].strip()


# ── Helpers ──────────────────────────────────────────────────────

def _extract_source_files(messages: list[dict]) -> set[str]:
    """Extract unique source filenames from observation messages."""
    sources: set[str] = set()
    for msg in messages:
        if msg["role"] == "system" and msg["content"].startswith("Observation:"):
            found = re.findall(r"(?:File:|Source:|source_file[:\s]+)([^\s,\n]+)", msg["content"])
            sources.update(f.strip() for f in found if f.strip())
    return sources


def _extract_tools_used(messages: list[dict]) -> list[str]:
    """Extract tool names called during this session."""
    tools: list[str] = []
    seen: set[str] = set()
    for msg in messages:
        if msg["role"] == "assistant":
            for m in re.finditer(r"Action:\s*(\w+)", msg["content"], re.IGNORECASE):
                t = m.group(1).strip()
                if t not in seen:
                    tools.append(t)
                    seen.add(t)
    return tools
