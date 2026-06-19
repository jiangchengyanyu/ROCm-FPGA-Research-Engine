"""Two-column Gradio UI for ROCm-FPGA Research Engine.

The UI is designed as the competition demo cockpit:
- left sidebar: sessions, model profile, file ingestion, knowledge stats
- right main panel: GPT-like chat plus Claude Code-style execution trace
"""

from __future__ import annotations

import asyncio
import html
import json
import os
import re
import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import Any

if sys.platform == "win32":
    import io

    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    os.environ.setdefault("PYTHONUTF8", "1")

import gradio as gr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_no_proxy_items = ["127.0.0.1", "localhost", "0.0.0.0"]
for _proxy_key in ["NO_PROXY", "no_proxy"]:
    existing = os.environ.get(_proxy_key, "")
    values = [item.strip() for item in existing.split(",") if item.strip()]
    for item in _no_proxy_items:
        if item not in values:
            values.append(item)
    os.environ[_proxy_key] = ",".join(values)

from src.agent.agent import Agent
from src.agent.intent_router import explain_route, suggest_tools
from src.kb_ingest.detect_type import detect_doc_type
from src.kb_ingest.ingest_cli import (
    ingest_file,
    load_existing_corpus,
    merge_existing_corpus,
    write_outputs,
)
from src.rag.ingestion import IngestionManager


SESSIONS_FILE = ROOT / "data" / "ui_sessions.json"
UPLOAD_DIR = ROOT / "data" / "uploads"
PROCESSED_DIR = ROOT / "data" / "processed"
TRACE_LIMIT = 18

_agent: Agent | None = None
_ingestion: IngestionManager | None = None
_sessions: dict[str, dict[str, Any]] = {}


TOOL_LABELS = {
    "intent_router": "Intent classifier",
    "search_papers": "Paper retrieval",
    "ask_documentation": "Manual lookup",
    "analyze_code": "Code search",
    "synthesize_code": "HLS code generation",
    "explain_code": "Code explanation",
    "compare_code": "Code comparison",
    "diagnose_synthesis_error": "Synthesis diagnosis",
    "generate_design_advice": "Design advisor",
    "compare_papers": "Paper comparison",
    "explore_knowledge_graph": "Knowledge graph",
    "llm_reasoning": "14B reasoning",
    "llm_generation": "14B answer",
    "reflection": "Self check",
    "fallback": "Fallback responder",
}

QUICK_PROMPTS = [
    "生成一个带 m_axi 和 s_axilite 接口的 Vitis HLS vector add kernel，并解释 pragma。",
    "查询 DATAFLOW、PIPELINE、ARRAY_PARTITION 在 HLS 中的区别和使用风险。",
    "分析一段 HLS 代码为什么无法达到 II=1，并给出修复建议。",
    "围绕 FPGA Transformer 加速器，给出论文调研、架构方案和 HLS 实现路线。",
]

FORCE_TOOL_CHOICES = [
    ("Auto", ""),
    ("Paper retrieval", "search_papers"),
    ("Manual lookup", "ask_documentation"),
    ("Code search", "analyze_code"),
    ("HLS code generation", "synthesize_code"),
    ("Code explanation", "explain_code"),
    ("Synthesis diagnosis", "diagnose_synthesis_error"),
    ("Design advisor", "generate_design_advice"),
]


def _load_sessions() -> None:
    global _sessions
    try:
        if SESSIONS_FILE.exists():
            data = json.loads(SESSIONS_FILE.read_text(encoding="utf-8"))
            _sessions = data.get("sessions", {})
    except Exception:
        _sessions = {}


def _save_sessions() -> None:
    try:
        SESSIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
        SESSIONS_FILE.write_text(
            json.dumps({"sessions": _sessions}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


def _get_agent() -> Agent:
    global _agent
    if _agent is None:
        _agent = Agent()
    return _agent


def _reset_agent() -> None:
    global _agent
    if _agent is not None:
        _agent.new_session()


def _get_ingestion() -> IngestionManager:
    global _ingestion
    if _ingestion is None:
        _ingestion = IngestionManager()
    return _ingestion


def _now() -> str:
    return time.strftime("%H:%M:%S")


def _new_session_id() -> str:
    return uuid.uuid4().hex[:10]


def _session_title(history: list[dict[str, str]]) -> str:
    for msg in history:
        if msg.get("role") == "user":
            title = str(msg.get("content", "")).strip().replace("\n", " ")
            return title[:34] or "New chat"
    return "New chat"


def _ensure_session(sid: str | None, history: list[dict[str, str]] | None = None) -> str:
    if sid and sid in _sessions:
        return sid
    sid = _new_session_id()
    _sessions[sid] = {
        "title": "New chat",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "updated_at": _now(),
        "history": history or [],
    }
    _save_sessions()
    return sid


def _save_session(sid: str, history: list[dict[str, str]]) -> None:
    if not sid:
        return
    _sessions[sid] = {
        **_sessions.get(sid, {}),
        "title": _session_title(history),
        "updated_at": _now(),
        "history": history,
    }
    _save_sessions()


def _session_choices() -> list[tuple[str, str]]:
    items = sorted(_sessions.items(), key=lambda kv: kv[1].get("updated_at", ""), reverse=True)
    return [
        (f"{data.get('title', 'New chat')} · {data.get('updated_at', '')}", sid)
        for sid, data in items
    ]


def _render_session_list(active_sid: str | None = None) -> str:
    if not _sessions:
        return '<div class="empty-note">No saved chats</div>'
    rows = []
    for sid, data in sorted(_sessions.items(), key=lambda kv: kv[1].get("updated_at", ""), reverse=True)[:12]:
        active = " active" if sid == active_sid else ""
        title = html.escape(str(data.get("title", "New chat"))[:42])
        updated = html.escape(str(data.get("updated_at", "")))
        count = len(data.get("history", []) or [])
        rows.append(
            f'<div class="session-item{active}">'
            f'<span>{title}</span><small>{updated} · {count} msg</small>'
            '</div>'
        )
    return "".join(rows)


def _read_jsonl_count(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        with path.open("r", encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())
    except Exception:
        return 0


def _render_kb_stats() -> str:
    docs = _read_jsonl_count(PROCESSED_DIR / "documents.jsonl")
    chunks = _read_jsonl_count(PROCESSED_DIR / "chunks.jsonl")
    code_units = _read_jsonl_count(PROCESSED_DIR / "code_units.jsonl")
    rules = _read_jsonl_count(PROCESSED_DIR / "hls_rules.jsonl")
    papers = _read_jsonl_count(PROCESSED_DIR / "paper_cards.jsonl")
    errors = _read_jsonl_count(PROCESSED_DIR / "error_patterns.jsonl")
    manifest = PROCESSED_DIR / "manifest.json"
    updated = "not built"
    if manifest.exists():
        updated = time.strftime("%Y-%m-%d %H:%M", time.localtime(manifest.stat().st_mtime))
    return f"""
    <div class="stat-grid">
      <div><b>{docs}</b><span>Docs</span></div>
      <div><b>{chunks}</b><span>Chunks</span></div>
      <div><b>{code_units}</b><span>Code units</span></div>
      <div><b>{rules}</b><span>HLS rules</span></div>
      <div><b>{papers}</b><span>Papers</span></div>
      <div><b>{errors}</b><span>Errors</span></div>
    </div>
    <div class="muted-line">Processed corpus · {html.escape(updated)}</div>
    """


def _render_evidence_status() -> str:
    files = [
        ("14B", ROOT / "benchmark/results/model_parallel/model_parallel_result_index.md"),
        ("TP/DP", ROOT / "docs/tables/table_tp_vs_dp.md"),
        ("32B", ROOT / "docs/tables/table_model_parallel_feasibility.md"),
        ("ROCm", ROOT / "benchmark/results/rocm_result_inventory.md"),
    ]
    rows = []
    for name, path in files:
        status = "ready" if path.exists() else "missing"
        cls = "ok" if path.exists() else "wait"
        rows.append(f'<div class="evidence-row"><span>{name}</span><b class="{cls}">{status}</b></div>')
    return "".join(rows)


def _copy_uploaded_file(file_obj: Any) -> Path:
    src = Path(file_obj.name if hasattr(file_obj, "name") else str(file_obj))
    stamp = time.strftime("%Y%m%d_%H%M%S")
    target_dir = UPLOAD_DIR / stamp
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / src.name
    shutil.copy2(src, target)
    return target


def _ingest_processed(path: Path, doc_type: str, build_index: bool) -> dict[str, Any]:
    explicit = None if doc_type == "auto" else doc_type
    incoming = ingest_file(path, doc_type=explicit)
    if PROCESSED_DIR.exists() and (PROCESSED_DIR / "documents.jsonl").exists():
        corpus = merge_existing_corpus(load_existing_corpus(PROCESSED_DIR), incoming)
    else:
        corpus = incoming
    return write_outputs(corpus, PROCESSED_DIR, build_indexes=build_index)


def _ingest_chroma(path: Path, doc_type: str) -> str:
    mapping = {
        "auto": None,
        "paper": "paper",
        "code": "code",
        "manual": "official_doc",
        "rocm_doc": "official_doc",
        "markdown": "official_doc",
        "error_pattern": "official_doc",
    }
    loop = asyncio.new_event_loop()
    try:
        result = loop.run_until_complete(_get_ingestion().add_file(str(path), doc_type=mapping.get(doc_type)))
    finally:
        loop.close()
    if result.success and result.skipped:
        return f"{path.name}: already indexed ({result.chunks} chunks)"
    if result.success:
        return f"{path.name}: indexed into Chroma ({result.chunks} chunks)"
    return f"{path.name}: failed ({result.error})"


def _handle_upload(files: list[Any] | Any, doc_type: str, target: str, build_index: bool) -> tuple[str, str, str]:
    if not files:
        return "No file selected.", _render_kb_stats(), _render_evidence_status()
    if not isinstance(files, list):
        files = [files]
    messages = []
    for file_obj in files:
        try:
            local_path = _copy_uploaded_file(file_obj)
            detected = detect_doc_type(local_path, None if doc_type == "auto" else doc_type)
            if target == "processed":
                result = _ingest_processed(local_path, doc_type, build_index)
                counts = result.get("counts", {})
                messages.append(
                    f"[OK] {local_path.name} -> {detected}; corpus now has "
                    f"{counts.get('documents', 0)} docs / {counts.get('chunks', 0)} chunks"
                )
            elif target == "chroma":
                messages.append("[OK] " + _ingest_chroma(local_path, doc_type))
            else:
                result = _ingest_processed(local_path, doc_type, build_index)
                messages.append(f"[OK] processed: {local_path.name} -> {detected}")
                messages.append("[OK] " + _ingest_chroma(local_path, doc_type))
        except Exception as exc:
            name = getattr(file_obj, "name", str(file_obj))
            messages.append(f"[ERR] {Path(name).name}: {exc}")
    return "\n".join(messages), _render_kb_stats(), _render_evidence_status()


def _render_trace(events: list[dict[str, Any]] | None) -> str:
    events = events or []
    if not events:
        return '<div class="trace-empty">Ready</div>'
    rows = []
    for event in events[-TRACE_LIMIT:]:
        status = html.escape(str(event.get("status", "pending")))
        cls = "done" if status == "done" else ("run" if status == "running" else "wait")
        name = html.escape(TOOL_LABELS.get(str(event.get("name", "")), str(event.get("name", "step"))))
        model = html.escape(str(event.get("model", "")))
        start = html.escape(str(event.get("start", "")))
        dur = event.get("duration_ms")
        dur_text = f"{dur} ms" if isinstance(dur, int) else ""
        detail = html.escape(str(event.get("detail", ""))[:140])
        rows.append(
            f'<div class="trace-row {cls}">'
            f'<div class="trace-time">{start}</div>'
            f'<div class="trace-body"><b>{name}</b><span>{detail}</span></div>'
            f'<div class="trace-model">{model}</div>'
            f'<div class="trace-status">{status}<small>{dur_text}</small></div>'
            '</div>'
        )
    return "".join(rows)


def _start_event(events: list[dict[str, Any]], name: str, model: str = "", detail: str = "") -> int:
    events.append(
        {
            "name": name,
            "model": model,
            "detail": detail,
            "status": "running",
            "start": _now(),
            "_t0": time.perf_counter(),
        }
    )
    return len(events) - 1


def _finish_event(events: list[dict[str, Any]], idx: int | None, detail: str = "", status: str = "done") -> None:
    if idx is None or idx < 0 or idx >= len(events):
        return
    ev = events[idx]
    ev["status"] = status
    ev["duration_ms"] = int((time.perf_counter() - float(ev.get("_t0", time.perf_counter()))) * 1000)
    if detail:
        ev["detail"] = detail
    ev.pop("_t0", None)


def _strip_react_noise(text: str) -> str:
    text = text or ""
    text = re.sub(r"Thought:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"Action:\s*\w+[\s\S]*?(?=(Final Answer:|$))", "", text, flags=re.IGNORECASE)
    text = re.sub(r"Final Answer:\s*", "", text, flags=re.IGNORECASE)
    return text.strip()


def _fallback_answer(query: str, reason: str) -> str:
    return (
        "当前前端链路已工作，但后端模型或工具没有返回可展示答案。\n\n"
        f"**原因**: `{reason[:240]}`\n\n"
        "可继续检查 vLLM endpoint、模型路径、Chroma 索引和工具日志。"
    )


def _trace_markdown(events: list[dict[str, Any]]) -> str:
    rows = ["| Time | Stage | Model / Tool | Status | Duration |", "|---|---|---|---|---:|"]
    for ev in events:
        name = TOOL_LABELS.get(str(ev.get("name", "")), str(ev.get("name", "")))
        rows.append(
            f"| {ev.get('start', '')} | {name} | {ev.get('model', '')} | "
            f"{ev.get('status', '')} | {ev.get('duration_ms', '')} ms |"
        )
    return "\n".join(rows)


def _render_markdownish(text: str) -> str:
    text = text or ""
    if text.count("```") % 2 == 1:
        text += "\n```"
    parts: list[str] = []
    pos = 0
    for match in re.finditer(r"```[ \t]*(\w+)?[ \t]*\n([\s\S]*?)```", text):
        before = text[pos:match.start()]
        if before.strip():
            parts.append(_render_paragraphs(before))
        lang = html.escape(match.group(1) or "")
        code = html.escape(match.group(2).strip())
        parts.append(f'<pre><code data-lang="{lang}">{code}</code></pre>')
        pos = match.end()
    rest = text[pos:]
    if rest.strip():
        parts.append(_render_paragraphs(rest))
    return "".join(parts)


def _render_paragraphs(text: str) -> str:
    escaped = html.escape(text.strip())
    escaped = re.sub(r"\*\*(.*?)\*\*", r"<strong>\1</strong>", escaped)
    blocks: list[str] = []
    list_open = False
    for line in escaped.splitlines():
        line = line.strip()
        if not line:
            if list_open:
                blocks.append("</ul>")
                list_open = False
            continue
        if line.startswith("### "):
            if list_open:
                blocks.append("</ul>")
                list_open = False
            blocks.append(f"<h4>{line[4:]}</h4>")
        elif line.startswith("## "):
            if list_open:
                blocks.append("</ul>")
                list_open = False
            blocks.append(f"<h3>{line[3:]}</h3>")
        elif line.startswith("- "):
            if not list_open:
                blocks.append("<ul>")
                list_open = True
            blocks.append(f"<li>{line[2:]}</li>")
        else:
            if list_open:
                blocks.append("</ul>")
                list_open = False
            blocks.append(f"<p>{line}</p>")
    if list_open:
        blocks.append("</ul>")
    return "".join(blocks)


def _render_chat_html(history: list[dict[str, str]] | None) -> str:
    history = [item for item in (history or []) if isinstance(item, dict)]
    if not history:
        return ""
    rows = ['<div class="chat-html-scroll">']
    for item in history:
        role = item.get("role", "assistant")
        content = str(item.get("content", ""))
        if role == "user":
            body = f"<p>{html.escape(content)}</p>"
            label = "You"
        else:
            body = _render_markdownish(content)
            label = "ROCm-FPGA"
        rows.append(
            f'<div class="chat-msg {html.escape(role)}">'
            f'<div class="chat-avatar">{html.escape(label[:1])}</div>'
            f'<div class="chat-card"><div class="chat-label">{html.escape(label)}</div>'
            f'<div class="chat-body">{body}</div></div></div>'
        )
    rows.append("</div>")
    return "".join(rows)


def _finalize_answer(answer: str, events: list[dict[str, Any]], sources: list[str]) -> str:
    answer = _strip_react_noise(answer) or "No visible response."
    if sources:
        refs = "\n".join(f"- `{src}`" for src in sources[:12])
        answer += "\n\n### Sources\n" + refs
    answer += "\n\n### Execution Trace\n" + _trace_markdown(events)
    return answer


def _run_chat(
    message: str,
    history: list[dict[str, str]] | None,
    sid: str | None,
    force_tool: str,
    model_profile: str,
):
    message = (message or "").strip()
    history = [dict(item) for item in (history or []) if isinstance(item, dict)]
    if not message:
        yield history, history, _render_trace([]), "", sid, _render_session_list(sid), gr.update(choices=_session_choices(), value=sid)
        return

    sid = _ensure_session(sid, history)
    events: list[dict[str, Any]] = []
    route_detail = explain_route(message)
    route_candidates = suggest_tools(message, top_n=3)
    idx = _start_event(events, "intent_router", "router", route_detail)
    _finish_event(
        events,
        idx,
        ", ".join(f"{c.tool}:{c.confidence:.2f}" for c in route_candidates) or route_detail,
    )

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": "正在分析请求，并准备调用知识库与模型。"})
    _save_session(sid, history)
    yield history, history, _render_trace(events), "", sid, _render_session_list(sid), gr.update(choices=_session_choices(), value=sid)

    try:
        agent = _get_agent()
    except Exception as exc:
        idx = _start_event(events, "fallback", "ui", "Agent initialization failed")
        _finish_event(events, idx, str(exc), status="done")
        history[-1]["content"] = _finalize_answer(_fallback_answer(message, str(exc)), events, [])
        _save_session(sid, history)
        yield history, history, _render_trace(events), "", sid, _render_session_list(sid), gr.update(choices=_session_choices(), value=sid)
        return

    loop = asyncio.new_event_loop()
    llm_idx: int | None = _start_event(events, "llm_reasoning", model_profile, "streaming tokens")
    answer_buffer = ""
    sources: list[str] = []
    active_tool_idx: int | None = None
    last_yield = time.time()
    error: str | None = None

    try:
        gen = agent.stream_run(message, force_tool=force_tool or "")
        while True:
            try:
                event = loop.run_until_complete(gen.__anext__())
            except StopAsyncIteration:
                break
            except Exception as exc:
                error = str(exc)
                break

            etype = event.get("type", "")
            if etype == "token":
                answer_buffer += str(event.get("content", ""))
                if time.time() - last_yield > 0.12:
                    history[-1]["content"] = _strip_react_noise(answer_buffer) or "正在生成..."
                    yield history, history, _render_trace(events), "", sid, _render_session_list(sid), gr.update(choices=_session_choices(), value=sid)
                    last_yield = time.time()

            elif etype == "action":
                _finish_event(events, llm_idx, "tool call emitted")
                llm_idx = None
                tool_name = str(event.get("tool", "unknown"))
                tool_input = event.get("input", {}) or {}
                detail = str(tool_input.get("query", tool_input))[:140]
                active_tool_idx = _start_event(events, tool_name, "retrieval/tool", detail)
                history[-1]["content"] = _strip_react_noise(answer_buffer) or f"正在调用 `{tool_name}`..."
                yield history, history, _render_trace(events), "", sid, _render_session_list(sid), gr.update(choices=_session_choices(), value=sid)

            elif etype == "observation":
                content = str(event.get("content", ""))
                metadata = event.get("metadata") or {}
                detail = f"{len(content)} chars"
                if metadata:
                    detail += f", metadata: {list(metadata.keys())[:4]}"
                _finish_event(events, active_tool_idx, detail)
                active_tool_idx = None
                llm_idx = _start_event(events, "llm_reasoning", model_profile, "using observation")
                history[-1]["content"] = _strip_react_noise(answer_buffer) or "已收到工具结果，继续推理。"
                yield history, history, _render_trace(events), "", sid, _render_session_list(sid), gr.update(choices=_session_choices(), value=sid)

            elif etype == "reflection_start":
                _finish_event(events, llm_idx, "draft answer ready")
                llm_idx = _start_event(events, "reflection", model_profile, "answer self-check")

            elif etype == "done":
                _finish_event(events, llm_idx, "final answer")
                answer = str(event.get("answer") or answer_buffer)
                sources = list(event.get("sources") or sources)
                history[-1]["content"] = _finalize_answer(answer, events, sources)
                _save_session(sid, history)
                yield history, history, _render_trace(events), "", sid, _render_session_list(sid), gr.update(choices=_session_choices(), value=sid)
                return

            elif etype == "error":
                error = str(event.get("content", "unknown error"))
                break

        if error:
            _finish_event(events, llm_idx, error, status="done")
            idx = _start_event(events, "fallback", "ui", "error recovery")
            _finish_event(events, idx, error)
            history[-1]["content"] = _finalize_answer(_fallback_answer(message, error), events, sources)
        else:
            _finish_event(events, llm_idx, "stream completed")
            history[-1]["content"] = _finalize_answer(answer_buffer, events, sources)
        _save_session(sid, history)
        yield history, history, _render_trace(events), "", sid, _render_session_list(sid), gr.update(choices=_session_choices(), value=sid)
    finally:
        if loop.is_running():
            loop.close()


def _new_chat() -> tuple[list[dict[str, str]], list[dict[str, str]], str, str, str, Any]:
    _reset_agent()
    sid = _ensure_session(None, [])
    _sessions[sid]["title"] = "New chat"
    _sessions[sid]["history"] = []
    _sessions[sid]["updated_at"] = _now()
    _save_sessions()
    return [], [], _render_trace([]), sid, _render_session_list(sid), gr.update(choices=_session_choices(), value=sid)


def _clear_chat(sid: str | None) -> tuple[list[dict[str, str]], list[dict[str, str]], str, str, str, Any]:
    _reset_agent()
    sid = _ensure_session(sid, [])
    _sessions[sid]["history"] = []
    _sessions[sid]["title"] = "New chat"
    _sessions[sid]["updated_at"] = _now()
    _save_sessions()
    return [], [], _render_trace([]), sid, _render_session_list(sid), gr.update(choices=_session_choices(), value=sid)


def _load_chat(sid: str | None) -> tuple[list[dict[str, str]], list[dict[str, str]], str, str, str]:
    _reset_agent()
    if not sid or sid not in _sessions:
        return [], [], _render_trace([]), "", _render_session_list(None)
    history = list(_sessions[sid].get("history", []) or [])
    return history, history, _render_trace([]), sid, _render_session_list(sid)


def _delete_chat(sid: str | None) -> tuple[list[dict[str, str]], list[dict[str, str]], str, str, str, Any]:
    _reset_agent()
    if sid:
        _sessions.pop(sid, None)
        _save_sessions()
    return [], [], _render_trace([]), "", _render_session_list(None), gr.update(choices=_session_choices(), value=None)


def _run_chat_ui(
    message: str,
    history: list[dict[str, str]] | None,
    sid: str | None,
    force_tool: str,
    model_profile: str,
):
    for chat_value, state_value, trace_html, cleared_msg, next_sid, session_html, dropdown_update in _run_chat(
        message,
        history,
        sid,
        force_tool,
        model_profile,
    ):
        yield (
            gr.update(value=_render_chat_html(chat_value), visible=True),
            state_value,
            gr.update(value=trace_html, visible=True),
            cleared_msg,
            cleared_msg,
            next_sid,
            session_html,
            dropdown_update,
            gr.update(visible=False),
            gr.update(visible=True),
        )


def _new_chat_ui():
    chat, state, trace, sid, sessions, dropdown = _new_chat()
    return (
        gr.update(value=_render_chat_html(chat), visible=False),
        state,
        gr.update(value=trace, visible=False),
        sid,
        sessions,
        dropdown,
        gr.update(visible=True),
        gr.update(visible=False),
    )


def _clear_chat_ui(sid: str | None):
    chat, state, trace, sid, sessions, dropdown = _clear_chat(sid)
    return (
        gr.update(value=_render_chat_html(chat), visible=False),
        state,
        gr.update(value=trace, visible=False),
        sid,
        sessions,
        dropdown,
        gr.update(visible=True),
        gr.update(visible=False),
    )


def _delete_chat_ui(sid: str | None):
    chat, state, trace, sid, sessions, dropdown = _delete_chat(sid)
    return (
        gr.update(value=_render_chat_html(chat), visible=False),
        state,
        gr.update(value=trace, visible=False),
        sid,
        sessions,
        dropdown,
        gr.update(visible=True),
        gr.update(visible=False),
    )


def _load_chat_ui(sid: str | None):
    chat, state, trace, sid, sessions = _load_chat(sid)
    has_history = bool(chat)
    return (
        gr.update(value=_render_chat_html(chat), visible=has_history),
        state,
        gr.update(value=trace, visible=has_history),
        sid,
        sessions,
        gr.update(visible=not has_history),
        gr.update(visible=has_history),
    )


def _export_last(history: list[dict[str, str]] | None) -> str:
    history = history or []
    lines = ["# ROCm-FPGA Research Engine Conversation", ""]
    for item in history:
        role = item.get("role", "")
        content = item.get("content", "")
        lines.extend([f"## {role.title()}", "", content, ""])
    return "\n".join(lines).strip() + "\n"


def _model_badge(profile: str) -> str:
    if profile == "32B TP":
        return "32B TP planned · ROCm remote"
    if profile == "14B TP8":
        return "14B TP8 · single request multi-GPU"
    return "14B · ROCm/vLLM ready"


def _refresh_header(profile: str) -> str:
    return f"""
    <div class="topbar">
      <div>
        <h1>ROCm-FPGA Research Engine</h1>
        <p>FPGA/HLS research agent with verifiable retrieval, tool calls, and ROCm model evidence.</p>
      </div>
      <div class="model-pill">{html.escape(_model_badge(profile))}</div>
    </div>
    """


CSS = """
:root {
  --bg: #ffffff;
  --sidebar: #f7f7f8;
  --surface: #ffffff;
  --soft: #f1f1f3;
  --hover: #ececef;
  --border: #e5e5e5;
  --border-strong: #d8d8dc;
  --text: #202123;
  --muted: #6f7178;
  --faint: #9ca0a8;
  --accent: #10a37f;
  --accent-dark: #0d8f70;
  --blue: #2563eb;
  --orange: #d97706;
  --red: #dc2626;
  --radius: 8px;
  --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  --font: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}

html, body, .gradio-container {
  height: 100vh !important;
  margin: 0 !important;
  background: var(--bg) !important;
  color: var(--text) !important;
  font-family: var(--font) !important;
  overflow: hidden !important;
}

footer { display: none !important; }
[style*="display: none"] { display: none !important; }
.gradio-container { max-width: 100% !important; padding: 0 !important; }
.main-row { height: 100vh !important; gap: 0 !important; }
.sidebar {
  width: 320px !important;
  min-width: 300px !important;
  max-width: 340px !important;
  height: 100vh !important;
  overflow-y: auto !important;
  overflow-x: hidden !important;
  background: #f7f7f8;
  border-right: 1px solid var(--border);
  padding: 18px 16px !important;
  box-sizing: border-box;
}
.sidebar > div {
  min-width: 0 !important;
  max-width: 100% !important;
}
.sidebar * {
  box-sizing: border-box;
  min-width: 0;
}
.main-panel {
  height: 100vh !important;
  overflow: hidden !important;
  background: var(--bg);
  padding: 0 !important;
  min-height: 0 !important;
  position: relative !important;
}
.brand {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 4px 2px 18px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 10px;
}
.brand-mark {
  width: 30px;
  height: 30px;
  border-radius: 8px;
  display: grid;
  place-items: center;
  color: white;
  background: var(--text);
  font-weight: 700;
}
.brand h2 { font-size: 15px; line-height: 1.1; margin: 0; }
.brand p { color: var(--muted); font-size: 12px; margin: 2px 0 0; }
.side-title {
  font-size: 11px;
  color: var(--muted);
  letter-spacing: .08em;
  text-transform: uppercase;
  margin-bottom: 8px;
  font-weight: 700;
}
.side-subtitle {
  margin-top: 16px;
  padding-top: 14px;
  border-top: 1px solid var(--border);
}
.sidebar .block,
.sidebar .gr-box,
.sidebar .gr-form,
.sidebar fieldset,
.sidebar .form {
  background: transparent !important;
  border-color: transparent !important;
  box-shadow: none !important;
}
.sidebar label,
.sidebar .wrap label,
.sidebar .gradio-dropdown label,
.sidebar .gradio-radio label,
.sidebar .gradio-checkbox label {
  color: var(--muted) !important;
  font-size: 12px !important;
  font-weight: 500 !important;
}
.sidebar input,
.sidebar textarea,
.sidebar select,
.sidebar .wrap,
.sidebar .input-container {
  background: #fff !important;
  border-color: var(--border) !important;
}
.sidebar .gradio-radio {
  background: transparent !important;
}
.sidebar .gradio-radio .wrap {
  display: grid !important;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 6px !important;
  padding: 0 !important;
  background: transparent !important;
  border: 0 !important;
}
.sidebar .gradio-radio label {
  min-height: 34px !important;
  border: 1px solid var(--border) !important;
  background: #fff !important;
  border-radius: 8px !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  gap: 5px !important;
  padding: 0 8px !important;
  color: var(--text) !important;
}
.sidebar .gradio-radio input[type="radio"] {
  width: 10px !important;
  height: 10px !important;
  accent-color: var(--accent) !important;
}
.sidebar .gradio-dropdown,
.sidebar .gradio-file,
.sidebar .gradio-checkbox {
  margin-top: 4px !important;
}
.sidebar .gradio-dropdown input,
.sidebar .gradio-dropdown .wrap,
.sidebar .gradio-file,
.sidebar textarea {
  border-radius: 8px !important;
}
.sidebar .gr-row {
  gap: 6px !important;
}
.sidebar .gr-button,
.sidebar button {
  min-height: 30px !important;
  border-radius: 8px !important;
  font-size: 13px !important;
  font-weight: 500 !important;
  padding: 6px 10px !important;
  background: #fff !important;
  border: 1px solid var(--border) !important;
  color: var(--text) !important;
}
.sidebar .gradio-file,
.sidebar .sidebar-upload {
  width: 100% !important;
  max-width: 100% !important;
  min-height: 58px !important;
  max-height: 76px !important;
  overflow: hidden !important;
  padding: 6px !important;
  background: #fff !important;
}
.sidebar .gradio-file *,
.sidebar .sidebar-upload * {
  font-size: 12px !important;
  max-width: 100% !important;
}
.sidebar .gradio-file .wrap,
.sidebar .gradio-file [data-testid="file-upload"],
.sidebar .sidebar-upload .wrap,
.sidebar .sidebar-upload [data-testid="file-upload"],
.sidebar .sidebar-upload [data-testid="file-upload-label"],
.sidebar .sidebar-upload .upload-container {
  width: 100% !important;
  max-width: 100% !important;
  min-height: 44px !important;
  max-height: 58px !important;
  margin: 0 !important;
  padding: 4px 6px !important;
  overflow: hidden !important;
}
.sidebar .sidebar-upload [data-testid="file-upload"] {
  border-radius: 8px !important;
  border-color: var(--border) !important;
}
.sidebar .sidebar-upload .icon-wrap,
.sidebar .sidebar-upload svg {
  width: 18px !important;
  height: 18px !important;
  margin: 0 auto 2px !important;
}
.sidebar .sidebar-upload p,
.sidebar .sidebar-upload span {
  line-height: 1.25 !important;
  white-space: normal !important;
  overflow: hidden !important;
  text-overflow: ellipsis !important;
}
.sidebar textarea {
  min-height: 54px !important;
  max-height: 72px !important;
}
.sidebar .side-section:nth-of-type(3) {
  padding-top: 10px !important;
  padding-bottom: 10px !important;
}
.sidebar .gr-button:hover,
.sidebar button:hover {
  background: var(--hover) !important;
  border-color: var(--border-strong) !important;
}
.sidebar button.primary,
.sidebar .primary button,
.sidebar .gradio-button.primary {
  background: var(--accent) !important;
  border-color: var(--accent) !important;
  color: #fff !important;
}
.session-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
  max-height: 190px;
  overflow-y: auto;
  padding-right: 2px;
}
.session-item {
  padding: 8px 9px;
  border-radius: 8px;
  background: transparent;
  border: 1px solid transparent;
}
.session-item.active { background: var(--surface); border-color: var(--border); }
.session-item span {
  display: block;
  font-size: 13px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.session-item small { display: block; margin-top: 3px; color: var(--faint); font-size: 11px; }
.empty-note, .muted-line {
  color: var(--muted);
  font-size: 12px;
  line-height: 1.45;
}
.sidebar .stat-grid {
  margin-top: 2px;
}
.stat-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
}
.stat-grid div {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 8px;
}
.stat-grid b { font-size: 17px; display: block; }
.stat-grid span { color: var(--muted); font-size: 11px; }
.evidence-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 7px 0;
  font-size: 13px;
  border-bottom: 1px solid var(--border);
}
.evidence-row:last-child { border-bottom: none; }
.evidence-row b {
  font-size: 11px;
  padding: 2px 7px;
  border-radius: 999px;
}
.evidence-row b.ok { color: #08745c; background: #e6f6f1; }
.evidence-row b.wait { color: #8a5a00; background: #fff4d6; }

.topbar {
  position: absolute !important;
  left: 0;
  right: 0;
  top: 0;
  height: 68px;
  padding: 12px 28px;
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: space-between;
  box-sizing: border-box;
}
.topbar h1 { margin: 0; font-size: 18px; letter-spacing: 0; }
.topbar p { margin: 3px 0 0; color: var(--muted); font-size: 13px; }
.model-pill {
  border: 1px solid var(--border);
  background: var(--soft);
  border-radius: 999px;
  padding: 7px 12px;
  font-size: 12px;
  color: var(--text);
}
.trace-panel {
  position: absolute !important;
  left: 0;
  right: 0;
  top: 68px;
  height: 56px;
  overflow-y: auto;
  border-bottom: 1px solid var(--border);
  background: #fafafa;
  padding: 6px 28px;
  box-sizing: border-box;
  z-index: 8;
}
.welcome-panel {
  position: absolute !important;
  left: 0;
  right: 0;
  top: 68px;
  bottom: 0;
  min-height: 0 !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  padding: 32px 28px !important;
  box-sizing: border-box;
}
.welcome-inner {
  width: min(900px, 100%);
  margin: 0 auto;
}
.welcome-title {
  text-align: center;
  margin-bottom: 18px;
}
.welcome-title h2 {
  margin: 0 0 8px;
  font-size: 28px;
  font-weight: 650;
  letter-spacing: 0;
}
.welcome-title p {
  margin: 0;
  color: var(--muted);
  font-size: 14px;
}
.welcome-panel .quick-row {
  display: grid !important;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  justify-content: stretch;
  max-height: none;
  max-width: 720px;
  margin: 0 auto 14px;
  gap: 8px;
}
.welcome-panel .quick-row > div {
  min-width: 0 !important;
}
.welcome-panel .quick-row button {
  width: 100% !important;
  min-height: 46px !important;
  height: 46px !important;
  padding: 7px 10px !important;
  text-align: left !important;
  white-space: normal !important;
  line-height: 1.35 !important;
  overflow: hidden !important;
  display: block !important;
}
.welcome-panel .quick-row button span {
  display: -webkit-box !important;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
}
.welcome-panel .composer-row {
  max-width: 720px;
  grid-template-columns: minmax(0, 1fr) 88px !important;
}
.trace-empty { color: var(--muted); font-size: 13px; padding-top: 10px; text-align: center; }
.trace-row {
  display: grid;
  grid-template-columns: 74px minmax(0, 1fr) 170px 92px;
  gap: 10px;
  align-items: center;
  padding: 4px 0;
  border-bottom: 1px solid #eeeeee;
  font-size: 12px;
}
.trace-row:last-child { border-bottom: none; }
.trace-time, .trace-model, .trace-status { color: var(--muted); font-family: var(--mono); }
.trace-body b { display: block; font-size: 13px; color: var(--text); font-family: var(--font); }
.trace-body span { display: block; color: var(--muted); overflow: hidden; white-space: nowrap; text-overflow: ellipsis; }
.trace-row.run .trace-status { color: var(--blue); }
.trace-row.done .trace-status { color: var(--accent-dark); }
.trace-status small { display: block; color: var(--faint); }

.chat-area {
  position: absolute !important;
  left: 0;
  right: 0;
  top: 124px;
  bottom: 112px;
  min-height: 0 !important;
  height: auto !important;
  overflow: hidden !important;
}
.chat-area,
.chat-area > div,
.chat-area .wrap,
.chat-area [data-testid="chatbot"],
.chat-area .bubble-wrap {
  min-height: 0 !important;
  max-height: 100% !important;
}
.chat-area [data-testid="chatbot"],
.chat-area .bubble-wrap,
.chat-area .message-wrap {
  overflow-y: auto !important;
}
.chat-area .message {
  max-width: 900px !important;
}
.chat-html-panel {
  position: absolute !important;
  left: 0;
  right: 0;
  top: 124px;
  bottom: 112px;
  overflow-y: auto !important;
  padding: 24px 28px !important;
  box-sizing: border-box;
  background: var(--bg);
}
.chat-html-scroll {
  width: min(900px, 100%);
  margin: 0 auto;
  display: flex;
  flex-direction: column;
  gap: 18px;
}
.chat-msg {
  display: flex;
  gap: 12px;
  align-items: flex-start;
}
.chat-msg.user {
  justify-content: flex-end;
}
.chat-msg.user .chat-avatar {
  display: none;
}
.chat-avatar {
  width: 28px;
  height: 28px;
  border-radius: 7px;
  background: var(--text);
  color: white;
  display: flex;
  align-items: center;
  justify-content: center;
  font-weight: 700;
  flex: 0 0 28px;
}
.chat-card {
  max-width: min(780px, 88%);
  border-radius: 8px;
  padding: 12px 14px;
  background: transparent;
  color: var(--text);
}
.chat-msg.user .chat-card {
  background: var(--soft);
}
.chat-label {
  font-size: 12px;
  color: var(--muted);
  margin-bottom: 4px;
}
.chat-body {
  font-size: 15px;
  line-height: 1.65;
}
.chat-body p {
  margin: 0 0 10px;
}
.chat-body h3,
.chat-body h4 {
  margin: 16px 0 8px;
}
.chat-body ul {
  margin: 8px 0 12px 20px;
  padding: 0;
}
.chat-body pre {
  background: #f7f7f8;
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px;
  overflow-x: auto;
}
.chat-body code {
  font-family: var(--mono);
  font-size: 13px;
}
.chat-area .wrap, .chat-area .bubble-wrap {
  max-width: 900px !important;
}
.chat-area .message {
  font-size: 15px !important;
  line-height: 1.65 !important;
}
.chat-area pre {
  border-radius: 8px !important;
  border: 1px solid var(--border) !important;
}
.composer {
  position: absolute !important;
  left: 0;
  right: 0;
  bottom: 0;
  height: 112px;
  border-top: 1px solid var(--border);
  padding: 14px 28px 16px;
  box-sizing: border-box;
  background: var(--bg);
  position: relative;
  z-index: 20;
}
.composer-row {
  max-width: 900px;
  margin: 0 auto;
  display: grid !important;
  grid-template-columns: minmax(0, 1fr) 88px 76px;
  gap: 10px !important;
  align-items: end;
}
.quick-row {
  max-width: 900px;
  margin: 0 auto 6px;
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
  max-height: 30px;
  overflow: hidden;
}
.quick-row button {
  border-radius: 7px !important;
  font-size: 12px !important;
  padding: 4px 8px !important;
  min-height: 28px !important;
  line-height: 18px !important;
  background: var(--surface) !important;
  border-color: var(--border) !important;
  color: var(--muted) !important;
}
.quick-row button:hover {
  background: var(--hover) !important;
  color: var(--text) !important;
}
button.primary, .send-btn {
  background: var(--accent) !important;
  border-color: var(--accent) !important;
  color: white !important;
}
button.primary:hover, .send-btn:hover {
  background: var(--accent-dark) !important;
}
.gr-button, button {
  border-radius: 8px !important;
}
textarea, input, select {
  border-radius: 8px !important;
}
.export-box textarea {
  font-family: var(--mono) !important;
  font-size: 12px !important;
}
"""


def create_ui() -> gr.Blocks:
    _load_sessions()
    initial_sid = ""
    initial_history: list[dict[str, str]] = []

    with gr.Blocks(title="ROCm-FPGA Research Engine") as demo:
        chat_state = gr.State(initial_history)
        sid_state = gr.State(initial_sid)

        with gr.Row(elem_classes=["main-row"]):
            with gr.Column(elem_classes=["sidebar"]):
                gr.HTML(
                    """
                    <div class="brand">
                      <div class="brand-mark">R</div>
                      <div><h2>ROCm-FPGA</h2><p>Research Engine</p></div>
                    </div>
                    """
                )
                gr.HTML('<div class="side-title">Model</div>')
                model_profile = gr.Radio(
                    ["14B", "14B TP8", "32B TP"],
                    value="14B",
                    label="",
                    show_label=False,
                )
                force_tool = gr.Dropdown(
                    choices=FORCE_TOOL_CHOICES,
                    value="",
                    label="Tool route",
                    interactive=True,
                )

                gr.HTML('<div class="side-title side-subtitle">Knowledge Intake</div>')
                upload_files = gr.File(
                    label="Upload",
                    file_count="multiple",
                    height=64,
                    elem_classes=["sidebar-upload"],
                    file_types=[
                        ".pdf", ".md", ".txt", ".json", ".jsonl", ".yaml", ".yml",
                        ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".tcl", ".py",
                        ".v", ".sv", ".rpt", ".log",
                    ],
                )
                doc_type = gr.Dropdown(
                    ["auto", "paper", "manual", "code", "rocm_doc", "error_pattern", "markdown"],
                    value="auto",
                    label="Doc type",
                )
                ingest_target = gr.Radio(
                    [("Processed corpus", "processed"), ("Live Chroma", "chroma"), ("Both", "both")],
                    value="processed",
                    label="Target",
                )
                build_index = gr.Checkbox(value=True, label="Build lexical indexes")
                ingest_btn = gr.Button("Ingest", variant="primary")
                upload_status = gr.Textbox(label="Status", lines=3, interactive=False)

                gr.HTML('<div class="side-title side-subtitle">Chats</div>')
                with gr.Row():
                    new_btn = gr.Button("New", variant="secondary", size="sm")
                    clear_btn = gr.Button("Clear", variant="secondary", size="sm")
                    delete_btn = gr.Button("Delete", variant="secondary", size="sm")
                session_dropdown = gr.Dropdown(
                    choices=_session_choices(),
                    value=initial_sid or None,
                    label="Saved chats",
                    interactive=True,
                )
                session_list = gr.HTML(_render_session_list(initial_sid), elem_classes=["session-list"])

                gr.HTML('<div class="side-title side-subtitle">Knowledge Base</div>')
                kb_stats = gr.HTML(_render_kb_stats())
                refresh_btn = gr.Button("Refresh", variant="secondary", size="sm")

                gr.HTML('<div class="side-title side-subtitle">ROCm Evidence</div>')
                evidence_status = gr.HTML(_render_evidence_status())

            with gr.Column(elem_classes=["main-panel"]):
                header = gr.HTML(_refresh_header("14B"))
                trace_view = gr.HTML(_render_trace([]), elem_classes=["trace-panel"], visible=bool(initial_history))
                with gr.Column(visible=not bool(initial_history), elem_classes=["welcome-panel"]) as welcome_panel:
                    with gr.Column(elem_classes=["welcome-inner"]):
                        gr.HTML(
                            """
                            <div class="welcome-title">
                              <h2>How can I help with FPGA/HLS today?</h2>
                              <p>Ask for paper evidence, HLS code, pragma diagnosis, or ROCm experiment interpretation.</p>
                            </div>
                            """
                        )
                        with gr.Row(elem_classes=["quick-row"]):
                            quick_buttons = [gr.Button(prompt, variant="secondary", size="sm") for prompt in QUICK_PROMPTS]
                        with gr.Row(elem_classes=["composer-row"]):
                            center_msg = gr.Textbox(
                                label="",
                                show_label=False,
                                placeholder="Ask about FPGA/HLS papers, manuals, code, synthesis errors, or ROCm experiments...",
                                lines=1,
                                max_lines=4,
                                container=False,
                            )
                            center_send_btn = gr.Button("Send", variant="primary", elem_classes=["send-btn"])
                chat_view = gr.HTML(
                    _render_chat_html(initial_history),
                    elem_classes=["chat-html-panel"],
                    visible=bool(initial_history),
                )
                with gr.Column(elem_classes=["composer"], visible=bool(initial_history)) as bottom_composer:
                    with gr.Row(elem_classes=["composer-row"]):
                        msg = gr.Textbox(
                            label="",
                            show_label=False,
                            placeholder="Ask about FPGA/HLS papers, manuals, code, synthesis errors, or ROCm experiments...",
                            lines=1,
                            max_lines=4,
                            container=False,
                        )
                        send_btn = gr.Button("Send", variant="primary", elem_classes=["send-btn"])
                        stop_btn = gr.Button("Stop", variant="secondary")

                export_md = gr.Textbox(label="Export", visible=False, lines=12, elem_classes=["export-box"])

        send_event = send_btn.click(
            _run_chat_ui,
            inputs=[msg, chat_state, sid_state, force_tool, model_profile],
            outputs=[
                chat_view,
                chat_state,
                trace_view,
                center_msg,
                msg,
                sid_state,
                session_list,
                session_dropdown,
                welcome_panel,
                bottom_composer,
            ],
            show_progress="hidden",
        )
        submit_event = msg.submit(
            _run_chat_ui,
            inputs=[msg, chat_state, sid_state, force_tool, model_profile],
            outputs=[
                chat_view,
                chat_state,
                trace_view,
                center_msg,
                msg,
                sid_state,
                session_list,
                session_dropdown,
                welcome_panel,
                bottom_composer,
            ],
            show_progress="hidden",
        )
        center_send_event = center_send_btn.click(
            _run_chat_ui,
            inputs=[center_msg, chat_state, sid_state, force_tool, model_profile],
            outputs=[
                chat_view,
                chat_state,
                trace_view,
                center_msg,
                msg,
                sid_state,
                session_list,
                session_dropdown,
                welcome_panel,
                bottom_composer,
            ],
            show_progress="hidden",
        )
        center_submit_event = center_msg.submit(
            _run_chat_ui,
            inputs=[center_msg, chat_state, sid_state, force_tool, model_profile],
            outputs=[
                chat_view,
                chat_state,
                trace_view,
                center_msg,
                msg,
                sid_state,
                session_list,
                session_dropdown,
                welcome_panel,
                bottom_composer,
            ],
            show_progress="hidden",
        )

        quick_events = []
        for button, prompt in zip(quick_buttons, QUICK_PROMPTS):
            def _quick(history, sid, ft, profile, prompt=prompt):
                yield from _run_chat_ui(prompt, history, sid, ft, profile)

            quick_events.append(
                button.click(
                    _quick,
                    inputs=[chat_state, sid_state, force_tool, model_profile],
                    outputs=[
                        chat_view,
                        chat_state,
                        trace_view,
                        center_msg,
                        msg,
                        sid_state,
                        session_list,
                        session_dropdown,
                        welcome_panel,
                        bottom_composer,
                    ],
                    show_progress="hidden",
                )
            )

        stop_btn.click(fn=None, inputs=None, outputs=None, cancels=[send_event, submit_event, center_send_event, center_submit_event] + quick_events)
        model_profile.change(_refresh_header, inputs=[model_profile], outputs=[header], show_progress="hidden")

        new_btn.click(
            _new_chat_ui,
            outputs=[chat_view, chat_state, trace_view, sid_state, session_list, session_dropdown, welcome_panel, bottom_composer],
            show_progress="hidden",
        )
        clear_btn.click(
            _clear_chat_ui,
            inputs=[sid_state],
            outputs=[chat_view, chat_state, trace_view, sid_state, session_list, session_dropdown, welcome_panel, bottom_composer],
            show_progress="hidden",
        )
        delete_btn.click(
            _delete_chat_ui,
            inputs=[sid_state],
            outputs=[chat_view, chat_state, trace_view, sid_state, session_list, session_dropdown, welcome_panel, bottom_composer],
            show_progress="hidden",
        )
        session_dropdown.change(
            _load_chat_ui,
            inputs=[session_dropdown],
            outputs=[chat_view, chat_state, trace_view, sid_state, session_list, welcome_panel, bottom_composer],
            show_progress="hidden",
        )
        ingest_btn.click(
            _handle_upload,
            inputs=[upload_files, doc_type, ingest_target, build_index],
            outputs=[upload_status, kb_stats, evidence_status],
            show_progress="full",
        )
        refresh_btn.click(
            lambda: (_render_kb_stats(), _render_evidence_status()),
            outputs=[kb_stats, evidence_status],
            show_progress="hidden",
        )
        export_md.change(lambda x: x, inputs=[export_md], outputs=[export_md], show_progress="hidden")

    return demo


if __name__ == "__main__":
    create_ui().launch(
        server_name=os.environ.get("UI_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.environ.get("UI_SERVER_PORT", "7860")),
        share=False,
        show_error=True,
        css=CSS,
    )
