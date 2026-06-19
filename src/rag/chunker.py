"""Document chunking strategies for different content types."""

import re
from enum import Enum
from dataclasses import dataclass


class ChunkStrategy(Enum):
    SEMANTIC = "semantic"
    CODE = "code"
    FIXED_SIZE = "fixed_size"


@dataclass
class Chunk:
    text: str
    metadata: dict
    chunk_index: int


# ── Token estimation ───────────────────────────────────────────

def estimate_tokens(text: str) -> int:
    """Rough token count for mixed Chinese/English text.

    Chinese: ~1.5 tokens per character
    English: ~1.3 tokens per word
    This is an approximation; actual tokens depend on the tokenizer.
    """
    chinese_chars = len(re.findall(r"[一-鿿]", text))
    english_words = len(re.findall(r"[a-zA-Z]+", text))
    other = len(text) - chinese_chars - len(re.findall(r"[a-zA-Z]", text))
    return int(chinese_chars * 1.5 + english_words * 1.3 + other * 0.5)


# ── Semantic chunking (for papers and documents) ───────────────

def _split_by_headings(text: str) -> list[tuple[str, str]]:
    """Split text into (heading, body) sections by markdown-style headings."""
    heading_pattern = re.compile(r"^(#{1,4})\s+(.+)$", re.MULTILINE)
    matches = list(heading_pattern.finditer(text))

    if not matches:
        return [("", text.strip())]

    sections = []
    for i, match in enumerate(matches):
        heading = f"{match.group(1)} {match.group(2)}"
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        sections.append((heading, body))

    return sections


def _chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split plain text into overlapping chunks by token count.

    Uses paragraph boundaries first, then falls back to fixed-size splitting.
    """
    paragraphs = re.split(r"\n\s*\n", text)
    chunks = []
    current = ""
    current_tokens = 0

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        para_tokens = estimate_tokens(para)

        # If a single paragraph exceeds chunk_size, split it by sentences
        if para_tokens > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
                current_tokens = 0
            sentences = re.split(r"(?<=[。！？.!?])\s*", para)
            for sent in sentences:
                sent = sent.strip()
                if not sent:
                    continue
                sent_tokens = estimate_tokens(sent)
                if current_tokens + sent_tokens > chunk_size:
                    if current:
                        chunks.append(current.strip())
                    # Keep overlap: use last `overlap` tokens as prefix for next chunk
                    if overlap > 0 and current:
                        overlap_text = current[-int(overlap * 1.5):]
                        current = overlap_text + " " + sent
                        current_tokens = estimate_tokens(current)
                    else:
                        current = sent
                        current_tokens = sent_tokens
                else:
                    current = (current + " " + sent).strip() if current else sent
                    current_tokens = estimate_tokens(current)
        elif current_tokens + para_tokens > chunk_size:
            chunks.append(current.strip())
            current = para
            current_tokens = para_tokens
        else:
            current = (current + "\n\n" + para).strip() if current else para
            current_tokens = estimate_tokens(current)

    if current.strip():
        chunks.append(current.strip())

    return chunks if chunks else [text]


def semantic_chunk(text: str, chunk_size: int = 512, overlap: int = 64) -> list[Chunk]:
    """Chunk by sections/headings first, then sub-chunk within sections."""
    sections = _split_by_headings(text)
    chunks = []
    idx = 0

    for heading, body in sections:
        body_chunks = _chunk_text(body, chunk_size, overlap)
        for bc in body_chunks:
            full_text = f"{heading}\n\n{bc}" if heading else bc
            chunks.append(Chunk(
                text=full_text,
                metadata={"heading": heading},
                chunk_index=idx,
            ))
            idx += 1

    return chunks


# ── Code chunking ──────────────────────────────────────────────

def _split_code_by_functions(code: str, language: str = "hls") -> list[str]:
    """Split C/C++/HLS code by function boundaries using regex.

    This is a simplified approach. For production, use tree-sitter for AST-level parsing.
    """
    # Match function definitions: return_type func_name(params) {
    func_pattern = re.compile(
        r"(?:^|\n)((?:\s*(?:static|inline|extern|virtual|const)\s+)*"
        r"\s*[\w:<>&\s\*]+\s+"              # return type
        r"\w+\s*"                            # function name
        r"\([^)]*\)\s*"                      # parameters
        r"(?:const\s*)?"
        r"\{)",                              # opening brace
        re.MULTILINE,
    )

    matches = list(func_pattern.finditer(code))
    if not matches:
        return [code.strip()]

    # Extract the portion before the first function (includes, using, etc.)
    prologue = code[:matches[0].start()].strip()

    parts = []
    if prologue:
        parts.append(prologue)

    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(code)
        parts.append(code[start:end].strip())

    return parts


def code_chunk(code: str, language: str = "hls") -> list[Chunk]:
    """Chunk code by function/block boundaries."""
    parts = _split_code_by_functions(code, language)
    chunks = []
    idx = 0

    for part in parts:
        if not part.strip():
            continue

        # If a single function is very long (>200 lines), split it
        lines = part.split("\n")
        if len(lines) > 200:
            for j in range(0, len(lines), 200):
                sub = "\n".join(lines[j:j + 200])
                chunks.append(Chunk(text=sub, metadata={}, chunk_index=idx))
                idx += 1
        else:
            chunks.append(Chunk(text=part, metadata={}, chunk_index=idx))
            idx += 1

    return chunks if chunks else [Chunk(text=code.strip(), metadata={}, chunk_index=0)]


# ── Fixed-size chunking ────────────────────────────────────────

def fixed_size_chunk(text: str, chunk_size: int = 512, overlap: int = 64) -> list[Chunk]:
    """Fallback: fixed-size token-based chunking without semantic awareness."""
    raw_chunks = _chunk_text(text, chunk_size, overlap)
    return [
        Chunk(text=c, metadata={}, chunk_index=i)
        for i, c in enumerate(raw_chunks)
    ]


# ── Public API ─────────────────────────────────────────────────

def chunk_document(
    content: str,
    strategy: ChunkStrategy,
    chunk_size: int = 512,
    overlap: int = 64,
    language: str = "hls",
) -> list[Chunk]:
    """Split document into chunks according to the chosen strategy.

    Args:
        content: Raw text content of the document.
        strategy: Chunking strategy (semantic, code, or fixed_size).
        chunk_size: Target chunk size in approximate tokens.
        overlap: Overlap between consecutive chunks in approximate tokens.
        language: Code language hint, used when strategy is CODE.

    Returns:
        List of Chunk objects.
    """
    if not content.strip():
        return []

    if strategy == ChunkStrategy.SEMANTIC:
        return semantic_chunk(content, chunk_size, overlap)
    elif strategy == ChunkStrategy.CODE:
        return code_chunk(content, language)
    elif strategy == ChunkStrategy.FIXED_SIZE:
        return fixed_size_chunk(content, chunk_size, overlap)
    else:
        raise ValueError(f"Unknown chunk strategy: {strategy}")
