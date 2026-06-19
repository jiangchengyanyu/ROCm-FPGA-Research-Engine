"""ColBERT-style MaxSim reference implementation.

The PyTorch implementation is intentionally simple and portable. It acts as a
remote ROCm benchmark baseline and as the correctness reference for an optional
HIP kernel prototype.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class MaxSimResult:
    backend: str
    batch_docs: int
    query_tokens: int
    doc_tokens: int
    dim: int
    dtype: str
    device: str
    elapsed_ms: float
    pairs_per_second: float
    tokens_compared: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def maxsim_torch(query, docs):
    """Compute MaxSim scores.

    Args:
        query: Tensor shaped [Q, D].
        docs: Tensor shaped [N, T, D].

    Returns:
        Tensor shaped [N], where each score is sum_q max_t dot(q, d_t).
    """
    import torch

    if query.dim() != 2:
        raise ValueError("query must have shape [Q, D]")
    if docs.dim() != 3:
        raise ValueError("docs must have shape [N, T, D]")
    if query.shape[-1] != docs.shape[-1]:
        raise ValueError("query and docs must share embedding dim")
    sim = torch.einsum("qd,ntd->nqt", query, docs)
    return sim.max(dim=-1).values.sum(dim=-1)


def benchmark_torch(
    batch_docs: int = 128,
    query_tokens: int = 32,
    doc_tokens: int = 180,
    dim: int = 128,
    dtype: str = "float16",
    device: str = "auto",
    warmup: int = 3,
    iters: int = 10,
    seed: int = 20260613,
) -> tuple[MaxSimResult, list[float]]:
    """Benchmark the PyTorch MaxSim baseline."""
    import torch

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = getattr(torch, dtype)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    query = torch.randn(query_tokens, dim, generator=generator, dtype=torch.float32).to(device=device, dtype=torch_dtype)
    docs = torch.randn(batch_docs, doc_tokens, dim, generator=generator, dtype=torch.float32).to(device=device, dtype=torch_dtype)

    for _ in range(warmup):
        scores = maxsim_torch(query, docs)
        if device != "cpu":
            torch.cuda.synchronize()
    timings = []
    for _ in range(iters):
        start = time.perf_counter()
        scores = maxsim_torch(query, docs)
        if device != "cpu":
            torch.cuda.synchronize()
        timings.append((time.perf_counter() - start) * 1000.0)
    # Keep scores live until timing completes.
    _ = float(scores[0].detach().cpu()) if scores.numel() else 0.0
    mean_ms = sum(timings) / max(len(timings), 1)
    pairs_per_second = (batch_docs * 1000.0) / mean_ms if mean_ms > 0 else 0.0
    tokens_compared = batch_docs * query_tokens * doc_tokens
    return MaxSimResult(
        backend="torch",
        batch_docs=batch_docs,
        query_tokens=query_tokens,
        doc_tokens=doc_tokens,
        dim=dim,
        dtype=dtype,
        device=str(device),
        elapsed_ms=round(mean_ms, 4),
        pairs_per_second=round(pairs_per_second, 4),
        tokens_compared=tokens_compared,
    ), timings

