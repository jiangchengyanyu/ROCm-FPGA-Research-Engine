"""Dense index placeholder.

The P1 local path writes processed JSONL and lightweight indexes. Dense Chroma
building is connected later through the existing src.rag ingestion stack to
avoid model-download risk during local refactoring.
"""

from __future__ import annotations


def build_dense_index(*args, **kwargs):
    raise NotImplementedError("Dense index build is deferred to the existing Chroma ingestion path.")

