from src.kb_ingest.chunkers.error_chunker import chunk_error_pattern
from src.kb_ingest.loaders.error_pattern_loader import load_error_patterns
from src.kb_ingest.manifest import write_jsonl
from src.kb_ingest.retrieval.evidence_pack_builder import ProcessedEvidencePackBuilder


def test_evidence_pack_builder_groups_errors(tmp_path):
    patterns = load_error_patterns(None)[:2]
    chunks = [chunk_error_pattern(p, "doc_builtin") for p in patterns]
    write_jsonl(tmp_path / "chunks.jsonl", chunks)
    pack = ProcessedEvidencePackBuilder(tmp_path).build("unknown ap_uint type")
    assert pack.error_patterns
