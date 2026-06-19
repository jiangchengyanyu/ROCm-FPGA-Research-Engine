"""Extract lightweight HLS rules from manual chunks."""

from __future__ import annotations

from src.kb_ingest.schemas import ChunkRecord, HLSRuleRecord, stable_id


RULE_TYPES = {
    "PIPELINE": "pipeline",
    "UNROLL": "loop",
    "ARRAY_PARTITION": "memory",
    "DATAFLOW": "dataflow",
    "INTERFACE": "interface",
    "m_axi": "interface",
    "axis": "interface",
    "hls_stream": "stream",
    "ap_uint": "type",
}


def extract_hls_rules(chunks: list[ChunkRecord]) -> list[HLSRuleRecord]:
    rules: list[HLSRuleRecord] = []
    for chunk in chunks:
        if chunk.evidence_level not in {"official_rule", "official_example"}:
            continue
        for tag in chunk.tags:
            if tag not in RULE_TYPES:
                continue
            rules.append(HLSRuleRecord(
                rule_id=stable_id("rule", chunk.chunk_id, tag),
                source_chunk_id=chunk.chunk_id,
                rule_type=RULE_TYPES[tag],
                rule_name=tag,
                condition="Refer to the source chunk context.",
                recommendation=chunk.text[:600],
                anti_patterns=[],
                examples=[chunk.text[:600]] if chunk.evidence_level == "official_example" else [],
                evidence_level="official_example" if chunk.evidence_level == "official_example" else "official_rule",
            ))
    return rules

