from src.retrieval.evidence_pack import EvidenceItem, EvidencePack


def test_evidence_pack_serialization():
    pack = EvidencePack(query="q", task_type="code_example_query")
    pack.official_rules.append(EvidenceItem(content="rule", source="UG1399", evidence_type="official_rule"))
    data = pack.to_dict()
    assert data["official_rules"][0]["source"] == "UG1399"
    assert pack.counts()["num_official_rules"] == 1

