from src.kb_ingest.detect_type import detect_doc_type


def test_doc_type_detector():
    assert detect_doc_type("data/docs/ug1399-vitis-hls.pdf") == "manual"
    assert detect_doc_type("data/papers/example.pdf") == "paper"
    assert detect_doc_type("foo/kernel.cpp") == "code"
    assert detect_doc_type("data/raw/error_patterns/hls.yaml") == "error_pattern"

