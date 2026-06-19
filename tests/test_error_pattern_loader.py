from src.kb_ingest.loaders.error_pattern_loader import load_error_patterns


def test_builtin_error_patterns_load():
    patterns = load_error_patterns(None)
    assert any("header" in p.tags for p in patterns)

