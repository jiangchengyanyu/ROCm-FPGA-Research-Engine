from src.verifier.hls_rule_checker import HLSRuleChecker


def test_verifier_accepts_simple_hls_code():
    code = """
void top(float* a, float* b, int n) {
    for (int i = 0; i < n; ++i) {
#pragma HLS PIPELINE II=1
        b[i] = a[i];
    }
}
"""
    report = HLSRuleChecker(enable_compile=False).verify(code)
    assert report.passed is True
    assert report.to_dict()["checks"][0]["name"] == "hls_lint"

