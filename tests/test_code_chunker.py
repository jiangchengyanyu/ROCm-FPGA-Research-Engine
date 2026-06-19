from src.kb_ingest.chunkers.code_chunker import chunk_code
from src.kb_ingest.loaders.pdf_loader import LoadedDocument, LoadedPage


def test_code_chunker_extracts_symbol_and_pragma():
    doc = LoadedDocument(
        path="kernel.cpp",
        title="kernel.cpp",
        pages=[LoadedPage(page=1, text="""
void top(float* a, float* b, int n) {
  for (int i = 0; i < n; ++i) {
#pragma HLS PIPELINE II=1
    b[i] = a[i];
  }
}
""")],
        metadata={},
    )
    chunks, units = chunk_code(doc, "doc_code")
    assert units[0].symbol_name == "top"
    assert "PIPELINE" in units[0].pragmas
    assert chunks[0].evidence_level == "code_example"

