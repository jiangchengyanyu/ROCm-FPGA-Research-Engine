"""Test IngestionManager hot add/delete."""
import asyncio, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag.ingestion import IngestionManager


async def test():
    mgr = IngestionManager()

    # Test 1: Stats before
    print("=== Stats (before) ===")
    for s in mgr.stats():
        print(f"  {s.name}: {s.chunk_count} chunks, {s.file_count} files")

    # Test 2: Add raw text
    print("\n=== Add text ===")
    result = await mgr.add_text(
        text="#pragma HLS PIPELINE II=1 rewind\nfor (int i = 0; i < N; i++) {\n    C[i] = A[i] * B[i];\n}",
        metadata={
            "source_file": "test_pipeline_example.cpp",
            "doc_type": "code",
            "language": "hls",
            "title": "Pipeline Rewind Example",
        },
        collection_name="fpga_code",
    )
    print(f"  success={result.success}, chunks={result.chunks}, skipped={result.skipped}, error={result.error}")

    # Test 3: Stats after add
    print("\n=== Stats (after add) ===")
    for s in mgr.stats():
        print(f"  {s.name}: {s.chunk_count} chunks, {s.file_count} files")

    # Test 4: Add same text again (should skip)
    print("\n=== Add same text again (should skip) ===")
    result2 = await mgr.add_text(
        text="#pragma HLS PIPELINE II=1 rewind\nfor (int i = 0; i < N; i++) {\n    C[i] = A[i] * B[i];\n}",
        metadata={"source_file": "test_pipeline_example.cpp", "doc_type": "code", "language": "hls"},
        collection_name="fpga_code",
    )
    print(f"  success={result2.success}, chunks={result2.chunks}, skipped={result2.skipped}")

    # Test 5: Delete
    print("\n=== Delete test file ===")
    removed = await mgr.delete("test_pipeline_example.cpp", "fpga_code")
    print(f"  removed: {removed}")

    # Test 6: Stats after delete
    print("\n=== Stats (after delete) ===")
    for s in mgr.stats():
        print(f"  {s.name}: {s.chunk_count} chunks, {s.file_count} files")

    print("\n=== All tests complete ===")

asyncio.run(test())
