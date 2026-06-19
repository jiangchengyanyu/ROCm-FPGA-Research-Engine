"""Update the paper knowledge base from recent public sources.

Examples:
    python scripts/update_knowledge.py --list
    python scripts/update_knowledge.py --max 2 --days 180
    python scripts/update_knowledge.py --max 2 --days 180 --ingest
"""

import argparse
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag.auto_update import KnowledgeUpdater, load_keywords


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-update FPGA Knowledge Agent papers")
    parser.add_argument("--keywords-file", default="config/paper_keywords.txt",
                        help="Keyword file, one search phrase per line")
    parser.add_argument("--keyword", action="append", default=[],
                        help="Extra search keyword. Can be passed multiple times.")
    parser.add_argument("--max", type=int, default=3,
                        help="Max ArXiv results per keyword")
    parser.add_argument("--max-keywords", type=int, default=5,
                        help="Limit keyword count for a fast demo run")
    parser.add_argument("--days", type=int, default=180,
                        help="Only keep papers updated within the last N days")
    parser.add_argument("--no-download", action="store_true",
                        help="Only discover candidates; do not download PDFs")
    parser.add_argument("--ingest", action="store_true",
                        help="Ingest newly downloaded PDFs into ChromaDB")
    parser.add_argument("--list", action="store_true",
                        help="Discovery-only mode: do not download or ingest")
    parser.add_argument("--mode", choices=["discover_only", "download_only", "ingest"], default=None,
                        help="Explicit update mode")
    args = parser.parse_args()

    keywords = load_keywords(args.keywords_file)
    if args.keyword:
        keywords.extend(args.keyword)
    if args.max_keywords and args.max_keywords > 0:
        keywords = keywords[:args.max_keywords]

    updater = KnowledgeUpdater()
    print(f"Running update with {len(keywords)} keywords, max={args.max}, days={args.days}")
    for kw in keywords:
        print(f"  - {kw}")
    report = updater.update(
        keywords=keywords,
        max_per_keyword=args.max,
        days_back=args.days,
        download=not args.no_download and not args.list,
        ingest=args.ingest and not args.list and not args.no_download,
        mode=args.mode or ("discover_only" if args.list else None),
    )
    print(report.to_markdown(limit=20))
    print(f"\nReport saved to: {updater.report_path}")


if __name__ == "__main__":
    main()
