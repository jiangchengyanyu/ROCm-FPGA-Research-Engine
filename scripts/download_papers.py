"""Semi-automated paper downloader from ArXiv.

Usage:
    python scripts/download_papers.py --keyword "FPGA Vision Transformer accelerator" --max 10
    python scripts/download_papers.py --keywords-file config/paper_keywords.txt --max 50
    python scripts/download_papers.py --list --keyword "FPGA ViT" --max 5   # list only, don't download
"""

import argparse
import json
import sys
import time
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ArXiv API endpoint (no auth needed, but rate-limited to ~1 req/3s)
ARXIV_API = "http://export.arxiv.org/api/query"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PAPERS_DIR = DATA_DIR / "papers"
INDEX_PATH = PAPERS_DIR / "papers_index.json"


def search_arxiv(keyword: str, max_results: int = 10, start: int = 0) -> list[dict]:
    """Search ArXiv and return metadata list. Uses urllib to avoid extra deps."""
    import urllib.request
    import urllib.parse
    import xml.etree.ElementTree as ET

    params = urllib.parse.urlencode({
        "search_query": f"all:{keyword}",
        "start": start,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    })
    url = f"{ARXIV_API}?{params}"

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "FPGA-Knowledge-Agent/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
    except Exception as e:
        print(f"[ERROR] ArXiv API request failed: {e}")
        return []

    ns = {
        "atom": "http://www.w3.org/2005/Atom",
        "arxiv": "http://arxiv.org/schemas/atom",
    }

    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        print("[ERROR] Failed to parse ArXiv response")
        return []

    papers = []
    for entry in root.findall("atom:entry", ns):
        title_el = entry.find("atom:title", ns)
        title = title_el.text.strip().replace("\n", " ") if title_el is not None else "Unknown"

        authors = [
            a.find("atom:name", ns).text
            for a in entry.findall("atom:author", ns)
            if a.find("atom:name", ns) is not None
        ]

        summary_el = entry.find("atom:summary", ns)
        summary = summary_el.text.strip().replace("\n", " ") if summary_el is not None else ""

        id_text = ""
        id_el = entry.find("atom:id", ns)
        if id_el is not None and id_el.text:
            id_text = id_el.text
        arxiv_id = id_text.split("/abs/")[-1] if "/abs/" in id_text else id_text

        published_el = entry.find("atom:published", ns)
        year = ""
        if published_el is not None and published_el.text:
            year = published_el.text[:4]

        papers.append({
            "title": title,
            "authors": authors,
            "year": year,
            "arxiv_id": arxiv_id,
            "summary": summary[:300],
            "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}.pdf",
            "source": "arxiv",
        })

    return papers


def load_index() -> list[dict]:
    try:
        with open(INDEX_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def save_index(index: list[dict]) -> None:
    PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    with open(INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2, ensure_ascii=False)


def download_pdf(url: str, dest: str) -> bool:
    """Download a PDF file. Returns True on success."""
    import urllib.request

    # Be polite to ArXiv
    time.sleep(1)

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "FPGA-Knowledge-Agent/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            content = resp.read()
        with open(dest, "wb") as f:
            f.write(content)
        return len(content) > 10000  # sanity check: real PDF > 10KB
    except Exception as e:
        print(f"    Download failed: {e}")
        return False


def sanitize_filename(title: str) -> str:
    """Convert paper title to a safe filename."""
    import re
    name = re.sub(r'[<>:"/\\|?*]', "", title)
    name = re.sub(r"\s+", "_", name)
    return name[:80]


def download_keyword(keyword: str, max_results: int, list_only: bool = False) -> int:
    """Search a keyword and download matching papers."""
    print(f"\n[KEYWORD] {keyword}")
    papers = search_arxiv(keyword, max_results=max_results)
    print(f"  Found {len(papers)} papers")

    if list_only:
        for p in papers:
            print(f"    [{p['year']}] {p['title'][:80]}")
            print(f"         ArXiv: {p['arxiv_id']} | Authors: {', '.join(p['authors'][:3])}")
            print(f"         {p['summary'][:120]}...")
        return len(papers)

    index = load_index()
    existing_ids = {p.get("arxiv_id") for p in index}
    downloaded = 0

    for p in papers:
        if p["arxiv_id"] in existing_ids:
            print(f"  SKIP: {p['title'][:60]} (already in index)")
            continue

        fname = f"{p['year']}_{sanitize_filename(p['title'])}.pdf"
        dest = PAPERS_DIR / fname

        print(f"  DOWNLOAD: {p['title'][:60]} ...", end=" ", flush=True)
        if download_pdf(p["pdf_url"], str(dest)):
            print("OK")
            index.append({
                "id": f"paper_{len(index)+1:04d}",
                "title": p["title"],
                "authors": p["authors"],
                "year": p["year"],
                "source": p["source"],
                "arxiv_id": p["arxiv_id"],
                "keywords": [keyword],
                "file": str(dest.relative_to(DATA_DIR.parent)),
                "ingested": False,
                "downloaded_at": datetime.now().isoformat()[:19],
            })
            downloaded += 1
        else:
            print("FAILED")
            # Remove partial file
            if dest.exists():
                dest.unlink()

    save_index(index)
    print(f"  Downloaded: {downloaded} new papers (index: {len(index)} total)")
    return downloaded


def download_from_keywords_file(filepath: str, max_per_keyword: int, list_only: bool = False) -> int:
    """Read keywords from a file (one per line) and download for each."""
    with open(filepath, "r", encoding="utf-8") as f:
        keywords = [line.strip() for line in f if line.strip() and not line.startswith("#")]

    total = 0
    for kw in keywords:
        total += download_keyword(kw, max_results=max_per_keyword, list_only=list_only)
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Download FPGA papers from ArXiv")
    parser.add_argument("--keyword", "-k", type=str,
                        help="Search keyword")
    parser.add_argument("--keywords-file", "-f", type=str,
                        help="File with keywords, one per line")
    parser.add_argument("--max", type=int, default=10,
                        help="Max results per keyword (default: 10)")
    parser.add_argument("--list", action="store_true",
                        help="List results only, don't download")
    args = parser.parse_args()

    if not args.keyword and not args.keywords_file:
        parser.error("Must provide --keyword or --keywords-file")

    PAPERS_DIR.mkdir(parents=True, exist_ok=True)

    if args.keyword:
        download_keyword(args.keyword, max_results=args.max, list_only=args.list)
    elif args.keywords_file:
        download_from_keywords_file(args.keywords_file, max_per_keyword=args.max,
                                    list_only=args.list)


if __name__ == "__main__":
    main()
