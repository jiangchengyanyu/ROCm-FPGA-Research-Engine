"""Create a compact upload bundle for the remote ROCm server."""

from __future__ import annotations

import argparse
from pathlib import Path
import zipfile


INCLUDE_DIRS = [
    "configs",
    "config/prompts",
    "src",
    "data/benchmark",
    "data/processed",
    "data/raw/error_patterns",
    "data/sft",
    "deployment",
    "docs",
    "extensions",
    "plan",
    "scripts",
]

INCLUDE_FILES = [
    "README.md",
    "requirements.txt",
]

EXCLUDE_PARTS = {
    "__pycache__",
    ".pytest_cache",
    ".git",
    "runs",
    "outputs",
    "build",
    "benchmark/results",
    "data/chroma",
}


def should_exclude(path: Path) -> bool:
    normalized = path.as_posix()
    if any(part in path.parts for part in EXCLUDE_PARTS):
        return True
    return any(normalized.startswith(prefix) for prefix in ["data/chroma", "benchmark/results", "runs", "outputs"])


def add_path(zf: zipfile.ZipFile, path: Path, root: Path) -> int:
    count = 0
    if not path.exists():
        return count
    if path.is_file():
        if not should_exclude(path.relative_to(root)):
            zf.write(path, path.relative_to(root).as_posix())
            count += 1
        return count
    for item in path.rglob("*"):
        if item.is_file() and not should_exclude(item.relative_to(root)):
            zf.write(item, item.relative_to(root).as_posix())
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="dist/rocm_fpga_research_engine_bundle.zip")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    out = root / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in INCLUDE_DIRS:
            total += add_path(zf, root / rel, root)
        for rel in INCLUDE_FILES:
            total += add_path(zf, root / rel, root)
    print(f"Wrote {out} with {total} files")


if __name__ == "__main__":
    main()
