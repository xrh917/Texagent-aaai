#!/usr/bin/env python3
"""Render selected PDF pages to PNG files for visual layout inspection."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def _unique_sorted(pages: Iterable[int]) -> List[int]:
    return sorted({int(page) for page in pages if int(page) > 0})


def default_pages(page_count: Optional[int]) -> List[int]:
    if page_count is None or page_count <= 0:
        return [1, 2]
    candidates = [1]
    if page_count >= 2:
        candidates.append(2)
    if page_count >= 4:
        candidates.append(page_count - 1)
    candidates.append(page_count)
    return _unique_sorted(candidates)


def parse_pages(spec: str, page_count: Optional[int] = None) -> List[int]:
    pages: List[int] = []
    for raw_part in str(spec or "").split(","):
        part = raw_part.strip().lower()
        if not part:
            continue
        if part == "last":
            if page_count:
                pages.append(page_count)
            continue
        if part in {"all", "*"}:
            if page_count:
                pages.extend(range(1, page_count + 1))
            continue
        if "-" in part:
            left, right = [chunk.strip() for chunk in part.split("-", 1)]
            if right == "last" and page_count:
                end = page_count
            else:
                end = int(right)
            start = int(left)
            if start <= end:
                pages.extend(range(start, end + 1))
            else:
                pages.extend(range(start, end - 1, -1))
            continue
        pages.append(int(part))
    return _unique_sorted(pages)


def pdf_page_count(pdf_path: Path) -> Optional[int]:
    if shutil.which("pdfinfo") is None:
        return None
    try:
        result = subprocess.run(
            ["pdfinfo", str(pdf_path)],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None
    for line in result.stdout.splitlines():
        if line.lower().startswith("pages:"):
            try:
                return int(line.split(":", 1)[1].strip())
            except ValueError:
                return None
    return None


def render_pages(pdf_path: Path, output_dir: Path, pages: List[int], dpi: int = 144) -> Dict[str, Any]:
    if shutil.which("pdftoppm") is None:
        raise RuntimeError("pdftoppm not found; install poppler-utils or report visual-render blocker")
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    requested_pages = _unique_sorted(pages)
    rendered_pages: List[Dict[str, Any]] = []
    for page in requested_pages:
        prefix = output_dir / f"page_{page}-{page}"
        command = [
            "pdftoppm",
            "-png",
            "-singlefile",
            "-r",
            str(dpi),
            "-f",
            str(page),
            "-l",
            str(page),
            str(pdf_path),
            str(prefix),
        ]
        rendered_path = prefix.with_suffix(".png")
        rendered_path.unlink(missing_ok=True)
        subprocess.run(command, check=True, capture_output=True, text=True)
        if not rendered_path.is_file():
            raise RuntimeError(f"No image generated for PDF page {page}: {pdf_path}")
        rendered_pages.append({"page": page, "path": str(rendered_path)})

    manifest: Dict[str, Any] = {
        "pdf": str(pdf_path),
        "dpi": dpi,
        "pages_requested": requested_pages,
        "rendered_pages": rendered_pages,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", required=True, help="Path to the compiled PDF")
    parser.add_argument("--out", default=".texagent_visual", help="Directory for PNG page images")
    parser.add_argument(
        "--pages",
        default="",
        help="Comma-separated pages, ranges, 'last', or 'all'. Default renders layout-critical edge pages.",
    )
    parser.add_argument("--dpi", type=int, default=144)
    args = parser.parse_args(argv)

    pdf_path = Path(args.pdf).resolve()
    output_dir = Path(args.out).resolve()
    count = pdf_page_count(pdf_path)
    pages = parse_pages(args.pages, count) if args.pages else default_pages(count)
    if not pages:
        print("No pages selected for rendering", file=sys.stderr)
        return 2
    try:
        manifest = render_pages(pdf_path, output_dir, pages, dpi=args.dpi)
    except Exception as exc:
        print(f"render_pdf_pages failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
