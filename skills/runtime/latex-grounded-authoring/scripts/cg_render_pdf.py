#!/usr/bin/env python3
"""Render selected PDF pages to PNG with the isolated visual runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import fitz


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--pages", nargs="+", type=int, required=True)
    parser.add_argument("--dpi", type=int, default=144)
    args = parser.parse_args()
    if args.dpi < 72 or args.dpi > 300:
        raise SystemExit("--dpi must be between 72 and 300")
    document = fitz.open(args.pdf)
    page_count = document.page_count
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[dict[str, object]] = []
    try:
        for page_number in sorted(set(args.pages)):
            if page_number < 1 or page_number > document.page_count:
                raise SystemExit(f"page out of range: {page_number}/{document.page_count}")
            output = args.output_dir / f"page-{page_number}.png"
            page = document.load_page(page_number - 1)
            pixmap = page.get_pixmap(dpi=args.dpi, alpha=False)
            pixmap.save(output)
            rendered.append(
                {
                    "page": page_number,
                    "path": str(output),
                    "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                    "width": pixmap.width,
                    "height": pixmap.height,
                }
            )
    finally:
        document.close()
    print(
        json.dumps(
            {
                "schema_version": "cg-render-pdf/v1",
                "pdf": str(args.pdf),
                "page_count": page_count,
                "rendered_pages": rendered,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
