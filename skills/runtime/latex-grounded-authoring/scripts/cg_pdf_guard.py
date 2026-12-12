#!/usr/bin/env python3
"""Detect substantial cross-column text overlap on selected PDF pages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import fitz


def _intersection(a: fitz.Rect, b: fitz.Rect) -> fitz.Rect:
    return a & b


def _text_lines(page: fitz.Page) -> list[tuple[fitz.Rect, str]]:
    grouped: dict[tuple[int, int], list[tuple[fitz.Rect, str]]] = {}
    for raw in page.get_text("words"):
        if len(raw) < 8:
            continue
        text = str(raw[4]).strip()
        if not text:
            continue
        key = (int(raw[5]), int(raw[6]))
        grouped.setdefault(key, []).append((fitz.Rect(raw[:4]), text))

    lines: list[tuple[fitz.Rect, str]] = []
    for words in grouped.values():
        words.sort(key=lambda item: item[0].x0)
        rectangle = fitz.Rect(words[0][0])
        for word_rectangle, _ in words[1:]:
            rectangle.include_rect(word_rectangle)
        text = " ".join(value for _, value in words)
        if len(text) >= 4:
            lines.append((rectangle, text))
    return lines


def _cross_column_overlaps(page: fitz.Page, page_number: int) -> list[dict[str, object]]:
    midpoint = page.rect.width / 2.0
    overlaps: list[dict[str, object]] = []
    lines = _text_lines(page)
    for index, (first_rect, first_text) in enumerate(lines):
        for second_rect, second_text in lines[index + 1:]:
            intersection = _intersection(first_rect, second_rect)
            if intersection.is_empty or intersection.width < 5 or intersection.height < 5:
                continue
            first_crosses = first_rect.x0 < midpoint - 12 and first_rect.x1 > midpoint + 12
            second_crosses = second_rect.x0 < midpoint - 12 and second_rect.x1 > midpoint + 12
            first_right = first_rect.x0 >= midpoint - 2
            second_right = second_rect.x0 >= midpoint - 2
            first_left = first_rect.x1 <= midpoint + 2
            second_left = second_rect.x1 <= midpoint + 2
            collision = (
                (first_crosses and (second_right or second_left))
                or (second_crosses and (first_right or first_left))
            )
            if collision:
                overlaps.append(
                    {
                        "page": page_number,
                        "intersection": [
                            round(intersection.x0, 1),
                            round(intersection.y0, 1),
                            round(intersection.x1, 1),
                            round(intersection.y1, 1),
                        ],
                        "first": first_text[:180],
                        "second": second_text[:180],
                    }
                )
    return overlaps


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--pages", nargs="+", type=int, required=True)
    parser.add_argument("--twocolumn", action="store_true")
    args = parser.parse_args()

    document = fitz.open(args.pdf)
    overlaps: list[dict[str, object]] = []
    inspected: list[int] = []
    try:
        for page_number in sorted(set(args.pages)):
            if page_number < 1 or page_number > document.page_count:
                continue
            inspected.append(page_number)
            page = document.load_page(page_number - 1)
            if not args.twocolumn:
                continue
            overlaps.extend(_cross_column_overlaps(page, page_number))
    finally:
        document.close()

    result = {
        "schema_version": "cg-pdf-layout-guard/v1",
        "pdf": str(args.pdf),
        "inspected_pages": inspected,
        "twocolumn": args.twocolumn,
        "overlaps": overlaps,
        "blockers": ["pdf_cross_column_text_overlap"] if overlaps else [],
        "status": "fail" if overlaps else "pass",
    }
    print(json.dumps(result, ensure_ascii=True, sort_keys=True))
    return 1 if overlaps else 0


if __name__ == "__main__":
    raise SystemExit(main())
