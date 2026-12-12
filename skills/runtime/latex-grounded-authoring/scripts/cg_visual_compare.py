#!/usr/bin/env python3
"""Locate a rendered LaTeX artifact and compare it with a reference crop."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import fitz

from cg_crop_png import _read_png, _write_png


def _gray(width: int, height: int, channels: int, pixels: bytes) -> bytearray:
    output = bytearray(width * height)
    for index in range(width * height):
        start = index * channels
        output[index] = min(pixels[start : start + min(channels, 3)])
    return output


def _foreground_bbox(gray: bytearray, width: int, height: int, threshold: int = 250) -> tuple[int, int, int, int]:
    xs: list[int] = []
    ys: list[int] = []
    for y in range(height):
        row = y * width
        for x in range(width):
            if gray[row + x] < threshold:
                xs.append(x)
                ys.append(y)
    if not xs:
        return (0, 0, width, height)
    return (min(xs), min(ys), max(xs) + 1, max(ys) + 1)


def _line_groups(gray: bytearray, width: int, height: int) -> list[list[int]]:
    active: list[int] = []
    minimum = max(8, width // 80)
    for y in range(height):
        count = sum(1 for value in gray[y * width : (y + 1) * width] if value < 245)
        if count >= minimum:
            active.append(y)
    groups: list[list[int]] = []
    for y in active:
        if not groups or y - groups[-1][1] > 3:
            groups.append([y, y])
        else:
            groups[-1][1] = y
    return [group for group in groups if group[1] - group[0] >= 1]


def _caption(fragment: str) -> str:
    match = re.search(r"\\caption(?:\[[^]]*\])?\{([^{}]+)\}", fragment)
    return re.sub(r"\\[A-Za-z@]+\*?(?:\[[^]]*\])?", "", match.group(1)).strip() if match else ""


def _terms(fragment: str) -> list[str]:
    text = re.sub(r"%.*", " ", fragment)
    text = re.sub(r"\\[A-Za-z@]+\*?(?:\[[^]]*\])?", " ", text)
    text = re.sub(r"[{}$^_\\]", " ", text)
    words = re.findall(r"[A-Za-z][A-Za-z0-9-]{3,}", text)
    ignored = {"begin", "end", "label", "state", "algorithm", "algorithmic"}
    return [word for word in words if word.lower() not in ignored][:12]


def _pick_page(document: fitz.Document, fragment: str) -> tuple[int, fitz.Rect, str]:
    caption = _caption(fragment)
    if caption:
        for page_index in range(document.page_count):
            page = document.load_page(page_index)
            matches = page.search_for(caption)
            if matches:
                return page_index, matches[0], caption
    terms = _terms(fragment)
    best: tuple[int, fitz.Rect, str, int] | None = None
    for page_index in range(document.page_count):
        page = document.load_page(page_index)
        page_text = page.get_text("text").lower()
        present = [term for term in terms if term.lower() in page_text]
        if not present:
            continue
        anchor = fitz.Rect(0, 0, page.rect.width, page.rect.height)
        matched_term = present[0]
        boxes = page.search_for(matched_term)
        if boxes:
            anchor = boxes[0]
        candidate = (page_index, anchor, matched_term, len(present))
        if best is None or candidate[3] > best[3]:
            best = candidate
    if best is None:
        raise SystemExit("rendered_artifact_not_found")
    return best[0], best[1], best[2]


def _pixmap_gray(pixmap: fitz.Pixmap) -> bytearray:
    channels = pixmap.n
    samples = pixmap.samples
    return _gray(pixmap.width, pixmap.height, channels, samples)


def _pdftoppm() -> str:
    found = shutil.which("pdftoppm")
    if found:
        return found
    candidate = Path(sys.executable).parent / "pdftoppm"
    if candidate.is_file():
        return str(candidate)
    raise SystemExit("pdftoppm_not_found")


def _top_rule(
    page_gray: bytearray,
    page_width: int,
    page_height: int,
    anchor: fitz.Rect,
    dpi: int,
    expected_width: int,
) -> tuple[int, int] | None:
    scale = dpi / 72.0
    anchor_x = int(anchor.x0 * scale)
    anchor_y = int(anchor.y0 * scale)
    y0 = max(0, anchor_y - 55)
    y1 = min(page_height, anchor_y + 8)
    x0 = max(0, anchor_x - expected_width // 3)
    x1 = min(page_width, x0 + expected_width + expected_width // 3)
    best: tuple[int, int, int] | None = None
    for y in range(y0, y1):
        dark = [x for x in range(x0, x1) if page_gray[y * page_width + x] < 90]
        if not dark:
            continue
        span = max(dark) - min(dark) + 1
        candidate = (span, min(dark), y)
        if best is None or candidate[0] > best[0]:
            best = candidate
    if best and best[0] >= expected_width // 2:
        return best[1], best[2]
    return None


def _crop_white(
    gray: bytearray,
    width: int,
    height: int,
    left: int,
    top: int,
    crop_width: int,
    crop_height: int,
) -> bytearray:
    crop = bytearray([255]) * (crop_width * crop_height)
    for y in range(crop_height):
        source_y = top + y
        if source_y < 0 or source_y >= height:
            continue
        source_left = max(0, left)
        source_right = min(width, left + crop_width)
        if source_right <= source_left:
            continue
        target_left = source_left - left
        crop[y * crop_width + target_left : y * crop_width + target_left + source_right - source_left] = gray[
            source_y * width + source_left : source_y * width + source_right
        ]
    return crop


def _metrics(candidate: bytearray, reference: bytearray, tolerance: int) -> dict[str, float | int]:
    union = intersection = tolerant = 0
    similarity = 0.0
    total_difference = 0
    for candidate_value, reference_value in zip(candidate, reference):
        difference = abs(candidate_value - reference_value)
        total_difference += difference
        candidate_foreground = candidate_value < 250
        reference_foreground = reference_value < 250
        if candidate_foreground or reference_foreground:
            union += 1
            similarity += 1.0 - difference / 255.0
            if difference <= tolerance:
                tolerant += 1
        if candidate_foreground and reference_foreground:
            intersection += 1
    return {
        "foreground_pixel_similarity": round(similarity / union if union else 1.0, 6),
        "foreground_tolerant_match": round(tolerant / union if union else 1.0, 6),
        "foreground_iou": round(intersection / union if union else 1.0, 6),
        "full_crop_pixel_similarity": round(1.0 - total_difference / (len(candidate) * 255.0), 6),
        "foreground_union_pixels": union,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--fragment", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--tolerance", type=int, default=5)
    parser.add_argument("--alignment-search-px", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    fragment = args.fragment.read_text(encoding="utf-8")
    ref_width, ref_height, ref_channels, ref_pixels = _read_png(args.reference)
    reference = _gray(ref_width, ref_height, ref_channels, ref_pixels)
    ref_left, ref_top, _, _ = _foreground_bbox(reference, ref_width, ref_height)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    document = fitz.open(args.pdf)
    try:
        page_index, anchor, matched_text = _pick_page(document, fragment)
        page = document.load_page(page_index)
    finally:
        document.close()

    page_prefix = args.output_dir / "candidate-page"
    render = subprocess.run(
        [
            _pdftoppm(),
            "-f",
            str(page_index + 1),
            "-l",
            str(page_index + 1),
            "-singlefile",
            "-png",
            "-r",
            str(args.dpi),
            str(args.pdf),
            str(page_prefix),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    page_png = page_prefix.with_suffix(".png")
    if render.returncode != 0 or not page_png.is_file():
        raise SystemExit("candidate_page_render_failed")
    page_width, page_height, page_channels, page_pixels = _read_png(page_png)
    page_gray = _gray(page_width, page_height, page_channels, page_pixels)

    rule = _top_rule(page_gray, page_width, page_height, anchor, args.dpi, ref_width)
    if rule:
        left = rule[0] - ref_left
        top = rule[1] - ref_top
        alignment = "top_rule"
    else:
        scale = args.dpi / 72.0
        left = int(anchor.x0 * scale) - ref_left
        top = int(anchor.y0 * scale) - ref_top - 8
        alignment = "text_anchor_fallback"
    best: tuple[float, int, int, bytearray, dict[str, float | int]] | None = None
    radius = max(0, min(8, args.alignment_search_px))
    for delta_y in range(-radius, radius + 1):
        for delta_x in range(-radius, radius + 1):
            trial = _crop_white(
                page_gray,
                page_width,
                page_height,
                left + delta_x,
                top + delta_y,
                ref_width,
                ref_height,
            )
            trial_metrics = _metrics(trial, reference, args.tolerance)
            score = float(trial_metrics["foreground_pixel_similarity"])
            candidate_key = (score, -abs(delta_x) - abs(delta_y))
            if best is None or candidate_key > (best[0], -abs(best[1]) - abs(best[2])):
                best = (score, delta_x, delta_y, trial, trial_metrics)
    assert best is not None
    _, delta_x, delta_y, candidate, metrics = best
    left += delta_x
    top += delta_y
    crop_path = args.output_dir / "candidate-artifact.png"
    _write_png(crop_path, ref_width, ref_height, 1, bytes(candidate))
    result = {
        "schema_version": "cg-visual-compare/v1",
        "status": "scored",
        "page": page_index + 1,
        "dpi": args.dpi,
        "crop_box": [left, top, left + ref_width, top + ref_height],
        "crop_size": [ref_width, ref_height],
        "alignment": alignment,
        "alignment_refinement": [delta_x, delta_y],
        "matched_text": matched_text,
        "candidate_crop": str(crop_path),
        "reference": str(args.reference),
        "reference_line_groups": _line_groups(reference, ref_width, ref_height),
        "candidate_line_groups": _line_groups(candidate, ref_width, ref_height),
        "metrics": metrics,
    }
    payload = json.dumps(result, ensure_ascii=True, sort_keys=True)
    if args.output:
        args.output.write_text(json.dumps(result, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
