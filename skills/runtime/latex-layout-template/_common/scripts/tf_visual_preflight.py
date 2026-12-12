#!/usr/bin/env python3
"""Run a full-page visual preflight for TexAgent TF layout/template tasks."""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import median
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

try:  # pragma: no cover - exercised when Pillow is available
    from PIL import Image
except Exception:  # pragma: no cover - optional dependency
    Image = None  # type: ignore


INK_THRESHOLD = 230
DARK_THRESHOLD = 70
NEAR_EMPTY_INK_RATIO = 0.003
TRAILING_WHITESPACE_MAJOR_RATIO = 0.45
INK_GRID_WIDTH = 48
INK_GRID_HEIGHT = 64
MIN_TILE_INK_RATIO = 0.02
MIN_BLANK_WIDTH_RATIO = 0.28
MIN_BLANK_HEIGHT_RATIO = 0.24
MIN_BLANK_AREA_RATIO = 0.12
TINY_OBJECT_WIDTH_RATIO = 0.50
TINY_OBJECT_HEIGHT_RATIO = 0.22
MARGIN_RATIO = 0.025
MARGIN_MIN_PX = 12
MARGIN_DARK_PIXEL_MIN = 80
TABLE_CAPTION_RE = re.compile(r"\bTable\s+\d+\s*[:.]", flags=re.IGNORECASE)
OVERFULL_RE = re.compile(
    r"Overfull\s+\\hbox\s+\((?P<points>[0-9]+(?:\.[0-9]+)?)pt too wide\)"
    r"(?:\s+in paragraph at lines\s+(?P<lines>[0-9]+(?:--[0-9]+)?))?",
    flags=re.IGNORECASE,
)
INPUT_RE = re.compile(r"\\(?:input|include)\s*\{([^}]+)\}", flags=re.IGNORECASE)
CHECKLIST_PLACEHOLDER_RE = re.compile(
    r"\\answerTODO\b|\\justificationTODO\b|\[(?:TODO|TBD|FIXME)\]|\b(?:TODO|TBD|FIXME|PLACEHOLDER)\b",
    flags=re.IGNORECASE,
)
SOURCE_ENDMATTER_RE = re.compile(
    r"\\maketitlesupplementary\b|\\setcounter\s*\{\s*page\s*\}\s*\{\s*1\s*\}|\\pagenumbering\s*\{\s*arabic\s*\}",
    flags=re.IGNORECASE,
)
SOURCE_COMPAT_SHIM_RE = re.compile(
    r"\\(?:providecommand|newcommand|renewcommand)\s*\{?\s*\\(?:maketitlesupplementary|cvpr|iccv|eccv)\b",
    flags=re.IGNORECASE,
)
DEFECT_RULE_MAP: Dict[str, Tuple[str, ...]] = {
    "A1-near-empty-page": (
        "visual.no_large_meaningless_whitespace",
        "paperfit_vto.A2_trailing_whitespace",
    ),
    "A2-large-trailing-whitespace": (
        "visual.no_large_meaningless_whitespace",
        "paperfit_vto.A2_trailing_whitespace",
    ),
    "A4-column-imbalance": (
        "visual.no_large_meaningless_whitespace",
        "paperfit_vto.A4_unbalanced_column_heights",
    ),
    "A5-column-void": (
        "visual.no_large_meaningless_whitespace",
        "paperfit_vto.A5_intra_column_vertical_void",
    ),
    "A6-large-whitespace-region": ("visual.no_large_meaningless_whitespace",),
    "B1-small-isolated-content": (
        "visual.tables_and_figures_readable",
        "paperfit_vto.B2_float_width_mismatch",
    ),
    "B2-table-caption-collision": (
        "visual.no_major_overlap_or_clipping",
        "visual.tables_and_figures_readable",
        "paperfit_vto.B3_float_clustering",
    ),
    "C1-checklist-placeholder-token": (
        "checklist.required_checklist_complete",
    ),
    "D2-severe-overfull-hbox": (
        "visual.no_major_overlap_or_clipping",
        "paperfit_vto.D1_overfull_hbox",
    ),
    "E1-source-template-endmatter-residue": (
        "visual.front_matter_rendered_correctly",
        "paperfit_vto.E3_template_specific_macro_compatibility",
    ),
    "E2-source-template-compatibility-shim": (
        "visual.front_matter_rendered_correctly",
        "paperfit_vto.E3_template_specific_macro_compatibility",
    ),
}


def submission_rule_ids_for_defect(defect_id: str) -> List[str]:
    """Map scanner defect ids to submission-standard rule ids."""
    defect = str(defect_id or "")
    if defect.startswith("D1-") and defect.endswith("-margin-contact"):
        return ["visual.no_major_overlap_or_clipping", "paperfit_vto.D1_overfull_hbox"]
    return list(DEFECT_RULE_MAP.get(defect, ()))


def _with_submission_rule_ids(finding: Mapping[str, Any]) -> Dict[str, Any]:
    out = dict(finding)
    existing = [
        str(item).strip()
        for item in list(out.get("submission_rule_ids") or [])
        if str(item).strip()
    ]
    mapped = submission_rule_ids_for_defect(str(out.get("defect_id") or ""))
    rule_ids = sorted(dict.fromkeys(existing + mapped))
    if rule_ids:
        out["submission_rule_ids"] = rule_ids
    return out


def _severity_rank(severity: str) -> int:
    return {"critical": 0, "major": 1, "minor": 2, "info": 3}.get(str(severity).lower(), 4)


def _mask_from_gray(gray: Any, threshold: int) -> Any:
    return gray.point(lambda value: 255 if value < threshold else 0)


def _mask_count(mask: Any) -> int:
    histogram = mask.histogram()
    if len(histogram) > 255:
        return int(histogram[255])
    return int(sum(histogram[1:]))


def _edge_dark_counts(dark_mask: Any, width: int, height: int, margin: int) -> Dict[str, int]:
    return {
        "top": _mask_count(dark_mask.crop((0, 0, width, margin))),
        "bottom": _mask_count(dark_mask.crop((0, max(0, height - margin), width, height))),
        "left": _mask_count(dark_mask.crop((0, 0, margin, height))),
        "right": _mask_count(dark_mask.crop((max(0, width - margin), 0, width, height))),
    }


def _ink_grid(mask: Any) -> list[list[bool]]:
    density = mask.resize((INK_GRID_WIDTH, INK_GRID_HEIGHT), Image.Resampling.BOX).tobytes()
    return [
        [value >= 255 * MIN_TILE_INK_RATIO for value in density[start:start + INK_GRID_WIDTH]]
        for start in range(0, len(density), INK_GRID_WIDTH)
    ]


def _body_bounds(grids: Iterable[list[list[bool]]]) -> tuple[int, int, int, int]:
    bounds = []
    for grid in grids:
        # A page number or other small isolated mark does not establish a body row.
        rows = [index for index, row in enumerate(grid) if sum(row) >= 6]
        if not rows or rows[-1] - rows[0] + 1 < INK_GRID_HEIGHT * 0.65:
            continue
        top, bottom = rows[0], rows[-1] + 1
        columns = [index for index, column in enumerate(zip(*grid[top:bottom])) if sum(column) >= 3]
        if columns and columns[-1] - columns[0] + 1 >= INK_GRID_WIDTH * 0.55:
            bounds.append((columns[0], top, columns[-1] + 1, bottom))
    if bounds:
        left, top, right, bottom = (round(median(values)) for values in zip(*bounds))
        return left, top, right, bottom
    return 5, 5, INK_GRID_WIDTH - 5, INK_GRID_HEIGHT - 5


def _empty_rectangles(grid: list[list[bool]]) -> Iterable[tuple[int, int, int, int]]:
    """Find rectangular empty regions using consecutive empty tiles above each row."""
    heights = [0] * len(grid[0])
    for bottom, row in enumerate(grid, start=1):
        heights = [0 if occupied else height + 1 for occupied, height in zip(row, heights)]
        stack: list[tuple[int, int]] = []
        for right, height in enumerate([*heights, 0]):
            left = right
            while stack and stack[-1][1] > height:
                left, span = stack.pop()
                # Report the rectangle at its full extent, rather than each shorter prefix.
                if bottom == len(grid) or any(grid[bottom][left:right]):
                    yield left, bottom - span, right, bottom
            if height and (not stack or stack[-1][1] < height):
                stack.append((left, height))


def _whitespace_findings(
    grid: list[list[bool]], body: tuple[int, int, int, int], page: int, width: int, height: int,
) -> list[dict[str, Any]]:
    body_left, body_top, body_right, body_bottom = body
    body_width = body_right - body_left
    body_height = body_bottom - body_top
    body_grid = [row[body_left:body_right] for row in grid[body_top:body_bottom]]
    rectangles = sorted(
        _empty_rectangles(body_grid),
        key=lambda box: -(box[2] - box[0]) * (box[3] - box[1]),
    )
    findings = []
    covered: set[tuple[int, int]] = set()
    min_area = body_width * body_height * MIN_BLANK_AREA_RATIO
    for left, top, right, bottom in rectangles:
        width_ratio = (right - left) / body_width
        height_ratio = (bottom - top) / body_height
        area_ratio = width_ratio * height_ratio
        if area_ratio < MIN_BLANK_AREA_RATIO:
            break
        if width_ratio < MIN_BLANK_WIDTH_RATIO or height_ratio < MIN_BLANK_HEIGHT_RATIO:
            continue
        tiles = {(x, y) for y in range(top, bottom) for x in range(left, right)}
        if len(tiles - covered) < min_area:
            continue
        covered.update(tiles)

        if bottom == body_height and width_ratio >= 0.8:
            defect_id = "A2-large-trailing-whitespace"
            location = "at the bottom of the text area"
        elif width_ratio <= 0.6 and (left == 0 or right == body_width):
            defect_id = "A5-column-void"
            location = "on the left side of the text area" if left == 0 else "on the right side of the text area"
        else:
            defect_id = "A6-large-whitespace-region"
            location = "within the text area"

        findings.append({
            "defect_id": defect_id,
            "category": "A",
            "severity": "minor",
            "review_only": True,
            "page": page,
            "confidence": 0.8,
            "reason": f"Large blank region {location} ({area_ratio:.0%} of the text area).",
            "bbox": [
                round((body_left + left) * width / INK_GRID_WIDTH),
                round((body_top + top) * height / INK_GRID_HEIGHT),
                round((body_left + right) * width / INK_GRID_WIDTH),
                round((body_top + bottom) * height / INK_GRID_HEIGHT),
            ],
            "metrics": {"body_area_ratio": round(area_ratio, 4)},
        })
    return findings


def _column_metrics(mask: Any) -> Dict[str, Any]:
    small_width, small_height = 140, 200
    small = mask.resize((small_width, small_height))
    pixels = small.load()

    def region_density(x0: int, x1: int, y0: int = 0, y1: int = small_height) -> float:
        total = max(1, (x1 - x0) * (y1 - y0))
        ink = 0
        for y in range(y0, y1):
            for x in range(x0, x1):
                if pixels[x, y]:
                    ink += 1
        return ink / total

    lo = int(small_width * 0.35)
    hi = int(small_width * 0.65)
    gutter_width = max(5, int(small_width * 0.055))
    best_center: Optional[int] = None
    best_density = 1.0
    for center in range(lo, hi):
        x0 = max(0, center - gutter_width // 2)
        x1 = min(small_width, center + gutter_width // 2 + 1)
        density = region_density(x0, x1)
        if density < best_density:
            best_density = density
            best_center = center
    if best_center is None:
        return {"detected_two_column": False}

    left_density = region_density(0, best_center)
    right_density = region_density(best_center, small_width)
    side_density = max(left_density, right_density, 1e-9)
    if left_density < 0.004 or right_density < 0.004 or best_density > side_density * 0.45:
        return {"detected_two_column": False}

    def row_has_ink(x0: int, x1: int) -> List[bool]:
        rows: List[bool] = []
        for y in range(small_height):
            found = False
            for x in range(x0, x1):
                if pixels[x, y]:
                    found = True
                    break
            rows.append(found)
        return rows

    left_rows = row_has_ink(0, best_center)
    right_rows = row_has_ink(best_center, small_width)
    left_height = sum(1 for value in left_rows if value)
    right_height = sum(1 for value in right_rows if value)
    max_height = max(left_height, right_height, 1)
    return {
        "detected_two_column": True,
        "gutter_x_ratio": round(best_center / small_width, 4),
        "gutter_density": round(best_density, 5),
        "left_column_height_ratio": round(left_height / small_height, 4),
        "right_column_height_ratio": round(right_height / small_height, 4),
        "height_diff_ratio": round(abs(left_height - right_height) / max_height, 4),
    }


def analyze_page_image(image_path: str | Path, page: int = 1, *, defer_whitespace: bool = False) -> Dict[str, Any]:
    """Analyze one rendered page image and return visual findings."""
    path = Path(image_path)
    if Image is None:
        return {
            "page": int(page),
            "image_path": str(path),
            "status": "skipped",
            "skip_reason": "pillow_unavailable",
            "findings": [],
            "metrics": {},
        }
    if not path.is_file():
        return {
            "page": int(page),
            "image_path": str(path),
            "status": "error",
            "error": "rendered_page_missing",
            "findings": [],
            "metrics": {},
        }

    with Image.open(path) as image:
        gray = image.convert("L")
        width, height = gray.size
        ink_mask = _mask_from_gray(gray, INK_THRESHOLD)
        dark_mask = _mask_from_gray(gray, DARK_THRESHOLD)
        bbox_raw = ink_mask.getbbox()
        ink_pixels = _mask_count(ink_mask)

    page_area = max(1, width * height)
    ink_ratio = ink_pixels / page_area
    findings: List[Dict[str, Any]] = []
    bbox: Optional[List[int]] = None
    bbox_width_ratio = 0.0
    bbox_height_ratio = 0.0
    trailing_ratio = 1.0

    if bbox_raw is not None:
        left, top, right, bottom = bbox_raw
        bbox = [int(left), int(top), int(right), int(bottom)]
        bbox_width_ratio = (right - left) / max(1, width)
        bbox_height_ratio = (bottom - top) / max(1, height)
        trailing_ratio = max(0, height - bottom) / max(1, height)

    if bbox is None or ink_ratio < NEAR_EMPTY_INK_RATIO:
        findings.append(
            {
                "defect_id": "A1-near-empty-page",
                "category": "A",
                "severity": "major",
                "page": int(page),
                "confidence": 0.95,
                "reason": "Rendered page has almost no visible content.",
                "metrics": {"content_area_ratio": round(ink_ratio, 6)},
            }
        )

    if bbox is not None and bbox_width_ratio < TINY_OBJECT_WIDTH_RATIO and bbox_height_ratio < TINY_OBJECT_HEIGHT_RATIO:
        findings.append(
            {
                "defect_id": "B1-small-isolated-content",
                "category": "B",
                "severity": "major" if trailing_ratio >= TRAILING_WHITESPACE_MAJOR_RATIO else "minor",
                "page": int(page),
                "confidence": 0.76,
                "reason": "Visible content occupies a small isolated region of the page.",
                "bbox": bbox,
                "metrics": {
                    "bbox_width_ratio": round(bbox_width_ratio, 4),
                    "bbox_height_ratio": round(bbox_height_ratio, 4),
                },
            }
        )

    margin = max(MARGIN_MIN_PX, int(min(width, height) * MARGIN_RATIO))
    edge_counts = _edge_dark_counts(dark_mask, width, height, margin)
    for side, count in edge_counts.items():
        if count <= MARGIN_DARK_PIXEL_MIN:
            continue
        findings.append(
            {
                "defect_id": f"D1-{side}-margin-contact",
                "category": "D",
                "severity": "major",
                "page": int(page),
                "confidence": 0.82,
                "reason": f"Dark content touches or enters the {side} page margin.",
                "metrics": {"dark_pixel_count": count, "margin_px": margin},
            }
        )

    columns = _column_metrics(ink_mask)
    if columns.get("detected_two_column"):
        if float(columns.get("height_diff_ratio", 0.0)) > 0.30:
            findings.append(
                {
                    "defect_id": "A4-column-imbalance",
                    "category": "A",
                    "severity": "major",
                    "page": int(page),
                    "confidence": 0.78,
                    "reason": "Detected two-column page has visibly imbalanced column heights.",
                    "metrics": columns,
                }
            )

    metrics = {
        "width": int(width),
        "height": int(height),
        "content_area_ratio": round(ink_ratio, 6),
        "content_bbox": bbox,
        "bbox_width_ratio": round(bbox_width_ratio, 4),
        "bbox_height_ratio": round(bbox_height_ratio, 4),
        "trailing_whitespace_ratio": round(trailing_ratio, 4),
        "edge_dark_pixel_counts": edge_counts,
        "column_metrics": columns,
    }
    result = {
        "page": int(page),
        "image_path": str(path),
        "status": "completed",
        "findings": findings,
        "metrics": metrics,
    }
    if ink_ratio >= NEAR_EMPTY_INK_RATIO:
        grid = _ink_grid(ink_mask)
        if defer_whitespace:
            result["_ink_grid"] = grid
        else:
            findings.extend(_whitespace_findings(grid, _body_bounds([grid]), int(page), width, height))
    return result


def find_text_layout_findings(layout_text: str) -> List[Dict[str, Any]]:
    findings: List[Dict[str, Any]] = []
    for page_index, page_text in enumerate(str(layout_text or "").split("\f"), start=1):
        for line_index, line in enumerate(page_text.splitlines(), start=1):
            matches = list(TABLE_CAPTION_RE.finditer(line))
            if len(matches) < 2:
                continue
            findings.append(
                {
                    "defect_id": "B2-table-caption-collision",
                    "category": "B",
                    "severity": "major",
                    "page": page_index,
                    "confidence": 0.72,
                    "reason": "pdftotext -layout shows multiple table captions on one line; inspect for table overlap.",
                    "line": line_index,
                    "evidence": line.strip()[:240],
                    "metrics": {"caption_count": len(matches)},
                }
            )
    return [_with_submission_rule_ids(finding) for finding in findings]


def find_log_findings(log_text: str, severe_overfull_pt: float = 35.0) -> List[Dict[str, Any]]:
    findings: List[Dict[str, Any]] = []
    for match in OVERFULL_RE.finditer(str(log_text or "")):
        points = float(match.group("points"))
        if points < severe_overfull_pt:
            continue
        source_lines = match.group("lines") or "unknown"
        findings.append(
            {
                "defect_id": "D2-severe-overfull-hbox",
                "category": "D",
                "severity": "critical" if points >= 120.0 else "major",
                "page": None,
                "confidence": 0.88,
                "reason": "LaTeX log reports a severe Overfull hbox above the TF visual threshold.",
                "source_lines": source_lines,
                "metrics": {"overfull_pt": points, "threshold_pt": severe_overfull_pt},
            }
        )
    return [_with_submission_rule_ids(finding) for finding in findings]


def _read_text(path: Optional[str | Path]) -> str:
    if path is None:
        return ""
    file_path = Path(path)
    if not file_path.is_file():
        return ""
    return file_path.read_text(encoding="utf-8", errors="replace")


def _strip_latex_comments(text: str) -> str:
    lines: List[str] = []
    for line in str(text or "").splitlines():
        escaped = False
        cut = len(line)
        for index, char in enumerate(line):
            if char == "\\":
                escaped = not escaped
                continue
            if char == "%" and not escaped:
                cut = index
                break
            escaped = False
        lines.append(line[:cut])
    return "\n".join(lines)


def _resolve_tex_include(base_dir: Path, include_name: str) -> Optional[Path]:
    raw = str(include_name or "").strip()
    if not raw:
        return None
    candidate = (base_dir / raw).resolve()
    candidates = [candidate]
    if candidate.suffix == "":
        candidates.append(candidate.with_suffix(".tex"))
    for path in candidates:
        try:
            path.relative_to(base_dir.resolve())
        except ValueError:
            continue
        if path.is_file():
            return path
    return None


def _collect_tex_sources(source_root: Path, main_tex: Optional[str | Path]) -> List[Tuple[Path, str]]:
    root = source_root.resolve()
    main = Path(main_tex or "")
    if not main:
        return []
    main_path = main if main.is_absolute() else root / main
    main_path = main_path.resolve()
    try:
        main_path.relative_to(root)
    except ValueError:
        return []
    if not main_path.is_file():
        return []

    out: List[Tuple[Path, str]] = []
    visited: Set[Path] = set()

    def visit(path: Path) -> None:
        resolved = path.resolve()
        if resolved in visited:
            return
        visited.add(resolved)
        text = _read_text(resolved)
        active = _strip_latex_comments(text)
        out.append((resolved, active))
        for match in INPUT_RE.finditer(active):
            child = _resolve_tex_include(root, match.group(1))
            if child is not None:
                visit(child)

    visit(main_path)
    return out


def _line_for_offset(text: str, offset: int) -> int:
    return str(text or "")[: max(0, offset)].count("\n") + 1


def find_source_findings(source_root: Optional[str | Path], main_tex: Optional[str | Path] = None) -> List[Dict[str, Any]]:
    """Find source hygiene and template-migration residue relevant to visual closure."""
    if source_root is None or main_tex is None:
        return []
    root = Path(source_root)
    if not root.exists():
        return []

    findings: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, str]] = set()
    for path, active in _collect_tex_sources(root, main_tex):
        rel = str(path.relative_to(root.resolve()))
        lowered_rel = rel.lower()
        checklist_like = "checklist" in lowered_rel or "neurips paper checklist" in active.lower()

        if checklist_like:
            for match in CHECKLIST_PLACEHOLDER_RE.finditer(active):
                key = ("C1-checklist-placeholder-token", rel)
                if key in seen:
                    continue
                seen.add(key)
                findings.append(
                    {
                        "defect_id": "C1-checklist-placeholder-token",
                        "category": "C",
                        "severity": "major",
                        "page": None,
                        "confidence": 0.92,
                        "reason": "Checklist-like source still contains TODO/placeholder answer tokens.",
                        "source_file": rel,
                        "source_line": _line_for_offset(active, match.start()),
                        "evidence": match.group(0)[:80],
                    }
                )

        for match in SOURCE_ENDMATTER_RE.finditer(active):
            prefix = active[max(0, match.start() - 80) : match.start()]
            if re.search(r"\\(?:providecommand|newcommand|renewcommand)\s*\{?\s*$", prefix, flags=re.IGNORECASE):
                continue
            window = active[max(0, match.start() - 400) : match.end() + 400].lower()
            is_page_reset = "setcounter" in match.group(0).lower() or "pagenumbering" in match.group(0).lower()
            if is_page_reset and not any(token in window for token in ("appendix", "supplement", "supplementary")):
                continue
            key = ("E1-source-template-endmatter-residue", rel)
            if key in seen:
                continue
            seen.add(key)
            findings.append(
                {
                    "defect_id": "E1-source-template-endmatter-residue",
                    "category": "E",
                    "severity": "major",
                    "page": None,
                    "confidence": 0.90,
                    "reason": "Source-template supplement/endmatter control remains active after migration.",
                    "source_file": rel,
                    "source_line": _line_for_offset(active, match.start()),
                    "evidence": match.group(0)[:120],
                }
            )

        for match in SOURCE_COMPAT_SHIM_RE.finditer(active):
            key = ("E2-source-template-compatibility-shim", rel)
            if key in seen:
                continue
            seen.add(key)
            findings.append(
                {
                    "defect_id": "E2-source-template-compatibility-shim",
                    "category": "E",
                    "severity": "major",
                    "page": None,
                    "confidence": 0.88,
                    "reason": "Source-template macro is being hidden behind a compatibility shim instead of migrated.",
                    "source_file": rel,
                    "source_line": _line_for_offset(active, match.start()),
                    "evidence": match.group(0)[:120],
                }
            )

    return [_with_submission_rule_ids(finding) for finding in findings]


def extract_pdf_layout_text(pdf_path: Path) -> Tuple[str, str, str]:
    if shutil.which("pdftotext") is None:
        return ("skipped", "", "pdftotext_unavailable")
    try:
        result = subprocess.run(
            ["pdftotext", "-layout", str(pdf_path), "-"],
            check=False,
            capture_output=True,
            text=True,
        )
    except Exception as exc:
        return ("error", "", f"pdftotext_failed:{exc}")
    if result.returncode != 0:
        return ("error", result.stdout or "", (result.stderr or "pdftotext_failed").strip())
    return ("completed", result.stdout or "", "")


def _load_render_pdf_pages_module() -> Any:
    script_path = Path(__file__).resolve().with_name("render_pdf_pages.py")
    spec = importlib.util.spec_from_file_location("texagent_render_pdf_pages", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load render helper: {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def render_all_pdf_pages(pdf_path: Path, output_dir: Path, dpi: int = 144) -> Dict[str, Any]:
    helper = _load_render_pdf_pages_module()
    page_count = helper.pdf_page_count(pdf_path)
    if not page_count:
        raise RuntimeError("Unable to determine PDF page count for full-page preflight")
    pages = helper.parse_pages("all", page_count)
    return helper.render_pages(pdf_path, output_dir, pages=pages, dpi=dpi)


def _normalize_rendered_pages(rendered_pages: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for index, item in enumerate(rendered_pages, start=1):
        if not isinstance(item, Mapping):
            continue
        page_value = item.get("page", item.get("page_index", item.get("page_number", index)))
        try:
            page = int(page_value)
        except (TypeError, ValueError):
            page = index
        path = str(item.get("path") or item.get("image_path") or "")
        if not path:
            continue
        row = dict(item)
        row["page"] = page
        row["path"] = path
        out.append(row)
    return out


def _priority_pages(findings: Iterable[Mapping[str, Any]], max_pages: int) -> List[int]:
    candidates: Dict[int, Tuple[int, float]] = {}
    for finding in findings:
        try:
            page = int(finding.get("page"))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if page <= 0:
            continue
        rank = _severity_rank(str(finding.get("severity") or "info"))
        confidence = float(finding.get("confidence") or 0.0)
        current = candidates.get(page)
        score = (rank, -confidence)
        if current is None or score < current:
            candidates[page] = score
    ordered = sorted(candidates, key=lambda page: (candidates[page][0], candidates[page][1], page))
    return ordered[:max_pages]


def _priority_objects(findings: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    objects: List[Dict[str, Any]] = []
    for finding in findings:
        defect_id = str(finding.get("defect_id") or "")
        severity = str(finding.get("severity") or "info")
        if defect_id == "D2-severe-overfull-hbox":
            objects.append(
                {
                    "kind": "log_overfull",
                    "source_lines": str(finding.get("source_lines") or "unknown"),
                    "severity": severity,
                }
            )
        elif defect_id == "B2-table-caption-collision":
            objects.append(
                {
                    "kind": "text_layout_collision",
                    "page": int(finding.get("page") or 0),
                    "defect_id": defect_id,
                    "severity": severity,
                }
            )
        elif defect_id.startswith("C1-"):
            objects.append(
                {
                    "kind": "source_hygiene",
                    "defect_id": defect_id,
                    "source_file": str(finding.get("source_file") or ""),
                    "source_line": finding.get("source_line"),
                    "severity": severity,
                }
            )
        elif defect_id.startswith("E"):
            objects.append(
                {
                    "kind": "source_template_residue",
                    "defect_id": defect_id,
                    "source_file": str(finding.get("source_file") or ""),
                    "source_line": finding.get("source_line"),
                    "severity": severity,
                }
            )
        else:
            page = finding.get("page")
            if page is None:
                continue
            objects.append(
                {
                    "kind": "visual_page",
                    "page": int(page),
                    "defect_id": defect_id,
                    "category": str(finding.get("category") or ""),
                    "severity": severity,
                }
            )
    return objects


def _gatekeeper_decision(findings: Sequence[Mapping[str, Any]]) -> str:
    if any(str(finding.get("severity") or "").lower() == "critical" for finding in findings):
        return "blocked"
    if any(not finding.get("review_only") for finding in findings):
        return "continue"
    return "pass"


def _submission_rule_hits(findings: Iterable[Mapping[str, Any]]) -> Dict[str, int]:
    hits: Dict[str, int] = {}
    for finding in findings:
        for rule_id in list(finding.get("submission_rule_ids") or []):
            key = str(rule_id or "").strip()
            if not key:
                continue
            hits[key] = hits.get(key, 0) + 1
    return dict(sorted(hits.items()))


def _next_actions(decision: str, priority_pages: Sequence[int], priority_objects: Sequence[Mapping[str, Any]]) -> List[str]:
    if decision == "pass":
        if priority_pages:
            return [f"Open pages flagged for manual review: {','.join(str(page) for page in priority_pages)}."]
        return ["Proceed with bounded manual inspection for task-critical pages before final report."]
    actions: List[str] = []
    if priority_pages:
        actions.append(f"Open priority page images manually: {','.join(str(page) for page in priority_pages)}.")
    if priority_objects:
        actions.append("Map priority objects to source owners, patch locally, recompile, and rerun preflight or targeted render.")
    if decision == "blocked":
        actions.append("Do not finalize until critical visual/log findings are repaired or explicitly reported as unresolved blockers.")
    return actions


def build_preflight_report(
    *,
    pdf_path: str | Path,
    output_dir: str | Path,
    log_path: Optional[str | Path] = None,
    source_root: Optional[str | Path] = None,
    main_tex: Optional[str | Path] = None,
    rendered_pages: Optional[Iterable[Mapping[str, Any]]] = None,
    render_all_pages: bool = True,
    dpi: int = 144,
    layout_text: Optional[str] = None,
    run_pdftotext: bool = True,
    severe_overfull_pt: float = 35.0,
    max_priority_pages: int = 12,
) -> Dict[str, Any]:
    pdf = Path(pdf_path).resolve()
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    render_status = "provided"
    render_manifest: Dict[str, Any] = {"rendered_pages": list(rendered_pages or [])}
    if rendered_pages is None and render_all_pages:
        render_status = "completed"
        render_manifest = render_all_pdf_pages(pdf, out / "pages", dpi=dpi)

    normalized_pages = _normalize_rendered_pages(render_manifest.get("rendered_pages", []))
    page_results = [
        analyze_page_image(item["path"], page=int(item["page"]), defer_whitespace=True)
        for item in normalized_pages
    ]
    grids_by_size: dict[tuple[int, int], list[list[list[bool]]]] = {}
    for result in page_results:
        if "_ink_grid" in result:
            metrics = result["metrics"]
            grids_by_size.setdefault((metrics["width"], metrics["height"]), []).append(result["_ink_grid"])
    bounds_by_size = {size: _body_bounds(grids) for size, grids in grids_by_size.items()}

    findings: List[Dict[str, Any]] = []
    for result in page_results:
        grid = result.pop("_ink_grid", None)
        if grid is not None:
            metrics = result["metrics"]
            size = (metrics["width"], metrics["height"])
            result["findings"].extend(_whitespace_findings(grid, bounds_by_size[size], result["page"], *size))
        findings.extend([
            _with_submission_rule_ids(row)
            for row in result.get("findings", [])
            if isinstance(row, Mapping)
        ])

    text_status = "skipped"
    text_reason = "pdftotext_disabled"
    text_findings: List[Dict[str, Any]] = []
    if layout_text is not None:
        text_status = "provided"
        text_reason = ""
        text_findings = find_text_layout_findings(layout_text)
    elif run_pdftotext:
        text_status, extracted_text, text_reason = extract_pdf_layout_text(pdf)
        if extracted_text:
            text_findings = find_text_layout_findings(extracted_text)
    findings.extend(text_findings)

    log_findings = find_log_findings(_read_text(log_path), severe_overfull_pt=severe_overfull_pt)
    findings.extend(log_findings)

    source_findings = find_source_findings(source_root=source_root, main_tex=main_tex)
    findings.extend(source_findings)
    findings = [_with_submission_rule_ids(finding) for finding in findings]
    source_findings = [_with_submission_rule_ids(finding) for finding in source_findings]
    rule_hits = _submission_rule_hits(findings)

    priority_pages = _priority_pages(findings, max_pages=max_priority_pages)
    priority_objects = _priority_objects(findings)
    decision = _gatekeeper_decision(findings)
    major_or_critical = [
        finding for finding in findings if str(finding.get("severity") or "").lower() in {"major", "critical"}
    ]

    report: Dict[str, Any] = {
        "schema_version": "tf_visual_preflight/v1",
        "scanner": "tf_visual_preflight.py",
        "pdf": str(pdf),
        "source_root": str(Path(source_root).resolve()) if source_root else None,
        "main_tex": str(main_tex) if main_tex else None,
        "output_dir": str(out),
        "render_status": render_status,
        "text_status": text_status,
        "text_reason": text_reason,
        "pages_rendered": len(normalized_pages),
        "pages_analyzed": sum(1 for result in page_results if str(result.get("status")) == "completed"),
        "page_summaries": [
            {
                "page": result.get("page"),
                "image_path": result.get("image_path"),
                "status": result.get("status"),
                "metrics": result.get("metrics", {}),
                "finding_count": len(result.get("findings", []) or []),
            }
            for result in page_results
        ],
        "findings": findings,
        "submission_rule_ids": sorted(rule_hits),
        "rule_hits": rule_hits,
        "source_findings": {
            "finding_count": len(source_findings),
            "findings": source_findings,
        },
        "finding_count": len(findings),
        "major_or_critical_finding_count": len(major_or_critical),
        "priority_pages": priority_pages,
        "priority_objects": priority_objects,
        "gatekeeper_decision": decision,
        "next_actions": _next_actions(decision, priority_pages, priority_objects),
    }
    report_path = out / "tf_visual_preflight_report.json"
    report["report_path"] = str(report_path)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", required=True, help="Path to the compiled PDF")
    parser.add_argument("--out", default=".texagent_visual_preflight", help="Output directory for pages and report")
    parser.add_argument("--log", default=None, help="Optional LaTeX log path")
    parser.add_argument("--source-root", default=None, help="Optional source repository root")
    parser.add_argument("--main-tex", default=None, help="Optional main TeX file")
    parser.add_argument("--dpi", type=int, default=144, help="Render DPI for full-page scan")
    parser.add_argument("--severe-overfull-pt", type=float, default=35.0)
    parser.add_argument("--max-priority-pages", type=int, default=12)
    parser.add_argument("--no-pdftotext", action="store_true", help="Skip pdftotext -layout text anomaly checks")
    args = parser.parse_args(argv)

    try:
        report = build_preflight_report(
            pdf_path=args.pdf,
            output_dir=args.out,
            log_path=args.log,
            source_root=args.source_root,
            main_tex=args.main_tex,
            dpi=args.dpi,
            run_pdftotext=not args.no_pdftotext,
            severe_overfull_pt=args.severe_overfull_pt,
            max_priority_pages=args.max_priority_pages,
        )
    except Exception as exc:
        print(f"tf_visual_preflight failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
