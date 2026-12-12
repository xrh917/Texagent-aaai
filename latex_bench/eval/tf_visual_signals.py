"""Script-side visual signal checks for typesetting/formatting PDFs.

The detector intentionally mirrors the PaperFit evaluation shape: rendered
page images become structured visual findings, and those findings become
completion-tree leaves.  It keeps dependencies optional so non-visual test
environments can still run the evaluator.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

try:  # pragma: no cover - exercised when Pillow is available
    from PIL import Image
except Exception:  # pragma: no cover - optional dependency
    Image = None  # type: ignore

try:  # pragma: no cover - exercised when NumPy is available
    import numpy as np
except Exception:  # pragma: no cover - optional dependency
    np = None  # type: ignore


DEFAULT_THRESHOLDS: Dict[str, float] = {
    "ink_threshold": 230.0,
    "dark_threshold": 70.0,
    "trailing_whitespace_ratio": 0.20,
    "trailing_whitespace_major_ratio": 0.45,
    "overflow_margin_ratio": 0.025,
    "overflow_margin_min_px": 12.0,
    "overflow_min_pixels": 80.0,
    "near_empty_content_area_ratio": 0.003,
    "two_column_min_side_ink_ratio": 0.004,
    "two_column_gutter_width_ratio": 0.055,
    "two_column_gutter_density_factor": 0.45,
    "column_imbalance_ratio": 0.16,
    "column_imbalance_major_ratio": 0.30,
    "column_void_ratio": 0.30,
    "column_void_row_ink_ratio": 0.020,
}

DEFECT_RULE_MAP: Dict[str, tuple[str, ...]] = {
    "A1-near-empty-page": (
        "visual.no_large_meaningless_whitespace",
        "paperfit_vto.A2_trailing_whitespace",
    ),
    "A2-trailing-whitespace": (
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
}


def submission_rule_ids_for_defect(defect_id: str) -> List[str]:
    defect = str(defect_id or "")
    if defect.startswith("D1"):
        return ["visual.no_major_overlap_or_clipping", "paperfit_vto.D1_overfull_hbox"]
    return list(DEFECT_RULE_MAP.get(defect, ()))


def _with_submission_rule_ids(finding: Mapping[str, Any]) -> Dict[str, Any]:
    out = dict(finding)
    existing = [
        str(item).strip()
        for item in list(out.get("submission_rule_ids") or [])
        if str(item).strip()
    ]
    rule_ids = sorted(dict.fromkeys(existing + submission_rule_ids_for_defect(str(out.get("defect_id") or ""))))
    if rule_ids:
        out["submission_rule_ids"] = rule_ids
    return out


def _submission_rule_hits(findings: Iterable[Mapping[str, Any]]) -> Dict[str, int]:
    hits: Dict[str, int] = {}
    for finding in findings:
        for rule_id in list(finding.get("submission_rule_ids") or []):
            key = str(rule_id or "").strip()
            if key:
                hits[key] = hits.get(key, 0) + 1
    return dict(sorted(hits.items()))


@dataclass
class VisualFinding:
    defect_id: str
    category: str
    severity: str
    page: int
    confidence: float
    description: str
    metrics: Dict[str, Any]
    bbox: Optional[List[int]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _thresholds(overrides: Optional[Mapping[str, Any]] = None) -> Dict[str, float]:
    out = dict(DEFAULT_THRESHOLDS)
    if isinstance(overrides, Mapping):
        for key, value in overrides.items():
            if key not in out:
                continue
            try:
                out[key] = float(value)
            except (TypeError, ValueError):
                continue
    return out


def _empty_leaf_scores() -> Dict[str, float]:
    return {
        "script_visual_signal_acceptability": 1.0,
        "no_major_overflow_or_clipping": 1.0,
        "no_large_meaningless_whitespace": 1.0,
        "double_columns_reasonably_balanced": 1.0,
        "no_new_severe_visual_defects": 1.0,
    }


def _finding_penalty(severity: str) -> float:
    sev = str(severity or "").lower()
    if sev == "critical":
        return 0.85
    if sev == "major":
        return 0.60
    if sev == "minor":
        return 0.25
    return 0.10


def _score_from_penalty(penalty: float) -> float:
    return round(max(0.0, min(1.0, 1.0 - penalty)), 4)


def _page_index(item: Mapping[str, Any], fallback: int) -> int:
    for key in ("page_index", "page", "page_number"):
        value = item.get(key)
        try:
            page = int(value)
        except (TypeError, ValueError):
            continue
        if page > 0:
            return page
    return fallback


def _load_grayscale_array(path: Path):
    if Image is None or np is None:
        return None
    with Image.open(path) as image:
        gray = image.convert("L")
        return np.asarray(gray)


def _content_bbox(mask: Any) -> Optional[List[int]]:
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if len(rows) == 0 or len(cols) == 0:
        return None
    return [int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())]


def _find_gutter(mask: Any, thresholds: Mapping[str, float]) -> Optional[int]:
    height, width = mask.shape
    lo = int(width * 0.35)
    hi = int(width * 0.65)
    if hi <= lo:
        return None
    gutter_width = max(3, int(width * thresholds["two_column_gutter_width_ratio"]))
    if gutter_width % 2 == 0:
        gutter_width += 1
    best_x = None
    best_density = 1.0
    for center in range(lo, hi):
        x0 = max(0, center - gutter_width // 2)
        x1 = min(width, center + gutter_width // 2 + 1)
        density = float(mask[:, x0:x1].mean())
        if density < best_density:
            best_density = density
            best_x = center
    if best_x is None:
        return None
    left_density = float(mask[:, :best_x].mean())
    right_density = float(mask[:, best_x:].mean())
    min_side = thresholds["two_column_min_side_ink_ratio"]
    if left_density < min_side or right_density < min_side:
        return None
    side_density = max(left_density, right_density, 1e-9)
    if best_density > side_density * thresholds["two_column_gutter_density_factor"]:
        return None
    return int(best_x)


def _longest_void_ratio(column_mask: Any, thresholds: Mapping[str, float]) -> float:
    row_density = column_mask.mean(axis=1)
    is_void = row_density < thresholds["column_void_row_ink_ratio"]
    longest = 0
    current = 0
    for value in is_void.tolist():
        if value:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return float(longest / max(1, column_mask.shape[0]))


def analyze_page_image(
    image_path: str | Path,
    *,
    page_index: int = 1,
    threshold_overrides: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Analyze one rendered page image and return PaperFit-style findings."""

    path = Path(image_path)
    thresholds = _thresholds(threshold_overrides)
    if Image is None:
        return {
            "status": "skipped",
            "skip_reason": "pillow_unavailable",
            "page": page_index,
            "image_path": str(path),
            "findings": [],
            "metrics": {},
        }
    if np is None:
        return {
            "status": "skipped",
            "skip_reason": "numpy_unavailable",
            "page": page_index,
            "image_path": str(path),
            "findings": [],
            "metrics": {},
        }
    if not path.is_file():
        return {
            "status": "error",
            "error": "rendered_page_missing",
            "page": page_index,
            "image_path": str(path),
            "findings": [],
            "metrics": {},
        }

    gray = _load_grayscale_array(path)
    if gray is None:
        return {
            "status": "error",
            "error": "rendered_page_unreadable",
            "page": page_index,
            "image_path": str(path),
            "findings": [],
            "metrics": {},
        }

    height, width = gray.shape
    ink_mask = gray < thresholds["ink_threshold"]
    dark_mask = gray < thresholds["dark_threshold"]
    bbox = _content_bbox(ink_mask)
    content_area_ratio = float(ink_mask.mean())
    findings: List[VisualFinding] = []

    if bbox is None or content_area_ratio < thresholds["near_empty_content_area_ratio"]:
        findings.append(
            VisualFinding(
                defect_id="A1-near-empty-page",
                category="A",
                severity="major",
                page=page_index,
                confidence=0.95,
                description="Rendered page has almost no visible content.",
                metrics={"content_area_ratio": round(content_area_ratio, 6)},
                bbox=None,
            )
        )
        metrics = {
            "width": int(width),
            "height": int(height),
            "content_area_ratio": round(content_area_ratio, 6),
            "content_bbox": bbox,
        }
        return {
            "status": "completed",
            "page": page_index,
            "image_path": str(path),
            "findings": [_with_submission_rule_ids(finding.to_dict()) for finding in findings],
            "metrics": metrics,
        }

    content_bottom = int(bbox[3])
    trailing_ratio = float(max(0, height - content_bottom - 1) / max(1, height))
    if trailing_ratio > thresholds["trailing_whitespace_ratio"]:
        severity = "major" if trailing_ratio >= thresholds["trailing_whitespace_major_ratio"] else "minor"
        findings.append(
            VisualFinding(
                defect_id="A2-trailing-whitespace",
                category="A",
                severity=severity,
                page=page_index,
                confidence=0.90,
                description="Large trailing whitespace below the last visible content row.",
                metrics={
                    "trailing_whitespace_ratio": round(trailing_ratio, 4),
                    "threshold": thresholds["trailing_whitespace_ratio"],
                    "content_bottom_px": content_bottom,
                },
                bbox=[0, content_bottom, int(width), int(height)],
            )
        )

    margin = max(int(thresholds["overflow_margin_min_px"]), int(min(width, height) * thresholds["overflow_margin_ratio"]))
    edge_counts = {
        "top": int(dark_mask[:margin, :].sum()),
        "bottom": int(dark_mask[height - margin :, :].sum()),
        "left": int(dark_mask[:, :margin].sum()),
        "right": int(dark_mask[:, width - margin :].sum()),
    }
    overflow_min_pixels = int(thresholds["overflow_min_pixels"])
    for side, count in edge_counts.items():
        if count <= overflow_min_pixels:
            continue
        if side == "top":
            edge_bbox = [0, 0, int(width), int(margin)]
        elif side == "bottom":
            edge_bbox = [0, int(height - margin), int(width), int(height)]
        elif side == "left":
            edge_bbox = [0, 0, int(margin), int(height)]
        else:
            edge_bbox = [int(width - margin), 0, int(width), int(height)]
        findings.append(
            VisualFinding(
                defect_id=f"D1-{side}-margin-overflow",
                category="D",
                severity="major",
                page=page_index,
                confidence=0.82,
                description=f"Dark content appears inside the {side} page margin.",
                metrics={"dark_pixel_count": count, "threshold": overflow_min_pixels, "margin_px": margin},
                bbox=edge_bbox,
            )
        )

    gutter_x = _find_gutter(ink_mask, thresholds)
    column_metrics: Dict[str, Any] = {"detected_two_column": gutter_x is not None}
    if gutter_x is not None:
        left = ink_mask[:, :gutter_x]
        right = ink_mask[:, gutter_x:]
        left_rows = left.any(axis=1)
        right_rows = right.any(axis=1)
        left_height = int(left_rows.sum())
        right_height = int(right_rows.sum())
        max_height = max(left_height, right_height, 1)
        imbalance_ratio = float(abs(left_height - right_height) / max_height)
        left_void = _longest_void_ratio(left, thresholds)
        right_void = _longest_void_ratio(right, thresholds)
        max_void = max(left_void, right_void)
        column_metrics.update(
            {
                "gutter_x": gutter_x,
                "left_column_height": left_height,
                "right_column_height": right_height,
                "height_diff_ratio": round(imbalance_ratio, 4),
                "left_max_void_ratio": round(left_void, 4),
                "right_max_void_ratio": round(right_void, 4),
            }
        )
        if imbalance_ratio > thresholds["column_imbalance_ratio"]:
            severity = "major" if imbalance_ratio >= thresholds["column_imbalance_major_ratio"] else "minor"
            findings.append(
                VisualFinding(
                    defect_id="A4-column-imbalance",
                    category="A",
                    severity=severity,
                    page=page_index,
                    confidence=0.80,
                    description="Detected two-column page has visibly imbalanced column heights.",
                    metrics={
                        "height_diff_ratio": round(imbalance_ratio, 4),
                        "threshold": thresholds["column_imbalance_ratio"],
                        "left_column_height": left_height,
                        "right_column_height": right_height,
                    },
                    bbox=None,
                )
            )
        if max_void > thresholds["column_void_ratio"]:
            findings.append(
                VisualFinding(
                    defect_id="A5-column-void",
                    category="A",
                    severity="major",
                    page=page_index,
                    confidence=0.78,
                    description="Detected long vertical void within a two-column lane.",
                    metrics={
                        "max_void_ratio": round(max_void, 4),
                        "threshold": thresholds["column_void_ratio"],
                        "left_max_void_ratio": round(left_void, 4),
                        "right_max_void_ratio": round(right_void, 4),
                    },
                    bbox=None,
                )
            )

    metrics = {
        "width": int(width),
        "height": int(height),
        "content_area_ratio": round(content_area_ratio, 6),
        "content_bbox": bbox,
        "trailing_whitespace_ratio": round(trailing_ratio, 4),
        "edge_dark_pixel_counts": edge_counts,
        "column_metrics": column_metrics,
    }
    return {
        "status": "completed",
        "page": page_index,
        "image_path": str(path),
        "findings": [_with_submission_rule_ids(finding.to_dict()) for finding in findings],
        "metrics": metrics,
    }


def _leaf_scores_from_findings(findings: Iterable[Mapping[str, Any]]) -> Dict[str, float]:
    penalties = {
        "no_major_overflow_or_clipping": 0.0,
        "no_large_meaningless_whitespace": 0.0,
        "double_columns_reasonably_balanced": 0.0,
        "no_new_severe_visual_defects": 0.0,
    }
    for finding in findings:
        defect_id = str(finding.get("defect_id") or "")
        severity = str(finding.get("severity") or "")
        penalty = _finding_penalty(severity)
        penalties["no_new_severe_visual_defects"] = max(penalties["no_new_severe_visual_defects"], penalty)
        if defect_id.startswith("D1"):
            penalties["no_major_overflow_or_clipping"] = max(
                penalties["no_major_overflow_or_clipping"],
                penalty,
            )
        if defect_id.startswith("A1") or defect_id.startswith("A2") or defect_id.startswith("A6"):
            penalties["no_large_meaningless_whitespace"] = max(
                penalties["no_large_meaningless_whitespace"],
                penalty,
            )
        if defect_id.startswith("A4") or defect_id.startswith("A5"):
            penalties["double_columns_reasonably_balanced"] = max(
                penalties["double_columns_reasonably_balanced"],
                penalty,
            )

    leaf_scores = _empty_leaf_scores()
    for leaf, penalty in penalties.items():
        leaf_scores[leaf] = _score_from_penalty(penalty)
    leaf_scores["script_visual_signal_acceptability"] = round(
        0.30 * leaf_scores["no_major_overflow_or_clipping"]
        + 0.25 * leaf_scores["no_large_meaningless_whitespace"]
        + 0.20 * leaf_scores["double_columns_reasonably_balanced"]
        + 0.25 * leaf_scores["no_new_severe_visual_defects"],
        4,
    )
    return leaf_scores


def analyze_rendered_pages(
    rendered_pages: Iterable[Mapping[str, Any]],
    *,
    threshold_overrides: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    pages = [page for page in rendered_pages if isinstance(page, Mapping)]
    if not pages:
        leaf_scores = _empty_leaf_scores()
        return {
            "status": "skipped",
            "skip_reason": "no_rendered_pages",
            "pages_analyzed": 0,
            "finding_count": 0,
            "findings": [],
            "page_results": [],
            "leaf_scores": leaf_scores,
            "score": leaf_scores["script_visual_signal_acceptability"],
            "passed": True,
            "reason": "no rendered pages available for script visual signal analysis",
        }

    page_results: List[Dict[str, Any]] = []
    findings: List[Dict[str, Any]] = []
    for idx, page in enumerate(pages, start=1):
        path = str(page.get("path") or page.get("image_path") or "")
        page_result = analyze_page_image(
            path,
            page_index=_page_index(page, idx),
            threshold_overrides=threshold_overrides,
        )
        page_results.append(page_result)
        findings.extend([
            _with_submission_rule_ids(item)
            for item in page_result.get("findings", [])
            if isinstance(item, Mapping)
        ])

    leaf_scores = _leaf_scores_from_findings(findings)
    rule_hits = _submission_rule_hits(findings)
    major_or_critical = [
        finding
        for finding in findings
        if str(finding.get("severity") or "").lower() in {"major", "critical"}
    ]
    score = leaf_scores["script_visual_signal_acceptability"]
    status = "completed"
    if all(str(page.get("status")) == "skipped" for page in page_results):
        status = "skipped"
    passed = score >= 0.85 and not major_or_critical
    reason = (
        "script visual signals clean"
        if passed
        else f"script visual defects remain: findings={len(findings)}, major_or_critical={len(major_or_critical)}"
    )
    if status == "skipped":
        reason = "script visual signal analysis skipped because image dependencies are unavailable"
        passed = True
        score = 1.0
        leaf_scores = _empty_leaf_scores()

    return {
        "status": status,
        "pages_analyzed": sum(1 for page in page_results if str(page.get("status")) == "completed"),
        "finding_count": len(findings),
        "major_or_critical_finding_count": len(major_or_critical),
        "findings": findings,
        "submission_rule_ids": sorted(rule_hits),
        "rule_hits": rule_hits,
        "page_results": page_results,
        "leaf_scores": leaf_scores,
        "score": round(float(score), 4),
        "passed": bool(passed),
        "reason": reason,
        "category_breakdown": _category_breakdown(findings),
        "severity_breakdown": _severity_breakdown(findings),
    }


def _category_breakdown(findings: Iterable[Mapping[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for finding in findings:
        category = str(finding.get("category") or "UNKNOWN")
        counts[category] = counts.get(category, 0) + 1
    return counts


def _severity_breakdown(findings: Iterable[Mapping[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for finding in findings:
        severity = str(finding.get("severity") or "unknown")
        counts[severity] = counts.get(severity, 0) + 1
    return counts
