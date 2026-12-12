"""Deterministic fixed-crop visual scoring for LaTeX reconstruction cases."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence


OFFICIAL_SCORE = "visual_pixel_similarity"
PIXEL_METRIC = "foreground_pixel_similarity"


def is_visual_pixel_case(case: Mapping[str, Any]) -> bool:
    evaluation = case.get("evaluation")
    return isinstance(evaluation, Mapping) and evaluation.get("official_score") == OFFICIAL_SCORE


def validate_contract(case: Mapping[str, Any]) -> list[str]:
    evaluation = case.get("evaluation")
    if not isinstance(evaluation, Mapping):
        return ["evaluation must be an object"]

    errors: list[str] = []
    reference_image = evaluation.get("reference_image")
    if not isinstance(reference_image, str) or not reference_image.strip():
        errors.append("reference_image must be a non-empty string")

    for key in ("pdf_page", "dpi"):
        value = evaluation.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            errors.append(f"{key} must be a positive integer")

    crop_box = evaluation.get("crop_box")
    if (
        not isinstance(crop_box, list)
        or len(crop_box) != 4
        or any(isinstance(value, bool) or not isinstance(value, int) for value in crop_box)
    ):
        errors.append("crop_box must contain four integers")
    elif crop_box[0] < 0 or crop_box[1] < 0 or crop_box[2] <= crop_box[0] or crop_box[3] <= crop_box[1]:
        errors.append("crop_box must be a non-empty [left, top, right, bottom] rectangle")

    if evaluation.get("pixel_metric") != PIXEL_METRIC:
        errors.append(f"pixel_metric must be {PIXEL_METRIC!r}")

    tolerance = evaluation.get("pixel_tolerance")
    if isinstance(tolerance, bool) or not isinstance(tolerance, int) or tolerance < 0 or tolerance > 255:
        errors.append("pixel_tolerance must be an integer from 0 to 255")

    if evaluation.get("alignment_search_px", 0) != 0:
        errors.append("alignment_search_px must be 0 for fixed-crop scoring")

    snapshot = case.get("repo_snapshot")
    if not isinstance(snapshot, Mapping):
        input_obj = case.get("input")
        snapshot = input_obj.get("repo_snapshot") if isinstance(input_obj, Mapping) else None
    root_dir = snapshot.get("root_dir") if isinstance(snapshot, Mapping) else None
    if not isinstance(root_dir, str) or not root_dir.strip():
        errors.append("repo_snapshot.root_dir must be a non-empty string")
    elif isinstance(reference_image, str) and reference_image.strip():
        reference_path = Path(root_dir) / reference_image
        if not reference_path.is_file():
            errors.append(f"reference_image does not exist: {reference_path}")

    return errors


def source_contract_gate(case: Mapping[str, Any], workspace: Path) -> Dict[str, Any]:
    input_obj = case.get("input") if isinstance(case.get("input"), Mapping) else {}
    payload = input_obj.get("payload") if isinstance(input_obj.get("payload"), Mapping) else {}
    data = payload.get("data") if isinstance(payload.get("data"), Mapping) else {}
    target_files = case.get("target_files") if isinstance(case.get("target_files"), list) else []
    target_file = str(payload.get("target_file") or (target_files[0] if target_files else "main.tex"))
    target_path = workspace / target_file
    if not target_path.is_file():
        return {"passed": False, "score": 0.0, "reason": "target_file_missing", "target_file": target_file}

    source = target_path.read_text(encoding="utf-8", errors="replace")
    before = str(data.get("before_anchor") or "")
    after = str(data.get("after_anchor") or "")
    before_count = source.count(before) if before else 0
    after_count = source.count(after) if after else 0
    before_index = source.find(before) if before else -1
    after_index = source.find(after, before_index + len(before)) if before_index >= 0 and after else -1
    insertion = source[before_index + len(before) : after_index] if before_index >= 0 and after_index >= 0 else ""

    evaluation = case.get("evaluation") if isinstance(case.get("evaluation"), Mapping) else {}
    editable_gate = (
        evaluation.get("editable_latex_hard_gate")
        if isinstance(evaluation.get("editable_latex_hard_gate"), Mapping)
        else {}
    )
    forbidden_pattern = str(editable_gate.get("forbidden_pattern") or r"\\includegraphics")
    try:
        forbidden_match = bool(re.search(forbidden_pattern, insertion))
        pattern_error = ""
    except re.error as exc:
        forbidden_match = True
        pattern_error = str(exc)

    constraints = payload.get("constraints") if isinstance(payload.get("constraints"), Mapping) else {}
    required_environment = str(constraints.get("environment") or "").strip()
    environment_present = True
    if required_environment:
        environment_present = bool(
            re.search(r"\\begin\{" + re.escape(required_environment) + r"\*?\}", insertion)
        )

    passed = (
        before_count == 1
        and after_count == 1
        and before_index >= 0
        and after_index > before_index
        and bool(insertion.strip())
        and environment_present
        and not forbidden_match
    )
    return {
        "passed": passed,
        "score": 1.0 if passed else 0.0,
        "reason": "ok" if passed else "source_contract_failed",
        "target_file": target_file,
        "before_anchor_count": before_count,
        "after_anchor_count": after_count,
        "content_between_anchors": bool(insertion.strip()),
        "required_environment": required_environment,
        "environment_between_anchors": environment_present,
        "forbidden_pattern_between_anchors": forbidden_match,
        "forbidden_pattern_error": pattern_error,
        "inserted_characters": len(insertion.strip()),
    }


def _pdftoppm() -> str:
    resolved = shutil.which("pdftoppm")
    if resolved:
        return resolved
    raise FileNotFoundError("required tool not found: pdftoppm")


def render_fixed_crop(
    pdf_path: Path,
    *,
    page: int,
    dpi: int,
    crop_box: Sequence[int],
    artifact_dir: Path,
) -> Dict[str, Any]:
    from PIL import Image

    artifact_dir.mkdir(parents=True, exist_ok=True)
    render_prefix = artifact_dir / "candidate_page"
    command = [
        _pdftoppm(),
        "-f", str(page),
        "-l", str(page),
        "-singlefile",
        "-png",
        "-r", str(dpi),
        str(pdf_path),
        str(render_prefix),
    ]
    try:
        result = subprocess.run(
            command,
            cwd=artifact_dir,
            env=dict(os.environ),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return {"passed": False, "score": 0.0, "reason": "render_timeout", "error": str(exc)}
    except (FileNotFoundError, OSError) as exc:
        return {"passed": False, "score": 0.0, "reason": "render_tool_unavailable", "error": str(exc)}

    page_path = render_prefix.with_suffix(".png")
    if result.returncode != 0 or not page_path.is_file():
        return {
            "passed": False,
            "score": 0.0,
            "reason": "render_failed",
            "returncode": result.returncode,
            "log_excerpt": ((result.stdout or "") + "\n" + (result.stderr or ""))[-4000:],
        }

    left, top, right, bottom = [int(value) for value in crop_box]
    with Image.open(page_path) as page_image:
        if left < 0 or top < 0 or right > page_image.width or bottom > page_image.height:
            return {
                "passed": False,
                "score": 0.0,
                "reason": "crop_out_of_bounds",
                "page_size": [page_image.width, page_image.height],
                "crop_box": [left, top, right, bottom],
            }
        crop = page_image.convert("RGB").crop((left, top, right, bottom))
        crop_path = artifact_dir / "candidate_crop.png"
        crop.save(crop_path)

    return {
        "passed": True,
        "score": 1.0,
        "reason": "ok",
        "page_path": str(page_path),
        "crop_path": str(crop_path),
        "crop_box": [left, top, right, bottom],
        "crop_size": [right - left, bottom - top],
    }


def foreground_pixel_metrics(candidate_path: Path, reference_path: Path, *, tolerance: int) -> Dict[str, Any]:
    import numpy as np
    from PIL import Image

    with Image.open(candidate_path) as candidate_image, Image.open(reference_path) as reference_image:
        candidate = np.asarray(candidate_image.convert("RGB"), dtype=np.int16)
        reference = np.asarray(reference_image.convert("RGB"), dtype=np.int16)

    if candidate.shape != reference.shape:
        raise ValueError(f"image size mismatch: candidate={candidate.shape}, reference={reference.shape}")

    difference = np.abs(candidate - reference)
    max_channel_difference = difference.max(axis=2)
    candidate_foreground = candidate.min(axis=2) < 250
    reference_foreground = reference.min(axis=2) < 250
    foreground_union = np.logical_or(candidate_foreground, reference_foreground)
    foreground_intersection = np.logical_and(candidate_foreground, reference_foreground)
    union_count = int(foreground_union.sum())
    intersection_count = int(foreground_intersection.sum())
    if union_count == 0:
        foreground_similarity = tolerant_match = foreground_iou = 1.0
    else:
        foreground_similarity = float((1.0 - max_channel_difference[foreground_union] / 255.0).mean())
        tolerant_match = float((max_channel_difference[foreground_union] <= tolerance).mean())
        foreground_iou = intersection_count / union_count

    full_crop_similarity = float(1.0 - difference.mean() / 255.0)
    return {
        PIXEL_METRIC: round(max(0.0, min(1.0, foreground_similarity)), 6),
        "foreground_tolerant_match": round(tolerant_match, 6),
        "foreground_iou": round(foreground_iou, 6),
        "full_crop_pixel_similarity": round(max(0.0, min(1.0, full_crop_similarity)), 6),
        "foreground_union_pixels": union_count,
    }


def score_fixed_crop(
    case: Mapping[str, Any],
    *,
    pdf_path: Path,
    artifact_dir: Path,
) -> Dict[str, Any]:
    evaluation = case["evaluation"]
    render = render_fixed_crop(
        pdf_path,
        page=int(evaluation["pdf_page"]),
        dpi=int(evaluation["dpi"]),
        crop_box=evaluation["crop_box"],
        artifact_dir=artifact_dir,
    )
    if not render.get("passed"):
        return {"passed": False, "completion": 0.0, "render": render, "metrics": {}}

    snapshot = case.get("repo_snapshot")
    if not isinstance(snapshot, Mapping):
        snapshot = case["input"]["repo_snapshot"]
    reference_path = Path(str(snapshot["root_dir"])) / str(evaluation["reference_image"])
    try:
        metrics = foreground_pixel_metrics(
            Path(str(render["crop_path"])),
            reference_path,
            tolerance=int(evaluation["pixel_tolerance"]),
        )
    except (OSError, ValueError) as exc:
        return {
            "passed": False,
            "completion": 0.0,
            "render": render,
            "metrics": {},
            "reason": "pixel_comparison_failed",
            "error": str(exc),
        }
    return {
        "passed": True,
        "completion": metrics[PIXEL_METRIC],
        "render": render,
        "metrics": metrics,
        "reference_image": str(reference_path),
    }
