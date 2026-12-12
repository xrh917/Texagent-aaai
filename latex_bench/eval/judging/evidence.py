"""Helpers for building packaged evidence bundles."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List

try:
    from latex_bench.utils.runtime_case_contract import runtime_public_instruction
except Exception:  # pragma: no cover - direct script invocation fallback
    from utils.runtime_case_contract import runtime_public_instruction


def _dict_or_empty(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _excerpt(excerpt_id: str, source_path: str, text: str, max_chars: int | None = 800) -> Dict[str, Any]:
    if max_chars is None:
        clipped = text
    else:
        clipped = text[:max_chars]
    return {"id": excerpt_id, "source_path": source_path, "text": clipped}


def _render_artifact_summary(render_artifacts: Dict[str, Any] | None) -> str:
    if not isinstance(render_artifacts, dict):
        return ""
    compiled_outputs = render_artifacts.get("compiled_outputs", [])
    rendered_pages = render_artifacts.get("rendered_pages", [])
    page_selection = render_artifacts.get("page_selection", {})
    if not compiled_outputs and not rendered_pages:
        return ""
    lines: List[str] = []
    if isinstance(compiled_outputs, list) and compiled_outputs:
        labels = []
        for item in compiled_outputs:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role", "") or "artifact")
            pdf_path = str(item.get("pdf_path", "") or "")
            labels.append(f"{role}: {pdf_path}")
        if labels:
            lines.append("Compiled PDFs: " + "; ".join(labels))
    if isinstance(rendered_pages, list) and rendered_pages:
        page_labels = []
        for item in rendered_pages:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role", "") or "artifact")
            page_index = int(item.get("page_index", 0) or 0)
            page_labels.append(f"{role} page {page_index}")
        if page_labels:
            lines.append("Rendered pages: " + ", ".join(page_labels))
    selected_pages: List[int] = []
    preserve_pages: List[int] = []
    if isinstance(page_selection, dict):
        selected_pages = [
            int(page)
            for page in list(page_selection.get("selected_pages", []) or [])
            if isinstance(page, int) or (isinstance(page, str) and str(page).isdigit())
        ]
        preserve_pages = [
            int(page)
            for page in list(page_selection.get("must_preserve_pages", []) or [])
            if isinstance(page, int) or (isinstance(page, str) and str(page).isdigit())
        ]
        selection_source = str(page_selection.get("selection_source", "") or "").strip()
        if selection_source:
            lines.append(f"Page selection source: {selection_source}")
        primary_target_pages = [
            int(page)
            for page in list(page_selection.get("primary_target_pages", []) or [])
            if isinstance(page, int) or (isinstance(page, str) and str(page).isdigit())
        ]
        if primary_target_pages:
            lines.append("Primary target pages: " + ", ".join(str(page) for page in primary_target_pages))
        if preserve_pages:
            lines.append("Must-preserve pages: " + ", ".join(str(page) for page in preserve_pages))
        if selected_pages:
            lines.append("Selected pages: " + ", ".join(str(page) for page in selected_pages))
        reason = str(page_selection.get("page_selection_reason", "") or "").strip()
        if reason:
            lines.append(f"Page selection reason: {reason}")
        preserve_reason = str(page_selection.get("must_preserve_page_reason", "") or "").strip()
        if preserve_reason:
            lines.append(f"Must-preserve page reason: {preserve_reason}")
        target_region_hint = str(page_selection.get("target_region_hint", "") or "").strip()
        if target_region_hint:
            lines.append(f"Target region hint: {target_region_hint}")
    if not selected_pages and isinstance(rendered_pages, list) and rendered_pages:
        inferred_pages = []
        for item in rendered_pages:
            if not isinstance(item, dict):
                continue
            page_index = int(item.get("page_index", 0) or 0)
            if page_index > 0 and page_index not in inferred_pages:
                inferred_pages.append(page_index)
        if inferred_pages:
            lines.append("Selected pages: " + ", ".join(str(page) for page in inferred_pages))
    return "\n".join(lines)


def _truncate_text(value: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(value) <= limit:
        return value
    return value[:limit] + "... [truncated]"


def _string_list(value: Any) -> List[str]:
    if isinstance(value, str):
        stripped = value.strip()
        return [stripped] if stripped else []
    if not isinstance(value, list):
        return []
    items: List[str] = []
    for item in value:
        if isinstance(item, str) and item.strip():
            items.append(item.strip())
    return items


def _payload(case: Dict[str, Any]) -> Dict[str, Any]:
    input_payload = _dict_or_empty(_dict_or_empty(case.get("input")).get("payload"))
    if input_payload:
        return input_payload
    return _dict_or_empty(_dict_or_empty(case.get("family_payload")).get("payload"))


def _resolve_anchor_text(payload: Dict[str, Any]) -> str:
    anchor = payload.get("insertion_anchor")
    if isinstance(anchor, str):
        return anchor.replace("\\n", "\n").strip()
    if isinstance(anchor, dict):
        for key in ("unique_sentence", "after_text", "before_text", "text", "anchor"):
            value = anchor.get(key)
            if isinstance(value, str) and value.strip():
                return value.replace("\\n", "\n").strip()
    for key in ("anchor_text", "anchor", "after_text", "before_text"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.replace("\\n", "\n").strip()
    return ""


def _resolve_anchor_text_from_case(case: Dict[str, Any]) -> str:
    payload = _payload(case)
    anchor = _resolve_anchor_text(payload)
    if anchor:
        return anchor

    instruction = runtime_public_instruction(case)
    if isinstance(instruction, str) and instruction.strip():
        # Prefer explicit single-quoted sentence anchors used by CG prompts.
        m = re.search(r"immediately\s+AFTER\s+the\s+sentence\s+'([^']+)'", instruction, flags=re.IGNORECASE)
        if m:
            return str(m.group(1) or "").strip()
        # Fallback: double-quoted anchor sentence.
        m = re.search(r'immediately\s+AFTER\s+the\s+sentence\s+"([^"]+)"', instruction, flags=re.IGNORECASE)
        if m:
            return str(m.group(1) or "").strip()
    return ""


def _env_names_for_artifact(artifact_type: str) -> List[str]:
    if artifact_type == "table":
        return ["table", "table*", "sidewaystable", "longtable", "tabular", "tabular*", "tabularx"]
    if artifact_type == "figure":
        return ["figure", "figure*", "subfigure"]
    if artifact_type == "equation":
        return ["equation", "equation*", "align", "align*", "gather", "gather*", "multline", "multline*"]
    if artifact_type == "algorithm":
        return ["algorithm", "algorithm*", "algorithmic", "algorithm2e"]
    return [artifact_type] if artifact_type else []


def _extract_environment_from_text(text: str, start_at: int, env_names: List[str]) -> str:
    escaped = [re.escape(env) for env in env_names if env]
    if not escaped:
        return ""
    pattern = r"\\begin\{(" + "|".join(escaped) + r")\}(?:\[[^\]]*\])?"
    match = re.search(pattern, text[start_at:])
    if not match:
        return ""
    begin = start_at + match.start()
    env = match.group(1)
    end_match = re.search(r"\\end\{" + re.escape(env) + r"\}", text[begin:])
    if end_match:
        end = begin + end_match.end()
        return text[begin:end]
    return text[begin:begin + 2500]


def _collect_cg_inserted_artifact_views(case: Dict[str, Any], workspace: str | None) -> Dict[str, str]:
    payload = _payload(case)
    target_file = str(payload.get("target_file", "") or "").strip()
    if not workspace or not target_file:
        return {"inserted_artifact": "", "anchor_context_before": "", "anchor_context_after": ""}
    workspace_path = Path(workspace)
    candidates = [workspace_path / target_file]
    if target_file.startswith("repo/"):
        candidates.append(workspace_path / target_file[len("repo/"):])
    else:
        candidates.append(workspace_path / "repo" / target_file)
    path = next((candidate for candidate in candidates if candidate.exists()), candidates[0])
    if not path.exists():
        return {"inserted_artifact": "", "anchor_context_before": "", "anchor_context_after": ""}
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return {"inserted_artifact": "", "anchor_context_before": "", "anchor_context_after": ""}
    anchor = _resolve_anchor_text(payload)
    anchor_idx = text.find(anchor) if anchor else -1
    artifact_type = str(payload.get("artifact_type", "") or "").strip()
    search_start = anchor_idx + len(anchor) if anchor_idx >= 0 else 0
    artifact = _extract_environment_from_text(text, search_start, _env_names_for_artifact(artifact_type))
    if not artifact and anchor_idx > 0:
        artifact = _extract_environment_from_text(text, max(0, anchor_idx - 2500), _env_names_for_artifact(artifact_type))
    if not artifact:
        # Fallback: extract the first matching environment from the file.
        artifact = _extract_environment_from_text(text, 0, _env_names_for_artifact(artifact_type))
    before = text[max(0, anchor_idx - 1200):anchor_idx + len(anchor)] if anchor_idx >= 0 else ""
    after = text[anchor_idx:anchor_idx + 3000] if anchor_idx >= 0 else ""
    if anchor_idx < 0 and artifact:
        artifact_idx = text.find(artifact)
        if artifact_idx >= 0:
            before = text[max(0, artifact_idx - 1200):artifact_idx]
            after = text[artifact_idx:artifact_idx + 3000]
    return {
        "inserted_artifact": artifact,
        "anchor_context_before": before,
        "anchor_context_after": after,
    }


def _dedupe_preserve_order(items: List[str]) -> List[str]:
    seen: set[str] = set()
    ordered: List[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        ordered.append(item)
    return ordered


def _get_case_field(case: Dict[str, Any], group_key: str, field: str) -> Any:
    grouped = case.get(group_key)
    if isinstance(grouped, dict):
        value = grouped.get(field)
        if value not in (None, "", [], {}):
            return value
    value = case.get(field)
    if value not in (None, "", [], {}):
        return value
    return None


def _public_instruction(case: Dict[str, Any]) -> str:
    return runtime_public_instruction(case)


def _normalize_checklist_items(items: Any, *, prefix: str) -> List[Dict[str, Any]]:
    if not isinstance(items, list):
        return []
    normalized: List[Dict[str, Any]] = []
    for index, item in enumerate(items, start=1):
        if isinstance(item, str):
            question = item.strip()
            if not question:
                continue
            normalized.append(
                {
                    "id": f"{prefix}_{index:02d}",
                    "question": question,
                    "weight": 1.0,
                    "must_cover": [],
                    "must_not_claim": [],
                }
            )
            continue
        if not isinstance(item, dict):
            continue
        question = str(item.get("question") or item.get("text") or item.get("item") or item.get("label") or "").strip()
        if not question:
            continue
        normalized.append(
            {
                "id": str(item.get("id") or f"{prefix}_{index:02d}"),
                "question": question,
                "weight": float(item.get("weight", 1.0) or 1.0),
                "must_cover": list(item.get("must_cover", []) or []),
                "must_not_claim": list(item.get("must_not_claim", []) or []),
            }
        )
    return normalized


def _default_family_checklist(task_family: str) -> List[str]:
    if task_family == "typesetting_formatting":
        return [
            "The requested formatting issue is resolved at the final rendered or structural target layer.",
            "The surrounding document structure and referenced local content remain intact.",
            "The document still builds cleanly without forbidden shortcuts or collateral layout regressions.",
        ]
    return [
        "The requested content update is present in the intended target artifact or location.",
        "The public task contract and required success conditions are satisfied.",
        "Protected content and non-target structure are preserved while completing the edit.",
    ]


def _resolve_target_files(case: Dict[str, Any]) -> List[str]:
    targets = [str(path).strip() for path in list(case.get("target_files") or []) if str(path).strip()]

    scope_targets = _dict_or_empty(case.get("scope")).get("target_files")
    if isinstance(scope_targets, list):
        for path in scope_targets:
            p = str(path).strip()
            if p and p not in targets:
                targets.append(p)

    payload_target = _dict_or_empty(_dict_or_empty(case.get("input")).get("payload")).get("target_file")
    if isinstance(payload_target, str) and payload_target.strip() and payload_target.strip() not in targets:
        targets.insert(0, payload_target.strip())

    family_payload_target = _dict_or_empty(_dict_or_empty(case.get("family_payload")).get("payload")).get("target_file")
    if isinstance(family_payload_target, str) and family_payload_target.strip() and family_payload_target.strip() not in targets:
        targets.insert(0, family_payload_target.strip())

    if not targets:
        fallback = str(_dict_or_empty(_dict_or_empty(case.get("family_payload")).get("payload")).get("target_file", "") or "").strip()
        if fallback:
            targets = [fallback]
    return targets


def _resolve_repo_root(case: Dict[str, Any]) -> str:
    top = case.get("repo_snapshot")
    if isinstance(top, dict) and top.get("root_dir"):
        return str(top.get("root_dir") or "")
    nested = _dict_or_empty(case.get("input")).get("repo_snapshot")
    if isinstance(nested, dict) and nested.get("root_dir"):
        return str(nested.get("root_dir") or "")
    return ""


def _read_relative_text(root_dir: str, relative_path: str) -> str:
    if not root_dir or not relative_path:
        return ""
    candidate = Path(root_dir) / relative_path
    if not candidate.exists() or not candidate.is_file():
        return ""
    try:
        return candidate.read_text(encoding="utf-8")
    except Exception:
        try:
            return candidate.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            return ""


def _resolve_existing_relative_path(root_dir: str, workspace: str | None, relative_path: str) -> str:
    rel = str(relative_path or "").strip()
    if not rel:
        return ""
    candidate = Path(rel)
    if candidate.is_absolute():
        return str(candidate) if candidate.exists() and candidate.is_file() else ""
    roots = [root_dir, workspace or ""]
    for root in roots:
        if not root:
            continue
        for path in (Path(root) / rel, Path(root) / "repo" / rel):
            if path.exists() and path.is_file():
                return str(path)
    return ""


def _collect_solver_visible_assets(case: Dict[str, Any], workspace: str | None) -> List[Dict[str, Any]]:
    root_dir = _resolve_repo_root(case)
    assets: List[Dict[str, Any]] = []
    for index, raw_path in enumerate(list(case.get("solver_visible_assets", []) or []), start=1):
        if not isinstance(raw_path, str) or not raw_path.strip():
            continue
        resolved = _resolve_existing_relative_path(root_dir, workspace, raw_path)
        if not resolved:
            continue
        suffix = Path(resolved).suffix.lower()
        if suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
            continue
        mime_type = "image/jpeg" if suffix in {".jpg", ".jpeg"} else f"image/{suffix.lstrip('.')}"
        assets.append(
            {
                "id": f"solver_visible_asset_{index}",
                "role": "solver_visible_asset",
                "path": resolved,
                "source_path": raw_path,
                "mime_type": mime_type,
            }
        )
    return assets


def _collect_source_views(case: Dict[str, Any], workspace: str | None) -> Dict[str, List[Dict[str, Any]]]:
    repo_root = _resolve_repo_root(case)
    target_files = _resolve_target_files(case)
    anchor = _resolve_anchor_text_from_case(case)
    before: List[Dict[str, Any]] = []
    after: List[Dict[str, Any]] = []

    def _anchored_window(text: str, anchor_text: str) -> str:
        if not text:
            return ""
        if not anchor_text:
            return text
        idx = text.find(anchor_text)
        if idx < 0:
            return text
        # CG semantic judging often needs the paragraph following the anchor:
        # e.g. method comparison claims can be immediately after the insertion
        # point. Keep a wider asymmetric window while still bounded.
        start = max(0, idx - 4000)
        end = min(len(text), idx + len(anchor_text) + 9000)
        return text[start:end]

    for rel_path in target_files[:2]:
        before_text = _read_relative_text(repo_root, rel_path)
        if before_text:
            before.append({"path": rel_path, "text": _anchored_window(before_text, anchor), "truncated": False})
        after_text = _read_relative_text(workspace or "", rel_path)
        if after_text:
            after.append({"path": rel_path, "text": _anchored_window(after_text, anchor), "truncated": False})
    return {"before": before, "after": after}


def _build_summary_payload(checker_results: Dict[str, Any], compile_success: bool | None) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    lines: List[str] = []
    if compile_success is not None:
        lines.append(f"compile_success={compile_success}")
    for key, value in checker_results.items():
        if not isinstance(value, dict):
            continue
        row: Dict[str, Any] = {"check": key}
        if "passed" in value:
            row["passed"] = value.get("passed")
        if value.get("score") is not None:
            row["score"] = value.get("score")
        if value.get("reason") not in (None, ""):
            row["reason"] = value.get("reason")
        checks.append(row)
        parts: List[str] = []
        if "passed" in row:
            parts.append(f"passed={row['passed']}")
        if "score" in row:
            parts.append(f"score={row['score']}")
        if "reason" in row:
            parts.append(f"reason={row['reason']}")
        if parts:
            lines.append(f"{key}: " + ", ".join(parts))
    return {
        "compile_success": compile_success,
        "checks": checks,
        "text_summary": "\n".join(lines),
    }


def _resolve_compiled_pdf_path(render_artifacts: Dict[str, Any] | None, workspace: str | None) -> Path | None:
    if not isinstance(render_artifacts, dict):
        return None
    compiled_outputs = render_artifacts.get("compiled_outputs", [])
    if not isinstance(compiled_outputs, list):
        return None
    for row in compiled_outputs:
        if not isinstance(row, dict):
            continue
        raw_path = str(row.get("pdf_path", "") or "").strip()
        if not raw_path:
            continue
        path = Path(raw_path)
        if not path.is_absolute() and workspace:
            path = Path(workspace) / path
        if path.exists() and path.is_file():
            return path
    return None


def _scan_rendered_pdf_integrity(
    render_artifacts: Dict[str, Any] | None,
    workspace: str | None,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "scan_status": "not_requested",
        "page_count": 0,
        "near_empty_pages_nonterminal": [],
        "near_empty_page_count_nonterminal": 0,
        "large_blank_pages_nonterminal": [],
        "large_blank_page_count_nonterminal": 0,
        "references_section_present": False,
        "reference_like_entry_count_tail": 0,
        "unresolved_citation_marker_count": 0,
        "tail_excerpt": "rendered_pdf_not_available",
    }
    pdf_path = _resolve_compiled_pdf_path(render_artifacts, workspace)
    if pdf_path is None:
        result["scan_status"] = "compiled_pdf_missing"
        return result
    if shutil.which("pdftotext") is None:
        result["scan_status"] = "pdftotext_missing"
        return result
    try:
        proc = subprocess.run(
            ["pdftotext", "-layout", str(pdf_path), "-"],
            cwd=workspace or str(pdf_path.parent),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=45,
            check=False,
        )
    except Exception:
        result["scan_status"] = "pdftotext_failed"
        return result
    if int(proc.returncode or 0) != 0:
        result["scan_status"] = f"pdftotext_rc_{int(proc.returncode or 0)}"
        return result

    full_text = str(proc.stdout or "")
    pages_raw = full_text.split("\f")
    if pages_raw and not pages_raw[-1].strip():
        pages_raw = pages_raw[:-1]
    if not pages_raw:
        pages_raw = [full_text]

    total_pages = len(pages_raw)
    near_empty_nonterminal: List[int] = []
    large_blank_nonterminal: List[int] = []
    for page_idx, page_text in enumerate(pages_raw, start=1):
        visible_chars = len(re.sub(r"\s+", "", page_text))
        if page_idx < total_pages and visible_chars < 120:
            near_empty_nonterminal.append(page_idx)

    # Image-based large-blank detection for non-terminal pages.
    # pdftotext drops trailing blank lines, so text-only density is unreliable.
    rendered_rows = list((render_artifacts or {}).get("rendered_pages", []) or []) if isinstance(render_artifacts, dict) else []
    if rendered_rows:
        try:
            from PIL import Image  # type: ignore
        except Exception:
            Image = None  # type: ignore
        if Image is not None:
            for row in rendered_rows:
                if not isinstance(row, dict):
                    continue
                page_idx = int(row.get("page_index", 0) or 0)
                if page_idx <= 0 or page_idx >= total_pages:
                    continue
                raw_path = str(row.get("path", "") or "").strip()
                if not raw_path:
                    continue
                img_path = Path(raw_path)
                if not img_path.is_absolute() and workspace:
                    img_path = Path(workspace) / img_path
                if not img_path.exists():
                    continue
                try:
                    img = Image.open(img_path).convert("L")
                    hist = img.histogram()
                    total_px = float(sum(hist)) or 1.0
                    white_ratio = float(sum(hist[246:256])) / total_px
                    dark_ratio = float(sum(hist[:181])) / total_px
                except Exception:
                    continue
                # Strong signal: mostly white page with very sparse dark ink.
                if white_ratio >= 0.95 and dark_ratio <= 0.03:
                    large_blank_nonterminal.append(page_idx)
    if near_empty_nonterminal:
        large_blank_nonterminal.extend(near_empty_nonterminal)
    large_blank_nonterminal = sorted({int(page) for page in large_blank_nonterminal if int(page) > 0})

    tail_pages = pages_raw[-2:] if len(pages_raw) >= 2 else pages_raw
    tail_text = "\n\n--- PAGE BREAK ---\n\n".join(page.strip() for page in tail_pages if page.strip())
    if not tail_text.strip():
        tail_text = "tail_pages_text_empty"
    references_heading = bool(
        re.search(r"(?im)^\s*(references|bibliography)\s*$", full_text)
    )
    reference_like_entry_count_tail = len(
        re.findall(r"(?m)^\s*(?:\[\d+\]|\d+\.)\s+\S", "\n".join(tail_pages))
    )
    references_section_present = bool(
        references_heading
        or reference_like_entry_count_tail >= 3
    )
    unresolved_citation_marker_count = len(
        re.findall(r"\[\s*\?(?:\s*,\s*\?)*\s*\]", full_text)
    )
    result.update(
        {
            "scan_status": "ok",
            "page_count": total_pages,
            "near_empty_pages_nonterminal": near_empty_nonterminal,
            "near_empty_page_count_nonterminal": len(near_empty_nonterminal),
            "large_blank_pages_nonterminal": large_blank_nonterminal,
            "large_blank_page_count_nonterminal": len(large_blank_nonterminal),
            "references_section_present": references_section_present,
            "reference_like_entry_count_tail": reference_like_entry_count_tail,
            "unresolved_citation_marker_count": unresolved_citation_marker_count,
            "tail_excerpt": _truncate_text(tail_text, 1400),
        }
    )
    return result


def _resolve_case_checklist(case: Dict[str, Any]) -> List[Dict[str, Any]]:
    explicit = _get_case_field(case, "completion_metadata", "case_checklist")
    if explicit not in (None, "", [], {}):
        return _normalize_checklist_items(explicit, prefix="case_checklist")
    return []


def _synthesize_task_outcome(task_family: str, case: Dict[str, Any]) -> str:
    explicit = _get_case_field(case, "completion_metadata", "task_outcome")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    render_goal = str(case.get("render_goal", "") or "").strip()
    if task_family == "typesetting_formatting" and render_goal:
        return render_goal
    success_conditions = _string_list(case.get("success_conditions"))
    if success_conditions:
        return "Satisfy the declared target state: " + "; ".join(success_conditions[:3])
    required_to_fix = _string_list(case.get("required_to_fix"))
    if required_to_fix:
        return "Resolve the stated task issue: " + "; ".join(required_to_fix[:2])
    public_instruction = _public_instruction(case)
    if public_instruction:
        return public_instruction
    if task_family == "typesetting_formatting":
        return "Resolve the requested formatting issue at the target rendered or source location."
    return "Complete the requested content edit within the allowed scope."


def _resolve_required_checks(task_family: str, case: Dict[str, Any], compile_success: bool | None) -> List[str]:
    explicit = _get_case_field(case, "completion_metadata", "required_checks")
    if explicit not in (None, "", [], {}):
        return _dedupe_preserve_order(_string_list(explicit))
    checks = _string_list(case.get("success_conditions"))
    if compile_success is not None and task_family != "typesetting_formatting":
        checks.append("Document compiles successfully after the change.")
    if not checks:
        checks = _string_list(case.get("required_to_fix"))
    return _dedupe_preserve_order(checks)


def _resolve_cg_public_required_checks(case: Dict[str, Any], compile_success: bool | None) -> List[str]:
    """Required checks shown to CG LLM judge should be public-contract only."""
    checks = [_public_instruction(case)]
    if compile_success is not None:
        checks.append("Document compiles successfully after the change.")
    return _dedupe_preserve_order(checks)


def _synthesize_cg_public_task_outcome(case: Dict[str, Any]) -> str:
    return _public_instruction(case)


def _resolve_completion_metadata(task_family: str, case: Dict[str, Any], compile_success: bool | None) -> Dict[str, Any]:
    primary_evidence = _get_case_field(case, "completion_metadata", "primary_evidence")
    if not isinstance(primary_evidence, str) or not primary_evidence.strip():
        primary_evidence = "render" if task_family == "typesetting_formatting" else "source"
    family_checklist = _get_case_field(case, "completion_metadata", "family_checklist")
    family_items = _string_list(family_checklist) if family_checklist not in (None, "", [], {}) else _default_family_checklist(task_family)
    case_items = _resolve_case_checklist(case)
    return {
        "task_outcome": _synthesize_task_outcome(task_family, case),
        "required_checks": _resolve_required_checks(task_family, case, compile_success),
        "primary_evidence": primary_evidence.strip(),
        "family_checklist": family_items,
        "case_checklist": case_items,
    }


_CG_JUDGE_VISIBLE_CHECKERS = {
    "workspace_edit_checker",
    "latex_compile_checker",
    "target_file_checker",
    "forbidden_file_edit_checker",
    "environment_presence_checker",
    "caption_checker",
    "label_conflict_checker",
    "structure_checker",
    "diff_size_checker",
}


def _filter_cg_checker_results_for_llm(checker_results: Dict[str, Any]) -> Dict[str, Any]:
    filtered: Dict[str, Any] = {}
    for key in _CG_JUDGE_VISIBLE_CHECKERS:
        value = checker_results.get(key)
        if isinstance(value, dict):
            filtered[key] = value
    return filtered


def _resolve_discipline_metadata(case: Dict[str, Any]) -> Dict[str, Any]:
    allowed_scope = _get_case_field(case, "discipline_metadata", "allowed_scope")
    if allowed_scope in (None, "", [], {}):
        allowed_scope = case.get("allowed_files") or _resolve_target_files(case)
    forbidden_scope = _get_case_field(case, "discipline_metadata", "forbidden_scope")
    if forbidden_scope in (None, "", [], {}):
        forbidden_scope = case.get("forbidden_files") or []
    must_preserve = _get_case_field(case, "discipline_metadata", "must_preserve")
    if must_preserve in (None, "", [], {}):
        must_preserve = case.get("required_to_preserve") or []
    discipline_focus = _get_case_field(case, "discipline_metadata", "discipline_focus")
    if not isinstance(discipline_focus, str) or not discipline_focus.strip():
        discipline_focus = "mixed"
    must_preserve_pages = case.get("must_preserve_pages") or []
    if not isinstance(must_preserve_pages, list):
        must_preserve_pages = []
    forbidden_control_tokens = _get_case_field(case, "discipline_metadata", "forbidden_control_tokens")
    if forbidden_control_tokens in (None, "", [], {}):
        forbidden_control_tokens = case.get("forbidden_control_tokens") or []
    return {
        "allowed_scope": _dedupe_preserve_order(_string_list(allowed_scope)),
        "forbidden_scope": _dedupe_preserve_order(_string_list(forbidden_scope)),
        "must_preserve": _dedupe_preserve_order(_string_list(must_preserve)),
        "must_preserve_pages": [int(page) for page in must_preserve_pages if isinstance(page, int) or str(page).isdigit()],
        "forbidden_control_tokens": _dedupe_preserve_order(_string_list(forbidden_control_tokens)),
        "discipline_focus": discipline_focus.strip(),
    }


def _is_tf_l3_whole_paper_case(case: Dict[str, Any]) -> bool:
    difficulty = str(case.get("difficulty", "") or "").strip().upper()
    if difficulty != "L3":
        return False
    scope_mode = str(case.get("scope_mode", "") or "").strip().lower()
    if scope_mode == "whole_paper":
        return True
    render_coverage = case.get("render_coverage")
    if not isinstance(render_coverage, dict):
        return False
    mode = str(render_coverage.get("mode", "") or "").strip().lower()
    if mode in {"full_document", "whole_paper"}:
        return True
    return bool(render_coverage.get("judge_all_pages"))


def _is_template_migration_case(case: Dict[str, Any]) -> bool:
    metatask_type = str(case.get("metatask_type", "") or "").strip().lower()
    subtype = str(case.get("task_subtype", "") or "").strip().lower()
    return metatask_type == "template_migration" or subtype == "tf_template_mode_migration"


def _template_migration_bibliography_edit_policy(case: Dict[str, Any]) -> str:
    if not _is_template_migration_case(case):
        return "strict"
    contract = case.get("template_migration_contract")
    if not isinstance(contract, dict):
        return "allow_key_remap"
    direct = str(contract.get("bibliography_edit_policy", "") or "").strip().lower()
    if direct:
        return direct
    render_contract = contract.get("render_contract")
    if isinstance(render_contract, dict):
        nested = str(render_contract.get("bibliography_edit_policy", "") or "").strip().lower()
        if nested:
            return nested
    return "allow_key_remap"


def _soften_tf_edit_hard_gates(case: Dict[str, Any]) -> bool:
    policy = _template_migration_bibliography_edit_policy(case)
    return policy in {"allow_key_remap", "allow_semantic_rewrite"}


def _format_contract_excerpt(completion_metadata: Dict[str, Any]) -> str:
    lines = [
        f"Task outcome: {completion_metadata.get('task_outcome', '')}",
        f"Primary evidence: {completion_metadata.get('primary_evidence', '')}",
    ]
    required_checks = completion_metadata.get("required_checks", [])
    if required_checks:
        lines.append("Required checks:")
        lines.extend(f"- {item}" for item in required_checks)
    family_checklist = completion_metadata.get("family_checklist", [])
    if family_checklist:
        lines.append("Family checklist:")
        lines.extend(f"- {item}" for item in family_checklist)
    case_checklist = completion_metadata.get("case_checklist", [])
    if case_checklist:
        lines.append("Case checklist:")
        for item in case_checklist:
            lines.append(f"- {item.get('question', '')}")
    return "\n".join(lines).strip()


def _cg_public_completion_metadata(
    case: Dict[str, Any],
    compile_success: bool | None,
) -> Dict[str, Any]:
    """Return only public-task metadata for the CG LLM judge.

    Case authoring may keep hidden structural expectations in completion
    metadata for scripted gates or offline audits.  The semantic judge should
    not see those hidden fields because it must grade against the public prompt
    and observable artifacts, not unpublished rubric text.
    """
    public_instruction = _public_instruction(case)
    required_checks = _resolve_cg_public_required_checks(case, compile_success)
    return {
        "task_outcome": _synthesize_cg_public_task_outcome(case),
        "required_checks": required_checks,
        "primary_evidence": "source",
        "public_instruction": public_instruction,
    }


def _format_cg_public_contract_excerpt(completion_metadata: Dict[str, Any]) -> str:
    lines = [
        f"Public instruction: {completion_metadata.get('public_instruction', '')}",
        f"Task outcome: {completion_metadata.get('task_outcome', '')}",
        f"Primary evidence: {completion_metadata.get('primary_evidence', '')}",
    ]
    required_checks = completion_metadata.get("required_checks", [])
    if required_checks:
        lines.append("Public required checks:")
        lines.extend(f"- {item}" for item in required_checks)
    return "\n".join(lines).strip()


def _append_source_excerpts(excerpts: List[Dict[str, Any]], entries: List[Dict[str, Any]], prefix: str) -> None:
    for index, entry in enumerate(entries, start=1):
        path = str(entry.get("path", "") or "")
        text = str(entry.get("text", "") or "")
        if not text:
            continue
        excerpts.append(_excerpt(f"{prefix}_{index}", path or f"/{prefix}/{index}", text, max_chars=None))


def _referenced_labels_from_text(text: str) -> List[str]:
    labels: List[str] = []
    for match in re.finditer(r"\\(?:[cC]ref|autoref|eqref|ref)\{([^}]+)\}", text or ""):
        for raw in str(match.group(1) or "").split(","):
            label = raw.strip()
            if label and label not in labels:
                labels.append(label)
    return labels


def _label_context_window(text: str, label: str, *, before: int = 1800, after: int = 2600) -> str:
    if not text or not label:
        return ""
    pattern = r"\\label\{" + re.escape(label) + r"\}"
    match = re.search(pattern, text)
    if not match:
        return ""
    start = max(0, match.start() - before)
    end = min(len(text), match.end() + after)
    return text[start:end]


def _collect_referenced_source_contexts(case: Dict[str, Any], workspace: str | None, *texts: str) -> List[Dict[str, Any]]:
    labels: List[str] = []
    for text in texts:
        for label in _referenced_labels_from_text(text):
            if label not in labels:
                labels.append(label)
    if not labels:
        return []

    roots: List[Path] = []
    for raw_root in (_resolve_repo_root(case), workspace or ""):
        if not raw_root:
            continue
        root = Path(raw_root)
        if root.exists() and root.is_dir() and root not in roots:
            roots.append(root)
    if not roots:
        return []

    contexts: List[Dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for root in roots:
        tex_files = sorted(path for path in root.rglob("*.tex") if path.is_file())[:120]
        for tex_path in tex_files:
            try:
                text = tex_path.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            rel_path = str(tex_path.relative_to(root))
            for label in labels:
                window = _label_context_window(text, label)
                if not window:
                    continue
                key = (str(root), rel_path, label)
                if key in seen:
                    continue
                seen.add(key)
                contexts.append({"path": rel_path, "label": label, "text": window, "truncated": False})
                if len(contexts) >= 16:
                    return contexts
    return contexts


def build_content_generation_evidence_bundle(
    *,
    case: Dict[str, Any],
    pred: Dict[str, Any],
    checker_results: Dict[str, Any],
    interaction_result: Dict[str, Any],
    precision_result: Dict[str, Any],
    apply_success: bool,
    compile_success: bool | None,
    render_artifacts: Dict[str, Any] | None = None,
    workspace: str | None = None,
    prompt_budget_chars: int = 20000,
) -> Dict[str, Any]:
    reference_output = {
        "kind": "patch" if _dict_or_empty(case.get("expected_output_format")).get("type") == "patch" else "text",
        "content": "",
        "truncated": False,
    }
    normalized_submission_diff = str(
        pred.get("normalized_submission_diff", "") or pred.get("content", "") or ""
    )
    raw_model_output = {
        "kind": pred.get("output_type", "patch"),
        "content": str(pred.get("raw_submission_diff", "") or pred.get("content", "") or ""),
        "truncated": False,
    }
    model_output = {
        "kind": pred.get("output_type", "patch"),
        "content": normalized_submission_diff,
        "truncated": False,
    }
    completion_metadata = _cg_public_completion_metadata(case, compile_success)
    discipline_metadata = _resolve_discipline_metadata(case)
    source_views = _collect_source_views(case, workspace)
    inserted_views = _collect_cg_inserted_artifact_views(case, workspace)
    referenced_contexts = _collect_referenced_source_contexts(
        case,
        workspace,
        normalized_submission_diff,
        inserted_views.get("inserted_artifact", ""),
    )
    render_summary = _render_artifact_summary(render_artifacts)
    render_integrity_scan = _scan_rendered_pdf_integrity(render_artifacts, workspace)
    solver_visible_assets = _collect_solver_visible_assets(case, workspace)
    target_file = ""
    payload = _payload(case)
    resolved_target_files = _resolve_target_files(case)
    if isinstance(payload, dict):
        target_file = str(payload.get("target_file", "") or "")

    interaction_facts = {
        "total_tokens": interaction_result.get("total_tokens", 0),
        "token_cost": interaction_result.get("token_cost", 0.0),
        "turn_cost": interaction_result.get("turn_cost", 0.0),
        "num_turns": interaction_result.get("num_turns", 0),
    }
    execution_facts = {
        "workspace_edit_success": apply_success,
        "patch_apply_success": apply_success,
        "compile_success": compile_success,
        "actual_modified_lines": precision_result.get("actual_modified_lines", 0),
        "min_required_lines": precision_result.get("min_required_lines", 0),
        "excess_lines": precision_result.get("excess_lines", 0),
        "unrelated_file_count": precision_result.get("unrelated_file_count", 0),
        "unrelated_file_lines": precision_result.get("unrelated_file_lines", 0),
        "non_target_region_lines": precision_result.get("non_target_region_lines", 0),
        "created_backup_files": precision_result.get("created_backup_files", []),
        "modified_files": checker_results.get("diff_size_checker", {}).get("modified_files", []),
        "rendered_pdf_scan_status": render_integrity_scan.get("scan_status", "not_requested"),
        "rendered_pdf_page_count": render_integrity_scan.get("page_count", 0),
        "rendered_near_empty_pages_nonterminal": list(render_integrity_scan.get("near_empty_pages_nonterminal", []) or []),
        "rendered_near_empty_page_count_nonterminal": int(render_integrity_scan.get("near_empty_page_count_nonterminal", 0) or 0),
        "rendered_large_blank_pages_nonterminal": list(render_integrity_scan.get("large_blank_pages_nonterminal", []) or []),
        "rendered_large_blank_page_count_nonterminal": int(render_integrity_scan.get("large_blank_page_count_nonterminal", 0) or 0),
        "rendered_unresolved_citation_marker_count": int(render_integrity_scan.get("unresolved_citation_marker_count", 0) or 0),
    }
    llm_visible_checker_results = _filter_cg_checker_results_for_llm(checker_results)
    build_summary = _build_summary_payload(llm_visible_checker_results, compile_success)
    context_blocks = [
        {
            "id": "ctx_checker_summary",
            "kind": "checker_summary",
            "path": "",
            "text": str(
                {
                    key: value
                    for key, value in llm_visible_checker_results.items()
                    if key in {
                        "target_file_checker",
                        "workspace_edit_checker",
                        "environment_presence_checker",
                        "caption_checker",
                        "label_conflict_checker",
                        "latex_compile_checker",
                    }
                }
            ),
        }
    ]
    views = {
        "instruction": _public_instruction(case),
        "relevant_source_before": source_views["before"],
        "relevant_source_after": source_views["after"],
        "referenced_source_context": referenced_contexts,
        "focused_diff": {
            "kind": model_output["kind"],
            "content": model_output["content"],
            "truncated": False,
        },
        "inserted_artifact": {
            "kind": "text",
            "content": inserted_views.get("inserted_artifact", ""),
            "truncated": False,
        },
        "anchor_context_before": {
            "kind": "text",
            "content": inserted_views.get("anchor_context_before", ""),
            "truncated": False,
        },
        "anchor_context_after": {
            "kind": "text",
            "content": inserted_views.get("anchor_context_after", ""),
            "truncated": False,
        },
        "build_summary": build_summary,
        "rendered_artifacts": {
            "attachments": [
                {
                    "id": str(item.get("id", "") or ""),
                    "path": str(item.get("path", "") or ""),
                    "role": str(item.get("role", "") or ""),
                    "page_index": int(item.get("page_index", 0) or 0),
                    "mime_type": str(item.get("mime_type", "") or "image/png"),
                }
                for item in list((render_artifacts or {}).get("rendered_pages", []) or [])
                if isinstance(item, dict)
            ],
            "text_summary": render_summary,
            "compiled_outputs": list((render_artifacts or {}).get("compiled_outputs", []) or []),
            "rendered_pages": list((render_artifacts or {}).get("rendered_pages", []) or []),
            "solver_visible_assets": list(solver_visible_assets),
            "page_selection": dict((render_artifacts or {}).get("page_selection", {}) or {}),
        },
        "task_contract_view": dict(completion_metadata),
    }
    render_integrity_summary = (
        f"scan_status={render_integrity_scan.get('scan_status', 'not_requested')}; "
        f"page_count={render_integrity_scan.get('page_count', 0)}; "
        f"near_empty_nonterminal_pages={render_integrity_scan.get('near_empty_pages_nonterminal', [])}; "
        f"large_blank_nonterminal_pages={render_integrity_scan.get('large_blank_pages_nonterminal', [])}; "
        f"unresolved_citation_markers={int(render_integrity_scan.get('unresolved_citation_marker_count', 0) or 0)}"
    )
    # Keep enough diff/context text for claim-level CG semantic judging;
    # runner-level compaction and budget guards still enforce final prompt size.
    semantic_excerpt_limit = max(6000, min(18000, int(prompt_budget_chars or 0)))
    excerpts: List[Dict[str, Any]] = [
        _excerpt("instruction", "/instruction", _public_instruction(case)),
        _excerpt("task_contract_view", "/evidence/views/task_contract_view", _format_cg_public_contract_excerpt(completion_metadata)),
        _excerpt("model_output", "/evidence/artifacts/model_output", model_output["content"], max_chars=None),
        _excerpt("focused_diff", "/evidence/views/focused_diff", model_output["content"], max_chars=None),
        _excerpt("build_summary", "/evidence/views/build_summary", build_summary["text_summary"]),
        _excerpt("render_integrity_summary", "/evidence/execution_facts", render_integrity_summary),
    ]
    if inserted_views.get("inserted_artifact"):
        excerpts.append(_excerpt("inserted_artifact", "/evidence/views/inserted_artifact", inserted_views["inserted_artifact"], max_chars=semantic_excerpt_limit))
    if inserted_views.get("anchor_context_after"):
        excerpts.append(_excerpt("anchor_context_after", "/evidence/views/anchor_context_after", inserted_views["anchor_context_after"], max_chars=semantic_excerpt_limit))
    if inserted_views.get("anchor_context_before"):
        excerpts.append(_excerpt("anchor_context_before", "/evidence/views/anchor_context_before", inserted_views["anchor_context_before"], max_chars=semantic_excerpt_limit))
    _append_source_excerpts(excerpts, source_views["before"], "relevant_source_before")
    _append_source_excerpts(excerpts, source_views["after"], "relevant_source_after")
    _append_source_excerpts(excerpts, referenced_contexts, "relevant_source_reference")
    if target_file:
        excerpts.append(_excerpt("target_file", "/target_files/0", target_file))
    if render_summary:
        excerpts.append(_excerpt("render_artifact_summary", "/evidence/views/rendered_artifacts", render_summary))
    return {
        "task_family": "content_generation",
        "case_id": case.get("case_id", ""),
        "difficulty": case.get("difficulty", ""),
        "instruction": _public_instruction(case),
        "task_metadata": {
            # CG already narrows visual evidence to target/neighbor pages during
            # render collection; pass every selected page so float drift does
            # not hide the generated artifact behind the default attachment cap.
            "llm_judge_use_all_rendered_pages": bool(list((render_artifacts or {}).get("rendered_pages", []) or [])),
            "llm_judge_image_batch_size": 8,
        },
        "artifact_mode": "patch_edit" if pred.get("output_type") == "patch" else "mixed",
        "target_files": resolved_target_files,
        "evidence": {
            "artifacts": {
                "reference_output": reference_output,
                "raw_model_output": raw_model_output,
                "model_output": model_output,
                "compiled_outputs": list((render_artifacts or {}).get("compiled_outputs", []) or []),
                "rendered_pages": list((render_artifacts or {}).get("rendered_pages", []) or []),
                "solver_visible_assets": list(solver_visible_assets),
                "page_selection": dict((render_artifacts or {}).get("page_selection", {}) or {}),
            },
            "reference_facts": [],
            "interaction_facts": interaction_facts,
            "execution_facts": execution_facts,
            "completion_metadata": completion_metadata,
            "discipline_metadata": discipline_metadata,
            "views": views,
            "context_blocks": context_blocks,
            "selected_excerpts": excerpts,
            "packaging": {
                "prompt_budget_chars": prompt_budget_chars,
                "selection_policy": "cg_shared_v2",
            },
            "task_specific": {
                "required_to_preserve": list(case.get("required_to_preserve", []) or []),
            },
        },
    }


def build_constrained_editing_evidence_bundle(
    *,
    case: Dict[str, Any],
    pred: Dict[str, Any],
    checker_results: Dict[str, Any],
    interaction_result: Dict[str, Any],
    precision_result: Dict[str, Any],
    apply_success: bool,
    workspace: str | None = None,
    prompt_budget_chars: int = 20000,
) -> Dict[str, Any]:
    reference_output = {
        "kind": "patch",
        "content": str(case.get("reference_diff", "") or case.get("gold_patch", "") or ""),
        "truncated": False,
    }
    normalized_submission_diff = str(
        pred.get("normalized_submission_diff", "") or pred.get("content", "") or ""
    )
    raw_model_output = {
        "kind": pred.get("output_type", "patch"),
        "content": str(pred.get("raw_submission_diff", "") or pred.get("content", "") or ""),
        "truncated": False,
    }
    model_output = {
        "kind": pred.get("output_type", "patch"),
        "content": normalized_submission_diff,
        "truncated": False,
    }
    completion_metadata = _resolve_completion_metadata("constrained_editing", case, None)
    subtype = str(case.get("task_subtype", "") or "").strip()
    if subtype == "paragraph_compression":
        family_checklist = list(completion_metadata.get("family_checklist", []) or [])
        family_checklist.extend([
            "The compressed paragraph preserves the original central claim or main point.",
            "The edit avoids semantic drift and does not introduce factual errors.",
        ])
        completion_metadata["family_checklist"] = _dedupe_preserve_order(family_checklist)
    discipline_metadata = _resolve_discipline_metadata(case)
    source_views = _collect_source_views(case, workspace)
    interaction_facts = {
        "total_tokens": interaction_result.get("total_tokens", 0),
        "token_cost": interaction_result.get("token_cost", 0.0),
        "turn_cost": interaction_result.get("turn_cost", 0.0),
        "num_turns": interaction_result.get("num_turns", 0),
        "interaction_cost": interaction_result.get("interaction_cost", 0.0),
    }
    execution_facts = {
        "patch_apply_success": apply_success,
        "actual_modified_lines": precision_result.get("actual_modified_lines", 0),
        "min_required_lines": precision_result.get("min_required_lines", 0),
        "excess_lines": precision_result.get("excess_lines", 0),
        "budget_excess_lines": precision_result.get("budget_excess_lines", 0),
        "target_edit_passed": (checker_results.get("check_target_edit_success", {}) or {}).get("passed"),
        "constraint_passed": (checker_results.get("check_constraint_satisfaction", {}) or {}).get("passed"),
        "semantic_precheck_passed": (checker_results.get("check_local_semantic_correctness", {}) or {}).get("passed"),
        "compile_regression_passed": (checker_results.get("check_compile_regression", {}) or {}).get("passed"),
        "refcite_regression_passed": (checker_results.get("check_ref_cite_consistency", {}) or {}).get("passed"),
    }
    build_summary = _build_summary_payload(checker_results, None)
    context_blocks = [
        {
            "id": "ctx_checker_summary",
            "kind": "checker_summary",
            "path": "",
            "text": str({
                key: value
                for key, value in checker_results.items()
                if key in {
                    "check_target_edit_success",
                    "check_constraint_satisfaction",
                    "check_local_semantic_correctness",
                    "check_ref_cite_consistency",
                    "check_compile_regression",
                }
            }),
        }
    ]
    views = {
        "instruction": _public_instruction(case),
        "relevant_source_before": source_views["before"],
        "relevant_source_after": source_views["after"],
        "focused_diff": {
            "kind": model_output["kind"],
            "content": model_output["content"],
            "truncated": False,
        },
        "build_summary": build_summary,
        "rendered_artifacts": {
            "attachments": [],
            "text_summary": "",
            "compiled_outputs": [],
            "rendered_pages": [],
        },
        "task_contract_view": dict(completion_metadata),
    }
    excerpts: List[Dict[str, Any]] = [
        _excerpt("instruction", "/instruction", _public_instruction(case)),
        _excerpt("task_contract_view", "/evidence/views/task_contract_view", _format_contract_excerpt(completion_metadata)),
        _excerpt("model_output", "/evidence/artifacts/model_output", model_output["content"]),
        _excerpt("focused_diff", "/evidence/views/focused_diff", model_output["content"]),
        _excerpt("build_summary", "/evidence/views/build_summary", build_summary["text_summary"]),
    ]
    _append_source_excerpts(excerpts, source_views["before"], "relevant_source_before")
    _append_source_excerpts(excerpts, source_views["after"], "relevant_source_after")
    return {
        "task_family": "constrained_editing",
        "case_id": case.get("case_id", ""),
        "difficulty": case.get("difficulty", ""),
        "instruction": _public_instruction(case),
        "artifact_mode": "patch_edit",
        "target_files": case.get("target_files", []),
        "evidence": {
            "artifacts": {
                "reference_output": reference_output,
                "raw_model_output": raw_model_output,
                "model_output": model_output,
            },
            "reference_facts": list(case.get("required_to_fix", []) or []),
            "interaction_facts": interaction_facts,
            "execution_facts": execution_facts,
            "completion_metadata": completion_metadata,
            "discipline_metadata": discipline_metadata,
            "views": views,
            "context_blocks": context_blocks,
            "selected_excerpts": excerpts,
            "packaging": {
                "prompt_budget_chars": prompt_budget_chars,
                "selection_policy": "ce_shared_v1",
            },
            "task_specific": {
                "task_subtype": subtype,
                "atomic_operations": list(case.get("atomic_operations", []) or []),
                "success_conditions": list(case.get("success_conditions", []) or []),
                "required_to_preserve": list(case.get("required_to_preserve", []) or []),
            },
        },
    }


def build_typesetting_formatting_evidence_bundle(
    *,
    case: Dict[str, Any],
    pred: Dict[str, Any],
    checker_results: Dict[str, Any],
    interaction_result: Dict[str, Any],
    precision_result: Dict[str, Any],
    apply_success: bool,
    compile_success: bool | None,
    render_artifacts: Dict[str, Any] | None = None,
    workspace: str | None = None,
    prompt_budget_chars: int = 20000,
) -> Dict[str, Any]:
    is_template_migration = str(case.get("metatask_type", "") or "").strip().lower() == "template_migration"
    is_l3_whole_paper = _is_tf_l3_whole_paper_case(case)
    subtype = str(case.get("task_subtype", "") or "").strip().lower()
    is_column_mode_switch = subtype == "tf_column_mode_switch"
    reference_output = {
        "kind": "patch",
        "content": str(case.get("reference_diff", "") or case.get("gold_patch", "") or ""),
        "truncated": False,
    }
    normalized_submission_diff = str(
        pred.get("normalized_submission_diff", "") or pred.get("content", "") or ""
    )
    raw_model_output = {
        "kind": pred.get("output_type", "patch"),
        "content": str(pred.get("raw_submission_diff", "") or pred.get("content", "") or ""),
        "truncated": False,
    }
    model_output = {
        "kind": pred.get("output_type", "patch"),
        "content": normalized_submission_diff,
        "truncated": False,
    }
    completion_metadata = _resolve_completion_metadata("typesetting_formatting", case, compile_success)
    discipline_metadata = _resolve_discipline_metadata(case)
    source_views = _collect_source_views(case, workspace)
    target_files = _resolve_target_files(case)
    render_summary = _render_artifact_summary(render_artifacts)
    render_integrity_scan = _scan_rendered_pdf_integrity(render_artifacts, workspace)
    ref_label_checker = checker_results.get("check_ref_label_regression", {}) if isinstance(checker_results, dict) else {}

    interaction_facts = {
        "total_tokens": interaction_result.get("total_tokens", 0),
        "token_cost": interaction_result.get("token_cost", 0.0),
        "turn_cost": interaction_result.get("turn_cost", 0.0),
        "num_turns": interaction_result.get("num_turns", 0),
    }
    forbidden_touched = bool((checker_results.get("check_forbidden_edits", {}) or {}).get("passed") is False)
    must_preserve_violated = bool(precision_result.get("must_preserve_violated", False))
    soften_edit_hard_gates = _soften_tf_edit_hard_gates(case)
    execution_facts = {
        "patch_apply_success": apply_success,
        "compile_success": compile_success,
        "constraint_satisfaction": checker_results.get("constraint_satisfaction", None),
        "actual_modified_lines": precision_result.get("actual_modified_lines", 0),
        "min_required_lines": precision_result.get("min_required_lines", 0),
        "excess_lines": precision_result.get("excess_lines", 0),
        "contract_edit_budget_lines": precision_result.get("contract_edit_budget_lines", 0),
        "contract_excess_lines": precision_result.get("contract_excess_lines", 0),
        "must_preserve_violated": must_preserve_violated,
        "must_preserve_violation_reason": precision_result.get("must_preserve_violation_reason", ""),
        "forbidden_files_touched": forbidden_touched,
        "forbidden_files_hard_gate": forbidden_touched and not soften_edit_hard_gates,
        "must_preserve_hard_gate": must_preserve_violated and not soften_edit_hard_gates,
        "soften_edit_hard_gates": soften_edit_hard_gates,
        "template_migration_bibliography_edit_policy": _template_migration_bibliography_edit_policy(case),
        "modified_files": list(precision_result.get("modified_files", target_files)),
        "unrelated_file_count": precision_result.get("unrelated_file_count", 0),
        "unrelated_file_lines": precision_result.get("unrelated_file_lines", 0),
        "non_target_region_lines": precision_result.get("non_target_region_lines", 0),
        "same_file_control_penalty": precision_result.get("same_file_control_penalty", 0.0),
        "same_file_control_violation_tokens": list(precision_result.get("same_file_control_violation_tokens", []) or []),
        "same_file_control_violation_lines": precision_result.get("same_file_control_violation_lines", 0),
        "build_reason": (checker_results.get("check_compile_regression", {}) or {}).get("reason", ""),
        "ref_label_reason": (checker_results.get("check_ref_label_regression", {}) or {}).get("reason", ""),
        "ref_label_passed": (checker_results.get("check_ref_label_regression", {}) or {}).get("passed"),
        "ref_pdf_unresolved_marker_count": (checker_results.get("check_ref_label_regression", {}) or {}).get("pdf_unresolved_marker_count", 0),
        "ref_undefined_log_count": (checker_results.get("check_ref_label_regression", {}) or {}).get("undefined_log_count", 0),
        "ref_undefined_summary_count": (checker_results.get("check_ref_label_regression", {}) or {}).get("undefined_summary_count", 0),
        "diff_scope_reason": (checker_results.get("check_diff_scope", {}) or {}).get("reason", ""),
        "forbidden_edit_reason": (checker_results.get("check_forbidden_edits", {}) or {}).get("reason", ""),
        "rendered_pdf_scan_status": render_integrity_scan.get("scan_status", "not_requested"),
        "rendered_pdf_page_count": render_integrity_scan.get("page_count", 0),
        "rendered_near_empty_pages_nonterminal": list(render_integrity_scan.get("near_empty_pages_nonterminal", []) or []),
        "rendered_near_empty_page_count_nonterminal": int(render_integrity_scan.get("near_empty_page_count_nonterminal", 0) or 0),
        "rendered_large_blank_pages_nonterminal": list(render_integrity_scan.get("large_blank_pages_nonterminal", []) or []),
        "rendered_large_blank_page_count_nonterminal": int(render_integrity_scan.get("large_blank_page_count_nonterminal", 0) or 0),
        "rendered_references_section_present": bool(render_integrity_scan.get("references_section_present", False)),
        "rendered_reference_like_entry_count_tail": int(render_integrity_scan.get("reference_like_entry_count_tail", 0) or 0),
        "rendered_unresolved_citation_marker_count": int(render_integrity_scan.get("unresolved_citation_marker_count", 0) or 0),
    }
    build_summary = _build_summary_payload(checker_results, compile_success)
    context_blocks = [
        {
            "id": "ctx_checker_summary",
            "kind": "checker_summary",
            "path": "",
            "text": str(
                {
                    key: value
                    for key, value in checker_results.items()
                    if key
                    in {
                        "check_compile_regression",
                        "check_ref_label_regression",
                        "check_forbidden_edits",
                        "check_diff_scope",
                    }
                    or key.startswith("check_")
                }
            ),
        }
    ]
    views = {
        "instruction": _public_instruction(case),
        "relevant_source_before": source_views["before"],
        "relevant_source_after": source_views["after"],
        "focused_diff": {
            "kind": model_output["kind"],
            "content": model_output["content"],
            "truncated": False,
        },
        "build_summary": build_summary,
        "rendered_artifacts": {
            "attachments": [
                {
                    "id": str(item.get("id", "") or ""),
                    "path": str(item.get("path", "") or ""),
                    "role": str(item.get("role", "") or ""),
                    "page_index": int(item.get("page_index", 0) or 0),
                    "mime_type": str(item.get("mime_type", "") or "image/png"),
                }
                for item in list((render_artifacts or {}).get("rendered_pages", []) or [])
                if isinstance(item, dict)
            ],
            "text_summary": render_summary,
            "compiled_outputs": list((render_artifacts or {}).get("compiled_outputs", []) or []),
            "rendered_pages": list((render_artifacts or {}).get("rendered_pages", []) or []),
            "page_selection": dict((render_artifacts or {}).get("page_selection", {}) or {}),
        },
        "task_contract_view": dict(completion_metadata),
    }
    render_integrity_summary = (
        f"scan_status={render_integrity_scan.get('scan_status', 'not_requested')}; "
        f"page_count={render_integrity_scan.get('page_count', 0)}; "
        f"near_empty_nonterminal_pages={render_integrity_scan.get('near_empty_pages_nonterminal', [])}; "
        f"large_blank_nonterminal_pages={render_integrity_scan.get('large_blank_pages_nonterminal', [])}; "
        f"references_section_present={bool(render_integrity_scan.get('references_section_present', False))}; "
        f"reference_like_entry_count_tail={int(render_integrity_scan.get('reference_like_entry_count_tail', 0) or 0)}; "
        f"unresolved_citation_markers={int(render_integrity_scan.get('unresolved_citation_marker_count', 0) or 0)}; "
        f"ref_label_passed={ref_label_checker.get('passed')}"
    )
    excerpts: List[Dict[str, Any]] = [
        _excerpt("instruction", "/instruction", _public_instruction(case)),
        _excerpt("visible_symptom", "/visible_symptom", str(case.get("visible_symptom", ""))),
        _excerpt("render_goal", "/render_goal", str(case.get("render_goal", ""))),
        _excerpt("task_contract_view", "/evidence/views/task_contract_view", _format_contract_excerpt(completion_metadata)),
        _excerpt("model_output", "/evidence/artifacts/model_output", model_output["content"]),
        _excerpt("focused_diff", "/evidence/views/focused_diff", model_output["content"]),
        _excerpt("build_summary", "/evidence/views/build_summary", build_summary["text_summary"]),
        _excerpt("render_integrity_summary", "/evidence/execution_facts", render_integrity_summary),
        _excerpt("render_tail_excerpt", "/evidence/execution_facts/render_tail_excerpt", str(render_integrity_scan.get("tail_excerpt", "rendered_pdf_not_available"))),
    ]
    _append_source_excerpts(excerpts, source_views["before"], "relevant_source_before")
    _append_source_excerpts(excerpts, source_views["after"], "relevant_source_after")
    if target_files:
        excerpts.append(_excerpt("target_file", "/target_files/0", target_files[0]))
    if render_summary:
        excerpts.append(_excerpt("render_artifact_summary", "/evidence/views/rendered_artifacts", render_summary))

    # Template migration predictions can include very large workspace diffs.
    # Keep raw output compact so downstream judge prompts stay within provider limits.
    compact_raw_model_output = {
        **raw_model_output,
        "content": _truncate_text(str(raw_model_output.get("content", "") or ""), max(2000, prompt_budget_chars // 6)),
    }
    compact_raw_model_output["truncated"] = compact_raw_model_output["content"] != raw_model_output["content"]

    return {
        "task_family": "typesetting_formatting",
        "case_id": case.get("case_id", ""),
        "difficulty": case.get("difficulty", ""),
        "instruction": _public_instruction(case),
        "task_metadata": {
            # For template-migration and L3 whole-paper tasks we intentionally
            # feed all rendered pages to the LLM judge to catch scattered
            # visual regressions.
            "llm_judge_use_all_rendered_pages": bool(is_template_migration or is_l3_whole_paper or is_column_mode_switch),
            # Full-page mode uses image batching to avoid provider payload
            # limits while still covering all pages.
            "llm_judge_image_batch_size": 8,
        },
        "artifact_mode": "patch_edit",
        "target_files": target_files,
        "evidence": {
            "artifacts": {
                "reference_output": reference_output,
                "raw_model_output": compact_raw_model_output,
                "model_output": model_output,
                "compiled_outputs": list((render_artifacts or {}).get("compiled_outputs", []) or []),
                "rendered_pages": list((render_artifacts or {}).get("rendered_pages", []) or []),
                "page_selection": dict((render_artifacts or {}).get("page_selection", {}) or {}),
            },
            "reference_facts": list(case.get("required_to_fix", []) or []),
            "interaction_facts": interaction_facts,
            "execution_facts": execution_facts,
            "completion_metadata": completion_metadata,
            "discipline_metadata": discipline_metadata,
            "views": views,
            "context_blocks": context_blocks,
            "selected_excerpts": excerpts,
            "packaging": {
                "prompt_budget_chars": prompt_budget_chars,
                "selection_policy": "tf_shared_v2",
            },
            "task_specific": {
                "visible_symptom": str(case.get("visible_symptom", "") or ""),
                "render_goal": str(case.get("render_goal", "") or ""),
                "success_conditions": list(case.get("success_conditions", []) or []),
                "required_to_preserve": list(case.get("required_to_preserve", []) or []),
                "forbidden_shortcuts": list(case.get("forbidden_shortcuts", []) or []),
            },
        },
    }


def build_project_understanding_evidence_bundle(
    *,
    case: Dict[str, Any],
    pred: Dict[str, Any],
    checker_results: Dict[str, Any],
    interaction_result: Dict[str, Any],
    precision_result: Dict[str, Any],
    apply_success: bool,
    compile_success: bool | None,
    workspace: str | None = None,
    prompt_budget_chars: int = 20000,
    render_artifacts: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    completion_metadata = {
        "task_outcome": _public_instruction(case).strip(),
        "primary_evidence": "source",
        "required_checks": list(case.get("success_conditions", []) or []),
        "family_checklist": list(case.get("completion_metadata", {}).get("family_checklist", []) or [
            "Answer is grounded in repository artifacts.",
            "Scope contract is respected.",
            "Structured output contract is satisfied.",
        ]),
        "case_checklist": list(case.get("completion_metadata", {}).get("case_checklist", []) or []),
    }
    grounding_check = checker_results.get("check_grounding_verifier", {}) if isinstance(checker_results, dict) else {}
    if isinstance(grounding_check, dict):
        completion_metadata["grounding_verified_ratio"] = float(grounding_check.get("verified_ratio", 0.0) or 0.0)
        completion_metadata["grounding_verified_spans"] = int(grounding_check.get("verified_spans", 0) or 0)
        completion_metadata["grounding_total_spans"] = int(grounding_check.get("total_spans", 0) or 0)
        completion_metadata["grounding_reason"] = str(grounding_check.get("reason", "") or "")
    discipline_metadata = {
        "allowed_scope": list(case.get("allowed_files", []) or []),
        "forbidden_scope": list(case.get("forbidden_files", []) or []),
        "must_preserve": [],
        "must_preserve_pages": [],
        "forbidden_control_tokens": [],
        "discipline_focus": "analysis",
    }
    source_views = _collect_source_views(case, workspace)
    if isinstance(grounding_check, dict):
        before_windows = grounding_check.get("source_windows_before")
        after_windows = grounding_check.get("source_windows_after")
        if isinstance(before_windows, list) and before_windows:
            source_views["before"] = before_windows
        if isinstance(after_windows, list) and after_windows:
            source_views["after"] = after_windows
    interaction_facts = {
        "total_tokens": interaction_result.get("total_tokens", 0),
        "token_cost": interaction_result.get("token_cost", 0.0),
        "turn_cost": interaction_result.get("turn_cost", 0.0),
        "num_turns": interaction_result.get("num_turns", 0),
        "interaction_cost": interaction_result.get("interaction_cost", 0.0),
    }
    modified_files = [
        str(path).strip()
        for path in list(precision_result.get("modified_files", []) or [])
        if str(path).strip()
    ]
    workspace_diff_present = bool(precision_result.get("workspace_diff_present", False))
    workspace_diff_chars = int(precision_result.get("workspace_diff_chars", 0) or 0)
    execution_facts = {
        "patch_apply_success": workspace_diff_present,
        "compile_success": compile_success,
        "forbidden_files_touched": False,
        "must_preserve_violated": False,
        "modified_files": modified_files,
        "workspace_diff_present": workspace_diff_present,
        "workspace_diff_chars": workspace_diff_chars,
    }
    views = {
        "instruction": _public_instruction(case),
        "task_contract_view": completion_metadata,
        "focused_diff": {"kind": "text", "content": str(pred.get("content", "") or ""), "truncated": False},
        "build_summary": {"compile_success": compile_success, "text_summary": str(case.get("validator_hint", []) or [])},
        "rendered_artifacts": {"attachments": [], "text_summary": "", "compiled_outputs": [], "rendered_pages": []},
        "relevant_source_before": source_views["before"],
        "relevant_source_after": source_views["after"],
    }
    if render_artifacts is not None:
        render_summary = _render_artifact_summary(render_artifacts)
        pages = render_artifacts.get("rendered_pages", [])
        views["rendered_artifacts"] = {
            "attachments": pages, "rendered_pages": pages,
            "compiled_outputs": render_artifacts.get("compiled_outputs", []),
            "text_summary": render_summary,
            "status": render_artifacts["status"],
            "origin": render_artifacts.get("origin"),
            "script_findings": render_artifacts.get("visual_signals", {}).get("findings", []),
            "pdf_integrity": _scan_rendered_pdf_integrity(render_artifacts, workspace),
        }
        views["build_summary"] = {"compile_success": compile_success, **render_artifacts.get("build", {})}
        completion_metadata["primary_evidence"] = "source and rendered pages" if pages else "source"
        manifest = _dict_or_empty(_dict_or_empty(case.get("family_payload")).get("review_fault_manifest"))
        required_observations = [
            {
                "page": observation["page"],
                "description": observation["description"],
                "scoring_leaves": defect["scoring_leaves"],
            }
            for defect in manifest.get("gold_defects", [])
            if defect.get("scoring_leaves") and (observation := defect.get("rendered_observation"))
        ]
        if required_observations:
            completion_metadata["required_rendered_observations"] = required_observations
    excerpts = [
        _excerpt("instruction", "/instruction", _public_instruction(case)),
        _excerpt("task_contract_view", "/evidence/views/task_contract_view", _format_contract_excerpt(completion_metadata)),
        _excerpt("focused_diff", "/evidence/views/focused_diff", str(pred.get("content", "") or ""), max_chars=None),
        _excerpt("build_summary", "/evidence/views/build_summary",
                 json.dumps(views["build_summary"], ensure_ascii=False) if render_artifacts is not None
                 else str(case.get("validator_hint", []) or []), max_chars=4000),
    ]
    if isinstance(grounding_check, dict):
        grounding_brief = {
            "verified_ratio": grounding_check.get("verified_ratio", 0.0),
            "verified_spans": grounding_check.get("verified_spans", 0),
            "total_spans": grounding_check.get("total_spans", 0),
            "reason": grounding_check.get("reason", ""),
            "details": list(grounding_check.get("verified_span_details", []) or [])[:10],
        }
        excerpts.append(
            _excerpt(
                "grounding_verifier_summary",
                "/checker_results/check_grounding_verifier",
                json.dumps(grounding_brief, ensure_ascii=False),
            )
        )
    _append_source_excerpts(excerpts, source_views["before"], "relevant_source_before")
    _append_source_excerpts(excerpts, source_views["after"], "relevant_source_after")
    if render_artifacts is not None:
        excerpts.append(_excerpt("render_artifact_summary", "/evidence/views/rendered_artifacts", render_summary))
    return {
        "task_family": "project_understanding",
        "task_metadata": {"submission_review": render_artifacts is not None,
                          "llm_judge_use_all_rendered_pages": bool((render_artifacts or {}).get("rendered_pages"))},
        "case_id": case.get("case_id", ""),
        "difficulty": case.get("difficulty", ""),
        "instruction": _public_instruction(case),
        "artifact_mode": "analysis",
        "target_files": case.get("target_files", []),
        "evidence": {
            "artifacts": {
                "rendered_pages": (render_artifacts or {}).get("rendered_pages", []),
                "reference_output": {"kind": "text", "content": json.dumps(case.get("gold_answer", {}), ensure_ascii=False), "truncated": False},
                "raw_model_output": {"kind": "text", "content": str(pred.get("content", "") or ""), "truncated": False},
                "model_output": {"kind": "text", "content": str(pred.get("content", "") or ""), "truncated": False},
            },
            "interaction_facts": interaction_facts,
            "execution_facts": execution_facts,
            "completion_metadata": completion_metadata,
            "discipline_metadata": discipline_metadata,
            "views": views,
            "context_blocks": [],
            "selected_excerpts": excerpts,
            "packaging": {"prompt_budget_chars": prompt_budget_chars, "selection_policy": "pu_shared_v1"},
            "task_specific": {
                "required_to_answer": list(case.get("required_to_answer", []) or []),
                "success_conditions": list(case.get("success_conditions", []) or []),
            },
        },
    }
