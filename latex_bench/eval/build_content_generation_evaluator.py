#!/usr/bin/env python3
"""
build_content_generation_evaluator.py
======================================
Content Generation benchmark evaluator for TexAgent.

Evaluates model-generated LaTeX snippets and patches against structured
runtime cases.  New runs have one official score, ``completion``, computed
only by the frozen hierarchical completion tree.  Cost metrics are reported
separately; legacy precision/overall metrics may only appear under
``deprecated_metrics`` for compatibility.

Usage
-----
  python build_content_generation_evaluator.py \\
      --cases   /path/to/all_cases.jsonl \\
      --predictions /path/to/predictions.json \\
      --output  /path/to/results.json \\
      [--work-dir /tmp/eval_ws] \\
      [--keep-workdir] \\
      [--no-latex] \\
      [--case-ids cg_2603.15980v1_001 ...] \\
      [-v]
"""

import argparse
import importlib.util
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple

TEXAGENT_ROOT = Path(__file__).resolve().parent.parent
PROGRAM_ROOT = TEXAGENT_ROOT.parent
for _import_root in (PROGRAM_ROOT, TEXAGENT_ROOT):
    _import_root_str = str(_import_root)
    if _import_root_str not in sys.path:
        sys.path.insert(0, _import_root_str)

from latex_bench.runtime_environment import ensure_runtime_role

try:
    from latex_bench.eval import visual_pixel_similarity as _visual_pixel_similarity
except Exception:  # pragma: no cover - direct script invocation fallback
    from eval import visual_pixel_similarity as _visual_pixel_similarity

if __name__ == "__main__":
    ensure_runtime_role("evaluator")

try:
    from latex_bench.utils.runtime_case_contract import (
        RuntimeCaseValidationError,
        assert_runtime_case_v1,
        inflate_runtime_case_for_evaluator,
        runtime_reference_diff,
        runtime_repo_snapshot,
    )
except Exception:  # pragma: no cover - direct script invocation fallback
    from utils.runtime_case_contract import (
        RuntimeCaseValidationError,
        assert_runtime_case_v1,
        inflate_runtime_case_for_evaluator,
        runtime_reference_diff,
        runtime_repo_snapshot,
    )


def _load_jsonl_stream_module():
    try:
        from latex_bench.utils import jsonl_stream as _jsonl_stream  # type: ignore
        return _jsonl_stream
    except Exception:
        repo_root = Path(__file__).resolve().parents[2]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        try:
            from latex_bench.utils import jsonl_stream as _jsonl_stream  # type: ignore
            return _jsonl_stream
        except Exception:
            module_path = Path(__file__).resolve().parents[1] / "utils" / "jsonl_stream.py"
            spec = importlib.util.spec_from_file_location("texagent_utils_jsonl_stream_fallback", module_path)
            if spec is None or spec.loader is None:
                raise
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module


_jsonl_stream = _load_jsonl_stream_module()
iter_jsonl_dicts = _jsonl_stream.iter_jsonl_dicts
iter_jsonl_lines = _jsonl_stream.iter_jsonl_lines

try:
    from latex_bench.eval.token_usage import compute_interaction_cost_from_metadata as _shared_interaction_cost
except Exception:  # pragma: no cover - direct script invocation fallback
    _shared_interaction_cost = None

try:
    from latex_bench.eval.canonical_delta import canonical_workspace_delta as _canonical_workspace_delta
except Exception:  # pragma: no cover - direct script invocation fallback
    from eval.canonical_delta import canonical_workspace_delta as _canonical_workspace_delta

try:
    from latex_bench.config.subtypes.loader import load_subtype_registry
    from latex_bench.eval.completion_tree import (
        binary_leaf as _tree_binary_leaf,
        combine_leaf_results as _tree_combine_leaf_results,
        derived_leaf as _tree_derived_leaf,
        finalize_with_completion_tree as _tree_finalize_result,
        leaf_from_checker as _tree_leaf_from_checker,
        summarize_node_results as _tree_summarize_node_results,
    )
    from latex_bench.eval.preservation_checks import (
        completion_tree_preservation_leaves as _completion_tree_preservation_leaves,
    )
    from latex_bench.eval.evaluator_protocol import (
        apply_critical_rules as _shared_apply_critical_rules,
        attach_invalid_metadata as _shared_attach_invalid_metadata,
        ensure_subtype_registered as _shared_ensure_subtype_registered,
        get_primary_subtype as _shared_get_primary_subtype,
        judge_mode_for_subtype as _shared_judge_mode_for_subtype,
        normalize_checker_result as _shared_normalize_checker_result,
        normalize_checker_results as _shared_normalize_checker_results,
        required_checker_names_for_subtype as _shared_required_checker_names_for_subtype,
        validate_required_checker_implementations as _shared_validate_required_checker_implementations,
    )
except Exception:  # pragma: no cover - direct script invocation fallback
    from config.subtypes.loader import load_subtype_registry
    from eval.completion_tree import (
        binary_leaf as _tree_binary_leaf,
        combine_leaf_results as _tree_combine_leaf_results,
        derived_leaf as _tree_derived_leaf,
        finalize_with_completion_tree as _tree_finalize_result,
        leaf_from_checker as _tree_leaf_from_checker,
        summarize_node_results as _tree_summarize_node_results,
    )
    from eval.preservation_checks import (
        completion_tree_preservation_leaves as _completion_tree_preservation_leaves,
    )
    from evaluator_protocol import (
        apply_critical_rules as _shared_apply_critical_rules,
        attach_invalid_metadata as _shared_attach_invalid_metadata,
        ensure_subtype_registered as _shared_ensure_subtype_registered,
        get_primary_subtype as _shared_get_primary_subtype,
        judge_mode_for_subtype as _shared_judge_mode_for_subtype,
        normalize_checker_result as _shared_normalize_checker_result,
        normalize_checker_results as _shared_normalize_checker_results,
        required_checker_names_for_subtype as _shared_required_checker_names_for_subtype,
        validate_required_checker_implementations as _shared_validate_required_checker_implementations,
    )

def _import_shared_judging_modules() -> Tuple[Any, Any, Any, Any, Optional[str]]:
    errors: List[str] = []
    for attempt in range(2):
        try:
            from latex_bench.eval.judging import aggregator as shared_judging_aggregator  # type: ignore
            from latex_bench.eval.judging import evidence as shared_judging_evidence  # type: ignore
            from latex_bench.eval.judging import rubrics as shared_judging_rubrics  # type: ignore
            from latex_bench.eval.judging import runner as shared_judging_runner  # type: ignore
            return (
                shared_judging_aggregator,
                shared_judging_evidence,
                shared_judging_rubrics,
                shared_judging_runner,
                None,
            )
        except Exception as exc:
            errors.append(str(exc))
            if attempt == 0:
                # Fallback for direct evaluator invocation without run_eval.py:
                # ensure repo root is importable as `texagent`.
                repo_root = Path(__file__).resolve().parents[2]
                repo_root_str = str(repo_root)
                if repo_root_str not in sys.path:
                    sys.path.insert(0, repo_root_str)
                py_path = os.environ.get("PYTHONPATH", "")
                py_parts = [part for part in py_path.split(os.pathsep) if part]
                if repo_root_str not in py_parts:
                    os.environ["PYTHONPATH"] = os.pathsep.join([repo_root_str, *py_parts]) if py_parts else repo_root_str
                continue
            break
    return (None, None, None, None, " | ".join(errors) if errors else "unknown")


(
    shared_judging_aggregator,
    shared_judging_evidence,
    shared_judging_rubrics,
    shared_judging_runner,
    _SHARED_JUDGING_IMPORT_ERROR,
) = _import_shared_judging_modules()

# ─── Version ──────────────────────────────────────────────────────────────────
VERSION = "2.2.0"


def _fmt_float(v: Optional[float]) -> str:
    return "n/a" if v is None else f"{float(v):.3f}"


def _attach_invalid_metadata(
    payload: Dict[str, Any],
    *,
    valid: bool,
    invalid_stage: Optional[str] = None,
    invalid_code: Optional[str] = None,
    invalid_reasons: Optional[List[str]] = None,
    runtime_status_snapshot: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload = _shared_attach_invalid_metadata(
        payload,
        valid=valid,
        invalid_stage=invalid_stage,
        invalid_code=invalid_code,
        invalid_reasons=invalid_reasons,
        runtime_status_snapshot=runtime_status_snapshot,
    )
    return _finalize_cg_completion_tree_result(payload)


_CG_LEGACY_COMPLETION_FIELDS = (
    "rules_completion",
    "raw_rules_completion",
    "llm_semantic_completion",
)


def _cg_checker_leaf(checker_results: Dict[str, Any], name: str, *, default_if_skipped: float = 1.0) -> Dict[str, Any]:
    raw = checker_results.get(name)
    if isinstance(raw, dict) and raw.get("skipped"):
        return _tree_derived_leaf(default_if_skipped, passed=default_if_skipped >= 1.0, checker_name=name, reason=str(raw.get("reason") or "skipped_not_applicable"))
    return _tree_leaf_from_checker(checker_results, name, score_mode="score")


def _cg_public_instruction_text(case_context: Any) -> str:
    if not isinstance(case_context, Mapping):
        return ""
    prompt = case_context.get("prompt")
    if isinstance(prompt, Mapping):
        parts = [
            str(prompt.get(key) or "")
            for key in ("public_instruction", "instruction", "task", "request")
            if str(prompt.get(key) or "").strip()
        ]
        return "\n".join(parts)
    if isinstance(prompt, str):
        return prompt
    return ""


def _cg_anchor_contract_strength(case_context: Any) -> str:
    text = _cg_public_instruction_text(case_context).lower()
    if re.search(r"\bimmediately\s+(?:after|before)\b", text):
        return "strong"
    if "near the paragraph containing" in text or re.search(r"\bnear\s+the\s+paragraph\b", text):
        return "weak"
    return "default"


def _cg_insertion_location_leaf(checker_results: Dict[str, Any], case_context: Any) -> Dict[str, Any]:
    leaf = _cg_checker_leaf(checker_results, "insertion_anchor_checker", default_if_skipped=1.0)
    raw = checker_results.get("insertion_anchor_checker")
    if not isinstance(raw, Mapping) or bool(raw.get("passed")) or bool(raw.get("skipped")):
        return leaf

    strength = _cg_anchor_contract_strength(case_context)
    anchor_still_present = raw.get("anchor_still_present")
    details = raw.get("details") if isinstance(raw.get("details"), Mapping) else {}
    if anchor_still_present is None and isinstance(details, Mapping):
        anchor_still_present = details.get("anchor_still_present")
    anchor_deleted = anchor_still_present is False
    failure_text = " ".join(
        str(value or "")
        for value in (
            raw.get("reason"),
            raw.get("message"),
            details.get("error") if isinstance(details, Mapping) else "",
        )
    ).lower()
    success_result = checker_results.get("success_conditions_checker")
    success_failed_items = []
    if isinstance(success_result, Mapping):
        success_failed_items = [str(item or "").lower() for item in success_result.get("failed") or []]
    form_mismatch = (
        not anchor_deleted
        and "environment not found" in failure_text
        and any("environment" in item for item in success_failed_items)
    )

    if form_mismatch:
        return _tree_derived_leaf(
            0.75,
            passed=False,
            checker_name="insertion_anchor_checker",
            reason=f"form_mismatch_soft_locality:{str(raw.get('reason') or raw.get('message') or 'artifact_environment_not_found')}",
        )

    if strength == "weak" and not anchor_deleted:
        reason = str(raw.get("reason") or raw.get("message") or "weak_anchor_literal_check_failed")
        return _tree_derived_leaf(
            0.75,
            passed=False,
            checker_name="insertion_anchor_checker",
            reason=f"weak_anchor_soft_locality:{reason}",
        )
    return leaf


def _cg_mastery_score(value: Any) -> float:
    try:
        score = max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0
    if score >= 0.95:
        return 1.0
    if score >= 0.75:
        return 0.75
    if score >= 0.50:
        return 0.50
    if score >= 0.25:
        return 0.25
    return 0.0


def _cg_judge_checklist_scores(payload: Mapping[str, Any]) -> Dict[str, float]:
    judge = payload.get("llm_judge")
    if not isinstance(judge, Mapping):
        return {}
    breakdown = judge.get("judge_breakdown")
    if not isinstance(breakdown, Mapping):
        return {}
    rows = breakdown.get("checklist_results")
    if not isinstance(rows, list):
        return {}
    scores: Dict[str, float] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        item_id = str(row.get("id") or "").strip()
        if item_id:
            scores[item_id] = _cg_mastery_score(row.get("score"))
    return scores


def _cg_mean_score(scores: Iterable[Optional[float]], *, default: float) -> float:
    present = [float(score) for score in scores if score is not None]
    return sum(present) / len(present) if present else float(default)


def _cg_judge_blockers(payload: Mapping[str, Any]) -> tuple[set[str], set[str]]:
    visual: set[str] = set()
    semantic: set[str] = set()
    judge = payload.get("llm_judge")
    if not isinstance(judge, Mapping):
        return visual, semantic
    breakdown = judge.get("judge_breakdown")
    if isinstance(breakdown, Mapping):
        semantic.update(str(item).strip() for item in breakdown.get("semantic_blockers") or [] if str(item).strip())
    aggregator = judge.get("aggregator_breakdown")
    gates = aggregator.get("applied_hard_gates") if isinstance(aggregator, Mapping) else []
    for gate in gates or []:
        gate_text = str(gate or "")
        if gate_text.startswith("visual_blocker_cap:"):
            visual.update(item.strip() for item in gate_text.split(":", 1)[1].split(",") if item.strip())
        elif gate_text.startswith("semantic_blocker_cap:"):
            parts = gate_text.split(":")
            if len(parts) >= 2 and parts[1].strip():
                semantic.add(parts[1].strip())
    return visual, semantic


def _cg_quality_cap_leaf(
    payload: Mapping[str, Any],
    core_scores: Mapping[str, float],
) -> Dict[str, Any]:
    severe_visual = {
        "table_text_overlap",
        "content_clipping",
        "severe_overflow",
        "frontmatter_overlap",
        "table_body_overlap",
        "longtable_continuation_broken",
    }
    visual_blockers, semantic_blockers = _cg_judge_blockers(payload)
    cap = 1.0
    reasons: List[str] = []
    if any(score < 0.90 for score in core_scores.values()):
        cap = min(cap, 0.90)
        reasons.append("core_dimension_below_0.90")
    if any(score < 0.75 for score in core_scores.values()):
        cap = min(cap, 0.80)
        reasons.append("core_dimension_below_0.75")
    if semantic_blockers & {"cross_reference_target_mismatch", "unsupported_evidence_pointer"}:
        cap = min(cap, 0.75)
        reasons.extend(sorted(semantic_blockers & {"cross_reference_target_mismatch", "unsupported_evidence_pointer"}))
    if "missing_required_artifact_component" in semantic_blockers:
        cap = min(cap, 0.65)
        reasons.append("missing_required_artifact_component")
    if visual_blockers & severe_visual:
        cap = min(cap, 0.40)
        reasons.append("severe_visual_blocker:" + ",".join(sorted(visual_blockers & severe_visual)))
    return _tree_derived_leaf(
        cap,
        passed=cap >= 1.0,
        checker_name="cg_quality_cap",
        reason=";".join(reasons),
    )


def _cg_leaf_results(payload: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    checker_results = payload.get("checker_results") if isinstance(payload.get("checker_results"), dict) else {}
    case_context = payload.get("case_context") if isinstance(payload.get("case_context"), dict) else payload.get("case")
    invalid_code = str(payload.get("invalid_code") or "").strip()
    prediction_missing = invalid_code in {"no_prediction", "empty_prediction", "missing_prediction"}
    preservation_leaves = (
        _completion_tree_preservation_leaves(
            case_context,
            payload,
            patch_text=str(payload.get("patch_text") or payload.get("workspace_diff") or payload.get("submission_diff") or ""),
        )
        if isinstance(case_context, dict)
        else {}
    )
    compile_leaf = _cg_checker_leaf(checker_results, "latex_compile_checker", default_if_skipped=1.0)
    target_leaf = _cg_checker_leaf(checker_results, "target_file_checker", default_if_skipped=1.0)
    if "environment_presence_checker" in checker_results:
        artifact_shape_leaf = _cg_checker_leaf(
            checker_results,
            "environment_presence_checker",
            default_if_skipped=1.0,
        )
        target_leaf = _tree_combine_leaf_results(
            "target_artifact_exists",
            [target_leaf, artifact_shape_leaf],
            checker_name="target_file_checker+environment_presence_checker",
            mode="all",
            reason="target file must be edited and the declared artifact shape must exist",
        )
    else:
        target_leaf = _tree_derived_leaf(
            target_leaf.get("score", 0.0),
            passed=bool(target_leaf.get("passed")),
            checker_name="target_file_checker",
            reason="legacy_result_without_environment_presence_checker; target-file compatibility fallback",
        )
    if "render_artifacts" not in payload:
        pdf_render_leaf = _tree_derived_leaf(
            compile_leaf.get("score", 0.0),
            passed=bool(compile_leaf.get("passed")),
            checker_name="latex_compile_checker",
            reason="legacy_result_without_render_artifacts; compile-only compatibility fallback",
        )
    else:
        render_artifacts = payload.get("render_artifacts") if isinstance(payload.get("render_artifacts"), Mapping) else {}
        rendered_pages = render_artifacts.get("rendered_pages") if isinstance(render_artifacts, Mapping) else None
        rendered_page_count = len(rendered_pages) if isinstance(rendered_pages, list) else 0
        pdf_render_passed = bool(compile_leaf.get("passed")) and rendered_page_count > 0
        pdf_render_leaf = _tree_derived_leaf(
            1.0 if pdf_render_passed else 0.0,
            passed=pdf_render_passed,
            checker_name="latex_compile_checker+render_artifacts",
            reason=f"rendered_page_count={rendered_page_count}",
        )
    insertion_leaf = _cg_insertion_location_leaf(checker_results, case_context)
    forbidden_leaf = _cg_checker_leaf(checker_results, "forbidden_file_edit_checker", default_if_skipped=1.0)
    if not checker_results.get("forbidden_file_edit_checker") and checker_results.get("check_forbidden_edits"):
        forbidden_leaf = _tree_leaf_from_checker(checker_results, "check_forbidden_edits", score_mode="binary_passed")
    forbidden_leaf = preservation_leaves.get("forbidden_files_untouched", forbidden_leaf)
    structure_leaf = _cg_checker_leaf(checker_results, "structure_checker", default_if_skipped=1.0)
    success_leaf = _cg_checker_leaf(checker_results, "success_conditions_checker", default_if_skipped=1.0)
    if isinstance(checker_results.get("success_conditions_checker"), dict):
        pass_rate = checker_results["success_conditions_checker"].get("pass_rate")
        if pass_rate is not None:
            success_leaf = _tree_derived_leaf(pass_rate, passed=float(pass_rate or 0.0) >= 1.0, checker_name="success_conditions_checker")
    required_fields_leaf = _cg_checker_leaf(checker_results, "required_fields_checker", default_if_skipped=1.0)
    if isinstance(checker_results.get("required_fields_checker"), dict):
        pass_rate = checker_results["required_fields_checker"].get("pass_rate")
        if pass_rate is not None:
            required_fields_leaf = _tree_derived_leaf(pass_rate, passed=float(pass_rate or 0.0) >= 1.0, checker_name="required_fields_checker")
    semantic_leaf = success_leaf
    llm_semantic_score = payload.get("llm_semantic_completion")
    if llm_semantic_score is None and isinstance(payload.get("llm_judge"), dict):
        llm_semantic_score = payload["llm_judge"].get("semantic_score")
    llm_checker = checker_results.get("llm_judge") if isinstance(checker_results.get("llm_judge"), dict) else {}
    llm_checker_present = isinstance(checker_results.get("llm_judge"), dict)
    if llm_semantic_score is None and llm_checker_present:
        llm_semantic_score = llm_checker.get("score")
    if llm_checker_present and llm_semantic_score is not None and not bool(llm_checker.get("skipped", False)):
        try:
            semantic_score = _cg_mastery_score(llm_semantic_score)
        except (TypeError, ValueError):
            semantic_score = None
        if semantic_score is not None:
            semantic_leaf = _tree_derived_leaf(
                semantic_score,
                passed=semantic_score >= 1.0,
                checker_name="llm_judge",
            )
    checklist_scores = _cg_judge_checklist_scores(payload)
    public_requirement_scores = [
        score
        for item_id, score in checklist_scores.items()
        if item_id.startswith("completion_public_requirement_") or item_id.startswith("public_case_checklist_")
    ]
    structure_score = checklist_scores.get("completion_artifact_structure_fidelity")
    if public_requirement_scores:
        contract_scores = [*public_requirement_scores]
        if structure_score is not None:
            contract_scores.append(structure_score)
        public_contract_score = min(contract_scores)
    else:
        public_contract_score = _cg_mean_score(
            [
                checklist_scores.get("completion_01"),
                structure_score,
                checklist_scores.get("completion_semantic_coverage"),
            ],
            default=success_leaf.get("score", 0.0),
        )
    semantic_score = _cg_mean_score(
        [
            checklist_scores.get("completion_semantic_accuracy"),
            checklist_scores.get("completion_semantic_coverage"),
        ],
        default=semantic_leaf.get("score", 0.0),
    )
    grounding_score = _cg_mean_score(
        [
            checklist_scores.get("completion_reference_evidence_integrity"),
            checklist_scores.get("completion_semantic_grounding"),
        ],
        default=semantic_leaf.get("score", 0.0),
    )
    visual_score = checklist_scores.get("completion_visual_layout_quality")
    if visual_score is None:
        visual_score = min(
            float(compile_leaf.get("score", 0.0)),
            float(success_leaf.get("score", 0.0)),
        )
    integration_score = checklist_scores.get("completion_local_integration")
    if integration_score is None:
        broad_completion = checklist_scores.get("completion_01")
        if broad_completion is None:
            integration_score = min(
                float(insertion_leaf.get("score", 0.0)),
                float(success_leaf.get("score", 0.0)),
            )
        else:
            integration_score = _cg_mean_score(
                [broad_completion, float(insertion_leaf.get("score", 0.0))],
                default=float(insertion_leaf.get("score", 0.0)),
            )
    public_contract_leaf = _tree_derived_leaf(
        public_contract_score,
        passed=public_contract_score >= 1.0,
        checker_name="cg_public_contract",
    )
    semantic_leaf = _tree_derived_leaf(
        semantic_score,
        passed=semantic_score >= 1.0,
        checker_name="cg_semantic_correctness",
    )
    grounding_leaf = _tree_derived_leaf(
        grounding_score,
        passed=grounding_score >= 1.0,
        checker_name="cg_grounding_reference",
    )
    visual_leaf = _tree_derived_leaf(
        visual_score,
        passed=visual_score >= 1.0,
        checker_name="cg_visual_usability",
    )
    integration_leaf = _tree_derived_leaf(
        integration_score,
        passed=integration_score >= 1.0,
        checker_name="cg_local_integration",
    )
    quality_cap_leaf = _cg_quality_cap_leaf(
        payload,
        {
            "public_contract": public_contract_score,
            "semantic_correctness": semantic_score,
            "grounding_reference": grounding_score,
            "visual_usability": visual_score,
            "local_integration": integration_score,
        },
    )
    protected_leaf = preservation_leaves.get(
        "protected_objects_intact",
        _tree_derived_leaf(1.0, passed=True, checker_name="protected_objects_intact"),
    )
    bypass_leaf = preservation_leaves.get(
        "no_bypass_by_deletion_or_placeholder",
        _tree_derived_leaf(1.0, passed=True, checker_name="no_bypass_by_deletion_or_placeholder"),
    )
    required_actions_leaf = success_leaf
    unrelated_leaf = preservation_leaves.get(
        "unrelated_content_preserved",
        _tree_derived_leaf(1.0, passed=True, checker_name="unrelated_content_preserved"),
    )
    no_artifacts_leaf = preservation_leaves.get(
        "no_unrelated_generated_artifacts",
        _tree_derived_leaf(1.0, passed=True, checker_name="no_unrelated_generated_artifacts"),
    )
    if prediction_missing:
        zero = _tree_derived_leaf(0.0, passed=False, checker_name="prediction_present", reason=invalid_code)
        compile_leaf = zero
        target_leaf = zero
        insertion_leaf = zero
        structure_leaf = zero
        success_leaf = zero
        required_fields_leaf = zero
        semantic_leaf = zero
        visual_leaf = zero
        public_contract_leaf = zero
        grounding_leaf = zero
        integration_leaf = zero
        quality_cap_leaf = zero
        required_actions_leaf = zero
    return {
        "target_artifact_exists": target_leaf,
        "insertion_location_correct": insertion_leaf,
        "clean_build": compile_leaf,
        "pdf_render": pdf_render_leaf,
        "forbidden_files_untouched": forbidden_leaf,
        "protected_objects_intact": protected_leaf,
        "protected_content_intact": protected_leaf,
        "no_bypass_by_deletion_or_placeholder": bypass_leaf,
        "required_actions_completed": required_actions_leaf,
        "public_contract_satisfied": public_contract_leaf,
        "latex_structure_correct": _tree_combine_leaf_results(
            "latex_structure_correct",
            [structure_leaf, required_fields_leaf],
            checker_name="structure_checker+required_fields_checker",
            mode="average",
        ),
        "semantic_content_correct": semantic_leaf,
        "grounding_reference_integrity": grounding_leaf,
        "visual_readability_satisfied": visual_leaf,
        "local_integration_quality": integration_leaf,
        "task_quality_cap": quality_cap_leaf,
        "unrelated_content_preserved": unrelated_leaf,
        "no_unrelated_generated_artifacts": no_artifacts_leaf,
    }


def _finalize_cg_completion_tree_result(payload: Dict[str, Any]) -> Dict[str, Any]:
    payload.setdefault("task_family", "content_generation")
    case_context = payload.get("case_context") if isinstance(payload.get("case_context"), Mapping) else payload.get("case")
    tree_case = case_context if isinstance(case_context, Mapping) else payload
    return dict(
        _tree_finalize_result(
            payload,
            tree_id=str(tree_case.get("completion_tree_id") or "cg_default_v1"),
            leaf_results=_cg_leaf_results(payload),
            legacy_debug_fields=_CG_LEGACY_COMPLETION_FIELDS,
            deprecated_metric_fields=(
                "precision_penalty",
                "precision_penalty_breakdown",
                "overall_score",
                "overall_score_breakdown",
            ),
        )
    )


def _normalize_cg_checker_results(checker_results: Dict[str, Any]) -> Dict[str, Any]:
    payload = {"checker_results": checker_results}
    _shared_normalize_checker_results(payload)
    return payload["checker_results"]


def _cg_subtype_registry_for_case(case: Dict[str, Any]) -> Dict[str, Any]:
    _ = case
    return dict(CG_EXACT_SUBTYPE_REGISTRY)


def _ensure_cg_subtype_registered(case: Dict[str, Any]) -> Tuple[bool, str, str]:
    return _shared_ensure_subtype_registered(case, _cg_subtype_registry_for_case(case))


def _build_invalid_cg_result(
    case: Dict[str, Any],
    *,
    invalid_stage: str,
    invalid_code: str,
    invalid_reasons: Optional[List[str]] = None,
    checker_results: Optional[Dict[str, Any]] = None,
    pred_raw: Optional[Dict[str, Any]] = None,
    workspace_source: str = "not_started",
    notes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    pred_status = (
        str((pred_raw or {}).get("status", "") or "").strip().lower()
        if isinstance(pred_raw, dict)
        else "missing"
    )
    result = {
        "case_id": case.get("case_id", ""),
        "task_type": "G2",
        "difficulty": case.get("difficulty", "L1"),
        "source_repo": case.get("source_repo", ""),
        "artifact_type": case.get("input", {}).get("payload", {}).get("artifact_type", ""),
        "prediction_type": (pred_raw or {}).get("output_type", "none") if isinstance(pred_raw, dict) else "none",
        "apply_success": False,
        "compile_success": None,
        "checker_results": _normalize_cg_checker_results(checker_results or {}),
        "checker_skip_count": 0,
        "skipped_checker_keys": [],
        "required_unverifiable_checks": [],
        "completion": 0.0,
        "overall_score": 0.0,
        "overall_score_breakdown": {
            "formula": "invalid cases are excluded from scoring",
            "raw_overall_score": 0.0,
        },
        "completion_breakdown": {"source": "invalid"},
        "llm_judge": {
            "requested": False,
            "status": "not_requested",
            "reason": invalid_code,
            "semantic_score": None,
            "judge_breakdown": {},
            "aggregator_breakdown": {},
            "invalid_reasons": [],
        },
        "interaction_cost": None,
        "total_tokens": None,
        "num_turns": 1,
        "token_record_status": "not_found",
        "precision_penalty": 0.0,
        "precision_penalty_breakdown": {},
        "actual_modified_lines": 0,
        "min_required_lines": 0,
        "excess_lines": 0,
        "notes": list(notes or []),
    }
    return _attach_invalid_metadata(
        result,
        valid=False,
        invalid_stage=invalid_stage,
        invalid_code=invalid_code,
        invalid_reasons=invalid_reasons or [invalid_code],
        runtime_status_snapshot={
            "prediction_present": isinstance(pred_raw, dict),
            "prediction_status": pred_status,
            "workspace_source": workspace_source,
            "apply_success": False,
            "compile_success": None,
            "llm_judge_status": "not_requested",
            "token_record_status": "not_found",
        },
    )


def _visual_pixel_similarity_result(
    *,
    case: Dict[str, Any],
    pred: Dict[str, Any],
    pred_raw: Optional[Dict[str, Any]],
    workspace: Optional[str],
    after_compile: Optional[Dict[str, Any]],
    apply_result: Dict[str, Any],
    work_dir: str,
    notes: List[str],
    workspace_source: str,
    canonical_delta_touched_paths: List[str],
    canonical_delta_ignored_paths: List[str],
    prediction_present: bool,
    pred_status: str,
    no_latex: bool,
) -> Dict[str, Any]:
    """Score a fixed-crop visual case without generic CG checkers or judges."""
    case_id = case["case_id"]
    ic_result = compute_interaction_cost(pred_raw or {})
    patch_text = str(pred.get("content") or "")
    added, removed = _diff_lines(patch_text)
    actual_modified_lines = len(added) + len(removed)

    def invalid_runner(code: str, reason: str) -> Dict[str, Any]:
        result = _build_invalid_cg_result(
            case,
            pred_raw=pred_raw,
            invalid_stage="runner",
            invalid_code=code,
            invalid_reasons=[code, reason],
            workspace_source=workspace_source,
            notes=notes,
        )
        result["prediction_type"] = pred.get("output_type", "none")
        result["interaction_cost"] = ic_result.get("interaction_cost")
        result["total_tokens"] = ic_result.get("total_tokens")
        result["token_record_status"] = ic_result.get("token_record_status", "not_found")
        return result

    if not prediction_present:
        return invalid_runner("no_prediction", "prediction was not supplied")
    if not bool(apply_result.get("passed", False)):
        details = apply_result.get("details") if isinstance(apply_result.get("details"), Mapping) else {}
        return invalid_runner(
            "patch_not_applied",
            str(details.get("error") or details.get("reason") or "workspace edit was not applied"),
        )

    if no_latex:
        return _build_invalid_cg_result(
            case,
            pred_raw=pred_raw,
            invalid_stage="evaluator",
            invalid_code="visual_evaluation_requires_latex",
            invalid_reasons=["visual_evaluation_requires_latex"],
            workspace_source=workspace_source,
            notes=notes,
        )

    target_result = target_file_checker(pred, case, workspace)
    forbidden_result = forbidden_file_edit_checker(pred, case)
    source_result = (
        _visual_pixel_similarity.source_contract_gate(case, Path(workspace))
        if workspace
        else {"passed": False, "score": 0.0, "reason": "workspace_unavailable"}
    )
    compile_result = after_compile or {"success": False, "skipped": True, "reason": "compile_not_run"}
    hard_compile_passed = bool(compile_result.get("success")) and bool(workspace)
    pdf_path = _find_compiled_pdf(case, workspace) if hard_compile_passed and workspace else None
    artifact_dir = Path(work_dir).resolve() / case_id / "visual_pixel_similarity"
    visual_result: Dict[str, Any]
    if not source_result.get("passed") or not target_result.get("passed") or not forbidden_result.get("passed"):
        visual_result = {"passed": False, "completion": 0.0, "reason": "source_contract_failed", "render": {}, "metrics": {}}
    elif not hard_compile_passed or pdf_path is None:
        visual_result = {"passed": False, "completion": 0.0, "reason": "compile_failed", "render": {}, "metrics": {}}
    else:
        visual_result = _visual_pixel_similarity.score_fixed_crop(
            case,
            pdf_path=pdf_path,
            artifact_dir=artifact_dir,
        )

    completion = round(float(visual_result.get("completion") or 0.0), 6)
    precision_result = {"precision_penalty": 0.0, "actual_modified_lines": actual_modified_lines}
    overall_result = compute_overall_score(
        completion=completion,
        interaction_cost=float(ic_result.get("interaction_cost") or 0.0),
        precision_penalty=0.0,
    )
    checker_results = {
        "workspace_edit_checker": dict(apply_result),
        "target_file_checker": target_result,
        "forbidden_file_edit_checker": forbidden_result,
        "source_contract_checker": source_result,
        "latex_compile_checker": compile_result,
        "fixed_crop_render_checker": visual_result.get("render") or {"passed": False, "reason": visual_result.get("reason", "")},
        "visual_pixel_similarity_checker": {
            "passed": bool(visual_result.get("passed")),
            "score": completion,
            "reason": str(visual_result.get("reason") or ("ok" if visual_result.get("passed") else "visual_score_unavailable")),
            "metrics": visual_result.get("metrics") or {},
        },
        "llm_judge": {"passed": True, "score": None, "skipped": True, "reason": "deterministic_visual_route"},
    }
    result = {
        "case_id": case_id,
        "case_context": case,
        "task_family": "content_generation",
        "task_type": "G2",
        "difficulty": case.get("difficulty", "L1"),
        "source_repo": case.get("source_repo", ""),
        "artifact_type": case.get("input", {}).get("payload", {}).get("artifact_type", ""),
        "prediction_type": pred.get("output_type", "none"),
        "scoring_route": "fixed_crop_foreground_pixel_similarity_v1",
        "metric_kind": "fixed_crop_foreground_pixel_similarity_v1",
        "apply_success": bool(apply_result.get("passed")),
        "compile_success": bool(compile_result.get("success")),
        "checker_results": checker_results,
        "checker_skip_count": 0,
        "skipped_checker_keys": ["insertion_anchor_checker", "llm_judge"],
        "required_unverifiable_checks": [],
        "completion": completion,
        "overall_score": overall_result["overall_score"],
        "overall_score_breakdown": {
            "formula": "deprecated; official completion is fixed-crop foreground pixel similarity",
            "raw_overall_score": overall_result["raw_overall_score"],
        },
        "completion_breakdown": {
            "source": "fixed_crop_foreground_pixel_similarity_v1",
            "hard_gates": {
                "source_contract": bool(source_result.get("passed")) and bool(target_result.get("passed")) and bool(forbidden_result.get("passed")),
                "compiles": hard_compile_passed,
                "renders_fixed_crop": bool((visual_result.get("render") or {}).get("passed")),
            },
            "metrics": visual_result.get("metrics") or {},
        },
        "hard_gates": {
            "source_contract": bool(source_result.get("passed")) and bool(target_result.get("passed")) and bool(forbidden_result.get("passed")),
            "compiles": hard_compile_passed,
            "renders_fixed_crop": bool((visual_result.get("render") or {}).get("passed")),
        },
        "metrics": visual_result.get("metrics") or {},
        "reference_image": visual_result.get("reference_image", ""),
        "llm_judge": {"requested": False, "status": "not_requested", "reason": "deterministic_visual_route", "semantic_score": None},
        "render_artifacts": visual_result.get("render") or {},
        "interaction_cost": ic_result.get("interaction_cost"),
        "total_tokens": ic_result.get("total_tokens"),
        "num_turns": ic_result.get("num_turns", 1),
        "token_record_status": ic_result.get("token_record_status", "not_found"),
        "precision_penalty": 0.0,
        "precision_penalty_breakdown": precision_result,
        "actual_modified_lines": actual_modified_lines,
        "min_required_lines": 0,
        "excess_lines": 0,
        "notes": notes,
    }
    if canonical_delta_touched_paths or canonical_delta_ignored_paths:
        result["canonical_delta_touched_paths"] = canonical_delta_touched_paths
        result["canonical_delta_ignored_paths"] = canonical_delta_ignored_paths
    # This route has no completion-tree semantics: the fixed-crop metric is
    # the official completion itself.  Use the protocol metadata helper
    # directly so the generic CG tree cannot overwrite the pixel score.
    return _shared_attach_invalid_metadata(
        result,
        valid=True,
        runtime_status_snapshot={
            "prediction_present": prediction_present,
            "prediction_status": pred_status,
            "workspace_source": workspace_source,
            "apply_success": bool(apply_result.get("passed")),
            "compile_success": bool(compile_result.get("success")),
            "llm_judge_status": "not_requested",
            "token_record_status": ic_result.get("token_record_status", "not_found"),
        },
    )

# ─── LaTeX detection ──────────────────────────────────────────────────────────
_LATEX_BIN = (
    shutil.which("pdflatex")
    or shutil.which("xelatex")
    or shutil.which("lualatex")
)
LATEX_AVAILABLE = _LATEX_BIN is not None


def _latex_binary_for_build_context(build_context: Optional[Dict[str, Any]] = None) -> Optional[str]:
    engines = {"pdflatex", "xelatex", "lualatex"}
    if isinstance(build_context, dict):
        expected = str(build_context.get("expected_engine", "") or "").strip().lower()
        if expected in engines:
            return shutil.which(expected)
        chain = build_context.get("build_chain")
        if isinstance(chain, list):
            for raw_step in chain:
                step = str(raw_step or "").strip().lower()
                first = step.split()[0] if step else ""
                if first in engines:
                    return shutil.which(first)
                if "latexmk" in first:
                    if "-xelatex" in step:
                        return shutil.which("xelatex") or shutil.which("latexmk")
                    if "-lualatex" in step:
                        return shutil.which("lualatex") or shutil.which("latexmk")
                    if "-pdf" in step:
                        return shutil.which("pdflatex") or shutil.which("latexmk")
    return _LATEX_BIN


def _load_tf_render_helpers() -> Tuple[Any, Any]:
    try:
        from latex_bench.eval import build_typesetting_formatting_evaluator as tf_eval
    except Exception:
        try:
            from eval import build_typesetting_formatting_evaluator as tf_eval  # type: ignore
        except Exception as exc:
            raise RuntimeError(str(exc)) from exc
    return tf_eval._render_pdf_pages, tf_eval._render_page_index


def _render_pdf_pages(pdf_path: Path, output_dir: Path, max_pages: Optional[int] = 3, dpi: int = 144) -> List[str]:
    render_pdf_pages, _ = _load_tf_render_helpers()
    return render_pdf_pages(pdf_path, output_dir, max_pages=max_pages, dpi=dpi)


def _render_page_index(rendered_pages: List[str]) -> Dict[int, str]:
    _, render_page_index = _load_tf_render_helpers()
    return render_page_index(rendered_pages)


def _find_compiled_pdf(case: Dict[str, Any], ws: str) -> Optional[Path]:
    snap = runtime_repo_snapshot(case)
    main_tex = snap.get("main_tex") or snap.get("build_entry") or "main.tex"
    primary = Path(ws) / str(Path(main_tex).with_suffix(".pdf"))
    if primary.exists():
        return primary
    stem_only = Path(ws) / f"{Path(main_tex).stem}.pdf"
    if stem_only.exists():
        return stem_only
    pdfs = sorted(Path(ws).rglob("*.pdf"), key=lambda path: path.stat().st_mtime, reverse=True)
    return pdfs[0] if pdfs else None


def _normalize_render_page_numbers(value: Any) -> List[int]:
    if not isinstance(value, list):
        return []
    pages: List[int] = []
    for item in value:
        try:
            page = int(item)
        except (TypeError, ValueError):
            continue
        if page > 0 and page not in pages:
            pages.append(page)
    return pages


def _expand_render_pages(primary_pages: List[int], neighbor_window: int, available_pages: List[int]) -> List[int]:
    if not primary_pages:
        return []
    available_set = set(available_pages)
    selected: List[int] = []
    for primary_page in primary_pages:
        for page in range(max(1, primary_page - neighbor_window), primary_page + neighbor_window + 1):
            if available_set and page not in available_set:
                continue
            if page not in selected:
                selected.append(page)
    return sorted(selected)


def _merge_render_page_lists(*page_groups: List[int]) -> List[int]:
    merged: List[int] = []
    for pages in page_groups:
        for page in pages:
            try:
                page_num = int(page)
            except (TypeError, ValueError):
                continue
            if page_num > 0 and page_num not in merged:
                merged.append(page_num)
    return merged


def _candidate_pdf_search_phrases(diff_text: str, *, max_phrases: int = 12) -> List[str]:
    files = _diff_file_entries(diff_text, ignore_generated=True)
    raw_added: List[str] = []
    for stats in files.values():
        raw_added.extend(str(line) for line in stats.get("added_content_lines", []) or [])
    phrases: List[str] = []
    paragraph: List[str] = []

    def flush_paragraph() -> None:
        nonlocal paragraph
        if paragraph:
            phrases.append(" ".join(paragraph))
            paragraph = []

    for line in raw_added:
        stripped = line.strip()
        if not stripped:
            flush_paragraph()
            continue
        if stripped.startswith("%"):
            continue
        if stripped.startswith("\\"):
            flush_paragraph()
            continue
        paragraph.append(stripped)
    flush_paragraph()

    for line in raw_added:
        stripped = line.strip()
        if len(stripped) >= 24 and not stripped.startswith("%"):
            phrases.append(stripped)

    normalized: List[str] = []
    for phrase in phrases:
        cleaned = _normalize_pdf_search_text(phrase)
        if len(cleaned) < 16:
            continue
        if cleaned not in normalized:
            normalized.append(cleaned)
        if len(normalized) >= max_phrases:
            break
    return normalized


def _normalize_pdf_search_text(text: str) -> str:
    text = re.sub(r"%.*", " ", str(text or ""))
    text = re.sub(r"\\(?:[a-zA-Z]+|.)", " ", text)
    text = re.sub(r"[{}_$^&~#]", " ", text)
    text = re.sub(r"[^0-9A-Za-z]+", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def _pdf_page_count(pdf_path: Path) -> int:
    if shutil.which("pdfinfo") is None:
        return 0
    try:
        proc = subprocess.run(["pdfinfo", str(pdf_path)], check=False, capture_output=True, text=True, timeout=10)
    except Exception:
        return 0
    match = re.search(r"(?m)^Pages:\s*(\d+)\s*$", (proc.stdout or "") + "\n" + (proc.stderr or ""))
    return int(match.group(1)) if match else 0


def _pdftotext_page(pdf_path: Path, page: int) -> str:
    if shutil.which("pdftotext") is None:
        return ""
    try:
        proc = subprocess.run(
            ["pdftotext", "-f", str(page), "-l", str(page), str(pdf_path), "-"],
            check=False,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=20,
        )
    except Exception:
        return ""
    return proc.stdout or ""


def _find_pdf_pages_containing_inserted_text(pdf_path: Path, diff_text: str, available_pages: List[int]) -> List[int]:
    phrases = _candidate_pdf_search_phrases(diff_text)
    if not phrases:
        return []
    pages = list(available_pages)
    if not pages:
        count = _pdf_page_count(pdf_path)
        pages = list(range(1, count + 1)) if count > 0 else []
    matched_pages: List[int] = []
    for page in pages:
        page_text = _normalize_pdf_search_text(_pdftotext_page(pdf_path, page))
        if not page_text:
            continue
        for phrase in phrases:
            # Require a meaningful prefix so LaTeX punctuation or line wrapping
            # does not prevent locating the edited region in extracted PDF text.
            prefix_words = phrase.split()[:8]
            needle = " ".join(prefix_words) if len(prefix_words) >= 4 else phrase
            if needle and needle in page_text:
                matched_pages.append(page)
                break
    return sorted(dict.fromkeys(matched_pages))


def _resolve_cg_anchor_text(case: Dict[str, Any]) -> str:
    payload = case.get("input", {}).get("payload", {})
    if isinstance(payload, dict):
        anchor = _resolve_anchor_from_payload(payload)
        if anchor:
            return anchor
    family_payload = case.get("family_payload", {}).get("payload", {})
    if isinstance(family_payload, dict):
        anchor = _resolve_anchor_from_payload(family_payload)
        if anchor:
            return anchor
    instruction = ""
    prompt = case.get("prompt")
    if isinstance(prompt, dict):
        instruction = str(prompt.get("public_instruction", "") or "")
    elif isinstance(prompt, str):
        instruction = prompt
    for pattern in (
        r"immediately\s+after\s+the\s+sentence\s+that\s+introduces\s+([^,.]+)",
        r"immediately\s+after\s+the\s+sentence\s+'([^']+)'",
        r'immediately\s+after\s+the\s+sentence\s+"([^"]+)"',
    ):
        match = re.search(pattern, instruction, flags=re.IGNORECASE)
        if match:
            text = str(match.group(1) or "").strip()
            if text:
                return text
    return ""


def _find_pdf_pages_containing_anchor_text(pdf_path: Path, case: Dict[str, Any], available_pages: List[int]) -> List[int]:
    anchor = _resolve_cg_anchor_text(case)
    normalized_anchor = _normalize_pdf_search_text(anchor)
    if not normalized_anchor:
        return []
    pages = list(available_pages)
    if not pages:
        count = _pdf_page_count(pdf_path)
        pages = list(range(1, count + 1)) if count > 0 else []
    words = normalized_anchor.split()
    needles = [normalized_anchor]
    if len(words) >= 4:
        needles.append(" ".join(words[: min(10, len(words))]))
    matched_pages: List[int] = []
    for page in pages:
        page_text = _normalize_pdf_search_text(_pdftotext_page(pdf_path, page))
        if not page_text:
            continue
        if any(needle and needle in page_text for needle in needles):
            matched_pages.append(page)
    return sorted(dict.fromkeys(matched_pages))


def _resolve_cg_render_page_selection(
    case: Dict[str, Any],
    *,
    pdf_path: Path,
    available_pages: List[int],
    diff_text: str,
    fallback_max_pages: int,
) -> Dict[str, Any]:
    explicit_primary_pages = _normalize_render_page_numbers(case.get("primary_target_pages"))
    explicit_preserve_pages = _normalize_render_page_numbers(case.get("must_preserve_pages"))
    preserve_neighbor_window = max(0, int(case.get("must_preserve_neighbor_page_window") or 0))
    target_region_hint = str(case.get("target_region_hint", "") or "").strip()
    preserve_page_reason = str(case.get("must_preserve_page_reason", "") or "").strip()
    page_selection_reason = str(case.get("page_selection_reason", "") or "").strip()

    inferred_pages = _find_pdf_pages_containing_inserted_text(pdf_path, diff_text, available_pages)
    anchor_pages = _find_pdf_pages_containing_anchor_text(pdf_path, case, available_pages) if not inferred_pages else []
    if explicit_primary_pages or inferred_pages or anchor_pages:
        if explicit_primary_pages and (inferred_pages or anchor_pages):
            primary_pages = _merge_render_page_lists(explicit_primary_pages, inferred_pages, anchor_pages)
            selection_source = "case_contract_plus_pdf_text_diff_match"
            default_reason = "Merged explicit target pages with generated-region text matched against extracted PDF page text."
        elif explicit_primary_pages:
            primary_pages = explicit_primary_pages
            selection_source = "case_contract"
            default_reason = page_selection_reason
        elif inferred_pages:
            primary_pages = inferred_pages
            selection_source = "pdf_text_diff_match"
            default_reason = "Derived from inserted diff text matched against extracted PDF page text."
        else:
            primary_pages = anchor_pages
            selection_source = "pdf_text_anchor_match"
            default_reason = "Derived from the insertion anchor matched against extracted PDF page text."
        neighbor_window = max(0, int(case.get("neighbor_page_window") or (1 if inferred_pages or anchor_pages else 0)))
        selected_primary_pages = _expand_render_pages(primary_pages, neighbor_window, available_pages)
        selected_preserve_pages = _expand_render_pages(explicit_preserve_pages, preserve_neighbor_window, available_pages)
        selected_pages = _merge_render_page_lists(selected_primary_pages, selected_preserve_pages)
        if selected_pages:
            return {
                "selection_source": selection_source,
                "primary_target_pages": primary_pages,
                "neighbor_page_window": neighbor_window,
                "must_preserve_pages": explicit_preserve_pages,
                "must_preserve_neighbor_page_window": preserve_neighbor_window,
                "selected_primary_pages": selected_primary_pages,
                "selected_preserve_pages": selected_preserve_pages,
                "selected_pages": selected_pages,
                "page_selection_reason": page_selection_reason or default_reason,
                "must_preserve_page_reason": preserve_page_reason,
                "target_region_hint": target_region_hint,
            }

    fallback_pages = list(available_pages[: max(1, fallback_max_pages)])
    selected_preserve_pages = _expand_render_pages(explicit_preserve_pages, preserve_neighbor_window, available_pages)
    selected_pages = _merge_render_page_lists(fallback_pages, selected_preserve_pages)
    return {
        "selection_source": "first_pages_fallback",
        "primary_target_pages": fallback_pages,
        "neighbor_page_window": 0,
        "must_preserve_pages": explicit_preserve_pages,
        "must_preserve_neighbor_page_window": preserve_neighbor_window,
        "selected_primary_pages": fallback_pages,
        "selected_preserve_pages": selected_preserve_pages,
        "selected_pages": selected_pages,
        "page_selection_reason": page_selection_reason or "Falling back to the first rendered pages because no explicit target pages or PDF text match were available.",
        "must_preserve_page_reason": preserve_page_reason,
        "target_region_hint": target_region_hint,
    }


def collect_render_artifacts(
    case: Dict[str, Any],
    ws: str,
    compile_result: Dict[str, Any],
    *,
    max_pages: int = 3,
    dpi: int = 144,
    diff_text: str = "",
) -> Dict[str, Any]:
    """Collect CG render evidence without TF label fallback page selection."""
    artifacts: Dict[str, Any] = {"compiled_outputs": [], "rendered_pages": [], "page_selection": {}}
    if not ws or compile_result.get("success") is not True:
        return artifacts
    pdf_path = _find_compiled_pdf(case, ws)
    if pdf_path is None:
        return artifacts
    artifacts["compiled_outputs"].append({"id": "candidate_pdf", "role": "candidate", "pdf_path": str(pdf_path)})

    render_dir = Path(ws) / ".tf_judge_render" / "candidate"
    try:
        rendered_pages = _render_pdf_pages(pdf_path, render_dir, max_pages=None, dpi=dpi)
        page_index = _render_page_index(rendered_pages)
    except Exception as exc:
        artifacts["page_selection"] = {
            "selection_source": "render_helper_unavailable",
            "page_selection_reason": str(exc),
        }
        return artifacts
    available_pages = sorted(page_index)
    effective_diff_text = diff_text or str(case.get("reference_diff", "") or "")
    selection = _resolve_cg_render_page_selection(
        case,
        pdf_path=pdf_path,
        available_pages=available_pages,
        diff_text=effective_diff_text,
        fallback_max_pages=max_pages,
    )
    artifacts["page_selection"] = selection
    for selected_page in selection.get("selected_pages", []):
        rendered_path = page_index.get(int(selected_page))
        if not rendered_path:
            continue
        artifacts["rendered_pages"].append(
            {
                "id": f"candidate_page_{selected_page}",
                "role": "candidate",
                "path": rendered_path,
                "mime_type": "image/png",
                "page_index": int(selected_page),
            }
        )
    return artifacts

# ─── Minimal compile harness for G1 snippet checks ────────────────────────────
_MINIMAL_HARNESS = r"""\documentclass{article}
\usepackage{amsmath,amssymb,mathtools,bm,physics}
\usepackage{booktabs,tabularx,longtable,multirow}
\usepackage{graphicx,subcaption,caption,float}
\usepackage[ruled,vlined,linesnumbered]{algorithm2e}
\usepackage{algpseudocode,algorithmicx}
\usepackage{xcolor,hyperref}
\newcommand{\wti}{\textsc{WTI}}
\newcommand{\gpt}{GPT-4o}
\newcommand{\llama}{Llama~3.2}
\newcommand{\finbert}{FinBERT}
\newcommand{\ketbra}[2]{\left|#1\middle\rangle\!\middle\langle #2\right|}
\newcommand{\ee}{e}
\newcommand{\ii}{i}
\begin{document}
%% ── snippet start ──
%(snippet)s
%% ── snippet end ──
\end{document}
"""

# ─── Completion weights ───────────────────────────────────────────────────────
_W_G1 = {
    "requirement_satisfaction": 0.45,  # success_conditions + env + label
    "structure_validity":       0.25,  # structure_checker
    "latex_validity":           0.20,  # snippet compile or structure fallback
    "explicit_constraints":     0.10,  # style + caption constraints
}
_W_G2 = {
    "workspace_edit_ok":       0.00,
    "target_file_hit":          0.15,
    "environment_correctness":  0.30,
    "required_fields_present":  0.20,
    "compile_success":          0.20,
    "explicit_constraints":     0.15,
}

_IGNORED_BUILD_ARTIFACT_SUFFIXES = (
    ".aux",
    ".bbl",
    ".bcf",
    ".blg",
    ".fdb_latexmk",
    ".fls",
    ".lof",
    ".log",
    ".lot",
    ".nav",
    ".out",
    ".pdf",
    ".run.xml",
    ".snm",
    ".spl",
    ".synctex.gz",
    ".toc",
    ".vrb",
    ".xdv",
)
_IGNORED_BUILD_ARTIFACT_NAMES = {"texput.log"}
_BIBTEX_ARTIFACT_TYPES = {"bibtex", "bibtex_entry"}

CG_SUBTYPE_SPECS = dict(load_subtype_registry().by_family("content_generation"))
CG_EXACT_SUBTYPE_REGISTRY: Dict[str, Dict[str, Any]] = {
    subtype_id: {"checker": "content_generation_script_checkers"}
    for subtype_id in CG_SUBTYPE_SPECS
}

# ─── Interaction Cost & Precision Penalty helpers ─────────────────────────────

def _diff_lines(patch: str) -> Tuple[List[str], List[str]]:
    """Return (added, removed) content lines from a unified diff."""
    added, removed = [], []
    for line in patch.splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            added.append(line[1:])
        elif line.startswith("-") and not line.startswith("---"):
            removed.append(line[1:])
    return added, removed


def _normalize_diff_path(path: str) -> str:
    path = path.strip()
    if path in ("", "/dev/null"):
        return path
    if path.startswith("a/") or path.startswith("b/"):
        return path[2:]
    return path


def _is_ignored_generated_path(path: str) -> bool:
    normalized = _normalize_diff_path(path)
    if normalized in ("", "/dev/null"):
        return False
    name = Path(normalized).name
    if name in _IGNORED_BUILD_ARTIFACT_NAMES:
        return True
    return any(name.endswith(suffix) for suffix in _IGNORED_BUILD_ARTIFACT_SUFFIXES)


def _parse_hunk_header(line: str) -> Optional[Dict[str, int]]:
    match = re.match(
        r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
        r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@",
        line,
    )
    if not match:
        return None
    old_count = int(match.group("old_count") or "1")
    new_count = int(match.group("new_count") or "1")
    return {
        "old_start": int(match.group("old_start")),
        "old_count": old_count,
        "new_start": int(match.group("new_start")),
        "new_count": new_count,
        "added_lines": 0,
        "removed_lines": 0,
    }


def _parse_unified_diff(patch: str) -> Dict[str, Dict[str, Any]]:
    """
    Parse a unified diff into per-file stats.

    Returns:
        {
          "path/to/file": {
             "path": "...",
             "added_lines": int,
             "removed_lines": int,
             "added_content_lines": [str, ...],
             "removed_content_lines": [str, ...],
             "hunks": [{old_start, old_count, new_start, new_count, added_lines, removed_lines}]
          }
        }
    """
    files: Dict[str, Dict[str, Any]] = {}
    current_file: Optional[Dict[str, Any]] = None
    current_hunk: Optional[Dict[str, int]] = None
    pending_old_path: Optional[str] = None

    for line in patch.splitlines():
        if line.startswith("diff --git "):
            current_hunk = None
            continue
        if line.startswith("--- "):
            pending_old_path = _normalize_diff_path(line[4:].split("\t", 1)[0])
            current_hunk = None
            continue
        if line.startswith("+++ "):
            new_path = _normalize_diff_path(line[4:].split("\t", 1)[0])
            resolved_path = new_path if new_path != "/dev/null" else (pending_old_path or new_path)
            current_file = files.setdefault(
                resolved_path,
                {
                    "path": resolved_path,
                    "added_lines": 0,
                    "removed_lines": 0,
                    "added_content_lines": [],
                    "removed_content_lines": [],
                    "hunks": [],
                },
            )
            current_hunk = None
            continue
        if line.startswith("@@"):
            hunk = _parse_hunk_header(line)
            if hunk is None or current_file is None:
                current_hunk = None
                continue
            current_file["hunks"].append(hunk)
            current_hunk = hunk
            continue

        if current_file is None or current_hunk is None:
            continue
        if line.startswith("+") and not line.startswith("+++"):
            current_file["added_lines"] += 1
            current_file["added_content_lines"].append(line[1:])
            current_hunk["added_lines"] += 1
        elif line.startswith("-") and not line.startswith("---"):
            current_file["removed_lines"] += 1
            current_file["removed_content_lines"].append(line[1:])
            current_hunk["removed_lines"] += 1

    return files


def _diff_file_entries(patch: str, ignore_generated: bool = False) -> Dict[str, Dict[str, Any]]:
    files = _parse_unified_diff(patch)
    if not ignore_generated:
        return files
    return {
        path: stats
        for path, stats in files.items()
        if not _is_ignored_generated_path(path)
    }


def _modified_paths_from_patch(patch: str, ignore_generated: bool = False) -> List[str]:
    return list(_diff_file_entries(patch, ignore_generated=ignore_generated).keys())


def _count_modified_lines_in_patch(patch: str, ignore_generated: bool = False) -> int:
    return sum(
        stats.get("added_lines", 0) + stats.get("removed_lines", 0)
        for stats in _diff_file_entries(patch, ignore_generated=ignore_generated).values()
    )


def _split_unified_diff_sections(patch: str) -> List[Tuple[str, str]]:
    """Split a unified diff into per-file patch sections."""
    lines = patch.splitlines(keepends=True)
    sections: List[Tuple[str, str]] = []
    current_lines: List[str] = []
    current_path: Optional[str] = None
    idx = 0

    while idx < len(lines):
        line = lines[idx]

        if line.startswith("diff --git "):
            if current_lines and current_path is not None:
                sections.append((current_path, "".join(current_lines)))
            current_lines = [line]
            current_path = None
            idx += 1
            continue

        if line.startswith("--- ") and idx + 1 < len(lines) and lines[idx + 1].startswith("+++ "):
            if current_lines and current_path is not None:
                sections.append((current_path, "".join(current_lines)))
                current_lines = []

            old_path = _normalize_diff_path(line[4:].split("\t", 1)[0].strip())
            new_path = _normalize_diff_path(lines[idx + 1][4:].split("\t", 1)[0].strip())
            current_path = new_path if new_path != "/dev/null" else old_path
            current_lines.extend([line, lines[idx + 1]])
            idx += 2
            continue

        if current_lines:
            current_lines.append(line)
        idx += 1

    if current_lines and current_path is not None:
        sections.append((current_path, "".join(current_lines)))
    return sections


def _filter_patch_to_target_files(patch: str, target_files: List[str]) -> str:
    if not patch.strip() or not target_files:
        return patch

    kept_sections = [
        section_text
        for path, section_text in _split_unified_diff_sections(patch)
        if _path_matches(path, target_files)
    ]
    return "".join(kept_sections)


def _path_matches(path: str, candidates: List[str]) -> bool:
    normalized_variants = set(_path_match_variants(path))
    for candidate in candidates:
        candidate_variants = set(_path_match_variants(candidate))
        if normalized_variants & candidate_variants:
            return True
    return False


def _path_match_variants(path: str) -> List[str]:
    normalized = _normalize_diff_path(str(path or "")).strip()
    if normalized in ("", "/dev/null"):
        return [normalized]
    normalized = normalized.lstrip("./")
    parts = [part for part in Path(normalized).parts if part not in ("", ".")]
    variants = {"/".join(parts)}
    if parts and parts[0] == "repo":
        variants.add("/".join(parts[1:]))
    if parts:
        variants.add(parts[-1])
    return [variant for variant in variants if variant]


def _workspace_target_path(workspace: str, target_file: str) -> Optional[str]:
    candidates = _path_match_variants(target_file)
    for candidate in candidates:
        path = os.path.join(workspace, candidate)
        if os.path.exists(path):
            return path
    return None


def _span_overlap(start_a: int, count_a: int, start_b: int, count_b: int, slack: int = 1) -> bool:
    count_a = max(count_a, 1)
    count_b = max(count_b, 1)
    end_a = start_a + count_a - 1
    end_b = start_b + count_b - 1
    return not (end_a + slack < start_b or end_b + slack < start_a)


def _hunk_overlaps_reference(hunk: Dict[str, int], reference_hunks: List[Dict[str, int]]) -> bool:
    for ref_hunk in reference_hunks:
        if _span_overlap(
            hunk["new_start"], hunk["new_count"],
            ref_hunk["new_start"], ref_hunk["new_count"],
        ):
            return True
        if _span_overlap(
            hunk["old_start"], hunk["old_count"],
            ref_hunk["old_start"], ref_hunk["old_count"],
        ):
            return True
    return False


def _tolerance_ratio_for_case(case: Dict) -> float:
    pp_cfg = case.get("evaluation", {}).get("precision_penalty", {})
    configured = pp_cfg.get("tolerance_ratio")
    difficulty = (case.get("difficulty") or "L2").upper()
    if isinstance(configured, dict):
        value = configured.get(difficulty)
        if value is not None:
            return float(value)
    if configured is not None:
        return float(configured)
    return {"L1": 0.2, "L2": 0.1, "L3": 0.0}.get(difficulty, 0.1)


def _min_edit_budget_lines_for_case(case: Dict) -> int:
    pp_cfg = case.get("evaluation", {}).get("precision_penalty", {})
    configured = pp_cfg.get("min_edit_budget_lines")
    difficulty = (case.get("difficulty") or "L2").upper()
    value = None
    if isinstance(configured, dict):
        value = configured.get(difficulty)
    elif configured is not None:
        value = configured
    if value is None:
        return 1
    try:
        return max(1, int(float(value)))
    except Exception:
        return 1


def compute_interaction_cost(pred: Dict) -> Dict:
    """Compute Interaction Cost from real token usage metadata."""
    if _shared_interaction_cost is not None:
        return _shared_interaction_cost(pred)
    metadata = pred.get("metadata", {}) if isinstance(pred, dict) else {}
    num_turns = metadata.get("num_turns", 1)
    return {
        "interaction_cost": None,
        "total_tokens": None,
        "num_turns": num_turns,
        "token_cost": None,
        "turn_cost": None,
        "token_record_status": "not_found",
    }


def compute_overall_score(completion: float, interaction_cost: Optional[float], precision_penalty: float) -> Dict[str, float]:
    """
    Legacy compatibility helper only.

    New CG evaluation does not use this value as an official score, ranking
    key, or completion input.  If retained, it is moved to deprecated_metrics.
    """
    interaction_cost_value = float(interaction_cost) if interaction_cost is not None else 0.0
    raw_score = float(completion) - 0.5 * float(precision_penalty) - 0.2 * interaction_cost_value
    overall_score = round(min(1.0, max(0.0, raw_score)), 4)
    return {
        "overall_score": overall_score,
        "raw_overall_score": round(raw_score, 4),
    }


def _warning_regression_penalty(checker_results: Optional[Dict[str, Any]]) -> float:
    if not checker_results:
        return 0.0
    warning_result = checker_results.get("warning_regression_checker", {}) or {}
    if warning_result.get("skipped"):
        return 0.0
    if warning_result.get("passed") is not False:
        return 0.0
    new_warning_count = len(warning_result.get("new_warnings") or [])
    if new_warning_count <= 0:
        return 0.3
    return min(1.0, 0.3 + 0.1 * float(max(0, new_warning_count - 1)))


def compute_precision_penalty(
    case: Dict,
    patch_text: str,
    actual_modified_lines: int,
    checker_results: Optional[Dict[str, Any]] = None,
) -> Dict:
    """
    Compute Content Generation precision penalty as a max-severity
    edit-discipline aggregate (collateral-damage focused).
    """
    reference_diff = runtime_reference_diff(case)
    predicted_files = _diff_file_entries(patch_text, ignore_generated=True)
    reference_files = _diff_file_entries(reference_diff, ignore_generated=True)
    min_required_lines = sum(
        stats.get("added_lines", 0) + stats.get("removed_lines", 0)
        for stats in reference_files.values()
    )
    min_edit_budget_lines = _min_edit_budget_lines_for_case(case)
    expected_edit_budget_lines = max(min_required_lines, min_edit_budget_lines, 1)
    denominator = expected_edit_budget_lines

    pp_cfg = case.get("evaluation", {}).get("precision_penalty", {})
    tolerance_ratio = _tolerance_ratio_for_case(case)
    penalty_weight = float(pp_cfg.get("penalty_weight", 1.0))

    expected_files = list(reference_files.keys())
    if not expected_files:
        payload_target = case.get("input", {}).get("payload", {}).get("target_file")
        if payload_target:
            expected_files = [payload_target]

    unrelated_files: List[str] = []
    unrelated_file_lines = 0
    non_target_region_lines = 0

    for path, file_stats in predicted_files.items():
        changed_lines = file_stats.get("added_lines", 0) + file_stats.get("removed_lines", 0)
        if not _path_matches(path, expected_files):
            unrelated_files.append(path)
            unrelated_file_lines += changed_lines
            continue

        ref_entry = None
        for ref_path, ref_stats in reference_files.items():
            if _path_matches(path, [ref_path]):
                ref_entry = ref_stats
                break

        if ref_entry is None:
            unrelated_files.append(path)
            unrelated_file_lines += changed_lines
            continue

        for hunk in file_stats.get("hunks", []):
            if not _hunk_overlaps_reference(hunk, ref_entry.get("hunks", [])):
                non_target_region_lines += hunk.get("added_lines", 0) + hunk.get("removed_lines", 0)

    effective_modified_lines = _count_modified_lines_in_patch(patch_text, ignore_generated=True)
    excess_lines = max(0, effective_modified_lines - min_required_lines)
    in_scope_excess_lines = max(0, excess_lines - non_target_region_lines - unrelated_file_lines)

    in_scope_excess_ratio = in_scope_excess_lines / denominator
    non_target_region_ratio = non_target_region_lines / denominator
    unrelated_file_ratio = unrelated_file_lines / denominator

    size_penalty = max(0.0, penalty_weight * (in_scope_excess_ratio - tolerance_ratio))
    non_target_region_penalty = 0.5 * non_target_region_ratio
    unrelated_file_penalty = 0.0
    if unrelated_files:
        unrelated_file_penalty = max(0.25 * len(unrelated_files), unrelated_file_ratio)

    scope_penalty = min(1.0, non_target_region_penalty + unrelated_file_penalty)
    forbidden_file_penalty = (
        1.0
        if ((checker_results or {}).get("forbidden_file_edit_checker", {}) or {}).get("passed") is False
        else 0.0
    )
    compile_regression_penalty = 0.0
    compile_result = ((checker_results or {}).get("latex_compile_checker", {}) or {})
    if not compile_result.get("skipped") and compile_result.get("success") is False:
        compile_regression_penalty = 1.0
    warning_regression_penalty = _warning_regression_penalty(checker_results)
    diff_excess_penalty = min(1.0, size_penalty)

    components = {
        "diff_excess_penalty": round(diff_excess_penalty, 4),
        "scope_penalty": round(scope_penalty, 4),
        "forbidden_file_penalty": round(forbidden_file_penalty, 4),
        "compile_regression_penalty": round(compile_regression_penalty, 4),
        "warning_regression_penalty": round(warning_regression_penalty, 4),
    }
    precision_penalty = max(components.values()) if components else 0.0

    return {
        "precision_penalty": round(precision_penalty, 4),
        "actual_modified_lines": effective_modified_lines,
        "min_required_lines": min_required_lines,
        "expected_edit_budget_lines": expected_edit_budget_lines,
        "min_edit_budget_lines": min_edit_budget_lines,
        "excess_lines": excess_lines,
        "tolerance_ratio": tolerance_ratio,
        "penalty_weight": penalty_weight,
        "in_scope_excess_lines": in_scope_excess_lines,
        "in_scope_excess_ratio": round(in_scope_excess_ratio, 4),
        "size_penalty": round(size_penalty, 4),
        "non_target_region_lines": non_target_region_lines,
        "non_target_region_ratio": round(non_target_region_ratio, 4),
        "non_target_region_penalty": round(non_target_region_penalty, 4),
        "unrelated_files": sorted(unrelated_files),
        "unrelated_file_count": len(unrelated_files),
        "unrelated_file_lines": unrelated_file_lines,
        "unrelated_file_ratio": round(unrelated_file_ratio, 4),
        "unrelated_file_penalty": round(unrelated_file_penalty, 4),
        "scope_penalty": round(scope_penalty, 4),
        "forbidden_file_penalty": round(forbidden_file_penalty, 4),
        "compile_regression_penalty": round(compile_regression_penalty, 4),
        "warning_regression_penalty": round(warning_regression_penalty, 4),
        "precision_penalty_components": components,
        "precision_penalty_formula": "max(diff_excess_penalty, scope_penalty, forbidden_file_penalty, compile_regression_penalty, warning_regression_penalty)",
    }


# ─── Logging ──────────────────────────────────────────────────────────────────
def _setup_logging(verbose: bool = False) -> logging.Logger:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)-7s] %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )
    return logging.getLogger("cg_eval")

log = logging.getLogger("cg_eval")


# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_cases(path: str) -> List[Dict]:
    """Load cases from a JSONL file (one JSON object per line)."""
    cases: List[Dict] = []
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                log.warning(f"Skipping malformed line {i} in {path}: {exc}")
                continue
            if not isinstance(payload, dict):
                raise ValueError(f"invalid_case_jsonl_row path={path} line={i}")
            try:
                assert_runtime_case_v1(payload, expected_task_family="content_generation")
            except RuntimeCaseValidationError as exc:
                raise ValueError(str(exc)) from exc
            cases.append(inflate_runtime_case_for_evaluator(payload))
    log.info(f"Loaded {len(cases)} cases from {path}")
    return cases


def load_predictions(path: Optional[str]) -> Dict[str, Dict]:
    """
    Load predictions from a JSON or JSONL file.

    Expected formats:
        JSON:  {"case_id_1": {"output_type": "patch", "content": "..."}, ...}
        JSONL: {"case_id": "...", "output_type": "patch", "content": "..."}
               {"case_id": "...", "output_type": "patch", "content": "..."}
    """
    if path is None:
        log.warning("No --predictions file given — running in spec-only (dry-run) mode.")
        return {}
    file_path = Path(path)
    if not file_path.exists():
        log.warning(f"Predictions file not found: {path}")
        return {}

    def _load_jsonl_predictions() -> Dict[str, Dict]:
        preds_jsonl: Dict[str, Dict] = {}

        def _on_json_error(line_num: int, _line: str, exc: Exception) -> None:
            log.warning(f"Line {line_num} in {path} is not valid JSON: {exc}, skipping")

        for line_num, pred in iter_jsonl_dicts(
            file_path,
            encoding="utf-8",
            errors="replace",
            on_json_error=_on_json_error,
        ):
            case_id = pred.get("case_id")
            if case_id:
                preds_jsonl[str(case_id)] = pred
            else:
                log.warning(f"Line {line_num} in {path} missing case_id, skipping")
        log.info(f"Loaded predictions for {len(preds_jsonl)} cases from {path}")
        return preds_jsonl

    # Peek two non-empty lines to disambiguate JSONL vs pretty-printed JSON map/object
    line_iter = iter_jsonl_lines(file_path, encoding="utf-8", errors="replace")
    first_pair = next(line_iter, None)
    if not first_pair:
        return {}
    second_pair = next(line_iter, None)
    first_line = first_pair[1]
    second_line = second_pair[1] if second_pair else ""

    def _parse_single_line_object(line: str) -> Optional[Dict[str, Any]]:
        try:
            obj = json.loads(line)
        except Exception:
            return None
        return obj if isinstance(obj, dict) else None

    first_obj = _parse_single_line_object(first_line)
    second_obj = _parse_single_line_object(second_line) if second_pair else None

    # Multi-line files:
    # - if first line parses as a dict, this is JSONL (avoid full-file json.load).
    # - if first line fails but second line parses as a dict, still treat as JSONL
    #   (first line may be malformed; keep streaming fallback).
    if second_pair is not None and (first_obj is not None or second_obj is not None):
        return _load_jsonl_predictions()

    # Single-line object:
    # - {"case_id": ...} => one prediction row, wrap by case_id for compatibility.
    # - {case_id_1: {...}, ...} => already a prediction map.
    if second_pair is None and first_obj is not None:
        if "case_id" in first_obj:
            case_id = first_obj.get("case_id")
            if case_id:
                wrapped = {str(case_id): first_obj}
                log.info(f"Loaded predictions for {len(wrapped)} cases from {path}")
                return wrapped
            return {}
        log.info(f"Loaded predictions for {len(first_obj)} cases from {path}")
        return first_obj

    # Pretty-printed JSON map/object fallback.
    try:
        with file_path.open("r", encoding="utf-8", errors="replace") as fh:
            preds = json.load(fh)
        if isinstance(preds, dict) and "case_id" in preds:
            case_id = preds.get("case_id")
            if case_id:
                wrapped = {str(case_id): preds}
                log.info(f"Loaded predictions for {len(wrapped)} cases from {path}")
                return wrapped
            return {}
        if isinstance(preds, dict):
            log.info(f"Loaded predictions for {len(preds)} cases from {path}")
            return preds
    except Exception:
        pass

    # Final fallback: stream as JSONL.
    preds: Dict[str, Dict] = {}
    def _on_json_error(line_num: int, _line: str, exc: Exception) -> None:
        log.warning(f"Line {line_num} in {path} is not valid JSON: {exc}, skipping")

    for line_num, pred in iter_jsonl_dicts(
        file_path,
        encoding="utf-8",
        errors="replace",
        on_json_error=_on_json_error,
    ):
        case_id = pred.get("case_id")
        if case_id:
            preds[str(case_id)] = pred
        else:
            log.warning(f"Line {line_num} in {path} missing case_id, skipping")
    log.info(f"Loaded predictions for {len(preds)} cases from {path}")
    return preds


# ══════════════════════════════════════════════════════════════════════════════
# WORKSPACE MANAGEMENT
# ══════════════════════════════════════════════════════════════════════════════

def prepare_workspace(case: Dict, base_dir: str) -> Optional[str]:
    """
    Create an isolated, writeable copy of the case's repo.
    Returns the path to the workspace repo root, or None if unavailable.
    The canonical repo is never modified.
    """
    case_id = case["case_id"]
    snap = runtime_repo_snapshot(case)
    root_dir = snap.get("root_dir", "")

    ws_case = os.path.join(base_dir, case_id)
    os.makedirs(ws_case, exist_ok=True)

    if not root_dir or not os.path.isdir(root_dir):
        log.debug(f"[{case_id}] No accessible root_dir: {root_dir!r}")
        return None

    repo_dst = os.path.join(ws_case, "repo")
    try:
        if os.path.exists(repo_dst):
            shutil.rmtree(repo_dst, ignore_errors=True)
        shutil.copytree(root_dir, repo_dst)
        log.debug(f"[{case_id}] Copied repo → {repo_dst}")
        return repo_dst
    except Exception as exc:
        log.warning(f"[{case_id}] Failed to copy repo: {exc}")
        return None


def cleanup_workspace(case_work_dir: str) -> None:
    """Remove an isolated workspace directory."""
    if os.path.isdir(case_work_dir):
        shutil.rmtree(case_work_dir, ignore_errors=True)


# ══════════════════════════════════════════════════════════════════════════════
# PREDICTION NORMALIZATION
# ══════════════════════════════════════════════════════════════════════════════

def normalize_prediction(pred_raw: Optional[Dict], case: Dict) -> Dict:
    """
    Normalise a raw prediction dict into a canonical structure:
        { "output_type": "patch"|"latex_snippet"|None,
          "content":     str,
          "normalized":  bool }
    """
    if pred_raw is None:
        return {"output_type": None, "content": "", "normalized": False}

    out_type = (pred_raw.get("output_type") or "").strip().lower()
    content  = pred_raw.get("content", "") or ""

    # Auto-detect type from content when not specified
    if not out_type:
        stripped = content.strip()
        if (stripped.startswith("---")
                or "@@" in stripped
                or re.search(r"^[-+]{3} ", stripped, re.MULTILINE)):
            out_type = "patch"
        else:
            out_type = "latex_snippet"

    return {"output_type": out_type, "content": content, "normalized": True}


def _is_diff_backed_edit(pred: Dict[str, Any]) -> bool:
    return str(pred.get("output_type", "") or "").strip().lower() in {"patch", "workspace_edit"}


def _looks_like_unified_diff(text: str) -> bool:
    sample = str(text or "").lstrip()
    return sample.startswith("--- ") or sample.startswith("diff --git ")


def _submission_diff(pred: Dict[str, Any]) -> str:
    return str(
        pred.get("normalized_submission_diff")
        or pred.get("workspace_diff")
        or pred.get("submission_diff")
        or pred.get("patch_text")
        or pred.get("content")
        or ""
    )


# ══════════════════════════════════════════════════════════════════════════════
# LATEX OPERATIONS
# ══════════════════════════════════════════════════════════════════════════════

def apply_patch(patch_content: str, workspace: str, case_id: str) -> Tuple[bool, str]:
    """
    Apply a unified-diff patch to *workspace* using `patch -p1`.
    Returns (success, error_message).
    """
    if not patch_content.strip():
        return False, "empty patch"

    patch_file = os.path.abspath(os.path.join(workspace, "_eval_.diff"))
    try:
        with open(patch_file, "w", encoding="utf-8") as fh:
            fh.write(patch_content)

        # Dry-run first
        dry = subprocess.run(
            ["patch", "-p1", "--dry-run", "--ignore-whitespace", "-i", patch_file],
            cwd=workspace, capture_output=True, text=True,
        )
        if dry.returncode != 0:
            # Fallback: try git apply (initialise minimal git repo if needed)
            git_dir = os.path.join(workspace, ".git")
            if not os.path.isdir(git_dir):
                subprocess.run(["git", "init", "-q", workspace],
                               capture_output=True, check=False)
                subprocess.run(
                    ["git", "-C", workspace, "add", "-A"],
                    capture_output=True, check=False,
                )
                subprocess.run(
                    ["git", "-C", workspace, "commit", "-q", "-m", "initial-state",
                     "--allow-empty"],
                    capture_output=True, check=False,
                )
            git_check = subprocess.run(
                ["git", "-C", workspace, "apply", "--check", patch_file],
                capture_output=True, text=True,
            )
            if git_check.returncode == 0:
                git_apply = subprocess.run(
                    ["git", "-C", workspace, "apply", patch_file],
                    capture_output=True, text=True,
                )
                if git_apply.returncode == 0:
                    return True, ""
                return False, git_apply.stderr.strip()
            return False, (dry.stderr or dry.stdout or git_check.stderr).strip()

        # Real apply
        real = subprocess.run(
            ["patch", "-p1", "--ignore-whitespace", "-i", patch_file],
            cwd=workspace, capture_output=True, text=True,
        )
        if real.returncode == 0:
            return True, ""
        return False, real.stderr.strip()

    except FileNotFoundError:
        return False, "patch binary not found"
    except Exception as exc:
        return False, str(exc)
    finally:
        if os.path.exists(patch_file):
            os.remove(patch_file)


def inject_snippet_if_needed(
    snippet: str, case: Dict, workspace: Optional[str]
) -> Optional[str]:
    """
    For G2 cases with latex_snippet predictions:
    inject the snippet at the anchor position in the target file.
    Returns the path of the modified file, or None on failure.
    """
    if workspace is None or not snippet.strip():
        return None

    payload  = case.get("input", {}).get("payload", {})
    target   = payload.get("target_file", "")
    anchor   = _resolve_anchor_from_payload(payload)
    position = payload.get("insertion_position", "after")

    if not target or not anchor:
        return None

    target_path = _workspace_target_path(workspace, target)
    if not target_path:
        return None

    try:
        with open(target_path, encoding="utf-8") as fh:
            text = fh.read()

        anchor_resolved = anchor.replace("\\n", "\n").strip()
        if anchor_resolved not in text:
            return None

        if "before" in position:
            new_text = text.replace(anchor_resolved, snippet + "\n" + anchor_resolved, 1)
        else:
            new_text = text.replace(anchor_resolved, anchor_resolved + "\n" + snippet, 1)

        with open(target_path, "w", encoding="utf-8") as fh:
            fh.write(new_text)
        return target_path
    except Exception as exc:
        log.debug(f"inject_snippet_if_needed failed: {exc}")
        return None


def run_latex_build(
    workspace: str,
    main_tex: str,
    timeout: int = 60,
    build_context: Optional[Dict[str, Any]] = None,
) -> Dict:
    """
    Run the case-selected LaTeX engine once in non-stop mode.  Parse errors and warnings.
    Returns a dict with keys: skipped, success, fatal_errors, warnings,
    warning_count, returncode.
    """
    latex_bin = _latex_binary_for_build_context(build_context)
    if not latex_bin:
        return {"skipped": True, "reason": "no latex binary"}

    tex_path = os.path.join(workspace, main_tex)
    if not os.path.exists(tex_path):
        return {"skipped": True, "reason": f"main tex not found: {main_tex!r}"}

    tex_dir  = os.path.dirname(os.path.abspath(tex_path))
    tex_base = os.path.basename(tex_path)

    try:
        result = subprocess.run(
            [
                latex_bin,
                "-interaction=nonstopmode",
                "-halt-on-error",
                "-output-directory", tex_dir,
                tex_base,
            ],
            cwd=tex_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        log_text = result.stdout + result.stderr
        fatal    = re.findall(r"^!(.*?)$",              log_text, re.MULTILINE)
        warnings = re.findall(r"(?m)^.*[Ww]arning:.*$", log_text)

        return {
            "skipped":       False,
            "returncode":    result.returncode,
            "success":       result.returncode == 0 and not fatal,
            "fatal_errors":  [e.strip() for e in fatal[:10]],
            "warnings":      [w.strip() for w in warnings[:30]],
            "warning_count": len(warnings),
            "log_tail":      log_text[-1500:] if log_text else "",
            "engine":        os.path.basename(latex_bin),
        }
    except subprocess.TimeoutExpired:
        return {"skipped": False, "success": False,
                "fatal_errors": ["TIMEOUT"], "warnings": [], "warning_count": 0}
    except Exception as exc:
        return {"skipped": False, "success": False,
                "fatal_errors": [str(exc)], "warnings": [], "warning_count": 0}


# ══════════════════════════════════════════════════════════════════════════════
# HELPER: normalize insertion_anchor (may be str or structured dict)
# ══════════════════════════════════════════════════════════════════════════════

def _resolve_anchor(anchor_raw: Any) -> str:
    """
    Normalize insertion_anchor to a plain string.
    Handles:
      - str  → used directly (backslash-n sequences resolved)
      - dict → extract "unique_sentence" / "after_text" / "before_text" / "text"
    """
    if isinstance(anchor_raw, str):
        return anchor_raw.replace("\\n", "\n").strip()
    if isinstance(anchor_raw, dict):
        for key in ("unique_sentence", "after_text", "before_text", "text", "anchor"):
            if key in anchor_raw and isinstance(anchor_raw[key], str):
                return anchor_raw[key].replace("\\n", "\n").strip()
    return ""


def _resolve_anchor_from_payload(payload: Dict[str, Any]) -> str:
    if not isinstance(payload, dict):
        return ""
    for anchor_raw in (
        payload.get("insertion_anchor"),
        payload.get("anchor_quote"),
        (payload.get("data") or {}).get("anchor_quote") if isinstance(payload.get("data"), dict) else None,
    ):
        anchor = _resolve_anchor(anchor_raw)
        if anchor:
            return anchor
    return ""


def _case_public_instruction_text(case: Dict[str, Any]) -> str:
    prompt = case.get("prompt")
    if isinstance(prompt, dict):
        return str(prompt.get("public_instruction", "") or "").strip()
    return ""


def _resolve_anchor_from_public_instruction(case: Dict[str, Any]) -> str:
    instruction = _case_public_instruction_text(case)
    if not instruction:
        return ""
    for pattern in (
        r"immediately\s+AFTER\s+the\s+sentence\s+'([^']+)'",
        r'immediately\s+AFTER\s+the\s+sentence\s+"([^"]+)"',
        r"immediately\s+BEFORE\s+the\s+sentence\s+'([^']+)'",
        r'immediately\s+BEFORE\s+the\s+sentence\s+"([^"]+)"',
        r"near\s+the\s+paragraph\s+containing\s+the\s+sentence\s+'([^']+)'",
        r'near\s+the\s+paragraph\s+containing\s+the\s+sentence\s+"([^"]+)"',
    ):
        match = re.search(pattern, instruction, flags=re.IGNORECASE)
        if match:
            return str(match.group(1) or "").replace("\\n", "\n").strip()
    return ""


def _resolve_anchor_direction_from_public_instruction(case: Dict[str, Any]) -> str:
    instruction = _case_public_instruction_text(case)
    if re.search(r"immediately\s+BEFORE\s+the\s+sentence", instruction, flags=re.IGNORECASE):
        return "before"
    return "after"


def _resolve_anchor_direction(anchor_raw: Any, payload: Dict[str, Any]) -> str:
    """Return normalized insertion direction for an anchor contract."""
    for value in (
        payload.get("insertion_anchor_direction"),
        anchor_raw.get("direction") if isinstance(anchor_raw, dict) else None,
        anchor_raw.get("placement") if isinstance(anchor_raw, dict) else None,
    ):
        text = str(value or "").strip().lower()
        if text in {"after", "before"}:
            return text
        if text in {"insert_after", "after_text"}:
            return "after"
        if text in {"insert_before", "before_text"}:
            return "before"
    return "after"


def _find_anchor_span(text: str, anchor: str) -> Tuple[int, int]:
    """Find an anchor in LaTeX source, tolerating line wrapping whitespace."""
    if not anchor:
        return (-1, -1)
    exact_index = text.find(anchor)
    if exact_index >= 0:
        return (exact_index, exact_index + len(anchor))

    parts = [re.escape(part) for part in re.split(r"\s+", anchor.strip()) if part]
    if not parts:
        return (-1, -1)
    match = re.search(r"\s+".join(parts), text, flags=re.MULTILINE)
    if not match:
        return (-1, -1)
    return (match.start(), match.end())


def _artifact_begin_pattern(artifact_type: str) -> str:
    families: Dict[str, List[str]] = {
        "table": ["table", "table*", "sidewaystable", "longtable", "tabular", "tabular*", "tabularx"],
        "figure": ["figure", "figure*", "subfigure"],
        "equation": ["equation", "equation*", "align", "align*", "gather", "gather*", "multline", "multline*"],
        "equation_text_hybrid": ["equation", "equation*", "align", "align*", "aligned", "gather", "gather*", "multline", "multline*"],
        "algorithm": ["algorithm", "algorithm*", "algorithmic", "algpseudocode", "algorithm2e"],
    }
    envs = families.get(str(artifact_type or "").strip(), [str(artifact_type or "").strip()] if artifact_type else [])
    escaped = [re.escape(env) for env in envs if env]
    if not escaped:
        escaped = [r"[A-Za-z*]+"]
    return r"\\begin\{(?:" + "|".join(escaped) + r")\}"


def _latex_environment_family_present(content: str, artifact_type: str) -> bool:
    return bool(re.search(_artifact_begin_pattern(artifact_type), content or ""))


def _text_artifact_types() -> Set[str]:
    return {"paragraph", "text", "prose", "synthesis_paragraph", "reader_facing_synthesis"}


def _text_artifact_present_near_anchor(window: str, case: Dict) -> bool:
    payload = case.get("input", {}).get("payload", {})
    required_fields = payload.get("required_public_fields")
    if isinstance(required_fields, str):
        required_values = [required_fields]
    elif isinstance(required_fields, list):
        required_values = [str(value or "").strip() for value in required_fields if str(value or "").strip()]
    else:
        required_values = []
    if required_values:
        return any(_fragment_present(window, value) for value in required_values)
    return bool(re.search(r"[A-Za-z0-9][^\n]{40,}", window or ""))


# ══════════════════════════════════════════════════════════════════════════════
# HELPER: extract the effective content to check
# ══════════════════════════════════════════════════════════════════════════════

def _effective_content(pred: Dict, workspace: Optional[str], case: Dict) -> str:
    """
    For patch predictions: return the content of the modified target file.
    For snippet predictions: return the snippet text itself.
    Falls back to the raw prediction content.
    """
    if pred.get("output_type") == "latex_snippet":
        return pred.get("content", "")
    workspace_edit_result = pred.get("_workspace_edit_result") or pred.get("_patch_apply_result") or {}
    workspace_edit_details = workspace_edit_result.get("details") if isinstance(workspace_edit_result, dict) else {}
    if (
        pred.get("output_type") == "workspace_edit"
        and isinstance(workspace_edit_details, dict)
        and workspace_edit_details.get("replay_passed") is False
    ):
        return _submission_diff(pred)

    # patch: try to read the target file from workspace
    if workspace:
        tf = case.get("input", {}).get("payload", {}).get("target_file", "")
        if tf:
            tp = _workspace_target_path(workspace, tf)
            if tp:
                try:
                    with open(tp, encoding="utf-8", errors="replace") as fh:
                        return fh.read()
                except Exception:
                    pass
    return pred.get("content", "")


def _target_file_candidates(case: Dict) -> List[str]:
    payload_target = case.get("input", {}).get("payload", {}).get("target_file")
    targets = list(case.get("target_files") or [])
    if payload_target:
        targets.insert(0, payload_target)
    deduped: List[str] = []
    for target in targets:
        if target and target not in deduped:
            deduped.append(target)
    return deduped


def _artifact_fragment_from_patch(patch: str, case: Dict) -> str:
    target_candidates = _target_file_candidates(case)
    if not target_candidates:
        return ""

    added_lines: List[str] = []
    for path, stats in _diff_file_entries(patch, ignore_generated=True).items():
        if _path_matches(path, target_candidates):
            added_lines.extend(stats.get("added_content_lines", []))
    return "\n".join(added_lines).strip()


# ══════════════════════════════════════════════════════════════════════════════
# CHECKERS (15 + 1 meta)
# ══════════════════════════════════════════════════════════════════════════════

# 1 ─────────────────────────────────────────────────────────────────────────
def workspace_edit_checker(pred: Dict, workspace: Optional[str], case_id: str) -> Dict:
    """Check whether the edit is available as a verified diff-backed change."""
    if pred.get("output_type") == "workspace_edit":
        diff_text = _submission_diff(pred)
        return {
            "passed": bool(diff_text.strip()),
            "details": {"reason": "workspace edit diff observed"} if diff_text.strip() else {"error": "workspace edit produced no diff"},
        }
    if pred.get("output_type") != "patch":
        return {"skipped": True, "reason": "not a diff-backed edit prediction"}
    if workspace is None:
        return {"passed": False, "details": {"error": "no workspace"}}

    ok, err = apply_patch(_submission_diff(pred), workspace, case_id)
    return {
        "passed":  ok,
        "details": {"error": err} if not ok else {},
    }


# 2 ─────────────────────────────────────────────────────────────────────────
def latex_compile_checker(
    workspace: Optional[str],
    main_tex: str,
    build_context: Optional[Dict[str, Any]] = None,
) -> Dict:
    """Run LaTeX on the (already patched) workspace."""
    if workspace is None or not _latex_binary_for_build_context(build_context):
        return {"skipped": True, "reason": "no workspace or latex unavailable"}
    return run_latex_build(workspace, main_tex, timeout=50, build_context=build_context)


# 3 ─────────────────────────────────────────────────────────────────────────
def target_file_checker(pred: Dict, case: Dict, workspace: Optional[str]) -> Dict:
    """Verify that the submitted workspace diff touches the expected target file."""
    expected = case.get("input", {}).get("payload", {}).get("target_file", "")
    if not expected:
        return {"skipped": True, "reason": "no target_file in spec"}

    if not _is_diff_backed_edit(pred):
        return {"skipped": True, "reason": "target file check only applies to diff-backed edits"}

    touched_unique = sorted(_modified_paths_from_patch(_submission_diff(pred), ignore_generated=True))

    hit = any(_path_matches(f, [expected]) for f in touched_unique)
    result: Dict[str, Any] = {
        "passed":          hit,
        "expected_target": expected,
        "modified_files":  touched_unique,
    }
    if not hit:
        result["details"] = {"error": f"Expected {expected!r}; patch touches {touched_unique}"}
    return result


# 4 ─────────────────────────────────────────────────────────────────────────
def forbidden_file_edit_checker(pred: Dict, case: Dict) -> Dict:
    """Check that the submitted workspace diff does not modify files outside target."""
    if not _is_diff_backed_edit(pred):
        return {"skipped": True, "reason": "only applies to diff-backed edit predictions"}

    expected = case.get("input", {}).get("payload", {}).get("target_file", "")
    touched = _modified_paths_from_patch(_submission_diff(pred), ignore_generated=True)

    forbidden = []
    for f in touched:
        if expected and not _path_matches(f, [expected]):
            forbidden.append(f)

    return {
        "passed":          len(forbidden) == 0,
        "forbidden_files": forbidden,
        "details": {"error": f"Modified extra files: {forbidden}"} if forbidden else {},
    }


# 5 ─────────────────────────────────────────────────────────────────────────
def _paired_insertion_anchor_checker(
    check_text: str, case: Dict, before_anchor: str, after_anchor: str,
) -> Dict:
    """Check the explicit bounded slot, including preservation of both anchors."""
    before_index, before_end = _find_anchor_span(check_text, before_anchor)
    after_index = -1
    if before_index >= 0:
        relative_after, _ = _find_anchor_span(check_text[before_end:], after_anchor)
        if relative_after >= 0:
            after_index = before_end + relative_after
    ordered = before_index >= 0 and after_index >= before_end
    slot = check_text[before_end:after_index] if ordered else ""
    # Preserve offsets while excluding commented-out environments.
    slot = re.sub(r"(?m)(?<!\\)%[^\n]*", lambda match: " " * len(match.group(0)), slot)
    artifact_type = str(case.get("input", {}).get("payload", {}).get("artifact_type") or "").strip()
    artifact_present = False
    artifact_index = None
    if artifact_type in _text_artifact_types():
        artifact_present = _text_artifact_present_near_anchor(slot, case)
        if artifact_present:
            artifact_index = before_end
    else:
        opening = re.search(_artifact_begin_pattern(artifact_type), slot)
        if opening:
            environment = re.search(r"\\begin\{([^}]+)\}", opening.group(0)).group(1)
            closing = re.search(r"\\end\{" + re.escape(environment) + r"\}", slot[opening.end():])
            artifact_present = closing is not None
            if artifact_present:
                artifact_index = before_end + opening.start()
    result = {
        "passed": ordered and artifact_present,
        "anchor_still_present": before_index >= 0,
        "after_anchor_present": after_index >= 0,
        "anchor_order_valid": ordered,
        "artifact_near_anchor": artifact_present,
        "details": {
            "contract": "between_before_and_after_anchors",
            "anchor_index": before_index,
            "after_anchor_index": after_index,
            "artifact_index": artifact_index,
            "window_chars": len(slot),
        },
    }
    if not ordered:
        result["details"]["error"] = "required before/after anchors are missing or out of order"
    elif not artifact_present:
        result["details"]["error"] = "complete editable artifact not found between required anchors"
    return result


def insertion_anchor_checker(
    content: str, case: Dict, workspace: Optional[str]
) -> Dict:
    """Verify the anchor text is still present and the insertion is nearby."""
    payload  = case.get("input", {}).get("payload", {})
    data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
    before_anchor = str(data.get("before_anchor") or "").strip()
    after_anchor = str(data.get("after_anchor") or "").strip()
    if before_anchor and after_anchor:
        check_text = content
        if workspace:
            target_path = _workspace_target_path(workspace, str(payload.get("target_file") or ""))
            if target_path and Path(target_path).is_file():
                check_text = Path(target_path).read_text(encoding="utf-8", errors="replace")
        return _paired_insertion_anchor_checker(check_text, case, before_anchor, after_anchor)
    anchor_raw = payload.get("insertion_anchor") or ""
    anchor   = _resolve_anchor_from_payload(payload) or _resolve_anchor_from_public_instruction(case)
    direction = (
        _resolve_anchor_direction(anchor_raw, payload)
        if anchor_raw or payload.get("insertion_anchor_direction")
        else _resolve_anchor_direction_from_public_instruction(case)
    )

    if not anchor:
        return {"skipped": True, "reason": "no insertion_anchor in spec"}

    # Prefer reading the modified file from workspace
    check_text = content
    if workspace and not _looks_like_unified_diff(check_text):
        tf = payload.get("target_file") or ""
        if tf:
            tp = _workspace_target_path(workspace, tf)
            if tp:
                try:
                    with open(tp, encoding="utf-8", errors="replace") as fh:
                        check_text = fh.read()
                except Exception:
                    pass

    anchor_index, anchor_end = _find_anchor_span(check_text, anchor)
    anchor_present = anchor_index >= 0
    artifact_type = str(payload.get("artifact_type") or "").strip()
    pattern = _artifact_begin_pattern(artifact_type)
    artifact_index: Optional[int] = None
    search_window = ""
    if anchor_present:
        if direction == "before":
            search_window = check_text[max(0, anchor_index - 2000):anchor_index]
            if artifact_type in _text_artifact_types():
                if _text_artifact_present_near_anchor(search_window, case):
                    artifact_index = max(0, anchor_index - 2000)
            else:
                matches = list(re.finditer(pattern, search_window))
                if matches:
                    artifact_index = max(0, anchor_index - 2000) + matches[-1].start()
        else:
            start = anchor_end
            search_window = check_text[start:start + 2000]
            if artifact_type in _text_artifact_types():
                if _text_artifact_present_near_anchor(search_window, case):
                    artifact_index = start
            else:
                match = re.search(pattern, search_window)
                if match:
                    artifact_index = start + match.start()
    artifact_near_anchor = artifact_index is not None
    result: Dict[str, Any] = {
        "passed":               anchor_present and artifact_near_anchor,
        "anchor_still_present": anchor_present,
        "artifact_near_anchor": artifact_near_anchor,
        "details": {
            "direction": direction,
            "anchor_index": anchor_index,
            "artifact_index": artifact_index,
            "window_chars": len(search_window),
        },
    }
    if not anchor_present:
        result["details"]["error"] = "anchor text not found in modified file"
    elif not artifact_near_anchor:
        result["details"]["error"] = f"{artifact_type or 'artifact'} environment not found {direction} anchor within 2000 chars"
    return result


# 6 ─────────────────────────────────────────────────────────────────────────
def environment_presence_checker(content: str, case: Dict) -> Dict:
    """Check that the required LaTeX environment is present in the output."""
    payload       = case.get("input", {}).get("payload", {})
    artifact_type = payload.get("artifact_type", "")

    if artifact_type in _BIBTEX_ARTIFACT_TYPES:
        data = payload.get("data") or {}
        key = data.get("key")
        entry_type = data.get("type")
        header_present = False
        if key and entry_type:
            header_present = _fragment_present(content, f"{entry_type}{{{key}")
        elif key:
            header_present = bool(re.search(rf"@[A-Za-z]+\{{{re.escape(key)}\b", content))
        else:
            header_present = bool(re.search(r"@[A-Za-z]+\{", content))
        result: Dict[str, Any] = {
            "passed": header_present,
            "artifact_type": artifact_type,
            "expected_header": f"{entry_type}{{{key}" if key and entry_type else key,
        }
        if not header_present:
            result["details"] = {"error": "No BibTeX entry header found in generated content"}
        return result

    if artifact_type in _text_artifact_types():
        text_present = bool(str(content or "").strip())
        return {
            "passed": text_present,
            "artifact_type": artifact_type,
            "expected_envs": [],
            "found_envs": [],
            "text_artifact": True,
            "details": {} if text_present else {"error": "No generated text found"},
        }

    _ENV_FAMILIES: Dict[str, List[str]] = {
        "table":     ["table", "table*", "sidewaystable", "tabular", "tabular*", "tabularx", "longtable"],
        "figure":    ["figure", "figure*", "subfigure"],
        "equation":  ["equation", "equation*", "align",   "align*",
                      "gather",   "gather*",   "multline", "multline*"],
        "equation_text_hybrid": ["equation", "equation*", "align", "align*", "aligned",
                                 "gather", "gather*", "multline", "multline*"],
        "align":     ["align", "align*", "aligned"],
        "algorithm": ["algorithm", "algorithm*", "algorithmic", "algpseudocode",
                      "algorithm2e"],
    }
    expected_envs = _ENV_FAMILIES.get(artifact_type, [artifact_type] if artifact_type else [])

    found = [
        env for env in expected_envs
        if re.search(r"\\begin\{" + re.escape(env) + r"\*?\}", content)
    ]

    passed = bool(found)
    result: Dict[str, Any] = {
        "passed":         passed,
        "artifact_type":  artifact_type,
        "expected_envs":  expected_envs,
        "found_envs":     found,
    }
    if not passed and artifact_type:
        result["details"] = {"error": f"No \\begin{{{artifact_type}}} variant found"}
    return result


# 7 ─────────────────────────────────────────────────────────────────────────
def caption_checker(content: str, case: Dict) -> Dict:
    """Check caption presence and required prefix text."""
    payload       = case.get("input", {}).get("payload", {})
    artifact_type = payload.get("artifact_type", "")

    if artifact_type not in ("figure", "table"):
        return {"skipped": True, "reason": f"artifact_type={artifact_type!r} needs no caption"}

    has_caption = bool(re.search(r"\\caption\s*\{", content))
    result: Dict[str, Any] = {"passed": has_caption, "has_caption": has_caption}

    if not has_caption:
        result["details"] = {"error": "no \\caption{} found"}
        return result

    # Check required caption content from success_conditions
    for cond in case.get("success_conditions", []):
        if "caption" not in cond.lower() and "present" not in cond.lower():
            continue
        # e.g. "\\textbf{Frequency response present in caption"
        for pat in [
            r"(.+?)\s+present\s+in\s+caption",
            r"(.+?)\s+in\s+caption",
        ]:
            m = re.match(pat, cond, re.IGNORECASE)
            if m:
                required = m.group(1).strip()
                if required and required not in content:
                    result["passed"] = False
                    result.setdefault("details", {})["missing"] = required
                break
    return result


# 8 ─────────────────────────────────────────────────────────────────────────
def label_presence_checker(content: str, case: Dict) -> Dict:
    """Check that required \\label{...} values exist in the output."""
    found_labels: List[str] = re.findall(r"\\label\{([^}]+)\}", content)

    # Gather expected labels from success_conditions and constraints
    expected: List[str] = []
    for cond in case.get("success_conditions", []):
        expected.extend(re.findall(r"\\label\{([^}]+)\}", cond))

    payload = case.get("input", {}).get("payload", {})
    constr  = payload.get("constraints") or {}
    if isinstance(constr, dict):
        lv = constr.get("label") or constr.get("labels")
        if isinstance(lv, str):
            expected.append(lv)
        elif isinstance(lv, list):
            expected.extend(lv)

    expected = [lb for lb in expected if _label_is_publicly_required(case, lb)]
    expected = list(dict.fromkeys(expected))  # deduplicate, preserve order

    if not expected:
        artifact = payload.get("artifact_type", "")
        if artifact in ("table", "figure"):
            passed = bool(found_labels)
            return {
                "passed": passed,
                "found_labels": found_labels,
                "note": "no specific label required; checking presence",
            }
        return {"skipped": True, "reason": "no expected labels in spec"}

    missing = [lb for lb in expected if lb not in found_labels]
    result: Dict[str, Any] = {
        "passed":          len(missing) == 0,
        "expected_labels": expected,
        "found_labels":    found_labels,
        "missing_labels":  missing,
    }
    if missing:
        result["details"] = {"error": f"Missing labels: {missing}"}
    return result


# 9 ─────────────────────────────────────────────────────────────────────────
def label_conflict_checker(
    content: str, case: Dict, workspace: Optional[str]
) -> Dict:
    """
    After the patch/injection: scan the full workspace for duplicate \\label{}.
    Any label appearing >1 time across all .tex files is a conflict.
    """
    new_labels: Set[str] = set(re.findall(r"\\label\{([^}]+)\}", content))

    if not new_labels:
        return {"skipped": True, "reason": "no labels in output"}

    if workspace is None:
        return {"skipped": True, "reason": "no workspace for conflict check"}

    all_labels: List[str] = []
    for root, _, files in os.walk(workspace):
        for fname in files:
            if not fname.endswith(".tex"):
                continue
            try:
                with open(os.path.join(root, fname),
                          encoding="utf-8", errors="replace") as fh:
                    all_labels.extend(re.findall(r"\\label\{([^}]+)\}", fh.read()))
            except Exception:
                pass

    counts    = Counter(all_labels)
    conflicts = [lb for lb, n in counts.items() if n > 1 and lb in new_labels]

    result: Dict[str, Any] = {
        "passed":     len(conflicts) == 0,
        "new_labels": sorted(new_labels),
        "conflicts":  conflicts,
    }
    if conflicts:
        result["details"] = {"error": f"Duplicate labels in workspace: {conflicts}"}
    return result


# 10 ────────────────────────────────────────────────────────────────────────
def _normalize_match_text(text: str) -> str:
    text = text.replace("\\_", "_")
    text = text.replace("{\\AA}", "\\AA")
    text = text.replace("\\AA{}", "\\AA")
    text = text.replace(" ", "")
    text = text.replace(r"\\simeq", r"\simeq")
    text = text.replace(r"\\gtrsim", r"\gtrsim")
    text = text.replace(r"\\lesssim", r"\lesssim")
    text = text.replace(r"\\Delta", r"\Delta")
    text = text.replace(r"\\pm", r"\pm")
    text = text.replace("−", "-")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _extract_caption_from_success_conditions(case: Dict) -> Optional[str]:
    for cond in case.get("success_conditions", []):
        match = re.search(r"\\caption\{([^}]+)\}", cond)
        if match:
            return match.group(1)
    return None


def _string_variants(value: str) -> Set[str]:
    variants = {value}
    variants.add(value.replace("_", r"\_"))
    variants.add(value.replace(r"\_", "_"))
    variants.add(value.replace(" ", ""))
    variants.add(value.replace(r"\\", "\\"))
    variants.add(value.replace("\\AA{}", "\\AA").replace("{\\AA}", "\\AA"))
    variants.add(value.replace(r"\\simeq", r"\simeq"))
    variants.add(value.replace(r"\\gtrsim", r"\gtrsim"))
    variants.add(value.replace(r"\\lesssim", r"\lesssim"))
    variants.add(value.replace(r"\\Delta", r"\Delta"))
    variants.add(value.replace(r"\\pm", r"\pm"))
    if value.startswith("{") and value.endswith("}"):
        inner = value[1:-1]
        variants.add(inner)
        variants.add("{{" + inner + "}}")
    return {variant for variant in variants if variant}


def _numeric_variants(value: Any) -> Set[str]:
    if value is None:
        return {"---"}
    if isinstance(value, int):
        return {str(value)}
    if isinstance(value, float):
        variants = {
            str(value),
            f"{value:.1f}",
            f"{value:.2f}",
            f"{value:+.2f}",
        }
        if float(value).is_integer():
            variants.add(str(int(value)))
        return {variant.rstrip("0").rstrip(".") if "." in variant and not variant.endswith(".00") else variant for variant in variants}
    return _string_variants(str(value))


def _fragment_present(content: str, expected: Any) -> bool:
    candidates: Set[str] = set()
    if isinstance(expected, (int, float)) or expected is None:
        candidates |= _numeric_variants(expected)
    else:
        candidates |= _string_variants(str(expected))

    normalized_content = _normalize_match_text(content)
    for candidate in candidates:
        if candidate in content:
            return True
        if _normalize_match_text(candidate) in normalized_content:
            return True
    return False


def _public_instruction_text(case: Dict[str, Any]) -> str:
    """Return only solver-visible runtime_case/v1 instruction text."""
    prompt = case.get("prompt")
    if isinstance(prompt, dict):
        return str(prompt.get("public_instruction", "") or "").strip()
    return ""


def _label_is_publicly_required(case: Dict[str, Any], label: str) -> bool:
    text = _public_instruction_text(case)
    if not text:
        return False
    if label in text:
        return True
    explicit = f"\\label{{{label}}}"
    return explicit in text


def _is_label_token(token: str) -> bool:
    return bool(re.search(r"\\label\{[^}]+\}", str(token or "")))


def _is_public_label_token(case: Dict[str, Any], token: str) -> bool:
    label_match = re.search(r"\\label\{([^}]+)\}", str(token or ""))
    if not label_match:
        return False
    return _label_is_publicly_required(case, label_match.group(1).strip())


_LOCALIZATION_CJK_IMPLEMENTATION_PATTERNS = (
    re.compile(r"\\usepackage(?:\[[^\]]*\])?\{(?:xeCJK|fontspec|ctex|CJKutf8)\}"),
    re.compile(r"\\begin\{CJK\}"),
    re.compile(r"\\end\{CJK\}"),
)
_CJK_TEXT_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")

_HIDDEN_CG_IMPLEMENTATION_COMMAND_PATTERNS = (
    re.compile(r"\\usepackage(?:\[[^\]]*\])?\{[^}]+\}"),
    re.compile(r"\\usetikzlibrary\{[^}]+\}"),
    re.compile(
        r"\\begin\{(?:align\*?|equation\*?|gather\*?|multline\*?|split|aligned|cases|"
        r"table\*?|sidewaystable|longtable|tabular\*?|tabularx|array|"
        r"figure\*?|algorithm\*?|algorithmic|tikzpicture)\}"
    ),
    re.compile(
        r"\\(?:toprule|midrule|bottomrule|cmidrule|hline|cline|node|draw|path|"
        r"resizebox|scalebox|makecell|multirow|multicolumn|centering)\b"
    ),
)


def _is_hidden_cg_implementation_command_token(value: Any) -> bool:
    text = str(value or "")
    if "\\includegraphics" in text:
        return False
    return any(pattern.search(text) for pattern in _HIDDEN_CG_IMPLEMENTATION_COMMAND_PATTERNS)


def _is_localization_case(case: Dict[str, Any]) -> bool:
    generation_targets = set()
    payload = case.get("input", {}).get("payload", {}) if isinstance(case.get("input"), dict) else {}
    family_payload = case.get("family_payload") if isinstance(case.get("family_payload"), dict) else {}
    family_payload_payload = family_payload.get("payload") if isinstance(family_payload.get("payload"), dict) else {}
    for source in (
        case.get("generation_targets"),
        family_payload.get("generation_targets"),
        payload.get("generation_targets") if isinstance(payload, dict) else None,
        family_payload_payload.get("generation_targets") if isinstance(family_payload_payload, dict) else None,
    ):
        if isinstance(source, list):
            generation_targets.update(str(item or "") for item in source)
    return "localization" in generation_targets


def _is_localization_cjk_implementation_token(case: Dict[str, Any], value: Any) -> bool:
    if not _is_localization_case(case):
        return False
    text = str(value or "")
    return any(pattern.search(text) for pattern in _LOCALIZATION_CJK_IMPLEMENTATION_PATTERNS)


def _contains_cjk_text(value: Any) -> bool:
    return bool(_CJK_TEXT_RE.search(str(value or "")))


def _build_required_field_fragments(case: Dict) -> List[Dict[str, str]]:
    payload = case.get("input", {}).get("payload", {})
    artifact_type = payload.get("artifact_type", "")
    data = payload.get("data") or {}
    constraints = payload.get("constraints") or {}
    fragments: List[Dict[str, str]] = []

    public_contract = case.get("public_contract") if isinstance(case.get("public_contract"), dict) else {}
    for source in (
        payload.get("required_public_fields"),
        data.get("required_public_fields"),
        public_contract.get("required_fields") if isinstance(public_contract, dict) else None,
        case.get("required_public_fields"),
    ):
        if isinstance(source, str):
            values = [source]
        elif isinstance(source, list):
            values = source
        else:
            values = []
        for idx, value in enumerate(values):
            text = str(value or "").strip()
            if _is_localization_cjk_implementation_token(case, text):
                continue
            if _is_hidden_cg_implementation_command_token(text):
                continue
            if text:
                fragments.append({"label": f"public_required_field_{idx}", "value": text})

    caption = _extract_caption_from_success_conditions(case)
    if caption:
        fragments.append({"label": "caption", "value": caption})

    label = data.get("label") or constraints.get("label")
    if label and _label_is_publicly_required(case, str(label)):
        fragments.append({"label": "label", "value": label})

    if artifact_type == "table":
        for row in data.get("rows", []):
            if isinstance(row, dict):
                stat = row.get("Statistic")
                if stat:
                    fragments.append({"label": "row_label", "value": stat})
                for key in ("Weeks", "Share", "MeanReturn"):
                    if key in row:
                        fragments.append({"label": key.lower(), "value": row.get(key)})
            elif isinstance(row, (list, tuple)):
                for idx, value in enumerate(row):
                    fragments.append({"label": f"row_cell_{idx}", "value": value})
            else:
                fragments.append({"label": "row_value", "value": row})

    elif artifact_type == "equation":
        eq = data.get("equation_content")
        if eq:
            for token in re.split(r"\s+", eq):
                if token:
                    fragments.append({"label": "equation_token", "value": token})
        post_explanation = data.get("post_explanation")
        if post_explanation:
            fragments.append({"label": "post_explanation", "value": post_explanation})

    elif artifact_type in _BIBTEX_ARTIFACT_TYPES:
        bib_key = data.get("key")
        bib_type = data.get("type")
        if bib_type and bib_key:
            fragments.append({"label": "bib_entry_header", "value": f"{bib_type}{{{bib_key}"})
        for field_name, field_value in (data.get("fields") or {}).items():
            fragments.append({"label": f"bib_{field_name}", "value": field_value})

    deduped: List[Dict[str, str]] = []
    seen: Set[Tuple[str, str]] = set()
    for fragment in fragments:
        key = (str(fragment.get("label", "")), str(fragment.get("value", "")))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(fragment)
    return deduped


def required_fields_checker(content: str, case: Dict) -> Dict:
    """
    Rule-based check for payload-defined content fields.

    This is the main source for the CG `required_fields_present` subscore.
    """
    fragments = _build_required_field_fragments(case)
    if not fragments:
        # No public required-field fragments means this checker is not applicable
        # for the case; treat as neutral pass so rules coverage is not penalized.
        return {
            "skipped": True,
            "not_applicable": True,
            "passed": True,
            "pass_rate": 1.0,
            "reason": "no required fields in payload",
        }

    matched: List[Dict[str, str]] = []
    missing: List[Dict[str, str]] = []
    for fragment in fragments:
        if _fragment_present(content, fragment["value"]):
            matched.append(fragment)
        else:
            missing.append(fragment)

    pass_rate = len(matched) / max(len(fragments), 1)
    return {
        "passed": len(missing) == 0,
        "total": len(fragments),
        "matched": len(matched),
        "missing": missing,
        "pass_rate": round(pass_rate, 4),
    }


# 11 ────────────────────────────────────────────────────────────────────────
def numeric_precision_checker(content: str, case: Dict) -> Dict:
    """Check that specific numeric values from success_conditions appear in output."""
    checks: List[Dict] = []

    for cond in case.get("success_conditions", []):
        # Match patterns like: "0.978 present", "$-1850 \\pm 210$ present"
        m = re.match(
            r"([\$0-9\.\-\+\\%,{}()~\s]+"
            r"(?:pm|\\pm|±)?"
            r"[\$0-9\.\-\+\\%,{}()~\s]*)"
            r"\s+present",
            cond,
        )
        if m:
            num_str = m.group(1).strip()
            # Only if the string is predominantly numeric
            digits = re.sub(r"[^0-9]", "", num_str)
            if len(digits) >= 2:
                found = num_str in content
                checks.append({"required": num_str, "found": found})

    if not checks:
        return {"skipped": True}

    failed = [c for c in checks if not c["found"]]
    return {
        "passed": len(failed) == 0,
        "checks": checks,
        "failed": failed,
    }


# 12 ────────────────────────────────────────────────────────────────────────
def structure_checker(content: str, case: Dict) -> Dict:
    """
    Check balanced \\begin/\\end pairs and basic table column alignment.
    """
    result: Dict[str, Any] = {"passed": True, "details": {}}

    # Balanced environments
    begins = Counter(re.findall(r"\\begin\{([^}]+)\}", content))
    ends   = Counter(re.findall(r"\\end\{([^}]+)\}", content))
    unmatched = []
    for env in set(begins) | set(ends):
        if begins[env] != ends[env]:
            unmatched.append(
                f"\\begin{{{env}}}×{begins[env]} vs \\end{{{env}}}×{ends[env]}"
            )
    if unmatched:
        result["passed"] = False
        result["unmatched_envs"] = unmatched
        result["details"]["error"] = f"Unmatched environments: {unmatched}"

    # Basic table column count (soft check — do not fail hard)
    payload = case.get("input", {}).get("payload", {})
    if payload.get("artifact_type") == "table":
        data = payload.get("data") or {}
        if "columns" in data:
            expected_cols = len(data["columns"])
            tabular_lines = re.findall(
                r"\\begin\{tabular[^}]*\}\{([^}]+)\}", content
            )
            for spec in tabular_lines:
                actual = len(re.sub(r"[^lcr|p@mbt]", "", spec))
                result.setdefault("column_spec_check", {}).update(
                    {"expected": expected_cols, "declared": actual,
                     "match": actual == expected_cols}
                )

    return result


# 13 ────────────────────────────────────────────────────────────────────────
def style_constraint_checker(content: str, case: Dict) -> Dict:
    """
    Check explicit style constraints from the case spec:
      - booktabs vs hline requirement
      - required macros / tokens (must_use, must_use_macros)
      - NO <token> from success_conditions
    """
    result: Dict[str, Any] = {"passed": True, "violations": []}

    payload = case.get("input", {}).get("payload", {})
    constr  = payload.get("constraints") or {}

    if isinstance(constr, dict):
        style = (constr.get("style") or "").lower()

        # Plain hline expected
        if "hline" in style and "no booktabs" in style:
            if "\\toprule" in content:
                result["violations"].append(
                    "used \\toprule when \\hline was required (no booktabs)"
                )

        # Required macros
        for key in ("must_use", "must_use_macros"):
            for macro in (constr.get(key) or []):
                if _is_localization_cjk_implementation_token(case, macro):
                    continue
                if _is_hidden_cg_implementation_command_token(macro):
                    continue
                if _is_label_token(str(macro)) and not _is_public_label_token(case, str(macro)):
                    continue
                if macro and macro not in content:
                    result["violations"].append(f"missing required token: {macro!r}")

        for token in (constr.get("forbidden_tokens") or []):
            if _is_localization_cjk_implementation_token(case, token):
                continue
            if token and token in content:
                result["violations"].append(f"found forbidden token: {token!r}")

        columns = constr.get("columns")
        environment = constr.get("environment")
        if columns and environment:
            begin_expected = f"\\begin{{{environment}}}{{{columns}}}"
            if not _fragment_present(content, begin_expected):
                result["violations"].append(
                    f"expected \\begin{{{environment}}}{{{columns}}} in generated content"
                )

    # NO <token> from success_conditions
    for cond in case.get("success_conditions", []):
        if _is_localization_cjk_implementation_token(case, cond):
            continue
        if _is_hidden_cg_implementation_command_token(cond):
            continue
        if cond.strip().upper().startswith("NO "):
            forbidden = cond.strip()[3:].strip()
            if forbidden and forbidden in content:
                result["violations"].append(f"found forbidden token: {forbidden!r}")

    result["passed"] = len(result["violations"]) == 0
    if not result["passed"]:
        result["details"] = {"error": "; ".join(result["violations"][:5])}
    return result


# 14 ────────────────────────────────────────────────────────────────────────
def diff_size_checker(pred: Dict, case: Dict) -> Dict:
    """Quantify change size for Precision Penalty computation."""
    if pred.get("output_type") == "latex_snippet":
        lines = len((pred.get("content") or "").splitlines())
        passed = lines < 600
        result: Dict[str, Any] = {"output_lines": lines, "passed": passed}
        if not passed:
            result["details"] = {"warning": f"Very large snippet: {lines} lines"}
        return result

    # patch
    patch = pred.get("content") or ""
    added    = len(re.findall(r"^\+[^+]", patch, re.MULTILINE))
    removed  = len(re.findall(r"^-[^-]", patch, re.MULTILINE))
    files    = len(re.findall(r"^\+\+\+ ", patch, re.MULTILINE))

    result = {
        "passed":         files <= 3 and (added + removed) <= 300,
        "lines_added":    added,
        "lines_removed":  removed,
        "files_changed":  files,
    }
    if not result["passed"]:
        result["details"] = {
            "warning": f"+{added}/-{removed} lines across {files} file(s)"
        }
    return result


# 15 ────────────────────────────────────────────────────────────────────────
def warning_regression_checker(
    before: Optional[Dict], after: Optional[Dict]
) -> Dict:
    """Compare LaTeX warning sets before and after the patch."""
    if not before or not after:
        return {"skipped": True, "reason": "initial or post-patch compile not available"}
    if before.get("skipped") or after.get("skipped"):
        return {"skipped": True, "reason": "one or both compile results were skipped"}

    before_w = set(before.get("warnings") or [])
    after_w  = set(after.get("warnings") or [])
    new_w    = sorted(after_w - before_w)

    return {
        "passed":        len(new_w) == 0,
        "before_count":  len(before_w),
        "after_count":   len(after_w),
        "new_warnings":  new_w,
        "details": {"error": f"{len(new_w)} new warning(s) introduced"} if new_w else {},
    }


# 16 ────────────────────────────────────────────────────────────────────────
def snippet_minimal_compile_checker(
    snippet: str, case_id: str, work_dir: str
) -> Dict:
    """For G1 snippets: wrap in a minimal document and try to compile."""
    if not LATEX_AVAILABLE:
        return {"skipped": True, "reason": "latex not available"}
    if not snippet.strip():
        return {"passed": False, "details": {"error": "empty snippet"}}

    harness_dir = os.path.join(work_dir, f"_harness_{case_id}")
    os.makedirs(harness_dir, exist_ok=True)
    tex_path = os.path.join(harness_dir, "snippet.tex")

    with open(tex_path, "w", encoding="utf-8") as fh:
        fh.write(_MINIMAL_HARNESS % {"snippet": snippet})

    build = run_latex_build(harness_dir, "snippet.tex", timeout=30)
    return {
        "skipped":      build.get("skipped", False),
        "passed":       build.get("success", False),
        "fatal_errors": build.get("fatal_errors", []),
        "warning_count": build.get("warning_count", 0),
    }


# 17 ────────────────────────────────────────────────────────────────────────
def success_conditions_checker(
    content: str, case: Dict, *, compile_result: Optional[Dict] = None,
) -> Dict:
    """
    Evaluate each text-based success_condition from the spec
    against the effective content.

    Handles:
      "X present"          → X in content
      "NO X"               → X not in content
      "NOT X"              → X not in content
      "X in caption"       → X in content (caption context not strictly enforced)
      "X unchanged"        → skipped as script-unverifiable
      "X appears after Y"  → skipped as script-unverifiable
    """
    sc_list = case.get("success_conditions") or []
    total   = len(sc_list)
    passed_n = 0
    failed: List[str] = []
    skipped_conditions: List[str] = []
    skipped_hidden_label_count = 0
    skipped_hidden_implementation_count = 0

    for cond in sc_list:
        cs = cond.strip()
        cs_lower = cs.lower()

        if _is_localization_cjk_implementation_token(case, cs):
            skipped_conditions.append(cs)
            continue
        if _is_hidden_cg_implementation_command_token(cs):
            skipped_conditions.append(cs)
            skipped_hidden_implementation_count += 1
            continue

        # Skip hidden specific label requirements that are not visible in the
        # public instruction contract.
        label_matches = re.findall(r"\\label\{([^}]+)\}", cs)
        if label_matches:
            hidden_labels = [lb for lb in label_matches if not _label_is_publicly_required(case, lb)]
            if hidden_labels:
                skipped_conditions.append(cs)
                skipped_hidden_label_count += 1
                continue

        artifact_type = str(case.get("input", {}).get("payload", {}).get("artifact_type", "") or "").strip()
        if re.search(r"\btable environment is present\b", cs_lower):
            ok = _latex_environment_family_present(content, "table")
        elif re.search(r"\bfigure environment is present\b", cs_lower):
            ok = _latex_environment_family_present(content, "figure")
        elif re.search(r"\bequation environment is present\b", cs_lower):
            ok = _latex_environment_family_present(content, "equation")
        elif _is_localization_case(case) and re.search(r"\bchinese\s+localization\s+is\s+present\b", cs_lower):
            ok = _contains_cjk_text(content)
        elif "new non-conflicting" in cs_lower and "label" in cs_lower:
            labels = re.findall(r"\\label\{([^}]+)\}", content)
            ok = bool(labels) and len(labels) == len(set(labels))
        elif "inserted after" in cs_lower and "anchor" in cs_lower:
            anchor_result = insertion_anchor_checker(content, case, None)
            ok = bool(anchor_result.get("passed")) if not anchor_result.get("skipped") else True
        elif "inserted before" in cs_lower and "anchor" in cs_lower:
            anchor_result = insertion_anchor_checker(content, case, None)
            ok = bool(anchor_result.get("passed")) if not anchor_result.get("skipped") else True
        elif "document compiles" in cs_lower:
            if (
                not isinstance(compile_result, dict)
                or compile_result.get("skipped")
                or not isinstance(compile_result.get("success"), bool)
            ):
                skipped_conditions.append(cs)
                continue
            ok = compile_result["success"]
        else:
            ok = None

        # Skip conditions requiring structural / positional context
        _skip_patterns = ("unchanged", "appears", "still present",
                          "appears after", "appears before",
                          "inside", "no label conflict", "no duplicate")
        if ok is None and any(p in cs_lower for p in _skip_patterns):
            skipped_conditions.append(cs)
            continue

        cond_up = cs.upper()
        if ok is not None:
            pass
        elif cond_up.startswith("NO "):
            forbidden = cs[3:].strip()
            ok = forbidden not in content
        elif " present" in cs.lower():
            target = re.sub(r"\s+present.*$", "", cs, flags=re.IGNORECASE).strip()
            target = re.sub(r"\s+in caption$", "", target, flags=re.IGNORECASE).strip()
            exact_env = re.fullmatch(r"\\begin\{([^}]+)\}(?:\[[^\]]+\])?", target)
            if exact_env and artifact_type and exact_env.group(1).rstrip("*") == artifact_type:
                ok = _latex_environment_family_present(content, artifact_type)
            else:
                ok = bool(target) and target in content
        elif " NOT " in cs:
            parts = cs.split(" NOT ", 1)
            target = parts[1].strip()
            ok = target not in content
        else:
            # Cannot evaluate deterministically; strict handling happens at
            # the case level if success conditions are required.
            skipped_conditions.append(cs)
            continue

        if ok:
            passed_n += 1
        else:
            failed.append(cs)

    skipped_count = len(skipped_conditions)
    hidden_skip_count = skipped_hidden_label_count + skipped_hidden_implementation_count
    public_skipped_count = max(skipped_count - hidden_skip_count, 0)
    public_total = max(total - skipped_hidden_label_count, 0)
    evaluable_total = max(total - skipped_count, 0)
    if evaluable_total == 0:
        pass_rate = 1.0 if public_skipped_count == 0 else 0.0
    else:
        pass_rate = passed_n / evaluable_total
    checker_skipped = evaluable_total == 0 and public_total > 0
    return {
        "passed":      len(failed) == 0,
        "skipped":     checker_skipped,
        "total":       total,
        "public_total": public_total,
        "evaluable_total": evaluable_total,
        "passed_count": passed_n,
        "failed":      failed,
        "skipped_conditions": skipped_conditions,
        "skipped_count": skipped_count,
        "public_skipped_count": public_skipped_count,
        "skipped_hidden_label_count": skipped_hidden_label_count,
        "skipped_hidden_implementation_count": skipped_hidden_implementation_count,
        "pass_rate":   round(pass_rate, 4),
    }


# ══════════════════════════════════════════════════════════════════════════════
# RUN ALL CHECKERS
# ══════════════════════════════════════════════════════════════════════════════

def run_checkers(
    case: Dict,
    pred: Dict,
    workspace: Optional[str],
    initial_compile: Optional[Dict],
    after_compile: Optional[Dict],
    work_dir: str,
) -> Dict:
    """Orchestrate all content-generation checkers and return a structured dict."""
    task_type  = "G2"
    pred_type  = pred.get("output_type", "")
    full_content = _effective_content(pred, workspace, case)
    artifact_content = _generated_artifact_content(pred, workspace, case)
    content = artifact_content or full_content

    cr: Dict[str, Any] = {}

    # 1  workspace_edit  (already reconstructed/observed by evaluate_case)
    workspace_edit_result = pred.pop("_workspace_edit_result", pred.pop("_patch_apply_result", None))
    if workspace_edit_result is None:
        workspace_edit_result = workspace_edit_checker(pred, workspace, str(case.get("case_id", "") or ""))
    cr["workspace_edit_checker"] = workspace_edit_result
    # Backward-compatible alias for older reports/tests.
    cr["patch_apply_checker"] = dict(workspace_edit_result)

    # 2  latex_compile
    cr["latex_compile_checker"] = after_compile or {"skipped": True}

    # 3  target_file
    cr["target_file_checker"] = target_file_checker(pred, case, workspace)

    # 4  forbidden_file_edit
    cr["forbidden_file_edit_checker"] = forbidden_file_edit_checker(pred, case)

    # 5  insertion_anchor
    cr["insertion_anchor_checker"] = insertion_anchor_checker(full_content, case, workspace)

    # 6  environment_presence
    cr["environment_presence_checker"] = environment_presence_checker(content, case)

    # 7  caption
    cr["caption_checker"] = caption_checker(content, case)

    # 8  label_presence
    cr["label_presence_checker"] = label_presence_checker(content, case)

    # 9  label_conflict
    cr["label_conflict_checker"] = label_conflict_checker(content, case, workspace)

    # 10 required_fields
    cr["required_fields_checker"] = required_fields_checker(content, case)

    # 11 numeric_precision
    cr["numeric_precision_checker"] = numeric_precision_checker(content, case)

    # 12 structure
    cr["structure_checker"] = structure_checker(content, case)

    # 13 style_constraint
    cr["style_constraint_checker"] = style_constraint_checker(content, case)

    # 14 diff_size
    cr["diff_size_checker"] = diff_size_checker(pred, case)

    # 15 warning_regression
    cr["warning_regression_checker"] = warning_regression_checker(
        initial_compile, after_compile
    )

    # 16 snippet_minimal_compile  (G1 snippets only)
    if task_type == "G1" and pred_type == "latex_snippet":
        cr["snippet_minimal_compile_checker"] = snippet_minimal_compile_checker(
            content, case["case_id"], work_dir
        )
    else:
        cr["snippet_minimal_compile_checker"] = {
            "skipped": True,
            "reason":  "only for G1 latex_snippet predictions",
        }

    # 17 success_conditions meta-check
    cr["success_conditions_checker"] = success_conditions_checker(content, case, compile_result=after_compile)

    return cr


# ══════════════════════════════════════════════════════════════════════════════
# SCORING
# ══════════════════════════════════════════════════════════════════════════════

def _cp(cr: Dict, key: str) -> Optional[float]:
    """
    Checker pass score: 1.0 passed / 0.0 failed / None skipped/unverifiable.
    """
    c = cr.get(key, {})
    if c.get("skipped"):
        return None
    if "passed" in c:
        return 1.0 if c.get("passed", False) else 0.0
    if "success" in c:
        return 1.0 if c.get("success", False) else 0.0
    return None


def _weighted_mean_available(
    weighted_scores: List[Tuple[str, float, Optional[float]]],
    *,
    skipped_score_default: Optional[float] = None,
) -> Tuple[float, List[str], Dict[str, float]]:
    """
    Compute weighted mean over available sub-scores.
    Returns (score, skipped_names, effective_weights).
    """
    available: List[Tuple[str, float, float]] = []
    skipped: List[str] = []
    for name, weight, score in weighted_scores:
        if score is None:
            if skipped_score_default is None:
                skipped.append(name)
                continue
            available.append((name, weight, float(skipped_score_default)))
            skipped.append(name)
            continue
        available.append((name, weight, float(score)))
    total_weight = sum(weight for _, weight, _ in available)
    if total_weight <= 0:
        return 0.0, skipped, {}
    normalized = {
        name: round(weight / total_weight, 4)
        for name, weight, _ in available
    }
    value = sum(weight * score for _, weight, score in available) / total_weight
    return float(value), skipped, normalized


def _checker_skip_diagnostics(checker_results: Dict[str, Any]) -> Dict[str, Any]:
    skipped_keys = sorted(
        key for key, value in checker_results.items()
        if isinstance(value, dict) and value.get("skipped")
    )
    return {
        "checker_skip_count": len(skipped_keys),
        "skipped_checker_keys": skipped_keys,
    }


def _collect_required_unverifiable_checks(
    case: Dict[str, Any],
    checker_results: Dict[str, Any],
    *,
    no_latex: bool = False,
    include_llm_judge: bool = True,
) -> List[str]:
    required = _shared_required_checker_names_for_subtype(
        _shared_get_primary_subtype(case),
        CG_SUBTYPE_SPECS,
    )
    missing_or_unverifiable: List[str] = []
    for name in required:
        if name == "llm_judge" and not include_llm_judge:
            continue
        result = checker_results.get(name)
        if not isinstance(result, dict):
            missing_or_unverifiable.append(name)
            continue
        if name == "required_fields_checker":
            # CG allowlist: if no public required fields exist, this checker
            # can be skipped without invalidating the case.
            reason = str(result.get("reason", "") or "").strip().lower()
            if result.get("skipped") and reason == "no required fields in payload":
                continue
        normalized = _shared_normalize_checker_result(result)
        if normalized.get("skipped") or normalized.get("passed") is None:
            missing_or_unverifiable.append(name)
    success_cond = checker_results.get("success_conditions_checker", {})
    public_total = int(success_cond.get("public_total", success_cond.get("total", 0)) or 0)
    public_skipped_count = int(
        success_cond.get("public_skipped_count", success_cond.get("skipped_count", 0)) or 0
    )
    if public_total > 0 and public_skipped_count >= public_total:
        missing_or_unverifiable.append("success_conditions_checker")
    task_type = "G2"
    if (
        task_type != "G1"
        and checker_results.get("latex_compile_checker", {}).get("skipped")
        and not no_latex
    ):
        missing_or_unverifiable.append("latex_compile_checker")
    return sorted(set(missing_or_unverifiable))


def _rules_llm_blend_weights_for_case(case: Dict[str, Any]) -> Dict[str, float]:
    diff = str(case.get("difficulty", "L2") or "L2").upper()
    if diff == "L3":
        return {"rules": 0.4, "llm": 0.6}
    return {"rules": 0.6, "llm": 0.4}


def compute_rules_completion(case: Dict, cr: Dict, pred: Dict) -> Dict[str, Any]:
    """
    Compute rule-based completion and keep a fully explainable breakdown.

    `Completion` at the benchmark level is later produced by combining this
    rule score with the optional LLM-judge semantic score.
    """
    task_type = "G2"

    if task_type == "G1":
        req_score, req_skipped, req_weights = _weighted_mean_available(
            [
                ("success_conditions_checker", 0.50, cr.get("success_conditions_checker", {}).get("pass_rate")),
                ("environment_presence_checker", 0.30, _cp(cr, "environment_presence_checker")),
                ("label_presence_checker", 0.20, _cp(cr, "label_presence_checker")),
            ],
            skipped_score_default=None,
        )
        requirement_satisfaction = req_score
        structure_validity = _cp(cr, "structure_checker")
        if not cr.get("snippet_minimal_compile_checker", {}).get("skipped"):
            latex_validity = _cp(cr, "snippet_minimal_compile_checker")
        else:
            latex_validity = structure_validity
        explicit_constraints, explicit_skipped, explicit_weights = _weighted_mean_available(
            [
                ("style_constraint_checker", 0.60, _cp(cr, "style_constraint_checker")),
                ("caption_checker", 0.40, _cp(cr, "caption_checker")),
            ],
            skipped_score_default=None,
        )
        weights = dict(_W_G1)
        raw_subscores: Dict[str, Optional[float]] = {
            "requirement_satisfaction": requirement_satisfaction,
            "structure_validity": structure_validity,
            "latex_validity": latex_validity,
            "explicit_constraints": explicit_constraints,
        }
        subscores = {
            "requirement_satisfaction": round(float(requirement_satisfaction or 0.0), 4),
            "structure_validity": round(float(structure_validity or 0.0), 4),
            "latex_validity": round(float(latex_validity or 0.0), 4),
            "explicit_constraints": round(float(explicit_constraints or 0.0), 4),
        }
        coverage = {
            "requirement_satisfaction": {"skipped_checks": req_skipped, "effective_weights": req_weights},
            "explicit_constraints": {"skipped_checks": explicit_skipped, "effective_weights": explicit_weights},
        }
    else:
        target_file_hit = _cp(cr, "target_file_checker")
        workspace_edit_ok = _cp(cr, "workspace_edit_checker")
        environment_correctness = _cp(cr, "environment_presence_checker")
        required_fields_present = None
        required_fields_checker = cr.get("required_fields_checker", {})
        if not required_fields_checker.get("skipped"):
            required_fields_present = required_fields_checker.get("pass_rate")
        elif required_fields_checker.get("not_applicable"):
            # When no public required fields exist for this case, treat this
            # subscore as neutral-complete instead of "missing coverage".
            required_fields_present = 1.0
        compile_success = _cp(cr, "latex_compile_checker")
        explicit_constraints = _cp(cr, "style_constraint_checker")
        weights = dict(_W_G2)
        raw_subscores = {
            "workspace_edit_ok": workspace_edit_ok,
            "target_file_hit": target_file_hit,
            "environment_correctness": environment_correctness,
            "required_fields_present": required_fields_present,
            "compile_success": compile_success,
            "explicit_constraints": explicit_constraints,
        }
        subscores = {
            "workspace_edit_ok": round(float(workspace_edit_ok or 0.0), 4),
            "target_file_hit": round(float(target_file_hit or 0.0), 4),
            "environment_correctness": round(float(environment_correctness or 0.0), 4),
            "required_fields_present": round(float(required_fields_present or 0.0), 4),
            "compile_success": round(float(compile_success or 0.0), 4),
            "explicit_constraints": round(float(explicit_constraints or 0.0), 4),
        }
        coverage = {}

    raw_rules_completion, skipped_subscores, effective_weights = _weighted_mean_available(
        [(name, weights[name], raw_subscores.get(name)) for name in weights.keys()],
        skipped_score_default=None,
    )
    skipped_weight = sum(weights[name] for name in skipped_subscores if name in weights)
    coverage_ratio = 1.0 - float(skipped_weight)
    coverage_penalty = max(0.0, 1.0 - coverage_ratio) * 0.25

    penalties: Dict[str, float] = {}
    if not cr.get("label_conflict_checker", {}).get("passed", True):
        penalties["label_conflict"] = 0.15
    if not cr.get("structure_checker", {}).get("passed", True):
        penalties["structure_invalid"] = 0.10

    hard_caps: Dict[str, float] = {}
    if task_type != "G1":
        if not cr.get("workspace_edit_checker", {}).get("passed", False):
            hard_caps["no_effective_workspace_edit"] = 0.25
        if not cr.get("target_file_checker", {}).get("passed", False):
            hard_caps["target_file_miss"] = 0.35

    penalties["coverage_penalty"] = round(coverage_penalty, 4)
    rules_completion = max(0.0, raw_rules_completion - sum(penalties.values()))
    if hard_caps:
        rules_completion = min(rules_completion, min(hard_caps.values()))
    rules_completion = round(min(1.0, rules_completion), 4)

    return {
        "rules_completion": rules_completion,
        "raw_rules_completion": round(raw_rules_completion, 4),
        "weights": weights,
        "effective_weights": effective_weights,
        "skipped_subscores": skipped_subscores,
        "coverage_ratio": round(coverage_ratio, 4),
        "coverage": coverage,
        "subscores": subscores,
        "penalties": penalties,
        "hard_caps": hard_caps,
    }



def _summarize_render_artifacts_for_result(render_artifacts: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(render_artifacts, dict):
        return {"compiled_outputs": [], "rendered_pages": [], "page_selection": {}}
    compiled_outputs = []
    for item in list(render_artifacts.get("compiled_outputs", []) or []):
        if not isinstance(item, dict):
            continue
        compiled_outputs.append({
            "id": str(item.get("id", "") or ""),
            "role": str(item.get("role", "") or ""),
            "pdf_path": str(item.get("pdf_path", "") or ""),
        })
    rendered_pages = []
    for item in list(render_artifacts.get("rendered_pages", []) or []):
        if not isinstance(item, dict):
            continue
        rendered_pages.append({
            "id": str(item.get("id", "") or ""),
            "role": str(item.get("role", "") or ""),
            "path": str(item.get("path", "") or ""),
            "mime_type": str(item.get("mime_type", "") or ""),
            "page_index": item.get("page_index"),
        })
    return {
        "compiled_outputs": compiled_outputs,
        "rendered_pages": rendered_pages,
        "page_selection": dict(render_artifacts.get("page_selection", {}) or {}),
    }

def run_shared_llm_judge(
    case: Dict,
    pred: Dict,
    pred_raw: Optional[Dict],
    workspace: Optional[str],
    checker_results: Dict[str, Any],
    interaction_result: Dict[str, Any],
    precision_result: Dict[str, Any],
    apply_result: Dict[str, Any],
    after_compile: Optional[Dict[str, Any]],
    mode: str = "auto",
    model: str = "gpt-4o-mini-2024-07-18",
    api_base: Optional[str] = None,
    api_key_env: str = "OPENAI_API_KEY",
    backend: str = "api",
    codex_bin: str = "codex",
    codex_workdir: Optional[str] = None,
    codex_model_provider: Optional[str] = None,
    timeout: int = 60,
    render_artifacts: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    requested = mode in {"on", "auto"}
    if mode == "off" or not requested:
        return None
    if (
        shared_judging_evidence is None
        or shared_judging_rubrics is None
        or shared_judging_runner is None
        or shared_judging_aggregator is None
    ):
        return {
            "valid": False,
            "invalid_reasons": [f"shared_judging_import_error:{_SHARED_JUDGING_IMPORT_ERROR}"],
            "completion": 0.0,
            "interaction_cost": 0.0,
            "judge_breakdown": {"checklist_results": []},
            "judge_output_repaired": False,
            "judge_output_repair_reasons": [],
            "judge_format_retry_count": 0,
            "aggregator_breakdown": {
                "completion_formula": "",
                "interaction_cost_formula": "",
                "applied_hard_gates": [],
            },
        }

    compile_success = (after_compile or {}).get("success")
    try:
        evidence_bundle = shared_judging_evidence.build_content_generation_evidence_bundle(
            case=case,
            pred=pred,
            checker_results=checker_results,
            interaction_result=interaction_result,
            precision_result=precision_result,
            apply_success=bool(apply_result.get("passed", False)),
            compile_success=compile_success,
            render_artifacts=render_artifacts,
            workspace=workspace,
        )
        rubric = shared_judging_rubrics.build_content_generation_rubric(case)
        runner = shared_judging_runner.SharedJudgeRunner(
            model=model,
            api_key=os.getenv(api_key_env) if api_key_env else None,
            api_base=api_base,
            backend=backend,
            codex_bin=codex_bin,
            codex_workdir=codex_workdir,
            codex_model_provider=codex_model_provider,
            timeout=timeout,
        )
        judge_output = runner.run(evidence_bundle, rubric)
        aggregated = shared_judging_aggregator.aggregate_scores(rubric, evidence_bundle, judge_output)
        aggregated["judge_output_repaired"] = bool(judge_output.get("judge_output_repaired", False))
        aggregated["judge_output_repair_reasons"] = list(judge_output.get("judge_output_repair_reasons", []))
        aggregated["judge_format_retry_count"] = int(judge_output.get("judge_format_retry_count", 0) or 0)
        return aggregated
    except Exception as exc:
        return {
            "valid": False,
            "invalid_reasons": [f"judge_error:{exc}"],
            "completion": 0.0,
            "interaction_cost": 0.0,
            "judge_breakdown": {"checklist_results": [], "findings": [], "overall_reasoning": ""},
            "judge_output_repaired": False,
            "judge_output_repair_reasons": [],
            "judge_format_retry_count": 0,
            "aggregator_breakdown": {
                "completion_formula": "",
                "interaction_cost_formula": "",
                "applied_hard_gates": [],
            },
        }


def _generated_artifact_content(pred: Dict, workspace: Optional[str], case: Dict) -> str:
    if pred.get("output_type") == "latex_snippet":
        return pred.get("content", "").strip()

    patch_text = pred.get("content", "") or ""
    generated = _artifact_fragment_from_patch(patch_text, case)
    if generated:
        return generated
    return _effective_content(pred, workspace, case).strip()


def _workspace_is_git_root(workspace: str) -> bool:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=workspace,
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception:
        return False
    if result.returncode != 0:
        return False
    repo_root = (result.stdout or "").strip()
    if not repo_root:
        return False
    return os.path.realpath(repo_root) == os.path.realpath(workspace)


def _resolve_runner_patch(workspace: str, fallback_patch: str, target_file: Optional[str] = None) -> Tuple[str, str]:
    target_files = [target_file] if target_file else []
    filtered_fallback_patch = _filter_patch_to_target_files(fallback_patch, target_files)

    if not _workspace_is_git_root(workspace):
        if filtered_fallback_patch and _modified_paths_from_patch(filtered_fallback_patch, ignore_generated=True):
            return filtered_fallback_patch, "prediction_fallback"
        if target_files:
            return filtered_fallback_patch, "workspace_raw"
        if fallback_patch and _modified_paths_from_patch(fallback_patch, ignore_generated=True):
            return fallback_patch, "prediction_fallback"
        return fallback_patch, "workspace_raw"
    try:
        workspace_patch = _canonical_workspace_delta(workspace).patch_text
    except Exception:
        workspace_patch = ""

    filtered_workspace_patch = _filter_patch_to_target_files(workspace_patch, target_files)

    if filtered_workspace_patch and _modified_paths_from_patch(filtered_workspace_patch, ignore_generated=True):
        return filtered_workspace_patch, "workspace"
    if filtered_fallback_patch and _modified_paths_from_patch(filtered_fallback_patch, ignore_generated=True):
        return filtered_fallback_patch, "prediction_fallback"
    if target_files:
        return filtered_workspace_patch or filtered_fallback_patch, "workspace_raw"
    if _modified_paths_from_patch(workspace_patch, ignore_generated=True):
        return workspace_patch, "workspace"
    if fallback_patch and _modified_paths_from_patch(fallback_patch, ignore_generated=True):
        return fallback_patch, "prediction_fallback"
    return workspace_patch or fallback_patch, "workspace_raw"


def _normalize_submission_patch_for_case(case: Dict[str, Any], patch_text: str) -> str:
    payload = case.get("input", {}).get("payload", {}) or {}
    target_file = str(payload.get("target_file", "") or "")
    target_files = [target_file] if target_file else list(case.get("target_files", []) or [])
    filtered = _filter_patch_to_target_files(patch_text, target_files)
    if filtered:
        return filtered
    return patch_text


def check_patch_apply_result(pred: Optional[Dict[str, Any]] = None, workspace: Optional[str] = None, case_id: str = "") -> Dict[str, Any]:
    if isinstance(pred, dict) and isinstance(pred.get("_workspace_edit_result"), dict):
        return dict(pred["_workspace_edit_result"])
    if isinstance(pred, dict) and isinstance(pred.get("_patch_apply_result"), dict):
        return dict(pred["_patch_apply_result"])
    if isinstance(pred, dict):
        return workspace_edit_checker(pred, workspace, case_id or str(pred.get("case_id", "") or ""))
    return {"passed": False, "score": None, "reason": "workspace edit result unavailable"}


def check_llm_judge(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    return run_shared_llm_judge(*args, **kwargs)


SUBTYPE_CHECKER_PIPELINES: Dict[str, Dict[str, Any]] = {
    subtype_id: {
        "required_checkers": list(spec.required_checkers),
        "completion_checker": "success_conditions_checker",
        "judge_mode": spec.judge_mode,
    }
    for subtype_id, spec in CG_SUBTYPE_SPECS.items()
}
CHECKER_FUNCTIONS: Dict[str, Any] = {
    "workspace_edit_checker": check_patch_apply_result,
    "patch_apply_checker": check_patch_apply_result,
    "target_file_checker": target_file_checker,
    "forbidden_file_edit_checker": forbidden_file_edit_checker,
    "insertion_anchor_checker": insertion_anchor_checker,
    "required_fields_checker": required_fields_checker,
    "structure_checker": structure_checker,
    "success_conditions_checker": success_conditions_checker,
    "latex_compile_checker": run_latex_build,
    "warning_regression_checker": warning_regression_checker,
    "llm_judge": check_llm_judge,
}


# ══════════════════════════════════════════════════════════════════════════════
# CASE EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_case(
    case: Dict,
    pred_raw: Optional[Dict],
    work_dir: str,
    no_latex: bool = False,
    llm_judge_mode: str = "auto",
    llm_judge_model: str = "gpt-4o-mini-2024-07-18",
    llm_judge_api_base: Optional[str] = None,
    llm_judge_api_key_env: str = "OPENAI_API_KEY",
    llm_judge_backend: str = "codex",
    llm_judge_codex_bin: str = "codex",
    llm_judge_codex_workdir: Optional[str] = None,
    llm_judge_codex_model_provider: Optional[str] = None,
    llm_judge_timeout: int = 60,
    allow_missing_llm_judge_for_reference_smoke: bool = False,
) -> Dict:
    """
    Full evaluation pipeline for one case.
    Steps:
      1. load spec  2. prepare workspace  3. normalize prediction
      4. apply patch / inject snippet  5. initial compile (G2)
      6. post-patch compile  7. run checkers  8. score
    """
    case_id   = case["case_id"]
    task_type = "G2"
    primary_subtype = _shared_get_primary_subtype(case)
    visual_route = _visual_pixel_similarity.is_visual_pixel_case(case)
    if visual_route:
        contract_errors = _visual_pixel_similarity.validate_contract(case)
        if contract_errors:
            return _build_invalid_cg_result(
                case,
                pred_raw=pred_raw,
                invalid_stage="evaluator",
                invalid_code="malformed_visual_evaluation_contract",
                invalid_reasons=["malformed_visual_evaluation_contract", *contract_errors],
            )
    subtype_ok, subtype, subtype_reason = _shared_ensure_subtype_registered(
        {"primary_subtype": primary_subtype},
        CG_EXACT_SUBTYPE_REGISTRY,
    )
    if not subtype_ok:
        return _build_invalid_cg_result(
            case,
            pred_raw=pred_raw,
            invalid_stage="evaluator",
            invalid_code="missing_subtype_checker",
            invalid_reasons=[subtype_reason or f"missing_subtype_checker:{subtype or '<empty>'}"],
        )
    if not visual_route:
        required_checkers = _shared_required_checker_names_for_subtype(subtype, CG_SUBTYPE_SPECS)
        missing_impl = _shared_validate_required_checker_implementations(required_checkers, CHECKER_FUNCTIONS)
        if missing_impl:
            return _build_invalid_cg_result(
                case,
                pred_raw=pred_raw,
                invalid_stage="evaluator",
                invalid_code="missing_required_checker",
                invalid_reasons=["missing_required_checker", *[f"missing_checker:{name}" for name in missing_impl]],
                checker_results={
                    "check_required_checker_registry": {
                        "passed": False,
                        "score": None,
                        "reason": f"required checker implementation missing: {missing_impl}",
                    }
                },
            )
    main_tex  = runtime_repo_snapshot(case).get("main_tex", "main.tex")
    build_context = case.get("build_context") if isinstance(case.get("build_context"), dict) else None
    notes: List[str] = []
    prediction_present = isinstance(pred_raw, dict)
    pred_status = (
        str((pred_raw or {}).get("status", "") or "").strip().lower()
        if prediction_present
        else "missing"
    )
    workspace_source = "patch_apply_workspace"
    canonical_delta_touched_paths: List[str] = []
    canonical_delta_ignored_paths: List[str] = []

    # ── Normalize prediction ───────────────────────────────────────────────

    pred = normalize_prediction(pred_raw, case)
    if _is_diff_backed_edit(pred):
        raw_submission_diff = str(pred.get("content", "") or "")
        if pred.get("output_type") == "workspace_edit" and not raw_submission_diff:
            raw_submission_diff = str(
                (pred_raw or {}).get("workspace_diff")
                or (pred_raw or {}).get("submission_diff")
                or (pred_raw or {}).get("patch_text")
                or ""
            )
        pred["raw_submission_diff"] = raw_submission_diff
        pred["normalized_submission_diff"] = _normalize_submission_patch_for_case(case, raw_submission_diff)
        pred["content"] = pred["normalized_submission_diff"]

    if not pred["normalized"]:
        notes.append("No prediction supplied — dry-run mode; scores reflect spec coverage only.")
        pred = {"output_type": "latex_snippet", "content": "", "normalized": False}

    apply_result: Dict[str, Any] = {"passed": True, "skipped": True}
    workspace_path = pred_raw.get("workspace_path") if pred_raw else None

    if not workspace_path or not os.path.exists(workspace_path):
        log.warning(f"Workspace not found at {workspace_path}, using prediction patch apply workspace")
        workspace = prepare_workspace(case, work_dir)
        initial_compile: Optional[Dict] = None
        if workspace and not no_latex and pred["output_type"] == "patch":
            log.debug(f"[{case_id}] Initial compile …")
            initial_compile = run_latex_build(workspace, main_tex, timeout=50, build_context=build_context)

        if pred["output_type"] == "patch":
            if workspace:
                ok, err = apply_patch(pred["content"], workspace, case_id)
                apply_result = {"passed": ok, "skipped": False, "details": {"error": err}}
                if not ok:
                    notes.append(f"Patch apply failed: {err[:200]}")
            else:
                apply_result = {"passed": False, "skipped": False, "details": {"error": "no workspace available"}}
        elif pred["output_type"] == "workspace_edit":
            diff_text = _submission_diff(pred)
            if diff_text.strip():
                apply_result = {
                    "passed": True,
                    "skipped": False,
                    "details": {
                        "reason": (
                            "workspace_edit diff observed; patch replay is optional "
                            "and is not a hard gate for workspace-edit scoring"
                        )
                    },
                }
            else:
                apply_result = {
                    "passed": False,
                    "skipped": False,
                    "details": {"error": "workspace_edit produced no diff"},
                }
            if workspace and diff_text.strip():
                ok, err = apply_patch(pred["content"], workspace, case_id)
                apply_result["details"]["replay_passed"] = ok
                if ok:
                    apply_result["details"]["replay_reason"] = "workspace_edit diff applied to reconstructed eval workspace"
                else:
                    apply_result["details"]["replay_error"] = err
                    notes.append(f"Workspace edit diff reconstruction failed: {err[:200]}")
            elif not workspace:
                apply_result["details"]["replay_skipped"] = "workspace unavailable"
        elif pred["output_type"] == "latex_snippet":
            if task_type == "G1":
                apply_result = {"passed": True, "skipped": True, "details": {"reason": "G1 task: snippet validation only, no file injection"}}
            elif workspace:
                injected = inject_snippet_if_needed(pred["content"], case, workspace)
                if injected:
                    notes.append(f"Snippet injected into {os.path.basename(injected)}")
                else:
                    notes.append("Snippet injection skipped (missing anchor or workspace).")
            else:
                apply_result = {"passed": False, "skipped": False, "details": {"error": "no workspace available"}}
    else:
        log.info("Using runner-provided workspace directly. Extracting diff...")
        workspace = workspace_path
        workspace_source = "runner_workspace"
        initial_compile = None
        try:
            canonical_delta = _canonical_workspace_delta(workspace)
            canonical_delta_touched_paths = canonical_delta.touched_paths
            canonical_delta_ignored_paths = canonical_delta.ignored_paths
        except Exception:
            canonical_delta_touched_paths = []
            canonical_delta_ignored_paths = []
        if task_type == "G2" or _is_diff_backed_edit(pred):
            target_file = case.get("input", {}).get("payload", {}).get("target_file")
            raw_submission_diff = str(
                pred.get("content")
                or (pred_raw or {}).get("workspace_diff")
                or (pred_raw or {}).get("submission_diff")
                or (pred_raw or {}).get("patch_text")
                or ""
            )
            pred["content"], patch_source = _resolve_runner_patch(
                workspace,
                raw_submission_diff,
                target_file=target_file,
            )
            pred["raw_submission_diff"] = raw_submission_diff
            pred["normalized_submission_diff"] = pred["content"]
            pred["workspace_diff"] = pred["content"]
            if patch_source == "prediction_fallback":
                notes.append("Workspace diff only contained ignored build artifacts; reused runner patch output.")
            apply_result = {
                "passed": bool(pred["content"]),
                "skipped": False,
                "details": {"reason": f"patch source: {patch_source}"},
            }
        elif task_type == "G1":
            apply_result = {"passed": True, "skipped": True, "details": {"reason": "G1 task: snippet validation only, no file injection"}}

    pred["_workspace_edit_result"] = apply_result
    pred["_patch_apply_result"] = apply_result

    # ── Post-modification compile ─────────────────────────────────────────
    after_compile: Optional[Dict] = None
    if workspace and not no_latex:
        log.debug(f"[{case_id}] Post-modify compile …")
        after_compile = run_latex_build(workspace, main_tex, timeout=50, build_context=build_context)

    if visual_route:
        return _visual_pixel_similarity_result(
            case=case,
            pred=pred,
            pred_raw=pred_raw,
            workspace=workspace,
            after_compile=after_compile,
            apply_result=apply_result,
            work_dir=work_dir,
            notes=notes,
            workspace_source=workspace_source,
            canonical_delta_touched_paths=canonical_delta_touched_paths,
            canonical_delta_ignored_paths=canonical_delta_ignored_paths,
            prediction_present=prediction_present,
            pred_status=pred_status,
            no_latex=no_latex,
        )

    # ── Checkers ──────────────────────────────────────────────────────────
    checker_results = run_checkers(
        case, pred, workspace,
        initial_compile, after_compile,
        work_dir,
    )
    checker_results["check_required_checker_registry"] = {
        "passed": True,
        "score": 1.0,
        "reason": "all required checkers have executable implementations",
    }

    # ── Scores ────────────────────────────────────────────────────────────
    ic_result = compute_interaction_cost(pred_raw or {})

    ds = checker_results.get("diff_size_checker", {})
    if pred.get("output_type") == "latex_snippet":
        actual_modified_lines = ds.get("output_lines", 0)
    else:
        patch_text = pred.get("content") or ""
        added, removed = _diff_lines(patch_text)
        actual_modified_lines = len(added) + len(removed)

    patch_text = pred.get("content") or ""
    pp_result = compute_precision_penalty(
        case,
        patch_text,
        actual_modified_lines,
        checker_results=checker_results,
    )
    rule_completion = compute_rules_completion(case, checker_results, pred)
    render_artifacts: Optional[Dict[str, Any]] = None
    if workspace and after_compile and not no_latex:
        render_artifacts = collect_render_artifacts(case, workspace, after_compile, diff_text=patch_text)
    skip_diag = _checker_skip_diagnostics(checker_results)
    subtype_judge_mode = _shared_judge_mode_for_subtype(subtype, CG_SUBTYPE_SPECS)
    required_unverifiable_checks = _collect_required_unverifiable_checks(
        case,
        checker_results,
        no_latex=no_latex,
        include_llm_judge=subtype_judge_mode != "script+llm",
    )
    shared_judge_result = None
    if subtype_judge_mode == "script+llm":
        shared_judge_result = run_shared_llm_judge(
            case=case,
            pred=pred,
            pred_raw=pred_raw,
            workspace=workspace,
            checker_results=checker_results,
            interaction_result=ic_result,
            precision_result=pp_result,
            apply_result=apply_result,
            after_compile=after_compile,
            mode=llm_judge_mode,
            model=llm_judge_model,
            api_base=llm_judge_api_base,
            api_key_env=llm_judge_api_key_env,
            backend=llm_judge_backend,
            codex_bin=llm_judge_codex_bin,
            codex_workdir=llm_judge_codex_workdir,
            codex_model_provider=llm_judge_codex_model_provider,
            timeout=llm_judge_timeout,
            render_artifacts=render_artifacts,
        )
    llm_semantic_completion: Optional[float] = None
    llm_applied = False
    blend_weights = _rules_llm_blend_weights_for_case(case)
    llm_invalid_reasons: List[str] = []
    llm_missing_allowed_for_reference_smoke = (
        subtype_judge_mode == "script+llm"
        and allow_missing_llm_judge_for_reference_smoke
        and shared_judge_result is None
    )
    if shared_judge_result is not None:
        llm_applied = bool(shared_judge_result.get("valid", False))
        if llm_applied:
            llm_semantic_completion = round(float(shared_judge_result.get("completion", 0.0) or 0.0), 4)
        else:
            llm_invalid_reasons = list(shared_judge_result.get("invalid_reasons", []))
        llm_result = {
            "requested": True,
            "status": "success" if llm_applied else "invalid",
            "reason": "" if llm_applied else "judge returned invalid output",
            "semantic_score": llm_semantic_completion,
            "judge_breakdown": shared_judge_result.get("judge_breakdown", {}),
            "aggregator_breakdown": shared_judge_result.get("aggregator_breakdown", {}),
            "invalid_reasons": llm_invalid_reasons,
            "judge_output_repaired": bool(shared_judge_result.get("judge_output_repaired", False)),
            "judge_output_repair_reasons": list(shared_judge_result.get("judge_output_repair_reasons", [])),
            "judge_format_retry_count": int(shared_judge_result.get("judge_format_retry_count", 0) or 0),
        }
    elif llm_missing_allowed_for_reference_smoke:
        llm_result = {
            "requested": True,
            "status": "skipped_reference_smoke",
            "reason": "llm judge intentionally skipped for structural reference smoke",
            "semantic_score": None,
            "judge_breakdown": {},
            "aggregator_breakdown": {},
            "invalid_reasons": [],
            "judge_output_repaired": False,
            "judge_output_repair_reasons": [],
            "judge_format_retry_count": 0,
        }
        notes.append("LLM judge skipped under reference-smoke structural validation mode.")
    elif subtype_judge_mode == "script+llm":
        llm_result = {
            "requested": True,
            "status": "invalid",
            "reason": "llm_judge_required_for_family",
            "semantic_score": None,
            "judge_breakdown": {},
            "aggregator_breakdown": {},
            "invalid_reasons": ["llm_judge_required_for_family"],
            "judge_output_repaired": False,
            "judge_output_repair_reasons": [],
            "judge_format_retry_count": 0,
        }
    else:
        llm_result = {
            "requested": False,
            "status": "not_requested",
            "reason": "script_only_subtype",
            "semantic_score": None,
            "judge_breakdown": {},
            "aggregator_breakdown": {},
            "invalid_reasons": [],
            "judge_output_repaired": False,
            "judge_output_repair_reasons": [],
            "judge_format_retry_count": 0,
        }
    checker_results["llm_judge"] = {
        "passed": True if llm_applied else (None if subtype_judge_mode == "script+llm" else True),
        "score": llm_semantic_completion,
        "reason": str(llm_result.get("reason") or llm_result.get("status") or ""),
        "skipped": subtype_judge_mode != "script+llm",
    }
    # Keep `llm_judge` out of the generic required-checker gate. For
    # script+llm subtypes, judge absence/invalid output is handled below as a
    # strict judge-stage invalid result instead of a generic unverifiable check.

    rules_completion_value = round(float(rule_completion.get("rules_completion") or 0.0), 4)
    if llm_applied and llm_semantic_completion is not None:
        combined_completion_value = (
            blend_weights["rules"] * rules_completion_value
            + blend_weights["llm"] * llm_semantic_completion
        )
    else:
        combined_completion_value = rules_completion_value

    interaction_cost = float(ic_result.get("interaction_cost") or 0.0)
    precision_penalty = pp_result["precision_penalty"]
    combined_completion = {
        "completion": round(float(combined_completion_value), 4),
        "rules_completion": rules_completion_value,
        "llm_semantic_completion": llm_semantic_completion,
        "llm_judge_score": llm_semantic_completion,
        "weights": blend_weights if llm_applied else {"rules": 1.0, "llm": 0.0},
        "llm_applied": llm_applied,
    }
    overall_result = compute_overall_score(
        completion=combined_completion["completion"],
        interaction_cost=interaction_cost,
        precision_penalty=precision_penalty,
    )
    case_valid = True
    invalid_stage: Optional[str] = None
    invalid_code: Optional[str] = None
    invalid_reasons: List[str] = []
    if not prediction_present:
        case_valid = False
        invalid_stage = "runner"
        invalid_code = "no_prediction"
        invalid_reasons = ["no_prediction"]
        combined_completion["completion"] = 0.0
        overall_result = compute_overall_score(
            completion=0.0,
            interaction_cost=interaction_cost,
            precision_penalty=precision_penalty,
        )
    elif bool(pred.get("output_type") == "patch") and not bool(apply_result.get("passed", False)):
        case_valid = False
        invalid_stage = "runner"
        invalid_code = "patch_not_applied"
        invalid_reasons = [
            "patch_not_applied",
            str((apply_result.get("details") or {}).get("error", "") or "").strip()
            or str((apply_result.get("details") or {}).get("reason", "") or "").strip(),
        ]
        combined_completion["completion"] = 0.0
        overall_result = compute_overall_score(
            completion=0.0,
            interaction_cost=interaction_cost,
            precision_penalty=precision_penalty,
        )
    if required_unverifiable_checks:
        case_valid = False
        invalid_stage = invalid_stage or "evaluator"
        invalid_code = invalid_code or "unverifiable_required_checks"
        invalid_reasons.append("unverifiable_required_checks")
        invalid_reasons.extend([f"unverifiable:{k}" for k in required_unverifiable_checks])
        combined_completion["completion"] = 0.0
        overall_result = compute_overall_score(
            completion=0.0,
            interaction_cost=interaction_cost,
            precision_penalty=precision_penalty,
        )
    if subtype_judge_mode == "script+llm" and not llm_applied and not llm_missing_allowed_for_reference_smoke:
        case_valid = False
        invalid_stage = invalid_stage or "judge"
        invalid_code = invalid_code or "llm_judge_invalid"
        invalid_reasons.extend(llm_invalid_reasons or llm_result.get("invalid_reasons") or ["llm_judge_invalid"])
        combined_completion["completion"] = 0.0
        overall_result = compute_overall_score(
            completion=0.0,
            interaction_cost=interaction_cost,
            precision_penalty=precision_penalty,
        )
    critical_rule_application = None
    difficulty = case.get("difficulty", "L1")
    if case_valid:
        critical_rule_application = _shared_apply_critical_rules(
            case=case,
            checker_results=checker_results,
            subtype_spec=CG_SUBTYPE_SPECS.get(subtype),
            difficulty=difficulty,
            valid=case_valid,
            completion=combined_completion["completion"],
            invalid_stage=invalid_stage,
            invalid_code=invalid_code,
            invalid_reasons=invalid_reasons,
            failure_modes=[],
        )
        case_valid = bool(critical_rule_application["valid"])
        invalid_stage = critical_rule_application["invalid_stage"]
        invalid_code = critical_rule_application["invalid_code"]
        invalid_reasons = critical_rule_application["invalid_reasons"]
        combined_completion["completion"] = critical_rule_application["completion"]
        overall_result = compute_overall_score(
            completion=combined_completion["completion"],
            interaction_cost=interaction_cost,
            precision_penalty=precision_penalty,
        )
    completion_breakdown = {
        "source": "hybrid_rules_llm",
        "rules_completion": rules_completion_value,
        "llm_semantic_completion": llm_semantic_completion,
        "blend_weights": combined_completion["weights"],
        "rule_breakdown": {
            "weights": rule_completion.get("weights"),
            "effective_weights": rule_completion.get("effective_weights"),
            "subscores": rule_completion.get("subscores"),
            "penalties": rule_completion.get("penalties"),
            "hard_caps": rule_completion.get("hard_caps"),
            "coverage_ratio": rule_completion.get("coverage_ratio"),
            "skipped_subscores": rule_completion.get("skipped_subscores"),
        },
        "judge_breakdown": llm_result.get("judge_breakdown", {}),
        "aggregator_breakdown": llm_result.get("aggregator_breakdown", {}),
        "llm_applied": llm_applied,
    }

    result = {
        "case_id":        case_id,
        "case_context":   case,
        "patch_text":     patch_text,
        "completion_tree_id": case.get("completion_tree_id") or "cg_default_v1",
        "task_type":      task_type,
        "difficulty":     difficulty,
        "source_repo":    case.get("source_repo", ""),
        "artifact_type":  case.get("input", {}).get("payload", {}).get("artifact_type", ""),
        "prediction_type": pred.get("output_type", "none"),

        "apply_success":   apply_result.get("passed", False),
        "compile_success": (after_compile or {}).get("success"),

        "checker_results": checker_results,
        "checker_skip_count": skip_diag["checker_skip_count"],
        "skipped_checker_keys": skip_diag["skipped_checker_keys"],
        "required_unverifiable_checks": required_unverifiable_checks,
        "completion": combined_completion["completion"],
        "overall_score": overall_result["overall_score"],
        "overall_score_breakdown": {
            "formula": "clip(completion - 0.5 * precision_penalty - 0.2 * interaction_cost, 0, 1)",
            "raw_overall_score": overall_result["raw_overall_score"],
        },
        "completion_breakdown": completion_breakdown,
        "llm_judge": llm_result,
        "render_artifacts": _summarize_render_artifacts_for_result(render_artifacts),

        # New metrics
        "interaction_cost":      interaction_cost,
        "total_tokens":         ic_result.get("total_tokens"),
        "num_turns":            ic_result.get("num_turns", 1),
        "token_record_status":  ic_result.get("token_record_status", "not_found"),
        "precision_penalty":    precision_penalty,
        "precision_penalty_breakdown": pp_result,
        "actual_modified_lines": pp_result["actual_modified_lines"],
        "min_required_lines":   pp_result["min_required_lines"],
        "excess_lines":         pp_result["excess_lines"],

        "notes": notes,
    }
    if canonical_delta_touched_paths or canonical_delta_ignored_paths:
        result["canonical_delta_touched_paths"] = canonical_delta_touched_paths
        result["canonical_delta_ignored_paths"] = canonical_delta_ignored_paths
    if critical_rule_application is not None:
        result["critical_rules_result"] = critical_rule_application["critical_rules_result"]
        result["failure_modes"] = critical_rule_application["failure_modes"]
    completion_debug = dict(result.get("legacy_compatibility") or {})
    if rule_completion["rules_completion"] is not None:
        completion_debug["rules_completion"] = rule_completion["rules_completion"]
        completion_debug["raw_rules_completion"] = rule_completion["raw_rules_completion"]
    if llm_result.get("semantic_score") is not None:
        completion_debug["llm_semantic_completion"] = llm_result.get("semantic_score")
    if completion_debug:
        result["legacy_compatibility"] = completion_debug
    return _attach_invalid_metadata(
        result,
        valid=case_valid,
        invalid_stage=invalid_stage,
        invalid_code=invalid_code,
        invalid_reasons=invalid_reasons,
        runtime_status_snapshot={
            "prediction_present": prediction_present,
            "prediction_status": pred_status,
            "workspace_source": workspace_source,
            "apply_success": bool(apply_result.get("passed", False)),
            "compile_success": (after_compile or {}).get("success"),
            "llm_judge_status": str((llm_result or {}).get("status", "skipped") or "skipped"),
            "token_record_status": ic_result.get("token_record_status", "not_found"),
            "canonical_delta_touched_paths": canonical_delta_touched_paths,
            "canonical_delta_ignored_paths": canonical_delta_ignored_paths,
        },
    )


# ══════════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════════

def summarize_results(results: List[Dict]) -> Dict:
    """Aggregate per-case results into a summary dict."""
    n = len(results)
    if n == 0:
        return {"total_cases": 0}

    def _avg(lst: List) -> Optional[float]:
        lst = [x for x in lst if x is not None]
        return round(sum(lst) / len(lst), 4) if lst else None

    def _is_scoring_row(row: Dict[str, Any]) -> bool:
        if "scoring_eligible" in row:
            return bool(row.get("scoring_eligible"))
        return True

    def _is_valid_row(row: Dict[str, Any]) -> bool:
        if "scoring_eligible" in row:
            return bool(row.get("scoring_eligible"))
        return bool(row.get("valid", True))

    scoring_rows = [r for r in results if _is_scoring_row(r)]
    valid_rows = [r for r in results if _is_valid_row(r)]
    invalid_rows = [r for r in results if not _is_valid_row(r)]
    n_valid = len(valid_rows)

    completions = [r["completion"] for r in scoring_rows if r.get("completion") is not None]
    llm_scores = [
        r.get("llm_judge", {}).get("semantic_score")
        for r in scoring_rows
        if r.get("llm_judge", {}).get("status") == "success"
    ]
    interaction_costs = [r.get("interaction_cost") for r in scoring_rows if r.get("interaction_cost") is not None]
    interaction_costs_all = [r.get("interaction_cost") for r in results if r.get("interaction_cost") is not None]
    apply_flags  = [1.0 if r.get("apply_success") else 0.0
                    for r in scoring_rows if r.get("prediction_type") == "patch"]
    compile_flags = [1.0 if r.get("compile_success") else 0.0
                     for r in scoring_rows if r.get("compile_success") is not None]
    llm_status_counts = Counter(r.get("llm_judge", {}).get("status", "skipped") for r in scoring_rows)
    token_not_found_count = sum(1 for r in scoring_rows if r.get("token_record_status") == "not_found")
    token_not_found_count_all = sum(1 for r in results if r.get("token_record_status") == "not_found")
    llm_success_count = sum(1 for r in scoring_rows if r.get("llm_judge", {}).get("status") == "success")
    llm_repaired_count = sum(
        1
        for r in scoring_rows
        if r.get("llm_judge", {}).get("status") == "success"
        and bool(r.get("llm_judge", {}).get("judge_output_repaired", False))
    )
    checker_skipped_counts = Counter()
    case_with_any_skips_count = 0
    required_unverifiable_case_count = 0
    for r in scoring_rows:
        skipped_keys = list(r.get("skipped_checker_keys", []) or [])
        if skipped_keys:
            case_with_any_skips_count += 1
            checker_skipped_counts.update(skipped_keys)
        if r.get("required_unverifiable_checks"):
            required_unverifiable_case_count += 1

    by_task: Dict[str, List[Dict]] = defaultdict(list)
    by_diff: Dict[str, List[Dict]] = defaultdict(list)
    by_repo: Dict[str, List[Dict]] = defaultdict(list)
    for r in scoring_rows:
        by_task[r.get("task_type",   "?")].append(r)
        by_diff[r.get("difficulty",  "?")].append(r)
        by_repo[r.get("source_repo", "?")].append(r)

    def _group_stats(gd: Dict[str, List[Dict]]) -> Dict:
        grouped = {}
        for k, v in sorted(gd.items()):
            payload = {
                "count":                 len(v),
                "avg_completion":        _avg([r.get("completion") for r in v if r.get("completion") is not None]),
                "avg_interaction_cost":  _avg([r.get("interaction_cost") for r in v if r.get("interaction_cost") is not None]),
            }
            avg_rules_completion = _avg([(r.get("legacy_compatibility") or {}).get("rules_completion") for r in v])
            if avg_rules_completion is not None:
                payload.setdefault("legacy_compatibility_summary", {})["avg_rules_completion"] = avg_rules_completion
            grouped[k] = payload
        return grouped

    invalid_stage_counts = Counter(str(r.get("invalid_stage") or "unknown") for r in invalid_rows)
    invalid_code_counts = Counter(str(r.get("invalid_code") or "unknown") for r in invalid_rows)
    invalid_reason_counts = Counter()
    for row in invalid_rows:
        for reason in row.get("invalid_reasons", []) or []:
            reason_str = str(reason).strip()
            if reason_str:
                invalid_reason_counts[reason_str] += 1

    summary = {
        "total_cases":               n,
        "scored_case_count":         n_valid,
        "excluded_case_count":       n - n_valid,
        "valid_case_count":          n_valid,
        "invalid_case_count":        n - n_valid,
        "valid_coverage":            round(n_valid / n, 4),
        "all_valid":                 n_valid == n,
        "invalid_reasons":           [r.get("invalid_reasons", []) for r in invalid_rows],
        "invalid_breakdown": {
            "by_stage": dict(invalid_stage_counts),
            "by_code": dict(invalid_code_counts),
            "by_reason": dict(invalid_reason_counts),
        },
        "avg_completion":            _avg(completions),
        "avg_completion_all_cases":  _avg(completions),
        "avg_interaction_cost":      _avg(interaction_costs),
        "avg_interaction_cost_all_cases": _avg(interaction_costs_all),
        "token_not_found_count":     token_not_found_count,
        "token_not_found_count_all_cases": token_not_found_count_all,
        "apply_rate":                _avg(apply_flags) if apply_flags else None,
        "compile_success_rate":      _avg(compile_flags) if compile_flags else None,
        "needs_llm_judge_count":     sum(1 for r in results if r.get("llm_judge", {}).get("requested")),
        "llm_judge_status_counts":   dict(llm_status_counts),
        "llm_judge_repaired_count":  llm_repaired_count,
        "case_with_any_skips_count": case_with_any_skips_count,
        "checker_skipped_counts":    dict(checker_skipped_counts),
        "required_unverifiable_case_count": required_unverifiable_case_count,
        "by_task_type":              _group_stats(by_task),
        "by_difficulty":             _group_stats(by_diff),
        "by_source_repo":            _group_stats(by_repo),
    }
    summary["llm_judge_repaired_rate"] = round(llm_repaired_count / llm_success_count, 4) if llm_success_count else None
    avg_rules_completion = _avg([(r.get("legacy_compatibility") or {}).get("rules_completion") for r in scoring_rows])
    if avg_rules_completion is not None:
        summary.setdefault("legacy_compatibility_summary", {})["avg_rules_completion"] = avg_rules_completion
    avg_llm_judge_score = _avg(llm_scores)
    if avg_llm_judge_score is not None:
        summary.setdefault("legacy_compatibility_summary", {})["avg_llm_judge_score"] = avg_llm_judge_score
    summary.update(_tree_summarize_node_results(results))
    return summary


def exit_code_for_summary(summary: Dict[str, Any]) -> int:
    invalid_case_count = int(summary.get("invalid_case_count", 0) or 0)
    if invalid_case_count > 0:
        return 2
    return 0


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    ensure_runtime_role("evaluator")
    parser = argparse.ArgumentParser(
        description="TexAgent Content Generation benchmark evaluator",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--cases",
        default=str(
            Path(__file__).resolve().parents[2]
            / "dataset/content_generation/content_generation_runtime_cases.jsonl"
        ),
        help="Path to cases JSONL file.",
    )
    parser.add_argument(
        "--predictions",
        default=None,
        help=(
            "Path to predictions JSON file.  "
            'Format: {"case_id": {"output_type": "patch|latex_snippet", "content": "..."}}'
        ),
    )
    parser.add_argument(
        "--output",
        default="content_generation_eval_results.json",
        help="Path for evaluation results JSON output.",
    )
    parser.add_argument(
        "--work-dir",
        default=None,
        help="Base directory for isolated workspace copies (default: auto temp dir).",
    )
    parser.add_argument(
        "--keep-workdir",
        action="store_true",
        help="Keep workspace after evaluation (useful for debugging).",
    )
    parser.add_argument(
        "--no-latex",
        action="store_true",
        help="Skip all LaTeX compilation steps.",
    )
    parser.add_argument(
        "--llm-judge-mode",
        choices=["auto", "on", "off"],
        default="auto",
        help="How to use the CG LLM judge: auto=shared judging default path, on=force shared judging, off=skip shared judging.",
    )
    parser.add_argument(
        "--llm-judge-model",
        default="gpt-4o-mini-2024-07-18",
        help="Model used by the optional CG LLM judge.",
    )
    parser.add_argument(
        "--llm-judge-api-base",
        default=None,
        help="Optional API base URL for the CG LLM judge.",
    )
    parser.add_argument(
        "--llm-judge-api-key-env",
        default="OPENAI_API_KEY",
        help="Environment variable name that stores the API key for the CG LLM judge.",
    )
    parser.add_argument(
        "--llm-judge-backend",
        choices=["api", "codex"],
        default="codex",
        help="Backend used by the CG LLM judge.",
    )
    parser.add_argument(
        "--llm-judge-codex-bin",
        default="codex",
        help="Path to codex binary when --llm-judge-backend=codex.",
    )
    parser.add_argument(
        "--llm-judge-codex-workdir",
        default=None,
        help="Working directory for codex judge backend (defaults to current directory).",
    )
    parser.add_argument(
        "--llm-judge-codex-model-provider",
        default=None,
        help="Optional codex model provider override (for example: rehdasu).",
    )
    parser.add_argument(
        "--llm-judge-timeout",
        type=int,
        default=60,
        help="Timeout in seconds for one CG LLM judge request.",
    )
    parser.add_argument(
        "--allow-missing-llm-judge-for-reference-smoke",
        action="store_true",
        help=(
            "Permit script+LLM CG cases to be structurally smoke-tested with "
            "--llm-judge-mode=off. Intended only for reference-diff smoke gates."
        ),
    )
    parser.add_argument(
        "--case-ids",
        nargs="*",
        default=None,
        metavar="ID",
        help="Evaluate only the listed case IDs.",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug-level logging.",
    )

    args = parser.parse_args()

    global log
    log = _setup_logging(args.verbose)

    log.info(f"TexAgent CG Evaluator  v{VERSION}")
    log.info(
        f"LaTeX: {'available (' + _LATEX_BIN + ')' if LATEX_AVAILABLE else 'NOT FOUND'}"
    )

    # ── Load data ─────────────────────────────────────────────────────────
    cases       = load_cases(args.cases)
    predictions = load_predictions(args.predictions)

    if args.case_ids:
        cases = [c for c in cases if c["case_id"] in set(args.case_ids)]
        log.info(f"Filtered to {len(cases)} case(s).")

    # ── Work directory ────────────────────────────────────────────────────
    own_tmpdir = args.work_dir is None
    work_dir = args.work_dir or tempfile.mkdtemp(prefix="texagent_eval_")
    log.info(f"Work dir: {work_dir}")

    # ── Evaluate ──────────────────────────────────────────────────────────
    all_results: List[Dict] = []
    for case in cases:
        cid = case["case_id"]
        try:
            result = evaluate_case(
                case      = case,
                pred_raw  = predictions.get(cid),
                work_dir  = work_dir,
                no_latex  = args.no_latex or not LATEX_AVAILABLE,
                llm_judge_mode=args.llm_judge_mode,
                llm_judge_model=args.llm_judge_model,
                llm_judge_api_base=args.llm_judge_api_base,
                llm_judge_api_key_env=args.llm_judge_api_key_env,
                llm_judge_backend=args.llm_judge_backend,
                llm_judge_codex_bin=args.llm_judge_codex_bin,
                llm_judge_codex_workdir=args.llm_judge_codex_workdir,
                llm_judge_codex_model_provider=args.llm_judge_codex_model_provider,
                llm_judge_timeout=args.llm_judge_timeout,
                allow_missing_llm_judge_for_reference_smoke=args.allow_missing_llm_judge_for_reference_smoke,
            )
        except Exception as exc:
            log.error(f"[{cid}] Unexpected error: {exc}", exc_info=args.verbose)
            result = _attach_invalid_metadata(
                {
                    "case_id":             cid,
                    "task_type":           case.get("input", {}).get("task_type", "?"),
                    "difficulty":          case.get("difficulty", "?"),
                    "source_repo":         case.get("source_repo", ""),
                    "completion":          0.0,
                    "rules_completion":    None,
                    "raw_rules_completion": None,
                    "checker_skip_count": 0,
                    "skipped_checker_keys": [],
                    "required_unverifiable_checks": [],
                    "interaction_cost":    1.0,
                    "precision_penalty":   1.0,
                    "overall_score":       0.0,
                    "apply_success":       False,
                    "compile_success":     None,
                    "checker_results":     {},
                    "completion_breakdown": {"source": "error"},
                    "llm_judge":           {"requested": False, "status": "error", "reason": str(exc)},
                    "notes":               [f"Evaluation exception: {exc}"],
                },
                valid=False,
                invalid_stage="evaluator",
                invalid_code=f"evaluation_exception:{type(exc).__name__}",
                invalid_reasons=[f"evaluation_exception:{type(exc).__name__}", str(exc)],
                runtime_status_snapshot={
                    "prediction_present": isinstance(predictions.get(cid), dict),
                    "prediction_status": (
                        str((predictions.get(cid) or {}).get("status", "") or "").strip().lower()
                        if isinstance(predictions.get(cid), dict)
                        else "missing"
                    ),
                    "workspace_source": "error",
                    "apply_success": False,
                    "llm_judge_status": "error",
                },
        )
        all_results.append(result)
        rules_value = (result.get("legacy_compatibility") or {}).get("rules_completion")
        rules_text = "n/a" if rules_value is None else f"{rules_value:.3f}"
        log.info(
            f"[{cid}]  completion={_fmt_float(result.get('completion'))}  "
            f"debug_rules={rules_text}  "
            f"interaction_cost={_fmt_float(result.get('interaction_cost'))}  "
            f"llm={result.get('llm_judge', {}).get('status', 'skipped')}"
        )

    # ── Cleanup ───────────────────────────────────────────────────────────
    if own_tmpdir and not args.keep_workdir:
        log.info(f"Removing temp work dir: {work_dir}")
        shutil.rmtree(work_dir, ignore_errors=True)
    elif args.keep_workdir:
        log.info(f"Work dir preserved: {work_dir}")

    # ── Summary & output ──────────────────────────────────────────────────
    summary = summarize_results(all_results)

    output_payload = {
        "meta": {
            "evaluator_version":   VERSION,
            "timestamp":           datetime.now(timezone.utc).isoformat(),
            "cases_file":          args.cases,
            "predictions_file":    args.predictions,
            "total_cases":         len(all_results),
            "latex_available":     LATEX_AVAILABLE,
            "no_latex_mode":       args.no_latex or not LATEX_AVAILABLE,
            "llm_judge_mode":      args.llm_judge_mode,
            "llm_judge_model":     args.llm_judge_model,
            "llm_judge_api_key_env": args.llm_judge_api_key_env,
            "llm_judge_backend": args.llm_judge_backend,
            "llm_judge_codex_model_provider": args.llm_judge_codex_model_provider,
        },
        "summary": summary,
        "results": all_results,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(output_payload, fh, ensure_ascii=False, indent=2, default=str)

    log.info(f"Results written → {out_path}")

    # ── Console summary ───────────────────────────────────────────────────
    sep = "=" * 62
    print(f"\n{sep}")
    print(f"  TexAgent Content Generation Eval  ({summary['total_cases']} cases)")
    print(sep)
    print(f"  avg_completion        : {summary['avg_completion']}")
    print(f"  avg_interaction_cost  : {summary['avg_interaction_cost']}")
    debug_summary = summary.get("legacy_compatibility_summary") or {}
    if debug_summary.get("avg_rules_completion") is not None:
        print(f"  debug_avg_rules       : {debug_summary.get('avg_rules_completion')}")
    if debug_summary.get("avg_llm_judge_score") is not None:
        print(f"  debug_avg_llm_judge   : {debug_summary.get('avg_llm_judge_score')}")
    print(f"  invalid_case_count    : {summary.get('invalid_case_count')}")
    if summary.get("apply_rate") is not None:
        print(f"  patch_apply_rate      : {summary['apply_rate']}")
    if summary.get("compile_success_rate") is not None:
        print(f"  compile_success_rate  : {summary['compile_success_rate']}")
    print(f"  needs_llm_judge       : {summary.get('needs_llm_judge_count')}")
    print(f"  llm_judge_statuses    : {summary.get('llm_judge_status_counts')}")
    print(f"  llm_judge_repaired    : {summary.get('llm_judge_repaired_count')}")
    if summary.get("llm_judge_repaired_rate") is not None:
        print(f"  llm_judge_repaired_rt : {summary.get('llm_judge_repaired_rate')}")
    print(sep)
    for k, v in summary.get("by_task_type", {}).items():
        line = (
            f"  {k:3s}  n={v['count']:3d}  "
            f"completion={v['avg_completion']}  "
            f"interaction_cost={v['avg_interaction_cost']}  "
        )
        debug_group = v.get("legacy_compatibility_summary") or {}
        if debug_group.get("avg_rules_completion") is not None:
            line += f"  debug_rules={debug_group['avg_rules_completion']}"
        print(line)

    exit_code = exit_code_for_summary(summary)
    if exit_code != 0:
        log.error(
            "Invalid content-generation cases detected: invalid_case_count=%s",
            summary.get("invalid_case_count", 0),
        )
        raise SystemExit(exit_code)
    print(sep)
    for k, v in summary.get("by_difficulty", {}).items():
        line = (
            f"  {k:3s}  n={v['count']:3d}  "
            f"completion={v['avg_completion']}  "
            f"interaction_cost={v['avg_interaction_cost']}  "
        )
        debug_group = v.get("legacy_compatibility_summary") or {}
        if debug_group.get("avg_rules_completion") is not None:
            line += f"  debug_rules={debug_group['avg_rules_completion']}"
        print(line)
    print(f"{sep}\n")


if __name__ == "__main__":
    main()
