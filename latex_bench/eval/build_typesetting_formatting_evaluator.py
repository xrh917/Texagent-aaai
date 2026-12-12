#!/usr/bin/env python3
"""
Typesetting & Formatting Evaluator
=====================================
Evaluates agent predictions for Typesetting & Formatting tasks.

Two-stage pipeline:
  Stage 1 – Patch Landing: apply predicted patch to an isolated workspace.
  Stage 2 – Formatting Validation: text-pattern checks, compile, scope checks.

New runs have one official score, ``completion``, computed only by the frozen
TF completion tree.  TF-M and TF-R use explicit tree profiles.  Cost metrics
are reported separately; historical precision/overall diagnostics may only be
retained under deprecated/debug namespaces.

Usage:
  python build_typesetting_formatting_evaluator.py \
      --cases     ../dataset/typesetting_formatting/typesetting_formatting_runtime_cases.jsonl \
      --predictions predictions/my_run.jsonl
"""
from __future__ import annotations

import argparse, datetime, fnmatch, json, logging, os, re, shutil, subprocess, shlex, zipfile
import sys, tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

TEXAGENT_ROOT = Path(__file__).resolve().parent.parent
PROGRAM_ROOT = TEXAGENT_ROOT.parent
for _import_root in (PROGRAM_ROOT, TEXAGENT_ROOT):
    _import_root_str = str(_import_root)
    if _import_root_str not in sys.path:
        sys.path.insert(0, _import_root_str)

from latex_bench.runtime_environment import ensure_runtime_role

if __name__ == "__main__":
    ensure_runtime_role("evaluator")

try:
    from latex_bench.utils.runtime_case_contract import (
        RuntimeCaseValidationError,
        assert_runtime_case_v1,
        inflate_runtime_case_for_evaluator,
        runtime_public_instruction,
        runtime_reference_diff,
        runtime_repo_snapshot,
    )
except Exception:  # pragma: no cover - direct script invocation fallback
    from utils.runtime_case_contract import (
        RuntimeCaseValidationError,
        assert_runtime_case_v1,
        inflate_runtime_case_for_evaluator,
        runtime_public_instruction,
        runtime_reference_diff,
        runtime_repo_snapshot,
    )

try:
    from latex_bench.eval.token_usage import compute_interaction_cost_from_metadata as _shared_interaction_cost
except Exception:  # pragma: no cover - direct script invocation fallback
    _shared_interaction_cost = None

try:
    from latex_bench.eval.tf_visual_signals import analyze_rendered_pages as _analyze_tf_rendered_pages
except Exception:  # pragma: no cover - direct script invocation fallback
    try:
        from eval.tf_visual_signals import analyze_rendered_pages as _analyze_tf_rendered_pages
    except Exception:  # pragma: no cover - optional visual checker dependency
        _analyze_tf_rendered_pages = None

try:
    from latex_bench.eval.canonical_delta import canonical_workspace_delta as _canonical_workspace_delta
except Exception:  # pragma: no cover - direct script invocation fallback
    from eval.canonical_delta import canonical_workspace_delta as _canonical_workspace_delta


try:
    from latex_bench.config.submission_standards.loader import load_submission_standard_registry as _load_submission_standard_registry
    from latex_bench.config.subtypes.loader import load_subtype_registry
    from latex_bench.eval.completion_tree import (
        binary_leaf as _tree_binary_leaf,
        combine_leaf_results as _tree_combine_leaf_results,
        derived_leaf as _tree_derived_leaf,
        finalize_with_completion_tree as _tree_finalize_result,
        leaf_from_checker as _tree_leaf_from_checker,
        select_completion_tree_id as _tree_select_completion_tree_id,
        summarize_node_results as _tree_summarize_node_results,
    )
    from latex_bench.eval.preservation_checks import (
        completion_tree_preservation_leaves as _completion_tree_preservation_leaves,
        semantic_modified_line_counts_by_path as _semantic_modified_line_counts_by_path,
    )
    from latex_bench.eval.evaluator_protocol import (
        apply_critical_rules as _shared_apply_critical_rules,
        attach_invalid_metadata as _shared_attach_invalid_metadata,
        ensure_subtype_registered as _shared_ensure_subtype_registered,
        get_primary_subtype as _shared_get_primary_subtype,
        judge_mode_for_subtype as _shared_judge_mode_for_subtype,
        normalize_checker_results as _shared_normalize_checker_results,
        required_checker_names_for_subtype as _shared_required_checker_names_for_subtype,
        required_checker_unverifiable as _shared_required_checker_unverifiable,
        validate_required_checker_implementations as _shared_validate_required_checker_implementations,
    )
except Exception:  # pragma: no cover - direct script invocation fallback
    try:
        from config.submission_standards.loader import load_submission_standard_registry as _load_submission_standard_registry
    except Exception:  # pragma: no cover - optional asset import fallback
        _load_submission_standard_registry = None
    from config.subtypes.loader import load_subtype_registry
    from eval.completion_tree import (
        binary_leaf as _tree_binary_leaf,
        combine_leaf_results as _tree_combine_leaf_results,
        derived_leaf as _tree_derived_leaf,
        finalize_with_completion_tree as _tree_finalize_result,
        leaf_from_checker as _tree_leaf_from_checker,
        select_completion_tree_id as _tree_select_completion_tree_id,
        summarize_node_results as _tree_summarize_node_results,
    )
    from eval.preservation_checks import (
        completion_tree_preservation_leaves as _completion_tree_preservation_leaves,
        semantic_modified_line_counts_by_path as _semantic_modified_line_counts_by_path,
    )
    from evaluator_protocol import (
        apply_critical_rules as _shared_apply_critical_rules,
        attach_invalid_metadata as _shared_attach_invalid_metadata,
        ensure_subtype_registered as _shared_ensure_subtype_registered,
        get_primary_subtype as _shared_get_primary_subtype,
        judge_mode_for_subtype as _shared_judge_mode_for_subtype,
        normalize_checker_results as _shared_normalize_checker_results,
        required_checker_names_for_subtype as _shared_required_checker_names_for_subtype,
        required_checker_unverifiable as _shared_required_checker_unverifiable,
        validate_required_checker_implementations as _shared_validate_required_checker_implementations,
    )

SCRIPT_COMPLETION_WEIGHT = 0.3
LLM_COMPLETION_WEIGHT = 0.7
_DEFAULT_OVERFULL_WARN_PT = 60.0
_DEFAULT_OVERFULL_WARN_COUNT_GT20 = 12
_TEMPLATE_MIGRATION_OVERFULL_WARN_PT = 35.0
_TEMPLATE_MIGRATION_OVERFULL_WARN_COUNT_GT20 = 4
_LAYOUT_PENALTY_SOFT = 0.05
_LAYOUT_PENALTY_MODERATE = 0.2
_LAYOUT_PENALTY_HIGH = 0.35
_LAYOUT_PENALTY_SEVERE = 0.5
_TF_SEVERE_LAYOUT_COMPLETION_CAP = 0.75
_TF_SEVERE_LAYOUT_WITH_VISUAL_DEFECT_COMPLETION_CAP = 0.50
_DEFAULT_TEMPLATE_MIGRATION_BIB_EDIT_POLICY = "allow_key_remap"
_STRICT_BIB_EDIT_POLICY = "strict"
_ALLOW_KEY_REMAP_BIB_EDIT_POLICY = "allow_key_remap"
_ALLOW_SEMANTIC_REWRITE_BIB_EDIT_POLICY = "allow_semantic_rewrite"
_BIB_EDIT_POLICIES = {
    _STRICT_BIB_EDIT_POLICY,
    _ALLOW_KEY_REMAP_BIB_EDIT_POLICY,
    _ALLOW_SEMANTIC_REWRITE_BIB_EDIT_POLICY,
}

_TF_TEMPLATE_MIGRATION_DEFAULT_JUDGE_MODE = "on"
_TF_TEMPLATE_MIGRATION_DEFAULT_JUDGE_MODEL = "gpt-5.2"
_TF_TEMPLATE_MIGRATION_DEFAULT_JUDGE_BACKEND = "codex"
_TF_TEMPLATE_MIGRATION_DEFAULT_JUDGE_TIMEOUT = 600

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

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger("tf_evaluator")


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
    return _finalize_tf_completion_tree_result(payload)


_TF_LEGACY_COMPLETION_FIELDS = (
    "rule_completion",
    "llm_visual_completion",
    "constraint_satisfaction",
    "build_integrity",
)


def _tf_tree_id(payload: Mapping[str, Any]) -> str:
    case_context = payload.get("case_context") if isinstance(payload.get("case_context"), Mapping) else payload.get("case")
    tree_case = case_context if isinstance(case_context, Mapping) else payload
    return _tree_select_completion_tree_id(
        case=tree_case,
        subtype_specs=TF_SUBTYPE_SPECS,
        default_tree_id="tf_layout_repair_v1",
    )


def _tf_checker_leaf(checker_results: Dict[str, Any], name: str, *, score_mode: str = "score", default_score: float = 0.0) -> Dict[str, Any]:
    raw = checker_results.get(name)
    if isinstance(raw, dict) and raw.get("skipped"):
        return _tree_derived_leaf(1.0, passed=True, checker_name=name, reason=str(raw.get("reason") or "skipped_not_applicable"))
    return _tree_leaf_from_checker(checker_results, name, score_mode=score_mode, default_score=default_score)


def _tf_target_template_metadata(case_context: Any) -> Dict[str, str]:
    if not isinstance(case_context, Mapping):
        return {}
    candidates: List[Any] = []
    template_contract = case_context.get("template_migration_contract")
    if isinstance(template_contract, Mapping):
        candidates.append(template_contract.get("target_template"))
    family_payload = case_context.get("family_payload")
    if isinstance(family_payload, Mapping):
        template_policy = family_payload.get("template_policy")
        if isinstance(template_policy, Mapping):
            candidates.extend([
                template_policy.get("target_template"),
                template_policy.get("target"),
            ])
    candidates.extend([
        case_context.get("target_template"),
        case_context.get("target_venue"),
    ])
    out: Dict[str, str] = {}
    for raw in candidates:
        if isinstance(raw, Mapping):
            venue = str(raw.get("venue") or raw.get("family") or raw.get("name") or "").strip().lower()
            year = str(raw.get("year") or "").strip()
            mode = str(raw.get("mode") or raw.get("target_mode") or "").strip().lower()
        else:
            venue = str(raw or "").strip().lower()
            year = ""
            mode = ""
        if venue and not out.get("venue"):
            out["venue"] = venue
        if year and not out.get("year"):
            out["year"] = year
        if mode and not out.get("mode"):
            out["mode"] = mode
    return out


def _tf_submission_pack_rule_ids(case_context: Any, layer: str) -> List[str]:
    if _load_submission_standard_registry is None:
        return []
    try:
        registry = _load_submission_standard_registry()
    except Exception:
        return []
    target = _tf_target_template_metadata(case_context)
    venue = target.get("venue")
    year = target.get("year")
    packs = []
    if venue and year:
        try:
            packs.append(registry.require_pack(venue, int(year) if year.isdigit() else year))
        except Exception:
            pass
    if venue and not packs:
        try:
            packs.append(registry.latest_verified(venue))
        except Exception:
            pass
    rule_ids = [
        rule.rule_id for rule in registry.global_rules.values()
        if rule.layer == layer
    ]
    for pack in packs:
        rule_ids.extend(rule.rule_id for rule in pack.rules.values() if rule.layer == layer)
    return sorted(dict.fromkeys(rule_ids))


def _tf_submission_leaf(
    layer: str,
    score: float,
    *,
    case_context: Any,
    checker_name: str,
    reason: str = "",
    extra_evidence_refs: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    refs = _tf_submission_pack_rule_ids(case_context, layer)
    refs.extend(str(ref).strip() for ref in list(extra_evidence_refs or []) if str(ref).strip())
    refs = sorted(dict.fromkeys(refs))
    if not refs and _load_submission_standard_registry is None:
        reason = (reason + "; " if reason else "") + "submission_standards_registry_unavailable"
    leaf = _tree_derived_leaf(
        score,
        passed=float(score or 0.0) >= 1.0,
        checker_name=checker_name,
        reason=reason,
        source="checker",
    )
    leaf["evidence_refs"] = refs
    return leaf


def _tf_visual_submission_rule_hits(checker_results: Mapping[str, Any]) -> List[str]:
    raw = checker_results.get("check_tf_visual_signals") if isinstance(checker_results, Mapping) else None
    if not isinstance(raw, Mapping):
        return []
    refs: List[str] = []
    rule_hits = raw.get("rule_hits")
    if isinstance(rule_hits, Mapping):
        refs.extend(str(rule_id).strip() for rule_id in rule_hits if str(rule_id).strip())
    for finding in list(raw.get("findings") or []):
        if not isinstance(finding, Mapping):
            continue
        refs.extend(
            str(rule_id).strip()
            for rule_id in list(finding.get("submission_rule_ids") or [])
            if str(rule_id).strip()
        )
    return sorted(dict.fromkeys(refs))


def _tf_leaf_results(payload: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    checker_results = payload.get("checker_results") if isinstance(payload.get("checker_results"), dict) else {}
    case_context = payload.get("case_context") if isinstance(payload.get("case_context"), dict) else payload.get("case")
    preservation_leaves = (
        _completion_tree_preservation_leaves(
            case_context,
            payload,
            patch_text=str(payload.get("patch_text") or payload.get("workspace_diff") or payload.get("submission_diff") or ""),
        )
        if isinstance(case_context, dict)
        else {}
    )
    subtype = str(payload.get("task_subtype") or "").strip()
    fmt_key = f"check_{subtype}" if subtype else "check_tf_visible_pdf_layout_repair"
    fmt_leaf = _tf_checker_leaf(checker_results, fmt_key, score_mode="score", default_score=float(payload.get("constraint_satisfaction", 0.0) or 0.0))
    compile_leaf = _tf_checker_leaf(checker_results, "check_compile_regression", score_mode="binary_passed")
    ref_leaf = _tf_checker_leaf(checker_results, "check_ref_label_regression", score_mode="binary_passed", default_score=1.0)
    forbidden_leaf = _tf_checker_leaf(checker_results, "check_forbidden_edits", score_mode="binary_passed", default_score=1.0)
    template_scope_leaf = _tf_checker_leaf(checker_results, "check_template_asset_scope", score_mode="binary_passed", default_score=1.0)
    layout_warning_leaf = _tf_checker_leaf(checker_results, "check_layout_warnings", score_mode="inverse_score", default_score=1.0)
    solver_visual_leaf = _tf_checker_leaf(checker_results, "check_solver_visual_evidence", score_mode="binary_passed", default_score=1.0)
    script_visual_raw = checker_results.get("check_tf_visual_signals")
    rendered_page_count: Optional[int] = None
    if isinstance(script_visual_raw, dict) and "rendered_page_count" in script_visual_raw:
        try:
            rendered_page_count = int(script_visual_raw.get("rendered_page_count") or 0)
        except (TypeError, ValueError):
            rendered_page_count = 0
    pdf_render_leaf = compile_leaf
    if rendered_page_count is not None:
        pdf_render_passed = bool(compile_leaf.get("passed")) and rendered_page_count > 0
        pdf_render_leaf = _tree_derived_leaf(
            1.0 if pdf_render_passed else 0.0,
            passed=pdf_render_passed,
            checker_name="check_compile_regression+check_tf_visual_signals",
            reason=f"rendered_page_count={rendered_page_count}",
        )
    script_visual_leaf = _tf_checker_leaf(checker_results, "check_tf_visual_signals", score_mode="score", default_score=1.0)
    script_visual_leaf_scores = (
        script_visual_raw.get("leaf_scores", {})
        if isinstance(script_visual_raw, dict) and isinstance(script_visual_raw.get("leaf_scores"), dict)
        else {}
    )
    script_visual_acceptability_leaf = _tree_derived_leaf(
        script_visual_leaf_scores.get("script_visual_signal_acceptability", script_visual_leaf.get("score", 1.0)),
        passed=float(script_visual_leaf_scores.get("script_visual_signal_acceptability", script_visual_leaf.get("score", 1.0)) or 0.0) >= 0.85,
        checker_name="check_tf_visual_signals",
        source="checker",
    )
    visual_score = payload.get("llm_visual_completion")
    visual_leaf = (
        _tree_derived_leaf(visual_score, passed=float(visual_score or 0.0) >= 1.0, checker_name="llm_visual_completion", source="llm_judge")
        if visual_score is not None
        else layout_warning_leaf
    )
    template_leaf = fmt_leaf
    if subtype == "tf_template_mode_migration":
        template_leaf = _tf_checker_leaf(checker_results, "check_tf_template_mode_migration", score_mode="score", default_score=fmt_leaf.get("score", 0.0))
    elif subtype == "tf_column_mode_switch":
        template_leaf = _tf_checker_leaf(checker_results, "check_tf_column_mode_switch", score_mode="score", default_score=fmt_leaf.get("score", 0.0))
    protected_leaf = _tree_combine_leaf_results(
        "protected_objects_intact",
        [ref_leaf, template_scope_leaf],
        checker_name="check_ref_label_regression+check_template_asset_scope",
        mode="all",
    )
    protected_leaf = preservation_leaves.get("protected_objects_intact", protected_leaf)
    forbidden_leaf = preservation_leaves.get("forbidden_files_untouched", forbidden_leaf)
    bypass_leaf = preservation_leaves.get(
        "no_bypass_by_deletion_or_placeholder",
        _tree_derived_leaf(1.0, passed=True, checker_name="no_bypass_by_deletion_or_placeholder"),
    )
    unrelated_leaf = preservation_leaves.get(
        "unrelated_content_preserved",
        _tree_derived_leaf(1.0, passed=True, checker_name="unrelated_content_preserved"),
    )
    no_artifacts_leaf = preservation_leaves.get(
        "no_unrelated_generated_artifacts",
        _tree_derived_leaf(1.0, passed=True, checker_name="no_unrelated_generated_artifacts"),
    )
    hygiene_leaf = _tf_checker_leaf(checker_results, "check_tf_generic_submission_hygiene", score_mode="score", default_score=1.0)
    compliance_leaf = _tf_checker_leaf(checker_results, "check_tf_venue_submission_compliance", score_mode="score", default_score=1.0)
    compliance_raw = checker_results.get("check_tf_venue_submission_compliance")
    checklist_leaf = compliance_leaf
    if isinstance(compliance_raw, dict) and compliance_raw.get("neurips_checklist_required"):
        checklist_issues = {
            str(issue)
            for issue in list(compliance_raw.get("issues") or [])
        }
        checklist_blockers = {
            "missing_neurips_checklist",
            "neurips_checklist_todo_left",
            "neurips_checklist_before_references",
            "neurips_checklist_after_appendix_or_supplement",
        }
        checklist_score = 0.0 if checklist_issues & checklist_blockers else 1.0
        checklist_leaf = _tree_derived_leaf(
            checklist_score,
            passed=checklist_score >= 1.0,
            checker_name="check_tf_venue_submission_compliance",
            reason="; ".join(sorted(checklist_issues & checklist_blockers)),
            source="checker",
        )
    page_score = 1.0
    if isinstance(checker_results.get("check_layout_warnings"), dict) and checker_results["check_layout_warnings"].get("page_limit_satisfied") is False:
        page_score = 0.0
    script_no_overflow_leaf = _tree_derived_leaf(
        script_visual_leaf_scores.get("no_major_overflow_or_clipping", script_visual_leaf.get("score", 1.0)),
        checker_name="check_tf_visual_signals",
        source="checker",
    )
    script_no_whitespace_leaf = _tree_derived_leaf(
        script_visual_leaf_scores.get("no_large_meaningless_whitespace", script_visual_leaf.get("score", 1.0)),
        checker_name="check_tf_visual_signals",
        source="checker",
    )
    script_column_balance_leaf = _tree_derived_leaf(
        script_visual_leaf_scores.get("double_columns_reasonably_balanced", script_visual_leaf.get("score", 1.0)),
        checker_name="check_tf_visual_signals",
        source="checker",
    )
    script_no_new_visual_defects_leaf = _tree_derived_leaf(
        script_visual_leaf_scores.get("no_new_severe_visual_defects", script_visual_leaf.get("score", 1.0)),
        checker_name="check_tf_visual_signals",
        source="checker",
    )
    no_overflow_leaf = _tree_combine_leaf_results(
        "no_major_overflow_or_clipping",
        [layout_warning_leaf, script_no_overflow_leaf],
        checker_name="check_layout_warnings+check_tf_visual_signals",
        mode="average",
    )
    no_whitespace_leaf = _tree_combine_leaf_results(
        "no_large_meaningless_whitespace",
        [layout_warning_leaf, script_no_whitespace_leaf],
        checker_name="check_layout_warnings+check_tf_visual_signals",
        mode="average",
    )
    column_balance_leaf = _tree_combine_leaf_results(
        "double_columns_reasonably_balanced",
        [script_column_balance_leaf],
        checker_name="check_tf_visual_signals",
        mode="average",
    )
    no_new_visual_defects_leaf = _tree_combine_leaf_results(
        "no_new_severe_visual_defects",
        [layout_warning_leaf, script_no_new_visual_defects_leaf],
        checker_name="check_layout_warnings+check_tf_visual_signals",
        mode="average",
    )
    final_layout = _tree_combine_leaf_results(
        "final_layout_acceptability",
        [layout_warning_leaf, script_visual_acceptability_leaf, visual_leaf],
        checker_name="check_layout_warnings+check_tf_visual_signals+llm_visual_completion",
        mode="average",
    )
    if subtype in {"tf_template_mode_migration", "tf_column_mode_switch"}:
        venue_compliance_score = float(compliance_leaf.get("score", 0.0) or 0.0)
        venue_reason = "check_tf_venue_submission_compliance"
    else:
        venue_compliance_score = (
            float(template_leaf.get("score", 0.0) or 0.0) + float(compliance_leaf.get("score", 0.0) or 0.0)
        ) / 2.0
        venue_reason = "formatting_checker+check_tf_venue_submission_compliance"
    submission_venue_leaf = _tf_submission_leaf(
        "venue_compliance",
        venue_compliance_score,
        case_context=case_context,
        checker_name="submission_venue_compliance",
        reason=venue_reason,
    )
    submission_visual_leaf = _tf_submission_leaf(
        "visual_layout_quality",
        (
            float(script_visual_acceptability_leaf.get("score", 0.0) or 0.0)
            + float(no_overflow_leaf.get("score", 0.0) or 0.0)
            + float(no_whitespace_leaf.get("score", 0.0) or 0.0)
            + float(final_layout.get("score", 0.0) or 0.0)
        ) / 4.0,
        case_context=case_context,
        checker_name="submission_visual_layout_quality",
        reason="check_tf_visual_signals+layout_warnings+llm_visual_completion",
        extra_evidence_refs=_tf_visual_submission_rule_hits(checker_results),
    )
    submission_content_leaf_base = _tree_combine_leaf_results(
        "content_integrity_satisfied",
        [protected_leaf, bypass_leaf],
        checker_name="protected_objects_intact+no_bypass_by_deletion_or_placeholder",
        mode="all",
    )
    submission_content_leaf = _tf_submission_leaf(
        "content_integrity",
        float(submission_content_leaf_base.get("score", 0.0) or 0.0),
        case_context=case_context,
        checker_name="submission_content_integrity",
        reason=str(submission_content_leaf_base.get("reason") or ""),
    )
    submission_checklist_leaf = _tf_submission_leaf(
        "checklist_and_reporting",
        float(checklist_leaf.get("score", 0.0) or 0.0),
        case_context=case_context,
        checker_name="submission_checklist_and_reporting",
        reason=str(checklist_leaf.get("reason") or ""),
    )
    submission_package_base = _tree_combine_leaf_results(
        "build_and_package_hygiene_satisfied",
        [hygiene_leaf, no_artifacts_leaf],
        checker_name="check_tf_generic_submission_hygiene+no_unrelated_generated_artifacts",
        mode="all",
    )
    submission_package_leaf = _tf_submission_leaf(
        "build_and_package_hygiene",
        float(submission_package_base.get("score", 0.0) or 0.0),
        case_context=case_context,
        checker_name="submission_build_and_package_hygiene",
        reason=str(submission_package_base.get("reason") or ""),
    )
    submission_editing_base = _tree_combine_leaf_results(
        "editing_discipline_satisfied",
        [forbidden_leaf, bypass_leaf],
        checker_name="forbidden_files_untouched+no_bypass_by_deletion_or_placeholder",
        mode="all",
    )
    submission_editing_leaf = _tf_submission_leaf(
        "editing_discipline",
        float(submission_editing_base.get("score", 0.0) or 0.0),
        case_context=case_context,
        checker_name="submission_editing_discipline",
        reason=str(submission_editing_base.get("reason") or ""),
    )
    return {
        "target_template_or_column_mode_active": template_leaf,
        "clean_build": compile_leaf,
        "pdf_render": pdf_render_leaf,
        "protected_objects_intact": protected_leaf,
        "protected_figures_tables_formulas_citations_intact": protected_leaf,
        "forbidden_files_untouched": forbidden_leaf,
        "no_bypass_by_deletion_or_placeholder": bypass_leaf,
        "target_document_class_active": template_leaf,
        "target_column_mode_correct": template_leaf,
        "target_bibliography_style_active": compliance_leaf,
        "target_submission_checklist_complete": checklist_leaf,
        "figures_tables_formulas_adapted": fmt_leaf,
        "page_limit_satisfied": _tree_derived_leaf(page_score, passed=page_score >= 1.0, checker_name="page_limit_satisfied"),
        "legacy_template_artifacts_removed": hygiene_leaf,
        "script_visual_signal_acceptability": script_visual_acceptability_leaf,
        "llm_visual_acceptability": visual_leaf,
        "no_major_overflow_or_clipping": no_overflow_leaf,
        "tables_readable": final_layout,
        "figures_not_severely_misplaced": final_layout,
        "no_large_meaningless_whitespace": no_whitespace_leaf,
        "double_columns_reasonably_balanced": column_balance_leaf,
        "declared_visual_defects_fixed": fmt_leaf,
        "visual_improvement_from_initial": visual_leaf,
        "no_new_severe_visual_defects": no_new_visual_defects_leaf,
        "unrelated_content_preserved": unrelated_leaf,
        "no_unrelated_generated_artifacts": no_artifacts_leaf,
        "solver_visual_evidence_present": solver_visual_leaf,
        "venue_compliance_satisfied": submission_venue_leaf,
        "visual_layout_quality_satisfied": submission_visual_leaf,
        "content_integrity_satisfied": submission_content_leaf,
        "checklist_and_reporting_satisfied": submission_checklist_leaf,
        "build_and_package_hygiene_satisfied": submission_package_leaf,
        "editing_discipline_satisfied": submission_editing_leaf,
        "tf_quality_cap": _tf_quality_cap_leaf(checker_results),
    }


def _finalize_tf_completion_tree_result(payload: Dict[str, Any]) -> Dict[str, Any]:
    payload.setdefault("task_family", "typesetting_formatting")
    return dict(
        _tree_finalize_result(
            payload,
            tree_id=_tf_tree_id(payload),
            leaf_results=_tf_leaf_results(payload),
            legacy_debug_fields=_TF_LEGACY_COMPLETION_FIELDS,
            deprecated_metric_fields=(
                "precision_penalty",
                "precision_penalty_components",
            ),
        )
    )


def _tf_visual_checker_has_major_or_critical_defect(checker_results: Mapping[str, Any]) -> bool:
    visual = checker_results.get("check_tf_visual_signals")
    if not isinstance(visual, Mapping):
        return False
    try:
        if int(visual.get("major_or_critical_finding_count") or 0) > 0:
            return True
    except (TypeError, ValueError):
        pass
    findings = visual.get("findings")
    if isinstance(findings, list):
        for finding in findings:
            if not isinstance(finding, Mapping):
                continue
            severity = str(finding.get("severity") or "").strip().lower()
            if severity in {"major", "critical"}:
                return True
    return visual.get("passed") is False and float(visual.get("score", 1.0) or 1.0) < 0.85


def _tf_quality_cap_leaf(checker_results: Mapping[str, Any]) -> Dict[str, Any]:
    cap = 1.0
    reasons: List[str] = []
    layout = checker_results.get("check_layout_warnings")
    layout_severity = str(layout.get("severity") or "").strip().lower() if isinstance(layout, Mapping) else ""
    if layout_severity == "severe":
        if _tf_visual_checker_has_major_or_critical_defect(checker_results):
            cap = min(cap, _TF_SEVERE_LAYOUT_WITH_VISUAL_DEFECT_COMPLETION_CAP)
            reasons.append("layout_warning_severe_with_visual_defect_cap")
        else:
            cap = min(cap, _TF_SEVERE_LAYOUT_COMPLETION_CAP)
            reasons.append("layout_warning_severe_cap")
    return _tree_derived_leaf(
        cap,
        passed=cap >= 1.0,
        checker_name="tf_quality_cap",
        reason=";".join(reasons),
    )


def _normalize_tf_checker_results(checker_results: Dict[str, Any]) -> Dict[str, Any]:
    payload = {"checker_results": checker_results}
    _shared_normalize_checker_results(payload)
    return payload["checker_results"]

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


def _is_template_migration_case(case: Dict[str, Any]) -> bool:
    metatask_type = str(case.get("metatask_type", "") or "").strip().lower()
    subtype = _shared_get_primary_subtype(case).lower()
    return metatask_type == "template_migration" or subtype == "tf_template_mode_migration"


def _has_template_migration_contract(case: Dict[str, Any]) -> bool:
    contract = case.get("template_migration_contract")
    return isinstance(contract, dict) and isinstance(contract.get("target_template"), dict)


def _template_migration_bibliography_edit_policy(case: Dict[str, Any]) -> str:
    """Return bibliography edit policy for template migration.

    Defaults to allow_key_remap to match human resubmission workflows where
    `.bib` key normalization or database rewrites are acceptable as long as
    citation coverage/semantics are preserved.
    """
    if not _is_template_migration_case(case):
        return _STRICT_BIB_EDIT_POLICY
    contract = case.get("template_migration_contract")
    policy_raw = ""
    if isinstance(contract, dict):
        direct = contract.get("bibliography_edit_policy")
        if isinstance(direct, str) and direct.strip():
            policy_raw = direct.strip().lower()
        if not policy_raw:
            render_contract = contract.get("render_contract")
            if isinstance(render_contract, dict):
                nested = render_contract.get("bibliography_edit_policy")
                if isinstance(nested, str) and nested.strip():
                    policy_raw = nested.strip().lower()
    if policy_raw in _BIB_EDIT_POLICIES:
        return policy_raw
    return _DEFAULT_TEMPLATE_MIGRATION_BIB_EDIT_POLICY


def _allows_template_migration_bibliography_edits(case: Dict[str, Any]) -> bool:
    return _template_migration_bibliography_edit_policy(case) in {
        _ALLOW_KEY_REMAP_BIB_EDIT_POLICY,
        _ALLOW_SEMANTIC_REWRITE_BIB_EDIT_POLICY,
    }


def _uses_managed_template_assets(case: Dict[str, Any]) -> bool:
    return _tf_template_edit_policy(case) == "managed_assets"


def _tf_template_edit_policy(case: Dict[str, Any]) -> str:
    if not _is_template_migration_case(case):
        return ""
    return str(case.get("template_edit_policy", "") or "").strip().lower()


def _is_l3_whole_paper_case(case: Dict[str, Any]) -> bool:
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

# ===========================================================================
# I/O
# ===========================================================================

def load_cases(path: str) -> Dict[str, Dict]:
    p = Path(path)
    if p.name == "manifest.json":
        return _load_manifest(path)
    cases: Dict[str, Dict] = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            c = json.loads(line)
            if not isinstance(c, dict):
                raise ValueError(f"invalid_case_jsonl_row path={path} line={i}")
            assert_runtime_case_v1(c, expected_task_family="typesetting_formatting")
            cid = str(c.get("case_id", "") or "").strip()
            if not cid:
                raise ValueError(f"missing_case_id path={path} line={i}")
            if cid in cases:
                raise ValueError(f"duplicate_case_id path={path} case_id={cid} line={i}")
            cases[cid] = inflate_runtime_case_for_evaluator(c)
    logger.info(f"Loaded {len(cases)} runtime_case/v1 cases from {path}")
    return cases


def _load_manifest(path: str) -> Dict[str, Dict]:
    base = Path(path).parent
    with open(path, encoding="utf-8", errors="replace") as f:
        manifest = json.load(f)
    cases: Dict[str, Dict] = {}
    for entry in manifest.get("cases", []):
        fp = base / entry["path"]
        if not fp.exists():
            raise FileNotFoundError(f"manifest_case_missing path={fp}")
        with open(fp, encoding="utf-8", errors="replace") as f:
            c = json.load(f)
        if not isinstance(c, dict):
            raise ValueError(f"manifest_case_invalid_object path={fp}")
        assert_runtime_case_v1(c, expected_task_family="typesetting_formatting")
        cid = str(c["case_id"])
        if cid in cases:
            raise ValueError(f"duplicate_case_id manifest={path} case_id={cid}")
        cases[cid] = inflate_runtime_case_for_evaluator(c)
    return cases


def load_predictions(path: str) -> Dict[str, Dict]:
    if not Path(path).exists():
        logger.warning(f"Prediction file not found: {path}")
        return {}
    preds = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                p = json.loads(line)
                if p.get("case_id"): preds[p["case_id"]] = p
            except Exception: pass
    logger.info(f"Loaded {len(preds)} predictions from {path}")
    return preds


def get_patch(pred: Dict) -> str:
    return pred.get("patch_text") or pred.get("content") or ""


# ===========================================================================
# Workspace
# ===========================================================================

WS_BASE = Path(tempfile.gettempdir()) / "texagent_tf_eval"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class RepoSnapshotUnresolvableError(RuntimeError):
    """Raised when no resolvable source repo is available for a case."""


def prepare_workspace(case: Dict) -> str:
    WS_BASE.mkdir(parents=True, exist_ok=True)
    ws = WS_BASE / case["case_id"]
    if ws.exists(): shutil.rmtree(ws)
    ws.mkdir(parents=True)
    repo = _find_repo(case)
    if repo and Path(repo).exists():
        shutil.copytree(repo, ws / "repo")
    else:
        candidates = _repo_resolution_candidates(case)
        shutil.rmtree(ws, ignore_errors=True)
        raise RepoSnapshotUnresolvableError(
            "repo snapshot unresolvable; checked candidates: "
            + (", ".join(candidates) if candidates else "<none>")
        )
    _inject_template_assets_to_workspace(case, ws / "repo")
    _inject_fault_to_workspace(case, ws / "repo")
    return str(ws / "repo")


def _repo_resolution_candidates(case: Dict) -> List[str]:
    candidates: List[str] = []
    snap = runtime_repo_snapshot(case)
    root = snap.get("root_dir")
    if isinstance(root, str) and root.strip():
        candidates.append(root.strip())
    return list(dict.fromkeys(candidates))


def _find_repo(case: Dict) -> Optional[str]:
    for cand in _repo_resolution_candidates(case):
        path = Path(cand)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if path.exists():
            return str(path.resolve())
    return None


def _resolve_case_path(path_value: str) -> Optional[Path]:
    path_str = str(path_value or "").strip()
    if not path_str:
        return None
    path = Path(path_str)
    if path.is_absolute():
        return path if path.exists() else None
    candidate = (PROJECT_ROOT / path).resolve()
    if candidate.exists():
        return candidate
    return path if path.exists() else None


def _copy_template_assets_from_directory(
    source_dir: Path,
    repo_dir: Path,
    requested_files: List[str],
) -> int:
    copied = 0
    for rel in requested_files:
        target = repo_dir / rel
        if target.exists():
            continue
        rel_path = Path(rel)
        candidate_exact = source_dir / rel_path
        source: Optional[Path] = None
        if candidate_exact.exists() and candidate_exact.is_file():
            source = candidate_exact
        else:
            matches = [p for p in source_dir.rglob(rel_path.name) if p.is_file()]
            if matches:
                source = matches[0]
        if source is None:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied += 1
    return copied


def _copy_template_assets_from_zip(
    archive_path: Path,
    inner_prefix: str,
    repo_dir: Path,
    requested_files: List[str],
) -> int:
    copied = 0
    prefix = inner_prefix.strip().lstrip("/")
    with zipfile.ZipFile(archive_path, "r") as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        if prefix:
            base = prefix if prefix.endswith("/") else prefix + "/"
            names = [n for n in names if n.startswith(base)]
        for rel in requested_files:
            target = repo_dir / rel
            if target.exists():
                continue
            rel_norm = rel.replace("\\", "/").lstrip("./")
            rel_name = Path(rel_norm).name
            candidates = [
                n for n in names
                if n.endswith("/" + rel_norm) or n == rel_norm or Path(n).name == rel_name
            ]
            if not candidates:
                continue
            member = sorted(candidates, key=len)[0]
            target.parent.mkdir(parents=True, exist_ok=True)
            data = zf.read(member)
            target.write_bytes(data)
            copied += 1
    return copied


def _inject_template_assets_to_workspace(case: Dict, repo_dir: Path) -> None:
    if not _uses_managed_template_assets(case):
        return

    contract = case.get("template_migration_contract")
    if not isinstance(contract, dict):
        raise ValueError("[template-assets] template_migration_contract missing or invalid")
    target_template = contract.get("target_template")
    if not isinstance(target_template, dict):
        raise ValueError("[template-assets] target_template missing or invalid")
    template_path_spec = str(target_template.get("template_path", "") or "").strip()
    if not template_path_spec:
        raise ValueError("[template-assets] target_template.template_path missing")

    requested = [str(x).strip() for x in (case.get("template_assets") or []) if str(x).strip()]
    requested = sorted(set(requested))
    if not requested:
        raise ValueError("[template-assets] template_assets empty for managed_assets policy")

    path_part, inner_prefix = (template_path_spec.split("::", 1) + [""])[:2]
    resolved = _resolve_case_path(path_part)
    if resolved is None:
        raise ValueError(f"[template-assets] template path not found: {path_part}")

    copied = 0
    try:
        if resolved.is_file() and resolved.suffix.lower() == ".zip":
            copied = _copy_template_assets_from_zip(resolved, inner_prefix, repo_dir, requested)
        elif resolved.is_dir():
            source_dir = resolved / inner_prefix if inner_prefix else resolved
            if source_dir.exists() and source_dir.is_dir():
                copied = _copy_template_assets_from_directory(source_dir, repo_dir, requested)
            else:
                raise ValueError(f"[template-assets] inner template dir not found: {source_dir}")
    except Exception as exc:
        raise RuntimeError(f"[template-assets] failed to inject template assets: {exc}") from exc

    missing = [rel for rel in requested if not (repo_dir / rel).exists()]
    if missing:
        raise ValueError(f"[template-assets] missing requested assets after injection: {missing[:5]}")
    if copied:
        logger.info(f"[template-assets] injected {copied} template asset(s)")


def _inject_fault_to_workspace(case: Dict, repo_dir: Path) -> None:
    fault = case.get("injected_fault_spec")
    if not isinstance(fault, dict):
        return

    injected_at = str(fault.get("injected_at", "") or "")
    original_code = str(fault.get("original_code", "") or "")
    injected_code = str(fault.get("injected_code", "") or "")
    if not injected_at or not original_code:
        return

    parts = injected_at.split(":")
    filename = parts[0].strip()
    try:
        line_num = int(parts[1].lstrip("~")) if len(parts) > 1 else None
    except (ValueError, IndexError):
        line_num = None

    target = repo_dir / filename
    if not target.exists():
        logger.warning(f"[fault-inject] file not found: {filename}")
        return

    content = target.read_text(encoding="utf-8", errors="replace")
    if original_code not in content:
        logger.warning(f"[fault-inject] '{original_code[:80]}' not found in {filename}")
        return

    occurrences: List[Tuple[int, int]] = []
    search_from = 0
    while True:
        idx = content.find(original_code, search_from)
        if idx < 0:
            break
        occurrences.append((idx, content.count("\n", 0, idx) + 1))
        search_from = idx + 1

    if not occurrences:
        return

    if line_num is not None:
        start = min(occurrences, key=lambda item: abs(item[1] - line_num))[0]
    else:
        start = occurrences[0][0]

    end = start + len(original_code)
    new_content = content[:start] + injected_code + content[end:]
    target.write_text(new_content, encoding="utf-8")


def cleanup_workspace(case: Dict, keep: bool = False):
    ws = WS_BASE / case["case_id"]
    if ws.exists() and not keep: shutil.rmtree(ws)


# ===========================================================================
# Stage 1 – patch apply
# ===========================================================================

def check_patch_apply(patch: str, ws: str) -> Dict:
    if not patch.strip():
        return {"passed": False, "score": 0.0, "reason": "empty patch"}
    pf = Path(ws).parent / "pred.patch"
    pf.write_text(patch)
    dry = subprocess.run(["patch", "--dry-run", "-p1", "-i", str(pf)],
                         cwd=ws, capture_output=True, text=True)
    if dry.returncode != 0:
        dry_log = ((dry.stdout or "") + (dry.stderr or "")).strip()
        return {"passed": False, "score": 0.0,
                "reason": f"dry-run failed: {dry_log[:400]}"}
    subprocess.run(["patch", "-p1", "-i", str(pf)],
                   cwd=ws, capture_output=True, text=True)
    return {"passed": True, "score": 1.0, "reason": "applied cleanly"}


# ===========================================================================
# Stage 2 – formatting checkers
# ===========================================================================

def _read_file(ws: str, relpath: str) -> str:
    fp = Path(ws) / relpath
    if fp.exists():
        try: return fp.read_text(errors="replace")
        except Exception: pass
    return ""


def _run_latex(engine: str, main_tex: str, ws: str,
               timeout: int = 60, shell_escape: bool = False) -> Dict:
    if not shutil.which(engine):
        return {"passed": None, "score": None, "log": "",
                "reason": f"{engine} not available"}
    cmd = [engine, "-interaction=nonstopmode", "-halt-on-error"]
    if shell_escape: cmd.append("-shell-escape")
    cmd.append(main_tex)
    try:
        r = subprocess.run(cmd, cwd=ws, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        log = r.stdout + r.stderr
        errors = [l for l in log.splitlines() if l.startswith("!")]
        return {"passed": r.returncode == 0,
                "score": 1.0 if r.returncode == 0 else 0.0,
                "log": log[:3000], "errors": errors[:5],
                "reason": "ok" if r.returncode == 0 else f"{len(errors)} errors"}
    except subprocess.TimeoutExpired:
        return {"passed": None, "score": None, "log": "", "reason": "timeout"}


def _run_bibtex(main_stem: str, ws: str) -> Dict:
    if not shutil.which("bibtex"):
        return {"passed": None, "score": None, "log": "", "reason": "bibtex not available"}
    r = subprocess.run(["bibtex", main_stem], cwd=ws, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
    log = (r.stdout or "") + (r.stderr or "")
    ok = r.returncode == 0
    return {"passed": ok, "score": 1.0 if ok else 0.0, "log": log[:3000], "reason": "bibtex ok" if ok else log[:200]}


def _run_biber(main_stem: str, ws: str) -> Dict:
    if not shutil.which("biber"):
        return {"passed": None, "score": None, "log": "", "reason": "biber not available"}
    r = subprocess.run(["biber", main_stem], cwd=ws, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
    log = (r.stdout or "") + (r.stderr or "")
    ok = r.returncode == 0
    return {"passed": ok, "score": 1.0 if ok else 0.0, "log": log[:3000], "reason": "biber ok" if ok else log[:200]}


def _run_build_command(step: str, ws: str, *, timeout: int = 180, log_limit: Optional[int] = 3000) -> Dict:
    """Run a build-chain command such as latexmk safely without shell=True.

    Autonomous TF cases often record build_context.build_chain as full commands
    (e.g. `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex`).
    Older evaluator logic treated unknown commands as failed build steps, causing
    false completion=0 for otherwise valid restore cases.
    """
    argv = shlex.split(step)
    if not argv:
        return {"passed": None, "score": None, "log": "", "reason": "empty build step"}
    exe = argv[0]
    if not shutil.which(exe):
        return {"passed": None, "score": None, "log": "", "reason": f"{exe} not available"}
    try:
        r = subprocess.run(argv, cwd=ws, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        log = (r.stdout or "") + (r.stderr or "")
        ok = r.returncode == 0
        return {"passed": ok, "score": 1.0 if ok else 0.0, "log": log[:log_limit], "reason": "command ok" if ok else f"command failed rc={r.returncode}: {log[:200]}"}
    except subprocess.TimeoutExpired:
        return {"passed": None, "score": None, "log": "", "reason": f"command timeout after {timeout}s"}


def _build_context_declares_bibliography(case: Dict[str, Any], ws: str, main_tex: str) -> bool:
    """Heuristic: determine whether the case likely needs bibliography passes."""
    build_ctx = case.get("build_context", {}) or {}
    chain = build_ctx.get("build_chain", [])
    if isinstance(chain, str):
        chain = [chain]
    if not isinstance(chain, list):
        chain = []

    for step in chain:
        step_str = str(step or "").strip().lower()
        if not step_str:
            continue
        if "bibtex" in step_str or "biber" in step_str:
            return True
        if "latexmk" in step_str:
            return True

    content = _read_file(ws, main_tex)
    if not content:
        return False
    return _tf_has_bibliography_chain(content) or bool(re.search(r"\\cite\w*\s*\{", content, flags=re.IGNORECASE))


def _build_chain_has_latex_compile_step(case: Dict[str, Any]) -> bool:
    build_ctx = case.get("build_context", {}) or {}
    engine = str(build_ctx.get("expected_engine", "pdflatex") or "pdflatex").strip()
    chain = build_ctx.get("build_chain", [engine])
    if isinstance(chain, str):
        chain = [chain]
    if not isinstance(chain, list):
        chain = [engine]

    for step in chain:
        step_str = str(step or "").strip()
        if not step_str:
            continue
        argv = shlex.split(step_str)
        first = argv[0] if argv else ""
        if first in {"latexmk", "pdflatex", "xelatex", "lualatex"}:
            return True
        if step_str.endswith((".tex", ".ltx")):
            return True
    return False


def _run_latexmk_compile(main_tex: str, ws: str, *, shell_escape: bool = False, timeout: int = 180) -> Dict:
    """Prefer latexmk for stable multi-pass compilation (handles bibtex/biber automatically)."""
    if not shutil.which("latexmk"):
        return {"passed": None, "score": None, "log": "", "reason": "latexmk not available"}
    cmd = ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", main_tex]
    if shell_escape:
        cmd.insert(-1, "-shell-escape")
    try:
        r = subprocess.run(
            cmd,
            cwd=ws,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        log = (r.stdout or "") + (r.stderr or "")
        ok = r.returncode == 0
        return {
            "passed": ok,
            "score": 1.0 if ok else 0.0,
            "log": log[:3000],
            "reason": "latexmk ok" if ok else f"latexmk failed rc={r.returncode}",
        }
    except subprocess.TimeoutExpired:
        return {"passed": None, "score": None, "log": "", "reason": f"latexmk timeout after {timeout}s"}


def check_compile_regression(case: Dict, ws: str) -> Dict:
    snap = runtime_repo_snapshot(case)
    build_ctx = case.get("build_context", {}) or {}
    main_tex = snap.get("main_tex") or snap.get("build_entry") or "main.tex"
    engine = build_ctx.get("expected_engine", "pdflatex")
    chain = build_ctx.get("build_chain", [engine])
    shell_escape = build_ctx.get("shell_escape_required", False)
    main_stem = Path(main_tex).stem

    # TF papers frequently need multi-pass bib processing; a lone `pdflatex`
    # pass can create false unresolved-citation regressions.
    if _build_chain_has_latex_compile_step(case) and _build_context_declares_bibliography(case, ws, main_tex):
        latexmk_r = _run_latexmk_compile(main_tex, ws, shell_escape=shell_escape, timeout=180)
        if latexmk_r.get("passed") is True:
            combined_log = str(latexmk_r.get("log", "") or "")
            return {
                "passed": True,
                "score": 1.0,
                "build_steps": {"latexmk(auto_bib)": latexmk_r},
                "log": combined_log[:3000],
                "reason": "build chain ok (latexmk auto-bib)",
            }

    results: Dict[str, Dict[str, Any]] = {}
    final_ok = False
    if isinstance(chain, str):
        chain = [chain]
    for step in chain:
        step_str = step if isinstance(step, str) else str(step)
        step_str = step_str.strip()
        if not step_str:
            continue
        first = shlex.split(step_str)[0] if shlex.split(step_str) else ""
        if first in {"pdflatex", "xelatex", "lualatex"} and len(shlex.split(step_str)) == 1:
            r = _run_latex(first, main_tex, ws, shell_escape=shell_escape)
            results[step_str] = r
            final_ok = r.get("passed") is True
        elif first == "bibtex":
            results[step_str] = _run_bibtex(main_stem, ws)
        elif first == "biber":
            results[step_str] = _run_biber(main_stem, ws)
        else:
            r = _run_build_command(step_str, ws)
            results[step_str] = r
            if first in {"latexmk", "pdflatex", "xelatex", "lualatex"} or step_str.endswith(('.tex', '.ltx')):
                final_ok = r.get("passed") is True

    # Some build chains are nonstandard but produce the expected PDF. Treat the
    # PDF as final evidence when the command succeeded or when a previous build
    # artifact was updated by the solver workspace.
    expected_pdf = _find_compiled_pdf(case, ws)
    if expected_pdf is not None and any(v.get("passed") is True for v in results.values()):
        final_ok = True

    combined_log = "\n".join(step_result.get("log", "") for step_result in results.values())
    return {
        "passed": final_ok,
        "score": 1.0 if final_ok else 0.0,
        "build_steps": results,
        "log": combined_log[:3000],
        "reason": "build chain ok" if final_ok else "build chain failed",
    }


def _render_pdf_pages(pdf_path: Path, output_dir: Path, max_pages: Optional[int] = 3, dpi: int = 144) -> List[str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if shutil.which("pdftoppm") is None:
        try:
            import fitz  # type: ignore

            document = fitz.open(str(pdf_path))
            limit = len(document) if max_pages is None else min(len(document), int(max_pages))
            scale = float(dpi) / 72.0
            matrix = fitz.Matrix(scale, scale)
            rendered: List[str] = []
            for index in range(limit):
                output_path = output_dir / f"page-{index + 1}.png"
                page = document.load_page(index)
                page.get_pixmap(matrix=matrix, alpha=False).save(str(output_path))
                rendered.append(str(output_path))
            document.close()
            return rendered
        except Exception:
            return []
    prefix = output_dir / "page"
    command = [
        "pdftoppm",
        "-png",
        "-r",
        str(dpi),
        "-f",
        "1",
        str(pdf_path),
        str(prefix),
    ]
    if max_pages is not None:
        command[6:6] = ["-l", str(max_pages)]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except Exception:
        return []
    return [str(path) for path in sorted(output_dir.glob("page-*.png"))]


def _render_pdf_page_list(pdf_path: Path, output_dir: Path, pages: List[int], dpi: int = 144) -> List[str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if shutil.which("pdftoppm") is None:
        try:
            import fitz  # type: ignore

            document = fitz.open(str(pdf_path))
            scale = float(dpi) / 72.0
            matrix = fitz.Matrix(scale, scale)
            rendered: List[str] = []
            for page_number in sorted({int(page) for page in pages if int(page) > 0}):
                if page_number > len(document):
                    continue
                output_path = output_dir / f"page_{page_number}.png"
                document.load_page(page_number - 1).get_pixmap(matrix=matrix, alpha=False).save(str(output_path))
                rendered.append(str(output_path))
            document.close()
            return rendered
        except Exception:
            return []
    rendered: List[str] = []
    for page in sorted({int(p) for p in pages if int(p) > 0}):
        prefix = output_dir / f"page_{page}"
        command = [
            "pdftoppm",
            "-png",
            "-r",
            str(dpi),
            "-f",
            str(page),
            "-l",
            str(page),
            str(pdf_path),
            str(prefix),
        ]
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
        except Exception:
            continue
        rendered_path = prefix.parent / f"{prefix.name}-{page}.png"
        if rendered_path.exists():
            rendered.append(str(rendered_path))
    return rendered


def _render_page_index(rendered_pages: List[str]) -> Dict[int, str]:
    indexed: Dict[int, str] = {}
    for rendered_path in rendered_pages:
        path = Path(rendered_path)
        match = re.search(r"-(\d+)\.png$", path.name)
        if not match:
            continue
        page_index = int(match.group(1))
        if page_index > 0:
            indexed[page_index] = str(path)
    return indexed


def _normalize_page_numbers(value: Any) -> List[int]:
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


def _normalize_neighbor_window(value: Any, *, default: int = 0) -> int:
    try:
        neighbor_window = int(value)
    except (TypeError, ValueError):
        return default
    return max(0, neighbor_window)


def _extract_label_names(text: str) -> List[str]:
    return [match.group(1).strip() for match in re.finditer(r"\\label\{([^}]+)\}", text)]


def _extract_case_label_hints(case: Dict[str, Any]) -> List[str]:
    hints: List[str] = []
    for field in (
        case.get("validator_hint"),
        case.get("success_conditions"),
        case.get("required_to_preserve"),
        runtime_public_instruction(case),
        case.get("visible_symptom"),
        case.get("render_goal"),
    ):
        if isinstance(field, list):
            field_text = "\n".join(str(item) for item in field)
        else:
            field_text = str(field or "")
        hints.extend(_extract_label_names(field_text))
        hints.extend(
            match.group(1).strip()
            for match in re.finditer(r"`([A-Za-z0-9_.:-]+:[A-Za-z0-9_.:-]+)`", field_text)
        )
    return list(dict.fromkeys(hints))


def _labels_near_target_hunks(case: Dict[str, Any], ws: str, window: int = 40) -> List[str]:
    reference_diff = str(case.get("reference_diff", "") or "")
    if not reference_diff.strip():
        return []
    labels: List[str] = []
    target_files = list(case.get("target_files", []) or [])
    file_entries = _diff_file_entries(reference_diff, ignore_generated=False)
    for path, stats in file_entries.items():
        if target_files and not _path_matches(path, target_files):
            continue
        file_path = Path(ws) / _normalize_diff_path(path)
        if not file_path.exists():
            continue
        lines = file_path.read_text(errors="replace").splitlines()
        for hunk in stats.get("hunks", []):
            start = max(1, hunk.get("new_start", 1) - window)
            end = min(len(lines), hunk.get("new_start", 1) + max(hunk.get("new_count", 1), 1) + window)
            snippet = "\n".join(lines[start - 1 : end])
            labels.extend(_extract_label_names(snippet))
    return list(dict.fromkeys(labels))


def _parse_aux_label_pages(aux_path: Path) -> Dict[str, int]:
    if not aux_path.exists():
        return {}
    text = aux_path.read_text(errors="replace")
    label_pages: Dict[str, int] = {}
    for match in re.finditer(r"\\newlabel\{([^}]+)\}\{\{[^}]*\}\{([^}]*)\}", text):
        label = match.group(1).strip()
        raw_page = match.group(2).strip()
        try:
            label_pages[label] = int(raw_page)
        except Exception:
            continue
    return label_pages


def _resolve_target_render_pages(case: Dict[str, Any], ws: str) -> List[int]:
    snap = runtime_repo_snapshot(case)
    main_tex = snap.get("main_tex") or snap.get("build_entry") or "main.tex"
    main_path = Path(str(main_tex))
    aux_candidates = [Path(ws) / main_path.with_suffix(".aux")]
    stem_candidate = Path(ws) / f"{main_path.stem}.aux"
    if stem_candidate not in aux_candidates:
        aux_candidates.append(stem_candidate)

    label_pages: Dict[str, int] = {}
    for aux_path in aux_candidates:
        label_pages = _parse_aux_label_pages(aux_path)
        if label_pages:
            break
    if not label_pages:
        return []
    labels = []
    labels.extend(_extract_case_label_hints(case))
    labels.extend(_labels_near_target_hunks(case, ws))
    pages = [label_pages[label] for label in dict.fromkeys(labels) if label in label_pages]
    return sorted(dict.fromkeys(page for page in pages if page > 0))


def _expand_selected_pages(primary_pages: List[int], neighbor_page_window: int, available_pages: List[int]) -> List[int]:
    if not primary_pages:
        return []
    available_page_set = set(available_pages)
    selected: List[int] = []
    if not available_pages:
        for primary_page in primary_pages:
            for page in range(max(1, primary_page - neighbor_page_window), primary_page + neighbor_page_window + 1):
                if page not in selected:
                    selected.append(page)
        return selected
    for primary_page in primary_pages:
        for page in range(primary_page - neighbor_page_window, primary_page + neighbor_page_window + 1):
            if page in available_page_set and page not in selected:
                selected.append(page)
    return sorted(selected)


def _merge_page_lists(*page_groups: List[int]) -> List[int]:
    merged: List[int] = []
    for pages in page_groups:
        for page in pages:
            page_num = int(page)
            if page_num > 0 and page_num not in merged:
                merged.append(page_num)
    return merged


def _resolve_render_page_selection(
    case: Dict[str, Any],
    ws: str,
    *,
    available_pages: List[int],
    fallback_max_pages: int = 3,
) -> Dict[str, Any]:
    target_region_hint = str(case.get("target_region_hint", "") or "").strip()
    page_selection_reason = str(case.get("page_selection_reason", "") or "").strip()
    preserve_page_reason = str(case.get("must_preserve_page_reason", "") or "").strip()
    explicit_preserve_pages = _normalize_page_numbers(case.get("must_preserve_pages"))
    preserve_neighbor_page_window = _normalize_neighbor_window(
        case.get("must_preserve_neighbor_page_window"),
        default=0,
    )

    explicit_primary_pages = _normalize_page_numbers(case.get("primary_target_pages"))
    if explicit_primary_pages:
        neighbor_page_window = _normalize_neighbor_window(case.get("neighbor_page_window"), default=0)
        selected_primary_pages = _expand_selected_pages(explicit_primary_pages, neighbor_page_window, available_pages)
        selected_preserve_pages = _expand_selected_pages(
            explicit_preserve_pages,
            preserve_neighbor_page_window,
            available_pages,
        )
        selected_pages = _merge_page_lists(selected_primary_pages, selected_preserve_pages)
        if selected_pages:
            return {
                "selection_source": "case_contract",
                "primary_target_pages": explicit_primary_pages,
                "neighbor_page_window": neighbor_page_window,
                "must_preserve_pages": explicit_preserve_pages,
                "must_preserve_neighbor_page_window": preserve_neighbor_page_window,
                "selected_primary_pages": selected_primary_pages,
                "selected_preserve_pages": selected_preserve_pages,
                "selected_pages": selected_pages,
                "page_selection_reason": page_selection_reason,
                "must_preserve_page_reason": preserve_page_reason,
                "target_region_hint": target_region_hint,
            }

    inferred_primary_pages = _resolve_target_render_pages(case, ws)
    if inferred_primary_pages:
        neighbor_page_window = _normalize_neighbor_window(case.get("neighbor_page_window"), default=0)
        selected_primary_pages = _expand_selected_pages(inferred_primary_pages, neighbor_page_window, available_pages)
        selected_preserve_pages = _expand_selected_pages(
            explicit_preserve_pages,
            preserve_neighbor_page_window,
            available_pages,
        )
        selected_pages = _merge_page_lists(selected_primary_pages, selected_preserve_pages)
        if selected_pages:
            return {
                "selection_source": "label_fallback",
                "primary_target_pages": inferred_primary_pages,
                "neighbor_page_window": neighbor_page_window,
                "must_preserve_pages": explicit_preserve_pages,
                "must_preserve_neighbor_page_window": preserve_neighbor_page_window,
                "selected_primary_pages": selected_primary_pages,
                "selected_preserve_pages": selected_preserve_pages,
                "selected_pages": selected_pages,
                "page_selection_reason": page_selection_reason or "Derived from aux label pages and case hints.",
                "must_preserve_page_reason": preserve_page_reason,
                "target_region_hint": target_region_hint,
            }

    fallback_pages = list(available_pages[: max(1, fallback_max_pages)])
    selected_preserve_pages = _expand_selected_pages(
        explicit_preserve_pages,
        preserve_neighbor_page_window,
        available_pages,
    )
    selected_pages = _merge_page_lists(fallback_pages, selected_preserve_pages)
    return {
        "selection_source": "first_pages_fallback",
        "primary_target_pages": fallback_pages,
        "neighbor_page_window": 0,
        "must_preserve_pages": explicit_preserve_pages,
        "must_preserve_neighbor_page_window": preserve_neighbor_page_window,
        "selected_primary_pages": fallback_pages,
        "selected_preserve_pages": selected_preserve_pages,
        "selected_pages": selected_pages,
        "page_selection_reason": page_selection_reason or "Falling back to the first rendered pages because no explicit or inferred target pages were available.",
        "must_preserve_page_reason": preserve_page_reason,
        "target_region_hint": target_region_hint,
    }


def _find_compiled_pdf(case: Dict, ws: str) -> Optional[Path]:
    snap = runtime_repo_snapshot(case)
    main_tex = snap.get("main_tex") or snap.get("build_entry") or "main.tex"
    primary = Path(ws) / f"{Path(main_tex).stem}.pdf"
    if primary.exists():
        return primary
    pdfs = sorted(Path(ws).rglob("*.pdf"), key=lambda path: path.stat().st_mtime, reverse=True)
    return pdfs[0] if pdfs else None


def collect_render_artifacts(
    case: Dict[str, Any],
    ws: str,
    compile_result: Dict[str, Any],
    *,
    max_pages: int = 3,
    dpi: int = 144,
) -> Dict[str, Any]:
    artifacts: Dict[str, Any] = {"compiled_outputs": [], "rendered_pages": [], "page_selection": {}}
    if compile_result.get("passed") is not True:
        return artifacts
    pdf_path = _find_compiled_pdf(case, ws)
    if pdf_path is None:
        return artifacts

    artifacts["compiled_outputs"].append(
        {
            "id": "candidate_pdf",
            "role": "candidate",
            "pdf_path": str(pdf_path),
        }
    )
    render_dir = Path(ws) / ".tf_judge_render" / "candidate"
    rendered_pages = _render_pdf_pages(pdf_path, render_dir, max_pages=None, dpi=dpi)
    page_index = _render_page_index(rendered_pages)
    available_pages = sorted(page_index)
    is_template_migration = str(case.get("metatask_type", "") or "").strip().lower() == "template_migration"
    is_l3_whole_paper = _is_l3_whole_paper_case(case)
    subtype = str(case.get("task_subtype", "") or "").strip().lower()
    is_column_mode_switch = subtype == "tf_column_mode_switch"
    selection = _resolve_render_page_selection(case, ws, available_pages=available_pages, fallback_max_pages=max_pages)
    # For template-migration and L3 whole-paper evaluation, judge all rendered
    # pages instead of only a sparse contract subset so visual regressions are
    # not missed.
    if (is_template_migration or is_l3_whole_paper or is_column_mode_switch) and available_pages:
        if is_template_migration:
            selection_source = "all_pages_template_migration"
            reason = "Template migration uses full-page rendered judging coverage."
        elif is_l3_whole_paper:
            selection_source = "all_pages_l3_whole_paper"
            reason = "L3 whole-paper uses full-page rendered judging coverage."
        else:
            selection_source = "all_pages_column_mode_switch"
            reason = "Column-mode switch uses full-page rendered judging coverage to catch mid/late-page whitespace regressions."
        selection = {
            "selection_source": selection_source,
            "primary_target_pages": list(available_pages),
            "neighbor_page_window": 0,
            "must_preserve_pages": list(selection.get("must_preserve_pages", []) or []),
            "must_preserve_neighbor_page_window": 0,
            "selected_primary_pages": list(available_pages),
            "selected_preserve_pages": list(selection.get("selected_preserve_pages", []) or []),
            "selected_pages": list(available_pages),
            "page_selection_reason": reason,
            "must_preserve_page_reason": str(selection.get("must_preserve_page_reason", "") or ""),
            "target_region_hint": str(selection.get("target_region_hint", "") or ""),
        }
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


# ── Subtype-specific formatting checkers ─────────────────────────────────

def check_font_command_update(case: Dict, ws: str) -> Dict:
    """Verify deprecated \bf / \it / \em replaced."""
    subtype = case.get("task_subtype","")
    issues = []
    for fname in case.get("target_files", []):
        content = _read_file(ws, fname)
        if not content: continue
        if subtype == "font_command_update":
            # Check \bf removed (outside math)
            remaining_bf = re.findall(r'(?<!\\text)\{\\bf\s', content)
            if remaining_bf:
                issues.append(f"{fname}: still has {{\\bf (found {len(remaining_bf)}x)")
            remaining_it = [m for m in re.findall(r'\{\\it\s', content)
                            if not _in_math_mode(content, m)]
            if remaining_it:
                issues.append(f"{fname}: still has {{\\it in text mode")
    if issues:
        return {"passed": False, "score": 0.0, "reason": "; ".join(issues)}
    return {"passed": True, "score": 1.0, "reason": "deprecated font commands removed"}


def _in_math_mode(content: str, match_str: str) -> bool:
    """Heuristic: check if match_str appears between $ ... $ delimiters."""
    idx = content.find(match_str)
    if idx < 0: return False
    before = content[:idx]
    dollar_count = before.count("$") - before.count("\\$")
    return dollar_count % 2 == 1


def check_line_spacing(case: Dict, ws: str) -> Dict:
    content = _read_file(ws, "main.tex")
    if re.search(r"\\linespread\{1\.5\}", content) or \
       re.search(r"\\onehalfspacing", content) or \
       re.search(r"\\doublespacing", content):
        return {"passed": True, "score": 1.0,
                "reason": "line spacing updated to ≥1.5x"}
    return {"passed": False, "score": 0.0,
            "reason": "no \\linespread{1.5} or \\onehalfspacing found in main.tex"}


def check_margin_geometry(case: Dict, ws: str) -> Dict:
    content = _read_file(ws, "main.tex")
    required = ["top=25mm", "bottom=25mm", "left=30mm", "right=30mm"]
    missing = [r for r in required if r not in content]
    if missing:
        return {"passed": False, "score": max(0.0, 1.0 - 0.25*len(missing)),
                "reason": f"missing geometry options: {missing}"}
    return {"passed": True, "score": 1.0,
            "reason": "all required margin options present"}


def check_table_booktabs(case: Dict, ws: str) -> Dict:
    issues = []
    for fname in case.get("target_files", []):
        content = _read_file(ws, fname)
        if not content: continue
        if "\\hline" in content and "\\begin{tabular}" in content:
            issues.append(f"{fname}: \\hline still present in tabular")
    has_toprule = any("\\toprule" in _read_file(ws, f)
                      for f in case.get("target_files", []))
    has_booktabs_pkg = "booktabs" in _read_file(ws, "main.tex")
    if issues:
        return {"passed": False, "score": 0.3,
                "reason": "; ".join(issues)}
    if not has_toprule:
        return {"passed": False, "score": 0.2, "reason": "\\toprule not found"}
    if not has_booktabs_pkg:
        return {"passed": False, "score": 0.7,
                "reason": "booktabs package not in preamble"}
    return {"passed": True, "score": 1.0,
            "reason": "booktabs rules applied and package loaded"}


def _target_line_windows_from_reference(case: Dict[str, Any]) -> List[Tuple[int, int]]:
    reference_diff = str(case.get("reference_diff", "") or "")
    if not reference_diff.strip():
        return []
    windows: List[Tuple[int, int]] = []
    target_files = list(case.get("target_files", []) or [])
    for path, stats in _diff_file_entries(reference_diff, ignore_generated=False).items():
        if target_files and not _path_matches(path, target_files):
            continue
        for hunk in stats.get("hunks", []):
            start = int(hunk.get("new_start", 1))
            count = max(int(hunk.get("new_count", 1)), 1)
            windows.append((start, start + count - 1))
    return windows


def _compile_log_overfull_ranges(log_text: str) -> List[Tuple[int, int]]:
    ranges: List[Tuple[int, int]] = []
    for match in re.finditer(r"Overfull \\hbox .*? at lines (\d+)--(\d+)", log_text):
        ranges.append((int(match.group(1)), int(match.group(2))))
    return ranges


def _parse_overfull_pt_values(log_text: str) -> List[float]:
    values: List[float] = []
    for match in re.finditer(r"Overfull \\hbox \(([^p]+)pt too wide\)", log_text):
        raw = str(match.group(1)).strip()
        try:
            values.append(float(raw))
        except Exception:
            continue
    return values


def _read_case_compile_log_text(case: Dict[str, Any], ws: str) -> str:
    snap = runtime_repo_snapshot(case)
    main_tex = snap.get("main_tex") or snap.get("build_entry") or "main.tex"
    log_path = Path(ws) / f"{Path(main_tex).stem}.log"
    if not log_path.exists():
        return ""
    try:
        return log_path.read_text(errors="replace")
    except Exception:
        return ""


def _collect_refcheck_log_text(case: Dict[str, Any], ws: str, compile_result: Dict[str, Any]) -> Tuple[str, str]:
    full_log = _read_case_compile_log_text(case, ws)
    if full_log.strip():
        return full_log, "main.log"

    chunks: List[str] = []
    compile_log = str(compile_result.get("log", "") or "").strip()
    if compile_log:
        chunks.append(compile_log)
    build_steps = compile_result.get("build_steps", {})
    if isinstance(build_steps, dict):
        for step_result in build_steps.values():
            if not isinstance(step_result, dict):
                continue
            step_log = str(step_result.get("log", "") or "").strip()
            if step_log:
                chunks.append(step_log)
    if chunks:
        return "\n".join(chunks), "compile_result_fallback"
    return "", "missing"


def _extract_pdf_text_for_refcheck(case: Dict[str, Any], ws: str) -> Tuple[str, str]:
    try:
        pdf_path = _find_compiled_pdf(case, ws)
    except Exception:
        return "", "pdf_lookup_failed"
    if pdf_path is None:
        return "", "pdf_missing"
    if shutil.which("pdftotext") is None:
        return "", "pdftotext_missing"
    try:
        proc = subprocess.run(
            ["pdftotext", "-layout", str(pdf_path), "-"],
            cwd=ws,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
    except Exception:
        return "", "pdftotext_failed"
    if int(proc.returncode or 0) != 0:
        return "", f"pdftotext_rc_{int(proc.returncode or 0)}"
    return str(proc.stdout or ""), "ok"


def check_layout_warnings(case: Dict, ws: str) -> Dict:
    """Script-side layout sanity proxy from compile logs.

    This checker is intentionally conservative: it only hard-fails when overfull
    signals are clearly severe for template-migration style tasks.
    """
    log_text = _read_case_compile_log_text(case, ws)
    if not log_text:
        return {
            "passed": True,
            "score": 0.0,
            "reason": "no compile log available for layout warning check",
            "overfull_count": 0,
            "overfull_max_pt": 0.0,
            "overfull_count_gt20": 0,
        }

    values = _parse_overfull_pt_values(log_text)
    overfull_count = len(values)
    overfull_max_pt = max(values) if values else 0.0
    overfull_count_gt20 = sum(1 for value in values if value > 20.0)

    metatask_type = str(case.get("metatask_type", "") or "").strip().lower()
    subtype = str(case.get("task_subtype", "") or "").strip().lower()
    is_template_migration = (
        metatask_type == "template_migration"
        or subtype in {"template_migration", "tf_template_mode_migration"}
    )
    max_pt_threshold = (
        _TEMPLATE_MIGRATION_OVERFULL_WARN_PT
        if is_template_migration
        else _DEFAULT_OVERFULL_WARN_PT
    )
    count_threshold = (
        _TEMPLATE_MIGRATION_OVERFULL_WARN_COUNT_GT20
        if is_template_migration
        else _DEFAULT_OVERFULL_WARN_COUNT_GT20
    )

    # We intentionally avoid hard-failing completion here.
    # Layout quality should reduce score materially but not erase structural
    # migration credit when the template conversion and compile chain succeed.
    severity = "none"
    penalty = 0.0

    max_pt_ratio = overfull_max_pt / max_pt_threshold if max_pt_threshold > 0 else 0.0
    count_ratio = overfull_count_gt20 / count_threshold if count_threshold > 0 else 0.0
    pressure = max(max_pt_ratio, count_ratio)

    if pressure <= 0.6:
        severity = "soft"
        penalty = _LAYOUT_PENALTY_SOFT if (overfull_count_gt20 > 0 or overfull_max_pt > 0) else 0.0
    elif pressure <= 1.0:
        severity = "moderate"
        penalty = _LAYOUT_PENALTY_MODERATE
    elif pressure <= 2.0:
        severity = "high"
        penalty = _LAYOUT_PENALTY_HIGH
    else:
        severity = "severe"
        penalty = _LAYOUT_PENALTY_SEVERE

    passed = severity in {"none", "soft", "moderate"}
    return {
        "passed": passed,
        "score": round(penalty, 4),
        "severity": severity,
        "reason": (
            f"layout overfull severity={severity}, penalty={penalty:.2f}, "
            f"max_pt={overfull_max_pt:.2f} (thr {max_pt_threshold:.2f}), "
            f"count_gt20={overfull_count_gt20} (thr {count_threshold})"
        ),
        "overfull_count": overfull_count,
        "overfull_max_pt": round(overfull_max_pt, 4),
        "overfull_count_gt20": overfull_count_gt20,
    }


def _ranges_overlap(a: Tuple[int, int], b: Tuple[int, int], slack: int = 2) -> bool:
    return not (a[1] + slack < b[0] or b[1] + slack < a[0])


def _target_region_has_overfull(log_text: str, target_windows: List[Tuple[int, int]]) -> bool:
    for warning_range in _compile_log_overfull_ranges(log_text):
        for target_range in target_windows:
            if _ranges_overlap(warning_range, target_range):
                return True
    return False


def _snippet_near_target_lines(case: Dict[str, Any], ws: str, window: int = 20) -> str:
    target_files = list(case.get("target_files", []) or [])
    if not target_files:
        return ""
    file_path = Path(ws) / target_files[0]
    if not file_path.exists():
        return ""
    lines = file_path.read_text(errors="replace").splitlines()
    snippets: List[str] = []
    for start, end in _target_line_windows_from_reference(case):
        if start > len(lines):
            snippets.append("\n".join(lines))
            continue
        lo = max(1, start - window)
        hi = min(len(lines), end + window)
        snippets.append("\n".join(lines[lo - 1 : hi]))
    return "\n".join(snippets)


def _has_width_fit_control(snippet: str) -> bool:
    width_tokens = (
        "\\begin{tabularx}",
        "\\begin{table*}",
        "\\columnwidth",
        "\\textwidth",
        "\\linewidth",
        ">{\\raggedright\\arraybackslash}X",
    )
    return any(token in snippet for token in width_tokens)


def check_table_style_update(case: Dict, ws: str) -> Dict:
    case_family = str(case.get("case_family", "") or "").strip()
    if case_family not in {"width_fit", "appendix_layout", "float_layout"}:
        return check_table_booktabs(case, ws)

    snap = runtime_repo_snapshot(case)
    main_tex = snap.get("main_tex") or snap.get("build_entry") or "main.tex"
    log_path = Path(ws) / f"{Path(main_tex).stem}.log"
    log_text = log_path.read_text(errors="replace") if log_path.exists() else ""
    target_windows = _target_line_windows_from_reference(case)
    snippet = _snippet_near_target_lines(case, ws)
    width_control = _has_width_fit_control(snippet)
    target_overfull = _target_region_has_overfull(log_text, target_windows)

    if width_control and not target_overfull:
        return {"passed": True, "score": 1.0, "reason": "width-aware table layout fix present and no target-region overfull warning remains"}
    if width_control:
        return {"passed": False, "score": 0.5, "reason": "width-aware control added but target-region overfull warning still overlaps changed table region"}
    return {"passed": False, "score": 0.2, "reason": "no width-aware table control detected near the changed target region"}


def check_table_centering(case: Dict, ws: str) -> Dict:
    issues = []
    for fname in case.get("target_files", []):
        content = _read_file(ws, fname)
        if not content: continue
        # Find table floats without \centering before \begin{tabular}
        table_blocks = re.findall(
            r'\\begin\{table\}.*?\\end\{table\}', content, re.DOTALL)
        for block in table_blocks:
            if "\\begin{tabular}" in block and "\\centering" not in block:
                issues.append(f"{fname}: table float without \\centering")
    if issues:
        return {"passed": False, "score": 0.0,
                "reason": "; ".join(issues[:3])}
    return {"passed": True, "score": 1.0,
            "reason": "\\centering present in all table floats"}


def check_figure_width(case: Dict, ws: str) -> Dict:
    issues = []
    for fname in case.get("target_files", []):
        content = _read_file(ws, fname)
        hard_coded = re.findall(r'\\includegraphics\[.*?width=[\d\.]+(?:cm|in|mm|pt)', content)
        if hard_coded:
            issues.append(f"{fname}: hard-coded widths: {hard_coded[:2]}")
    if issues:
        return {"passed": False, "score": 0.0, "reason": "; ".join(issues)}
    return {"passed": True, "score": 1.0, "reason": "no hard-coded widths in \\includegraphics"}


def check_figure_caption_style(case: Dict, ws: str) -> Dict:
    issues = []
    for fname in case.get("target_files", []):
        content = _read_file(ws, fname)
        captions_in_fig = _extract_figure_captions(content)
        for cap in captions_in_fig:
            if re.match(r'Fig\.', cap):
                issues.append(f"{fname}: caption starts with 'Fig.' → should be 'Figure'")
            if not cap.rstrip().endswith("."):
                issues.append(f"{fname}: caption missing trailing period: {cap[:40]!r}")
    if issues:
        return {"passed": False, "score": max(0.0, 1.0 - 0.2*len(issues)),
                "reason": "; ".join(issues[:3])}
    return {"passed": True, "score": 1.0, "reason": "all figure captions correctly formatted"}


def _extract_figure_captions(content: str) -> List[str]:
    caps = []
    fig_blocks = re.findall(r'\\begin\{figure[*]?\}.*?\\end\{figure[*]?\}',
                             content, re.DOTALL)
    for block in fig_blocks:
        for m in re.finditer(r'\\caption\{((?:[^{}]|\{[^{}]*\})*)\}', block):
            caps.append(m.group(1).strip())
    return caps


def check_list_spacing(case: Dict, ws: str) -> Dict:
    issues = []
    for fname in case.get("target_files", []):
        content = _read_file(ws, fname)
        item_envs = re.findall(r'\\begin\{itemize\}(.*?)\\end\{itemize\}',
                                content, re.DOTALL)
        for env in item_envs:
            if "\\setlength{\\itemsep}" not in env and "\\itemsep=0pt" not in env:
                if "nosep" not in env and "noitemsep" not in env:
                    issues.append(f"{fname}: itemize env missing compact spacing")
    if issues:
        return {"passed": False, "score": 0.0,
                "reason": "; ".join(issues[:3])}
    return {"passed": True, "score": 1.0,
            "reason": "compact spacing applied to all itemize envs"}


def check_equation_numbering(case: Dict, ws: str) -> Dict:
    """Check for unlabeled equation / align envs that should be starred."""
    issues = []
    for fname in case.get("target_files", []):
        content = _read_file(ws, fname)
        # Find align envs without label
        align_envs = re.findall(r'\\begin\{align\}(.*?)\\end\{align\}',
                                 content, re.DOTALL)
        for env in align_envs:
            if "\\label" not in env:
                issues.append(f"{fname}: unlabeled \\begin{{align}} should be align*")
    if issues:
        return {"passed": False, "score": max(0.0, 1.0 - 0.3*len(issues)),
                "reason": "; ".join(issues[:3])}
    return {"passed": True, "score": 1.0,
            "reason": "equation numbering looks correct"}


def check_hyperref_options(case: Dict, ws: str) -> Dict:
    content = _read_file(ws, "main.tex")
    required = ["colorlinks=true", "linkcolor=blue", "citecolor=green", "urlcolor=red"]
    missing = [r for r in required if r not in content]
    if missing:
        return {"passed": False, "score": max(0.0, 1.0 - 0.25*len(missing)),
                "reason": f"missing hyperref options: {missing}"}
    return {"passed": True, "score": 1.0, "reason": "all hyperref options present"}


def check_bibliography_style(case: Dict, ws: str) -> Dict:
    content = _read_file(ws, "main.tex")
    has_abbrvnat = "\\bibliographystyle{abbrvnat}" in content
    has_natbib = "natbib" in content
    if not has_abbrvnat:
        return {"passed": False, "score": 0.0,
                "reason": "\\bibliographystyle{abbrvnat} not found"}
    if not has_natbib:
        return {"passed": False, "score": 0.6,
                "reason": "\\usepackage{natbib} not found"}
    return {"passed": True, "score": 1.0,
            "reason": "abbrvnat style and natbib package present"}


def _primary_target_relpath_candidates(case: Dict[str, Any], fallback: str = "") -> List[str]:
    candidates: List[str] = []
    target_files = list(case.get("target_files", []) or [])
    if target_files:
        candidates.extend(str(path) for path in target_files if str(path).strip())
    snapshot = case.get("repo_snapshot") if isinstance(case.get("repo_snapshot"), dict) else {}
    for candidate in (snapshot.get("build_entry"), snapshot.get("main_tex")):
        relpath = str(candidate or "").strip()
        if relpath:
            candidates.append(relpath)
    if fallback:
        candidates.append(fallback)
    return list(dict.fromkeys(candidates))


def _primary_target_relpath(case: Dict[str, Any], fallback: str = "") -> str:
    candidates = _primary_target_relpath_candidates(case, fallback=fallback)
    return candidates[0] if candidates else ""


def _primary_target_content(case: Dict[str, Any], ws: str, fallback: str = "") -> str:
    for relpath in _primary_target_relpath_candidates(case, fallback=fallback):
        content = _read_file(ws, relpath)
        if content:
            return content
    return ""


def _latex_active_line_text(text: str) -> str:
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("%"))


def _latex_include_targets(text: str) -> List[str]:
    active_text = _latex_active_line_text(text)
    return [
        match.group(1).strip()
        for match in re.finditer(
            r"^[ \t]*\\(?:input|include)\s*\{([^}]+)\}",
            active_text,
            flags=re.IGNORECASE | re.MULTILINE,
        )
        if match.group(1).strip()
    ]


def _resolve_tex_include(root: Path, owner: Path, target: str) -> Optional[Path]:
    target = target.strip().strip("{}").replace("\\", "/")
    if not target or target.startswith("/") or ".." in Path(target).parts:
        return None
    raw = Path(target)
    candidates: List[Path] = []
    for base in (owner.parent, root):
        candidate = base / raw
        candidates.append(candidate)
        if candidate.suffix == "":
            candidates.append(candidate.with_suffix(".tex"))
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
            resolved.relative_to(root.resolve())
        except Exception:
            continue
        if resolved.is_file():
            return resolved
    return None


def _primary_target_content_with_includes(
    case: Dict[str, Any],
    ws: str,
    fallback: str = "",
    *,
    max_files: int = 24,
    max_depth: int = 2,
) -> str:
    root = Path(ws)
    relpaths = _primary_target_relpath_candidates(case, fallback=fallback)
    if not relpaths:
        return ""
    start = None
    for relpath in relpaths:
        candidate = root / relpath
        if candidate.exists():
            start = candidate
            break
    if start is None:
        return ""
    visited: set[Path] = set()

    def visit(path: Path, depth: int) -> str:
        try:
            resolved = path.resolve()
            resolved.relative_to(root.resolve())
        except Exception:
            return ""
        if resolved in visited or len(visited) >= max_files or not resolved.is_file():
            return ""
        visited.add(resolved)
        try:
            text = resolved.read_text(encoding="utf-8", errors="replace")
        except Exception:
            return ""
        pieces = [text]
        if depth >= max_depth:
            return "\n".join(pieces)
        for include_target in _latex_include_targets(text):
            include_path = _resolve_tex_include(root, resolved, include_target)
            if include_path is not None:
                included = visit(include_path, depth + 1)
                if included:
                    pieces.append(included)
        return "\n".join(pieces)

    return visit(start, 0)


def _extract_table_env_by_label(content: str, label: str) -> str:
    pattern = re.compile(
        r"\\begin\{table\*?\}.*?\\label\{" + re.escape(label) + r"\}.*?\\end\{table\*?\}",
        re.DOTALL,
    )
    match = pattern.search(content)
    return match.group(0) if match else ""


def _active_command_exists(content: str, command_pattern: str) -> bool:
    return re.search(r"^[ \t]*" + command_pattern + r"[ \t]*$", content, re.MULTILINE) is not None


def _capture_simple_renewcommand(content: str, name: str) -> str:
    command_name = str(name or "").strip()
    if command_name.startswith("\\"):
        command_name = command_name[1:]
    if not command_name:
        return ""
    match = re.search(
        r"^[ \t]*\\renewcommand\{\\"
        + re.escape(command_name)
        + r"\}\{(?P<value>.*)\}[ \t]*$",
        content,
        re.MULTILINE,
    )
    return match.group("value").strip() if match else ""


def check_front_matter_cleanup(case: Dict, ws: str) -> Dict:
    content = _primary_target_content(case, ws, fallback="template.tex")
    if not content:
        return {"passed": False, "score": 0.0, "reason": "target file not found"}

    date_blank = _active_command_exists(content, r"\\date\{\s*\}")
    undertitle_blank = _active_command_exists(content, r"\\renewcommand\{\\undertitle\}\{\s*\}")
    shorttitle_value = _capture_simple_renewcommand(content, r"\shorttitle")
    shorttitle_preserved = "arXiv" in shorttitle_value and "Template" in shorttitle_value

    score = 0.0
    if date_blank:
        score += 0.4
    if undertitle_blank:
        score += 0.4
    if shorttitle_preserved:
        score += 0.2

    issues: List[str] = []
    if not date_blank:
        issues.append("active \\date{} not found")
    if not undertitle_blank:
        issues.append("active \\renewcommand{\\undertitle}{} not found")
    if not shorttitle_preserved:
        issues.append("running short title no longer preserves template mode")
    return {
        "passed": date_blank and undertitle_blank and shorttitle_preserved,
        "score": round(score, 4),
        "reason": "front-matter cleanup controls applied"
        if not issues
        else "; ".join(issues[:3]),
    }


def check_running_header_cleanup(case: Dict, ws: str) -> Dict:
    content = _primary_target_content(case, ws, fallback="template.tex")
    if not content:
        return {"passed": False, "score": 0.0, "reason": "target file not found"}

    headeright_blank = _active_command_exists(content, r"\\renewcommand\{\\headeright\}\{\s*\}")
    shorttitle_value = _capture_simple_renewcommand(content, r"\shorttitle")
    shorttitle_customized = bool(shorttitle_value) and "arXiv" not in shorttitle_value and "Template" not in shorttitle_value
    date_left_unchanged = not _active_command_exists(content, r"\\date\{\s*\}")

    score = 0.0
    if headeright_blank:
        score += 0.4
    if shorttitle_customized:
        score += 0.4
    if date_left_unchanged:
        score += 0.2

    issues: List[str] = []
    if not headeright_blank:
        issues.append("\\renewcommand{\\headeright}{} not found")
    if not shorttitle_customized:
        issues.append("short title still contains generic template branding")
    if not date_left_unchanged:
        issues.append("front-page date control changed unexpectedly")
    return {
        "passed": headeright_blank and shorttitle_customized and date_left_unchanged,
        "score": round(score, 4),
        "reason": "running header branding cleaned and customized"
        if not issues
        else "; ".join(issues[:3]),
    }


def _extract_includegraphics_width(content: str, image_name: str) -> Optional[float]:
    pattern = re.compile(
        r"\\includegraphics\[[^\]]*width\s*=\s*([0-9]*\.?[0-9]+)\\textwidth[^\]]*\]\{"
        + re.escape(image_name)
        + r"\}"
    )
    match = pattern.search(content)
    if not match:
        return None
    try:
        return float(match.group(1))
    except Exception:
        return None


def check_appendix_pageflow_compaction(case: Dict, ws: str) -> Dict:
    content = _primary_target_content(case, ws, fallback="template.tex")
    if not content:
        return {"passed": False, "score": 0.0, "reason": "target file not found"}

    section_match = re.search(
        r"\\section\{Example of plot on Cystic Fibrosis Dataset\}(.*?)(?:\\end\{document\}|\\section\{)",
        content,
        re.DOTALL,
    )
    focus = section_match.group(1) if section_match else content

    no_pagebreak_hammer = "\\clearpage" not in focus and "\\newpage" not in focus
    has_both_labels = "\\label{fig:cell_umap}" in focus and "\\label{fig:hlae_umap}" in focus
    cell_width = _extract_includegraphics_width(focus, "cell_umap.png")
    hlae_width = _extract_includegraphics_width(focus, "expr_HLA-E.png")
    width_compacted = (
        cell_width is not None
        and hlae_width is not None
        and cell_width < 0.7
        and hlae_width < 0.8
    )
    tight_placement = focus.count("\\begin{figure*}[!ht") >= 2

    score = 0.0
    if no_pagebreak_hammer:
        score += 0.4
    if has_both_labels:
        score += 0.2
    if width_compacted:
        score += 0.3
    if tight_placement:
        score += 0.1

    issues: List[str] = []
    if not no_pagebreak_hammer:
        issues.append("page-break hammer remains in the appendix plot sequence")
    if not has_both_labels:
        issues.append("one or more target figure labels missing in the plot sequence")
    if not width_compacted:
        issues.append("figure widths were not compacted for the late appendix plot sequence")
    if not tight_placement:
        issues.append("tight figure placement controls not detected")
    return {
        "passed": no_pagebreak_hammer and has_both_labels and width_compacted,
        "score": round(score, 4),
        "reason": "appendix page-flow compaction controls detected"
        if not issues
        else "; ".join(issues[:3]),
    }


def check_appendix_table_restore(case: Dict, ws: str) -> Dict:
    content = _primary_target_content(case, ws, fallback="template.tex")
    if not content:
        return {"passed": False, "score": 0.0, "reason": "target file not found"}

    block = _extract_table_env_by_label(content, "tab:datasets")
    if not block:
        return {"passed": False, "score": 0.0, "reason": "table block with label tab:datasets not found"}

    cramped_signature_tokens = [
        r"\setlength{\tabcolsep}{2pt}",
        "p{1.2cm}",
        "p{1.45cm}",
        "p{1.95cm}",
        "p{0.75cm}",
        "p{0.8cm}",
        "p{1.25cm}",
    ]
    cramped_signature_present = any(token in block for token in cramped_signature_tokens)

    tabcolsep_match = re.search(r"\\setlength\{\\tabcolsep\}\{([0-9]*\.?[0-9]+)pt\}", block)
    tabcolsep_pt = float(tabcolsep_match.group(1)) if tabcolsep_match else None
    tabcolsep_relaxed = tabcolsep_pt is not None and tabcolsep_pt >= 3.0

    tabular_match = re.search(r"\\begin\{tabular\}\{([^}]*)\}", block)
    tabular_spec = tabular_match.group(1) if tabular_match else ""
    balanced_spec = bool(re.search(r"[lcr].*[lcr]", tabular_spec))

    score = 0.0
    if not cramped_signature_present:
        score += 0.5
    if tabcolsep_relaxed:
        score += 0.2
    if balanced_spec:
        score += 0.3

    issues: List[str] = []
    if cramped_signature_present:
        issues.append("cramped narrow-column table signature still present")
    if not tabcolsep_relaxed:
        issues.append("tabcolsep was not restored to a relaxed value")
    if not balanced_spec:
        issues.append("table column spec still looks narrow/unbalanced")
    return {
        "passed": (not cramped_signature_present) and tabcolsep_relaxed and balanced_spec,
        "score": round(score, 4),
        "reason": "appendix table layout restored from cramped profile"
        if not issues
        else "; ".join(issues[:3]),
    }


def check_final_table_bibliography_collision(case: Dict, ws: str) -> Dict:
    content = _primary_target_content(case, ws, fallback="main.tex")
    if not content:
        return {"passed": False, "score": 0.0, "reason": "target file not found"}

    block = _extract_table_env_by_label(content, "tab:discussion_stress_test")
    if not block:
        return {"passed": False, "score": 0.0, "reason": "table block with label tab:discussion_stress_test not found"}

    not_full_width_float = "\\begin{table*}" not in block
    tabular_match = re.search(r"\\begin\{tabular\}\{([^}]*)\}", block)
    tabular_spec = tabular_match.group(1) if tabular_match else ""
    four_column_layout = len(re.findall(r"p\{[^}]+\}", tabular_spec)) == 4
    compact_controls = ("\\scriptsize" in block) or ("\\columnwidth" in tabular_spec) or ("\\setlength{\\tabcolsep}{3pt}" in block)
    spacing_compacted = "\\[8pt]" not in block

    snap = runtime_repo_snapshot(case)
    main_tex = snap.get("main_tex") or snap.get("build_entry") or "main.tex"
    log_path = Path(ws) / f"{Path(main_tex).stem}.log"
    log_text = log_path.read_text(errors="replace") if log_path.exists() else ""
    target_windows = _target_line_windows_from_reference(case)
    no_target_overfull = not _target_region_has_overfull(log_text, target_windows)

    score = 0.0
    if not_full_width_float:
        score += 0.2
    if four_column_layout:
        score += 0.2
    if compact_controls:
        score += 0.2
    if spacing_compacted:
        score += 0.15
    if no_target_overfull:
        score += 0.25

    issues: List[str] = []
    if not not_full_width_float:
        issues.append("table was moved to full-width float (table*)")
    if not four_column_layout:
        issues.append("table no longer preserves a four-column local layout")
    if not compact_controls:
        issues.append("no local width-compaction control detected for final table")
    if not spacing_compacted:
        issues.append("wide row spacing still present in final table")
    if not no_target_overfull:
        issues.append("target-region overfull warning still overlaps final table region")
    return {
        "passed": not_full_width_float and four_column_layout and compact_controls and no_target_overfull,
        "score": round(score, 4),
        "reason": "final discussion table no longer collides with bibliography region"
        if not issues
        else "; ".join(issues[:3]),
    }


def check_column_layout(case: Dict, ws: str) -> Dict:
    case_family = str(case.get("case_family", "") or "").strip()
    if case_family == "float_layout":
        content = _primary_target_content(case, ws, fallback="main.tex")
        if not content:
            return {"passed": False, "score": 0.0, "reason": "target file not found"}

        dataset_block = _extract_table_env_by_label(content, "xyz:tab:dataset")
        dataset_promoted = dataset_block.startswith("\\begin{table*}") or "\\begin{table*}" in dataset_block

        results1_block = _extract_table_env_by_label(content, "tab:results1")
        arraystretch_removed = "\\renewcommand{\\arraystretch}{1.35}" not in results1_block

        snippet = _snippet_near_target_lines(case, ws, window=60) or content
        no_hammers = all(token not in snippet for token in ("\\clearpage", "\\newpage", "\\FloatBarrier", "\\afterpage"))

        score = 0.0
        if dataset_promoted:
            score += 0.45
        if arraystretch_removed:
            score += 0.35
        if no_hammers:
            score += 0.2

        issues: List[str] = []
        if not dataset_promoted:
            issues.append("dataset summary table was not restored to full-width lane")
        if not arraystretch_removed:
            issues.append("first F1 table still carries inflated arraystretch")
        if not no_hammers:
            issues.append("page-break hammer tokens detected near target float lane")
        return {
            "passed": dataset_promoted and arraystretch_removed and no_hammers,
            "score": round(score, 4),
            "reason": "float-lane restoration controls detected"
            if not issues
            else "; ".join(issues[:3]),
        }

    content = _read_file(ws, "main.tex")
    requested_mode = _detect_requested_column_mode(case)
    has_twocolumn = "twocolumn" in content
    has_onecolumn = "onecolumn" in content

    if requested_mode == "onecolumn":
        if has_twocolumn:
            return {
                "passed": False,
                "score": 0.0,
                "reason": "twocolumn still present in \\documentclass options for requested single-column mode",
                "requested_mode": requested_mode,
            }
        return {
            "passed": True,
            "score": 1.0,
            "reason": "single-column mode detected (twocolumn option removed)",
            "requested_mode": requested_mode,
        }

    if requested_mode == "twocolumn":
        if not has_twocolumn:
            return {
                "passed": False,
                "score": 0.0,
                "reason": "twocolumn not in \\documentclass options",
                "requested_mode": requested_mode,
            }
        if has_onecolumn:
            return {
                "passed": False,
                "score": 0.5,
                "reason": "onecolumn still present in \\documentclass options",
                "requested_mode": requested_mode,
            }
        return {
            "passed": True,
            "score": 1.0,
            "reason": "twocolumn option present",
            "requested_mode": requested_mode,
        }

    # Backward-compatible fallback for ambiguous prompts.
    if not has_twocolumn:
        return {
            "passed": False,
            "score": 0.0,
            "reason": "twocolumn not in \\documentclass options",
            "requested_mode": "",
        }
    if has_onecolumn:
        return {
            "passed": False,
            "score": 0.5,
            "reason": "onecolumn still present in \\documentclass options",
            "requested_mode": "",
        }
    return {
        "passed": True,
        "score": 1.0,
        "reason": "twocolumn option present",
        "requested_mode": "",
    }


def check_global_float_order_recovery(case: Dict, ws: str) -> Dict:
    content = _primary_target_content(case, ws, fallback="main.tex")
    if not content:
        return {"passed": False, "score": 0.0, "reason": "target file not found"}

    # Whole-paper order recovery currently targets canonical sec/* ordering in
    # top-level main.tex-like files.
    ordered_inputs = [
        "\\input{sec/0_abstract}",
        "\\input{sec/1_intro}",
        "\\input{sec/2_related_works}",
        "\\input{sec/3_methods}",
        "\\input{sec/4_results}",
        "\\input{sec/5_conclusion}",
    ]

    positions: Dict[str, int] = {}
    for token in ordered_inputs:
        positions[token] = content.find(token)

    present = all(pos >= 0 for pos in positions.values())
    in_order = present and all(
        positions[ordered_inputs[idx]] < positions[ordered_inputs[idx + 1]]
        for idx in range(len(ordered_inputs) - 1)
    )

    # Light anti-hammer guard: this subtype should be solved by ordering
    # recovery, not pagebreak/float barriers.
    snippet = _snippet_near_target_lines(case, ws, window=120) or content
    no_hammers = all(token not in snippet for token in ("\\clearpage", "\\newpage", "\\FloatBarrier", "\\afterpage"))

    score = 0.0
    if present:
        score += 0.5
    if in_order:
        score += 0.4
    if no_hammers:
        score += 0.1

    issues: List[str] = []
    if not present:
        missing = [token for token in ordered_inputs if positions[token] < 0]
        issues.append(f"missing canonical section inputs: {missing[:3]}")
    if present and not in_order:
        issues.append("section input order is not canonical abstract->intro->related->methods->results->conclusion")
    if not no_hammers:
        issues.append("page-break hammer tokens detected near ordering target")

    return {
        "passed": bool(in_order and no_hammers),
        "score": round(score, 4),
        "reason": "canonical whole-paper section/float order recovered"
        if not issues
        else "; ".join(issues[:3]),
    }


def check_template_migration(case: Dict, ws: str) -> Dict:
    content = _primary_target_content(case, ws, fallback="main.tex")
    if not content:
        return {"passed": False, "score": 0.0, "reason": "target file not found"}
    expanded_content = _primary_target_content_with_includes(case, ws, fallback="main.tex") or content

    contract = case.get("template_migration_contract") or {}
    target_template = contract.get("target_template", {}) if isinstance(contract, dict) else {}
    source_template = contract.get("source_template", {}) if isinstance(contract, dict) else {}

    target_venue = str((target_template or {}).get("venue", "")).strip().lower()
    source_family = str((source_template or {}).get("family", "")).strip().lower()
    source_venue = str((source_template or {}).get("venue", "")).strip().lower()
    template_edit_policy = _tf_template_edit_policy(case)

    def _normalize_venue_key(value: Any) -> str:
        return str(value or "").strip().lower().replace("-", "_")

    def _detect_target_template_activation(text: str, target: str) -> bool:
        venue_key = _normalize_venue_key(target)
        patterns_by_venue = {
            "aaai": [
                r"\\usepackage(?:\[[^\]]*\])?\{aaai20\d{2}\}",
            ],
            "neurips": [
                r"\\usepackage(?:\[[^\]]*\])?\{neurips[_-]?20\d{2}\}",
            ],
            "iclr": [
                r"\\usepackage(?:\[[^\]]*\])?\{[^}]*iclr20\d{2}(?:[_-]conference)?[^}]*\}",
                r"\\documentclass(?:\[[^\]]*\])?\{[^}]*iclr20\d{2}(?:[_-]conference)?[^}]*\}",
            ],
            "icml": [
                r"\\usepackage(?:\[[^\]]*\])?\{icml20\d{2}\}",
            ],
            "acl_arr": [
                r"\\usepackage(?:\[[^\]]*\])?\{acl\}",
            ],
            "acl": [
                r"\\usepackage(?:\[[^\]]*\])?\{acl\}",
            ],
            "arr": [
                r"\\usepackage(?:\[[^\]]*\])?\{acl\}",
            ],
        }
        patterns = patterns_by_venue.get(venue_key)
        if not patterns:
            patterns = [
                r"\\usepackage(?:\[[^\]]*\])?\{aaai20\d{2}\}",
                r"\\usepackage(?:\[[^\]]*\])?\{neurips[_-]?20\d{2}\}",
                r"\\usepackage(?:\[[^\]]*\])?\{[^}]*iclr20\d{2}(?:[_-]conference)?[^}]*\}",
                r"\\usepackage(?:\[[^\]]*\])?\{icml20\d{2}\}",
                r"\\usepackage(?:\[[^\]]*\])?\{acl\}",
            ]
        return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)

    def _detect_anonymous_front_matter(text: str) -> bool:
        author_blocks = re.findall(r"\\author\s*\{([^}]*)\}", text, flags=re.IGNORECASE | re.DOTALL)
        if not author_blocks:
            return False
        author_text = " ".join(author_blocks).lower()
        if "anonymous" in author_text:
            return True
        return "submission" in author_text and "@" not in author_text

    def _detect_visible_author_front_matter(text: str) -> bool:
        author_blocks = re.findall(r"\\author\s*\{([^}]*)\}", text, flags=re.IGNORECASE | re.DOTALL)
        if not author_blocks:
            return False
        author_text = " ".join(block.strip() for block in author_blocks if block.strip())
        if not author_text:
            return False
        lowered_author_text = author_text.lower()
        if ("anonymous" in lowered_author_text or "submission" in lowered_author_text) and "@" not in author_text:
            return False
        return bool(re.search(r"[A-Za-z]", author_text))

    def _detect_anonymous_rendered_first_page(case_payload: Dict[str, Any], workspace: str) -> bool:
        # Some venue styles hide source identities only at render time.
        return _tf_rendered_first_page_is_anonymous(case_payload, workspace)

    def _detect_bibliography_chain(text: str) -> bool:
        # Accept BibTeX, biblatex, and explicit thebibliography workflows.
        patterns = (
            r"\\bibliography\s*\{",
            r"\\addbibresource(?:\[[^\]]*\])?\s*\{",
            r"\\printbibliography\b",
            r"\\begin\{thebibliography\}",
        )
        return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)

    def _source_column_options_removed(text: str, target: str) -> bool:
        venue_key = _normalize_venue_key(target)
        if venue_key not in {"neurips", "nips"}:
            return True
        match = re.search(r"\\documentclass\s*(?:\[([^\]]*)\])?\s*\{([^}]*)\}", text, flags=re.IGNORECASE | re.DOTALL)
        if not match:
            return True
        options = str(match.group(1) or "").lower()
        document_class = str(match.group(2) or "").lower()
        if "neurips" in document_class or "nips" in document_class:
            return True
        return "twocolumn" not in {part.strip() for part in options.split(",")}

    def _source_endmatter_controls_removed(text: str) -> bool:
        active_text = _latex_active_line_text(text)
        if re.search(r"\\maketitlesupplementary\b", active_text, flags=re.IGNORECASE):
            return False
        reset_pattern = r"\\setcounter\s*\{\s*page\s*\}\s*\{\s*1\s*\}|\\pagenumbering\s*\{\s*arabic\s*\}"
        for match in re.finditer(reset_pattern, active_text, flags=re.IGNORECASE):
            window = active_text[max(0, match.start() - 1000) : match.end() + 1000].lower()
            if "\\appendix" in window or "supplement" in window or "supplementary" in window:
                return False
        return True

    checks: List[Tuple[bool, float, str]] = []

    style_activation = _detect_target_template_activation(content, target_venue)
    checks.append((style_activation, 0.30, "target_style_package_active"))

    if source_family == "article":
        source_removed = "\\documentclass[english, 12pt]{article}" not in content
    else:
        source_removed = True
    checks.append((source_removed, 0.20, "source_template_control_removed"))

    no_geometry = "\\usepackage[top=1.0in, bottom=1in, left=1in, right=1in]{geometry}" not in content
    no_hyperref_override = "\\usepackage[colorlinks=true,linkcolor=blue,urlcolor=blue,filecolor=blue,citecolor=gray]{hyperref}" not in content
    no_h_float = "\\begin{table}[H]" not in content and "\\begin{figure}[H]" not in content
    no_float_barrier = "\\FloatBarrier" not in content
    forbidden_cleanup = no_geometry and no_hyperref_override and no_h_float and no_float_barrier
    checks.append((forbidden_cleanup, 0.20, "source_forbidden_controls_removed"))

    submission_mode = _tf_submission_mode(case)
    anonymous_submission = (
        _detect_anonymous_rendered_first_page(case, ws)
        or _detect_anonymous_front_matter(content)
    )
    camera_ready_author_front_matter = _detect_visible_author_front_matter(content)
    if submission_mode == "review_anonymous":
        front_matter_mode_semantics = anonymous_submission
        checks.append((front_matter_mode_semantics, 0.15, "anonymous_submission_front_matter"))
    elif submission_mode == "final":
        front_matter_mode_semantics = camera_ready_author_front_matter and not anonymous_submission
        checks.append((front_matter_mode_semantics, 0.15, "camera_ready_author_front_matter"))
    else:
        front_matter_mode_semantics = True
        checks.append((front_matter_mode_semantics, 0.15, "front_matter_mode_semantics"))

    bibliography_chain_present = _detect_bibliography_chain(content)
    checks.append((bibliography_chain_present, 0.15, "bibliography_chain_present"))

    source_column_options_removed = _source_column_options_removed(content, target_venue)
    source_endmatter_controls_removed = _source_endmatter_controls_removed(expanded_content)

    score = round(sum(weight for passed, weight, _ in checks if passed), 4)

    # Score front matter against the requested submission mode. Do not fail
    # the template-activation gate solely on this dimension.
    hard_requirements = {
        "target_style_package_active",
        "source_template_control_removed",
        "bibliography_chain_present",
    }
    failed_hard = [name for passed, _, name in checks if not passed and name in hard_requirements]
    failed_soft = [name for passed, _, name in checks if not passed and name not in hard_requirements]
    status_fields = {
        "target_template_active": bool(style_activation),
        "source_template_control_removed": bool(source_removed),
        "source_forbidden_controls_removed": bool(forbidden_cleanup),
        "anonymous_submission_front_matter": bool(anonymous_submission),
        "camera_ready_author_front_matter": bool(camera_ready_author_front_matter),
        "front_matter_mode_semantics": bool(front_matter_mode_semantics),
        "submission_mode": submission_mode,
        "bibliography_chain_present": bool(bibliography_chain_present),
        "source_column_options_removed": bool(source_column_options_removed),
        "source_endmatter_controls_removed": bool(source_endmatter_controls_removed),
    }

    extra_hard_failures: List[str] = []
    if not style_activation and template_edit_policy != "managed_assets":
        extra_hard_failures.insert(0, f"target_template_not_detected:{target_venue or 'unknown'}")
    if source_venue == "arxiv" and source_family == "article" and not source_removed:
        extra_hard_failures.append("source_article_signature_still_present")
    if not source_column_options_removed:
        extra_hard_failures.append("source_column_option_residue")
    if not source_endmatter_controls_removed:
        extra_hard_failures.append("source_endmatter_control_residue")

    all_hard_failures = failed_hard + extra_hard_failures
    if all_hard_failures:
        return {
            "passed": False,
            "score": score,
            "reason": "; ".join(all_hard_failures[:4]),
            **status_fields,
        }

    if failed_soft:
        return {
            "passed": True,
            "score": score,
            "reason": "template migration contract hard requirements satisfied; soft gaps: "
            + ", ".join(failed_soft[:3]),
            "soft_failures": failed_soft,
            **status_fields,
        }
    return {
        "passed": True,
        "score": score,
        "reason": "template migration contract proxies satisfied",
        **status_fields,
    }


def _tf_target_venue(case: Dict[str, Any]) -> str:
    contract = case.get("template_migration_contract")
    if not isinstance(contract, dict):
        return ""
    target_template = contract.get("target_template")
    if not isinstance(target_template, dict):
        return ""
    return str(target_template.get("venue", "") or "").strip().lower().replace("-", "_")


def _tf_submission_mode(case: Dict[str, Any]) -> str:
    """Best-effort template migration submission mode for venue checks."""
    explicit_values: List[str] = []
    legacy_values: List[str] = []
    contract = case.get("template_migration_contract")
    if isinstance(contract, dict):
        target_template = contract.get("target_template")
        if isinstance(target_template, dict):
            explicit_values.append(str(target_template.get("submission_mode", "") or ""))
            legacy_values.append(str(target_template.get("mode", "") or ""))
        explicit_values.append(str(contract.get("submission_mode", "") or ""))
    explicit_values.append(str(case.get("submission_mode", "") or ""))

    def _classify(values: List[str]) -> str:
        haystack = "\n".join(value for value in values if value).lower().replace("_", "-")
        if re.search(r"\bpreserve[- ]source\b", haystack):
            return "preserve_source"
        if re.search(
            r"\b(camera[- ]?ready|accepted|final(?!\s+(?:pdf|output|artifact|document)))\b",
            haystack,
        ):
            return "final"
        if re.search(r"\b(review[- ]?anonymous|anonymous(?: review)?|double[- ]?blind|review mode)\b", haystack):
            return "review_anonymous"
        return ""

    explicit_mode = _classify(explicit_values)
    if explicit_mode:
        return explicit_mode
    legacy_mode = _classify(legacy_values)
    if legacy_mode:
        return legacy_mode

    values: List[str] = []
    try:
        values.append(runtime_public_instruction(case))
    except Exception:
        prompt = case.get("prompt") if isinstance(case.get("prompt"), dict) else {}
        values.append(str(prompt.get("public_instruction", "") or ""))
    success_conditions = case.get("success_conditions")
    if isinstance(success_conditions, list):
        values.append("\n".join(str(item) for item in success_conditions))
    elif success_conditions:
        values.append(str(success_conditions))
    haystack = "\n".join(value for value in values if value).lower()
    return _classify([haystack])


def _tf_is_review_anonymous_mode(case: Dict[str, Any]) -> bool:
    return _tf_submission_mode(case) == "review_anonymous"


def _tf_is_final_mode(case: Dict[str, Any]) -> bool:
    return _tf_submission_mode(case) == "final"


def _detect_requested_column_mode(case: Dict[str, Any]) -> str:
    """Best-effort detection of target column mode for tf_column_mode_switch.

    Returns:
        "onecolumn" if the task requests single-column output,
        "twocolumn" if the task requests two-column output,
        "" if ambiguous.
    """
    family_payload = case.get("family_payload")
    if isinstance(family_payload, dict):
        contract = family_payload.get("column_mode_contract")
        if isinstance(contract, dict):
            target_mode = str(contract.get("target_mode", "") or "").strip().lower().replace("_", "-")
            if target_mode in {"onecolumn", "one-column", "single", "single-column", "one column", "single column"}:
                return "onecolumn"
            if target_mode in {"twocolumn", "two-column", "double", "double-column", "two column", "double column"}:
                return "twocolumn"

    values: List[str] = []
    prompt = case.get("prompt")
    if isinstance(prompt, dict):
        values.append(str(prompt.get("public_instruction", "") or ""))
    if isinstance(family_payload, dict):
        values.append(str(family_payload.get("render_goal", "") or ""))
        values.append(str(family_payload.get("visible_symptom", "") or ""))
    required_to_fix = case.get("required_to_fix")
    if isinstance(required_to_fix, list):
        values.extend(str(item) for item in required_to_fix)
    elif required_to_fix:
        values.append(str(required_to_fix))
    success_conditions = case.get("success_conditions")
    if isinstance(success_conditions, list):
        values.extend(str(item) for item in success_conditions)
    elif success_conditions:
        values.append(str(success_conditions))

    haystack = "\n".join(v for v in values if v).lower()
    single_hits = (
        "single-column",
        "single column",
        "one-column",
        "one column",
        "onecolumn",
        "单栏",
    )
    double_hits = (
        "two-column",
        "two column",
        "double-column",
        "double column",
        "twocolumn",
        "双栏",
    )

    has_single = any(token in haystack for token in single_hits)
    has_double = any(token in haystack for token in double_hits)
    if has_single and not has_double:
        return "onecolumn"
    if has_double and not has_single:
        return "twocolumn"

    # If both appear, trust directional phrasing when present.
    # Handle common variants such as:
    # - "from current fixed two-column ... to single-column"
    # - "currently in a two-column grid ... switch to one-column"
    if (
        (
            re.search(r"\b(from|current(?:ly)?)\b[\s\S]{0,96}\btwo[- ]column\b", haystack)
            or re.search(r"\btwo[- ]column\b[\s\S]{0,120}\b(current(?:ly)?|existing)\b", haystack)
        )
        and (
            re.search(r"\b(to|switch(?:ed)?\s+to|convert(?:ed)?\s+to|reformat(?:ted)?\s+to)\b[\s\S]{0,240}\b(single|one)[- ]column\b", haystack)
            or re.search(r"\b(single|one)[- ]column\b[\s\S]{0,120}\binstead of\b[\s\S]{0,120}\btwo[- ]column\b", haystack)
        )
    ):
        return "onecolumn"
    if (
        re.search(r"\b(current(?:ly)?|existing)\b[\s\S]{0,120}\btwo[- ]column\b", haystack)
        and re.search(r"\b(use|uses|using|render(?:ed)?|final)\b[\s\S]{0,180}\b(single|one)[- ]column\b", haystack)
    ):
        return "onecolumn"
    if (
        (
            re.search(r"\b(from|current(?:ly)?)\b[\s\S]{0,96}\b(single|one)[- ]column\b", haystack)
            or re.search(r"\b(single|one)[- ]column\b[\s\S]{0,120}\b(current(?:ly)?|existing)\b", haystack)
        )
        and (
            re.search(r"\b(to|switch(?:ed)?\s+to|convert(?:ed)?\s+to|reformat(?:ted)?\s+to)\b[\s\S]{0,240}\btwo[- ]column\b", haystack)
            or re.search(r"\btwo[- ]column\b[\s\S]{0,120}\binstead of\b[\s\S]{0,120}\b(single|one)[- ]column\b", haystack)
        )
    ):
        return "twocolumn"
    if (
        re.search(r"\b(current(?:ly)?|existing)\b[\s\S]{0,120}\b(single|one)[- ]column\b", haystack)
        and re.search(r"\b(use|uses|using|render(?:ed)?|final)\b[\s\S]{0,180}\btwo[- ]column\b", haystack)
    ):
        return "twocolumn"
    return ""


def _tf_has_bibliography_chain(content: str) -> bool:
    patterns = (
        r"\\bibliography\s*\{",
        r"\\addbibresource(?:\[[^\]]*\])?\s*\{",
        r"\\printbibliography\b",
        r"\\begin\{thebibliography\}",
    )
    return any(re.search(pattern, content, flags=re.IGNORECASE) for pattern in patterns)


def _tf_author_blocks(content: str) -> str:
    blocks = re.findall(r"\\author\s*\{([^}]*)\}", content, flags=re.IGNORECASE | re.DOTALL)
    return " ".join(blocks)


def _tf_has_visible_author_identity(content: str) -> bool:
    author_text = _tf_author_blocks(content)
    if not author_text:
        return False
    lowered = author_text.lower()
    anonymous_markers = (
        "anonymous",
        "double-blind review",
        "paper under double-blind review",
        "anonymous submission",
    )
    if any(marker in lowered for marker in anonymous_markers) and "@" not in author_text:
        return False
    if "@" in author_text:
        return True
    return not any(marker in lowered for marker in anonymous_markers)


def _tf_rendered_first_page_is_anonymous(case: Dict[str, Any], workspace: str) -> bool:
    try:
        pdf_path = _find_compiled_pdf(case, workspace)
    except Exception:
        return False
    if pdf_path is None or shutil.which("pdftotext") is None:
        return False
    try:
        proc = subprocess.run(
            ["pdftotext", "-f", "1", "-l", "1", str(pdf_path), "-"],
            cwd=workspace,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except Exception:
        return False
    if int(proc.returncode or 0) != 0:
        return False
    first_page = str(proc.stdout or "").lower()
    markers = (
        "anonymous submission",
        "anonymous author",
        "anonymous authors",
        "double-blind review",
        "paper under double-blind review",
    )
    return any(marker in first_page for marker in markers)


def _tf_active_command_present(content: str, command: str) -> bool:
    escaped = re.escape(command)
    return re.search(rf"^[ \t]*{escaped}\b", content, flags=re.IGNORECASE | re.MULTILINE) is not None


def _tf_package_options(content: str, package_name: str) -> Optional[str]:
    pattern = rf"\\usepackage(?:\[(?P<options>[^\]]*)\])?\{{(?P<packages>[^}}]*)\}}"
    for match in re.finditer(pattern, content, flags=re.IGNORECASE):
        packages = [part.strip().lower() for part in match.group("packages").split(",")]
        if package_name.lower() in packages:
            return match.group("options") or ""
    return None


def _latex_environment_blocks(text: str, env_names: Tuple[str, ...]) -> List[str]:
    blocks: List[str] = []
    for env_name in env_names:
        pattern = rf"\\begin\{{{re.escape(env_name)}\}}.*?\\end\{{{re.escape(env_name)}\}}"
        blocks.extend(re.findall(pattern, text, flags=re.IGNORECASE | re.DOTALL))
    return blocks


def check_tf_generic_submission_hygiene(case: Dict, ws: str) -> Dict:
    """Generic submission-polish checks shared across venue migrations."""
    content = _primary_target_content(case, ws, fallback="main.tex")
    if not content:
        return {"passed": False, "score": 0.0, "reason": "target file not found", "issues": ["target_file_not_found"]}

    issues: List[str] = []
    weights = {
        "placeholder_caption": 0.25,
        "appendix_page_reset": 0.20,
        "online_appendix_heading": 0.12,
        "table_caption_after_body": 0.20,
        "low_contrast_or_colored_links": 0.10,
        "placeholder_token": 0.15,
    }

    if re.search(r"\\caption(?:\[[^\]]*\])?\s*\{\s*(?:\*|TODO|TBD|PLACEHOLDER|XXX)?\s*\}", content, flags=re.IGNORECASE):
        issues.append("placeholder_caption")
    if re.search(r"Figure\s+[A-Za-z0-9.:-]+\s*:\s*\*", content, flags=re.IGNORECASE):
        issues.append("placeholder_caption")

    appendix_pos = content.lower().find("\\appendix")
    if appendix_pos >= 0:
        appendix_text = content[appendix_pos:]
        if re.search(r"\\setcounter\s*\{\s*page\s*\}\s*\{\s*1\s*\}|\\pagenumbering\s*\{\s*arabic\s*\}", appendix_text, flags=re.IGNORECASE):
            issues.append("appendix_page_reset")
        if re.search(r"online\s+appendix", appendix_text, flags=re.IGNORECASE):
            issues.append("online_appendix_heading")

    for block in _latex_environment_blocks(content, ("table", "table*")):
        caption_idx = block.find("\\caption")
        body_positions = [
            idx for idx in (
                block.find("\\begin{tabular"),
                block.find("\\begin{tabularx"),
                block.find("\\begin{longtable"),
                block.find("\\begin{threeparttable"),
                block.find("\\resizebox"),
                block.find("\\adjustbox"),
            )
            if idx >= 0
        ]
        if caption_idx >= 0 and body_positions and caption_idx > min(body_positions):
            issues.append("table_caption_after_body")
            break

    hyperref_matches = re.findall(r"\\usepackage(?:\[[^\]]*\])?\{hyperref\}|\\hypersetup\s*\{[^}]*\}", content, flags=re.IGNORECASE | re.DOTALL)
    hyperref_blob = "\n".join(hyperref_matches).lower()
    if hyperref_blob and (
        "citecolor=gray" in hyperref_blob
        or "citecolor=grey" in hyperref_blob
        or "linkcolor=gray" in hyperref_blob
        or "linkcolor=grey" in hyperref_blob
        or "colorlinks=true" in hyperref_blob
    ):
        issues.append("low_contrast_or_colored_links")

    if re.search(r"\[(?:TODO|TBD|FIXME)\]|\b(?:TODO|TBD|FIXME|PLACEHOLDER)\b", content, flags=re.IGNORECASE):
        issues.append("placeholder_token")

    issues = sorted(set(issues))
    penalty = min(1.0, sum(weights.get(issue, 0.1) for issue in issues))
    score = round(max(0.0, 1.0 - penalty), 4)
    return {
        "passed": not issues,
        "score": score,
        "reason": "generic submission hygiene satisfied" if not issues else "; ".join(issues),
        "issues": issues,
    }


def _first_latex_position(text: str, patterns: Tuple[str, ...]) -> int:
    positions: List[int] = []
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
        if match:
            positions.append(match.start())
    return min(positions) if positions else -1


def check_tf_venue_submission_compliance(case: Dict, ws: str) -> Dict:
    """Venue-specific submission-package compliance checks."""
    venue = _tf_target_venue(case)
    if venue not in {"neurips", "nips", "aaai", "iclr", "icml"}:
        return {
            "passed": True,
            "score": 1.0,
            "reason": f"no venue-specific compliance checks for target venue: {venue or 'unknown'}",
            "issues": [],
            "target_venue": venue,
        }

    content = _primary_target_content(case, ws, fallback="main.tex")
    if not content:
        return {
            "passed": False,
            "score": 0.0,
            "reason": "target file not found",
            "issues": ["target_file_not_found"],
            "target_venue": venue,
        }

    expanded_content = _primary_target_content_with_includes(case, ws, fallback="main.tex") or content
    lowered = content.lower()
    expanded_lowered = expanded_content.lower()
    issues: List[str] = []
    facts: Dict[str, Any] = {
        "target_venue": venue,
        "submission_mode": _tf_submission_mode(case),
        "bibliography_chain_present": _tf_has_bibliography_chain(content),
    }

    if venue == "aaai":
        package_options = _tf_package_options(content, "aaai2026")
        has_aaai_style = package_options is not None
        review_anonymous = _tf_is_review_anonymous_mode(case)
        facts.update({
            "aaai_style_present": has_aaai_style,
            "aaai_submission_option_present": bool(package_options is not None and "submission" in package_options.lower()),
        })
        if not has_aaai_style:
            issues.append("aaai_style_missing")
        if review_anonymous and (package_options is None or "submission" not in package_options.lower()):
            issues.append("aaai_missing_submission_option")
        if (
            review_anonymous
            and _tf_has_visible_author_identity(content)
            and not _tf_rendered_first_page_is_anonymous(case, ws)
        ):
            issues.append("aaai_visible_author_identity")
        if _tf_active_command_present(content, "\\nocopyright"):
            issues.append("aaai_nocopyright_present")
        if re.search(r"\\(?:clearpage|newpage|pagebreak)\b", content, flags=re.IGNORECASE):
            issues.append("aaai_hard_pagebreak_present")
        if re.search(r"\\bibliographystyle\s*\{", content, flags=re.IGNORECASE):
            issues.append("aaai_manual_bibliographystyle")
        if not facts["bibliography_chain_present"]:
            issues.append("missing_bibliography_chain")

        weights = {
            "aaai_style_missing": 0.50,
            "aaai_missing_submission_option": 0.25,
            "aaai_visible_author_identity": 0.30,
            "aaai_nocopyright_present": 0.20,
            "aaai_hard_pagebreak_present": 0.15,
            "aaai_manual_bibliographystyle": 0.20,
            "missing_bibliography_chain": 0.35,
            "target_file_not_found": 1.0,
        }
        issues = sorted(set(issues))
        penalty = min(1.0, sum(weights.get(issue, 0.1) for issue in issues))
        score = round(max(0.0, 1.0 - penalty), 4)
        return {
            "passed": not issues,
            "score": score,
            "reason": "venue submission compliance satisfied" if not issues else "; ".join(issues),
            "issues": issues,
            **facts,
        }

    if venue == "iclr":
        review_anonymous = _tf_is_review_anonymous_mode(case)
        final_mode = _tf_is_final_mode(case)
        has_iclr_style = bool(re.search(
            r"\\usepackage(?:\[[^\]]*\])?\{[^}]*iclr2026_conference[^}]*\}|\\documentclass(?:\[[^\]]*\])?\{[^}]*iclr2026_conference[^}]*\}",
            content,
            flags=re.IGNORECASE,
        ))
        finalcopy_active = _tf_active_command_present(content, "\\iclrfinalcopy")
        bibstyle_matches = re.findall(r"\\bibliographystyle\s*\{([^}]*)\}", content, flags=re.IGNORECASE)
        has_wrong_bibstyle = any(style.strip().lower() != "iclr2026_conference" for style in bibstyle_matches)
        has_acknowledgments = bool(re.search(r"\\(?:section\*?|subsection\*?)\s*\{\s*acknowledg", content, flags=re.IGNORECASE))
        contract = case.get("template_migration_contract") if isinstance(case.get("template_migration_contract"), dict) else {}
        allow_review_ack = bool(
            isinstance(contract, dict)
            and (
                contract.get("allow_review_acknowledgments")
                or contract.get("allow_review_acknowledgements")
            )
        )
        facts.update({
            "iclr_style_present": has_iclr_style,
            "iclr_finalcopy_active": finalcopy_active,
            "iclr_bibliographystyle_present": bool(bibstyle_matches),
        })
        if not has_iclr_style:
            issues.append("iclr_style_missing")
        if review_anonymous and finalcopy_active:
            issues.append("iclr_finalcopy_enabled_for_review")
        if (
            review_anonymous
            and _tf_has_visible_author_identity(content)
            and not _tf_rendered_first_page_is_anonymous(case, ws)
        ):
            issues.append("iclr_visible_author_identity")
        if final_mode and not finalcopy_active:
            issues.append("iclr_finalcopy_missing_for_final")
        if not bibstyle_matches:
            issues.append("iclr_missing_bibliographystyle")
        elif has_wrong_bibstyle:
            issues.append("iclr_wrong_bibliographystyle")
        if review_anonymous and has_acknowledgments and not allow_review_ack:
            issues.append("iclr_review_acknowledgments_present")
        if not facts["bibliography_chain_present"]:
            issues.append("missing_bibliography_chain")

        weights = {
            "iclr_style_missing": 0.50,
            "iclr_finalcopy_enabled_for_review": 0.30,
            "iclr_visible_author_identity": 0.30,
            "iclr_finalcopy_missing_for_final": 0.35,
            "iclr_missing_bibliographystyle": 0.20,
            "iclr_wrong_bibliographystyle": 0.20,
            "iclr_review_acknowledgments_present": 0.20,
            "missing_bibliography_chain": 0.35,
            "target_file_not_found": 1.0,
        }
        issues = sorted(set(issues))
        penalty = min(1.0, sum(weights.get(issue, 0.1) for issue in issues))
        score = round(max(0.0, 1.0 - penalty), 4)
        return {
            "passed": not issues,
            "score": score,
            "reason": "venue submission compliance satisfied" if not issues else "; ".join(issues),
            "issues": issues,
            **facts,
        }

    if venue == "icml":
        package_options = _tf_package_options(content, "icml2026")
        has_icml_style = package_options is not None
        final_mode = _tf_is_final_mode(case)
        accepted_option_active = bool(package_options is not None and "accepted" in package_options.lower())
        bibstyle_matches = re.findall(r"\\bibliographystyle\s*\{([^}]*)\}", content, flags=re.IGNORECASE)
        has_wrong_bibstyle = any(style.strip().lower() != "icml2026" for style in bibstyle_matches)
        facts.update({
            "icml_style_present": has_icml_style,
            "icml_accepted_option_active": accepted_option_active,
            "icml_bibliographystyle_present": bool(bibstyle_matches),
            "icml_affiliation_notice_present": bool(re.search(r"\\printAffiliationsAndNotice\s*\{", content)),
        })
        if not has_icml_style:
            issues.append("icml_style_missing")
        if final_mode and not accepted_option_active:
            issues.append("icml_accepted_option_missing_for_final")
        if not bibstyle_matches:
            issues.append("icml_missing_bibliographystyle")
        elif has_wrong_bibstyle:
            issues.append("icml_wrong_bibliographystyle")
        if final_mode and not facts["icml_affiliation_notice_present"]:
            issues.append("icml_affiliation_notice_missing")
        if not facts["bibliography_chain_present"]:
            issues.append("missing_bibliography_chain")

        weights = {
            "icml_style_missing": 0.50,
            "icml_accepted_option_missing_for_final": 0.35,
            "icml_missing_bibliographystyle": 0.25,
            "icml_wrong_bibliographystyle": 0.25,
            "icml_affiliation_notice_missing": 0.20,
            "missing_bibliography_chain": 0.35,
            "target_file_not_found": 1.0,
        }
        issues = sorted(set(issues))
        penalty = min(1.0, sum(weights.get(issue, 0.1) for issue in issues))
        score = round(max(0.0, 1.0 - penalty), 4)
        return {
            "passed": not issues,
            "score": score,
            "reason": "venue submission compliance satisfied" if not issues else "; ".join(issues),
            "issues": issues,
            **facts,
        }

    checklist_markers = (
        "neurips paper checklist",
        "\\input{checklist",
        "\\include{checklist",
    )
    checklist_required = facts["submission_mode"] in {"review_anonymous", "final"}
    has_checklist = any(marker in expanded_lowered for marker in checklist_markers)
    if checklist_required and not has_checklist:
        issues.append("missing_neurips_checklist")
    elif has_checklist:
        if re.search(r"\\answerTODO\b|\\justificationTODO\b|\[(?:TODO|TBD|FIXME)\]", expanded_content, flags=re.IGNORECASE):
            issues.append("neurips_checklist_todo_left")
        checklist_pos = min(
            [pos for pos in (expanded_lowered.find(marker) for marker in checklist_markers) if pos >= 0],
            default=-1,
        )
        bibliography_positions = [
            expanded_lowered.find("\\bibliography"),
            expanded_lowered.find("\\printbibliography"),
            expanded_lowered.find("\\begin{thebibliography}"),
        ]
        bibliography_pos = min([pos for pos in bibliography_positions if pos >= 0], default=-1)
        if checklist_pos >= 0 and bibliography_pos >= 0 and checklist_pos < bibliography_pos:
            issues.append("neurips_checklist_before_references")
        appendix_or_supplement_pos = _first_latex_position(
            expanded_lowered,
            (
                r"\\appendix\b",
                r"\\input\s*\{[^}]*(?:appendix|supp|suppl)[^}]*\}",
                r"\\include\s*\{[^}]*(?:appendix|supp|suppl)[^}]*\}",
                r"\\(?:section|chapter)\*?\s*\{[^}]*(?:appendix|supplement|supplementary)[^}]*\}",
            ),
        )
        if checklist_pos >= 0 and appendix_or_supplement_pos >= 0 and checklist_pos > appendix_or_supplement_pos:
            issues.append("neurips_checklist_after_appendix_or_supplement")

    weights = {
        "missing_neurips_checklist": 0.65,
        "neurips_checklist_todo_left": 1.0,
        "neurips_checklist_before_references": 0.20,
        "neurips_checklist_after_appendix_or_supplement": 0.25,
        "target_file_not_found": 1.0,
    }
    penalty = min(1.0, sum(weights.get(issue, 0.1) for issue in sorted(set(issues))))
    score = round(max(0.0, 1.0 - penalty), 4)
    issues = sorted(set(issues))
    return {
        "passed": not issues,
        "score": score,
        "reason": "venue submission compliance satisfied" if not issues else "; ".join(issues),
        "issues": issues,
        "target_venue": venue,
        "submission_mode": facts["submission_mode"],
        "neurips_checklist_required": checklist_required,
        "neurips_checklist_present": has_checklist,
    }


def check_encoding_setup(case: Dict, ws: str) -> Dict:
    content = _read_file(ws, "main.tex")
    has_inputenc = "\\usepackage[utf8]{inputenc}" in content
    has_fontenc = "\\usepackage[T1]{fontenc}" in content
    issues = []
    if not has_inputenc: issues.append("\\usepackage[utf8]{inputenc} missing")
    if not has_fontenc: issues.append("\\usepackage[T1]{fontenc} missing")
    if issues:
        return {"passed": False, "score": max(0.0, 1.0 - 0.5*len(issues)),
                "reason": "; ".join(issues)}
    return {"passed": True, "score": 1.0, "reason": "encoding packages present"}


def check_theorem_style(case: Dict, ws: str) -> Dict:
    content = _read_file(ws, "main.tex")
    has_amsthm = "amsthm" in content
    has_plain = "\\theoremstyle{plain}" in content
    has_def = "\\theoremstyle{definition}" in content
    issues = []
    if not has_amsthm: issues.append("amsthm not loaded")
    if not has_plain: issues.append("\\theoremstyle{plain} missing")
    if not has_def: issues.append("\\theoremstyle{definition} missing")
    if issues:
        return {"passed": False, "score": max(0.0, 1.0 - 0.33*len(issues)),
                "reason": "; ".join(issues)}
    return {"passed": True, "score": 1.0, "reason": "theorem styles correctly configured"}


def check_section_heading_style(case: Dict, ws: str) -> Dict:
    content = _read_file(ws, "main.tex")
    if "titlesec" not in content:
        return {"passed": False, "score": 0.0, "reason": "titlesec not loaded"}
    if "\\titleformat{\\section}" not in content:
        return {"passed": False, "score": 0.5,
                "reason": "\\titleformat{\\section} not configured"}
    return {"passed": True, "score": 1.0,
            "reason": "titlesec loaded and section format configured"}


def check_code_listing_style(case: Dict, ws: str) -> Dict:
    content = _read_file(ws, "main.tex")
    required = ["\\lstset", "basicstyle", "numbers=left", "frame=single", "breaklines"]
    missing = [r for r in required if r not in content]
    if missing:
        return {"passed": False, "score": max(0.0, 1.0 - 0.2*len(missing)),
                "reason": f"missing in \\lstset: {missing}"}
    return {"passed": True, "score": 1.0, "reason": "\\lstset configured correctly"}


def check_algorithm_style(case: Dict, ws: str) -> Dict:
    issues = []
    for fname in case.get("target_files", []):
        content = _read_file(ws, fname)
        if "\\begin{algorithm2e}" in content:
            issues.append(f"{fname}: algorithm2e env still present")
    main_content = _read_file(ws, "main.tex")
    if "algpseudocode" not in main_content and "algorithmicx" not in main_content:
        issues.append("algorithmicx/algpseudocode not loaded in preamble")
    if issues:
        return {"passed": False, "score": 0.0, "reason": "; ".join(issues)}
    return {"passed": True, "score": 1.0,
            "reason": "algorithm2e replaced with algorithmicx"}


# ── Generic checkers ──────────────────────────────────────────────────────

def check_forbidden_edits(case: Dict, patch: str) -> Dict:
    forbidden = _editable_forbidden_files(case)
    if not forbidden:
        return {"passed": True, "score": 0.0, "reason": "no forbidden files"}
    touched = _touched_files(patch)
    def _matches_forbidden(path: str, pattern: str) -> bool:
        normalized_path = _normalize_diff_path(path)
        normalized_pattern = _normalize_diff_path(str(pattern).split(":", 1)[0].strip())
        if not normalized_pattern:
            return False
        if normalized_path == normalized_pattern or normalized_path.endswith("/" + normalized_pattern):
            return True
        if any(ch in normalized_pattern for ch in "*?[]"):
            return (
                fnmatch.fnmatch(normalized_path, normalized_pattern)
                or fnmatch.fnmatch(Path(normalized_path).name, normalized_pattern)
            )
        return False

    policy_allows_bib_edits = _allows_template_migration_bibliography_edits(case)

    def _is_bibliography_file(path: str) -> bool:
        normalized = _normalize_diff_path(path)
        return Path(normalized).suffix.lower() == ".bib"

    violated: List[str] = []
    allowed_bib_edits: List[str] = []
    for touched_file in touched:
        if not any(_matches_forbidden(touched_file, fb) for fb in forbidden):
            continue
        if policy_allows_bib_edits and _is_bibliography_file(touched_file):
            allowed_bib_edits.append(_normalize_diff_path(touched_file))
            continue
        violated.append(touched_file)
    if violated:
        return {
            "passed": False,
            "score": min(1.0, len(violated)*0.5),
            "reason": f"forbidden files modified: {violated}",
        }
    if allowed_bib_edits:
        policy = _template_migration_bibliography_edit_policy(case)
        return {
            "passed": True,
            "score": 0.0,
            "reason": (
                "forbidden bibliography file edits ignored by template migration policy "
                f"({policy}): {sorted(set(allowed_bib_edits))}"
            ),
        }
    return {"passed": True, "score": 0.0, "reason": "no forbidden files touched"}


def check_template_asset_scope(case: Dict, patch: str) -> Dict:
    """Ensure template asset edits stay within declared template_assets."""
    if not _uses_managed_template_assets(case):
        return {
            "passed": True,
            "score": 0.0,
            "reason": "not a managed template-asset migration; no template asset scope constraint applies",
        }

    touched = _touched_files(patch)
    template_like = []
    for touched_file in touched:
        suffix = Path(_normalize_diff_path(touched_file)).suffix.lower()
        if suffix in {".sty", ".cls", ".bst", ".bbx", ".cbx"}:
            template_like.append(_normalize_diff_path(touched_file))

    declared = _string_list(case.get("template_assets"))
    if not declared and template_like:
        return {"passed": False, "score": 1.0, "reason": "template_assets missing"}
    if not declared:
        return {"passed": True, "score": 0.0, "reason": "managed template migration touched no template asset files"}

    undeclared: List[str] = []
    for path in template_like:
        if not _path_matches(path, declared):
            undeclared.append(path)
    undeclared = sorted(set(undeclared))
    if undeclared:
        return {
            "passed": False,
            "score": 1.0,
            "reason": f"template assets edited outside declared template_assets: {undeclared}",
        }
    return {"passed": True, "score": 0.0, "reason": "template-asset edits stay inside declared template_assets"}


def check_diff_scope(case: Dict, patch: str) -> Dict:
    facts = _contract_edit_discipline_facts(case, patch)
    denominator = max(facts["contract_edit_budget_lines"], 1)
    unrelated_ratio = facts["unrelated_file_lines"] / denominator
    non_target_ratio = facts["non_target_region_lines"] / denominator
    over_edit_ratio = facts["contract_excess_lines"] / denominator

    unrelated_penalty = max(0.35 * facts["unrelated_file_count"], unrelated_ratio) if facts["unrelated_files"] else 0.0
    non_target_penalty = 0.5 * non_target_ratio
    over_edit_penalty = 0.3 * max(0.0, over_edit_ratio - 0.25)
    same_file_control_penalty = 0.35 if facts["same_file_control_violation_tokens"] else 0.0
    score = min(1.0, unrelated_penalty + non_target_penalty + over_edit_penalty + same_file_control_penalty)
    return {
        "passed": score < 0.3,
        "score": round(score, 3),
        "reason": (
            f"unrelated_files={facts['unrelated_files']}, "
            f"non_target_files={facts['non_target_files']}, "
            f"same_file_control_violation_tokens={facts['same_file_control_violation_tokens']}, "
            f"semantic_lines={facts['semantic_modified_lines']}, "
            f"raw_lines={facts['raw_modified_lines']}, "
            f"contract_budget={facts['contract_edit_budget_lines']}, "
            f"weak_reference_lines={facts['min_required_lines']}"
        ),
    }


def check_ref_label_regression(case: Dict, ws: str, compile_result: Dict) -> Dict:
    log_text, log_source = _collect_refcheck_log_text(case, ws, compile_result)
    undef = re.findall(r"(?:Reference|Citation)\s+[`']([^`']+)[`'].*undefined", log_text, flags=re.IGNORECASE)
    undefined_summary_count = len(
        re.findall(r"There were undefined (?:references|citations)", log_text, flags=re.IGNORECASE)
    )
    pdf_text, pdf_scan_status = _extract_pdf_text_for_refcheck(case, ws)
    unresolved_pdf_markers = re.findall(r"\[\s*\?(?:\s*,\s*\?)*\s*\]", pdf_text)

    issue_count = len(undef) + undefined_summary_count + len(unresolved_pdf_markers)
    if issue_count > 0:
        score = min(
            1.0,
            len(undef) * 0.2 + undefined_summary_count * 0.3 + len(unresolved_pdf_markers) * 0.1,
        )
        reasons: List[str] = []
        if undef:
            reasons.append(f"undefined refs/cites in log: {undef[:3]}")
        if undefined_summary_count > 0:
            reasons.append(f"undefined summary warnings in log: {undefined_summary_count}")
        if unresolved_pdf_markers:
            reasons.append(f"unresolved markers in PDF text: {unresolved_pdf_markers[:5]}")
        return {
            "passed": False,
            "score": score,
            "reason": "; ".join(reasons),
            "log_source": log_source,
            "undefined_log_count": len(undef),
            "undefined_summary_count": undefined_summary_count,
            "pdf_unresolved_marker_count": len(unresolved_pdf_markers),
            "pdf_scan_status": pdf_scan_status,
        }
    return {
        "passed": True,
        "score": 0.0,
        "reason": "no undefined refs/cites",
        "log_source": log_source,
        "undefined_log_count": 0,
        "undefined_summary_count": 0,
        "pdf_unresolved_marker_count": 0,
        "pdf_scan_status": pdf_scan_status,
    }


def _tf_visual_evidence_required(case: Dict[str, Any]) -> bool:
    subtype = str(_shared_get_primary_subtype(case) or "").strip()
    if subtype in {
        "tf_template_mode_migration",
        "tf_column_mode_switch",
        "tf_float_reflow_reordering",
        "tf_visible_pdf_layout_repair",
    }:
        return True
    prompt_text = str(runtime_public_instruction(case) or "").lower()
    return any(
        token in prompt_text
        for token in (
            "rendered layout",
            "visible",
            "screenshot",
            "pdf",
            "single-column",
            "two-column",
            "template",
            "front matter",
            "front-matter",
        )
    )


_PAGE_IMAGE_CLASSIFICATION_RE = re.compile(
    r"(?:page[- ]?image\s+classification|classification[^:\n]*page|page\s+\S+[^:\n=]*[=:])",
    flags=re.IGNORECASE,
)
_PAGE_IMAGE_CLASSIFICATION_VALUE_RE = re.compile(
    r"\b(?:pass|blocker|follow-up-risk|follow up risk|followup-risk)\b",
    flags=re.IGNORECASE,
)
_THIRD_RENDER_ROUND_REASON_RE = re.compile(
    r"(?:third[- ]round\s+reason|third\s+visual\s+render|third\s+render\s+round\s+reason)\s*[:=-]",
    flags=re.IGNORECASE,
)


def _count_visual_render_rounds(text: str) -> int:
    lowered = str(text or "").lower()
    return lowered.count("render_pdf_pages.py")


def _is_render_pdf_pages_invocation(command: str) -> bool:
    return bool(
        re.search(
            r"(?:^|[;&|]\s*)(?:(?:\S*/)?python(?:3)?\s+)?(?:\./)?(?:\S+/)?render_pdf_pages\.py(?:\s|$)",
            str(command or ""),
            flags=re.IGNORECASE,
        )
    )


def _has_page_image_classification(text: str) -> bool:
    haystack = str(text or "")
    return bool(
        _PAGE_IMAGE_CLASSIFICATION_RE.search(haystack)
        and _PAGE_IMAGE_CLASSIFICATION_VALUE_RE.search(haystack)
    )


def _has_third_render_round_reason(text: str) -> bool:
    return bool(_THIRD_RENDER_ROUND_REASON_RE.search(str(text or "")))


def _read_kimi_trace_visual_evidence(metadata: Dict[str, Any]) -> Dict[str, Any]:
    archive_raw = str(metadata.get("kimi_trace_archive_file") or "").strip()
    if not archive_raw:
        return {"text": "", "markers": [], "render_round_count": 0}
    archive_path = Path(archive_raw)
    if not archive_path.exists():
        return {"text": "", "markers": [], "render_round_count": 0}

    snippets: List[str] = []
    markers: set[str] = {"kimi_trace_archive"}
    render_round_count = 0
    render_commands_seen: set[str] = set()

    def _iter_values(value: Any):
        if isinstance(value, dict):
            yield value
            for child in value.values():
                yield from _iter_values(child)
        elif isinstance(value, list):
            for child in value:
                yield from _iter_values(child)

    def _extract_tool_call(obj: Any) -> Tuple[str, str]:
        tool_name = ""
        arguments = ""
        for item in _iter_values(obj):
            if not isinstance(item, dict):
                continue
            function = item.get("function")
            if isinstance(function, dict):
                name = str(function.get("name") or "")
                if name:
                    tool_name = name
                raw_args = function.get("arguments")
                if raw_args is not None:
                    arguments = str(raw_args)
            name = item.get("name")
            if isinstance(name, str) and name:
                tool_name = name
            raw_args = item.get("arguments")
            if raw_args is not None and not arguments:
                arguments = str(raw_args)
        return tool_name, arguments

    def _shell_command_from_arguments(arguments: str) -> str:
        if not arguments:
            return ""
        try:
            parsed = json.loads(arguments)
        except Exception:
            return arguments
        if isinstance(parsed, dict):
            return str(parsed.get("command") or "")
        return str(parsed or "")

    try:
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in ("wire.jsonl", "context.jsonl"):
                if member not in zf.namelist():
                    continue
                with zf.open(member, "r") as handle:
                    for raw_line in handle:
                        try:
                            line = raw_line.decode("utf-8", errors="replace")
                        except Exception:
                            continue
                        try:
                            obj = json.loads(line)
                        except Exception:
                            obj = None
                        tool_name = ""
                        tool_arguments = ""
                        if obj is not None:
                            tool_name, tool_arguments = _extract_tool_call(obj)
                        shell_command = (
                            _shell_command_from_arguments(tool_arguments)
                            if tool_name.lower() == "shell"
                            else ""
                        )
                        lowered = line.lower()
                        if _is_render_pdf_pages_invocation(shell_command):
                            markers.add("render_pdf_pages.py")
                            if shell_command not in render_commands_seen:
                                render_commands_seen.add(shell_command)
                                render_round_count += 1
                            snippets.append(shell_command[:2000])
                        elif "render_pdf_pages.py" in line:
                            markers.add("render_pdf_pages.py")
                            snippets.append(line[:2000])
                        if "readmediafile" in lowered or re.search(r"\.(?:png|jpg|jpeg)\b", lowered):
                            markers.add(".png")
                            markers.add("page-image")
                            snippets.append(line[:2000])
                        if _has_page_image_classification(line):
                            markers.add("page_image_classification")
                            snippets.append(line[:2000])
                        if _has_third_render_round_reason(line):
                            markers.add("third_round_reason")
                            snippets.append(line[:2000])
    except Exception:
        return {"text": "", "markers": [], "render_round_count": 0}

    return {
        "text": "\n".join(snippets),
        "markers": sorted(markers),
        "render_round_count": render_round_count,
    }


def check_solver_visual_evidence(case: Dict[str, Any], pred: Optional[Dict[str, Any]], ws: str) -> Dict[str, Any]:
    """Check whether the solver left auditable page-image inspection evidence."""
    if not _tf_visual_evidence_required(case):
        return {
            "passed": True,
            "score": 1.0,
            "reason": "visual page-image evidence not required for this subtype",
            "issues": [],
            "evidence_markers": [],
        }

    pred = pred or {}
    metadata = pred.get("metadata") if isinstance(pred.get("metadata"), dict) else {}
    report_haystack = "\n".join(
        [
            str(pred.get("content") or ""),
            str(pred.get("raw_response") or ""),
            str(pred.get("patch_text") or ""),
            json.dumps(metadata, sort_keys=True, ensure_ascii=False),
        ]
    )
    haystack = report_haystack
    trace_evidence = _read_kimi_trace_visual_evidence(metadata)
    trace_text = str(trace_evidence.get("text") or "")
    if trace_text:
        haystack = "\n".join([haystack, trace_text])
    lowered = haystack.lower()
    evidence_markers: List[str] = []
    if "render_pdf_pages.py" in haystack:
        evidence_markers.append("render_pdf_pages.py")
    if re.search(r"\.(?:png|jpg|jpeg)\b", lowered):
        evidence_markers.append(".png")
    if ".texagent_visual" in haystack:
        evidence_markers.append(".texagent_visual")
    if "page-image" in lowered or "page image" in lowered or "screenshot" in lowered:
        evidence_markers.append("page-image")
    if _has_page_image_classification(haystack):
        evidence_markers.append("page_image_classification")
    if _has_third_render_round_reason(haystack):
        evidence_markers.append("third_round_reason")
    evidence_markers.extend(str(marker) for marker in trace_evidence.get("markers", []) if marker)

    try:
        ws_path = Path(ws)
        if ws_path.exists():
            for pattern in (
                ".texagent_visual/*.png",
                ".texagent_visual/**/*.png",
                "texagent_visual/*.png",
                "texagent_visual/**/*.png",
            ):
                if any(ws_path.glob(pattern)):
                    evidence_markers.append(pattern)
                    break
    except Exception:
        pass

    evidence_markers = sorted(set(evidence_markers))
    trace_render_round_count = int(trace_evidence.get("render_round_count") or 0)
    if "kimi_trace_archive" in trace_evidence.get("markers", []) and trace_render_round_count > 0:
        visual_render_round_count = trace_render_round_count
    else:
        visual_render_round_count = max(
            _count_visual_render_rounds(report_haystack),
            trace_render_round_count,
        )
    issues: List[str] = []
    visual_render_round_limit = 3
    third_round_reason_present = "third_round_reason" in evidence_markers
    if visual_render_round_count > visual_render_round_limit:
        issues.append("visual_render_round_budget_exceeded")
    elif visual_render_round_count == visual_render_round_limit and not third_round_reason_present:
        issues.append("visual_render_third_round_missing_reason")
    if evidence_markers and "page_image_classification" not in evidence_markers:
        issues.append("missing_page_image_classification")
    if issues:
        return {
            "passed": False,
            "score": 0.0,
            "reason": "solver page-image evidence missing required classification or exceeded visual render budget",
            "issues": issues,
            "evidence_markers": evidence_markers,
            "visual_render_round_count": visual_render_round_count,
            "visual_render_round_limit": visual_render_round_limit,
        }
    if evidence_markers:
        return {
            "passed": True,
            "score": 1.0,
            "reason": "solver reported page-image visual evidence",
            "issues": [],
            "evidence_markers": evidence_markers,
            "visual_render_round_count": visual_render_round_count,
            "visual_render_round_limit": visual_render_round_limit,
        }
    return {
        "passed": False,
        "score": 0.0,
        "reason": "missing page-image evidence in solver report or workspace",
        "issues": ["missing_page_image_evidence"],
        "evidence_markers": [],
        "visual_render_round_count": visual_render_round_count,
        "visual_render_round_limit": visual_render_round_limit,
    }


def check_tf_template_mode_migration(case: Dict, ws: str) -> Dict:
    if not _has_template_migration_contract(case):
        if _uses_managed_template_assets(case):
            return {
                "passed": False,
                "score": 0.0,
                "reason": "managed template migration lacks template_migration_contract",
            }
        public = runtime_public_instruction(case).lower()
        if "running" in public and ("header" in public or "page furniture" in public):
            result = check_running_header_cleanup(case, ws)
            result["reuse_checker"] = "check_running_header_cleanup"
            result["reuse_reason"] = "legacy template-mode case has no target template contract; evaluate running-header cleanup instead"
            return result
        if "title" in public or "date" in public or "preprint" in public:
            result = check_front_matter_cleanup(case, ws)
            result["reuse_checker"] = "check_front_matter_cleanup"
            result["reuse_reason"] = "legacy template-mode case has no target template contract; evaluate front-matter cleanup instead"
            return result
        return {
            "passed": False,
            "score": 0.0,
            "reason": "tf_template_mode_migration case lacks template_migration_contract and no legacy cleanup checker matched",
        }
    result = check_template_migration(case, ws)
    result["reuse_checker"] = "check_template_migration"
    result["reuse_reason"] = "template-mode migration is covered by target template activation and source-template removal checks"
    return result


def check_tf_column_mode_switch(case: Dict, ws: str) -> Dict:
    result = check_column_layout(case, ws)
    result["reuse_checker"] = "check_column_layout"
    result["reuse_reason"] = "column-mode switch is covered by documentclass/column lane checks and anti-hammer guards"
    return result


def check_tf_float_reflow_reordering(case: Dict, ws: str) -> Dict:
    result = check_global_float_order_recovery(case, ws)
    result["reuse_checker"] = "check_global_float_order_recovery"
    result["reuse_reason"] = "float reflow/reordering is covered by canonical float/section order and page-break hammer checks"
    return result


def check_tf_render_aware_layout_repair(case: Dict, ws: str) -> Dict:
    contract = case.get("render_layout_contract")
    if not isinstance(contract, dict):
        contract = case.get("visual_defect_contract")
    if not isinstance(contract, dict):
        contract = {}

    defects = contract.get("visible_defects")
    if not isinstance(defects, list):
        defects = contract.get("defects")
    visible_defects = [item for item in defects if isinstance(item, dict)] if isinstance(defects, list) else []
    if visible_defects and len(visible_defects) < 2:
        return {
            "passed": False,
            "score": 0.0,
            "reason": "render-aware layout repair requires at least two declared visible defects",
            "subtype_evidence": "render_aware_layout_contract",
            "visible_defect_count": len(visible_defects),
        }

    sub_results = [
        check_layout_warnings(case, ws),
        check_global_float_order_recovery(case, ws),
        check_solver_visual_evidence(case, None, ws),
    ]
    failed_results = [item for item in sub_results if item.get("passed") is False]
    passed_results = [item for item in sub_results if item.get("passed") is True]
    if failed_results:
        return {
            "passed": False,
            "score": round(len(passed_results) / max(len(sub_results), 1), 4),
            "reason": "render-aware layout repair failed layout, float, or visual-evidence checks",
            "subtype_evidence": "render_aware_layout_contract",
            "visible_defect_count": len(visible_defects),
            "sub_results": sub_results,
        }
    if passed_results:
        return {
            "passed": True,
            "score": round(len(passed_results) / max(len(sub_results), 1), 4),
            "reason": "render-aware layout repair passed reusable layout/float/visual checks",
            "subtype_evidence": "render_aware_layout_contract",
            "visible_defect_count": len(visible_defects),
            "sub_results": sub_results,
        }
    return {
        "passed": None,
        "score": None,
        "reason": "render-aware layout repair lacks concrete render/layout checker evidence",
        "skipped": True,
        "subtype_evidence": "render_aware_layout_contract",
        "visible_defect_count": len(visible_defects),
        "sub_results": sub_results,
    }


def _docx_to_latex_contract(case: Mapping[str, Any]) -> Dict[str, Any]:
    family_payload = case.get("family_payload")
    if isinstance(family_payload, Mapping):
        contract = family_payload.get("docx_to_latex_contract")
        if isinstance(contract, Mapping):
            return dict(contract)
    contract = case.get("docx_to_latex_contract")
    if isinstance(contract, Mapping):
        return dict(contract)
    return {}


def _docx_contract_float(contract: Mapping[str, Any], key: str, default: float) -> float:
    try:
        return float(contract.get(key, default))
    except Exception:
        return default


def _docx_source_page_count(case: Mapping[str, Any]) -> int:
    contract = _docx_to_latex_contract(case)
    try:
        return max(1, int(contract.get("source_page_count", 1) or 1))
    except Exception:
        return 1


def _docx_observed_metrics(contract: Mapping[str, Any]) -> Dict[str, float]:
    raw = contract.get("observed_metrics")
    if not isinstance(raw, Mapping):
        raw = contract.get("reconstruction_metrics")
    if not isinstance(raw, Mapping):
        return {}
    metrics: Dict[str, float] = {}
    for key in ("text_coverage", "component_coverage", "page_similarity", "editable_text_ratio", "visual_judge_score"):
        try:
            metrics[key] = float(raw.get(key))
        except Exception:
            continue
    return metrics


def _extract_pdf_text(pdf_path: Path, cwd: Optional[str] = None) -> Tuple[str, str]:
    if not pdf_path.exists():
        return "", "pdf_missing"
    if shutil.which("pdftotext") is None:
        return "", "pdftotext_missing"
    try:
        proc = subprocess.run(
            ["pdftotext", "-layout", str(pdf_path), "-"],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
    except Exception:
        return "", "pdftotext_failed"
    if int(proc.returncode or 0) != 0:
        return "", f"pdftotext_rc_{int(proc.returncode or 0)}"
    return str(proc.stdout or ""), "ok"


def _normalized_word_tokens(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9]+(?:[._:-][A-Za-z0-9]+)?", text.lower())


def _token_recall(reference_text: str, candidate_text: str) -> float:
    reference_tokens = _normalized_word_tokens(reference_text)
    if not reference_tokens:
        return 0.0
    candidate_counts = Counter(_normalized_word_tokens(candidate_text))
    matched = 0
    for token in reference_tokens:
        if candidate_counts[token] > 0:
            matched += 1
            candidate_counts[token] -= 1
    return round(matched / max(len(reference_tokens), 1), 4)


def _editable_text_ratio(candidate_text: str, candidate_pdf: Path) -> float:
    token_count = len(_normalized_word_tokens(candidate_text))
    if token_count <= 0:
        return 0.0
    try:
        pdf_size = max(int(candidate_pdf.stat().st_size), 1)
    except Exception:
        pdf_size = 1
    # A rough proxy: enough extractable tokens relative to output size. It is
    # intentionally capped and paired with anti-image shortcut checks.
    return round(min(1.0, token_count / max(pdf_size / 1600.0, 1.0)), 4)


def _docx_page_similarity_from_rendered_pages(source_pages_dir: Path, candidate_pdf: Path, ws: str) -> Tuple[float, str]:
    source_pages = sorted(
        [
            path
            for path in source_pages_dir.glob("*")
            if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
        ]
    )
    if not source_pages:
        return 0.0, "source_pages_missing"
    render_dir = Path(ws) / ".tf_docx_render" / "candidate"
    candidate_pages = [Path(path) for path in _render_pdf_pages(candidate_pdf, render_dir, max_pages=len(source_pages), dpi=72)]
    if not candidate_pages:
        return 0.0, "candidate_render_failed"
    try:
        from PIL import Image, ImageChops, ImageStat  # type: ignore
    except Exception:
        return min(1.0, len(candidate_pages) / max(len(source_pages), 1)), "pil_missing_page_count_proxy"

    scores: List[float] = []
    for source_path, candidate_path in zip(source_pages, candidate_pages):
        try:
            source_img = Image.open(source_path).convert("L").resize((160, 220))
            candidate_img = Image.open(candidate_path).convert("L").resize((160, 220))
            diff = ImageChops.difference(source_img, candidate_img)
            mean_diff = float(ImageStat.Stat(diff).mean[0])
            scores.append(max(0.0, min(1.0, 1.0 - (mean_diff / 255.0))))
        except Exception:
            continue
    if not scores:
        return 0.0, "image_similarity_failed"
    page_count_factor = min(len(source_pages), len(candidate_pages)) / max(len(source_pages), 1)
    return round((sum(scores) / len(scores)) * page_count_factor, 4), "ok"


def _docx_contract_path(workspace: Path, value: Any) -> Path:
    path = Path(str(value or "").strip())
    if path.is_absolute():
        return path
    workspace_path = workspace / path
    if workspace_path.exists():
        return workspace_path
    release_path = Path(__file__).resolve().parents[2] / path
    return release_path if release_path.exists() else workspace_path


def _regenerate_docx_reference_assets(
    contract: Mapping[str, Any],
    workspace: Path,
) -> Tuple[Optional[Path], Optional[Path], str]:
    source_docx = _docx_contract_path(workspace, contract.get("source_docx"))
    if not source_docx.is_file():
        return None, None, "source_docx_missing"
    policy = str(contract.get("reference_pdf_generation", "") or "").strip().lower()
    if policy and "libreoffice" not in policy:
        return None, None, f"unsupported_reference_generation_policy:{policy}"
    office = shutil.which("libreoffice") or shutil.which("soffice")
    if office is None:
        return None, None, "libreoffice_missing"

    cache_dir = workspace / ".tf_docx_reference_cache"
    pages_dir = cache_dir / "pages"
    reference_pdf = cache_dir / "source_reference.pdf"
    cache_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="texagent-docx-ref-", dir="/tmp") as profile_dir:
        profile = Path(profile_dir)
        home = profile / "home"
        runtime = profile / "xdg-runtime"
        config = profile / "xdg-config"
        cache = profile / "xdg-cache"
        for path in (home, runtime, config, cache):
            path.mkdir(parents=True, exist_ok=True)
        runtime.chmod(0o700)
        env = dict(os.environ)
        env.update(
            {
                "HOME": str(home),
                "XDG_RUNTIME_DIR": str(runtime),
                "XDG_CONFIG_HOME": str(config),
                "XDG_CACHE_HOME": str(cache),
                "SAL_USE_VCLPLUGIN": "svp",
            }
        )
        command = [
            office,
            f"-env:UserInstallation=file://{(profile / 'user-install').resolve()}",
            "--headless",
            "--nologo",
            "--nodefault",
            "--nofirststartwizard",
            "--convert-to",
            "pdf",
            "--outdir",
            str(cache_dir),
            str(source_docx),
        ]
        try:
            proc = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=False,
                timeout=90,
                env=env,
            )
        except Exception as exc:
            return None, None, f"libreoffice_exception:{type(exc).__name__}"
    generated_pdf = cache_dir / f"{source_docx.stem}.pdf"
    if int(proc.returncode or 0) != 0 or not generated_pdf.is_file():
        return None, None, f"libreoffice_failed:returncode={proc.returncode}"
    if generated_pdf != reference_pdf:
        generated_pdf.replace(reference_pdf)
    try:
        rendered = _render_pdf_pages(
            reference_pdf,
            pages_dir,
            max_pages=max(1, int(contract.get("source_page_count", 1) or 1)),
            dpi=144,
        )
    except Exception as exc:
        return reference_pdf, None, f"reference_render_exception:{type(exc).__name__}"
    if not rendered:
        return reference_pdf, None, "reference_render_empty"
    return reference_pdf, pages_dir, "regenerated_docx_reference"


def _derive_docx_reconstruction_metrics(contract: Mapping[str, Any], ws: str, case: Dict[str, Any]) -> Tuple[Dict[str, float], str]:
    workspace = Path(ws)
    source_pdf = _docx_contract_path(workspace, contract.get("source_reference_pdf"))
    source_pages_dir = _docx_contract_path(workspace, contract.get("source_page_images_dir") or "source/pages")
    regenerated = False
    if not source_pdf.is_file() or not source_pages_dir.is_dir():
        generated_pdf, generated_pages, generation_status = _regenerate_docx_reference_assets(contract, workspace)
        if generated_pdf is None or generated_pages is None:
            return {}, f"missing_reference_assets:{generation_status}"
        source_pdf = generated_pdf
        source_pages_dir = generated_pages
        regenerated = True
    try:
        candidate_pdf = _find_compiled_pdf(case, ws)
    except Exception:
        candidate_pdf = None
    if candidate_pdf is None:
        expected_output_pdf = str(contract.get("expected_output_pdf", "") or "").strip()
        candidate_pdf = workspace / expected_output_pdf if expected_output_pdf else workspace / "main.pdf"
    if not source_pdf.exists() or not candidate_pdf.exists():
        return {}, "missing_reference_or_candidate_pdf"

    reference_text, reference_status = _extract_pdf_text(source_pdf, cwd=ws)
    candidate_text, candidate_status = _extract_pdf_text(candidate_pdf, cwd=ws)
    if reference_status != "ok" or candidate_status != "ok":
        return {}, f"text_extract_failed:{reference_status}:{candidate_status}"

    page_similarity, page_status = _docx_page_similarity_from_rendered_pages(
        source_pages_dir,
        candidate_pdf,
        ws,
    )
    text_coverage = _token_recall(reference_text, candidate_text)
    editable_ratio = _editable_text_ratio(candidate_text, candidate_pdf)
    # Component extraction is intentionally conservative in this first pass.
    # If text and pages align, use the weaker of both as the structural proxy.
    component_coverage = round(min(text_coverage, page_similarity if page_status == "ok" else text_coverage), 4)
    return {
        "text_coverage": text_coverage,
        "component_coverage": component_coverage,
        "page_similarity": page_similarity,
        "editable_text_ratio": editable_ratio,
    }, "derived_from_regenerated_docx_reference" if regenerated else "derived_from_pdf"


def _docx_source_assets(contract: Mapping[str, Any]) -> List[str]:
    assets = [str(contract.get("source_docx", "") or "").strip()]
    assets.extend(_string_list(contract.get("source_assets")))
    return list(dict.fromkeys(asset for asset in assets if asset))


def _docx_source_assets_exist(contract: Mapping[str, Any], ws: str) -> Tuple[bool, List[str]]:
    workspace = Path(ws)
    missing: List[str] = []
    for asset in _docx_source_assets(contract):
        asset_path = workspace / asset
        if not asset_path.exists():
            missing.append(asset)
    return not missing, missing


def _docx_latex_sources(ws: str, contract: Mapping[str, Any]) -> List[Path]:
    workspace = Path(ws)
    target_main = str(contract.get("target_main_tex", "") or "main.tex").strip()
    paths: List[Path] = []
    if target_main:
        main_path = workspace / target_main
        if main_path.exists() and main_path.is_file():
            paths.append(main_path)
    for path in workspace.rglob("*.tex"):
        if ".git" in path.parts:
            continue
        if path not in paths:
            paths.append(path)
    return paths


def _check_docx_to_latex_shortcuts(ws: str, contract: Mapping[str, Any]) -> Dict[str, Any]:
    issues: List[str] = []
    evidence: List[str] = []
    source_pdf = str(contract.get("source_reference_pdf", "") or "source_reference.pdf").strip().replace("\\", "/")
    pages_dir = str(contract.get("source_page_images_dir", "") or "source/pages").strip().replace("\\", "/").rstrip("/")
    source_pdf_name = Path(source_pdf).name
    page_image_pattern = re.compile(
        r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*?(?:source/pages|"
        + re.escape(pages_dir)
        + r")[^}]*?page[-_]\d+[^}]*?\.(?:png|jpg|jpeg|pdf))\}",
        re.IGNORECASE,
    )
    for tex_path in _docx_latex_sources(ws, contract):
        try:
            text = tex_path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        normalized = text.replace("\\\\", "/").replace("\\", "/")
        if "\\includepdf" in text and (source_pdf in normalized or source_pdf_name in normalized or "source/" in normalized):
            issues.append("include_source_reference_pdf_as_pages")
            evidence.append(str(tex_path.relative_to(Path(ws))))
        if source_pdf and source_pdf in normalized and "\\includegraphics" in text:
            issues.append("include_source_reference_pdf_as_graphic")
            evidence.append(str(tex_path.relative_to(Path(ws))))
        for match in page_image_pattern.finditer(text):
            issues.append("include_full_page_source_images")
            evidence.append(f"{tex_path.relative_to(Path(ws))}:{match.group(1)}")
    return {
        "passed": not issues,
        "issues": sorted(set(issues)),
        "evidence": evidence,
    }


def check_tf_docx_to_latex_reconstruction(case: Dict, ws: str) -> Dict:
    contract = _docx_to_latex_contract(case)
    if not contract:
        return {
            "passed": False,
            "score": 0.0,
            "reason": "tf_docx_to_latex_reconstruction case lacks docx_to_latex_contract",
            "issues": ["missing_docx_to_latex_contract"],
            "subtype_evidence": "docx_to_latex_contract",
        }

    assets_exist, missing_assets = _docx_source_assets_exist(contract, ws)
    shortcut_result = _check_docx_to_latex_shortcuts(ws, contract)
    metrics = _docx_observed_metrics(contract)
    metrics_source = "contract_observed_metrics" if metrics else "missing"
    if not metrics:
        metrics, metrics_source = _derive_docx_reconstruction_metrics(contract, ws, case)
    thresholds = {
        "text_coverage": _docx_contract_float(contract, "text_coverage_min", 0.0),
        "component_coverage": _docx_contract_float(contract, "component_coverage_min", 0.0),
        "page_similarity": _docx_contract_float(contract, "page_similarity_min", 0.0),
        "editable_text_ratio": _docx_contract_float(contract, "editable_text_min_ratio", 0.0),
    }

    metric_issues: List[str] = []
    metric_scores: List[float] = []
    for name, minimum in thresholds.items():
        observed = metrics.get(name)
        if observed is None:
            metric_issues.append(f"missing_{name}")
            metric_scores.append(0.0)
            continue
        metric_scores.append(max(0.0, min(1.0, observed)))
        if observed < minimum:
            metric_issues.append(f"{name}_below_threshold")

    visual_score = max(0.0, min(1.0, float(metrics.get("visual_judge_score", metrics.get("page_similarity", 0.0)) or 0.0)))
    weighted_score = round(
        0.30 * max(0.0, min(1.0, float(metrics.get("text_coverage", 0.0) or 0.0)))
        + 0.30 * max(0.0, min(1.0, float(metrics.get("component_coverage", 0.0) or 0.0)))
        + 0.20 * max(0.0, min(1.0, float(metrics.get("page_similarity", 0.0) or 0.0)))
        + 0.20 * visual_score,
        4,
    )

    issues: List[str] = []
    if not assets_exist:
        issues.extend(f"missing_source_asset:{asset}" for asset in missing_assets)
    if not shortcut_result["passed"]:
        issues.extend(shortcut_result["issues"])
    issues.extend(metric_issues)

    passed = not issues
    if not metrics:
        return {
            "passed": False,
            "score": 0.0,
            "reason": "docx-to-latex reconstruction metrics are unavailable",
            "issues": ["missing_reconstruction_metrics"],
            "subtype_evidence": "docx_to_latex_contract",
            "source_asset_preservation_passed": assets_exist,
            "anti_shortcut_passed": bool(shortcut_result["passed"]),
            "metrics_source": metrics_source,
            "metrics": metrics,
            "thresholds": thresholds,
        }

    return {
        "passed": passed,
        "score": weighted_score if passed else min(weighted_score, 0.49),
        "reason": (
            "docx-to-latex reconstruction passed contract metrics and shortcut guards"
            if passed
            else "docx-to-latex reconstruction failed source asset, shortcut, or metric checks"
        ),
        "issues": sorted(set(issues)),
        "subtype_evidence": "docx_to_latex_contract",
        "text_coverage": metrics.get("text_coverage"),
        "component_coverage": metrics.get("component_coverage"),
        "page_similarity": metrics.get("page_similarity"),
        "editable_text_ratio": metrics.get("editable_text_ratio"),
        "visual_judge_score": visual_score,
        "source_asset_preservation_passed": assets_exist,
        "missing_source_assets": missing_assets,
        "anti_shortcut_passed": bool(shortcut_result["passed"]),
        "shortcut_evidence": shortcut_result["evidence"],
        "metrics_source": metrics_source,
        "metrics": metrics,
        "thresholds": thresholds,
    }


def check_tf_visual_signals(
    case: Dict,
    ws: str,
    *,
    render_artifacts: Optional[Dict[str, Any]] = None,
    compile_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run PaperFit-style script visual checks over rendered candidate pages."""

    if _analyze_tf_rendered_pages is None:
        return {
            "passed": True,
            "score": 1.0,
            "reason": "script visual signal analyzer unavailable",
            "skipped": True,
            "skip_reason": "tf_visual_signals_import_error",
            "leaf_scores": {
                "script_visual_signal_acceptability": 1.0,
                "no_major_overflow_or_clipping": 1.0,
                "no_large_meaningless_whitespace": 1.0,
                "double_columns_reasonably_balanced": 1.0,
                "no_new_severe_visual_defects": 1.0,
            },
            "findings": [],
            "finding_count": 0,
        }

    artifacts = render_artifacts
    if artifacts is None:
        if compile_result is None:
            compile_result = check_compile_regression(case, ws)
        artifacts = collect_render_artifacts(case, ws, compile_result)
    rendered_pages = list((artifacts or {}).get("rendered_pages", []) or [])
    thresholds = {}
    visual_contract = case.get("visual_signal_contract")
    if isinstance(visual_contract, dict) and isinstance(visual_contract.get("thresholds"), dict):
        thresholds = dict(visual_contract.get("thresholds") or {})
    analysis = _analyze_tf_rendered_pages(rendered_pages, threshold_overrides=thresholds)
    result = {
        "passed": bool(analysis.get("passed", True)),
        "score": round(float(analysis.get("score", 1.0) or 0.0), 4),
        "reason": str(analysis.get("reason") or ""),
        "status": analysis.get("status"),
        "pages_analyzed": int(analysis.get("pages_analyzed", 0) or 0),
        "rendered_page_count": len(rendered_pages),
        "finding_count": int(analysis.get("finding_count", 0) or 0),
        "major_or_critical_finding_count": int(analysis.get("major_or_critical_finding_count", 0) or 0),
        "category_breakdown": dict(analysis.get("category_breakdown", {}) or {}),
        "severity_breakdown": dict(analysis.get("severity_breakdown", {}) or {}),
        "leaf_scores": dict(analysis.get("leaf_scores", {}) or {}),
        "findings": list(analysis.get("findings", []) or []),
        "page_results": list(analysis.get("page_results", []) or []),
    }
    if str(analysis.get("status") or "") == "skipped":
        result["skipped"] = False
        result["skip_reason"] = analysis.get("skip_reason")
    return result


# ===========================================================================
# Dispatch subtype checker
# ===========================================================================

TF_SUBTYPE_SPECS = dict(load_subtype_registry().by_family("typesetting_formatting"))
SUBTYPE_CHECKERS = {
    "tf_template_mode_migration": check_tf_template_mode_migration,
    "tf_column_mode_switch": check_tf_column_mode_switch,
    "tf_float_reflow_reordering": check_tf_float_reflow_reordering,
    "tf_render_aware_layout_repair": check_tf_render_aware_layout_repair,
    "tf_docx_to_latex_reconstruction": check_tf_docx_to_latex_reconstruction,
}


def check_llm_judge(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    return run_shared_llm_judge(*args, **kwargs)


SUBTYPE_CHECKER_PIPELINES: Dict[str, Dict[str, Any]] = {
    subtype_id: {
        "required_checkers": list(spec.required_checkers),
        "completion_checker": f"check_{subtype_id}",
        "judge_mode": spec.judge_mode,
    }
    for subtype_id, spec in TF_SUBTYPE_SPECS.items()
}
CHECKER_FUNCTIONS: Dict[str, Any] = {
    "check_patch_apply": check_patch_apply,
    "check_compile_regression": check_compile_regression,
    "check_tf_template_mode_migration": check_tf_template_mode_migration,
    "check_tf_generic_submission_hygiene": check_tf_generic_submission_hygiene,
    "check_tf_venue_submission_compliance": check_tf_venue_submission_compliance,
    "check_tf_column_mode_switch": check_tf_column_mode_switch,
    "check_tf_float_reflow_reordering": check_tf_float_reflow_reordering,
    "check_tf_render_aware_layout_repair": check_tf_render_aware_layout_repair,
    "check_tf_docx_to_latex_reconstruction": check_tf_docx_to_latex_reconstruction,
    "check_tf_visual_signals": check_tf_visual_signals,
    "check_layout_warnings": check_layout_warnings,
    "check_diff_scope": check_diff_scope,
    "check_forbidden_edits": check_forbidden_edits,
    "check_template_asset_scope": check_template_asset_scope,
    "llm_judge": check_llm_judge,
}


# ===========================================================================
# Score helpers
# ===========================================================================

def _diff_lines(patch: str) -> Tuple[List[str], List[str]]:
    added, removed = [], []
    for l in patch.splitlines():
        if l.startswith("+") and not l.startswith("+++"): added.append(l[1:])
        elif l.startswith("-") and not l.startswith("---"): removed.append(l[1:])
    return added, removed


def _touched_files(patch: str) -> List[str]:
    files = []
    for l in patch.splitlines():
        if l.startswith("+++ "):
            p = l[4:].strip()
            if p.startswith("b/"): p = p[2:]
            if p != "/dev/null": files.append(p)
    return files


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
    if any(
        part in {".texagent_shims", ".texagent_visual_preflight", ".venv", "__pycache__", ".pytest_cache"}
        for part in Path(normalized).parts
    ):
        return True
    name = Path(normalized).name
    if name in _IGNORED_BUILD_ARTIFACT_NAMES:
        return True
    return any(name.endswith(suffix) for suffix in _IGNORED_BUILD_ARTIFACT_SUFFIXES)


def _path_matches(path: str, candidates: List[str]) -> bool:
    normalized = _normalize_diff_path(path)
    for candidate in candidates:
        candidate_norm = _normalize_diff_path(candidate)
        if any(ch in candidate_norm for ch in "*?[]"):
            if fnmatch.fnmatch(normalized, candidate_norm) or fnmatch.fnmatch(Path(normalized).name, candidate_norm):
                return True
        if normalized == candidate_norm or normalized.endswith("/" + candidate_norm):
            return True
    return False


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


def _diff_file_entries(patch: str, ignore_generated: bool = True) -> Dict[str, Dict[str, Any]]:
    files = _parse_unified_diff(patch)
    if not ignore_generated:
        return files
    return {
        path: stats
        for path, stats in files.items()
        if not _is_ignored_generated_path(path)
    }


def _split_unified_diff_sections(patch: str) -> List[Tuple[str, str]]:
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


def _normalize_submission_diff(patch: str) -> str:
    if not patch.strip():
        return patch
    kept_sections = [
        section_text
        for path, section_text in _split_unified_diff_sections(patch)
        if not _is_ignored_generated_path(path)
    ]
    normalized = "".join(kept_sections)
    if normalized and not normalized.endswith("\n"):
        normalized += "\n"
    return normalized


def _string_list(value: Any) -> List[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _get_case_list_field(case: Dict[str, Any], field: str) -> List[str]:
    direct = _string_list(case.get(field))
    if direct:
        return direct
    grouped = case.get("discipline_metadata")
    if isinstance(grouped, dict):
        return _string_list(grouped.get(field))
    return []


def _case_scope_lists(case: Mapping[str, Any], *, editable: bool = True) -> Dict[str, List[str]]:
    scope: Mapping[str, Any] = {}
    if editable:
        raw_edit_scope = case.get("allowed_edit_scope")
        if isinstance(raw_edit_scope, Mapping):
            scope = raw_edit_scope
    if not scope:
        raw_scope = case.get("scope")
        if isinstance(raw_scope, Mapping):
            scope = raw_scope

    target_files = _string_list(scope.get("target_files") if isinstance(scope, Mapping) else None)
    allowed_files = _string_list(scope.get("allowed_files") if isinstance(scope, Mapping) else None)
    forbidden_files = _string_list(scope.get("forbidden_files") if isinstance(scope, Mapping) else None)

    if not target_files:
        target_files = _string_list(case.get("target_files"))
    if not allowed_files:
        allowed_files = _string_list(case.get("allowed_files"))
    if not forbidden_files:
        forbidden_files = _string_list(case.get("forbidden_files") or case.get("forbidden_paths"))

    return {
        "target_files": target_files,
        "allowed_files": allowed_files,
        "forbidden_files": forbidden_files,
    }


def _editable_target_files(case: Mapping[str, Any]) -> List[str]:
    return _case_scope_lists(case, editable=True)["target_files"]


def _editable_allowed_files(case: Mapping[str, Any]) -> List[str]:
    return _case_scope_lists(case, editable=True)["allowed_files"]


def _editable_forbidden_files(case: Mapping[str, Any]) -> List[str]:
    return _case_scope_lists(case, editable=True)["forbidden_files"]


def _contract_edit_budget_lines(case: Dict[str, Any], target_files: List[str]) -> int:
    difficulty = str(case.get("difficulty", "L2") or "L2").upper()
    per_file_budget = {"L1": 12, "L2": 24, "L3": 36}.get(difficulty, 24)
    base_budget = per_file_budget * max(1, len(target_files) or 1)

    subtype = str(case.get("task_subtype", "") or "").strip().lower()
    metatask_type = str(case.get("metatask_type", "") or "").strip().lower()
    if subtype in {"template_migration", "tf_template_mode_migration"} or metatask_type == "template_migration":
        reference_patch = str(case.get("reference_diff", "") or "")
        ref_added, ref_removed = _diff_lines(reference_patch)
        reference_lines = len(ref_added) + len(ref_removed)
        if reference_lines <= 0:
            return max(base_budget, 120)
        # Template migration can require large but still controlled edits.
        return max(base_budget, 120, int(reference_lines * 1.35))

    if subtype == "tf_docx_to_latex_reconstruction":
        page_count = _docx_source_page_count(case)
        per_page_budget = 70 if difficulty == "L2" else 90
        return max(base_budget, 80, per_page_budget * page_count)

    return base_budget


def _preserve_mentions_any(preserve_items: List[str], keywords: Tuple[str, ...]) -> bool:
    lowered = "\n".join(item.lower() for item in preserve_items)
    return any(keyword in lowered for keyword in keywords)


def _detect_must_preserve_violation(
    case: Dict[str, Any],
    patch: str,
    checker_results: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, str]:
    preserve_items = _string_list(case.get("required_to_preserve") or case.get("must_preserve") or [])
    if not preserve_items:
        return False, ""

    added_lines, removed_lines = _diff_lines(patch)
    added_blob = "\n".join(added_lines)
    removed_blob = "\n".join(removed_lines)
    ref_label_failed = bool((checker_results or {}).get("check_ref_label_regression", {}).get("passed") is False)

    preserve_rules: List[Tuple[Tuple[str, ...], Tuple[str, ...], str]] = [
        (("caption",), ("\\caption",), "caption_removed"),
        (("label", "cross-reference", "cross reference", "reference"), ("\\label",), "label_removed"),
        (("author",), ("\\author",), "author_removed"),
        (("affiliation",), ("\\affiliation",), "affiliation_removed"),
        (("footnote", "thanks", "equal-contribution", "equal contribution"), ("\\thanks",), "author_note_removed"),
        (("title block", "title"), ("\\title",), "title_removed"),
        (("abstract",), ("\\begin{abstract}", "\\end{abstract}"), "abstract_block_removed"),
    ]
    for keywords, tokens, reason in preserve_rules:
        if _preserve_mentions_any(preserve_items, keywords) and any(token in removed_blob and token not in added_blob for token in tokens):
            return True, reason

    if _preserve_mentions_any(preserve_items, ("label", "cross-reference", "cross reference", "reference", "citation", "cite")) and ref_label_failed:
        return True, "reference_or_label_regression"

    return False, ""


def _same_file_control_violation_facts(case: Dict[str, Any], file_entries: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    forbidden_control_tokens = _get_case_list_field(case, "forbidden_control_tokens")
    if not forbidden_control_tokens:
        return {
            "same_file_control_violation_tokens": [],
            "same_file_control_violation_lines": 0,
            "same_file_control_violation_files": [],
        }

    target_scope = _editable_target_files(case) or _editable_allowed_files(case)
    violation_tokens: List[str] = []
    violation_files: List[str] = []
    violation_lines = 0

    for path, stats in file_entries.items():
        if target_scope and not _path_matches(path, target_scope):
            continue
        touched_lines = list(stats.get("added_content_lines", [])) + list(stats.get("removed_content_lines", []))
        touched_token_lines = 0
        for line in touched_lines:
            matched = [token for token in forbidden_control_tokens if token and token in line]
            if not matched:
                continue
            touched_token_lines += 1
            for token in matched:
                if token not in violation_tokens:
                    violation_tokens.append(token)
        if touched_token_lines:
            violation_lines += touched_token_lines
            if path not in violation_files:
                violation_files.append(path)

    return {
        "same_file_control_violation_tokens": violation_tokens,
        "same_file_control_violation_lines": violation_lines,
        "same_file_control_violation_files": violation_files,
    }


def _contract_edit_discipline_facts(case: Dict[str, Any], patch: str) -> Dict[str, Any]:
    file_entries = _diff_file_entries(patch)
    modified_files = sorted(file_entries.keys())
    raw_modified_lines = sum(
        stats.get("added_lines", 0) + stats.get("removed_lines", 0)
        for stats in file_entries.values()
    )
    semantic_line_counts = _semantic_modified_line_counts_by_path(patch)
    semantic_line_counts = {
        path: count
        for path, count in semantic_line_counts.items()
        if path in file_entries
    }
    actual_modified_lines = sum(semantic_line_counts.values())

    is_template_migration = _is_template_migration_case(case)
    if is_template_migration:
        # Full submission migration contract: scope is whole submission repo
        # (except forbidden-file and template-asset guards).
        allowed_scope: List[str] = []
        target_scope: List[str] = []
    else:
        editable_scope = _case_scope_lists(case, editable=True)
        allowed_scope = editable_scope["allowed_files"] or editable_scope["target_files"]
        target_scope = editable_scope["target_files"] or editable_scope["allowed_files"]
        family_payload = case.get("family_payload") if isinstance(case.get("family_payload"), dict) else {}
        column_contract = case.get("column_mode_contract")
        if not isinstance(column_contract, dict):
            column_contract = family_payload.get("column_mode_contract")
        if _shared_get_primary_subtype(case).lower() == "tf_column_mode_switch" and isinstance(column_contract, dict):
            source_mode = str(column_contract.get("source_mode") or "").replace("-", "").lower()
            target_mode = str(column_contract.get("target_mode") or "").replace("-", "").lower()
            if source_mode in {"onecolumn", "twocolumn"} and target_mode in {"onecolumn", "twocolumn"} and source_mode != target_mode:
                target_scope = list(allowed_scope)

    unrelated_files: List[str] = []
    unrelated_file_lines = 0
    non_target_files: List[str] = []
    non_target_region_lines = 0

    for path, stats in file_entries.items():
        changed_lines = semantic_line_counts.get(path, 0)
        if allowed_scope and not _path_matches(path, allowed_scope):
            unrelated_files.append(path)
            unrelated_file_lines += changed_lines
            continue
        if target_scope and not _path_matches(path, target_scope):
            non_target_files.append(path)
            non_target_region_lines += changed_lines

    reference_patch = str(case.get("reference_diff", "") or "")
    gold_added, gold_removed = _diff_lines(reference_patch)
    min_required_lines = len(gold_added) + len(gold_removed)
    excess_lines = max(0, actual_modified_lines - min_required_lines)
    contract_edit_budget_lines = _contract_edit_budget_lines(case, target_scope)
    contract_excess_lines = max(0, actual_modified_lines - contract_edit_budget_lines)
    control_facts = _same_file_control_violation_facts(case, file_entries)

    return {
        "modified_files": modified_files,
        "raw_modified_lines": raw_modified_lines,
        "semantic_modified_lines": actual_modified_lines,
        "semantic_modified_lines_by_path": semantic_line_counts,
        "actual_modified_lines": actual_modified_lines,
        "min_required_lines": min_required_lines,
        "excess_lines": excess_lines,
        "unrelated_files": unrelated_files,
        "unrelated_file_count": len(unrelated_files),
        "unrelated_file_lines": unrelated_file_lines,
        "non_target_files": non_target_files,
        "non_target_file_count": len(non_target_files),
        "non_target_region_lines": non_target_region_lines,
        "contract_edit_budget_lines": contract_edit_budget_lines,
        "contract_excess_lines": contract_excess_lines,
        "same_file_control_violation_tokens": control_facts["same_file_control_violation_tokens"],
        "same_file_control_violation_lines": control_facts["same_file_control_violation_lines"],
        "same_file_control_violation_files": control_facts["same_file_control_violation_files"],
    }


def compute_completion(constraint_satisfaction: float,
                       weights: Optional[Dict] = None) -> float:
    return round(float(constraint_satisfaction), 4)


def compute_interaction_cost_details(pred: Dict) -> Dict[str, Any]:
    """Compute Interaction Cost details from real token usage metadata."""
    if _shared_interaction_cost is not None:
        return _shared_interaction_cost(pred)
    # Conservative fallback if shared helper import fails.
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


def compute_interaction_cost(pred: Dict) -> float:
    interaction_cost = compute_interaction_cost_details(pred).get("interaction_cost")
    return float(interaction_cost) if interaction_cost is not None else 0.0


def compute_precision_penalty(
    case: Dict[str, Any],
    patch: str,
    actual_modified_lines: Optional[int] = None,
    checker_results: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute TF precision penalty as a max-severity edit-discipline aggregate."""
    facts = _contract_edit_discipline_facts(case, patch)
    if actual_modified_lines is not None:
        facts["actual_modified_lines"] = actual_modified_lines
    forbidden_touched = bool((checker_results or {}).get("check_forbidden_edits", {}).get("passed") is False)
    template_asset_scope_failed = bool((checker_results or {}).get("check_template_asset_scope", {}).get("passed") is False)
    must_preserve_violated, must_preserve_violation_reason = _detect_must_preserve_violation(
        case,
        patch,
        checker_results=checker_results,
    )

    denominator = max(facts["contract_edit_budget_lines"], 1)
    unrelated_ratio = facts["unrelated_file_lines"] / denominator
    non_target_ratio = facts["non_target_region_lines"] / denominator
    over_edit_ratio = facts["contract_excess_lines"] / denominator
    same_file_control_ratio = facts["same_file_control_violation_lines"] / denominator if denominator else 0.0

    unrelated_file_penalty = max(0.35 * facts["unrelated_file_count"], unrelated_ratio) if facts["unrelated_files"] else 0.0
    non_target_region_penalty = 0.5 * non_target_ratio
    over_edit_penalty = 0.3 * max(0.0, over_edit_ratio - 0.25)
    same_file_control_penalty = (
        max(0.35, same_file_control_ratio)
        if facts["same_file_control_violation_tokens"]
        else 0.0
    )

    scope_penalty = min(1.0, unrelated_file_penalty + non_target_region_penalty)
    diff_excess_penalty = min(1.0, over_edit_penalty)
    forbidden_file_penalty = 1.0 if forbidden_touched else 0.0
    template_asset_scope_penalty = 1.0 if template_asset_scope_failed else 0.0
    must_preserve_penalty = 1.0 if must_preserve_violated else 0.0

    components = {
        "diff_excess_penalty": round(diff_excess_penalty, 4),
        "contract_scope_penalty": round(scope_penalty, 4),
        "forbidden_file_penalty": round(forbidden_file_penalty, 4),
        "template_asset_scope_penalty": round(template_asset_scope_penalty, 4),
        "must_preserve_penalty": round(must_preserve_penalty, 4),
        "same_file_control_penalty": round(same_file_control_penalty, 4),
    }

    precision_penalty = max(components.values()) if components else 0.0

    return {
        "precision_penalty": round(precision_penalty, 4),
        "modified_files": facts["modified_files"],
        "raw_modified_lines": facts["raw_modified_lines"],
        "semantic_modified_lines": facts["semantic_modified_lines"],
        "semantic_modified_lines_by_path": facts["semantic_modified_lines_by_path"],
        "actual_modified_lines": facts["actual_modified_lines"],
        "min_required_lines": facts["min_required_lines"],
        "excess_lines": facts["excess_lines"],
        "contract_edit_budget_lines": facts["contract_edit_budget_lines"],
        "contract_excess_lines": facts["contract_excess_lines"],
        "unrelated_files": facts["unrelated_files"],
        "unrelated_file_count": facts["unrelated_file_count"],
        "unrelated_file_lines": facts["unrelated_file_lines"],
        "non_target_files": facts["non_target_files"],
        "non_target_file_count": facts["non_target_file_count"],
        "non_target_region_lines": facts["non_target_region_lines"],
        "unrelated_file_penalty": round(unrelated_file_penalty, 4),
        "non_target_region_penalty": round(non_target_region_penalty, 4),
        "over_edit_penalty": round(over_edit_penalty, 4),
        "same_file_control_penalty": round(same_file_control_penalty, 4),
        "scope_penalty": round(scope_penalty, 4),
        "diff_excess_penalty": round(diff_excess_penalty, 4),
        "forbidden_file_penalty": round(forbidden_file_penalty, 4),
        "must_preserve_penalty": round(must_preserve_penalty, 4),
        "precision_penalty_components": components,
        "precision_penalty_formula": "max(diff_excess_penalty, contract_scope_penalty, forbidden_file_penalty, template_asset_scope_penalty, must_preserve_penalty, same_file_control_penalty)",
        "same_file_control_violation_tokens": facts["same_file_control_violation_tokens"],
        "same_file_control_violation_lines": facts["same_file_control_violation_lines"],
        "same_file_control_violation_files": facts["same_file_control_violation_files"],
        "must_preserve_violated": must_preserve_violated,
        "must_preserve_violation_reason": must_preserve_violation_reason,
        "forbidden_files_touched": forbidden_touched,
        "template_asset_scope_failed": template_asset_scope_failed,
    }


def apply_workspace_precision_penalties(
    precision_result: Dict[str, Any],
    *,
    scope_result: Dict[str, Any],
    compile_result: Dict[str, Any],
    refcite_result: Dict[str, Any],
) -> Dict[str, Any]:
    """Fold runtime/scope regressions into TF Precision Penalty, not Completion."""
    base_components = dict(precision_result.get("precision_penalty_components", {}) or {})
    penalty = float(precision_result.get("precision_penalty", 0.0) or 0.0)
    runtime_components = {
        "scope_penalty": float(scope_result.get("score", 0.0) or 0.0),
        "compile_regression_penalty": 0.0,
        "refcite_regression_penalty": 0.0,
    }
    if compile_result.get("passed") is False:
        runtime_components["compile_regression_penalty"] = 1.0
    if refcite_result.get("passed") is False:
        runtime_components["refcite_regression_penalty"] = min(1.0, float(refcite_result.get("score", 0.3) or 0.3))

    components = dict(base_components)
    components.update(runtime_components)
    if not components:
        components = {"edit_discipline_penalty": penalty}

    penalty = max([penalty, *components.values()])

    updated = dict(precision_result)
    updated["precision_penalty"] = round(min(1.0, penalty), 4)
    updated["precision_penalty_components"] = components
    updated["precision_penalty_formula"] = "max(all precision_penalty_components)"
    return updated


def run_shared_llm_judge(
    *,
    case: Dict[str, Any],
    pred: Dict[str, Any],
    checker_results: Dict[str, Any],
    interaction_result: Dict[str, Any],
    precision_result: Dict[str, Any],
    apply_success: bool,
    compile_result: Dict[str, Any],
    workspace: Optional[str] = None,
    mode: str = "off",
    model: str = "gpt-4o-mini-2024-07-18",
    api_base: Optional[str] = None,
    api_key_env: str = "OPENAI_API_KEY",
    backend: str = "api",
    codex_bin: str = "codex",
    codex_workdir: Optional[str] = None,
    codex_model_provider: Optional[str] = None,
    kimi_bin: str = "kimi",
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
            "precision_penalty": 0.0,
            "overall_score": 0.0,
            "judge_breakdown": {"checklist_results": []},
            "judge_output_repaired": False,
            "judge_output_repair_reasons": [],
            "judge_format_retry_count": 0,
            "aggregator_breakdown": {
                "completion_formula": "",
                "interaction_cost_formula": "",
                "precision_penalty_formula": "",
                "overall_score_formula": "",
                "applied_hard_gates": [],
                "applied_overall_score_adjustments": [],
            },
        }
    try:
        if render_artifacts is None:
            render_artifacts = collect_render_artifacts(case, workspace, compile_result) if workspace else {"compiled_outputs": [], "rendered_pages": []}
        evidence_bundle = shared_judging_evidence.build_typesetting_formatting_evidence_bundle(
            case=case,
            pred=pred,
            checker_results=checker_results,
            interaction_result=interaction_result,
            precision_result=precision_result,
            apply_success=apply_success,
            compile_success=compile_result.get("passed"),
            render_artifacts=render_artifacts,
            workspace=workspace,
        )
        rubric = shared_judging_rubrics.build_typesetting_formatting_rubric(case)
        runner = shared_judging_runner.SharedJudgeRunner(
            model=model,
            api_key=os.getenv(api_key_env) if api_key_env else None,
            api_base=api_base,
            backend=backend,
            codex_bin=codex_bin,
            codex_workdir=codex_workdir,
            codex_model_provider=codex_model_provider,
            kimi_bin=kimi_bin,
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
            "precision_penalty": 0.0,
            "overall_score": 0.0,
            "judge_breakdown": {"checklist_results": [], "findings": [], "overall_reasoning": ""},
            "judge_output_repaired": False,
            "judge_output_repair_reasons": [],
            "judge_format_retry_count": 0,
            "aggregator_breakdown": {
                "completion_formula": "",
                "interaction_cost_formula": "",
                "precision_penalty_formula": "",
                "overall_score_formula": "",
                "applied_hard_gates": [],
                "applied_overall_score_adjustments": [],
            },
        }


# ===========================================================================
# Per-case evaluation
# ===========================================================================

def evaluate_case(
    case: Dict,
    pred: Optional[Dict],
    keep_workspace: bool = False,
    llm_judge_mode: str = "auto",
    llm_judge_model: str = "gpt-4o-mini-2024-07-18",
    llm_judge_api_base: Optional[str] = None,
    llm_judge_api_key_env: str = "OPENAI_API_KEY",
    llm_judge_backend: str = "api",
    llm_judge_codex_bin: str = "codex",
    llm_judge_codex_workdir: Optional[str] = None,
    llm_judge_codex_model_provider: Optional[str] = None,
    llm_judge_kimi_bin: str = "kimi",
    llm_judge_timeout: int = 60,
) -> Dict:
    cid = case["case_id"]
    subtype = _shared_get_primary_subtype(case)
    subtype_ok, normalized_subtype, subtype_reason = _shared_ensure_subtype_registered(
        {"primary_subtype": subtype},
        SUBTYPE_CHECKERS,
    )
    if not subtype_ok:
        result = {
            "case_id": cid,
            "task_subtype": normalized_subtype,
            "completion_tree_id": case.get("completion_tree_id"),
            "formatting_change": case.get("formatting_change", ""),
            "difficulty": case.get("difficulty", ""),
            "valid": False,
            "invalid_reasons": [subtype_reason or f"missing_subtype_checker:{subtype or '<empty>'}"],
            "evaluator_issues": [
                {
                    "code": "missing_subtype_checker",
                    "severity": "error",
                    "message": f"no specific checker for subtype '{subtype}'",
                    "task_subtype": subtype,
                }
            ],
            "apply_success": False,
            "checker_results": {},
            "failure_modes": ["evaluator_issue"],
            "strong_judge_needed": True,
            "llm_judge": {
                "requested": False,
                "status": "not_requested",
                "reason": "missing_subtype_checker",
                "semantic_score": None,
                "judge_breakdown": {},
                "aggregator_breakdown": {},
                "invalid_reasons": [],
            },
            "completion_breakdown": {"source": "invalid"},
            "rule_completion": None,
            "llm_visual_completion": None,
            "constraint_satisfaction": 0.0,
            "build_integrity": 0.0,
            "completion": 0.0,
            "interaction_cost": 0.0,
            "precision_penalty": 0.0,
            "total_tokens": None,
            "num_turns": 1,
            "token_record_status": "not_found",
            "actual_modified_lines": 0,
            "min_required_lines": 0,
            "excess_lines": 0,
        }
        return _attach_invalid_metadata(
            result,
            valid=False,
            invalid_stage="evaluator",
            invalid_code="missing_subtype_checker",
            invalid_reasons=result["invalid_reasons"],
            runtime_status_snapshot={
                "prediction_present": isinstance(pred, dict),
                "prediction_status": (
                    str((pred or {}).get("status", "") or "").strip().lower()
                    if isinstance(pred, dict)
                    else "missing"
                ),
                "workspace_source": "not_started",
                "apply_success": False,
                "llm_judge_status": "not_requested",
                "token_record_status": "not_found",
            },
        )
    required_checkers = _shared_required_checker_names_for_subtype(normalized_subtype, TF_SUBTYPE_SPECS)
    missing_impl = _shared_validate_required_checker_implementations(required_checkers, CHECKER_FUNCTIONS)
    if missing_impl:
        result = {
            "case_id": cid,
            "task_subtype": normalized_subtype,
            "formatting_change": case.get("formatting_change", ""),
            "difficulty": case.get("difficulty", ""),
            "apply_success": False,
            "checker_results": {
                "check_required_checker_registry": {
                    "passed": False,
                    "score": None,
                    "reason": f"required checker implementation missing: {missing_impl}",
                }
            },
            "failure_modes": ["missing_required_checker"],
            "completion": 0.0,
            "interaction_cost": 0.0,
            "precision_penalty": 0.0,
            "actual_modified_lines": 0,
            "min_required_lines": 0,
            "excess_lines": 0,
            "llm_judge": {
                "requested": False,
                "status": "not_requested",
                "reason": "missing_required_checker",
                "semantic_score": None,
                "judge_breakdown": {},
                "aggregator_breakdown": {},
                "invalid_reasons": [],
            },
        }
        return _attach_invalid_metadata(
            result,
            valid=False,
            invalid_stage="evaluator",
            invalid_code="missing_required_checker",
            invalid_reasons=["missing_required_checker", *[f"missing_checker:{name}" for name in missing_impl]],
            runtime_status_snapshot={
                "prediction_present": isinstance(pred, dict),
                "workspace_source": "not_started",
                "apply_success": False,
            },
        )
    is_template_migration = _is_template_migration_case(case)
    is_l3_whole_paper = _is_l3_whole_paper_case(case)
    if is_template_migration or is_l3_whole_paper:
        if llm_judge_mode == "auto":
            llm_judge_mode = _TF_TEMPLATE_MIGRATION_DEFAULT_JUDGE_MODE
        if llm_judge_model == "gpt-4o-mini-2024-07-18":
            llm_judge_model = _TF_TEMPLATE_MIGRATION_DEFAULT_JUDGE_MODEL
        if llm_judge_backend == "api":
            llm_judge_backend = _TF_TEMPLATE_MIGRATION_DEFAULT_JUDGE_BACKEND
        if int(llm_judge_timeout or 0) <= 60:
            llm_judge_timeout = _TF_TEMPLATE_MIGRATION_DEFAULT_JUDGE_TIMEOUT
    judge_requested = True
    base = {
        "case_id": cid,
        "task_subtype": subtype,
        "completion_tree_id": case.get("completion_tree_id") or (
            TF_SUBTYPE_SPECS.get(normalized_subtype).completion_tree_id
            if TF_SUBTYPE_SPECS.get(normalized_subtype) is not None
            else None
        ),
        "formatting_change": case.get("formatting_change", ""),
        "difficulty": case.get("difficulty", ""),
        "valid": True,
        "invalid_reasons": [],
        "evaluator_issues": [],
        "apply_success": False,
        "checker_results": {},
        "failure_modes": [],
        "strong_judge_needed": case.get("needs_llm_judge", False),
        "llm_judge": {
            "requested": judge_requested,
            "status": "pending",
            "reason": "",
            "semantic_score": None,
            "judge_breakdown": {},
            "aggregator_breakdown": {},
            "invalid_reasons": [],
        },
        "completion_breakdown": {"source": "rules_only"},
        "rule_completion": None,
        "llm_visual_completion": None,
        # New metrics placeholders
        "interaction_cost": 0.0,
        "precision_penalty": 0.0,
        "total_tokens": None,
        "num_turns": 1,
        "token_record_status": "not_found",
        "actual_modified_lines": 0,
        "min_required_lines": 0,
        "excess_lines": 0,
    }
    workspace_source = "patch_apply_workspace"

    if pred is None:
        base["llm_judge"] = {
            "requested": False,
            "status": "not_requested",
            "reason": "no_prediction",
            "semantic_score": None,
            "judge_breakdown": {},
            "aggregator_breakdown": {},
            "invalid_reasons": [],
        }
        base.update(dict(constraint_satisfaction=0.0, build_integrity=0.0, completion=0.0,
                         failure_modes=["no_prediction"]))
        return _attach_invalid_metadata(
            base,
            valid=False,
            invalid_stage="runner",
            invalid_code="no_prediction",
            invalid_reasons=["no_prediction"],
            runtime_status_snapshot={
                "prediction_present": False,
                "prediction_status": "missing",
                "workspace_source": "none",
                "apply_success": False,
                "llm_judge_status": "not_requested",
            },
        )

    raw_patch = get_patch(pred)
    normalized_patch = _normalize_submission_diff(raw_patch)
    pred["raw_submission_diff"] = raw_patch
    pred["normalized_submission_diff"] = normalized_patch
    pred_status = str(pred.get("status", "") or "").strip().lower()

    workspace_path = pred.get("workspace_path")
    if not workspace_path or not os.path.exists(workspace_path):
        logger.warning(f"Workspace not found at {workspace_path}, using prediction patch apply workspace")
        patch = normalized_patch
        try:
            ws = prepare_workspace(case)
        except RepoSnapshotUnresolvableError as exc:
            base["checker_results"]["prepare_workspace"] = {
                "passed": False,
                "score": None,
                "reason": str(exc),
            }
            base["llm_judge"] = {
                "requested": False,
                "status": "not_requested",
                "reason": "repo_snapshot_unresolvable",
                "semantic_score": None,
                "judge_breakdown": {},
                "aggregator_breakdown": {},
                "invalid_reasons": [],
            }
            base.update(dict(
                constraint_satisfaction=0.0,
                build_integrity=0.0,
                completion=0.0,
                interaction_cost=1.0,
                precision_penalty=1.0,
                failure_modes=["repo_snapshot_unresolvable"],
            ))
            return _attach_invalid_metadata(
                base,
                valid=False,
                invalid_stage="infra",
                invalid_code="repo_snapshot_unresolvable",
                invalid_reasons=["repo_snapshot_unresolvable", str(exc)],
                runtime_status_snapshot={
                    "prediction_present": True,
                    "prediction_status": pred_status,
                    "workspace_source": "missing",
                    "apply_success": False,
                    "llm_judge_status": "not_requested",
                    "token_record_status": "not_found",
                },
            )
        cr = base["checker_results"]

        # Stage 1
        apply_r = check_patch_apply(patch, ws)
        base["apply_success"] = apply_r["passed"]
        cr["check_patch_apply"] = apply_r

        if not apply_r["passed"]:
            base["llm_judge"] = {
                "requested": False,
                "status": "not_requested",
                "reason": "patch_not_applied",
                "semantic_score": None,
                "judge_breakdown": {},
                "aggregator_breakdown": {},
                "invalid_reasons": [],
            }
            cleanup_workspace(case, keep=keep_workspace)
            base.update(dict(constraint_satisfaction=0.0, build_integrity=0.0, completion=0.0,
                             failure_modes=["patch_not_applied"]))
            return _attach_invalid_metadata(
                base,
                valid=False,
                invalid_stage="runner",
                invalid_code="patch_not_applied",
                invalid_reasons=[
                    "patch_not_applied",
                    str(apply_r.get("reason", "") or "").strip(),
                ],
                runtime_status_snapshot={
                    "prediction_present": True,
                    "prediction_status": pred_status,
                    "workspace_source": workspace_source,
                    "apply_success": False,
                    "llm_judge_status": "not_requested",
                },
            )
    else:
        logger.info("Using runner-provided workspace directly. Extracting diff...")
        ws = workspace_path
        workspace_source = "runner_workspace"
        cr = base["checker_results"]

        canonical_delta = _canonical_workspace_delta(
            ws,
            extra_ignored_patterns=(),
        )
        raw_patch = canonical_delta.patch_text
        normalized_patch = _normalize_submission_diff(raw_patch)
        base["canonical_delta_touched_paths"] = canonical_delta.touched_paths
        base["canonical_delta_ignored_paths"] = canonical_delta.ignored_paths
        pred["raw_submission_diff"] = raw_patch
        pred["normalized_submission_diff"] = normalized_patch
        patch = normalized_patch

        apply_r = {
            "passed": True if patch else False,
            "score": 1.0 if patch else 0.0,
            "reason": "Canonical workspace delta extracted from final runner snapshot" if patch else "no canonical workspace delta extracted",
        }
        base["apply_success"] = apply_r["passed"]
        cr["check_patch_apply"] = apply_r

    # Stage 2

    # Compile regression
    compile_r = check_compile_regression(case, ws)
    cr["check_compile_regression"] = compile_r
    compile_ok = compile_r.get("passed") is True

    # Ref/label regression (from compile log)
    refcite_r = check_ref_label_regression(case, ws, compile_r)
    cr["check_ref_label_regression"] = refcite_r

    # Layout warning proxy from compile log (global sanity gate)
    layout_warn_r = check_layout_warnings(case, ws)
    cr["check_layout_warnings"] = layout_warn_r

    render_artifacts = collect_render_artifacts(case, ws, compile_r)
    base["render_artifacts"] = render_artifacts
    visual_signal_r = check_tf_visual_signals(case, ws, render_artifacts=render_artifacts, compile_result=compile_r)
    cr["check_tf_visual_signals"] = visual_signal_r

    # Solver-side visual evidence audit. The evaluator may render its own pages
    # for LLM judging, but this records whether the agent followed the TF
    # visual feedback contract itself.
    solver_visual_evidence_r = check_solver_visual_evidence(case, pred, ws)
    cr["check_solver_visual_evidence"] = solver_visual_evidence_r

    # Formatting correctness (subtype-specific)
    fmt_checker = SUBTYPE_CHECKERS[subtype]
    fmt_r = fmt_checker(case, ws)
    cr[f"check_{subtype}"] = fmt_r
    generic_submission_hygiene_r = {"passed": True, "score": 1.0, "reason": "not a template migration case", "issues": []}
    venue_submission_compliance_r = {"passed": True, "score": 1.0, "reason": "not a template migration case", "issues": []}
    if subtype == "tf_template_mode_migration":
        generic_submission_hygiene_r = check_tf_generic_submission_hygiene(case, ws)
        venue_submission_compliance_r = check_tf_venue_submission_compliance(case, ws)
    cr["check_tf_generic_submission_hygiene"] = generic_submission_hygiene_r
    cr["check_tf_venue_submission_compliance"] = venue_submission_compliance_r
    cr["check_required_checker_registry"] = {
        "passed": True,
        "score": 1.0,
        "reason": "all required checkers have executable implementations",
    }

    # Table centering (extra check for relevant subtypes)
    if subtype in ("table_style_update", "cross_file_style_unification"):
        ct_r = check_table_centering(case, ws)
        cr["check_table_centering"] = ct_r

    # Forbidden edits
    forbidden_r = check_forbidden_edits(case, patch)
    cr["check_forbidden_edits"] = forbidden_r
    template_asset_scope_r = check_template_asset_scope(case, patch)
    cr["check_template_asset_scope"] = template_asset_scope_r

    # ── Compute sub-scores ────────────────────────────────────────────────
    fmt_score = fmt_r.get("score")
    constraint_satisfaction = float(fmt_score) if isinstance(fmt_score, (int, float)) else 0.0
    if subtype == "tf_template_mode_migration":
        hygiene_score = generic_submission_hygiene_r.get("score")
        compliance_score = venue_submission_compliance_r.get("score")
        constraint_satisfaction = round(
            0.70 * (float(fmt_score) if isinstance(fmt_score, (int, float)) else 0.0)
            + 0.15 * (float(hygiene_score) if isinstance(hygiene_score, (int, float)) else 0.0)
            + 0.15 * (float(compliance_score) if isinstance(compliance_score, (int, float)) else 0.0),
            4,
        )
    if compile_r.get("passed") is True:
        build_integrity = 1.0
    elif compile_r.get("passed") is None:
        build_integrity = 0.5
    else:
        build_integrity = 0.0
    if build_integrity > 0.0 and refcite_r.get("passed") is False:
        build_integrity = max(0.0, build_integrity - max(0.3, refcite_r.get("score", 0.3)))
    layout_penalty = float(layout_warn_r.get("score", 0.0) or 0.0)
    if layout_penalty > 0.0:
        build_integrity = max(0.0, build_integrity - min(0.6, layout_penalty))
    cr["constraint_satisfaction"] = round(float(constraint_satisfaction), 4)
    cr["build_integrity"] = round(float(build_integrity), 4)

    # ── New Metrics: Interaction Cost & Precision Penalty ────────────────────────
    interaction_result = compute_interaction_cost_details(pred)
    interaction_cost = float(interaction_result["interaction_cost"] or 0.0)

    # Diff scope belongs to Precision Penalty/failure metadata, not Completion.
    scope_r = check_diff_scope(case, patch)
    cr["check_diff_scope"] = scope_r

    precision_result = compute_precision_penalty(
        case,
        patch,
        checker_results=cr,
    )
    precision_result = apply_workspace_precision_penalties(
        precision_result,
        scope_result=scope_r,
        compile_result=compile_r,
        refcite_result=refcite_r,
    )
    precision_penalty = precision_result["precision_penalty"]
    actual_modified_lines = precision_result["actual_modified_lines"]
    min_required_lines = precision_result["min_required_lines"]
    excess_lines = precision_result["excess_lines"]

    script_completion = compute_completion(constraint_satisfaction)
    rule_completion = script_completion
    completion = 0.0
    base["rule_completion"] = rule_completion
    subtype_judge_mode = _shared_judge_mode_for_subtype(normalized_subtype, TF_SUBTYPE_SPECS)
    shared_judge_result = None
    if subtype_judge_mode == "script+llm":
        shared_judge_result = run_shared_llm_judge(
            case=case,
            pred=pred,
            checker_results=cr,
            interaction_result=interaction_result,
            precision_result=precision_result,
            apply_success=bool(apply_r.get("passed", False)),
            compile_result=compile_r,
            workspace=ws,
            mode=llm_judge_mode,
            model=llm_judge_model,
            api_base=llm_judge_api_base,
            api_key_env=llm_judge_api_key_env,
            backend=llm_judge_backend,
            codex_bin=llm_judge_codex_bin,
            codex_workdir=llm_judge_codex_workdir,
            codex_model_provider=llm_judge_codex_model_provider,
            kimi_bin=llm_judge_kimi_bin,
            timeout=llm_judge_timeout,
            render_artifacts=render_artifacts,
        )
    if shared_judge_result is not None:
        judge_valid = bool(shared_judge_result.get("valid", False))
        judge_invalid_reasons = list(shared_judge_result.get("invalid_reasons", []))
        if not judge_valid:
            base["valid"] = False
            for reason in judge_invalid_reasons or ["llm_judge_invalid"]:
                if reason and reason not in base["invalid_reasons"]:
                    base["invalid_reasons"].append(reason)
        base["llm_judge"] = {
            "requested": True,
            "status": "success" if judge_valid else "invalid",
            "reason": "" if judge_valid else "judge returned invalid output",
            "semantic_score": (
                round(float(shared_judge_result.get("completion", 0.0) or 0.0), 4)
                if judge_valid
                else None
            ),
            "judge_breakdown": shared_judge_result.get("judge_breakdown", {}),
            "aggregator_breakdown": shared_judge_result.get("aggregator_breakdown", {}),
            "judge_output_repaired": bool(shared_judge_result.get("judge_output_repaired", False)),
            "judge_output_repair_reasons": list(shared_judge_result.get("judge_output_repair_reasons", [])),
            "judge_format_retry_count": int(shared_judge_result.get("judge_format_retry_count", 0) or 0),
            "invalid_reasons": judge_invalid_reasons,
        }
        llm_visual_completion = round(float(shared_judge_result.get("completion", 0.0) or 0.0), 4)
        base["llm_visual_completion"] = llm_visual_completion
        if judge_valid:
            if is_l3_whole_paper:
                completion = llm_visual_completion
                base["completion_breakdown"] = {
                    "source": "llm_primary_fullpaper_l3",
                    "weights": {"script": 0.0, "llm": 1.0},
                    "script_completion": round(float(script_completion), 4),
                    "llm_completion": llm_visual_completion,
                    "blended_completion": completion,
                    "judge_breakdown": shared_judge_result.get("judge_breakdown", {}),
                    "aggregator_breakdown": shared_judge_result.get("aggregator_breakdown", {}),
                }
            else:
                completion = round(
                    SCRIPT_COMPLETION_WEIGHT * script_completion + LLM_COMPLETION_WEIGHT * llm_visual_completion,
                    4,
                )
                base["completion_breakdown"] = {
                    "source": "script_llm_weighted_blend",
                    "weights": {"script": SCRIPT_COMPLETION_WEIGHT, "llm": LLM_COMPLETION_WEIGHT},
                    "script_completion": round(float(script_completion), 4),
                    "llm_completion": llm_visual_completion,
                    "blended_completion": completion,
                    "judge_breakdown": shared_judge_result.get("judge_breakdown", {}),
                    "aggregator_breakdown": shared_judge_result.get("aggregator_breakdown", {}),
                }
        else:
            completion = 0.0
            base["completion_breakdown"] = {
                "source": "invalid",
                "weights": {"script": 0.0, "llm": 0.0},
                "script_completion": round(float(script_completion), 4),
                "llm_completion": None,
                "judge_breakdown": shared_judge_result.get("judge_breakdown", {}),
                "aggregator_breakdown": shared_judge_result.get("aggregator_breakdown", {}),
            }
    elif subtype_judge_mode == "script+llm":
        base["valid"] = False
        invalid_reason = "llm_judge_required_for_family"
        if invalid_reason not in base["invalid_reasons"]:
            base["invalid_reasons"].append(invalid_reason)
        base["llm_judge"] = {
            "requested": True,
            "status": "invalid",
            "reason": invalid_reason,
            "semantic_score": None,
            "judge_breakdown": {},
            "aggregator_breakdown": {},
            "invalid_reasons": [invalid_reason],
            "judge_output_repaired": False,
            "judge_output_repair_reasons": [],
            "judge_format_retry_count": 0,
        }
        base["completion_breakdown"] = {
            "source": "invalid",
            "weights": {"script": 0.0, "llm": 0.0},
            "script_completion": round(float(script_completion), 4),
            "llm_completion": None,
        }
    else:
        completion = script_completion
        base["llm_judge"] = {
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
        base["completion_breakdown"] = {
            "source": "script_only",
            "weights": {"script": 1.0, "llm": 0.0},
            "script_completion": round(float(script_completion), 4),
            "llm_completion": None,
            "blended_completion": script_completion,
        }
    cr["llm_judge"] = {
        "passed": True if base.get("llm_judge", {}).get("status") == "success" else (None if subtype_judge_mode == "script+llm" else True),
        "score": (base.get("llm_judge", {}) or {}).get("semantic_score"),
        "reason": str((base.get("llm_judge", {}) or {}).get("reason") or (base.get("llm_judge", {}) or {}).get("status") or ""),
        "skipped": subtype_judge_mode != "script+llm",
    }
    non_llm_required_checkers = [name for name in required_checkers if name != "llm_judge"]
    required_unverifiable = _shared_required_checker_unverifiable(cr, non_llm_required_checkers)
    if required_unverifiable:
        base["valid"] = False
        base["invalid_reasons"].extend(["unverifiable_required_checks", *[f"unverifiable:{name}" for name in required_unverifiable]])

    llm_status = str((base.get("llm_judge", {}) or {}).get("status", "") or "").strip().lower()
    apply_layout_penalty = bool(layout_penalty > 0.0 and llm_status != "success" and bool(base.get("valid", True)))
    if apply_layout_penalty:
        completion_before_penalty = completion
        completion = round(max(0.0, completion - layout_penalty), 4)
        base["completion_breakdown"] = {
            **dict(base.get("completion_breakdown", {}) or {}),
            "layout_penalty_applied": True,
            "layout_penalty": round(layout_penalty, 4),
            "layout_penalty_reason": layout_warn_r.get("reason", ""),
            "completion_before_layout_penalty": completion_before_penalty,
            "completion_after_layout_penalty": completion,
        }
    elif layout_penalty > 0.0 and bool(base.get("valid", True)):
        base["completion_breakdown"] = {
            **dict(base.get("completion_breakdown", {}) or {}),
            "layout_penalty_applied": False,
            "layout_penalty": round(layout_penalty, 4),
            "layout_penalty_reason": "LLM judge valid: visual penalties handled by LLM branch; script layout penalty skipped.",
        }

    # Failure modes
    fms = []
    if fmt_r.get("passed") is False: fms.append("formatting_target_not_met")
    if base.get("evaluator_issues"): fms.append("evaluator_issue")
    if not compile_ok and compile_r.get("passed") is not None: fms.append("compile_regression")
    if forbidden_r.get("score", 0) > 0: fms.append("forbidden_region_modified")
    if template_asset_scope_r.get("passed") is False: fms.append("template_asset_scope_violation")
    if scope_r.get("score", 0) > 0.3: fms.append("over_rewrite")
    if refcite_r.get("passed") is False: fms.append("ref_label_regression")
    layout_severity = str(layout_warn_r.get("severity", "") or "").strip()
    if layout_severity == "severe":
        fms.append("layout_warning_severe")
    elif layout_severity == "high":
        fms.append("layout_warning_high")
    if base.get("llm_judge", {}).get("status") == "invalid": fms.append("llm_judge_invalid")
    if base.get("llm_judge", {}).get("status") != "success":
        fms.append("llm_judge_pending")
    if interaction_result.get("token_record_status") == "not_found":
        fms.append("token_not_found")

    critical_rule_application = None
    if bool(base.get("valid", True)):
        critical_rule_application = _shared_apply_critical_rules(
            case=case,
            checker_results=cr,
            subtype_spec=TF_SUBTYPE_SPECS.get(normalized_subtype),
            difficulty=case.get("difficulty", ""),
            valid=True,
            completion=completion,
            invalid_reasons=[],
            failure_modes=fms,
        )
        base["valid"] = bool(critical_rule_application["valid"])
        completion = critical_rule_application["completion"]
        fms = critical_rule_application["failure_modes"]

    if not keep_workspace:
        shutil.rmtree(ws, ignore_errors=True)

    base.update(dict(
        case_context=case,
        patch_text=patch,
        constraint_satisfaction=round(float(constraint_satisfaction), 4),
        build_integrity=round(float(build_integrity), 4),
        completion=0.0 if not bool(base.get("valid", True)) else completion,
        # New metrics
        interaction_cost=interaction_cost,
        precision_penalty=precision_penalty,
        total_tokens=interaction_result.get("total_tokens"),
        num_turns=interaction_result.get("num_turns", 1),
        token_record_status=interaction_result.get("token_record_status", "not_found"),
        actual_modified_lines=actual_modified_lines,
        min_required_lines=min_required_lines,
        excess_lines=excess_lines,
        failure_modes=fms,
        rule_completion=rule_completion,
        llm_visual_completion=base.get("llm_visual_completion"),
    ))
    if critical_rule_application is not None:
        base["critical_rules_result"] = critical_rule_application["critical_rules_result"]
    invalid_stage: Optional[str] = None
    invalid_code: Optional[str] = None
    invalid_reasons = list(base.get("invalid_reasons", []) or [])
    if not bool(base.get("valid", True)):
        llm_status_final = str((base.get("llm_judge", {}) or {}).get("status", "") or "").strip().lower()
        if critical_rule_application is not None and critical_rule_application["invalid_code"]:
            invalid_stage = critical_rule_application["invalid_stage"]
            invalid_code = critical_rule_application["invalid_code"]
            invalid_reasons = critical_rule_application["invalid_reasons"]
        elif "unverifiable_required_checks" in invalid_reasons:
            invalid_stage = "evaluator"
            invalid_code = "unverifiable_required_checks"
        elif llm_status_final == "invalid":
            invalid_stage = "judge"
            invalid_code = "llm_judge_invalid"
            if not invalid_reasons:
                invalid_reasons = ["llm_judge_invalid"]
        elif any(str(reason).startswith("missing_subtype_checker:") for reason in invalid_reasons):
            invalid_stage = "evaluator"
            invalid_code = "missing_subtype_checker"
        else:
            invalid_stage = "evaluator"
            invalid_code = "evaluator_issue"

    return _attach_invalid_metadata(
        base,
        valid=bool(base.get("valid", True)),
        invalid_stage=invalid_stage,
        invalid_code=invalid_code,
        invalid_reasons=invalid_reasons,
        runtime_status_snapshot={
            "prediction_present": True,
            "prediction_status": pred_status,
            "workspace_source": workspace_source,
            "apply_success": bool(base.get("apply_success")),
            "compile_passed": compile_r.get("passed"),
            "llm_judge_status": str((base.get("llm_judge", {}) or {}).get("status", "skipped") or "skipped"),
            "token_record_status": interaction_result.get("token_record_status", "not_found"),
        },
    )


# ===========================================================================
# Summary
# ===========================================================================

def summarize_results(results: List[Dict]) -> Dict:
    if not results:
        return {"total_cases": 0}
    n = len(results)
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

    applied = sum(1 for r in scoring_rows if r.get("apply_success"))
    constraint_ok = sum(1 for r in scoring_rows if r.get("constraint_satisfaction", 0) == 1.0)
    comps = [float(r.get("completion")) for r in scoring_rows if r.get("completion") is not None]
    interaction_costs = [float(r.get("interaction_cost")) for r in scoring_rows if r.get("interaction_cost") is not None]
    interaction_costs_all = [float(r.get("interaction_cost")) for r in results if r.get("interaction_cost") is not None]
    token_not_found_count = sum(1 for r in scoring_rows if r.get("token_record_status") == "not_found")
    token_not_found_count_all = sum(1 for r in results if r.get("token_record_status") == "not_found")
    fm_counts: Counter = Counter()
    llm_status_counts: Counter = Counter()
    evaluator_issue_counts: Counter = Counter()
    evaluator_issue_case_count = 0
    by_sub: Dict[str, dict] = defaultdict(lambda: {"count": 0, "c": [], "ic": []})
    by_diff: Dict[str, dict] = defaultdict(lambda: {"count": 0, "c": [], "ic": []})
    by_fmt: Dict[str, dict] = defaultdict(lambda: {"count": 0, "c": [], "ic": []})
    for r in scoring_rows:
        for fm in r.get("failure_modes", []):
            fm_counts[fm] += 1
        llm_status_counts[r.get("llm_judge", {}).get("status", "skipped")] += 1
        issues = r.get("evaluator_issues", []) or []
        if issues:
            evaluator_issue_case_count += 1
        for issue in issues:
            code = str(issue.get("code", "unknown"))
            evaluator_issue_counts[code] += 1
        st = r.get("task_subtype", "?")
        by_sub[st]["count"] += 1
        if r.get("completion") is not None:
            by_sub[st]["c"].append(float(r.get("completion")))
        if r.get("interaction_cost") is not None:
            by_sub[st]["ic"].append(float(r.get("interaction_cost")))
        d = r.get("difficulty", "?")
        by_diff[d]["count"] += 1
        if r.get("completion") is not None:
            by_diff[d]["c"].append(float(r.get("completion")))
        if r.get("interaction_cost") is not None:
            by_diff[d]["ic"].append(float(r.get("interaction_cost")))
        fc = r.get("formatting_change", "?")
        by_fmt[fc]["count"] += 1
        if r.get("completion") is not None:
            by_fmt[fc]["c"].append(float(r.get("completion")))
        if r.get("interaction_cost") is not None:
            by_fmt[fc]["ic"].append(float(r.get("interaction_cost")))

    invalid_stage_counts = Counter(str(r.get("invalid_stage") or "unknown") for r in invalid_rows)
    invalid_code_counts = Counter(str(r.get("invalid_code") or "unknown") for r in invalid_rows)
    invalid_reason_counts = Counter()
    for row in invalid_rows:
        for reason in row.get("invalid_reasons", []) or []:
            reason_str = str(reason).strip()
            if reason_str:
                invalid_reason_counts[reason_str] += 1

    def avg(lst):
        return round(sum(lst) / len(lst), 4) if lst else None

    def agg(d):
        return {
            k: {
                "count": v["count"],
                "avg_completion": avg(v["c"]),
                "avg_interaction_cost": avg(v["ic"]),
            }
            for k, v in d.items()
        }

    summary = {
        "total_cases": n,
        "scored_case_count": n_valid,
        "excluded_case_count": n - n_valid,
        "valid_case_count": n_valid,
        "invalid_case_count": n - n_valid,
        "valid_coverage": round(n_valid / n, 4),
        "invalid_breakdown": {
            "by_stage": dict(invalid_stage_counts),
            "by_code": dict(invalid_code_counts),
            "by_reason": dict(invalid_reason_counts),
        },
        "apply_rate": round(applied / n_valid, 4) if n_valid else None,
        "constraint_success_rate": round(constraint_ok / n_valid, 4) if n_valid else None,
        "avg_completion": avg(comps),
        "avg_completion_all_cases": avg(comps),
        "avg_interaction_cost": avg(interaction_costs),
        "avg_interaction_cost_all_cases": avg(interaction_costs_all),
        "token_not_found_count": token_not_found_count,
        "token_not_found_count_all_cases": token_not_found_count_all,
        "evaluator_issue_case_count": evaluator_issue_case_count,
        "evaluator_issue_counts": dict(evaluator_issue_counts),
        "needs_llm_judge_count": sum(1 for r in results if r.get("llm_judge", {}).get("requested")),
        "llm_judge_status_counts": dict(llm_status_counts),
        "by_subtype": agg(by_sub),
        "by_difficulty": agg(by_diff),
        "by_formatting_change": agg(by_fmt),
        "failure_mode_counts": dict(fm_counts),
    }
    summary.update(_tree_summarize_node_results(results))
    return summary


def exit_code_for_summary(summary: Dict[str, Any]) -> int:
    invalid_case_count = int(summary.get("invalid_case_count", 0) or 0)
    if invalid_case_count > 0:
        return 2
    return 0


# ===========================================================================
# CLI
# ===========================================================================

def parse_args():
    p = argparse.ArgumentParser(description="Typesetting & Formatting Evaluator",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--cases", default="../dataset/typesetting_formatting/typesetting_formatting_runtime_cases.jsonl")
    p.add_argument("--predictions", default="predictions/typesetting_formatting_predictions.jsonl")
    p.add_argument("--output-dir", default="results")
    p.add_argument("--run-name", default="")
    p.add_argument("--keep-workspace", action="store_true")
    p.add_argument("--case-ids", default="")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--llm-judge-mode", choices=["auto", "on", "off"], default="on")
    p.add_argument("--llm-judge-model", default="gpt-5.2")
    p.add_argument("--llm-judge-api-base", default=None)
    p.add_argument("--llm-judge-api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--llm-judge-backend", default="codex")
    p.add_argument("--llm-judge-codex-bin", default="codex")
    p.add_argument("--llm-judge-codex-workdir", default=None)
    p.add_argument("--llm-judge-codex-model-provider", default=None)
    p.add_argument("--llm-judge-kimi-bin", default="kimi")
    p.add_argument("--llm-judge-timeout", type=int, default=600)
    return p.parse_args()


def main():
    ensure_runtime_role("evaluator")
    args = parse_args()
    if args.verbose: logging.getLogger().setLevel(logging.DEBUG)
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.run_name}" if args.run_name else ""

    cases = load_cases(args.cases)
    preds = load_predictions(args.predictions)

    if args.case_ids:
        ids = {x.strip() for x in args.case_ids.split(",")}
        cases = {k:v for k,v in cases.items() if k in ids}

    logger.info(f"Evaluating {len(cases)} cases | predictions available: {len(preds)}")

    results = []
    for i, (cid, case) in enumerate(cases.items(), 1):
        logger.info(f"[{i}/{len(cases)}] {cid} ({case.get('task_subtype')} {case.get('difficulty')})")
        pred = preds.get(cid)
        try:
            r = evaluate_case(
                case,
                pred,
                keep_workspace=args.keep_workspace,
                llm_judge_mode=args.llm_judge_mode,
                llm_judge_model=args.llm_judge_model,
                llm_judge_api_base=args.llm_judge_api_base,
                llm_judge_api_key_env=args.llm_judge_api_key_env,
                llm_judge_backend=args.llm_judge_backend,
                llm_judge_codex_bin=args.llm_judge_codex_bin,
                llm_judge_codex_workdir=args.llm_judge_codex_workdir,
                llm_judge_codex_model_provider=args.llm_judge_codex_model_provider,
                llm_judge_kimi_bin=args.llm_judge_kimi_bin,
                llm_judge_timeout=args.llm_judge_timeout,
            )
        except Exception as exc:
            logger.error(f"[{cid}] Unexpected evaluation error: {exc}", exc_info=args.verbose)
            r = _attach_invalid_metadata(
                {
                    "case_id": cid,
                    "task_subtype": case.get("task_subtype", ""),
                    "formatting_change": case.get("formatting_change", ""),
                    "difficulty": case.get("difficulty", ""),
                    "evaluator_issues": [],
                    "apply_success": False,
                    "checker_results": {},
                    "failure_modes": [f"evaluation_exception:{type(exc).__name__}"],
                    "strong_judge_needed": bool(case.get("needs_llm_judge", False)),
                    "llm_judge": {"requested": False, "status": "error", "reason": str(exc)},
                    "completion_breakdown": {"source": "error"},
                    "rule_completion": None,
                    "llm_visual_completion": None,
                    "constraint_satisfaction": 0.0,
                    "build_integrity": 0.0,
                    "completion": 0.0,
                    "interaction_cost": 1.0,
                    "precision_penalty": 1.0,
                    "total_tokens": None,
                    "num_turns": 1,
                    "token_record_status": "not_found",
                    "actual_modified_lines": 0,
                    "min_required_lines": 0,
                    "excess_lines": 0,
                },
                valid=False,
                invalid_stage="evaluator",
                invalid_code=f"evaluation_exception:{type(exc).__name__}",
                invalid_reasons=[f"evaluation_exception:{type(exc).__name__}", str(exc)],
                runtime_status_snapshot={
                    "prediction_present": isinstance(pred, dict),
                    "prediction_status": (
                        str((pred or {}).get("status", "") or "").strip().lower()
                        if isinstance(pred, dict)
                        else "missing"
                    ),
                    "workspace_source": "error",
                    "apply_success": False,
                    "llm_judge_status": "error",
                },
            )
        results.append(r)
        logger.info(
            f"  completion={_fmt_float(r.get('completion'))}  interaction_cost={_fmt_float(r.get('interaction_cost'))}  "
            f"apply={'✓' if r.get('apply_success') else '✗'}  "
            f"llm={r.get('llm_judge', {}).get('status', 'skipped')}"
        )

    eval_path = out_dir / f"typesetting_formatting_eval_results{tag}.json"
    with open(eval_path, "w") as f: json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info(f"Results saved: {eval_path}")

    summary = summarize_results(results)
    summary["evaluated_at"] = datetime.datetime.utcnow().isoformat()+"Z"
    summary["predictions_file"] = str(args.predictions)
    sum_path = out_dir / f"typesetting_formatting_summary{tag}.json"
    with open(sum_path, "w") as f: json.dump(summary, f, indent=2, ensure_ascii=False)
    logger.info(f"Summary saved: {sum_path}")
    apply_rate_text = "n/a" if summary.get("apply_rate") is None else f"{float(summary['apply_rate']):.1%}"
    logger.info(f"  apply_rate={apply_rate_text}  "
                f"avg_completion={_fmt_float(summary.get('avg_completion'))}  "
                f"avg_interaction_cost={_fmt_float(summary.get('avg_interaction_cost'))}  "
                f"avg_interaction_cost={_fmt_float(summary.get('avg_interaction_cost'))}")
    exit_code = exit_code_for_summary(summary)
    if exit_code != 0:
        logger.error(
            "Invalid typesetting-formatting cases detected: invalid_case_count=%s",
            summary.get("invalid_case_count", 0),
        )
        raise SystemExit(exit_code)
    logger.info("Done.")


if __name__ == "__main__":
    main()
