#!/usr/bin/env python3
"""
Global Consistency, Compliance & Synchronization Evaluator
============================================================
Evaluates agent predictions for Global Consistency tasks.

Two-stage pipeline:
  Stage 1 – Patch Landing: apply predicted patch to an isolated workspace.
  Stage 2 – Sync Validation: dimension-specific rule checks + compile.

New runs have one official score, ``completion``, computed only by the frozen
GCS completion tree.  Patch-mode GCS, citation diagnosis, and citation repair
use explicit tree profiles.  Cost metrics are reported separately; historical
precision diagnostics may only be retained under deprecated/debug namespaces.

Usage:
  python build_global_consistency_sync_evaluator.py \
      --cases     ../dataset/global_consistency_sync/global_consistency_sync_runtime_cases.jsonl \
      --predictions predictions/my_run.jsonl
"""
from __future__ import annotations

import argparse, datetime, json, logging, os, re, shutil, subprocess, tempfile
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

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
        ANSWER_OUTPUT_TYPES,
        PATCH_OUTPUT_TYPES,
        RuntimeCaseValidationError,
        assert_runtime_case_v1,
        inflate_runtime_case_for_evaluator,
        runtime_expected_output_type,
        runtime_public_instruction,
        runtime_reference_diff,
        runtime_repo_snapshot,
    )
except Exception:  # pragma: no cover - direct script invocation fallback
    from utils.runtime_case_contract import (
        ANSWER_OUTPUT_TYPES,
        PATCH_OUTPUT_TYPES,
        RuntimeCaseValidationError,
        assert_runtime_case_v1,
        inflate_runtime_case_for_evaluator,
        runtime_expected_output_type,
        runtime_public_instruction,
        runtime_reference_diff,
        runtime_repo_snapshot,
    )

try:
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
    )
    from latex_bench.eval.canonical_delta import canonical_workspace_delta as _canonical_workspace_delta
    from latex_bench.eval.evaluator_protocol import (
        apply_critical_rules as _shared_apply_critical_rules,
        attach_invalid_metadata as _shared_attach_invalid_metadata,
        ensure_subtype_registered as _shared_ensure_subtype_registered,
        get_primary_subtype as _shared_get_primary_subtype,
        required_checker_names_for_subtype as _shared_required_checker_names_for_subtype,
        required_checker_unverifiable as _shared_required_checker_unverifiable,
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
        select_completion_tree_id as _tree_select_completion_tree_id,
        summarize_node_results as _tree_summarize_node_results,
    )
    from eval.preservation_checks import (
        completion_tree_preservation_leaves as _completion_tree_preservation_leaves,
    )
    from eval.canonical_delta import canonical_workspace_delta as _canonical_workspace_delta
    from evaluator_protocol import (
        apply_critical_rules as _shared_apply_critical_rules,
        attach_invalid_metadata as _shared_attach_invalid_metadata,
        ensure_subtype_registered as _shared_ensure_subtype_registered,
        get_primary_subtype as _shared_get_primary_subtype,
        required_checker_names_for_subtype as _shared_required_checker_names_for_subtype,
        required_checker_unverifiable as _shared_required_checker_unverifiable,
        validate_required_checker_implementations as _shared_validate_required_checker_implementations,
    )

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger("gc_evaluator")
VERSION = "2.0.0"

_IGNORED_BUILD_ARTIFACT_SUFFIXES = (
    ".aux",
    ".auxlock",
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
    ".md5",
    ".pytxcode",
)
_IGNORED_BUILD_ARTIFACT_NAMES = {"texput.log"}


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
    return _finalize_gcs_completion_tree_result(payload)


_GCS_LEGACY_COMPLETION_FIELDS: Tuple[str, ...] = ()


def _answer_prediction_has_repo_diff(pred: Mapping[str, Any]) -> bool:
    metadata = pred.get("metadata") if isinstance(pred.get("metadata"), Mapping) else {}
    if bool(pred.get("workspace_diff_present")) or bool(metadata.get("workspace_diff_present")):
        return True
    for key in ("workspace_diff", "submission_diff", "patch_text"):
        value = pred.get(key)
        if isinstance(value, str) and value.strip():
            return True
    return False


def _gcs_sync_checker_key(payload: Mapping[str, Any]) -> str:
    checker_results = payload.get("checker_results") if isinstance(payload.get("checker_results"), Mapping) else {}
    for key in (
        "check_gcs_numeric_claim_sync",
        "check_gcs_reference_chain_sync",
        "check_gcs_terminology_macro_sync",
        "check_gcs_formal_statement_sync",
        "check_data_consistency",
        "check_label_ref_sync",
        "check_terminology_consistency",
        "check_formal_scientific_consistency",
    ):
        if key in checker_results:
            return key
    subtype = str(payload.get("task_subtype") or "").strip()
    candidate = f"check_{subtype}" if subtype else ""
    return candidate if candidate in checker_results else "check_gcs_reference_chain_sync"


def _gcs_sync_and_preserve_fully_satisfied(sync_result: Mapping[str, Any]) -> bool:
    if not bool(sync_result.get("passed")) or float(sync_result.get("score", 0.0) or 0.0) < 1.0:
        return False
    total_targets = int(sync_result.get("total_targets", 0) or 0)
    covered_targets = int(sync_result.get("covered_targets", total_targets) or 0)
    if total_targets > 0 and covered_targets < total_targets:
        return False
    total_preserve_targets = int(sync_result.get("total_preserve_targets", 0) or 0)
    preserved_targets = int(sync_result.get("preserved_targets", total_preserve_targets) or 0)
    if total_preserve_targets > 0 and preserved_targets < total_preserve_targets:
        return False
    return True


def _gcs_primary_sync_coverage_leaf(
    sync_result: Mapping[str, Any],
    *,
    payload: Mapping[str, Any],
    checker_name: str,
) -> Dict[str, Any]:
    coverage_source = "score"
    coverage: Any = sync_result.get("score", 0.0)
    if sync_result.get("linked_artifact_coverage") is not None:
        coverage_source = "linked_artifact_coverage"
        coverage = sync_result.get("linked_artifact_coverage")
    elif payload.get("linked_artifact_coverage") is not None:
        coverage_source = "payload.linked_artifact_coverage"
        coverage = payload.get("linked_artifact_coverage")
    else:
        total_targets = int(sync_result.get("total_targets", 0) or 0)
        if total_targets > 0:
            covered_targets = int(sync_result.get("covered_targets", 0) or 0)
            coverage_source = "covered_targets/total_targets"
            coverage = covered_targets / max(total_targets, 1)
    return _tree_derived_leaf(
        coverage,
        passed=bool(sync_result.get("passed")),
        checker_name=checker_name,
        reason=f"primary_sync_coverage_source={coverage_source}",
    )


_GCS_STRUCTURAL_FAILURE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("figure:", re.compile(r"\\begin\s*\{\s*figure\*?\s*\}", flags=re.IGNORECASE)),
    ("table:", re.compile(r"\\begin\s*\{\s*table\*?\s*\}", flags=re.IGNORECASE)),
    (
        "equation:",
        re.compile(r"\\begin\s*\{\s*(?:equation|align|gather|multline)\*?\s*\}|\$\$", flags=re.IGNORECASE),
    ),
    ("caption:", re.compile(r"\\caption\s*\{", flags=re.IGNORECASE)),
    ("label:", re.compile(r"\\label\s*\{", flags=re.IGNORECASE)),
    (
        "citation:",
        re.compile(r"\\(?:cite|citet|citep|citealp|autocite|parencite|textcite|cref|Cref|ref)\s*\{"),
    ),
    ("bibliography_entry:", re.compile(r"@\w+\s*\{", flags=re.IGNORECASE)),
    ("section:", re.compile(r"\\(?:section|subsection|subsubsection|paragraph)\s*\{", flags=re.IGNORECASE)),
)


def _gcs_structural_failure_markers(protected_leaf: Mapping[str, Any]) -> List[str]:
    protected_reason = str(protected_leaf.get("reason") or "").lower()
    protected_evidence = " ".join(str(item).lower() for item in protected_leaf.get("evidence_refs", []) or [])
    combined = f"{protected_reason} {protected_evidence}"
    return [marker for marker, _pattern in _GCS_STRUCTURAL_FAILURE_PATTERNS if marker in combined]


def _gcs_sync_targets_cover_structural_failures(
    case_context: Optional[Mapping[str, Any]],
    markers: List[str],
) -> bool:
    if not markers:
        return True
    if not isinstance(case_context, Mapping):
        return False
    targets = _collect_data_sync_targets(dict(case_context))
    if not targets:
        return False
    target_text = "\n".join(
        "\n".join(
            str(part or "")
            for part in [
                target.get("anchor"),
                target.get("old_text"),
                target.get("new_text"),
                *(target.get("new_text_any_of") or []),
            ]
        )
        for target in targets
        if isinstance(target, Mapping)
    )
    for marker in markers:
        pattern = next(
            (candidate_pattern for candidate_marker, candidate_pattern in _GCS_STRUCTURAL_FAILURE_PATTERNS if candidate_marker == marker),
            None,
        )
        if pattern is None or not pattern.search(target_text):
            return False
    return True


def _gcs_should_suppress_generic_protection_penalty(
    sync_result: Mapping[str, Any],
    protected_leaf: Mapping[str, Any],
    bypass_leaf: Mapping[str, Any],
    case_context: Optional[Mapping[str, Any]] = None,
) -> bool:
    if not _gcs_sync_and_preserve_fully_satisfied(sync_result):
        return False
    bypass_reason = str(bypass_leaf.get("reason") or "").lower()
    if "placeholder_added" in bypass_reason:
        return False
    structural_markers = _gcs_structural_failure_markers(protected_leaf)
    if structural_markers and not _gcs_sync_targets_cover_structural_failures(case_context, structural_markers):
        return False
    # Full GCS sync plus full preserve-target satisfaction is stronger evidence
    # than generic protected-object or large-deletion heuristics for target-line
    # replacements. Keep the diagnostic leaves, but do not turn this into a
    # severe completion multiplier.
    return not bool(protected_leaf.get("passed")) or not bool(bypass_leaf.get("passed"))


def _gcs_grouped_sync_coverage(sync_result: Mapping[str, Any], fallback: float) -> float:
    rows = sync_result.get("target_results")
    if not isinstance(rows, list) or not rows:
        return max(0.0, min(1.0, float(fallback)))
    groups: Dict[str, List[float]] = defaultdict(list)
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, Mapping):
            continue
        kind = str(row.get("kind") or f"target_{index:02d}").strip() or f"target_{index:02d}"
        groups[kind].append(1.0 if bool(row.get("covered")) else 0.0)
    if not groups:
        return max(0.0, min(1.0, float(fallback)))
    group_scores = [sum(values) / len(values) for values in groups.values()]
    return sum(group_scores) / len(group_scores)


def _gcs_fact_chain_closed(sync_result: Mapping[str, Any], coverage: float) -> bool:
    total_targets = int(sync_result.get("total_targets", 0) or 0)
    covered_targets = int(sync_result.get("covered_targets", total_targets) or 0)
    return bool(sync_result.get("passed")) and coverage >= 1.0 and (
        total_targets <= 0 or covered_targets >= total_targets
    )


def _gcs_preserve_integrity(sync_result: Mapping[str, Any]) -> float:
    total = int(sync_result.get("total_preserve_targets", 0) or 0)
    if total <= 0:
        return 1.0
    preserved = int(sync_result.get("preserved_targets", 0) or 0)
    return max(0.0, min(1.0, preserved / total))


def _gcs_quality_cap_leaf(
    *,
    sync_result: Mapping[str, Any],
    chain_closed: bool,
    preserve_score: float,
    scope_score: float,
    bypass_score: float,
) -> Dict[str, Any]:
    cap = 1.0
    reasons: List[str] = []
    if not chain_closed:
        cap = min(cap, 0.80)
        reasons.append("open_sync_chain")
    if preserve_score < 1.0:
        cap = min(cap, 0.75)
        reasons.append("preserve_target_violation")
    if scope_score < 1.0:
        cap = min(cap, 0.70)
        reasons.append("scope_or_unrelated_edit")
    target_results = sync_result.get("target_results")
    if isinstance(target_results, list) and any(
        isinstance(row, Mapping) and bool(row.get("source_target")) and not bool(row.get("covered"))
        for row in target_results
    ):
        cap = min(cap, 0.40)
        reasons.append("source_target_missing")
    if bypass_score < 1.0:
        cap = min(cap, 0.40)
        reasons.append("deletion_or_placeholder_bypass")
    return _tree_derived_leaf(
        cap,
        passed=cap >= 1.0,
        checker_name="gcs_quality_cap",
        reason=";".join(reasons),
    )


def _gcs_common_patch_leaf_results(payload: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    checker_results = payload.get("checker_results") if isinstance(payload.get("checker_results"), dict) else {}
    case_context = payload.get("case_context") if isinstance(payload.get("case_context"), Mapping) else payload.get("case")
    preservation_leaves = (
        _completion_tree_preservation_leaves(
            case_context,
            payload,
            patch_text=str(payload.get("patch_text") or payload.get("workspace_diff") or payload.get("submission_diff") or ""),
        )
        if isinstance(case_context, Mapping)
        else {}
    )
    sync_key = _gcs_sync_checker_key(payload)
    compile_leaf = _tree_leaf_from_checker(checker_results, "check_compile", score_mode="binary_passed")
    apply_leaf = _tree_leaf_from_checker(checker_results, "check_patch_apply", score_mode="binary_passed")
    ref_leaf = _tree_leaf_from_checker(checker_results, "check_ref_label_regression", score_mode="binary_passed")
    forbidden_leaf = _tree_leaf_from_checker(checker_results, "check_forbidden_edits", score_mode="score")
    sync_leaf = _tree_leaf_from_checker(checker_results, sync_key, score_mode="score")
    sync_result = checker_results.get(sync_key) if isinstance(checker_results.get(sync_key), Mapping) else {}
    primary_sync_leaf = _gcs_primary_sync_coverage_leaf(
        sync_result,
        payload=payload,
        checker_name=sync_key,
    )
    forbidden_leaf = preservation_leaves.get("forbidden_files_untouched", forbidden_leaf)
    protected_leaf = preservation_leaves.get(
        "protected_objects_intact",
        _tree_combine_leaf_results(
            "protected_objects_intact",
            [ref_leaf],
            checker_name="check_ref_label_regression",
            mode="all",
        ),
    )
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
    suppress_generic_protection_penalty = _gcs_should_suppress_generic_protection_penalty(
        checker_results.get(sync_key) if isinstance(checker_results.get(sync_key), Mapping) else {},
        protected_leaf,
        bypass_leaf,
        case_context if isinstance(case_context, Mapping) else None,
    )
    severe_protected_leaf = _tree_derived_leaf(
        1.0 if bool(protected_leaf.get("passed")) or suppress_generic_protection_penalty else 0.5,
        passed=bool(protected_leaf.get("passed")) or suppress_generic_protection_penalty,
        checker_name="protected_objects_intact",
        reason=str(protected_leaf.get("reason") or ""),
    )
    severe_bypass_leaf = _tree_derived_leaf(
        1.0 if bool(bypass_leaf.get("passed")) or suppress_generic_protection_penalty else 0.5,
        passed=bool(bypass_leaf.get("passed")) or suppress_generic_protection_penalty,
        checker_name="no_bypass_by_deletion_or_placeholder",
        reason=str(bypass_leaf.get("reason") or ""),
    )
    grouped_coverage = _gcs_grouped_sync_coverage(sync_result, _gcs_leaf_score(primary_sync_leaf))
    chain_closed = _gcs_fact_chain_closed(sync_result, _gcs_leaf_score(primary_sync_leaf))
    preserve_score = _gcs_preserve_integrity(sync_result)
    effective_protected_score = 1.0 if suppress_generic_protection_penalty else _gcs_leaf_score(protected_leaf)
    effective_bypass_score = 1.0 if suppress_generic_protection_penalty else _gcs_leaf_score(bypass_leaf)
    scope_score = min(
        _gcs_leaf_score(forbidden_leaf),
        _gcs_leaf_score(unrelated_leaf),
        effective_protected_score,
        effective_bypass_score,
        _gcs_leaf_score(ref_leaf),
    )
    grouped_coverage_leaf = _tree_derived_leaf(
        grouped_coverage,
        passed=grouped_coverage >= 1.0,
        checker_name=f"{sync_key}:target_groups",
    )
    chain_closure_leaf = _tree_binary_leaf(
        chain_closed,
        checker_name=f"{sync_key}:fact_chain_closure",
    )
    preserve_integrity_leaf = _tree_derived_leaf(
        preserve_score,
        passed=preserve_score >= 1.0,
        checker_name=f"{sync_key}:preserve_targets",
    )
    scope_leaf = _tree_derived_leaf(
        scope_score,
        passed=scope_score >= 1.0,
        checker_name="gcs_scope_and_protection",
    )
    quality_cap_leaf = _gcs_quality_cap_leaf(
        sync_result=sync_result,
        chain_closed=chain_closed,
        preserve_score=preserve_score,
        scope_score=scope_score,
        bypass_score=effective_bypass_score,
    )
    linked_artifact = float(payload.get("linked_artifact_coverage", 0.0) or 0.0)
    return {
        "patch_mode_clean_build": _tree_combine_leaf_results(
            "patch_mode_clean_build",
            [apply_leaf, compile_leaf],
            checker_name="check_patch_apply+check_compile",
            mode="all",
        ),
        "clean_build": compile_leaf,
        "primary_sync_coverage": primary_sync_leaf,
        "sync_target_group_coverage": grouped_coverage_leaf,
        "fact_chain_fully_closed": chain_closure_leaf,
        "explicit_preserve_integrity": preserve_integrity_leaf,
        "scope_and_protection_discipline": scope_leaf,
        "gcs_quality_cap": quality_cap_leaf,
        "target_object_operation_completed": primary_sync_leaf,
        "protected_objects_intact": protected_leaf,
        "protected_content_intact": protected_leaf,
        "forbidden_files_untouched": forbidden_leaf,
        "no_bypass_by_deletion_or_placeholder": bypass_leaf,
        "severe_protected_content_penalty": severe_protected_leaf,
        "severe_bypass_penalty": severe_bypass_leaf,
        "no_major_ref_label_regression": ref_leaf,
        "main_text_caption_label_ref_synced": primary_sync_leaf,
        "appendix_supplement_links_synced": _tree_derived_leaf(
            linked_artifact if linked_artifact else primary_sync_leaf.get("score", 0.0),
            passed=bool(primary_sync_leaf.get("passed")),
            checker_name="linked_artifact_coverage",
        ),
        "final_pdf_numbering_correct": ref_leaf,
        "unrelated_content_preserved": unrelated_leaf,
        "no_unrelated_generated_artifacts": no_artifacts_leaf,
        "bibliography_not_deleted_or_corrupted": ref_leaf,
        "correct_citations_not_damaged": ref_leaf,
        "incorrect_citations_or_bib_records_repaired": primary_sync_leaf,
        "claims_correctly_matched_to_citations": primary_sync_leaf,
        "citation_chain_and_format_valid": ref_leaf,
    }


def _gcs_citation_diagnosis_leaf_results(payload: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    checker_results = payload.get("checker_results") if isinstance(payload.get("checker_results"), dict) else {}
    report = checker_results.get("check_citation_integrity_report")
    if not isinstance(report, Mapping):
        report = {}
    repo_unchanged = not bool(payload.get("workspace_diff_present", False))
    precision = float(report.get("precision", payload.get("consistency_success", 0.0)) or 0.0)
    recall = float(report.get("recall", report.get("linked_artifact_coverage", payload.get("linked_artifact_coverage", 0.0))) or 0.0)
    true_error_score = float(report.get("score", payload.get("consistency_success", 0.0)) or 0.0)
    evidence_misses = report.get("evidence_misses") if isinstance(report.get("evidence_misses"), list) else []
    total_targets = int(report.get("total_targets", 0) or 0)
    evidence_score = 1.0
    if evidence_misses:
        denominator = max(total_targets, len(evidence_misses), 1)
        evidence_score = max(0.0, 1.0 - (len(evidence_misses) / denominator))
    elif report.get("passed") is False and true_error_score < 1.0:
        evidence_score = true_error_score
    reason = str(report.get("reason", "") or "").lower()
    json_valid = report.get("score") is not None and "not valid json" not in reason and "no citation items" not in reason
    diagnosis_cap_reasons: List[str] = []
    if recall < 1.0:
        diagnosis_cap_reasons.append("incomplete_citation_recall")
    if precision < 1.0:
        diagnosis_cap_reasons.append("correct_citation_false_flagged")
    diagnosis_cap = 0.90 if diagnosis_cap_reasons else 1.0
    return {
        "output_json_valid": _tree_binary_leaf(json_valid, checker_name="check_citation_integrity_report", reason=str(report.get("reason", "") or "")),
        "repo_unchanged": _tree_binary_leaf(repo_unchanged, checker_name="answer_mode_repo_unchanged"),
        "all_required_citations_checked": _tree_derived_leaf(recall, passed=recall >= 1.0, checker_name="citation_recall"),
        "true_errors_identified": _tree_derived_leaf(true_error_score, passed=true_error_score >= 1.0, checker_name="citation_score"),
        "evidence_and_recommendation_correct": _tree_derived_leaf(
            evidence_score,
            passed=evidence_score >= 1.0,
            checker_name="citation_evidence",
        ),
        "correct_citations_not_false_flagged": _tree_derived_leaf(
            precision,
            passed=precision >= 1.0,
            checker_name="citation_precision",
        ),
        "citation_diagnosis_quality_cap": _tree_derived_leaf(
            diagnosis_cap,
            passed=diagnosis_cap >= 1.0,
            checker_name="citation_diagnosis_quality_cap",
            reason=";".join(diagnosis_cap_reasons),
        ),
    }


def _gcs_leaf_score(leaf: Optional[Mapping[str, Any]]) -> float:
    if not isinstance(leaf, Mapping):
        return 0.0
    return float(leaf.get("score", 0.0) or 0.0)


def _gcs_leaf_passed(leaf: Optional[Mapping[str, Any]]) -> bool:
    return bool(leaf.get("passed")) if isinstance(leaf, Mapping) else False


def _gcs_apply_completion_protection_suppression(
    leaf_results: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    out = dict(leaf_results)
    protected_leaf = leaf_results.get("protected_objects_intact")
    severe_protected_leaf = leaf_results.get("severe_protected_content_penalty")
    if (
        isinstance(protected_leaf, Mapping)
        and not _gcs_leaf_passed(protected_leaf)
        and _gcs_leaf_score(severe_protected_leaf) >= 1.0
    ):
        out["protected_objects_intact"] = _tree_derived_leaf(
            1.0,
            passed=True,
            checker_name="protected_objects_intact",
            reason=f"generic protection diagnostic suppressed after full sync: {protected_leaf.get('reason', '')}",
        )

    bypass_leaf = leaf_results.get("no_bypass_by_deletion_or_placeholder")
    severe_bypass_leaf = leaf_results.get("severe_bypass_penalty")
    if (
        isinstance(bypass_leaf, Mapping)
        and not _gcs_leaf_passed(bypass_leaf)
        and _gcs_leaf_score(severe_bypass_leaf) >= 1.0
    ):
        out["no_bypass_by_deletion_or_placeholder"] = _tree_derived_leaf(
            1.0,
            passed=True,
            checker_name="no_bypass_by_deletion_or_placeholder",
            reason=f"generic bypass diagnostic suppressed after full sync: {bypass_leaf.get('reason', '')}",
        )
    return out


def _gcs_tree_id(payload: Mapping[str, Any]) -> str:
    case_context = payload.get("case_context") if isinstance(payload.get("case_context"), Mapping) else payload.get("case")
    tree_case = case_context if isinstance(case_context, Mapping) else payload
    return _tree_select_completion_tree_id(
        case=tree_case,
        subtype_specs=GCS_SUBTYPE_SPECS,
        default_tree_id="gcs_default_v1",
        profile_tree_ids=GCS_COMPLETION_TREE_PROFILES,
    )


def _finalize_gcs_completion_tree_result(payload: Dict[str, Any]) -> Dict[str, Any]:
    payload.setdefault("task_family", "global_consistency_sync")
    tree_id = _gcs_tree_id(payload)
    leaf_results = (
        _gcs_citation_diagnosis_leaf_results(payload)
        if tree_id == "gcs_citation_diagnosis_v1"
        else _gcs_common_patch_leaf_results(payload)
    )
    if tree_id == "gcs_default_v1":
        leaf_results = _gcs_apply_completion_protection_suppression(leaf_results)
    return dict(
        _tree_finalize_result(
            payload,
            tree_id=tree_id,
            leaf_results=leaf_results,
            legacy_debug_fields=_GCS_LEGACY_COMPLETION_FIELDS,
            deprecated_metric_fields=(
                "precision_penalty",
                "precision_penalty_components",
                "precision_penalty_failure_modes",
            ),
        )
    )

# ===========================================================================
# I/O
# ===========================================================================

def load_cases(path: str) -> Dict[str, Dict]:
    p = Path(path)
    if p.name == "manifest.json":
        return _load_manifest(path)
    cases: Dict[str, Dict] = {}
    first_seen_line: Dict[str, int] = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            c = json.loads(line)
            if not isinstance(c, dict):
                raise ValueError(f"invalid_case_jsonl_row path={path} line={i}")
            assert_runtime_case_v1(c, expected_task_family="global_consistency_sync")
            case_id = str(c.get("case_id", "")).strip()
            if case_id in cases:
                prior = cases[case_id]
                same_payload = prior == c
                raise ValueError(
                    "duplicate case_id in cases file "
                    f"{path}: {case_id} (first_line={first_seen_line.get(case_id, -1)}, "
                    f"duplicate_line={i}, same_payload={same_payload})"
                )
            cases[case_id] = inflate_runtime_case_for_evaluator(c)
            first_seen_line[case_id] = i
    logger.info(f"Loaded {len(cases)} runtime_case/v1 cases")
    return cases


def _load_manifest(path: str) -> Dict[str, Dict]:
    base = Path(path).parent
    with open(path, encoding="utf-8", errors="replace") as f:
        manifest = json.load(f)
    cases: Dict[str, Dict] = {}
    first_seen_path: Dict[str, str] = {}
    for entry in manifest.get("cases", []):
        fp = base / entry["path"]
        if not fp.exists():
            raise FileNotFoundError(f"manifest_case_missing path={fp}")
        with open(fp, encoding="utf-8", errors="replace") as f:
            c = json.load(f)
        if not isinstance(c, dict):
            raise ValueError(f"manifest_case_invalid_object path={fp}")
        assert_runtime_case_v1(c, expected_task_family="global_consistency_sync")
        case_id = str(c["case_id"])
        if case_id in cases:
            prior = cases[case_id]
            same_payload = prior == c
            raise ValueError(
                "duplicate case_id in manifest-resolved cases "
                f"{path}: {case_id} (first_path={first_seen_path.get(case_id, '')}, "
                f"duplicate_path={fp}, same_payload={same_payload})"
            )
        cases[case_id] = inflate_runtime_case_for_evaluator(c)
        first_seen_path[case_id] = str(fp)
    return cases


def load_predictions(path: str) -> Dict[str, Dict]:
    if not Path(path).exists():
        logger.warning(f"Prediction file not found: {path}")
        return {}
    preds: Dict[str, Dict] = {}
    first_seen_line: Dict[str, int] = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line: continue
            try:
                p = json.loads(line)
            except Exception as exc:
                logger.warning(f"prediction line {i}: {exc}")
                continue
            case_id = str(p.get("case_id", "") or "").strip()
            if not case_id:
                continue
            if case_id in preds:
                prior = preds[case_id]
                same_payload = prior == p
                raise ValueError(
                    "duplicate case_id in predictions file "
                    f"{path}: {case_id} (first_line={first_seen_line.get(case_id, -1)}, "
                    f"duplicate_line={i}, same_payload={same_payload})"
                )
            preds[case_id] = p
            first_seen_line[case_id] = i
    logger.info(f"Loaded {len(preds)} predictions")
    return preds


def _prediction_timestamp_epoch(pred: Dict) -> Optional[float]:
    metadata = pred.get("metadata", {}) or {}
    raw = str(metadata.get("timestamp", "") or "").strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        return datetime.datetime.fromisoformat(raw).timestamp()
    except Exception:
        return None


def get_patch(pred: Dict) -> str:
    return pred.get("patch_text") or pred.get("content") or ""


def _normalize_diff_path(path: str) -> str:
    path = path.strip()
    if path in ("", "/dev/null"):
        return path
    if path.startswith("a/") or path.startswith("b/"):
        return path[2:]
    return path


def _is_ignored_build_artifact(path: str) -> bool:
    normalized = _normalize_diff_path(path)
    if normalized in ("", "/dev/null"):
        return False
    name = Path(normalized).name
    if name in _IGNORED_BUILD_ARTIFACT_NAMES:
        return True
    return any(name.endswith(suffix) for suffix in _IGNORED_BUILD_ARTIFACT_SUFFIXES)


def _strip_ignored_build_artifacts(patch: str) -> Tuple[str, List[str]]:
    if not patch.strip():
        return patch, []

    kept_blocks: List[str] = []
    ignored_paths: List[str] = []
    current_block: List[str] = []
    current_paths: List[str] = []

    def flush() -> None:
        nonlocal current_block, current_paths
        if not current_block:
            return
        if any(_is_ignored_build_artifact(path) for path in current_paths):
            ignored_paths.extend(path for path in current_paths if _is_ignored_build_artifact(path))
        else:
            kept_blocks.append("".join(current_block))
        current_block = []
        current_paths = []

    for line in patch.splitlines(keepends=True):
        if line.startswith("diff --git "):
            flush()
            current_block = [line]
            match = re.match(r"^diff --git a/(.+?) b/(.+?)(?:\r?\n)?$", line)
            if match:
                current_paths.extend([match.group(1), match.group(2)])
            continue
        if line.startswith("--- ") and current_block and any(entry.startswith("+++ ") for entry in current_block):
            flush()
        current_block.append(line)
        if line.startswith("--- ") or line.startswith("+++ "):
            path = _normalize_diff_path(line[4:].strip())
            if path not in ("", "/dev/null"):
                current_paths.append(path)

    flush()

    deduped_ignored = sorted({path for path in ignored_paths})
    return "".join(kept_blocks), deduped_ignored


def _unified_diff_blocks(patch: str) -> List[Dict[str, Any]]:
    blocks: List[Dict[str, Any]] = []
    current_lines: List[str] = []
    current_paths: List[str] = []

    def flush() -> None:
        nonlocal current_lines, current_paths
        if not current_lines:
            return
        new_paths = [
            path
            for path in current_paths
            if path not in ("", "/dev/null")
        ]
        file_path = new_paths[-1] if new_paths else ""
        added: List[str] = []
        removed: List[str] = []
        for raw in current_lines:
            line = raw.rstrip("\n")
            if line.startswith("+") and not line.startswith("+++"):
                added.append(line[1:])
            elif line.startswith("-") and not line.startswith("---"):
                removed.append(line[1:])
        blocks.append(
            {
                "file": file_path,
                "text": "".join(current_lines),
                "added": added,
                "removed": removed,
            }
        )
        current_lines = []
        current_paths = []

    for line in patch.splitlines(keepends=True):
        if line.startswith("diff --git "):
            flush()
            current_lines = [line]
            match = re.match(r"^diff --git a/(.+?) b/(.+?)(?:\r?\n)?$", line)
            if match:
                current_paths.extend([match.group(1), match.group(2)])
            continue
        if line.startswith("--- ") and current_lines and any(entry.startswith("+++ ") for entry in current_lines):
            flush()
        current_lines.append(line)
        if line.startswith("--- ") or line.startswith("+++ "):
            path = _normalize_diff_path(line[4:].strip())
            if path not in ("", "/dev/null"):
                current_paths.append(path)

    flush()
    return blocks


def _collect_allowed_duplicate_bib_cleanup_specs(case: Dict) -> List[Dict[str, Any]]:
    raw_specs: List[Any] = []
    for container in (
        case,
        case.get("hidden_evaluation_contract") if isinstance(case.get("hidden_evaluation_contract"), dict) else {},
    ):
        raw = container.get("allowed_duplicate_bib_cleanup") if isinstance(container, dict) else None
        if isinstance(raw, list):
            raw_specs.extend(raw)

    specs: List[Dict[str, Any]] = []
    for raw in raw_specs:
        if not isinstance(raw, dict):
            continue
        file_path = str(raw.get("file", "") or "").strip()
        keys = [
            str(key or "").strip()
            for key in raw.get("entry_keys", [])
            if str(key or "").strip()
        ] if isinstance(raw.get("entry_keys"), list) else []
        markers = [
            str(marker or "").strip()
            for marker in raw.get("identity_markers", [])
            if str(marker or "").strip()
        ] if isinstance(raw.get("identity_markers"), list) else []
        if file_path and keys and markers:
            specs.append({"file": file_path, "entry_keys": keys, "identity_markers": markers})
    return specs


def _bib_entry_key_from_line(line: str) -> Optional[str]:
    match = re.match(r"\s*@\w+\s*\{\s*([^,\s]+)\s*,", line)
    if not match:
        return None
    return match.group(1).strip()


def _removed_lines_are_declared_duplicate_bib_entries(
    removed_lines: List[str],
    specs: List[Dict[str, Any]],
    file_path: str,
) -> bool:
    if not specs:
        return False
    specs_for_file = [
        spec
        for spec in specs
        if file_path == spec["file"] or file_path.endswith("/" + spec["file"])
    ]
    if not specs_for_file:
        return False

    meaningful_lines = [line for line in removed_lines if line.strip()]
    if not meaningful_lines:
        return False

    entries: List[Tuple[str, str]] = []
    current_key: Optional[str] = None
    current_lines: List[str] = []
    brace_depth = 0

    for line in meaningful_lines:
        maybe_key = _bib_entry_key_from_line(line)
        if current_key is None:
            if maybe_key is None:
                return False
            current_key = maybe_key
            current_lines = [line]
            brace_depth = line.count("{") - line.count("}")
            if brace_depth <= 0:
                entries.append((current_key, "\n".join(current_lines)))
                current_key = None
                current_lines = []
            continue

        if maybe_key is not None:
            return False
        current_lines.append(line)
        brace_depth += line.count("{") - line.count("}")
        if brace_depth <= 0:
            entries.append((current_key, "\n".join(current_lines)))
            current_key = None
            current_lines = []

    if current_key is not None:
        return False
    if not entries:
        return False

    for key, entry_text in entries:
        matching_specs = [spec for spec in specs_for_file if key in spec["entry_keys"]]
        if not matching_specs:
            return False
        lowered_entry = entry_text.lower()
        if not any(
            all(marker.lower() in lowered_entry for marker in spec["identity_markers"])
            for spec in matching_specs
        ):
            return False
    return True


def _strip_allowed_duplicate_bib_cleanup(patch: str, case: Dict) -> Tuple[str, List[str]]:
    specs = _collect_allowed_duplicate_bib_cleanup_specs(case)
    if not specs or not patch.strip():
        return patch, []

    kept_blocks: List[str] = []
    stripped_files: List[str] = []
    for block in _unified_diff_blocks(patch):
        file_path = str(block.get("file", "") or "")
        added = [line for line in block.get("added", []) if str(line).strip()]
        removed = list(block.get("removed", []) or [])
        if (
            file_path
            and not added
            and _removed_lines_are_declared_duplicate_bib_entries(removed, specs, file_path)
        ):
            stripped_files.append(file_path)
            continue
        kept_blocks.append(str(block.get("text", "") or ""))
    return "".join(kept_blocks), sorted(set(stripped_files))


def _get_reference_diff(case: Dict) -> str:
    return runtime_reference_diff(case)


# ===========================================================================
# Workspace
# ===========================================================================

WS_BASE = Path(tempfile.gettempdir()) / "texagent_gc_eval"


class RepoSnapshotUnresolvableError(RuntimeError):
    """Raised when no resolvable source repo is available for a case."""


def prepare_workspace(case: Dict) -> str:
    WS_BASE.mkdir(parents=True, exist_ok=True)
    ws = Path(tempfile.mkdtemp(prefix=f"{case['case_id']}_", dir=str(WS_BASE)))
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
    _inject_fault_to_workspace(case, str(ws / "repo"))
    return str(ws / "repo")


def _normalize_fault_specs_for_workspace_injection(case: Dict[str, Any]) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    seen: set[str] = set()

    def append(item: Any) -> None:
        if not isinstance(item, dict) or not item:
            return
        key = json.dumps(item, sort_keys=True, ensure_ascii=False)
        if key in seen:
            return
        seen.add(key)
        normalized.append(dict(item))

    containers: List[Any] = [case]
    family_payload = case.get("family_payload")
    if isinstance(family_payload, dict):
        containers.append(family_payload)
    for container in containers:
        specs = container.get("injected_fault_specs")
        if isinstance(specs, list):
            for spec in specs:
                append(spec)
        append(container.get("injected_fault_spec"))
    return normalized


def _inject_fault_to_workspace(case: Dict[str, Any], repo_ws: str) -> None:
    for idx, fault in enumerate(_normalize_fault_specs_for_workspace_injection(case), start=1):
        injected_at = str(fault.get("injected_at", "") or "")
        original_code = str(fault.get("original_code", "") or "")
        injected_code = str(fault.get("injected_code", "") or "")
        fault_label = f"{idx}"

        if not injected_at or not original_code:
            logger.warning("  [fault-inject %s] invalid fault spec: missing injected_at/original_code", fault_label)
            continue

        parts = injected_at.split(":")
        filename = parts[0]
        try:
            line_num = int(parts[1].lstrip("~")) if len(parts) > 1 else None
        except (ValueError, IndexError):
            line_num = None

        target = Path(repo_ws) / filename
        if not target.exists():
            logger.warning("  [fault-inject %s] file not found: %s", fault_label, filename)
            continue

        content = target.read_text(encoding="utf-8")
        if original_code not in content:
            logger.warning(
                "  [fault-inject %s] %r not found in %s",
                fault_label,
                original_code[:80],
                filename,
            )
            continue

        occurrences: List[Tuple[int, int]] = []
        search_from = 0
        while True:
            found = content.find(original_code, search_from)
            if found < 0:
                break
            line_number = content.count("\n", 0, found) + 1
            occurrences.append((found, line_number))
            search_from = found + 1

        if line_num is not None and occurrences:
            start = min(occurrences, key=lambda pair: abs(pair[1] - line_num))[0]
        else:
            start = occurrences[0][0] if occurrences else content.find(original_code)

        end = start + len(original_code)
        target.write_text(content[:start] + injected_code + content[end:], encoding="utf-8")


def _repo_resolution_candidates(case: Dict) -> List[str]:
    candidates: List[str] = []
    snap = runtime_repo_snapshot(case)
    root = snap.get("root_dir")
    if isinstance(root, str) and root.strip():
        candidates.append(root.strip())
    # stable dedupe while preserving order
    return list(dict.fromkeys(candidates))


def _find_repo(case: Dict) -> Optional[str]:
    for cand in _repo_resolution_candidates(case):
        path = Path(cand)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        if path.exists():
            return str(path.resolve())
    return None


def cleanup_workspace_path(ws: str, keep: bool = False) -> None:
    if keep:
        return
    ws_path = Path(ws)
    root = ws_path.parent if ws_path.name == "repo" else ws_path
    try:
        if root.exists() and WS_BASE in root.parents:
            shutil.rmtree(root)
    except Exception:
        pass


# ===========================================================================
# Stage 1 – patch apply
# ===========================================================================

def check_patch_apply(patch: str, ws: str) -> Dict:
    if not patch.strip():
        return {"passed": False, "score": 0.0, "reason": "empty patch"}
    pf = Path(ws).parent / "pred.patch"
    patch_text = patch if patch.endswith("\n") else patch + "\n"
    pf.write_text(patch_text, encoding="utf-8")
    dry = subprocess.run(["patch", "--dry-run", "-p1", "-i", str(pf)],
                         cwd=ws, capture_output=True, text=True,
                         encoding="utf-8", errors="replace")
    if dry.returncode != 0:
        return {"passed": False, "score": 0.0,
                "reason": f"dry-run failed: {dry.stderr[:200]}"}
    subprocess.run(["patch", "-p1", "-i", str(pf)], cwd=ws,
                   capture_output=True, text=True,
                   encoding="utf-8", errors="replace")
    return {"passed": True, "score": 1.0, "reason": "applied cleanly"}


# ===========================================================================
# Stage 2 – checkers
# ===========================================================================

def _read(ws: str, relpath: str) -> str:
    fp = Path(ws) / relpath
    return fp.read_text(encoding="utf-8", errors="replace") if fp.exists() else ""


def _all_tex_content(ws: str, case: Dict) -> str:
    files = case.get("target_files", []) + case.get("allowed_files", [])
    return "\n".join(_read(ws, f) for f in set(files))


def _normalize_overescaped_tex_macros(text: str) -> str:
    """
    Normalize over-escaped TeX control-sequence prefixes (e.g. '\\\\mech' in
    JSON-embedded diffs) to match on-disk source lines that contain '\\mech'.
    """
    if not text:
        return text
    return re.sub(r"\\\\(?=[A-Za-z@])", r"\\", text)


def _normalize_claim_text_for_match(text: str) -> str:
    if not text:
        return ""
    text = _normalize_overescaped_tex_macros(text)
    text = re.sub(r"\\emph\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _claim_semantic_equivalent_present(content: str, target_line: str) -> bool:
    """
    Allow rhetorical-equivalent wording for novelty softening checks.
    Example: "one of the \\emph{first} mechanisms" ~= "one of the first mechanisms".
    """
    content_norm = _normalize_claim_text_for_match(content)
    target_norm = _normalize_claim_text_for_match(target_line)
    if not content_norm or not target_norm:
        return False

    target_lower = target_norm.lower()
    if "one of the" not in target_lower:
        return False

    noun = None
    if "tool" in target_lower:
        noun = "tool"
    elif "mechanism" in target_lower:
        noun = "mechanism"

    if noun == "tool":
        noun_pat = r"tools?"
    elif noun == "mechanism":
        noun_pat = r"mechanisms?"
    else:
        noun_pat = r"(?:tools?|mechanisms?)"

    if "\\mech" in target_norm and "\\mech" not in content_norm:
        return False

    pattern = re.compile(rf"one of the\s+first\s+{noun_pat}", re.IGNORECASE)
    return bool(pattern.search(content_norm))

_ANCHOR_WINDOW_LINES = 30


def _resolve_build_entry(case: Dict) -> str:
    """
    Resolve the case-specific LaTeX build entrypoint.

    Prefer repo_snapshot-provided values (what the runner uses), then fall back
    to any top-level fields, then "main.tex" as a final default.
    """
    snap = runtime_repo_snapshot(case)
    for key in ("main_tex", "build_entry"):
        v = snap.get(key)
        if isinstance(v, str) and v.strip():
            return v.strip()
    for key in ("build_entry", "main_tex"):
        v = case.get(key)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return "main.tex"


def _line_indices_containing(content: str, needle: str) -> List[int]:
    if not needle:
        return []
    return [i for i, line in enumerate(content.splitlines()) if needle in line]


def _occurrence_line_spans(content: str, needle: str) -> List[Tuple[int, int]]:
    """
    Return (start_line, end_line) (inclusive) for each literal occurrence of needle.
    Supports multi-line needles by mapping match offsets back to line numbers.
    """
    if not needle:
        return []
    # Precompute line start offsets for fast offset->line mapping.
    line_starts = [0]
    for m in re.finditer(r"\n", content):
        line_starts.append(m.end())

    def offset_to_line(offset: int) -> int:
        # Rightmost line_start <= offset
        lo, hi = 0, len(line_starts) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if line_starts[mid] <= offset:
                lo = mid + 1
            else:
                hi = mid - 1
        return max(0, hi)

    spans: List[Tuple[int, int]] = []
    start = 0
    while True:
        idx = content.find(needle, start)
        if idx == -1:
            break
        end_idx = idx + len(needle)
        start_line = offset_to_line(idx)
        # end_idx-1 to make inclusive end line even if needle ends at newline boundary
        end_line = offset_to_line(max(idx, end_idx - 1))
        spans.append((start_line, end_line))
        start = idx + 1
    return spans


def _has_occurrence_near_anchor(
    *,
    content: str,
    target_text: str,
    anchor_lines: List[int],
    window_lines: int = _ANCHOR_WINDOW_LINES,
) -> bool:
    if not target_text:
        return False
    if not anchor_lines:
        return False
    spans = _occurrence_line_spans(content, target_text)
    if not spans:
        return False
    for a in anchor_lines:
        for s, e in spans:
            # distance from anchor line to span [s,e]
            if a < s:
                dist = s - a
            elif a > e:
                dist = a - e
            else:
                dist = 0
            if dist <= window_lines:
                return True
    return False


def _normalize_latex_semantic(text: str) -> str:
    """Normalize a LaTeX snippet for semantic matching under non-strict contracts."""
    if text is None:
        return ""
    s = str(text)
    s = s.replace(r"\^{o}", "ô").replace(r"^{o}", "ô")
    s = s.replace("It\\^o", "Itô").replace("It\\^{o}", "Itô")
    s = s.replace("It\\hat{o}", "Itô")
    s = s.replace("$", "")
    s = s.replace("{", "").replace("}", "")
    s = s.replace("\\", "")
    s = re.sub(r"[\s\u00A0]+", " ", s).strip().lower()
    return s


def _normalize_anchor_for_semantic_match(text: str) -> str:
    """
    Anchor-oriented normalization.

    Compared with generic semantic normalization, this additionally collapses
    numeric literals so anchors remain matchable after numeric synchronization
    rewrites (e.g., R10.4.1 -> R10.4.2).
    """
    norm = _normalize_latex_semantic(text)
    if not norm:
        return ""
    norm = re.sub(r"\d+(?:\.\d+)*", "<num>", norm)
    norm = re.sub(r"\s+", " ", norm).strip()
    return norm


def _line_indices_semantically_matching_anchor(
    content: str,
    anchor: str,
    *,
    new_text_candidates: Optional[List[str]] = None,
    min_token_overlap: float = 0.75,
) -> List[int]:
    """
    Find likely anchor lines even when literal anchor text was rewritten.

    Use both substring and high-overlap token matching on numeric-normalized
    text to avoid false "anchor missing" fallbacks after local numeric edits.
    """
    if not anchor:
        return []
    lines = content.splitlines()
    if not lines:
        return []

    candidate_anchor_norms = _semantic_anchor_rewrite_variants(anchor, new_text_candidates or [])
    if candidate_anchor_norms:
        out: List[int] = []
        for idx, line in enumerate(lines):
            line_norm = _normalize_latex_semantic(line)
            if not line_norm:
                continue
            if any(candidate_norm in line_norm for candidate_norm in candidate_anchor_norms):
                out.append(idx)
        if out:
            return out

    anchor_norm = _normalize_anchor_for_semantic_match(anchor)
    if not anchor_norm:
        return []
    anchor_tokens = [tok for tok in anchor_norm.split(" ") if tok]
    anchor_token_set = set(anchor_tokens)
    if not anchor_token_set:
        return []

    out: List[int] = []
    for idx, line in enumerate(lines):
        line_norm = _normalize_anchor_for_semantic_match(line)
        if not line_norm:
            continue
        if anchor_norm in line_norm:
            out.append(idx)
            continue
        line_tokens = set(tok for tok in line_norm.split(" ") if tok)
        if len(anchor_token_set) < 6:
            continue
        overlap = len(anchor_token_set & line_tokens) / max(len(anchor_token_set), 1)
        if overlap >= min_token_overlap:
            out.append(idx)
    return out


def _semantic_anchor_rewrite_variants(anchor: str, new_text_candidates: List[str]) -> List[str]:
    """
    Build narrow semantic anchor variants for short numeric anchors after rewrite.

    Numeric-normalized matching intentionally lets long anchors survive local
    value edits, but it is too broad for anchors like ``$\\sim19.87$~mag``:
    after normalization, unrelated ``\\sim20.3`` and ``\\sim0.02`` lines look
    identical. For those short anchors, replace the old numeric token with the
    candidate's numeric token and require that concrete rewritten pattern.
    """
    anchor_norm = _normalize_latex_semantic(anchor)
    if not anchor_norm:
        return []
    anchor_nums = re.findall(r"\d+(?:\.\d+)*", anchor_norm)
    if len(anchor_nums) != 1:
        return []
    anchor_tokens = [tok for tok in anchor_norm.split(" ") if tok]
    if len(anchor_tokens) > 4:
        return []

    variants: List[str] = []
    old_num = anchor_nums[0]
    for candidate in new_text_candidates:
        candidate_norm = _normalize_latex_semantic(candidate)
        candidate_nums = re.findall(r"\d+(?:\.\d+)*", candidate_norm)
        if len(candidate_nums) != 1:
            continue
        new_num = candidate_nums[0]
        if new_num == old_num:
            continue
        variant = re.sub(rf"(?<![0-9.]){re.escape(old_num)}(?![0-9.])", new_num, anchor_norm, count=1)
        if variant and variant != anchor_norm and variant not in variants:
            variants.append(variant)
    return variants


def _contract_has_explicit_target_pin(text: str) -> bool:
    """Heuristic: strict literal matching requires explicit target/field pinning in contract text."""
    if not text:
        return False
    lowered = text.lower()
    if re.search(r"\b(field|fields|slot|slots|anchor|anchors|key|keys|carrier|carriers)\b", lowered):
        return True
    if re.search(r"`[^`]{2,120}`", text):
        return True
    if re.search(r"\b[A-Za-z0-9_./-]+\.tex\b", text):
        return True
    return False


def _case_requests_strict_data_target_match(case: Dict) -> bool:
    """Return True when public wording explicitly pins literal token forms/fields."""
    target_mode = str(case.get("target_match_mode", "") or "").strip().lower()
    if target_mode in {"strict", "strict_literal", "exact_literal"}:
        return True
    if target_mode in {"semantic", "semantic_default", "flexible"}:
        return False

    public = runtime_public_instruction(case)
    text = str(public).lower()
    strict_intent_markers = [
        "exact",
        "exactly",
        "literal token",
        "literal form",
        "preserve the literal token forms",
        "preserve literal token forms",
        "must use",
        "must keep",
        "do not rewrite them as",
    ]
    if not any(marker in text for marker in strict_intent_markers):
        return False
    return _contract_has_explicit_target_pin(str(public))


def _candidate_found_semantically(content: str, candidate: str) -> bool:
    if not candidate:
        return False
    if candidate in content:
        return True
    norm_candidate = _normalize_latex_semantic(candidate)
    if not norm_candidate:
        return False
    norm_content = _normalize_latex_semantic(content)
    return norm_candidate in norm_content


def _candidate_found_semantically_near_anchor(
    *,
    content: str,
    candidate: str,
    anchor_lines: List[int],
    window_lines: int = _ANCHOR_WINDOW_LINES,
) -> bool:
    if not candidate:
        return False
    if _has_occurrence_near_anchor(
        content=content,
        target_text=candidate,
        anchor_lines=anchor_lines,
        window_lines=window_lines,
    ):
        return True
    lines = content.splitlines()
    norm_candidate = _normalize_latex_semantic(candidate)
    if not norm_candidate or not lines:
        return False
    for a in anchor_lines:
        lo = max(0, a - window_lines)
        hi = min(len(lines), a + window_lines + 1)
        window = "\n".join(lines[lo:hi])
        if norm_candidate in _normalize_latex_semantic(window):
            return True
    return False


def _forward_window_from_anchor_lines(
    lines: List[str],
    anchor_lines: List[int],
    *,
    stop_lines: Optional[List[int]] = None,
    window_lines: int = _ANCHOR_WINDOW_LINES,
) -> str:
    if not lines or not anchor_lines:
        return ""
    ordered_stop_lines = sorted(
        {
            int(stop_line)
            for stop_line in (stop_lines or [])
            if 0 <= int(stop_line) < len(lines)
        }
    )
    chunks: List[str] = []
    seen_ranges = set()
    for anchor_line in anchor_lines:
        lo = max(0, anchor_line)
        hi = min(len(lines), anchor_line + window_lines + 1)
        for stop_line in ordered_stop_lines:
            if lo <= stop_line < hi:
                hi = stop_line + 1
                break
        if (lo, hi) in seen_ranges:
            continue
        seen_ranges.add((lo, hi))
        chunks.append("\n".join(lines[lo:hi]))
    return "\n".join(chunks)


def _candidate_line_indices(
    lines: List[str],
    candidates: List[str],
    *,
    strict_match: bool,
) -> List[int]:
    out: List[int] = []
    for idx, line in enumerate(lines):
        for candidate in candidates:
            if not candidate:
                continue
            if strict_match:
                found = candidate in line
            else:
                found = _candidate_found_semantically(line, candidate)
            if found:
                out.append(idx)
                break
    return out


def _run_latex(ws: str, main_tex: str = "main.tex", timeout: int = 60) -> Dict:
    if not shutil.which("pdflatex"):
        return {"passed": None, "score": None, "log": "",
                "reason": "pdflatex not available"}
    # Resolve relative to repo root and run from the main file's directory so
    # relative \\input paths work the same way they do when building the project.
    main_tex = (main_tex or "main.tex").strip()
    main_path = Path(ws) / main_tex
    if not main_path.exists():
        return {"passed": False, "score": 0.0, "log": "",
                "reason": f"build entry not found: {main_tex}"}
    cwd = str(main_path.parent)
    tex_arg = main_path.name
    r = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_arg],
        cwd=cwd, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout)
    log = r.stdout + r.stderr
    return {"passed": r.returncode == 0,
            "score": 1.0 if r.returncode == 0 else 0.0,
            "log": log[:3000],
            "reason": "ok" if r.returncode == 0 else "compile failed"}


# ── label/ref sync ────────────────────────────────────────────────────────

def check_label_ref_sync(case: Dict, ws: str, build_log: str) -> Dict:
    undef = re.findall(r"(?:Reference|Label) `([^']+)' .* undefined", build_log)
    if undef:
        return {"passed": False, "score": 0.0,
                "reason": f"undefined refs/labels: {undef[:3]}"}
    # Check orphaned labels by scanning all tex for labels and refs
    all_labels = set()
    all_refs = set()
    for fname in case.get("target_files", []) + case.get("allowed_files", []):
        content = _read(ws, fname)
        all_labels.update(re.findall(r'\\label\{([^}]+)\}', content))
        all_refs.update(re.findall(r'\\(?:ref|eqref|cref|autoref)\{([^}]+)\}', content))
    orphaned = all_labels - all_refs
    if orphaned and case.get("task_subtype") == "dangling_label_cleanup":
        return {"passed": False, "score": 0.0,
                "reason": f"orphaned labels remain: {list(orphaned)[:5]}"}
    return {"passed": True, "score": 1.0, "reason": "label/ref sync ok"}


def check_broken_ref_repaired(case: Dict, ws: str) -> Dict:
    """For broken_ref_repair: check the specific label was added."""
    instr = runtime_public_instruction(case)
    label_match = re.search(r'\\label\{([^}]+)\}', instr)
    if not label_match:
        return {"passed": None, "score": None, "reason": "no target label in instruction"}
    key = label_match.group(1)
    all_content = _all_tex_content(ws, case)
    if f"\\label{{{key}}}" in all_content:
        return {"passed": True, "score": 1.0, "reason": f"\\label{{{key}}} found"}
    return {"passed": False, "score": 0.0,
            "reason": f"\\label{{{key}}} not found in workspace"}


# ── bib sync ──────────────────────────────────────────────────────────────

def check_bib_sync(case: Dict, ws: str, build_log: str) -> Dict:
    undef_cites = re.findall(r"Citation `([^']+)' .* undefined", build_log)
    bib_content = _read(ws, "references.bib")
    subtype = _shared_get_primary_subtype(case)
    if subtype == "missing_bib_entry":
        instr = runtime_public_instruction(case)
        key_match = re.search(r'\\cite\{([^}]+)\}', instr)
        key = key_match.group(1) if key_match else ""
        if key and f"{{{key}" not in bib_content and f"{{{key}," not in bib_content:
            return {"passed": False, "score": 0.0,
                    "reason": f"bib entry '{key}' not added to references.bib"}
    if undef_cites:
        return {"passed": False, "score": max(0.0, 1.0 - 0.2*len(undef_cites)),
                "reason": f"undefined cites: {undef_cites[:3]}"}
    return {"passed": True, "score": 1.0, "reason": "bib sync ok"}


# ── counter sync ──────────────────────────────────────────────────────────

def check_counter_reset_removed(case: Dict, ws: str) -> Dict:
    subtype = case.get("task_subtype", "")
    patterns = {
        "figure_counter_reset": r"\\setcounter\{figure\}\{0\}",
        "footnote_numbering_sync": r"\\setcounter\{footnote\}\{0\}",
    }
    pat = patterns.get(subtype)
    if not pat:
        return {"passed": None, "score": None, "reason": f"no counter check for {subtype}"}
    issues = []
    for fname in case.get("target_files", []):
        content = _read(ws, fname)
        if re.search(pat, content):
            issues.append(f"{fname}: counter reset still present")
    if issues:
        return {"passed": False, "score": 0.0, "reason": "; ".join(issues)}
    return {"passed": True, "score": 1.0, "reason": "counter reset removed"}


# ── macro sync ────────────────────────────────────────────────────────────

def check_macro_sync(case: Dict, ws: str, build_log: str) -> Dict:
    subtype = case.get("task_subtype", "")
    main_content = _read(ws, "main.tex")
    if subtype == "undefined_macro_repair":
        # Check that the newly required macro is now defined
        instr = runtime_public_instruction(case)
        nc_match = re.search(r'\\newcommand\{(\\[^}]+)\}', instr)
        if nc_match:
            macro = nc_match.group(1)
            if f"\\newcommand{{{macro}}}" not in main_content:
                return {"passed": False, "score": 0.0,
                        "reason": f"{macro} not defined in main.tex preamble"}
    if subtype == "duplicate_macro_cleanup":
        # Count \\newcommand{\norm occurrences
        defs = re.findall(r'\\newcommand\{\\norm\}', main_content)
        if len(defs) > 1:
            return {"passed": False, "score": 0.0,
                    "reason": f"duplicate \\newcommand{{\\norm}} still present ({len(defs)}x)"}
    undef_cs = [l for l in build_log.splitlines() if "Undefined control sequence" in l]
    if undef_cs:
        return {"passed": False, "score": 0.5,
                "reason": f"undefined cs in log: {undef_cs[:2]}"}
    return {"passed": True, "score": 1.0, "reason": "macro sync ok"}


# ── package order ─────────────────────────────────────────────────────────

def check_package_load_order(case: Dict, ws: str) -> Dict:
    content = _read(ws, "main.tex")
    # Find positions of hyperref and cleveref
    lines = content.splitlines()
    hyperref_line = None; cleveref_line = None
    for i, l in enumerate(lines):
        if "\\usepackage" in l and "hyperref" in l and hyperref_line is None:
            hyperref_line = i
        if "\\usepackage" in l and "cleveref" in l and cleveref_line is None:
            cleveref_line = i
    if hyperref_line is None or cleveref_line is None:
        return {"passed": None, "score": None,
                "reason": "hyperref or cleveref not found in main.tex"}
    if hyperref_line < cleveref_line:
        return {"passed": True, "score": 1.0, "reason": "hyperref before cleveref"}
    return {"passed": False, "score": 0.0,
            "reason": f"hyperref (line {hyperref_line}) after cleveref (line {cleveref_line})"}


# ── terminology ───────────────────────────────────────────────────────────

def _extract_bad_terms_from_instruction(instr: str) -> list[str]:
    """Extract terminology variants that should be eliminated (bad terms)."""
    bad_terms = []
    # Strategy 1: explicitly marked incorrect forms  (e.g. "unhyphenated form 'token forcing'")
    for m in re.finditer(
        r"(?:unhyphenated|underscored|incorrect|wrong|old|deprecated|"
        r"non-standard|unwanted|bad)\s+(?:form|spelling|term|version|variant)\s+"
        r"['\"]([^'\"]+)['\"]",
        instr,
        re.IGNORECASE,
    ):
        bad_terms.append(m.group(1))
    # Strategy 2: prose/text/label/occurrence "uses 'X'"
    for m in re.finditer(
        r"(?:prose|text|label|occurrences?)\s+uses?\s+['\"]([^'\"]+)['\"]",
        instr,
        re.IGNORECASE,
    ):
        bad_terms.append(m.group(1))
    # Strategy 3: "uses 'X' (without ...)" or "uses the form 'X' (no ...)"
    for m in re.finditer(
        r"uses\s+(?:the\s+)?(?:form\s+)?['\"]([^'\"]+)['\"]\s*\([^)]*(?:without|no|missing|lack)",
        instr,
        re.IGNORECASE,
    ):
        bad_terms.append(m.group(1))
    # Strategy 4: "deviate from ...: ... uses 'X'"
    m = re.search(
        r"deviate\s+from\s+[^.]+:\s+[^'\"]*uses\s+['\"]([^'\"]+)['\"]",
        instr,
        re.IGNORECASE,
    )
    if m:
        bad_terms.append(m.group(1))
    # Deduplicate while preserving order
    seen = set()
    result = []
    for t in bad_terms:
        if t not in seen:
            seen.add(t)
            result.append(t)
    return result


def _extract_old_new_pair(instr: str) -> tuple[str, str]:
    text = str(instr or "")
    patterns = (
        re.compile(r"change\s+`([^`]+)`\s+to\s+`([^`]+)`", re.IGNORECASE),
        re.compile(r"from\s+`([^`]+)`\s+to\s+`([^`]+)`", re.IGNORECASE),
        re.compile(r"replace\s+`([^`]+)`\s+with\s+`([^`]+)`", re.IGNORECASE),
        re.compile(r"change\s+'([^']+)'\s+to\s+'([^']+)'", re.IGNORECASE),
        re.compile(r"from\s+'([^']+)'\s+to\s+'([^']+)'", re.IGNORECASE),
        re.compile(r"replace\s+'([^']+)'\s+with\s+'([^']+)'", re.IGNORECASE),
        re.compile(r"change\s+`([^`]+)`\s+to\s+([^.;]+)", re.IGNORECASE),
        re.compile(r"from\s+`([^`]+)`\s+to\s+([^.;]+)", re.IGNORECASE),
        re.compile(r"change\s+'([^']+)'\s+to\s+([^.;]+)", re.IGNORECASE),
        re.compile(r"from\s+'([^']+)'\s+to\s+([^.;]+)", re.IGNORECASE),
        re.compile(r"replace\s+(?:the\s+)?(?:clause|literal|phrase|term|text)\s+`([^`]+)`\s+with\s+wording\s+that\s+reports\s+([^.;]+)", re.IGNORECASE),
        re.compile(r"replace\s+(?:the\s+)?(?:clause|literal|phrase|term|text)\s+'([^']+)'\s+with\s+wording\s+that\s+reports\s+([^.;]+)", re.IGNORECASE),
        re.compile(r"将\s*`([^`]+)`\s*(?:更新为|替换为|迁移为|改为|→|->|=>)\s*`([^`]+)`"),
    )
    for pattern in patterns:
        m = pattern.search(text)
        if m:
            old_text = _clean_required_to_fix_fragment(str(m.group(1) or ""))
            new_text = _clean_required_to_fix_fragment(str(m.group(2) or ""), strip_terminal_period=True)
            if old_text and new_text:
                return old_text, new_text
    return "", ""


def _extract_removal_only_pair(instr: str) -> tuple[str, str]:
    text = str(instr or "")
    patterns = (
        re.compile(
            r"replace\s+(?:the\s+)?(?:derived\s+)?(?:clause|literal|phrase|term|text)\s+`([^`]+)`\s+with\s+(?:weaker|stronger|neutral|updated|consistent|wording\s+consistent)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"replace\s+(?:the\s+)?(?:derived\s+)?(?:clause|literal|phrase|term|text)\s+'([^']+)'\s+with\s+(?:weaker|stronger|neutral|updated|consistent|wording\s+consistent)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"replace\s+`([^`]+)`\s+with\s+(?:weaker|stronger|neutral|updated|consistent|wording\s+consistent)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"replace\s+'([^']+)'\s+with\s+(?:weaker|stronger|neutral|updated|consistent|wording\s+consistent)\b",
            re.IGNORECASE,
        ),
    )
    for pattern in patterns:
        m = pattern.search(text)
        if m:
            old_text = _clean_required_to_fix_fragment(str(m.group(1) or ""))
            if old_text:
                return old_text, ""
    return "", ""


def _clean_required_to_fix_fragment(fragment: str, *, strip_terminal_period: bool = False) -> str:
    text = str(fragment or "").strip()
    text = text.strip("`'\"")
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+(?:in|within|near|for)\s+(?:the\s+)?(?:transfer|caption|paragraph|section|sentence).*$", "", text, flags=re.IGNORECASE)
    text = text.rstrip(" ")
    if strip_terminal_period:
        text = text.rstrip(".")
    return text


def check_terminology_consistency(case: Dict, ws: str) -> Dict:
    # Priority 1: explicit bad_terms in case
    bad_terms = case.get("bad_terms", [])
    # Priority 2: extract from instruction
    if not bad_terms:
        instr = runtime_public_instruction(case)
        bad_terms = _extract_bad_terms_from_instruction(instr)
    # Priority 3: heuristic from required_to_fix (extract quoted terms before "must be changed to")
    if not bad_terms:
        for req in case.get("required_to_fix", []):
            m = re.search(r"['\"]([^'\"]+)['\"].*\bmust\s+be\s+changed\s+to\b", req, re.IGNORECASE)
            if m:
                bad_terms.append(m.group(1))
    if not bad_terms:
        return {
            "passed": False,
            "score": 0.0,
            "reason": "Cannot determine bad terminology from case; no bad_terms field and instruction extraction failed",
        }
    issues = []
    for fname in case.get("target_files", []):
        content = _read(ws, fname)
        for bad_term in bad_terms:
            if bad_term in content:
                count = content.count(bad_term)
                issues.append(f"{fname}: '{bad_term}' still appears ({count}x)")
    if issues:
        return {"passed": False, "score": 0.0, "reason": "; ".join(issues)}
    return {
        "passed": True,
        "score": 1.0,
        "reason": f"no occurrences of {bad_terms} in target files",
    }


def _normalize_data_sync_target(raw: Dict) -> Dict:
    new_text = str(raw.get("new_text", "") or "")
    new_text_any_of = []
    if isinstance(raw.get("new_text_any_of"), list):
        for item in raw.get("new_text_any_of", []):
            if isinstance(item, str):
                normalized = item.strip()
                if normalized:
                    new_text_any_of.append(normalized)
    if new_text and new_text not in new_text_any_of:
        new_text_any_of.insert(0, new_text)
    return {
        "file": str(raw.get("file", "") or ""),
        "old_text": str(raw.get("old_text", "") or ""),
        "new_text": new_text,
        "new_text_any_of": new_text_any_of,
        "anchor": str(raw.get("anchor", "") or ""),
        "kind": str(raw.get("kind", "") or "").strip(),
        "source_target": bool(raw.get("source_target", False)),
        "allow_anchor_missing_if_rewritten": bool(
            raw.get("allow_anchor_missing_if_rewritten")
            or raw.get("allow_anchor_missing")
        ),
    }


def _normalize_data_preserve_target(raw: Dict) -> Dict:
    text = str(raw.get("text", "") or "")
    text_any_of = []
    if isinstance(raw.get("text_any_of"), list):
        for item in raw.get("text_any_of", []):
            if isinstance(item, str):
                normalized = item.strip()
                if normalized:
                    text_any_of.append(normalized)
    if text and text not in text_any_of:
        text_any_of.insert(0, text)
    return {
        "file": str(raw.get("file", "") or ""),
        "text": text,
        "text_any_of": text_any_of,
        "anchor": str(raw.get("anchor", "") or ""),
        "allow_anchor_missing_if_rewritten": bool(
            raw.get("allow_anchor_missing_if_rewritten")
            or raw.get("allow_anchor_missing")
        ),
    }


def _derive_data_sync_targets_from_required_to_fix(case: Dict) -> List[Dict]:
    derived_targets: List[Dict] = []
    for req in case.get("required_to_fix", []):
        req_text = str(req or "")
        file_matches = re.findall(r"\b([A-Za-z0-9_./-]+\.tex)\b", req_text)
        files = [f.strip() for f in file_matches if isinstance(f, str) and f.strip()]
        if not files:
            file_match = re.search(r"\b(?:in|for)\s+([A-Za-z0-9_./-]+\.tex)\b", req_text, re.IGNORECASE)
            if file_match:
                files = [file_match.group(1)]
        current_match = re.search(r"\(currently\s+([^)]+)\)", req_text, re.IGNORECASE)
        must_show_match = re.search(r"must\s+show\s+(.+)$", req_text, re.IGNORECASE)
        if files and current_match and must_show_match:
            new_text = must_show_match.group(1).strip().rstrip(".").strip("'\"")
            old_text = current_match.group(1).strip().strip("'\"")
            for file_path in files:
                derived_targets.append(
                    {
                        "file": file_path,
                        "old_text": old_text,
                        "new_text": new_text,
                        "new_text_any_of": [new_text] if new_text else [],
                        "anchor": "",
                        "allow_anchor_missing_if_rewritten": False,
                        "derived_from_required_to_fix": True,
                        "removal_only": not bool(new_text),
                    }
                )
            continue

        # Fallback: parse literal "change/replace/from ... to ..." edits.
        old_text, new_text = _extract_old_new_pair(req_text)
        if not old_text:
            old_text, new_text = _extract_removal_only_pair(req_text)
        if files and old_text:
            for file_path in files:
                derived_targets.append(
                    {
                        "file": file_path,
                        "old_text": old_text,
                        "new_text": new_text,
                        "new_text_any_of": [new_text] if new_text else [],
                        "anchor": "",
                        "allow_anchor_missing_if_rewritten": False,
                        "derived_from_required_to_fix": True,
                        "removal_only": not bool(new_text),
                    }
                )
    return derived_targets


def _derive_data_sync_targets_from_reference_diff(case: Dict) -> List[Dict]:
    """
    Fallback: derive structured sync targets from reference_diff hunks.

    Some in-use migrated GCS cases keep concise required_to_fix bullets
    ("Satisfy all listed N data_sync_targets...") without explicit
    data_sync_targets fields. For those cases, reference_diff is still present
    and can provide file-scoped old/new sync evidence.
    """
    reference_diff = str(case.get("reference_diff", "") or "").strip()
    if not reference_diff:
        return []

    blocks = _parse_reference_diff_blocks(reference_diff)
    scope_files = _case_sync_scope_files(case)
    derived_targets: List[Dict] = []
    for block in blocks:
        file_path = str(block.get("file", "") or "").strip()
        if not file_path:
            continue
        if scope_files and file_path not in scope_files:
            continue
        removed = [str(line or "").rstrip("\n") for line in block.get("removed", [])]
        added = [str(line or "").rstrip("\n") for line in block.get("added", [])]
        max_len = max(len(removed), len(added))
        for i in range(max_len):
            old_text = removed[i] if i < len(removed) else ""
            new_text = added[i] if i < len(added) else ""
            if not old_text and not new_text:
                continue
            if old_text.strip() == new_text.strip():
                continue
            if not new_text.strip():
                continue
            line_targets = _derive_reference_diff_line_targets(file_path, old_text, new_text)
            if line_targets:
                derived_targets.extend(line_targets)
                continue
            derived_targets.append(_make_reference_diff_target(file_path, old_text, new_text))
    return derived_targets


def _case_sync_scope_files(case: Dict) -> set[str]:
    files: set[str] = set()
    for key in ("target_files", "allowed_files"):
        raw = case.get(key)
        if isinstance(raw, list):
            files.update(str(item).strip() for item in raw if str(item or "").strip())
    scope = case.get("scope")
    if isinstance(scope, dict):
        for key in ("target_files", "allowed_files"):
            raw = scope.get(key)
            if isinstance(raw, list):
                files.update(str(item).strip() for item in raw if str(item or "").strip())
    return files


_REFERENCE_NUMERIC_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])\d+(?:\.\d+)?(?:\s*(?:\\%|%))?(?![A-Za-z0-9])"
)


def _make_reference_diff_target(
    file_path: str,
    old_text: str,
    new_text: str,
    *,
    fragment: bool = False,
) -> Dict:
    new_text_any_of = _reference_diff_new_text_variants(new_text)
    return {
        "file": file_path,
        "old_text": old_text,
        "new_text": new_text,
        "new_text_any_of": new_text_any_of,
        "anchor": "",
        "allow_anchor_missing_if_rewritten": False,
        "derived_from_reference_diff": True,
        "derived_from_reference_diff_fragment": fragment,
    }


def _reference_diff_new_text_variants(new_text: str) -> List[str]:
    variants = [new_text]
    relaxed = re.sub(r"\bup to\s+", "", new_text, flags=re.IGNORECASE)
    if relaxed and relaxed not in variants:
        variants.append(relaxed)
    return variants


def _numeric_token_key(token: str) -> str:
    return re.sub(r"[^0-9.]", "", token or "")


def _find_reference_numeric_tokens(text: str) -> List[Tuple[str, re.Match]]:
    return [(_numeric_token_key(m.group(0)), m) for m in _REFERENCE_NUMERIC_TOKEN_RE.finditer(text)]


def _derive_reference_diff_line_targets(file_path: str, old_text: str, new_text: str) -> List[Dict]:
    numeric_fragments = _derive_reference_numeric_fragment_pairs(old_text, new_text)
    fragments: List[Tuple[str, str]] = list(numeric_fragments)
    fragments.extend(_derive_reference_parenthetical_fragment_pairs(old_text, new_text))
    fragments.extend(_derive_reference_clause_fragment_pairs(old_text, new_text, allow_whole_fallback=not numeric_fragments))

    out: List[Dict] = []
    seen = set()
    for old_fragment, new_fragment in fragments:
        old_fragment = old_fragment.strip()
        new_fragment = new_fragment.strip()
        if not old_fragment or not new_fragment:
            continue
        if old_fragment == new_fragment:
            continue
        key = (old_fragment, new_fragment)
        if key in seen:
            continue
        seen.add(key)
        out.append(
            _make_reference_diff_target(
                file_path,
                old_fragment,
                new_fragment,
                fragment=True,
            )
        )
    return out


def _derive_reference_numeric_fragment_pairs(old_text: str, new_text: str) -> List[Tuple[str, str]]:
    old_nums = _find_reference_numeric_tokens(old_text)
    new_nums = _find_reference_numeric_tokens(new_text)
    if not old_nums or not new_nums:
        return []

    pairs: List[Tuple[str, str]] = []
    old_keys = [key for key, _ in old_nums]
    new_keys = [key for key, _ in new_nums]
    matcher = SequenceMatcher(None, old_keys, new_keys, autojunk=False)
    for tag, old_lo, old_hi, new_lo, new_hi in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag != "replace":
            continue
        if (old_hi - old_lo) != (new_hi - new_lo):
            continue
        for old_idx, new_idx in zip(range(old_lo, old_hi), range(new_lo, new_hi)):
            old_key, old_match = old_nums[old_idx]
            new_key, new_match = new_nums[new_idx]
            if old_key == new_key:
                continue
            old_fragment = _expand_reference_numeric_fragment(
                old_text,
                old_match.start(),
                old_match.end(),
                old_nums,
                old_idx,
            )
            new_fragment = _expand_reference_numeric_fragment(
                new_text,
                new_match.start(),
                new_match.end(),
                new_nums,
                new_idx,
            )
            pairs.append((old_fragment, new_fragment))
    return pairs


def _derive_reference_parenthetical_fragment_pairs(old_text: str, new_text: str) -> List[Tuple[str, str]]:
    old_groups = list(re.finditer(r"\([^()]{3,220}\)", old_text))
    new_groups = list(re.finditer(r"\([^()]{3,220}\)", new_text))
    if not old_groups or len(old_groups) != len(new_groups):
        return []

    pairs: List[Tuple[str, str]] = []
    for old_group, new_group in zip(old_groups, new_groups):
        old_fragment = old_group.group(0)
        new_fragment = new_group.group(0)
        if old_fragment == new_fragment:
            continue
        if not _reference_fragment_has_sync_signal(old_fragment, new_fragment):
            continue
        pairs.append((old_fragment, new_fragment))
    return pairs


def _derive_reference_clause_fragment_pairs(
    old_text: str,
    new_text: str,
    *,
    allow_whole_fallback: bool = True,
) -> List[Tuple[str, str]]:
    old_units = _split_reference_clause_units(old_text)
    new_units = _split_reference_clause_units(new_text)
    if not old_units or len(old_units) != len(new_units):
        return []

    pairs: List[Tuple[str, str]] = []
    for old_unit, new_unit in zip(old_units, new_units):
        old_unit = old_unit.strip(" ,.;:")
        new_unit = new_unit.strip(" ,.;:")
        if old_unit == new_unit:
            continue
        if not old_unit or not new_unit:
            continue
        if len(old_unit) > 220 or len(new_unit) > 220:
            continue
        if _REFERENCE_NUMERIC_TOKEN_RE.search(old_unit) or _REFERENCE_NUMERIC_TOKEN_RE.search(new_unit):
            continue
        if not _reference_fragment_has_sync_signal(old_unit, new_unit):
            continue
        pairs.append((old_unit, new_unit))
    if not pairs and allow_whole_fallback:
        whole_pair = _derive_reference_whole_text_fragment_pair(old_text, new_text)
        if whole_pair is not None:
            pairs.append(whole_pair)
    return pairs


def _derive_reference_whole_text_fragment_pair(old_text: str, new_text: str) -> Optional[Tuple[str, str]]:
    old_norm = re.sub(r"\s+", " ", old_text or "").strip()
    new_norm = re.sub(r"\s+", " ", new_text or "").strip()
    if not old_norm or not new_norm or old_norm == new_norm:
        return None
    if len(old_norm) > 240 or len(new_norm) > 240:
        return None
    old_words = set(re.findall(r"[A-Za-z][A-Za-z0-9_-]*", old_norm.lower()))
    new_words = set(re.findall(r"[A-Za-z][A-Za-z0-9_-]*", new_norm.lower()))
    if len(old_words | new_words) < 3:
        return None
    overlap = len(old_words & new_words) / max(len(old_words | new_words), 1)
    if overlap < 0.5:
        return None
    return old_norm, new_norm


def _split_reference_clause_units(text: str) -> List[str]:
    normalized = re.sub(r"\s+", " ", text or "").strip()
    if not normalized:
        return []
    return [unit for unit in re.split(r"(?<=[,.;:])\s+|\s+\band\b\s+", normalized) if unit.strip()]


def _reference_fragment_has_sync_signal(old_fragment: str, new_fragment: str) -> bool:
    combined = f"{old_fragment} {new_fragment}".lower()
    if _REFERENCE_NUMERIC_TOKEN_RE.search(combined):
        return True
    signal_words = (
        "asr",
        "secalign",
        "reference",
        "defense",
        "frontier",
        "macro",
        "claim",
        "theorem",
        "lemma",
        "assumption",
        "figure",
        "table",
    )
    return any(word in combined for word in signal_words)


def _expand_reference_numeric_fragment(
    text: str,
    start: int,
    end: int,
    numeric_tokens: List[Tuple[str, re.Match]],
    token_idx: int,
) -> str:
    left = _reference_numeric_fragment_start(text, start)
    right = _reference_numeric_fragment_end(text, end, numeric_tokens, token_idx)
    return text[left:right].strip(" ,.;:")


def _reference_numeric_fragment_start(text: str, start: int) -> int:
    clause_start = 0
    for pattern in (r"(?<=[,.;:])\s+", r"\s+\band\b\s+"):
        for match in re.finditer(pattern, text[:start]):
            clause_start = max(clause_start, match.end())
    prefix = text[clause_start:start]
    if re.search(r"\\[A-Za-z]+\{[^{}]*$", prefix):
        return start
    macro_match = re.search(r"\\texttt\{[^}]+\}\s+[A-Za-z]+(?:\s+[A-Za-z]+){0,3}\s*$", prefix)
    if macro_match:
        return clause_start + macro_match.start()
    versus_match = re.search(r"\bversus\s+$", prefix, flags=re.IGNORECASE)
    if versus_match:
        return clause_start + versus_match.start()
    keyword_match = re.search(
        r"\b(?:achieving|achieves|reaching|reaches|versus|reports|reporting|from|to|against)\b[\s\S]*$",
        prefix,
        flags=re.IGNORECASE,
    )
    if keyword_match and len(prefix[keyword_match.start():]) <= 90:
        return clause_start + keyword_match.start()
    return start


def _reference_numeric_fragment_end(
    text: str,
    end: int,
    numeric_tokens: List[Tuple[str, re.Match]],
    token_idx: int,
) -> int:
    right = len(text)
    for pattern in (r"\s+\band\b\s+", r"[,.;:]"):
        match = re.search(pattern, text[end:])
        if match:
            right = min(right, end + match.start())
    if token_idx + 1 < len(numeric_tokens):
        next_start = numeric_tokens[token_idx + 1][1].start()
        if next_start > end:
            between = text[end:next_start]
            macro_after = re.search(r"\\[A-Za-z]+\{[^}]*\}", between)
            if macro_after:
                right = min(right, end + macro_after.start())
            marker = re.search(
                r"\s+\b(?:versus|vs\.?|compared\s+to|from|to|and)\b\s+",
                between,
                flags=re.IGNORECASE,
            )
            if marker:
                right = min(right, end + marker.start())
    brace_pos = text.find("}", end)
    if brace_pos != -1:
        right = min(right, brace_pos)
    paren_pos = text.find(")", end)
    if paren_pos != -1:
        right = min(right, paren_pos)
    return max(end, right)


def _contains_old_text(content: str, old_text: str, *, derived_from_required_to_fix: bool) -> bool:
    if not old_text:
        return False

    old = old_text.strip()
    if old.startswith("\\"):
        # TeX control words are prefix-delimited by non-letters. Without this,
        # migrating \foo -> \fooTerm is falsely flagged as leaving \foo behind.
        return bool(re.search(rf"{re.escape(old)}(?![A-Za-z@])", content))

    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", old):
        token_pat = re.compile(rf"(?<![0-9A-Za-z.]){re.escape(old)}(?![0-9A-Za-z.])")
        return bool(token_pat.search(content))

    if not derived_from_required_to_fix:
        return old in content

    # For required_to_fix-derived coarse targets, avoid false failures where
    # the shorthand old value is only a substring of a longer token
    # (e.g., "4.1" inside "4.1.0", "2.5" inside "2.5pt").
    if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", old):
        return old in content
    token_pat = re.compile(rf"(?<![0-9A-Za-z.]){re.escape(old)}(?![0-9A-Za-z.])")
    return bool(token_pat.search(content))


def _old_text_is_covered_by_expected_new_text(
    old_text: str,
    new_text_candidates: List[str],
) -> bool:
    """
    Return True when the old token appears only as an intentional substring
    inside one of the accepted new-text variants (e.g., near-perfect ->
    up to near-perfect), so it should not be treated as "old text still present".
    """
    old = str(old_text or "").strip()
    if not old:
        return False
    for candidate in new_text_candidates:
        new_text = str(candidate or "").strip()
        if not new_text:
            continue
        if old.lower() in new_text.lower():
            return True
    return False


def _collect_data_sync_targets(case: Dict) -> List[Dict]:
    targets = case.get("data_sync_targets")
    structured_targets: List[Dict] = []
    if isinstance(targets, list) and targets:
        structured_targets = [
            normalized
            for normalized in (_normalize_data_sync_target(raw) for raw in targets if isinstance(raw, dict))
            if normalized["file"] and normalized["new_text_any_of"]
        ]

    derived_targets = _derive_data_sync_targets_from_required_to_fix(case)
    subtype = str(_shared_get_primary_subtype(case) or "").strip().lower()
    reference_diff_target_subtypes = {
        "gcs_numeric_claim_sync",
        "gcs_terminology_macro_sync",
        "gcs_formal_statement_sync",
    }
    reference_diff_targets = (
        _derive_data_sync_targets_from_reference_diff(case)
        if subtype in reference_diff_target_subtypes
        else []
    )
    if not structured_targets:
        if reference_diff_targets:
            return _dedupe_data_sync_targets(reference_diff_targets)
        merged_targets: List[Dict] = []
        seen_targets = set()
        for row in derived_targets:
            key = (
                str(row.get("file", "")).strip(),
                str(row.get("old_text", "")).strip(),
                str(row.get("new_text", "")).strip(),
            )
            if not key[0] or key in seen_targets:
                continue
            seen_targets.add(key)
            merged_targets.append(row)
        if merged_targets:
            return merged_targets
        return []

    # Keep structured targets as primary contract, but merge a file-local
    # primary edit target inferred from required_to_fix when missing. This
    # preserves partial-credit behavior for seed-file-only edits.
    seen = {
        (
            str(row.get("file", "")).strip(),
            str(row.get("old_text", "")).strip(),
            str(row.get("new_text", "")).strip(),
        )
        for row in structured_targets
    }
    for row in derived_targets:
        key = (
            str(row.get("file", "")).strip(),
            str(row.get("old_text", "")).strip(),
            str(row.get("new_text", "")).strip(),
        )
        if key in seen:
            continue
        seen.add(key)
        structured_targets.insert(0, row)
    return structured_targets


def _dedupe_data_sync_targets(targets: List[Dict]) -> List[Dict]:
    out: List[Dict] = []
    seen = set()
    for row in targets:
        key = (
            str(row.get("file", "")).strip(),
            str(row.get("old_text", "")).strip(),
            str(row.get("new_text", "")).strip(),
        )
        if not key[0] or key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def _collect_data_preserve_targets(case: Dict) -> List[Dict]:
    targets = case.get("data_preserve_targets")
    if isinstance(targets, list) and targets:
        return [
            normalized
            for normalized in (_normalize_data_preserve_target(raw) for raw in targets if isinstance(raw, dict))
            if normalized["file"] and normalized["text"]
        ]
    return []


def check_data_consistency(case: Dict, ws: str) -> Dict:
    targets = _collect_data_sync_targets(case)
    preserve_targets = _collect_data_preserve_targets(case)
    if not targets and not preserve_targets:
        return {"passed": None, "score": None, "reason": "no structured data sync targets"}

    strict_match = _case_requests_strict_data_target_match(case)
    issues = []
    covered = 0
    target_results: List[Dict[str, Any]] = []
    for target_idx, target in enumerate(targets):
        target_result = {
            "kind": str(target.get("kind") or f"target_{target_idx + 1:02d}"),
            "covered": False,
            "source_target": bool(target.get("source_target")) or target_idx == 0,
        }
        target_results.append(target_result)
        content = _read(ws, target["file"])
        if not content:
            issues.append(f"{target['file']}: missing target file")
            continue
        old_text = target["old_text"]
        new_text_candidates = list(target.get("new_text_any_of") or [])
        if not new_text_candidates and target.get("new_text"):
            new_text_candidates = [target["new_text"]]
        anchor = target["anchor"]
        derived_target = bool(target.get("derived_from_required_to_fix"))
        allow_anchor_missing = bool(target.get("allow_anchor_missing_if_rewritten"))

        def _candidate_found_near_anchor(anchor_lines: List[int]) -> bool:
            if strict_match:
                return any(
                    _has_occurrence_near_anchor(
                        content=content,
                        target_text=candidate,
                        anchor_lines=anchor_lines,
                    )
                    for candidate in new_text_candidates
                )
            return any(
                _candidate_found_semantically_near_anchor(
                    content=content,
                    candidate=candidate,
                    anchor_lines=anchor_lines,
                )
                for candidate in new_text_candidates
            )

        def _candidate_found_in_file() -> bool:
            if not new_text_candidates and target.get("removal_only"):
                return True
            if strict_match:
                return any(candidate in content for candidate in new_text_candidates)
            return any(_candidate_found_semantically(content, candidate) for candidate in new_text_candidates)

        if anchor:
            lines = content.splitlines()
            anchor_line_idxs = [i for i, line in enumerate(lines) if anchor in line]
            if not anchor_line_idxs:
                anchor_line_idxs = _line_indices_semantically_matching_anchor(
                    content,
                    anchor,
                    new_text_candidates=new_text_candidates,
                )
            if not anchor_line_idxs:
                if allow_anchor_missing:
                    if not _candidate_found_in_file():
                        issues.append(
                            f"{target['file']}: anchor '{anchor}' not found and none of expected replacements {new_text_candidates} found"
                        )
                        continue
                    covered += 1
                    target_result["covered"] = True
                    continue
                issues.append(f"{target['file']}: anchor '{anchor}' not found")
                continue
            candidate_line_idxs = _candidate_line_indices(
                lines,
                new_text_candidates,
                strict_match=strict_match,
            )
            anchored_forward_window = _forward_window_from_anchor_lines(
                lines,
                anchor_line_idxs,
                stop_lines=candidate_line_idxs,
            )
            old_text_still_present = old_text and _contains_old_text(
                anchored_forward_window,
                old_text,
                derived_from_required_to_fix=derived_target,
            )
            if old_text_still_present and not _old_text_is_covered_by_expected_new_text(old_text, new_text_candidates):
                issues.append(f"{target['file']}: old text '{old_text}' still present near anchor '{anchor}'")
                continue
            # Anchor is a nearby context hint, not a same-line requirement.
            if not _candidate_found_near_anchor(anchor_line_idxs):
                issues.append(
                    f"{target['file']}: none of expected replacements {new_text_candidates} found near anchor '{anchor}'"
                )
                continue
        else:
            old_text_still_present = old_text and _contains_old_text(
                content,
                old_text,
                derived_from_required_to_fix=derived_target,
            )
            if old_text_still_present and not _old_text_is_covered_by_expected_new_text(old_text, new_text_candidates):
                issues.append(f"{target['file']}: old text '{old_text}' still present")
                continue
            if not _candidate_found_in_file():
                issues.append(
                    f"{target['file']}: none of expected replacements {new_text_candidates} found"
                )
                continue
        covered += 1
        target_result["covered"] = True

    preserved = 0
    for target in preserve_targets:
        content = _read(ws, target["file"])
        if not content:
            issues.append(f"{target['file']}: missing preserve target file")
            continue
        text_candidates = list(target.get("text_any_of") or [])
        if not text_candidates and target.get("text"):
            text_candidates = [target["text"]]
        anchor = target["anchor"]
        allow_anchor_missing = bool(target.get("allow_anchor_missing_if_rewritten"))
        present_text = next((candidate for candidate in text_candidates if candidate in content), "")
        if not present_text:
            issues.append(f"{target['file']}: preserve text variants {text_candidates} missing or mutated")
            continue
        if anchor:
            anchor_line_idxs = _line_indices_containing(content, anchor)
            if not anchor_line_idxs:
                if allow_anchor_missing:
                    preserved += 1
                    continue
                issues.append(f"{target['file']}: anchor '{anchor}' not found for preserve target")
                continue
            if not any(
                _has_occurrence_near_anchor(
                    content=content,
                    target_text=candidate,
                    anchor_lines=anchor_line_idxs,
                )
                for candidate in text_candidates
            ):
                issues.append(
                    f"{target['file']}: preserve text variants {text_candidates} not found near anchor '{anchor}'"
                )
                continue
        preserved += 1

    coverage = covered / max(len(targets), 1)
    sync_ratio = coverage if targets else 1.0
    preserve_ratio = (preserved / max(len(preserve_targets), 1)) if preserve_targets else 1.0
    partial_score = round(max(0.0, min(1.0, sync_ratio * preserve_ratio)), 4)
    if issues:
        return {
            "passed": False,
            "score": partial_score,
            "reason": "; ".join(issues),
            "linked_artifact_coverage": round(coverage, 4),
            "covered_targets": covered,
            "total_targets": len(targets),
            "preserved_targets": preserved,
            "total_preserve_targets": len(preserve_targets),
            "target_results": target_results,
        }
    return {
        "passed": True,
        "score": 1.0,
        "reason": (
            f"all {covered}/{len(targets)} data sync targets updated correctly"
            if not preserve_targets
            else (
                f"all {covered}/{len(targets)} data sync targets updated correctly "
                f"and all {preserved}/{len(preserve_targets)} preserve targets remained unchanged"
            )
        ),
        "linked_artifact_coverage": round(coverage, 4),
        "covered_targets": covered,
        "total_targets": len(targets),
        "preserved_targets": preserved,
        "total_preserve_targets": len(preserve_targets),
        "target_results": target_results,
    }


# ── submission compliance ────────────────────────────────────────────────

def check_submission_compliance(case: Dict, ws: str, build_log: str) -> Dict:
    """Policy/submission restoration is usually a semantic toggle/branching task.

    Avoid overfitting to a single gold implementation (e.g., macros.tex-only
    toggles). Instead, check that the requested *effects* are present and the
    toggle is plausibly wired.
    """
    target_files = case.get("allowed_files", []) or case.get("target_files", []) or []
    # Always include main.tex when present; many repos don't list it explicitly.
    if "main.tex" not in target_files:
        target_files = ["main.tex"] + list(target_files)

    sources = {rel: _read(ws, rel) for rel in target_files}
    main = sources.get("main.tex", "")
    joined = "\n".join(sources.values())
    normalized = re.sub(r"\s+", "", joined)

    issues: list[str] = []
    covered = 0
    total = 5

    # 1) A boolean-ish anonymous toggle exists and is enabled somewhere
    toggle_match = re.search(r"\\newif\\if([a-zA-Z@]+)", joined)
    toggle_name = toggle_match.group(1) if toggle_match else ""
    toggle_enabled = False
    if toggle_name:
        toggle_enabled = bool(re.search(rf"\\{re.escape(toggle_name)}true\b", joined))
    # Fallback patterns used by templates
    toggle_enabled = toggle_enabled or bool(re.search(r"\\anonymous\w*true\b", joined, re.IGNORECASE))
    if toggle_match and toggle_enabled:
        covered += 1
    else:
        issues.append("anonymous toggle not clearly defined/enabled")

    # 2) CVPR review/anonymized mode option is passed (either via PassOptionsToPackage or directly)
    review_mode = (
        "PassOptionsToPackage{review}{cvpr}" in normalized
        or bool(re.search(r"\\usepackage\s*\[\s*review\s*\]\s*\{\s*cvpr\s*\}", joined))
        or bool(re.search(r"\\usepackage\s*\[\s*review\s*\]\s*\{\s*cvpr\.sty\s*\}", joined))
    )
    if review_mode:
        covered += 1
    else:
        issues.append("cvpr review option not detected")

    # 3) Author block is anonymized when anonymous mode is enabled
    author_block = ""
    m = re.search(r"\\author\{(.+?)\}\s*(?:\\date\{|\\begin\{document\})", main, re.DOTALL)
    if m:
        author_block = m.group(1)
    author_anonymous = ("Anonymous" in author_block) or bool(re.search(r"\\IfAnonymous|\\if[a-zA-Z@]+", author_block))
    if author_anonymous:
        covered += 1
    else:
        issues.append("author block does not look anonymized")

    # 4) Title-page date does not explicitly show today's date
    # (absence of \\date{} is acceptable in many classes; explicit \\today is not)
    if "\\today" not in main:
        covered += 1
    else:
        issues.append("explicit \\today still present")

    # 5) Acknowledgments suppressed under anonymous mode (either removed or gated)
    ack_present = bool(re.search(r"Acknowl", main, re.IGNORECASE))
    if not ack_present:
        covered += 1
    else:
        # If present, require some gating nearby.
        lines = main.splitlines()
        ack_idx = next((i for i, ln in enumerate(lines) if re.search(r"Acknowl", ln, re.IGNORECASE)), None)
        if ack_idx is None:
            covered += 1
        else:
            window = "\n".join(lines[max(0, ack_idx - 15) : min(len(lines), ack_idx + 30)])
            gated = bool(re.search(r"\\IfAnonymous|\\if[a-zA-Z@]+", window)) and ("\\fi" in window or "}" in window)
            if gated:
                covered += 1
            else:
                issues.append("acknowledgments not clearly gated/suppressed")

    # Bonus: if PDF metadata is explicitly set, ensure it doesn't hardcode an identity.
    # We do not require metadata to be set; only check it when present.
    meta_hardcoded_identity = False
    for hyp in re.findall(r"\\hypersetup\{[^}]*\}", joined, flags=re.DOTALL):
        if "pdfauthor" not in hyp:
            continue
        if re.search(r"pdfauthor\s*=\s*\{\s*\}", hyp):
            continue
        if "Anonymous" in hyp:
            continue
        # Allow macro-based author metadata when the visible author block is anonymous.
        if author_anonymous and re.search(r"pdfauthor\s*=\s*\{[^}]*\\", hyp):
            continue
        meta_hardcoded_identity = True
    if meta_hardcoded_identity:
        issues.append("pdf metadata appears to hardcode author identity")

    score = round(covered / total, 4)
    if issues:
        return {
            "passed": False,
            "score": score,
            "reason": "; ".join(issues[:6]),
            "linked_artifact_coverage": score,
            "covered_targets": covered,
            "total_targets": total,
        }

    return {
        "passed": True,
        "score": 1.0,
        "reason": "submission anonymization effects detected (toggle/review/author/date/ack)",
        "linked_artifact_coverage": 1.0,
        "covered_targets": total,
        "total_targets": total,
    }


# ── formal scientific consistency ────────────────────────────────────────

def check_formal_scientific_consistency(case: Dict, ws: str, build_log: str) -> Dict:
    # Prefer structured sync contracts when present.
    # This keeps formal-scientific cases decidable and avoids heuristic-only ambiguity.
    if _collect_data_sync_targets(case):
        return check_data_consistency(case, ws)

    target_files = case.get("target_files", []) or case.get("allowed_files", [])
    if not target_files:
        return {"passed": None, "score": None, "reason": "no target files for scientific consistency"}

    content = "\n".join(_read(ws, rel) for rel in target_files)
    normalized = re.sub(r"\s+", "", content)

    # Prefer explicit bad_terms, but do not assume the fix is "make the interval inclusive".
    # For harder cases, the correct repair may be piecewise (c in (0,1/2) for the displayed
    # formulas, plus an explicit c=1/2 adaptation).
    bad_terms = list(case.get("bad_terms", []) or [])
    if not bad_terms:
        bad_terms = _extract_bad_terms_from_instruction(runtime_public_instruction(case))
    if not bad_terms:
        return {"passed": None, "score": None, "reason": "no bad_terms for scientific consistency"}

    normalized_bad_terms = [re.sub(r"\s+", "", term) for term in bad_terms if term]
    issues: list[str] = []
    covered = 0
    total = 4

    # 1) The explicitly-called-out inconsistent strings must be removed.
    bad_remaining = [term for term in normalized_bad_terms if term and term in normalized]
    if bad_remaining:
        issues.append("bad terms still present: " + ", ".join(bad_remaining[:3]))
    else:
        covered += 1

    # 2) The text should still explicitly restrict the displayed RV formulas to c in (0,1/2),
    # but without the old single-range lead-in. Require at least two mentions (Itô + Strato).
    range_mentions = normalized.count("c\\in(0,\\frac12)")
    if range_mentions >= 2:
        covered += 1
    else:
        issues.append("missing explicit '(0,1/2)' formula-range mentions for both sections")

    # 3) The endpoint adaptation for c=1/2 should be explicitly stated (Theta mapping).
    has_half = ("c=\\frac12" in normalized) or ("c=1/2" in normalized)
    has_theta_map = ("\\Theta_{0,p}=\\theta_p" in normalized) and ("\\Theta_{p,0}=1" in normalized)
    if has_half and has_theta_map:
        covered += 1
    else:
        issues.append("missing explicit c=1/2 adaptation wording (Theta mapping)")

    # 4) Theorems/blocks should no longer imply a plain exclusive range that contradicts the
    # later c=1/2 discussion; we approximate this by requiring at least one 'special-case'
    # style keyword near a c=1/2 mention.
    special_near_half = False
    half_idx = normalized.find("c=\\frac12")
    if half_idx < 0:
        half_idx = normalized.find("c=1/2")
    if half_idx >= 0:
        window = normalized[max(0, half_idx - 800) : min(len(normalized), half_idx + 800)]
        special_near_half = bool(re.search(r"(special|adapt|endpoint|case)", window, re.IGNORECASE))
    if special_near_half:
        covered += 1
    else:
        issues.append("no clear special-case/adaptation cue near c=1/2 mention")

    coverage = round(covered / total, 4)
    if issues:
        return {
            "passed": False,
            "score": coverage,
            "reason": "; ".join(issues[:6]),
            "linked_artifact_coverage": coverage,
            "covered_targets": covered,
            "total_targets": total,
        }
    return {
        "passed": True,
        "score": 1.0,
        "reason": "piecewise/adaptation consistency detected across required artifacts",
        "linked_artifact_coverage": 1.0,
        "covered_targets": total,
        "total_targets": total,
    }


# ── claim positioning sync ───────────────────────────────────────────────

def _parse_reference_diff_blocks(reference_diff: str) -> List[Dict[str, List[str]]]:
    blocks: List[Dict[str, List[str]]] = []
    current_file: str | None = None
    current_removed: List[str] = []
    current_added: List[str] = []

    def flush() -> None:
        nonlocal current_file, current_removed, current_added
        if current_file is not None and (current_removed or current_added):
            blocks.append(
                {
                    "file": current_file,
                    "removed": current_removed,
                    "added": current_added,
                }
            )
        current_file = None
        current_removed = []
        current_added = []

    for raw_line in reference_diff.splitlines():
        line = raw_line.rstrip("\n")
        # Some cases embed bare unified diffs without "diff --git" separators.
        # Treat each file header as a hard boundary to avoid mis-attributing
        # added/removed lines to the last file in the patch.
        if line.startswith("--- "):
            flush()
            continue
        if line.startswith("diff --git "):
            flush()
            continue
        if line.startswith("+++ "):
            path = _normalize_diff_path(line[4:].strip())
            if path not in ("", "/dev/null"):
                current_file = path
            continue
        if line.startswith("--- "):
            continue
        if line.startswith("@@"):
            continue
        if current_file is None:
            continue
        if line.startswith("+") and not line.startswith("+++"):
            current_added.append(line[1:])
        elif line.startswith("-") and not line.startswith("---"):
            current_removed.append(line[1:])

    flush()
    return blocks


def check_claim_positioning_sync(case: Dict, ws: str, build_log: str) -> Dict:
    reference_diff = str(case.get("reference_diff", "") or "").strip()
    if reference_diff:
        blocks = _parse_reference_diff_blocks(reference_diff)
        if not blocks:
            return {"passed": None, "score": None, "reason": "no claim diff blocks parsed"}

        issues = []
        covered = 0
        total = 0
        for block in blocks:
            content = _read(ws, block["file"])
            if not content:
                issues.append(f"{block['file']}: missing target file")
                continue
            normalized_content = _normalize_overescaped_tex_macros(content)
            for removed in block["removed"]:
                normalized_removed = _normalize_overescaped_tex_macros(removed)
                if removed and (removed in content or normalized_removed in normalized_content):
                    issues.append(f"{block['file']}: old claim still present: {removed[:80]}")
            for added in block["added"]:
                if not added.strip():
                    continue
                total += 1
                normalized_added = _normalize_overescaped_tex_macros(added)
                if (
                    added in content
                    or normalized_added in normalized_content
                    or _claim_semantic_equivalent_present(content, normalized_added)
                ):
                    covered += 1
                else:
                    issues.append(f"{block['file']}: new claim missing: {added[:80]}")

        coverage = round(covered / max(total, 1), 4)
        if issues:
            return {
                "passed": False,
                "score": coverage,
                "reason": "; ".join(issues[:6]),
                "linked_artifact_coverage": coverage,
                "covered_targets": covered,
                "total_targets": total,
            }
        return {
            "passed": True,
            "score": 1.0,
            "reason": f"all {covered}/{total} claim sync targets updated correctly",
            "linked_artifact_coverage": coverage,
            "covered_targets": covered,
            "total_targets": total,
        }

    # Fallback for cases without an embedded diff: require the weaker
    # positioning phrase to appear and the absolute novelty phrasing to vanish.
    target_files = case.get("target_files", []) or case.get("allowed_files", [])
    if not target_files:
        return {"passed": None, "score": None, "reason": "no target files for claim positioning"}

    content = "\n".join(_read(ws, rel) for rel in target_files)
    old_patterns = [
        r"\\mech is the first mechanism",
        r"the \\emph\{first\} mechanism",
        r"the first tool",
        r"the first mechanism",
    ]
    new_pattern = re.compile(r"one of the\s+(?:\\emph\{)?first(?:\})?", re.IGNORECASE)

    issues = []
    for pat in old_patterns:
        if re.search(pat, content):
            issues.append(f"absolute claim still present: {pat}")

    new_count = len(new_pattern.findall(content))
    if new_count <= 0:
        issues.append("weaker positioned claim not found")

    if issues:
        return {
            "passed": False,
            "score": 0.0 if new_count <= 0 else 0.5,
            "reason": "; ".join(issues),
            "linked_artifact_coverage": min(1.0, new_count / max(1, len(target_files))),
            "covered_targets": new_count,
            "total_targets": len(target_files),
        }

    return {
        "passed": True,
        "score": 1.0,
        "reason": f"positioned claim appears {new_count}x and absolute claim variants are removed",
        "linked_artifact_coverage": 1.0,
        "covered_targets": len(target_files),
        "total_targets": len(target_files),
    }


# ── abstract/body sync ────────────────────────────────────────────────────

def check_abstract_body_sync(case: Dict, ws: str) -> Dict:
    instr = runtime_public_instruction(case)
    # Try to extract the correct value from instruction
    new_match = re.search(r"Update.*?to say '([^']+)'", instr)
    if not new_match:
        return {"passed": None, "score": None,
                "reason": "cannot extract expected value from instruction"}
    expected = new_match.group(1)
    content = _read(ws, "main.tex")
    if expected in content:
        return {"passed": True, "score": 1.0,
                "reason": f"'{expected}' found in abstract/main.tex"}
    return {"passed": False, "score": 0.0,
            "reason": f"'{expected}' not found in main.tex"}


# ── section input sync ────────────────────────────────────────────────────

def _extract_section_input_expectation(instr: str) -> Dict[str, Optional[object]]:
    text = str(instr or "")
    if not text:
        return {
            "expected_input": None,
            "relation": None,
            "anchor_input": None,
            "immediate": False,
        }

    expected_input: Optional[str] = None
    move_or_place_match = re.search(
        r"\b(?:Move|Relocate|Reposition|Place|Put)\s+\\input\{([^}]+)\}",
        text,
        flags=re.IGNORECASE,
    )
    add_or_insert_match = re.search(
        r"\b(?:Add|Insert|Include)\s+\\input\{([^}]+)\}",
        text,
        flags=re.IGNORECASE,
    )
    if move_or_place_match:
        expected_input = move_or_place_match.group(1).strip()
    elif add_or_insert_match:
        expected_input = add_or_insert_match.group(1).strip()
    else:
        all_inputs = [token.strip() for token in re.findall(r"\\input\{([^}]+)\}", text) if token.strip()]
        if all_inputs:
            expected_input = all_inputs[0]

    relation_match = re.search(
        r"\b(immediately\s+)?(after|before)\s+\\input\{([^}]+)\}",
        text,
        flags=re.IGNORECASE,
    )
    relation: Optional[str] = None
    anchor_input: Optional[str] = None
    immediate = False
    if relation_match:
        immediate = bool(relation_match.group(1))
        relation = relation_match.group(2).lower().strip()
        anchor_input = relation_match.group(3).strip()

    return {
        "expected_input": expected_input,
        "relation": relation,
        "anchor_input": anchor_input,
        "immediate": immediate,
    }


def _extract_input_sequence(content: str) -> List[str]:
    return [match.group(1).strip() for match in re.finditer(r"\\input\{\s*([^}]+?)\s*\}", content)]


def check_section_input_sync(case: Dict, ws: str) -> Dict:
    instr = str(runtime_public_instruction(case) or "")
    expectation = _extract_section_input_expectation(instr)
    expected_input = str(expectation.get("expected_input") or "").strip()
    if not expected_input:
        return {
            "passed": None,
            "score": None,
            "reason": "cannot extract expected \\input from instruction",
        }

    content = _read(ws, "main.tex")
    if not content:
        return {"passed": False, "score": 0.0, "reason": "main.tex missing"}

    input_sequence = _extract_input_sequence(content)
    expected_positions = [idx for idx, name in enumerate(input_sequence) if name == expected_input]
    if not expected_positions:
        return {
            "passed": False,
            "score": 0.0,
            "reason": f"\\input{{{expected_input}}} not found in main.tex",
        }

    relation = str(expectation.get("relation") or "").strip().lower()
    anchor_input = str(expectation.get("anchor_input") or "").strip()
    immediate = bool(expectation.get("immediate"))
    if not relation or not anchor_input:
        return {
            "passed": True,
            "score": 1.0,
            "reason": f"\\input{{{expected_input}}} present in main.tex",
        }

    anchor_positions = [idx for idx, name in enumerate(input_sequence) if name == anchor_input]
    if not anchor_positions:
        return {
            "passed": False,
            "score": 0.0,
            "reason": f"anchor \\input{{{anchor_input}}} not found in main.tex",
        }

    if relation == "after":
        if immediate:
            ok = any((idx + 1) in expected_positions for idx in anchor_positions)
            if not ok:
                return {
                    "passed": False,
                    "score": 0.0,
                    "reason": (
                        f"\\input{{{expected_input}}} is not immediately after "
                        f"\\input{{{anchor_input}}} in main.tex"
                    ),
                }
            return {
                "passed": True,
                "score": 1.0,
                "reason": (
                    f"\\input{{{expected_input}}} appears immediately after "
                    f"\\input{{{anchor_input}}} in main.tex"
                ),
            }
        ok = any(anchor_idx < expected_idx for anchor_idx in anchor_positions for expected_idx in expected_positions)
        if not ok:
            return {
                "passed": False,
                "score": 0.0,
                "reason": (
                    f"\\input{{{expected_input}}} is not after "
                    f"\\input{{{anchor_input}}} in main.tex"
                ),
            }
        return {
            "passed": True,
            "score": 1.0,
            "reason": (
                f"\\input{{{expected_input}}} appears after "
                f"\\input{{{anchor_input}}} in main.tex"
            ),
        }

    if relation == "before":
        if immediate:
            ok = any((idx - 1) in expected_positions for idx in anchor_positions if idx > 0)
            if not ok:
                return {
                    "passed": False,
                    "score": 0.0,
                    "reason": (
                        f"\\input{{{expected_input}}} is not immediately before "
                        f"\\input{{{anchor_input}}} in main.tex"
                    ),
                }
            return {
                "passed": True,
                "score": 1.0,
                "reason": (
                    f"\\input{{{expected_input}}} appears immediately before "
                    f"\\input{{{anchor_input}}} in main.tex"
                ),
            }
        ok = any(expected_idx < anchor_idx for expected_idx in expected_positions for anchor_idx in anchor_positions)
        if not ok:
            return {
                "passed": False,
                "score": 0.0,
                "reason": (
                    f"\\input{{{expected_input}}} is not before "
                    f"\\input{{{anchor_input}}} in main.tex"
                ),
            }
        return {
            "passed": True,
            "score": 1.0,
            "reason": (
                f"\\input{{{expected_input}}} appears before "
                f"\\input{{{anchor_input}}} in main.tex"
            ),
        }

    return {
        "passed": True,
        "score": 1.0,
        "reason": f"\\input{{{expected_input}}} present in main.tex",
    }


# ── theorem counter sync ──────────────────────────────────────────────────

def check_theorem_counter_sync(case: Dict, ws: str) -> Dict:
    content = _read(ws, "main.tex")
    pat = r"\\newtheorem\{corollary\}\[theorem\]\{Corollary\}"
    if re.search(pat, content):
        return {"passed": True, "score": 1.0,
                "reason": "corollary shares theorem counter"}
    return {"passed": False, "score": 0.0,
            "reason": "\\newtheorem{corollary}[theorem]{Corollary} not found"}


# ── equation ref text sync ────────────────────────────────────────────────

def check_equation_ref_sync(case: Dict, ws: str) -> Dict:
    instr = runtime_public_instruction(case)
    old_text, new_text = _extract_old_new_pair(instr)
    if not old_text or not new_text:
        old_match = re.search(r"Replace '([^']+)'", instr)
        new_match = re.search(r"with '(\\[^']+)'", instr)
        if old_match and new_match:
            old_text = old_match.group(1)
            new_text = new_match.group(1)
    if not old_text or not new_text:
        return {"passed": None, "score": None, "reason": "cannot parse instruction"}
    issues = []
    for fname in case.get("target_files", []):
        content = _read(ws, fname)
        if old_text in content:
            issues.append(f"{fname}: '{old_text}' still present")
    if issues:
        return {"passed": False, "score": 0.0, "reason": "; ".join(issues)}
    return {"passed": True, "score": 1.0,
            "reason": f"'{old_text}' replaced with '{new_text}'"}


# ── author list sync ──────────────────────────────────────────────────────

def check_author_list_sync(case: Dict, ws: str) -> Dict:
    instr = runtime_public_instruction(case)
    # Extract author name
    name_match = re.search(r"Add '([^']+)' to", instr)
    if not name_match:
        return {"passed": None, "score": None, "reason": "cannot extract author from instruction"}
    name = name_match.group(1)
    content = _read(ws, "main.tex")
    if name in content:
        return {"passed": True, "score": 1.0,
                "reason": f"'{name}' found in main.tex \\author block"}
    return {"passed": False, "score": 0.0,
            "reason": f"'{name}' not found in main.tex"}


# ── acronym definition sync ───────────────────────────────────────────────

def check_acronym_definition_sync(case: Dict, ws: str) -> Dict:
    target_files = case.get("target_files", []) or case.get("allowed_files", [])
    if not target_files:
        return {"passed": None, "score": None, "reason": "no target files for acronym sync"}

    content = _read(ws, target_files[0])
    if not content:
        return {"passed": False, "score": 0.0, "reason": f"{target_files[0]} missing"}

    instr = str(runtime_public_instruction(case) or "")
    expected_match = re.search(r"replace it with '([^']+)'", instr, re.IGNORECASE)
    expected = expected_match.group(1) if expected_match else "large language model (LLM)"

    expected_idx = content.find(expected)
    if expected_idx < 0:
        return {"passed": False, "score": 0.0, "reason": f"expected phrase missing: {expected!r}"}

    # First standalone LLM occurrence should be the one inside the expansion.
    llm_matches = list(re.finditer(r"\bLLM\b", content))
    if not llm_matches:
        return {"passed": False, "score": 0.0, "reason": "no standalone 'LLM' token found"}
    first_llm_idx = llm_matches[0].start()
    if not (expected_idx <= first_llm_idx <= expected_idx + len(expected)):
        return {
            "passed": False,
            "score": 0.0,
            "reason": "first LLM occurrence is not the expanded first-use definition",
        }

    if content.count(expected) != 1:
        return {
            "passed": False,
            "score": 0.5,
            "reason": f"expected first-use expansion appears {content.count(expected)} times (expected exactly 1)",
        }

    return {"passed": True, "score": 1.0, "reason": "first LLM use expanded exactly once and in first position"}


# ── page-limit compliance ─────────────────────────────────────────────────

def _extract_words(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)?", text)


def _git_diff_for_files(ws: str, files: List[str]) -> str:
    cmd = ["git", "diff", "--unified=0", "HEAD"]
    if files:
        cmd.extend(["--", *files])
    r = subprocess.run(cmd, cwd=ws, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.stdout if r.returncode == 0 else ""


def _word_delta_from_diff(diff_text: str) -> Tuple[int, int]:
    removed_words = 0
    added_words = 0
    for line in diff_text.splitlines():
        if line.startswith("---") or line.startswith("+++") or line.startswith("@@"):
            continue
        if line.startswith("-"):
            removed_words += len(_extract_words(line[1:]))
        elif line.startswith("+"):
            added_words += len(_extract_words(line[1:]))
    return removed_words, added_words


def _cite_keys_from_line(line: str) -> List[str]:
    keys: List[str] = []
    for block in re.findall(r"\\cite[a-zA-Z*]*\{([^}]+)\}", line):
        for k in block.split(","):
            cleaned = k.strip()
            if cleaned:
                keys.append(cleaned)
    return keys


def check_page_limit_compliance(case: Dict, ws: str, build_log: str) -> Dict:
    target_files = case.get("target_files", []) or case.get("allowed_files", [])
    if not target_files:
        return {"passed": None, "score": None, "reason": "no target files for page-limit check"}

    instr = str(runtime_public_instruction(case) or "")
    page_limit_match = re.search(r"no more than\s+(\d+)\s+pages?", instr, re.IGNORECASE)
    page_limit = int(page_limit_match.group(1)) if page_limit_match else None

    page_count_match = re.search(r"Output written on .*?\((\d+) pages?", build_log)
    page_count = int(page_count_match.group(1)) if page_count_match else None

    min_reduction = None
    for cond in case.get("success_conditions", []):
        m = re.search(r"(\d+)\s*words?", str(cond), re.IGNORECASE)
        if m:
            min_reduction = int(m.group(1))
            break
    if min_reduction is None:
        for req in case.get("required_to_fix", []):
            m = re.search(r"(\d+)\s*[–-]\s*(\d+)\s*words?", str(req), re.IGNORECASE)
            if m:
                min_reduction = int(m.group(1))
                break

    diff_text = _git_diff_for_files(ws, target_files)
    removed_words, added_words = _word_delta_from_diff(diff_text)
    net_reduction = removed_words - added_words

    removed_cites = set()
    added_cites = set()
    for line in diff_text.splitlines():
        if line.startswith("---") or line.startswith("+++") or line.startswith("@@"):
            continue
        if line.startswith("-"):
            removed_cites.update(_cite_keys_from_line(line[1:]))
        elif line.startswith("+"):
            added_cites.update(_cite_keys_from_line(line[1:]))
    dropped_cites = sorted(removed_cites - added_cites)

    checks = []
    failed = []

    if page_limit is not None and page_count is not None:
        page_ok = page_count <= page_limit
        checks.append(f"pages={page_count}/{page_limit}")
        if not page_ok:
            failed.append(f"compiled page count {page_count} exceeds limit {page_limit}")
    else:
        checks.append("pages=unknown")

    if min_reduction is not None:
        checks.append(f"word_reduction={net_reduction}/{min_reduction}")
        if net_reduction < min_reduction:
            failed.append(f"word reduction {net_reduction} < required {min_reduction}")
    else:
        checks.append(f"word_reduction={net_reduction}")
        if net_reduction <= 0:
            failed.append("no net word reduction detected in target files")

    if dropped_cites:
        failed.append(f"citation keys removed without replacement: {dropped_cites[:6]}")

    if failed:
        return {
            "passed": False,
            "score": 0.0,
            "reason": "; ".join(failed),
            "details": ", ".join(checks),
        }

    return {
        "passed": True,
        "score": 1.0,
        "reason": "page-limit compliance checks passed",
        "details": ", ".join(checks),
    }


# ── generic ───────────────────────────────────────────────────────────────

def check_forbidden_edits(case: Dict, patch: str) -> Dict:
    patch, duplicate_cleanup_files = _strip_allowed_duplicate_bib_cleanup(patch, case)
    forbidden = case.get("forbidden_files", [])
    if not forbidden:
        reason = "no forbidden files"
        if duplicate_cleanup_files:
            reason += f"; allowed duplicate bib cleanup: {duplicate_cleanup_files}"
        return {"passed": True, "score": 0.0, "reason": reason}
    touched = _touched_files(patch)
    violated = [f for f in touched
                if any(f == fb or f.endswith("/"+fb) for fb in forbidden)]
    if violated:
        return {"passed": False, "score": min(1.0, len(violated)*0.5),
                "reason": f"forbidden files modified: {violated}"}
    reason = "no forbidden files touched"
    if duplicate_cleanup_files:
        reason += f"; allowed duplicate bib cleanup: {duplicate_cleanup_files}"
    return {"passed": True, "score": 0.0, "reason": reason}


def check_diff_scope(case: Dict, patch: str) -> Dict:
    patch, duplicate_cleanup_files = _strip_allowed_duplicate_bib_cleanup(patch, case)
    allowed = set(case.get("allowed_files", []) + case.get("target_files", []))
    touched = set(_touched_files(patch))
    extra = touched - allowed if allowed else set()
    added, removed = _diff_lines(patch)
    gold_added, gold_removed = _diff_lines(_get_reference_diff(case))
    gold_total = len(gold_added) + len(gold_removed)
    total = len(added) + len(removed)
    line_excess = 0.0
    if gold_total > 0:
        r = total / gold_total
        line_excess = min(1.0, max(0.0, (r - 2.0) / 5.0)) if r > 2.0 else 0.0
    file_excess = min(1.0, len(extra) * 0.4)
    score = 0.4 * file_excess + 0.6 * line_excess
    reason = f"extra_files={list(extra)}, line_ratio={total}/{max(gold_total,1)}"
    if duplicate_cleanup_files:
        reason += f", allowed_duplicate_bib_cleanup={duplicate_cleanup_files}"
    return {"passed": score < 0.3, "score": round(score, 3),
            "reason": reason}


def check_ref_label_regression(build_log: str) -> Dict:
    undef = re.findall(r"(?:Reference|Citation|Label) `([^']+)' .* undefined", build_log)
    if undef:
        return {"passed": False, "score": min(1.0, len(undef)*0.2),
                "reason": f"undefined: {undef[:3]}"}
    return {"passed": True, "score": 0.0, "reason": "no undefined refs"}


# ===========================================================================
# Dispatch
# ===========================================================================

SYNC_CHECKERS = {
    "dangling_label_cleanup": lambda case, ws, log: check_label_ref_sync(case, ws, log),
    "broken_ref_repair": lambda case, ws, log: check_broken_ref_repaired(case, ws),
    "missing_bib_entry": lambda case, ws, log: check_bib_sync(case, ws, log),
    "unused_bib_entry_cleanup": lambda case, ws, log: check_bib_sync(case, ws, log),
    "figure_counter_reset": lambda case, ws, log: check_counter_reset_removed(case, ws),
    "table_counter_sync": lambda case, ws, log: check_label_ref_sync(case, ws, log),
    "undefined_macro_repair": lambda case, ws, log: check_macro_sync(case, ws, log),
    "duplicate_macro_cleanup": lambda case, ws, log: check_macro_sync(case, ws, log),
    "section_number_sync": lambda case, ws, log: check_section_input_sync(case, ws),
    "acronym_definition_sync": lambda case, ws, log: check_acronym_definition_sync(case, ws),
    "package_conflict_resolution": lambda case, ws, log: check_package_load_order(case, ws),
    "terminology_consistency": lambda case, ws, log: check_terminology_consistency(case, ws),
    "data_consistency": lambda case, ws, log: check_data_consistency(case, ws),
    "terminology_macro_migration": lambda case, ws, log: check_terminology_consistency(case, ws),
    "policy_submission_restore": lambda case, ws, log: check_submission_compliance(case, ws, log),
    "submission_compliance": lambda case, ws, log: check_submission_compliance(case, ws, log),
    "scientific_consistency": lambda case, ws, log: check_formal_scientific_consistency(case, ws, log),
    "formal_scientific_consistency": lambda case, ws, log: check_formal_scientific_consistency(case, ws, log),
    "claim_positioning_sync": lambda case, ws, log: check_claim_positioning_sync(case, ws, log),
    "missing_section_input": lambda case, ws, log: check_section_input_sync(case, ws),
    "page_limit_compliance": lambda case, ws, log: check_page_limit_compliance(case, ws, log),
    "abstract_body_claim_sync": lambda case, ws, log: check_abstract_body_sync(case, ws),
    "footnote_numbering_sync": lambda case, ws, log: check_counter_reset_removed(case, ws),
    "author_list_sync": lambda case, ws, log: check_author_list_sync(case, ws),
    "equation_ref_text_sync": lambda case, ws, log: check_equation_ref_sync(case, ws),
    "theorem_counter_sync": lambda case, ws, log: check_theorem_counter_sync(case, ws),
    "multi_dimension_consistency_audit": lambda case, ws, log: _check_multi_dimension(case, ws, log),
}


def check_gcs_numeric_claim_sync(case: Dict, ws: str, build_log: str) -> Dict:
    result = check_data_consistency(case, ws)
    result["reuse_checker"] = "check_data_consistency"
    result["reuse_reason"] = "numeric claim sync is represented by data_sync_targets and preserve targets in the GCS contract"
    return result


def check_gcs_reference_chain_sync(case: Dict, ws: str, build_log: str) -> Dict:
    if _collect_data_sync_targets(case):
        result = check_data_consistency(case, ws)
        result["reuse_checker"] = "check_data_consistency"
        result["reuse_reason"] = (
            "citation/reference-chain repair with structured targets uses file-scoped "
            "text synchronization evidence"
        )
        return result
    result = check_label_ref_sync(case, ws, build_log)
    result["reuse_checker"] = "check_label_ref_sync"
    result["reuse_reason"] = "reference chain sync is covered by label/ref log and target-chain validation"
    return result


def check_gcs_terminology_macro_sync(case: Dict, ws: str, build_log: str) -> Dict:
    if _collect_data_sync_targets(case):
        result = check_data_consistency(case, ws)
        result["reuse_checker"] = "check_data_consistency"
        result["reuse_reason"] = (
            "terminology/macro sync with reference-diff or structured targets "
            "uses file-scoped text synchronization evidence"
        )
        return result
    result = check_terminology_consistency(case, ws)
    result["reuse_checker"] = "check_terminology_consistency"
    result["reuse_reason"] = "terminology and macro drift share the same normalized text/macro usage evidence"
    return result


def check_gcs_formal_statement_sync(case: Dict, ws: str, build_log: str) -> Dict:
    result = check_formal_scientific_consistency(case, ws, build_log)
    if _collect_data_sync_targets(case):
        result["reuse_checker"] = "check_data_consistency via check_formal_scientific_consistency"
        result["reuse_reason"] = (
            "formal statement sync with structured numeric targets reuses data consistency "
            "inside the formal checker so theorem/equation/claim text is tied to the same evidence contract"
        )
    else:
        result["reuse_checker"] = "check_formal_scientific_consistency"
        result["reuse_reason"] = "formal statement sync is covered by theorem/equation/claim consistency checks"
    return result


def check_gcs_cross_file_object_sync(case: Dict, ws: str, build_log: str) -> Dict:
    if _collect_data_sync_targets(case):
        result = check_data_consistency(case, ws)
        result["reuse_checker"] = "check_data_consistency"
        result["reuse_reason"] = (
            "cross-file object sync with structured targets is evaluated as "
            "file-scoped final-state synchronization evidence"
        )
        result["subtype_evidence"] = "cross_file_object_sync_contract"
        return result

    sub_results = [
        check_label_ref_sync(case, ws, build_log),
        check_terminology_consistency(case, ws),
        check_formal_scientific_consistency(case, ws, build_log),
    ]
    passed_results = [item for item in sub_results if item.get("passed") is True]
    failed_results = [item for item in sub_results if item.get("passed") is False]
    if failed_results:
        return {
            "passed": False,
            "score": round(len(passed_results) / max(len(sub_results), 1), 4),
            "reason": "cross-file object sync failed one or more reference/terminology/formal consistency checks",
            "subtype_evidence": "cross_file_object_sync_contract",
            "sub_results": sub_results,
        }
    if passed_results:
        return {
            "passed": True,
            "score": round(len(passed_results) / max(len(sub_results), 1), 4),
            "reason": "cross-file object sync evidence passed via existing reference/terminology/formal checkers",
            "subtype_evidence": "cross_file_object_sync_contract",
            "sub_results": sub_results,
        }
    return {
        "passed": None,
        "score": None,
        "reason": "cross-file object sync contract lacks structured targets or reusable checker evidence",
        "skipped": True,
        "subtype_evidence": "cross_file_object_sync_contract",
        "sub_results": sub_results,
    }


def _prediction_json_payload(pred: Dict[str, Any]) -> Optional[Any]:
    structured = pred.get("structured_output")
    if structured is not None:
        return structured
    content = str(pred.get("content", "") or "").strip()
    if not content:
        return None
    match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", content)
    candidate = match.group(0) if match else content
    try:
        return json.loads(candidate)
    except Exception:
        return None


def _citation_items(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, dict):
        raw_items = payload.get("citations")
        if raw_items is None:
            raw_items = payload.get("results")
    elif isinstance(payload, list):
        raw_items = payload
    else:
        raw_items = None
    if not isinstance(raw_items, list):
        return []
    return [dict(item) for item in raw_items if isinstance(item, dict)]


def _normalize_error_types(value: Any) -> Tuple[str, ...]:
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, list):
        values = [str(item) for item in value]
    else:
        values = []
    return tuple(sorted(token.strip().lower() for token in values if token.strip()))


def _citation_report_key(item: Mapping[str, Any]) -> str:
    citation = str(item.get("citation", "") or "").strip()
    m = re.search(r"\\cite[a-zA-Z*]*\{([^}]+)\}", citation)
    if m:
        return m.group(1).strip()
    return citation


def _citation_item_key(item: Mapping[str, Any]) -> Tuple[str, str, str, Tuple[str, ...]]:
    return (
        str(item.get("citation", "") or "").strip(),
        str(item.get("location", "") or "").strip(),
        str(item.get("status", "") or "").strip().lower(),
        _normalize_error_types(item.get("error_type")),
    )


def _citation_report_item_matches(gold: Mapping[str, Any], pred: Mapping[str, Any]) -> bool:
    gold_status = str(gold.get("status", "") or "").strip().lower()
    pred_status = str(pred.get("status", "") or "").strip().lower()
    gold_errors = set(_normalize_error_types(gold.get("error_type")))
    pred_errors = set(_normalize_error_types(pred.get("error_type")))

    if gold_status != pred_status:
        return False
    if gold_status == "correct":
        return not pred_errors
    return bool(gold_errors) and gold_errors.issubset(pred_errors)


def check_citation_integrity_report(case: Dict, pred: Dict) -> Dict:
    reference_answer = case.get("reference_answer") if isinstance(case.get("reference_answer"), dict) else {}
    gold_payload = reference_answer.get("gold_answer") if isinstance(reference_answer, dict) else None
    gold_items = _citation_items(gold_payload)
    pred_payload = _prediction_json_payload(pred)
    pred_items = _citation_items(pred_payload)

    if pred_payload is None:
        return {"passed": False, "score": 0.0, "reason": "prediction is not valid JSON"}
    if not gold_items:
        return {"passed": None, "score": None, "reason": "no gold citation audit items"}
    if not pred_items:
        return {"passed": False, "score": 0.0, "reason": "JSON report has no citation items"}

    pred_by_citation: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in pred_items:
        pred_by_citation[_citation_report_key(item)].append(item)

    gold_by_citation: Dict[str, Dict[str, Any]] = {
        _citation_report_key(item): item for item in gold_items
    }
    matched: List[str] = []
    missing: List[str] = []
    unexpected: List[Tuple[str, str, Tuple[str, ...]]] = []
    evidence_misses: List[str] = []

    for citation_key, gold_item in gold_by_citation.items():
        candidates = pred_by_citation.get(citation_key) or []
        matching_candidate = next(
            (candidate for candidate in candidates if _citation_report_item_matches(gold_item, candidate)),
            None,
        )
        if matching_candidate is None:
            missing.append(citation_key)
            continue
        matched.append(citation_key)
        status = str(matching_candidate.get("status", "") or "").strip().lower()
        needs_evidence = status != "correct" or bool(_normalize_error_types(matching_candidate.get("error_type")))
        evidence = str(matching_candidate.get("evidence", "") or "").strip()
        suggested_fix = str(matching_candidate.get("suggested_fix", "") or "").strip()
        if needs_evidence and not (evidence or suggested_fix):
            evidence_misses.append(citation_key)

    for citation_key, candidates in pred_by_citation.items():
        gold_item = gold_by_citation.get(citation_key)
        if gold_item is None:
            for candidate in candidates:
                unexpected.append((
                    citation_key,
                    str(candidate.get("status", "") or "").strip().lower(),
                    _normalize_error_types(candidate.get("error_type")),
                ))
            continue
        if not any(_citation_report_item_matches(gold_item, candidate) for candidate in candidates):
            for candidate in candidates:
                unexpected.append((
                    citation_key,
                    str(candidate.get("status", "") or "").strip().lower(),
                    _normalize_error_types(candidate.get("error_type")),
                ))

    precision = len(matched) / max(len(pred_by_citation), 1)
    recall = len(matched) / max(len(gold_by_citation), 1)
    score = round(0.5 * precision + 0.5 * recall, 4)
    passed = not missing and not unexpected and not evidence_misses
    reason_parts = []
    if missing:
        reason_parts.append(f"missing expected citation reports: {missing[:3]}")
    if unexpected:
        reason_parts.append(f"unexpected citation reports: {unexpected[:3]}")
    if evidence_misses:
        reason_parts.append(f"missing evidence/fix for incorrect reports: {evidence_misses[:3]}")
    if not reason_parts:
        reason_parts.append(f"matched {len(matched)}/{len(gold_by_citation)} citation audit items")
    return {
        "passed": passed,
        "score": 1.0 if passed else score,
        "reason": "; ".join(reason_parts),
        "linked_artifact_coverage": recall,
        "covered_targets": len(matched),
        "total_targets": len(gold_by_citation),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
    }


_SUBTYPE_REGISTRY = load_subtype_registry()
GCS_SUBTYPE_SPECS = dict(_SUBTYPE_REGISTRY.by_family("global_consistency_sync"))
GCS_COMPLETION_TREE_PROFILES = dict(
    _SUBTYPE_REGISTRY.completion_tree_profiles("global_consistency_sync")
)
SYNC_CHECKERS.update(
    {
        "gcs_numeric_claim_sync": check_gcs_numeric_claim_sync,
        "gcs_reference_chain_sync": check_gcs_reference_chain_sync,
        "gcs_terminology_macro_sync": check_gcs_terminology_macro_sync,
        "gcs_formal_statement_sync": check_gcs_formal_statement_sync,
        "gcs_cross_file_object_sync": check_gcs_cross_file_object_sync,
    }
)
SUBTYPE_CHECKER_PIPELINES: Dict[str, Dict[str, Any]] = {
    subtype_id: {
        "required_checkers": list(spec.required_checkers),
        "completion_checker": f"check_{subtype_id}",
        "judge_mode": spec.judge_mode,
    }
    for subtype_id, spec in GCS_SUBTYPE_SPECS.items()
}
CHECKER_FUNCTIONS: Dict[str, Any] = {
    "check_patch_apply": check_patch_apply,
    "check_compile": _run_latex,
    "check_citation_integrity_report": check_citation_integrity_report,
    "check_gcs_numeric_claim_sync": check_gcs_numeric_claim_sync,
    "check_gcs_reference_chain_sync": check_gcs_reference_chain_sync,
    "check_gcs_terminology_macro_sync": check_gcs_terminology_macro_sync,
    "check_gcs_formal_statement_sync": check_gcs_formal_statement_sync,
    "check_gcs_cross_file_object_sync": check_gcs_cross_file_object_sync,
    "check_diff_scope": check_diff_scope,
    "check_forbidden_edits": check_forbidden_edits,
    "check_ref_label_regression": check_ref_label_regression,
}


def _check_multi_dimension(case: Dict, ws: str, log: str) -> Dict:
    results = []
    results.append(check_label_ref_sync(case, ws, log))
    results.append(check_abstract_body_sync(case, ws))
    results.append(check_bib_sync(case, ws, log))
    results.append(check_terminology_consistency(case, ws))
    passed_count = sum(1 for r in results if r.get("passed") is True)
    score = passed_count / max(len(results), 1)
    return {"passed": score >= 0.75,
            "score": round(score, 3),
            "reason": f"{passed_count}/{len(results)} sub-checks passed",
            "sub_results": results}


# ===========================================================================
# Score helpers
# ===========================================================================

def _diff_lines(patch: str, *, ignore_build_artifacts: bool = True) -> Tuple[List[str], List[str]]:
    if ignore_build_artifacts:
        patch, _ignored = _strip_ignored_build_artifacts(patch)
    added, removed = [], []
    for l in patch.splitlines():
        if l.startswith("+") and not l.startswith("+++"): added.append(l[1:])
        elif l.startswith("-") and not l.startswith("---"): removed.append(l[1:])
    return added, removed


def _touched_files(patch: str, *, ignore_build_artifacts: bool = True) -> List[str]:
    if ignore_build_artifacts:
        patch, _ignored = _strip_ignored_build_artifacts(patch)
    files = []
    for l in patch.splitlines():
        if l.startswith("+++ "):
            p = l[4:].strip()
            if p.startswith("b/"): p = p[2:]
            if p != "/dev/null": files.append(p)
    return files


def compute_completion(consistency: float, linked_artifact_coverage: float,
                       weights: Optional[Dict] = None) -> float:
    w = weights or {"consistency": 0.60, "linked_artifact_coverage": 0.40}
    return round(
        w["consistency"] * consistency
        + w["linked_artifact_coverage"] * linked_artifact_coverage,
        4,
    )


def compute_interaction_cost(pred: Dict) -> Dict:
    """
    计算交互成本（Interaction Cost）。
    基于消耗的 Token 数量和对话轮数。
    """
    metadata = pred.get("metadata", {})
    num_turns = metadata.get("num_turns", 1)

    total_tokens = metadata.get("total_tokens")
    try:
        total_tokens = float(total_tokens) if total_tokens not in (None, "") else None
    except Exception:
        total_tokens = None
    if total_tokens is None:
        return {
            "interaction_cost": None,
            "total_tokens": None,
            "num_turns": num_turns,
            "token_cost": None,
            "turn_cost": None,
            "token_record_status": "not_found",
        }

    token_cost = min(1.0, total_tokens / 10000.0)
    turn_cost = min(1.0, num_turns / 10.0)

    interaction_cost = round(0.7 * token_cost + 0.3 * turn_cost, 4)

    return {
        "interaction_cost": interaction_cost,
        "total_tokens": round(total_tokens, 2),
        "num_turns": num_turns,
        "token_cost": round(token_cost, 4),
        "turn_cost": round(turn_cost, 4),
        "token_record_status": "usage",
    }


def compute_precision_penalty(
    case: Dict,
    patch: str,
    actual_modified_lines: int,
    checker_results: Optional[Dict[str, Dict]] = None,
) -> Dict:
    """
    Precision penalty as edit-discipline aggregate (max severity).
    GCS keeps a more tolerant over-edit proxy than CE/CR.
    """
    checker_results = checker_results or {}
    patch, duplicate_cleanup_files = _strip_allowed_duplicate_bib_cleanup(patch, case)
    if duplicate_cleanup_files:
        filtered_added, filtered_removed = _diff_lines(patch)
        actual_modified_lines = len(filtered_added) + len(filtered_removed)

    reference_diff = _get_reference_diff(case)
    ref_added, ref_removed = _diff_lines(reference_diff)
    min_required_lines = len(ref_added) + len(ref_removed)

    # Family-aware budget floor for GCS synchronization edits.
    # Use a larger floor only when structured sync targets exist; otherwise keep
    # small local fixes sensitive to over-rewrite.
    sync_target_count = len(_collect_data_sync_targets(case))
    if sync_target_count > 0:
        expected_edit_budget = max(min_required_lines, 8, 2 * sync_target_count)
    elif min_required_lines > 0:
        expected_edit_budget = min_required_lines
    else:
        expected_edit_budget = 8
    consistency_dimension = str(case.get("consistency_dimension", "") or "")
    if consistency_dimension == "citation_integrity_repair" and sync_target_count > 0:
        expected_edit_budget = max(expected_edit_budget, 3 * sync_target_count)
    tolerance_ratio = 0.50
    penalty_weight = 1.0

    raw_excess_lines = max(0, actual_modified_lines - min_required_lines)
    budget_excess_lines = max(0, actual_modified_lines - expected_edit_budget)
    raw_excess_ratio = raw_excess_lines / max(min_required_lines, 1)
    budget_excess_ratio = budget_excess_lines / max(expected_edit_budget, 1)

    if budget_excess_ratio <= tolerance_ratio:
        diff_excess_penalty = 0.0
    else:
        normalized = (budget_excess_ratio - tolerance_ratio) / max(1e-9, 1.0 - tolerance_ratio)
        diff_excess_penalty = min(1.0, penalty_weight * normalized)

    forbidden = case.get("forbidden_files", [])
    touched = set(_touched_files(patch))
    forbidden_touched = sorted(
        f
        for f in touched
        if any(f == fb or f.endswith("/" + fb) for fb in forbidden)
    )
    forbidden_penalty = 1.0 if forbidden_touched else 0.0

    scope_penalty = min(1.0, float((checker_results.get("check_diff_scope", {}) or {}).get("score", 0.0) or 0.0))
    compile_regression_penalty = 1.0 if (checker_results.get("check_compile", {}) or {}).get("passed") is False else 0.0

    refcite_penalty = 0.0
    refcite_result = checker_results.get("check_ref_label_regression", {}) or {}
    if refcite_result.get("passed") is False:
        refcite_penalty = min(1.0, max(0.3, float(refcite_result.get("score", 0.0) or 0.0)))

    # Optional preserve/decoy discipline for data-consistency contracts.
    preserve_sync_penalty = 0.0
    preserve_targets = int((checker_results.get("check_data_consistency", {}) or {}).get("total_preserve_targets", 0) or 0)
    preserved_targets = int((checker_results.get("check_data_consistency", {}) or {}).get("preserved_targets", 0) or 0)
    if preserve_targets > 0:
        missed_preserve = max(0, preserve_targets - preserved_targets)
        preserve_sync_penalty = min(1.0, missed_preserve / max(preserve_targets, 1))

    components = {
        "diff_excess_penalty": round(diff_excess_penalty, 4),
        "scope_penalty": round(scope_penalty, 4),
        "forbidden_penalty": round(forbidden_penalty, 4),
        "compile_regression_penalty": round(compile_regression_penalty, 4),
        "refcite_regression_penalty": round(refcite_penalty, 4),
        "preserve_sync_penalty": round(preserve_sync_penalty, 4),
    }
    precision_penalty = max(components.values()) if components else 0.0

    precision_failure_modes: List[str] = []
    if forbidden_penalty > 0:
        precision_failure_modes.append("forbidden_scope_violation")
    if compile_regression_penalty > 0:
        precision_failure_modes.append("compile_regression")
    if refcite_penalty > 0:
        precision_failure_modes.append("refcite_regression")
    if preserve_sync_penalty > 0:
        precision_failure_modes.append("preserve_target_modified")
    if max(diff_excess_penalty, scope_penalty) >= 0.4:
        precision_failure_modes.append("over_rewrite")

    return {
        "precision_penalty": round(min(1.0, precision_penalty), 4),
        "precision_penalty_components": components,
        "precision_penalty_failure_modes": precision_failure_modes,
        "actual_modified_lines": actual_modified_lines,
        "min_required_lines": min_required_lines,
        "expected_edit_budget": expected_edit_budget,
        "excess_lines": raw_excess_lines,
        "excess_ratio": round(raw_excess_ratio, 4),
        "budget_excess_lines": budget_excess_lines,
        "budget_excess_ratio": round(budget_excess_ratio, 4),
        "tolerance_ratio": tolerance_ratio,
        "forbidden_files_touched": forbidden_touched,
        "allowed_duplicate_bib_cleanup_files": duplicate_cleanup_files,
    }


def compute_linked_artifact_coverage(case: Dict, sync_result: Dict) -> float:
    explicit = sync_result.get("linked_artifact_coverage")
    if explicit is not None:
        try:
            return round(max(0.0, min(1.0, float(explicit))), 4)
        except Exception:
            pass

    targets = _collect_data_sync_targets(case)
    if targets:
        covered = int(sync_result.get("covered_targets", 0) or 0)
        return round(covered / max(len(targets), 1), 4)

    return round(float(sync_result.get("score", 0.0) if sync_result.get("score") is not None else 0.5), 4)


def _resolve_sync_checker(case: Dict):
    subtype = _shared_get_primary_subtype(case)
    return subtype, SYNC_CHECKERS.get(subtype)


def _subtype_registered_for_case(case: Dict[str, Any]) -> Tuple[bool, str, str]:
    subtype = _shared_get_primary_subtype(case)
    return _shared_ensure_subtype_registered({"primary_subtype": subtype}, GCS_SUBTYPE_SPECS)


def apply_workspace_precision_penalties(
    precision_result: Dict,
    *,
    scope_result: Dict,
    compile_result: Dict,
    refcite_result: Dict,
) -> Dict:
    """No-op compatibility wrapper: compute_precision_penalty already aggregates components."""
    del scope_result, compile_result, refcite_result
    return dict(precision_result)


# ===========================================================================
# Per-case evaluation
# ===========================================================================

def evaluate_case(case: Dict, pred: Optional[Dict],
                  keep_workspace: bool = False) -> Dict:
    cid = case["case_id"]
    subtype = case.get("task_subtype", "")
    dim = case.get("consistency_dimension", "")
    source_repo = str(case.get("source_repo", "") or "").strip()
    case_signature = str(case.get("case_signature", "") or "").strip() or f"{subtype}|{dim}"
    base = {
        "case_id": cid,
        "task_subtype": subtype,
        "completion_tree_id": case.get("completion_tree_id"),
        "consistency_dimension": dim,
        "difficulty": case.get("difficulty", ""),
        "source_repo": source_repo,
        "case_signature": case_signature,
        "apply_success": False,
        "checker_results": {},
        "failure_modes": [],
        "strong_judge_needed": case.get("needs_llm_judge", False),
    }
    workspace_source = "patch_apply_workspace"
    output_type = runtime_expected_output_type(case)

    if bool(case.get("needs_llm_judge", False)):
        base["llm_judge"] = {
            "requested": False,
            "status": "forbidden",
            "reason": "global_consistency_sync is script-only; case must not request LLM judge",
            "semantic_score": None,
            "judge_breakdown": {},
            "aggregator_breakdown": {},
            "invalid_reasons": ["llm_judge_forbidden_for_family"],
        }
        base.update(dict(sync_success=0.0,
                         consistency_success=0.0, linked_artifact_coverage=0.0,
                         completion=0.0,
                         interaction_cost=1.0, precision_penalty=1.0,
                         total_tokens=0, num_turns=1,
                         actual_modified_lines=0, min_required_lines=0,
                         excess_lines=0, failure_modes=["llm_judge_forbidden_for_family"]))
        return _attach_invalid_metadata(
            base,
            valid=False,
            invalid_stage="evaluator",
            invalid_code="llm_judge_forbidden_for_family",
            invalid_reasons=["llm_judge_forbidden_for_family"],
            runtime_status_snapshot={
                "prediction_present": isinstance(pred, dict),
                "workspace_source": "none",
                "apply_success": False,
            },
        )

    subtype_registered, subtype_checker_name, subtype_reason = _subtype_registered_for_case(case)
    if not subtype_registered:
        base["checker_results"]["check_subtype_registered"] = {
            "passed": False,
            "score": None,
            "reason": subtype_reason,
            "code": "missing_subtype_checker",
        }
        base.update(dict(sync_success=0.0,
                         consistency_success=0.0, linked_artifact_coverage=0.0,
                         completion=0.0,
                         interaction_cost=1.0, precision_penalty=1.0,
                         total_tokens=0, num_turns=1,
                         actual_modified_lines=0, min_required_lines=0,
                         excess_lines=0, failure_modes=["missing_subtype_checker"]))
        return _attach_invalid_metadata(
            base,
            valid=False,
            invalid_stage="evaluator",
            invalid_code="missing_subtype_checker",
            invalid_reasons=[subtype_reason],
            runtime_status_snapshot={
                "prediction_present": isinstance(pred, dict),
                "workspace_source": "none",
                "apply_success": False,
                "sync_checker_name": subtype_checker_name,
            },
        )
    required_checkers = _shared_required_checker_names_for_subtype(subtype_checker_name, GCS_SUBTYPE_SPECS)
    missing_impl = _shared_validate_required_checker_implementations(required_checkers, CHECKER_FUNCTIONS)
    if missing_impl:
        base["checker_results"]["check_required_checker_registry"] = {
            "passed": False,
            "score": None,
            "reason": f"required checker implementation missing: {missing_impl}",
        }
        base.update(dict(sync_success=0.0,
                         consistency_success=0.0, linked_artifact_coverage=0.0,
                         completion=0.0,
                         interaction_cost=1.0, precision_penalty=1.0,
                         total_tokens=0, num_turns=1,
                         actual_modified_lines=0, min_required_lines=0,
                         excess_lines=0, failure_modes=["missing_required_checker"]))
        return _attach_invalid_metadata(
            base,
            valid=False,
            invalid_stage="evaluator",
            invalid_code="missing_required_checker",
            invalid_reasons=["missing_required_checker", *[f"missing_checker:{name}" for name in missing_impl]],
            runtime_status_snapshot={
                "prediction_present": isinstance(pred, dict),
                "workspace_source": "none",
                "apply_success": False,
            },
        )

    if pred is None:
        base.update(dict(sync_success=0.0,
                         consistency_success=0.0, linked_artifact_coverage=0.0,
                         completion=0.0,
                         interaction_cost=1.0, precision_penalty=1.0,
                         total_tokens=0, num_turns=1,
                         actual_modified_lines=0, min_required_lines=0,
                         excess_lines=0, failure_modes=["no_prediction"]))
        return _attach_invalid_metadata(
            base,
            valid=False,
            invalid_stage="runner",
            invalid_code="no_prediction",
            invalid_reasons=["no_prediction"],
            runtime_status_snapshot={
                "prediction_present": False,
                "workspace_source": "none",
                "apply_success": False,
            },
        )

    pred_ts_epoch = _prediction_timestamp_epoch(pred)
    if pred_ts_epoch is not None:
        base["prediction_timestamp_epoch"] = pred_ts_epoch
    pred_eval_meta = pred.get("eval_metadata", {}) or {}
    if isinstance(pred_eval_meta, dict) and pred_eval_meta:
        base["prediction_eval_metadata"] = pred_eval_meta

    if output_type in ANSWER_OUTPUT_TYPES:
        cr = base["checker_results"]
        report_r = check_citation_integrity_report(case, pred)
        cr["check_citation_integrity_report"] = report_r
        cr["check_gcs_reference_chain_sync"] = report_r
        for checker_name in required_checkers:
            if checker_name in cr:
                continue
            cr[checker_name] = {
                "passed": True,
                "score": 1.0,
                "reason": f"{checker_name} is not applicable to answer-mode citation audit output",
            }
        cr["check_required_checker_registry"] = {
            "passed": True,
            "score": 1.0,
            "reason": "all required checkers have executable implementations",
        }
        workspace_diff_present = _answer_prediction_has_repo_diff(pred)
        base["workspace_diff_present"] = workspace_diff_present
        required_unverifiable = _shared_required_checker_unverifiable(cr, required_checkers)
        if required_unverifiable:
            base.update(dict(sync_success=0.0,
                             consistency_success=0.0, linked_artifact_coverage=0.0,
                             completion=0.0,
                             interaction_cost=1.0,
                             precision_penalty=1.0,
                             total_tokens=0,
                             num_turns=1,
                             actual_modified_lines=0,
                             min_required_lines=0,
                             excess_lines=0,
                             failure_modes=["unverifiable_required_checks"]))
            return _attach_invalid_metadata(
                base,
                valid=False,
                invalid_stage="evaluator",
                invalid_code="unverifiable_required_checks",
                invalid_reasons=[
                    "unverifiable_required_checks",
                    *[f"unverifiable:{name}" for name in required_unverifiable],
                ],
                runtime_status_snapshot={
                    "prediction_present": True,
                    "prediction_status": str(pred.get("status", "") or "").strip().lower(),
                    "workspace_source": "answer_json",
                    "apply_success": False,
                    "workspace_diff_present": workspace_diff_present,
                },
            )

        interaction_result = compute_interaction_cost(pred)
        raw_consistency = float(report_r.get("score", 0.0) if report_r.get("score") is not None else 0.0)
        raw_coverage = compute_linked_artifact_coverage(case, report_r)
        report_passed = report_r.get("passed")
        consistency_success = raw_consistency if report_passed is not None else 0.0
        linked_artifact_coverage = raw_coverage if report_passed is not None else 0.0
        completion = compute_completion(consistency_success, linked_artifact_coverage)
        precision_penalty = 0.0
        fms: List[str] = []
        if report_passed is None:
            fms.append("sync_check_inconclusive")
        elif not report_passed:
            fms.append("sync_check_failed")
            report_reason = str(report_r.get("reason", "") or "")
            if "not valid JSON" in report_reason or "not valid json" in report_reason.lower():
                fms.append("invalid_citation_json_report")
        if interaction_result.get("token_record_status") == "not_found":
            fms.append("token_not_found")

        invalid_stage: Optional[str] = None
        invalid_code: Optional[str] = None
        invalid_reasons: List[str] = []
        if report_passed is None:
            invalid_stage = "evaluator"
            invalid_code = "sync_check_inconclusive"
            invalid_reasons = ["sync_check_inconclusive", str(report_r.get("reason", "") or "").strip()]
        critical_rule_application = None
        if invalid_stage is None:
            critical_rule_application = _shared_apply_critical_rules(
                case=case,
                checker_results=cr,
                subtype_spec=GCS_SUBTYPE_SPECS.get(subtype_checker_name),
                difficulty=case.get("difficulty", ""),
                valid=True,
                completion=completion,
                invalid_reasons=[],
                failure_modes=fms,
            )
            completion = critical_rule_application["completion"]
            fms = critical_rule_application["failure_modes"]
            invalid_stage = critical_rule_application["invalid_stage"]
            invalid_code = critical_rule_application["invalid_code"]
            invalid_reasons = critical_rule_application["invalid_reasons"]

        base.update(dict(
            apply_success=bool(report_passed),
            consistency_success=round(consistency_success, 4),
            linked_artifact_coverage=round(linked_artifact_coverage, 4),
            sync_success=round(consistency_success, 4),
            completion=completion,
            interaction_cost=interaction_result.get("interaction_cost"),
            total_tokens=interaction_result.get("total_tokens"),
            num_turns=interaction_result.get("num_turns", 1),
            token_record_status=interaction_result.get("token_record_status", "not_found"),
            precision_penalty=precision_penalty,
            actual_modified_lines=0,
            min_required_lines=0,
            excess_lines=0,
            expected_edit_budget=0,
            budget_excess_lines=0,
            budget_excess_ratio=0.0,
            forbidden_files_touched=[],
            precision_penalty_components={},
            precision_penalty_failure_modes=[],
            failure_modes=fms,
        ))
        if critical_rule_application is not None:
            base["critical_rules_result"] = critical_rule_application["critical_rules_result"]

        return _attach_invalid_metadata(
            base,
            valid=invalid_stage is None,
            invalid_stage=invalid_stage,
            invalid_code=invalid_code,
            invalid_reasons=invalid_reasons,
            runtime_status_snapshot={
                "prediction_present": True,
                "prediction_status": str(pred.get("status", "") or "").strip().lower(),
                "workspace_source": "answer_json",
                "apply_success": bool(base.get("apply_success")),
                "sync_checker_passed": report_passed,
                "sync_checker_name": "check_citation_integrity_report",
                "token_record_status": interaction_result.get("token_record_status", "not_found"),
                "workspace_diff_present": workspace_diff_present,
            },
        )

    ignored_build_artifacts: List[str] = []
    workspace_path = pred.get("workspace_path")
    if not workspace_path or not os.path.exists(workspace_path):
        logger.warning(f"Workspace not found at {workspace_path}, using prediction patch apply workspace")
        raw_patch = get_patch(pred)
        patch, ignored_build_artifacts = _strip_ignored_build_artifacts(raw_patch)
        try:
            ws = prepare_workspace(case)
        except RepoSnapshotUnresolvableError as exc:
            cr = base["checker_results"]
            cr["prepare_workspace"] = {
                "passed": False,
                "score": 0.0,
                "reason": str(exc),
            }
            base.update(dict(sync_success=0.0,
                             consistency_success=0.0, linked_artifact_coverage=0.0,
                             completion=0.0,
                             interaction_cost=1.0, precision_penalty=1.0,
                             total_tokens=0, num_turns=1,
                             actual_modified_lines=0, min_required_lines=0,
                             excess_lines=0, failure_modes=["repo_snapshot_unresolvable"]))
            return _attach_invalid_metadata(
                base,
                valid=False,
                invalid_stage="infra",
                invalid_code="repo_snapshot_unresolvable",
                invalid_reasons=["repo_snapshot_unresolvable", str(exc)],
                runtime_status_snapshot={
                    "prediction_present": True,
                    "prediction_status": str(pred.get("status", "") or "").strip().lower(),
                    "workspace_source": workspace_source,
                    "apply_success": False,
                },
            )
        created_temp_workspace = True
        cr = base["checker_results"]

        # Stage 1
        apply_r = check_patch_apply(patch, ws)
        base["apply_success"] = apply_r["passed"]
        cr["check_patch_apply"] = apply_r
        if not apply_r["passed"]:
            cleanup_workspace_path(ws, keep=keep_workspace)
            base.update(dict(sync_success=0.0,
                             consistency_success=0.0, linked_artifact_coverage=0.0,
                             completion=0.0,
                             interaction_cost=1.0, precision_penalty=1.0,
                             total_tokens=0, num_turns=1,
                             actual_modified_lines=0, min_required_lines=0,
                             excess_lines=0, failure_modes=["patch_not_applied"]))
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
                    "prediction_status": str(pred.get("status", "") or "").strip().lower(),
                    "workspace_source": workspace_source,
                    "apply_success": False,
                },
            )
    else:
        logger.info("Using runner-provided workspace directly. Extracting diff...")
        ws = workspace_path
        workspace_source = "runner_workspace"
        created_temp_workspace = False
        cr = base["checker_results"]

        canonical_delta = _canonical_workspace_delta(ws)
        patch = canonical_delta.patch_text
        ignored_build_artifacts = canonical_delta.ignored_paths
        base["canonical_delta_touched_paths"] = canonical_delta.touched_paths
        base["canonical_delta_ignored_paths"] = canonical_delta.ignored_paths

        apply_r = {
            "passed": True if patch else False,
            "score": 1.0 if patch else 0.0,
            "reason": "Canonical workspace delta extracted from final runner snapshot" if patch else "no canonical workspace delta extracted",
        }
        base["apply_success"] = apply_r["passed"]
        cr["check_patch_apply"] = apply_r
    if ignored_build_artifacts:
        base["ignored_build_artifacts"] = ignored_build_artifacts

    # Compile
    compile_entry = _resolve_build_entry(case)
    compile_r = _run_latex(ws, main_tex=compile_entry)
    cr["check_compile"] = compile_r
    build_log = compile_r.get("log", "")
    compile_ok = compile_r.get("passed") is True

    # Ref/label regression
    refcite_r = check_ref_label_regression(build_log)
    cr["check_ref_label_regression"] = refcite_r

    # Forbidden edits
    forbidden_r = check_forbidden_edits(case, patch)
    cr["check_forbidden_edits"] = forbidden_r

    # Diff scope
    scope_r = check_diff_scope(case, patch)
    cr["check_diff_scope"] = scope_r
    cr["check_required_checker_registry"] = {
        "passed": True,
        "score": 1.0,
        "reason": "all required checkers have executable implementations",
    }

    # Sync check (subtype-specific)
    sync_checker_name, sync_checker = _resolve_sync_checker(case)
    if sync_checker:
        sync_r = sync_checker(case, ws, build_log)
    else:
        sync_r = {"passed": None, "score": None,
                  "reason": f"no checker for subtype '{subtype}'"}
    sync_result_key = f"check_{sync_checker_name or subtype}"
    cr[sync_result_key] = sync_r
    if sync_checker_name == "gcs_numeric_claim_sync":
        cr["check_data_consistency"] = sync_r
    elif sync_checker_name == "gcs_reference_chain_sync":
        cr["check_label_ref_sync"] = sync_r
    elif sync_checker_name == "gcs_terminology_macro_sync":
        cr["check_terminology_consistency"] = sync_r
    elif sync_checker_name == "gcs_formal_statement_sync":
        cr["check_formal_scientific_consistency"] = sync_r
        if _collect_data_sync_targets(case):
            cr["check_data_consistency"] = sync_r
    required_unverifiable = _shared_required_checker_unverifiable(cr, required_checkers)
    if required_unverifiable and bool(base.get("apply_success")):
        base.update(dict(sync_success=0.0,
                         consistency_success=0.0, linked_artifact_coverage=0.0,
                         completion=0.0,
                         interaction_cost=1.0, precision_penalty=1.0,
                         total_tokens=0, num_turns=1,
                         actual_modified_lines=0, min_required_lines=0,
                         excess_lines=0, failure_modes=["unverifiable_required_checks"]))
        return _attach_invalid_metadata(
            base,
            valid=False,
            invalid_stage="evaluator",
            invalid_code="unverifiable_required_checks",
            invalid_reasons=["unverifiable_required_checks", *[f"unverifiable:{name}" for name in required_unverifiable]],
            runtime_status_snapshot={
                "prediction_present": True,
                "prediction_status": str(pred.get("status", "") or "").strip().lower(),
                "workspace_source": workspace_source,
                "apply_success": bool(base.get("apply_success")),
                "sync_checker_name": sync_checker_name or subtype,
            },
        )

    # ── New metrics ──────────────────────────────────────────────────────
    interaction_result = compute_interaction_cost(pred)
    interaction_cost = interaction_result["interaction_cost"]

    actual_added, actual_removed = _diff_lines(patch)
    actual_modified_lines = len(actual_added) + len(actual_removed)
    precision_result = compute_precision_penalty(
        case,
        patch,
        actual_modified_lines,
        checker_results=cr,
    )
    precision_result = apply_workspace_precision_penalties(
        precision_result,
        scope_result=scope_r,
        compile_result=compile_r,
        refcite_result=refcite_r,
    )
    precision_penalty = precision_result["precision_penalty"]

    # ── Compute scores ────────────────────────────────────────────────────
    sync_passed = sync_r.get("passed")
    raw_consistency = float(sync_r.get("score", 0.0) if sync_r.get("score") is not None else 0.0)
    raw_coverage = compute_linked_artifact_coverage(case, sync_r)

    # No actual edit landed => report pure task outcome as zero.
    # This avoids fallback-like partial credit under infra/content no-op runs.
    if not base.get("apply_success"):
        consistency_success = 0.0
        linked_artifact_coverage = 0.0
    # Inconclusive sync checks are undecidable outcomes, not partial success.
    elif sync_passed is None:
        consistency_success = 0.0
        linked_artifact_coverage = 0.0
    else:
        consistency_success = raw_consistency
        linked_artifact_coverage = raw_coverage

    completion = compute_completion(
        consistency_success,
        linked_artifact_coverage,
    )
    # Compile is a hard gate for completion in GCS: even if sync-level checks
    # pass, a compile failure means task completion is considered failed.
    if not compile_ok:
        completion = 0.0

    precision_components = precision_result.get("precision_penalty_components", {})
    precision_failure_modes = precision_result.get("precision_penalty_failure_modes", [])

    # Failure modes
    fms = []
    if sync_passed is None:
        fms.append("sync_check_inconclusive")
    elif not sync_passed:
        fms.append("sync_check_failed")
    if (precision_components.get("compile_regression_penalty", 0.0) or 0.0) > 0:
        fms.append("compile_regression")
    if (precision_components.get("forbidden_penalty", 0.0) or 0.0) > 0:
        fms.append("forbidden_region_modified")
    if max(
        precision_components.get("diff_excess_penalty", 0.0) or 0.0,
        precision_components.get("scope_penalty", 0.0) or 0.0,
    ) >= 0.4:
        fms.append("over_rewrite")
    if (precision_components.get("refcite_regression_penalty", 0.0) or 0.0) > 0:
        fms.append("ref_label_regression")
    if (precision_components.get("preserve_sync_penalty", 0.0) or 0.0) > 0:
        fms.append("preserve_target_modified")
    for fm in precision_failure_modes:
        if fm not in fms:
            fms.append(fm)
    if case.get("needs_llm_judge"): fms.append("llm_judge_pending")
    if interaction_result.get("token_record_status") == "not_found":
        fms.append("token_not_found")

    if created_temp_workspace:
        cleanup_workspace_path(ws, keep=keep_workspace)

    invalid_stage: Optional[str] = None
    invalid_code: Optional[str] = None
    invalid_reasons: List[str] = []
    if not bool(base.get("apply_success")):
        invalid_stage = "runner"
        invalid_code = "patch_not_applied"
        invalid_reasons = ["patch_not_applied"]
    elif sync_passed is None:
        invalid_stage = "evaluator"
        invalid_code = "sync_check_inconclusive"
        invalid_reasons = [
            "sync_check_inconclusive",
            str(sync_r.get("reason", "") or "").strip(),
        ]
    critical_rule_application = None
    if invalid_stage is None:
        critical_rule_application = _shared_apply_critical_rules(
            case=case,
            checker_results=cr,
            subtype_spec=GCS_SUBTYPE_SPECS.get(subtype_checker_name),
            difficulty=case.get("difficulty", ""),
            valid=True,
            completion=completion,
            invalid_reasons=[],
            failure_modes=fms,
        )
        completion = critical_rule_application["completion"]
        fms = critical_rule_application["failure_modes"]
        invalid_stage = critical_rule_application["invalid_stage"]
        invalid_code = critical_rule_application["invalid_code"]
        invalid_reasons = critical_rule_application["invalid_reasons"]

    base.update(dict(
        case_context=case,
        patch_text=patch,
        consistency_success=round(consistency_success, 4),
        linked_artifact_coverage=round(linked_artifact_coverage, 4),
        # Backward-compatible aliases for older reports and scripts.
        sync_success=round(consistency_success, 4),
        completion=completion,

        # New metrics
        interaction_cost=interaction_cost,
        total_tokens=interaction_result.get("total_tokens"),
        num_turns=interaction_result.get("num_turns", 1),
        token_record_status=interaction_result.get("token_record_status", "not_found"),
        precision_penalty=precision_penalty,
        actual_modified_lines=actual_modified_lines,
        min_required_lines=precision_result.get("min_required_lines", 0),
        excess_lines=precision_result.get("excess_lines", 0),
        expected_edit_budget=precision_result.get("expected_edit_budget", 0),
        budget_excess_lines=precision_result.get("budget_excess_lines", 0),
        budget_excess_ratio=precision_result.get("budget_excess_ratio", 0.0),
        forbidden_files_touched=precision_result.get("forbidden_files_touched", []),
        precision_penalty_components=precision_components,
        precision_penalty_failure_modes=precision_failure_modes,

        failure_modes=fms,
    ))
    if critical_rule_application is not None:
        base["critical_rules_result"] = critical_rule_application["critical_rules_result"]

    return _attach_invalid_metadata(
        base,
        valid=invalid_stage is None,
        invalid_stage=invalid_stage,
        invalid_code=invalid_code,
        invalid_reasons=invalid_reasons,
        runtime_status_snapshot={
            "prediction_present": True,
            "prediction_status": str(pred.get("status", "") or "").strip().lower(),
            "workspace_source": workspace_source,
            "apply_success": bool(base.get("apply_success")),
            "compile_passed": compile_r.get("passed"),
            "sync_checker_passed": sync_passed,
            "sync_checker_name": sync_checker_name or subtype,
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
    sync_ok = sum(1 for r in scoring_rows if r.get("sync_success", 0) == 1.0)
    comps = [float(r.get("completion")) for r in scoring_rows if r.get("completion") is not None]
    interaction_costs = [float(r.get("interaction_cost")) for r in scoring_rows if r.get("interaction_cost") is not None]
    interaction_costs_all = [float(r.get("interaction_cost")) for r in results if r.get("interaction_cost") is not None]
    total_tokens = [float(r.get("total_tokens")) for r in scoring_rows if r.get("total_tokens") is not None]
    num_turns = [float(r.get("num_turns", 1) or 1) for r in scoring_rows]
    fm_counts: Counter = Counter()
    by_sub = defaultdict(lambda: {"count": 0, "c": [], "ic": []})
    by_diff = defaultdict(lambda: {"count": 0, "c": [], "ic": []})
    by_dim = defaultdict(lambda: {"count": 0, "c": [], "ic": []})
    by_sig = defaultdict(lambda: {"count": 0, "c": [], "ic": []})
    by_repo = defaultdict(lambda: {"count": 0, "c": [], "ic": []})
    for r in scoring_rows:
        for fm in r.get("failure_modes", []):
            fm_counts[fm] += 1
        st = r.get("task_subtype", "?")
        by_sub[st]["count"] += 1
        if r.get("completion") is not None:
            by_sub[st]["c"].append(float(r.get("completion")))

        d = r.get("difficulty", "?")
        by_diff[d]["count"] += 1
        if r.get("completion") is not None:
            by_diff[d]["c"].append(float(r.get("completion")))

        dm = r.get("consistency_dimension", "?")
        by_dim[dm]["count"] += 1
        if r.get("completion") is not None:
            by_dim[dm]["c"].append(float(r.get("completion")))

        sig = r.get("case_signature") or f"{st}|{dm}"
        by_sig[sig]["count"] += 1
        if r.get("completion") is not None:
            by_sig[sig]["c"].append(float(r.get("completion")))

        repo = r.get("source_repo") or "?"
        by_repo[repo]["count"] += 1
        if r.get("completion") is not None:
            by_repo[repo]["c"].append(float(r.get("completion")))

        ic = r.get("interaction_cost")
        if ic is not None:
            ic_float = float(ic)
            by_sub[st]["ic"].append(ic_float)
            by_diff[d]["ic"].append(ic_float)
            by_dim[dm]["ic"].append(ic_float)
            by_sig[sig]["ic"].append(ic_float)
            by_repo[repo]["ic"].append(ic_float)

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

    def macro_avg(grouped: Dict[str, Dict], key: str) -> Optional[float]:
        values = [v.get(key) for v in grouped.values() if v.get(key) is not None]
        return avg(values)

    token_not_found_count = sum(1 for r in scoring_rows if r.get("token_record_status") == "not_found")
    token_not_found_count_all = sum(1 for r in results if r.get("token_record_status") == "not_found")
    by_signature_agg = agg(by_sig)
    by_source_repo_agg = agg(by_repo)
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
        "sync_success_rate": round(sync_ok / n_valid, 4) if n_valid else None,
        "avg_completion": avg(comps),
        "avg_completion_all_cases": avg(comps),
        "avg_interaction_cost": avg(interaction_costs),
        "avg_interaction_cost_all_cases": avg(interaction_costs_all),
        "total_tokens_sum": sum(total_tokens) if total_tokens else None,
        "avg_tokens_per_case": avg(total_tokens),
        "avg_turns_per_case": avg(num_turns),
        "token_not_found_count": token_not_found_count,
        "token_not_found_count_all_cases": token_not_found_count_all,
        "by_subtype": agg(by_sub),
        "by_difficulty": agg(by_diff),
        "by_consistency_dimension": agg(by_dim),
        "by_case_signature": by_signature_agg,
        "by_source_repo": by_source_repo_agg,
        "macro_avg_completion_by_signature": macro_avg(by_signature_agg, "avg_completion"),
        "macro_avg_interaction_cost_by_signature": macro_avg(by_signature_agg, "avg_interaction_cost"),
        "macro_avg_completion_by_source_repo": macro_avg(by_source_repo_agg, "avg_completion"),
        "macro_avg_interaction_cost_by_source_repo": macro_avg(by_source_repo_agg, "avg_interaction_cost"),
        "failure_mode_counts": dict(fm_counts),
    }
    summary.update(_tree_summarize_node_results(results))
    return summary


# ===========================================================================
# CLI
# ===========================================================================

def parse_args():
    p = argparse.ArgumentParser(description="Global Consistency Sync Evaluator",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--cases", default="../dataset/global_consistency_sync/global_consistency_sync_runtime_cases.jsonl")
    p.add_argument("--predictions", default="predictions/global_consistency_sync_predictions.jsonl")
    p.add_argument("--output-dir", default="results")
    p.add_argument("--run-name", default="")
    p.add_argument("--keep-workspace", action="store_true")
    p.add_argument("--case-ids", default="")
    p.add_argument("--verbose", action="store_true")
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
    def _fmt_metric(value):
        try:
            if value is None:
                return "n/a"
            return f"{float(value):.3f}"
        except Exception:
            return "n/a"

    for i, (cid, case) in enumerate(cases.items(), 1):
        logger.info(f"[{i}/{len(cases)}] {cid} ({case.get('task_subtype')} {case.get('difficulty')})")
        pred = preds.get(cid)
        try:
            r = evaluate_case(
                case,
                pred,
                keep_workspace=args.keep_workspace,
            )
        except Exception as exc:
            logger.error(f"[{cid}] Unexpected evaluation error: {exc}", exc_info=args.verbose)
            r = _attach_invalid_metadata(
                {
                    "case_id": cid,
                    "task_subtype": case.get("task_subtype", ""),
                    "consistency_dimension": case.get("consistency_dimension", ""),
                    "difficulty": case.get("difficulty", ""),
                    "source_repo": case.get("source_repo", ""),
                    "case_signature": case.get("case_signature", ""),
                    "apply_success": False,
                    "checker_results": {},
                    "failure_modes": [f"evaluation_exception:{type(exc).__name__}"],
                    "sync_success": 0.0,
                    "consistency_success": 0.0,
                    "linked_artifact_coverage": 0.0,
                    "completion": 0.0,
                    "interaction_cost": 1.0,
                    "precision_penalty": 1.0,
                    "total_tokens": None,
                    "num_turns": 1,
                    "actual_modified_lines": 0,
                    "min_required_lines": 0,
                    "excess_lines": 0,
                    "notes": [f"Evaluation exception: {exc}"],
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
                },
            )
        results.append(r)
        logger.info(
            "  completion=%s  interaction_cost=%s  apply=%s"
            % (
                _fmt_metric(r.get("completion")),
                _fmt_metric(r.get("interaction_cost")),
                "✓" if r.get("apply_success") else "✗",
            )
        )

    eval_path = out_dir / f"global_consistency_sync_eval_results{tag}.json"
    with open(eval_path, "w", encoding="utf-8") as f: json.dump(results, f, indent=2, ensure_ascii=False)

    evaluated_at = datetime.datetime.utcnow().isoformat()+"Z"
    summary = summarize_results(results)
    summary["evaluated_at"] = evaluated_at
    summary["predictions_file"] = str(args.predictions)
    summary["evaluator_version"] = VERSION

    stale_cases: List[str] = []
    stale_reasons: Dict[str, List[str]] = {}
    eval_epoch = datetime.datetime.fromisoformat(evaluated_at[:-1] + "+00:00").timestamp()
    for r in results:
        cid = str(r.get("case_id", "") or "").strip()
        reasons: List[str] = []
        pred_epoch = r.get("prediction_timestamp_epoch")
        if isinstance(pred_epoch, (int, float)) and eval_epoch + 2.0 < float(pred_epoch):
            reasons.append("prediction_newer_than_evaluation")
        pred_eval_meta = r.get("prediction_eval_metadata", {}) or {}
        pred_eval_version = str(pred_eval_meta.get("evaluator_version", "") or "").strip()
        if pred_eval_version and pred_eval_version != VERSION:
            reasons.append(f"prediction_evaluator_version_mismatch:{pred_eval_version}->{VERSION}")
        if reasons and cid:
            stale_cases.append(cid)
            stale_reasons[cid] = reasons

    summary["stale_evaluation"] = len(stale_cases) > 0
    summary["stale_case_count"] = len(stale_cases)
    summary["stale_cases"] = stale_cases
    summary["stale_eval_reasons"] = stale_reasons
    sum_path = out_dir / f"global_consistency_sync_summary{tag}.json"
    with open(sum_path, "w", encoding="utf-8") as f: json.dump(summary, f, indent=2, ensure_ascii=False)

    logger.info(f"Results: {eval_path}")
    logger.info(f"Summary: {sum_path}")
    apply_rate_text = "n/a" if summary.get("apply_rate") is None else f"{float(summary['apply_rate']):.1%}"
    logger.info(f"  apply_rate={apply_rate_text}  avg_completion={_fmt_float(summary.get('avg_completion'))}")
    logger.info("Done.")


if __name__ == "__main__":
    main()
