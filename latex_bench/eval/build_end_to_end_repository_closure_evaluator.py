#!/usr/bin/env python3
"""Evaluate E2E submission-readiness cases with the paper's Completion tree.

The released E2E cases are read-only submission-readiness reviews migrated from
Project Understanding.  This adapter reuses the PU subtype and checkers for
the underlying evidence, then evaluates those results with the independent
four-branch E2E Completion tree described in the paper.
"""

from __future__ import annotations

import copy
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, Optional

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from latex_bench.eval import build_project_understanding_evaluator as pu
from latex_bench.eval.completion_tree import (
    binary_leaf as _tree_binary_leaf,
    derived_leaf as _tree_derived_leaf,
    finalize_with_completion_tree as _tree_finalize_result,
)


TASK_FAMILY = "end_to_end_repository_closure"
E2E_SUBTYPE = "e2e_submission_readiness_review"
PU_SUBTYPE = "pu_submission_readiness_review"
COMPLETION_TREE_ID = "e2e_submission_readiness_v1"
PU_COMPLETION_TREE_ID = "pu_default_v1"

_evaluate_pu_case = pu.evaluate_case


def _normalized_case(case: Mapping[str, Any]) -> Dict[str, Any]:
    normalized = copy.deepcopy(dict(case))
    if str(normalized.get("task_subtype") or E2E_SUBTYPE) == E2E_SUBTYPE:
        normalized["task_subtype"] = PU_SUBTYPE
        if isinstance(normalized.get("task_subtypes"), list):
            normalized["task_subtypes"] = [
                PU_SUBTYPE if value == E2E_SUBTYPE else value
                for value in normalized["task_subtypes"]
            ]
    # The PU evaluator needs its own tree while it produces the checker
    # evidence that is remapped into the E2E tree below.
    normalized["completion_tree_id"] = PU_COMPLETION_TREE_ID
    return normalized


_LEAF_KEYWORDS = {
    "run_expected_artifact": (
        "build",
        "compile",
        "artifact",
        "latexmk",
        "pdflatex",
        "pdf",
    ),
    "run_diagnostics_resolved": (
        "diagnostic",
        "warning",
        "error",
        "log",
        "citation",
        "reference",
        "undefined",
    ),
    "run_stable_build": (
        "build",
        "compile",
        "converge",
        "stable",
        "rerun",
        "pass",
    ),
    "sync_source_render_agree": (
        "render",
        "rendered",
        "layout",
        "caption",
        "figure",
        "table",
    ),
    "sync_references_metadata": (
        "consisten",
        "contradict",
        "conflict",
        "mismatch",
        "citation",
        "reference",
        "metadata",
        "count",
    ),
    "sync_stale_carriers_cleared": (
        "stale",
        "residue",
        "placeholder",
        "todo",
        "draft",
        "old",
        "outdated",
    ),
    "delivery_venue_footer": (
        "venue",
        "template",
        "style",
        "mode",
        "header",
        "footer",
        "review",
        "preprint",
        "final",
    ),
    "delivery_sections_keywords": (
        "section",
        "keyword",
        "frontmatter",
        "front matter",
        "checklist",
        "reporting",
        "reproducib",
    ),
    "delivery_anonymity_privacy": (
        "anonym",
        "identity",
        "author",
        "affiliation",
        "email",
        "privacy",
        "deanonym",
    ),
    "delivery_pdf_integrity_layout": (
        "pdf",
        "render",
        "layout",
        "overfull",
        "overflow",
        "margin",
        "spacing",
        "clipping",
    ),
    "delivery_local_artifacts": (
        "source package",
        "package",
        "artifact",
        "file",
        "submission",
        "supplement",
    ),
    "preservation_protected_units": (
        "protected",
        "semantic",
        "claim",
        "content",
        "delete",
        "delet",
    ),
    "preservation_unrelated_structure": (
        "unrelated",
        "reference",
        "citation",
        "structure",
        "regression",
    ),
    "preservation_authorized_scope": (
        "scope",
        "authorized",
        "unauthorized",
        "forbidden",
        "outside",
        "edit",
        "change",
    ),
    "preservation_no_generated_artifacts": (
        "temporary",
        "generated",
        "build artifact",
        "residue",
        "placeholder",
        "todo",
        "draft",
    ),
}


def _text_for_defect(defect: Mapping[str, Any]) -> str:
    return " ".join(
        str(defect.get(key) or "").lower()
        for key in ("defect_id", "category", "summary", "source_mechanism")
    )


def _defect_labels(case: Mapping[str, Any]) -> list[tuple[str, str]]:
    gold = pu._submission_readiness_gold(dict(case))
    defects = pu._submission_manifest_review_defects(dict(case), gold)
    labels: list[tuple[str, str]] = []
    for defect in defects:
        label = pu._submission_review_defect_label(defect)
        labels.append((label, _text_for_defect(defect)))
    must_find = gold.get("must_find_issues")
    if isinstance(must_find, list):
        for issue in must_find:
            if isinstance(issue, Mapping):
                labels.append(
                    (
                        pu._submission_issue_missing_label(dict(issue)),
                        _text_for_defect(issue),
                    )
                )
    return labels


def _checker_score(
    checker_results: Mapping[str, Any],
    checker_name: str,
    *,
    default: float = 0.0,
) -> float:
    row = checker_results.get(checker_name)
    if not isinstance(row, Mapping):
        return default
    try:
        value = float(row.get("score", default))
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, value))


def _leaf_result(
    leaf_id: str,
    score: float,
    *,
    reason: str,
    checker_name: str,
) -> Dict[str, Any]:
    return _tree_derived_leaf(
        score,
        passed=score >= 1.0,
        reason=reason,
        checker_name=checker_name,
    )


def _e2e_leaf_results(
    case: Mapping[str, Any],
    result: Mapping[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """Map PU checker evidence to the paper's 15 E2E obligations.

    When a case has a routed objective defect, the corresponding leaf reflects
    defect coverage and evidence grounding.  Otherwise it uses the overall
    contract score as a proxy for the obligation.  This keeps the E2E tree
    honest for the released read-only cases: a build obligation is not
    fabricated from an absent build trace.
    """

    checker_results = result.get("checker_results")
    if not isinstance(checker_results, Mapping):
        checker_results = {}
    primary = _checker_score(checker_results, "check_primary")
    completeness = _checker_score(checker_results, "check_completeness")
    grounding = _checker_score(checker_results, "check_grounding_verifier")
    answer_schema = _checker_score(checker_results, "check_output_schema")
    llm_judge = checker_results.get("llm_judge")
    llm_score = (
        _checker_score(checker_results, "llm_judge", default=primary)
        if isinstance(llm_judge, Mapping)
        and not bool(llm_judge.get("skipped"))
        and isinstance(llm_judge.get("score"), (int, float))
        else primary
    )
    answer_present = bool(result.get("answer_present"))
    repo_unchanged = not bool(result.get("workspace_diff_present", False))
    base = min(llm_score, completeness, answer_schema) if answer_present else 0.0

    missing = set()
    primary_result = checker_results.get("check_primary", {})
    if not isinstance(primary_result, Mapping):
        primary_result = {}
    missing.update(
        str(value)
        for key in ("missing_review_defects", "missing_issues")
        for value in (primary_result.get(key) or [])
    )

    routed = {leaf_id: [] for leaf_id in _LEAF_KEYWORDS}
    gold = pu._submission_readiness_gold(dict(case))
    assigned = {
        pu._submission_review_defect_label(defect): defect["scoring_leaves"]
        for defect in pu._submission_manifest_review_defects(dict(case), gold)
        if "scoring_leaves" in defect
    }
    if assigned and primary_result.get("readiness_matches") and not primary_result.get("forbidden_hits"):
        # These cases declare where each finding is scored. Do not spread a
        # missed finding to unrelated leaves via the aggregate judge score.
        base = min(completeness, answer_schema) if answer_present else 0.0
    for label, text in _defect_labels(case):
        for leaf_id, keywords in _LEAF_KEYWORDS.items():
            if leaf_id in assigned.get(label, ()) or (
                label not in assigned and any(keyword in text for keyword in keywords)
            ):
                routed[leaf_id].append(label)

    leaves: Dict[str, Dict[str, Any]] = {}
    for leaf_id, labels in routed.items():
        if labels:
            covered = sum(1 for label in labels if label not in missing)
            coverage = covered / len(labels)
            score = min(base, grounding, coverage)
            reason = (
                f"applicable_defects={len(labels)}; "
                f"covered={covered}; grounding={grounding:.3f}"
            )
        else:
            score = base
            reason = f"no_case_defect_routed; contract_proxy={base:.3f}"
        leaves[leaf_id] = _leaf_result(
            leaf_id,
            score,
            reason=reason,
            checker_name="check_primary",
        )

    # These leaves have direct evidence from the evaluator's PDF inspection.
    # An audit of a defective paper can earn full credit if it correctly finds
    # the defects. The image-grounded judgment directly scores these leaves.
    for leaf_id, checker_name in {
        "delivery_pdf_integrity_layout": "submission_pdf_integrity_layout",
        "sync_source_render_agree": "submission_source_render_agree",
        "delivery_venue_footer": "submission_venue_footer",
        "delivery_anonymity_privacy": "submission_anonymity_privacy",
        "run_expected_artifact": "submission_build_review",
        "run_diagnostics_resolved": "submission_build_review",
        "run_stable_build": "submission_build_review",
    }.items():
        if checker_name in checker_results:
            judge = checker_results[checker_name]
            required = [label for label in routed[leaf_id] if label in assigned]
            coverage = sum(label not in missing for label in required) / len(required) if required else 1.0
            score = min(float(judge["score"]), coverage)
            reason = judge["reason"]
            if coverage < 1.0:
                reason += " Required findings missed: " + ", ".join(label for label in required if label in missing)
            leaves[leaf_id] = _tree_derived_leaf(
                score, passed=score >= 1.0, reason=reason,
                checker_name=checker_name, source="llm_judge",
            )
            leaves[leaf_id]["evidence_refs"] = judge.get("evidence_refs", [])
        elif leaf_id in {"delivery_pdf_integrity_layout", "sync_source_render_agree"}:
            # Source-only cases and failed builds have no page evidence to score.
            leaves.pop(leaf_id, None)

    preservation_scores = {
        "preservation_protected_units": repo_unchanged,
        "preservation_unrelated_structure": min(
            1.0, 1.0 - float(result.get("precision_penalty", 0.0) or 0.0)
        ),
        "preservation_authorized_scope": repo_unchanged,
        "preservation_no_generated_artifacts": repo_unchanged,
    }
    for leaf_id, score in preservation_scores.items():
        leaves[leaf_id] = _leaf_result(
            leaf_id,
            float(score),
            reason=(
                "read-only workspace unchanged"
                if repo_unchanged
                else "workspace diff detected in read-only E2E case"
            ),
            checker_name="repo_unchanged",
        )
    leaves["answer_present"] = _tree_binary_leaf(
        answer_present,
        reason="prediction answer presence",
        checker_name="answer_present",
    )
    leaves["output_schema_valid"] = _tree_derived_leaf(
        answer_schema,
        passed=answer_schema >= 1.0,
        reason="PU output-schema checker",
        checker_name="check_output_schema",
    )
    return leaves


def evaluate_case(
    case: Dict[str, Any], pred: Optional[Dict[str, Any]], **kwargs: Any
) -> Dict[str, Any]:
    """Run PU checkers, then score the result with the E2E Completion tree."""

    original_subtype = str(case.get("task_subtype") or E2E_SUBTYPE)
    result = dict(_evaluate_pu_case(_normalized_case(case), pred, **kwargs))
    result["task_family"] = TASK_FAMILY
    result["task_subtype"] = original_subtype
    result["raw_task_subtype"] = original_subtype
    if result.get("scoring_eligible", True) is not False and result.get("valid", True):
        _tree_finalize_result(
            result,
            tree_id=COMPLETION_TREE_ID,
            leaf_results=_e2e_leaf_results(case, result),
            legacy_debug_fields=(
                "answer_correctness",
                "completeness",
                "factual_grounding",
                "llm_semantic_completion",
                "completion_breakdown",
                "completion_fallback_report",
            ),
            deprecated_metric_fields=("precision_penalty",),
        )
        result = pu._apply_pu_critical_actions_to_completion_tree(result)
    else:
        result["completion_tree_id"] = COMPLETION_TREE_ID
    return result


def configure() -> None:
    pu.EVALUATOR_TASK_FAMILY = TASK_FAMILY
    pu.EVALUATOR_OUTPUT_STEM = TASK_FAMILY
    pu.EVALUATOR_DISPLAY_NAME = "End-to-End Repository Closure Evaluator"
    pu.DEFAULT_CASES_PATH = str(
        pu.PROJECT_ROOT
        / "dataset/end_to_end_repository_closure/end_to_end_repository_closure_runtime_cases.jsonl"
    )
    pu.DEFAULT_PREDICTIONS_PATH = (
        "predictions/end_to_end_repository_closure_predictions.jsonl"
    )
    pu.evaluate_case = evaluate_case


def main() -> None:
    configure()
    pu.main()


if __name__ == "__main__":
    main()
