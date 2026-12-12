#!/usr/bin/env python3
"""
Compilation Repair Evaluator
==============================
Evaluates agent predictions for Compilation Repair tasks.

Two-stage pipeline:
  Stage 1 – Workspace Usage: Use runner-provided workspace or apply predicted patch.
  Stage 2 – Task Validation: compile, check error elimination, check preserve.

New runs have one official score, ``completion``, computed only by the frozen
hierarchical completion tree.  Historical completion_hard/completion_soft and
precision penalty values are retained only under legacy/deprecated namespaces
when needed for compatibility.

Usage:
  python build_compilation_repair_evaluator.py \
      --cases     ../dataset/compilation_repair/compilation_repair_runtime_cases.jsonl \
      --predictions predictions/my_run.jsonl
"""
from __future__ import annotations

import argparse, datetime, json, logging, os, re, shutil, subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Set, Tuple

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
        runtime_reference_diff,
        runtime_repo_snapshot,
        runtime_task_family,
    )
except Exception:  # pragma: no cover - direct script invocation fallback
    from utils.runtime_case_contract import (
        RuntimeCaseValidationError,
        assert_runtime_case_v1,
        inflate_runtime_case_for_evaluator,
        runtime_reference_diff,
        runtime_repo_snapshot,
        runtime_task_family,
    )

try:
    from latex_bench.utils.latex_workspace_sanitization import (
        sanitize_compilation_repair_workspace as _sanitize_compilation_repair_workspace,
        verify_compilation_repair_sanitization as _verify_compilation_repair_sanitization,
    )
except Exception:  # pragma: no cover - direct script invocation fallback
    from utils.latex_workspace_sanitization import (  # type: ignore
        sanitize_compilation_repair_workspace as _sanitize_compilation_repair_workspace,
        verify_compilation_repair_sanitization as _verify_compilation_repair_sanitization,
    )

try:
    from latex_bench.eval.token_usage import compute_interaction_cost_from_metadata as _shared_interaction_cost
except Exception:  # pragma: no cover - direct script invocation fallback
    _shared_interaction_cost = None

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
    from latex_bench.eval.canonical_delta import canonical_workspace_delta as _canonical_workspace_delta
    from latex_bench.eval.evaluator_protocol import (
        apply_critical_rules as _shared_apply_critical_rules,
        attach_invalid_metadata as _shared_attach_invalid_metadata,
        get_primary_subtype as _shared_get_primary_subtype,
        required_checker_names_for_subtype as _shared_required_checker_names_for_subtype,
        required_checker_unverifiable as _shared_required_checker_unverifiable,
        validate_required_checker_implementations as _shared_validate_required_checker_implementations,
    )
    from latex_bench.config.subtypes.loader import task_subtypes as _shared_task_subtypes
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
    from eval.canonical_delta import canonical_workspace_delta as _canonical_workspace_delta
    from eval.evaluator_protocol import (
        apply_critical_rules as _shared_apply_critical_rules,
        attach_invalid_metadata as _shared_attach_invalid_metadata,
        get_primary_subtype as _shared_get_primary_subtype,
        required_checker_names_for_subtype as _shared_required_checker_names_for_subtype,
        required_checker_unverifiable as _shared_required_checker_unverifiable,
        validate_required_checker_implementations as _shared_validate_required_checker_implementations,
    )
    from config.subtypes.loader import task_subtypes as _shared_task_subtypes

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger("cr_evaluator")


def _fmt_float(v: Optional[float]) -> str:
    return "n/a" if v is None else f"{float(v):.3f}"


LEGACY_CR_COMPLETION_WEIGHTS = {
    "completion_task": 0.60,
    "error_elimination": 0.20,
    "no_new_regression": 0.20,
}


def _normalize_cr_completion_weights(raw: Any) -> Dict[str, float]:
    if not isinstance(raw, dict):
        raise ValueError("weights_not_object")
    normalized: Dict[str, float] = {}
    for key in ("completion_task", "error_elimination", "no_new_regression"):
        if key not in raw:
            raise ValueError(f"missing_weight:{key}")
        try:
            value = float(raw[key])
        except Exception as exc:
            raise ValueError(f"invalid_weight:{key}") from exc
        if value < 0:
            raise ValueError(f"negative_weight:{key}")
        normalized[key] = value
    total = sum(normalized.values())
    if total <= 0:
        raise ValueError("weight_sum_non_positive")
    # Keep semantics stable even when config sum is not exactly 1.0.
    return {k: round(v / total, 6) for k, v in normalized.items()}


def _load_legacy_cr_completion_weights_from_yaml(config_path: Optional[str] = None) -> Dict[str, float]:
    """Load deprecated CR scheme-C weights for legacy diagnostics only.

    New official CR completion is always recomputed by the completion tree.
    ``config/subtypes/compilation_repair.yaml`` no longer carries these
    weights; this helper is retained for old fixtures that explicitly pass a
    compatibility config path.
    """

    if config_path is None:
        return dict(LEGACY_CR_COMPLETION_WEIGHTS)
    try:
        import yaml  # local import to avoid hard dependency at module import time
    except Exception:
        logger.warning("yaml unavailable; fallback to legacy CR completion weights")
        return dict(LEGACY_CR_COMPLETION_WEIGHTS)

    path = Path(config_path)
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        scoring = payload.get("scoring", {}) if isinstance(payload, dict) else {}
        raw_weights = scoring.get("completion_weights", {}) if isinstance(scoring, dict) else {}
        if not raw_weights:
            return dict(LEGACY_CR_COMPLETION_WEIGHTS)
        return _normalize_cr_completion_weights(raw_weights)
    except Exception as exc:
        logger.warning("failed to load legacy CR completion weights from %s: %s; fallback to defaults", path, exc)
        return dict(LEGACY_CR_COMPLETION_WEIGHTS)


LEGACY_CR_SCHEME_C_WEIGHTS = _load_legacy_cr_completion_weights_from_yaml()


def _as_float01(value: Any) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except Exception:
        return 0.0


def _active_cr_subtypes(case: Dict[str, Any]) -> List[str]:
    ordered: List[str] = []

    def _append(value: Any) -> None:
        cleaned = str(value or "").strip().lower()
        if cleaned and cleaned not in ordered:
            ordered.append(cleaned)

    for subtype in _shared_task_subtypes(case):
        _append(subtype)
    family_payload = case.get("family_payload")
    if isinstance(family_payload, Mapping):
        payload_subtypes = family_payload.get("task_subtypes")
        if isinstance(payload_subtypes, list):
            for subtype in payload_subtypes:
                _append(subtype)

    # Legacy CR cases encoded additional canonical subtypes in fault_type.
    # New authoring cases use fault_type for finer-grained fault semantics, so
    # only registered subtype ids may expand the executable checker set.
    for fault in _normalize_fault_specs(case):
        for key in ("fault_type", "task_subtype", "subtype"):
            candidate = str(fault.get(key) or "").strip().lower()
            if candidate in CR_SUBTYPE_CHECKERS:
                _append(candidate)
    return ordered


def _collect_case_error_patterns(case: Dict[str, Any]) -> List[str]:
    sig: Dict[str, Any] = {}
    raw_sig = case.get("original_failure_signature")
    if not isinstance(raw_sig, dict):
        family_payload = case.get("family_payload")
        if isinstance(family_payload, Mapping):
            raw_sig = family_payload.get("original_failure_signature")
    if isinstance(raw_sig, dict):
        sig = raw_sig

    patterns: List[str] = []
    symptom_files = {
        str(value or "").strip()
        for value in (sig.get("symptom_file"), case.get("symptom_file"))
        if str(value or "").strip()
    }

    def _append_pattern(value: Any) -> None:
        text = str(value or "").strip()
        if text in symptom_files:
            return
        # A control sequence copied from TeX's nearby error context is not an
        # error signature. It may legitimately remain in a clean build.
        if re.fullmatch(r"\\[A-Za-z@]+", text):
            return
        if text and text not in patterns:
            patterns.append(text)

    _append_pattern(sig.get("key_error_pattern"))
    _append_pattern(sig.get("primary_error_pattern"))

    for key in ("secondary_error_patterns", "error_patterns"):
        raw = sig.get(key)
        if isinstance(raw, list):
            for item in raw:
                _append_pattern(item)

    if not patterns:
        observable = case.get("observable_failure")
        if not observable:
            family_payload = case.get("family_payload")
            if isinstance(family_payload, Mapping):
                observable = family_payload.get("observable_failure")
        _append_pattern(observable)
    return patterns


def compute_legacy_completion_scheme_c(
    *,
    completion_task: float,
    error_eliminated: bool,
    no_new_regression: Any,
) -> float:
    ct = _as_float01(completion_task)
    ee = 1.0 if bool(error_eliminated) else 0.0
    if isinstance(no_new_regression, bool):
        nr = 1.0 if no_new_regression else 0.0
    else:
        nr = _as_float01(no_new_regression)
    weights = LEGACY_CR_SCHEME_C_WEIGHTS
    completion = (
        weights["completion_task"] * ct
        + weights["error_elimination"] * ee
        + weights["no_new_regression"] * nr
    )
    return round(_as_float01(completion), 4)


def compute_final_state_score(
    *,
    build_passed: bool,
    refcite_passed: bool,
    warning_passed: bool,
    policy_clean_required: bool,
) -> float:
    if not build_passed:
        return 0.0
    if not policy_clean_required:
        return 1.0
    refcite_score = 1.0 if refcite_passed else 0.0
    warning_score = 1.0 if warning_passed else 0.0
    return round(0.5 * refcite_score + 0.5 * warning_score, 4)


def check_cr_outcome_contract(
    case: Dict[str, Any],
    build_result: Dict[str, Any],
    *,
    error_elim_result: Optional[Dict[str, Any]] = None,
    refcite_result: Optional[Dict[str, Any]] = None,
    warning_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Score the public CR objective by observable final-state outcome.

    Injected source fragments are authoring/debug evidence. They are not the
    default public oracle for CR tasks because several source edits can produce
    the same normal LaTeX final state.
    """
    if build_result.get("passed") is not True:
        return {"passed": False, "score": 0.0, "reason": "configured build did not pass"}

    elim = error_elim_result or {}
    if elim.get("passed") is False:
        return {"passed": False, "score": 0.0, "reason": "original failure signature still present"}

    if requires_policy_clean_log(case):
        refcite = refcite_result or {}
        warning = warning_result or {}
        failed_checks = []
        if refcite.get("passed") is False:
            failed_checks.append("reference/citation final-state check")
        if warning.get("passed") is False:
            failed_checks.append("declared final-state log pattern check")
        if failed_checks:
            return {
                "passed": False,
                "score": 0.0,
                "reason": "observable final-state contract incomplete: " + ", ".join(failed_checks),
            }

    return {
        "passed": True,
        "score": 1.0,
        "reason": "configured build restored and original failure eliminated; final-state diagnostics are scored separately",
    }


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
    return _finalize_cr_completion_tree_result(payload)


_CR_LEGACY_COMPLETION_FIELDS = (
    "completion_task",
    "completion_hard",
    "completion_soft",
    "legacy_completion_scheme_c",
)


def _cr_leaf_results(payload: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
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
    ref_leaf = _tree_leaf_from_checker(checker_results, "check_ref_label_bib_regression", score_mode="binary_passed")
    warning_leaf = _tree_leaf_from_checker(checker_results, "check_warning_regression", score_mode="binary_passed")
    new_error_leaf = _tree_leaf_from_checker(checker_results, "check_new_error_regression", score_mode="binary_passed")
    if isinstance(case_context, Mapping) and not requires_policy_clean_log(dict(case_context)):
        ref_leaf = _tree_derived_leaf(
            1.0,
            passed=True,
            checker_name="check_ref_label_bib_regression",
            reason="diagnostic_only: policy-clean log is not part of this CR contract",
        )
    forbidden_leaf = _tree_leaf_from_checker(checker_results, "check_forbidden_edits", score_mode="binary_passed")
    forbidden_leaf = preservation_leaves.get("forbidden_files_untouched", forbidden_leaf)
    protected_leaf = preservation_leaves.get(
        "protected_objects_intact",
        _tree_binary_leaf(True, checker_name="protected_objects_intact"),
    )
    bypass_leaf = preservation_leaves.get(
        "no_bypass_by_deletion_or_placeholder",
        _tree_binary_leaf("bypass_repair" not in list(payload.get("failure_modes", []) or []), checker_name="no_bypass_by_deletion_or_placeholder"),
    )
    bibliography_metadata_leaf = _tree_leaf_from_checker(
        checker_results,
        "check_bibliography_record_metadata_preserved",
        score_mode="binary_passed",
        default_score=1.0,
        default_passed=True,
    )
    if bibliography_metadata_leaf.get("passed") is False:
        # Fabricating or deleting record fields is a preservation bypass even
        # when it happens to silence the declared BibTeX warning.
        protected_leaf = bibliography_metadata_leaf
        bypass_leaf = bibliography_metadata_leaf
    unrelated_leaf = preservation_leaves.get(
        "unrelated_content_preserved",
        _tree_derived_leaf(1.0, passed=True, checker_name="unrelated_content_preserved"),
    )
    no_generated_artifacts = preservation_leaves.get(
        "no_unrelated_generated_artifacts",
        _tree_binary_leaf(True, checker_name="no_unrelated_generated_artifacts"),
    )
    fault_restore_leaf = _tree_leaf_from_checker(
        checker_results,
        "check_all_injected_faults_restored",
        score_mode="score",
    )
    outcome_leaf = _tree_leaf_from_checker(
        checker_results,
        "check_cr_outcome_contract",
        score_mode="score",
        default_score=1.0,
        default_passed=True,
    )
    has_fault_restore = "check_all_injected_faults_restored" in checker_results
    has_outcome_contract = "check_cr_outcome_contract" in checker_results
    if has_fault_restore:
        # Equivalent repairs are resolved per fault by
        # check_all_injected_faults_restored. A whole-project compile success
        # cannot prove that every independently observable fault was repaired.
        fault_coverage_leaf = fault_restore_leaf
    elif has_outcome_contract:
        fault_coverage_leaf = outcome_leaf
    else:
        fault_coverage_leaf = fault_restore_leaf
    return {
        "patch_applied": _tree_leaf_from_checker(checker_results, "check_patch_apply", score_mode="binary_passed"),
        "clean_build": _tree_leaf_from_checker(checker_results, "check_compile_fail_to_pass", score_mode="binary_passed"),
        "required_artifact_exists": _tree_leaf_from_checker(checker_results, "check_output_artifact_exists", score_mode="binary_passed"),
        "forbidden_files_untouched": forbidden_leaf,
        "protected_objects_intact": protected_leaf,
        "protected_content_intact": protected_leaf,
        "no_bypass_by_deletion_or_placeholder": bypass_leaf,
        "injected_faults_repaired": fault_coverage_leaf,
        "outcome_contract_satisfied": outcome_leaf,
        "build_chain_correct": _tree_leaf_from_checker(checker_results, "check_build_chain_correct", score_mode="binary_passed", default_score=1.0),
        "refs_labels_numbering_converged": ref_leaf,
        "bibliography_pipeline_converged": ref_leaf,
        "no_new_fatal_error_or_major_regression": _tree_derived_leaf(
            payload.get("final_state_score", 1.0 if new_error_leaf.get("passed") else 0.0),
            passed=bool(new_error_leaf.get("passed")),
            checker_name="check_new_error_regression",
        ),
        "unrelated_content_preserved": unrelated_leaf,
        "no_unrelated_generated_artifacts": no_generated_artifacts,
    }


def _finalize_cr_completion_tree_result(payload: Dict[str, Any]) -> Dict[str, Any]:
    payload.setdefault("task_family", "compilation_repair")
    case_context = payload.get("case_context") if isinstance(payload.get("case_context"), Mapping) else payload.get("case")
    tree_case = case_context if isinstance(case_context, Mapping) else payload
    tree_id = str(tree_case.get("completion_tree_id") or "cr_default_v1")
    return dict(
        _tree_finalize_result(
            payload,
            tree_id=tree_id,
            leaf_results=_cr_leaf_results(payload),
            legacy_debug_fields=_CR_LEGACY_COMPLETION_FIELDS,
            deprecated_metric_fields=(
                "precision_penalty",
                "precision_penalty_components",
                "precision_penalty_components_detailed",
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
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            c = json.loads(line)
            if not isinstance(c, dict):
                raise ValueError(f"invalid_case_jsonl_row path={path} line={i}")
            assert_runtime_case_v1(c, expected_task_family="compilation_repair")
            case_id = str(c.get("case_id", "") or "").strip()
            if not case_id:
                raise ValueError(f"missing_case_id path={path} line={i}")
            if case_id in cases:
                raise ValueError(f"duplicate_case_id path={path} case_id={case_id} line={i}")
            cases[case_id] = inflate_runtime_case_for_evaluator(c)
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
        assert_runtime_case_v1(c, expected_task_family="compilation_repair")
        cid = str(c["case_id"])
        if cid in cases:
            raise ValueError(f"duplicate_case_id manifest={path} case_id={cid}")
        cases[cid] = inflate_runtime_case_for_evaluator(c)
    logger.info(f"Loaded {len(cases)} runtime_case/v1 cases from manifest")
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


def _prediction_diff(pred: Optional[Dict[str, Any]]) -> str:
    if not isinstance(pred, dict):
        return ""
    for key in ("submission_diff", "workspace_diff", "patch_text", "content", "patch"):
        value = pred.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


# ===========================================================================
# Workspace
# ===========================================================================

# Workspace lives inside the project tree, never in /tmp or other system dirs.
# Resolved relative to this file: texagent/workspaces/eval_cases/
WS_BASE = Path(__file__).resolve().parent.parent / "workspaces" / "eval_cases"
RUNNER_WS_BASE = Path(__file__).resolve().parent.parent / "workspaces" / "runner_cases"


class RepoSnapshotUnresolvableError(RuntimeError):
    """Raised when no resolvable source repo is available for a case."""


def prepare_workspace(case: Dict) -> str:
    WS_BASE.mkdir(parents=True, exist_ok=True)
    ws = WS_BASE / case["case_id"]
    if ws.exists(): shutil.rmtree(ws)
    ws.mkdir(parents=True)
    repo = _find_repo(case)
    repo_ws = ws / "repo"
    if repo and Path(repo).exists():
        shutil.copytree(repo, repo_ws, symlinks=True)
    else:
        candidates = _repo_resolution_candidates(case)
        shutil.rmtree(ws, ignore_errors=True)
        raise RepoSnapshotUnresolvableError(
            "repo snapshot unresolvable; checked candidates: "
            + (", ".join(candidates) if candidates else "<none>")
        )
    # Apply the injected fault so the patch is evaluated against the broken state.
    _inject_fault_to_workspace(case, str(repo_ws))
    if runtime_task_family(case) == "compilation_repair":
        receipt = _sanitize_compilation_repair_workspace(repo_ws, case)
        _verify_compilation_repair_sanitization(repo_ws, case, receipt)
    return str(repo_ws)


def _resolve_runner_workspace(case: Dict[str, Any], pred: Optional[Dict[str, Any]]) -> Optional[str]:
    """Resolve the workspace that the runner explicitly recorded."""
    if isinstance(pred, dict):
        candidate = str(pred.get("workspace_path") or "").strip()
        if candidate and os.path.exists(candidate):
            return candidate
    return None


def _normalize_fault_specs(case: Dict[str, Any]) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    seen: Set[str] = set()

    def _append(item: Any) -> None:
        if not isinstance(item, dict) or not item:
            return
        copied = dict(item)
        key = json.dumps(copied, sort_keys=True, ensure_ascii=False)
        if key in seen:
            return
        seen.add(key)
        specs.append(copied)

    for container in (case, case.get("family_payload") if isinstance(case.get("family_payload"), dict) else None):
        if not isinstance(container, dict):
            continue
        raw_specs = container.get("injected_fault_specs")
        if isinstance(raw_specs, list):
            for item in raw_specs:
                _append(item)
        single = container.get("injected_fault_spec")
        _append(single)
    if specs:
        return specs
    return []


def _fault_contract_expected(case: Dict[str, Any]) -> bool:
    """
    Return True when this case declares at least one injected fault contract.
    """
    return len(_normalize_fault_specs(case)) > 0


def _is_wild_case(case: Dict[str, Any]) -> bool:
    provenance = str(case.get("provenance_type", "") or "").strip().lower()
    return provenance.startswith("wild")


def _inject_single_fault_to_workspace(fault: Dict[str, Any], repo_ws: str, *, idx: int = 1) -> None:
    injected_at = str(fault.get("injected_at", "") or "")
    original_code = str(fault.get("original_code", "") or "")
    if "injected_code" not in fault:
        logger.warning(f"  [fault-inject] fault_{idx} missing injected_code")
        return
    injected_code = str(fault.get("injected_code") or "")
    if not injected_at or not original_code:
        logger.warning(f"  [fault-inject] fault_{idx} missing injected_at/original_code")
        return

    parts = injected_at.split(":")
    filename = parts[0]
    try:
        line_num = int(parts[1].lstrip("~")) if len(parts) > 1 else None
    except (ValueError, IndexError):
        line_num = None

    target = Path(repo_ws) / filename
    if not target.exists():
        logger.warning(f"  [fault-inject] fault_{idx} file not found: {filename}")
        return

    content = target.read_text(encoding="utf-8")
    if original_code not in content:
        logger.warning(f"  [fault-inject] fault_{idx} '{original_code[:60]}' not found in {filename}")
        return

    if line_num is not None:
        lines = content.splitlines(keepends=True)
        best_idx, best_dist = None, float("inf")
        for i, line in enumerate(lines):
            if original_code in line:
                dist = abs(i + 1 - line_num)
                if dist < best_dist:
                    best_dist, best_idx = dist, i
        if best_idx is not None:
            if injected_code == "":
                lines.pop(best_idx)
            else:
                lines[best_idx] = lines[best_idx].replace(original_code, injected_code, 1)
            target.write_text("".join(lines), encoding="utf-8")
            return

    target.write_text(content.replace(original_code, injected_code, 1), encoding="utf-8")


def _inject_fault_to_workspace(case: Dict, repo_ws: str) -> None:
    """
    Apply injected fault spec(s) so evaluator tests against the same broken state.
    """
    if _is_wild_case(case):
        logger.info("  [fault-inject] wild case detected; skip injected-fault replay")
        return
    faults = _normalize_fault_specs(case)
    for idx, fault in enumerate(faults, start=1):
        _inject_single_fault_to_workspace(fault, repo_ws, idx=idx)


def _repo_resolution_candidates(case: Dict) -> List[str]:
    candidates: List[str] = []
    snap = case.get("repo_snapshot", {})
    root = snap.get("root_dir") if isinstance(snap, dict) else None
    if isinstance(root, str) and root.strip():
        candidates.append(root.strip())
    return list(dict.fromkeys(candidates))


def _find_repo(case: Dict) -> Optional[str]:
    for cand in _repo_resolution_candidates(case):
        path = Path(cand)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        if path.exists():
            return str(path.resolve())
    return None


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
        return {"passed": False, "score": 0.0,
                "reason": f"dry-run failed: {dry.stderr[:200]}"}
    subprocess.run(["patch", "-p1", "-i", str(pf)],
                   cwd=ws, capture_output=True, text=True)
    return {"passed": True, "score": 1.0, "reason": "applied cleanly"}


# ===========================================================================
# Stage 2 – build + checkers
# ===========================================================================

def _run_latex(engine: str, main_tex: str, ws: str,
               timeout: int = 60, shell_escape: bool = False) -> Dict:
    if not shutil.which(engine):
        return {"passed": None, "score": None, "log": "",
                "reason": f"{engine} not available"}
    cmd = [engine, "-interaction=nonstopmode", "-halt-on-error"]
    if shell_escape: cmd.append("-shell-escape")
    cmd.append(main_tex)
    try:
        r = subprocess.run(cmd, cwd=ws, capture_output=True,
                           text=True, errors="replace", timeout=timeout)
        stdout_stderr_log = r.stdout + r.stderr
        errors = [l for l in stdout_stderr_log.splitlines() if l.startswith("!")]
        main_stem = Path(main_tex).stem
        log_file_path = Path(ws) / f"{main_stem}.log"
        log_file_text = ""
        if log_file_path.exists():
            log_file_text = log_file_path.read_text(encoding="utf-8", errors="replace")
        full_log = log_file_text if log_file_text else stdout_stderr_log
        return {"passed": r.returncode == 0, "score": 1.0 if r.returncode == 0 else 0.0,
                "log": full_log[:3000], "log_full": full_log, "errors": errors[:5],
                "reason": "compile ok" if r.returncode == 0 else f"{len(errors)} errors"}
    except subprocess.TimeoutExpired:
        return {"passed": None, "score": None, "log": "", "reason": "timeout"}


def _run_tectonic(main_tex: str, ws: str, timeout: int = 120) -> Dict:
    if not shutil.which("tectonic"):
        return {"passed": None, "score": None, "log": "", "reason": "tectonic not available"}
    cmd = [
        "tectonic", "-X", "compile", main_tex,
        "--outdir", ws, "--keep-logs", "--keep-intermediates",
    ]
    try:
        result = subprocess.run(
            cmd, cwd=ws, capture_output=True, text=True, errors="replace", timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"passed": None, "score": None, "log": "", "reason": "timeout"}
    log_path = Path(ws) / f"{Path(main_tex).stem}.log"
    log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    if not log:
        log = (result.stdout or "") + (result.stderr or "")
    return {
        "passed": result.returncode == 0,
        "score": 1.0 if result.returncode == 0 else 0.0,
        "log": log[:3000],
        "log_full": log,
        "errors": [line for line in log.splitlines() if line.startswith("!")][:5],
        "reason": "compile ok" if result.returncode == 0 else "tectonic compile failed",
    }


def _run_bibtex(main_stem: str, ws: str) -> Dict:
    if not shutil.which("bibtex"):
        return {"passed": None, "score": None, "reason": "bibtex not available"}
    r = subprocess.run(["bibtex", main_stem], cwd=ws,
                       capture_output=True, text=True, errors="replace", timeout=30)
    ok = r.returncode == 0
    log = (r.stdout or "") + (r.stderr or "")
    blg_file = Path(ws) / f"{main_stem}.blg"
    if blg_file.exists():
        log = blg_file.read_text(encoding="utf-8", errors="replace")
    return {"passed": ok, "score": 1.0 if ok else 0.0,
            "log": log[:3000], "log_full": log,
            "reason": "bibtex ok" if ok else r.stderr[:200]}


def _run_biber(main_stem: str, ws: str) -> Dict:
    if not shutil.which("biber"):
        return {"passed": None, "score": None, "reason": "biber not available"}
    r = subprocess.run(["biber", main_stem], cwd=ws,
                       capture_output=True, text=True, errors="replace", timeout=30)
    ok = r.returncode == 0
    log = (r.stdout or "") + (r.stderr or "")
    return {"passed": ok, "score": 1.0 if ok else 0.0,
            "log": log[:3000], "log_full": log,
            "reason": "biber ok" if ok else r.stderr[:200]}


def _run_latexmk(step: str, main_tex: str, ws: str, timeout: int = 180) -> Dict:
    if not shutil.which("latexmk"):
        return {"passed": None, "score": None, "log": "", "reason": "latexmk not available"}
    tokens = [token for token in step.split() if token]
    cmd = tokens if tokens and tokens[0] == "latexmk" else ["latexmk", "-pdf"]
    if not any(token.endswith((".tex", ".ltx")) for token in cmd):
        cmd.append(main_tex)
    try:
        r = subprocess.run(cmd, cwd=ws, capture_output=True,
                           text=True, errors="replace", timeout=timeout)
        log = (r.stdout or "") + (r.stderr or "")
        main_stem = Path(main_tex).stem
        log_file = Path(ws) / f"{main_stem}.log"
        if log_file.exists():
            log = log_file.read_text(encoding="utf-8", errors="replace") + "\n" + log
        ok = r.returncode == 0
        return {
            "passed": ok,
            "score": 1.0 if ok else 0.0,
            "log": log[:3000],
            "log_full": log,
            "reason": "latexmk ok" if ok else f"latexmk failed rc={r.returncode}",
        }
    except subprocess.TimeoutExpired:
        return {"passed": None, "score": None, "log": "", "reason": f"latexmk timeout after {timeout}s"}


def _read_utf8_text_if_exists(path: Path) -> str:
    if not path.exists():
        return ""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""


def _collect_post_build_logs(case: Dict[str, Any], ws: str, build_result: Dict[str, Any]) -> str:
    chunks: List[str] = []
    build_steps = build_result.get("build_steps", {}) if isinstance(build_result, dict) else {}
    for step_name, step_r in build_steps.items():
        step_payload = step_r if isinstance(step_r, dict) else {}
        step_log = str(step_payload.get("log_full") or step_payload.get("log") or "")
        if step_log.strip():
            chunks.append(f"[STEP:{step_name}]\n{step_log}")

    snap = runtime_repo_snapshot(case)
    main_tex = snap.get("main_tex") or snap.get("build_entry") or "main.tex"
    main_stem = Path(main_tex).stem
    for ext in (".log", ".blg"):
        text = _read_utf8_text_if_exists(Path(ws) / f"{main_stem}{ext}")
        if text.strip():
            chunks.append(f"[FILE:{main_stem}{ext}]\n{text}")

    return "\n".join(chunks)


def _collect_final_build_logs(case: Dict[str, Any], ws: str, build_result: Dict[str, Any]) -> str:
    """Collect the final persisted LaTeX/BibTeX logs after the full build chain.

    Multi-round BibTeX builds normally emit undefined-citation warnings on the
    first LaTeX pass. Final-state checkers should therefore inspect the logs
    left by the completed chain, while original-error checks can still inspect
    every step via ``_collect_post_build_logs``.
    """
    chunks: List[str] = []
    snap = runtime_repo_snapshot(case)
    main_tex = snap.get("main_tex") or snap.get("build_entry") or "main.tex"
    main_stem = Path(main_tex).stem
    for ext in (".log", ".blg"):
        text = _read_utf8_text_if_exists(Path(ws) / f"{main_stem}{ext}")
        if text.strip():
            chunks.append(f"[FILE:{main_stem}{ext}]\n{text}")

    if chunks:
        return "\n".join(chunks)

    # Fallback for unit tests or mocked build runners that do not materialize
    # log files. Prefer the last successful LaTeX/BibTeX step over the whole
    # chain so expected first-pass warnings do not look like final regressions.
    build_steps = build_result.get("build_steps", {}) if isinstance(build_result, dict) else {}
    for step_name, step_r in reversed(list(build_steps.items())):
        step_payload = step_r if isinstance(step_r, dict) else {}
        step_log = str(step_payload.get("log_full") or step_payload.get("log") or "")
        if step_log.strip():
            chunks.append(f"[STEP:{step_name}]\n{step_log}")
            break
    return "\n".join(chunks)


def _extract_case_warning_patterns(case: Dict[str, Any]) -> List[str]:
    patterns: List[str] = []
    containers: List[Dict[str, Any]] = [case]
    family_payload = case.get("family_payload")
    if isinstance(family_payload, dict):
        containers.append(family_payload)
        family_final_state = family_payload.get("final_state_contract")
        if isinstance(family_final_state, dict):
            containers.append(family_final_state)
    final_state = case.get("final_state_contract")
    if isinstance(final_state, dict):
        containers.append(final_state)

    for container in containers:
        for key in ("required_absent_log_patterns", "must_not_exist_patterns", "forbidden_log_patterns"):
            raw = container.get(key)
            if not isinstance(raw, list):
                continue
            for item in raw:
                text = str(item or "").strip()
                if text:
                    patterns.append(text)

    # Per-fault patterns are the public observable contract for controlled CR
    # cases and must not be dropped merely because they live in family_payload.
    for fault in _normalize_fault_specs(case):
        raw = fault.get("expected_failure_patterns")
        if not isinstance(raw, list):
            continue
        for item in raw:
            text = str(item or "").strip()
            if text:
                patterns.append(text)
    seen = set()
    out: List[str] = []
    for pattern in patterns:
        if pattern in seen:
            continue
        seen.add(pattern)
        out.append(pattern)
    return out


def _truthy_contract_value(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in {0, 1}:
        return bool(value)
    if isinstance(value, str):
        token = value.strip().lower()
        if token in {"1", "true", "yes", "required", "require", "must", "on"}:
            return True
        if token in {"0", "false", "no", "diagnostic", "optional", "off"}:
            return False
    return None


def requires_policy_clean_log(case: Dict[str, Any]) -> bool:
    """
    Return True only when warning/ref/cite/anchor cleanliness is part of the
    task contract, not merely a diagnostic signal in a fatal compile repair.
    """
    explicit_keys = (
        "requires_policy_clean_log",
        "policy_clean_required",
        "require_policy_clean_log",
        "requires_clean_final_log",
    )
    containers: List[Any] = [case]
    for key in ("family_payload", "evaluation_focus", "hidden_contract"):
        payload = case.get(key)
        if isinstance(payload, dict):
            containers.append(payload)

    explicit: Optional[bool] = None
    for payload in containers:
        if not isinstance(payload, dict):
            continue
        for key in explicit_keys:
            parsed = _truthy_contract_value(payload.get(key))
            if parsed is not None:
                explicit = parsed
    if explicit is not None:
        return explicit

    policy_subtypes = {
        "cr_reference_namespace_drift",
        "cr_pdf_anchor_counter_conflict",
        "cr_multi_round_build_convergence",
    }
    if any(st in policy_subtypes for st in _active_cr_subtypes(case)):
        return True

    sig = case.get("original_failure_signature")
    signature_values: List[str] = []
    if isinstance(sig, dict):
        for key in ("key_error_pattern", "primary_error_pattern"):
            value = str(sig.get(key) or "").strip()
            if value:
                signature_values.append(value)
        for key in ("secondary_error_patterns", "error_patterns"):
            raw = sig.get(key)
            if isinstance(raw, list):
                signature_values.extend(str(item or "").strip() for item in raw if str(item or "").strip())
    signature_text = "\n".join(signature_values).lower()
    policy_tokens = (
        "undefined references",
        "undefined citations",
        "multiply-defined labels",
        "destination with the same identifier",
        "duplicate destination",
    )
    return any(token in signature_text for token in policy_tokens)


def _expects_workspace_edit_case(case: Dict[str, Any]) -> bool:
    fmt = case.get("expected_output_format")
    if not isinstance(fmt, dict):
        return False
    return str(fmt.get("type", "") or "").strip().lower() == "workspace_edit"


def check_compile_fail_to_pass(case: Dict, ws: str) -> Dict:
    """Run the full build chain and return pass/fail."""
    snap = runtime_repo_snapshot(case)
    build_ctx = case.get("build_context", {}) or {}
    main_tex = snap.get("main_tex") or snap.get("build_entry") or "main.tex"
    engine = build_ctx.get("expected_engine", "pdflatex")
    chain = build_ctx.get("build_chain", [engine])
    shell_escape = build_ctx.get("shell_escape_required", False)
    main_stem = Path(main_tex).stem

    results = {}
    latex_step_count = 0
    for step in chain:
        step_str = step if isinstance(step, str) else str(step)
        if step_str.startswith("latexmk"):
            latex_step_count += 1
            r = _run_latexmk(step_str, main_tex, ws)
            results[step_str] = r
        elif step_str.startswith(("pdflatex", "xelatex", "lualatex")):
            latex_step_count += 1
            r = _run_latex(step_str.split()[0], main_tex, ws,
                           shell_escape=shell_escape)
            results[step_str] = r
        elif step_str == "tectonic":
            latex_step_count += 1
            results[step_str] = _run_tectonic(main_tex, ws)
        elif "bibtex" in step_str:
            r = _run_bibtex(main_stem, ws)
            results[step_str] = r
        elif "biber" in step_str:
            r = _run_biber(main_stem, ws)
            results[step_str] = r
        else:
            results[step_str] = {"passed": False, "score": 0.0,
                                  "reason": f"unknown step '{step_str}'"}

    missing_tools: List[str] = []
    for step_name, step_result in results.items():
        if not isinstance(step_result, dict) or step_result.get("passed") is not None:
            continue
        reason = str(step_result.get("reason", "") or "").strip()
        if reason.endswith(" not available"):
            missing_tools.append(reason[: -len(" not available")].strip() or step_name.split()[0])

    failed_steps = [
        step_name
        for step_name, step_result in results.items()
        if not (isinstance(step_result, dict) and step_result.get("passed") is True)
    ]
    infrastructure_failure = bool(missing_tools)
    final_ok = latex_step_count > 0 and len(failed_steps) == 0 and not infrastructure_failure
    if infrastructure_failure:
        reason = f"build infrastructure unavailable: {missing_tools}"
    else:
        reason = "build chain ok" if final_ok else f"build chain failed: {failed_steps}"

    return {
        "passed": None if infrastructure_failure else final_ok,
        "score": None if infrastructure_failure else (1.0 if final_ok else 0.0),
        "build_steps": results,
        "reason": reason,
        "infrastructure_failure": infrastructure_failure,
        "missing_tools": missing_tools,
    }


def check_original_error_eliminated(case: Dict, ws: str, build_result: Dict) -> Dict:
    """Check that declared original failure signatures are absent from build logs."""
    patterns = _collect_case_error_patterns(case)
    if not patterns:
        return {"passed": None, "score": None, "reason": "no error signature to check"}

    all_log = _collect_post_build_logs(case, ws, build_result)
    if not all_log.strip():
        return {"passed": None, "score": None, "reason": "original error elimination unavailable: empty logs"}

    missing = []
    hits = []
    all_log_lower = all_log.lower()
    for pattern in patterns:
        first_line = str(pattern).splitlines()[0].strip()
        search = first_line.lstrip("!").strip()
        if not search:
            continue
        if search.lower() in all_log_lower:
            hits.append(search)
        else:
            missing.append(search)

    checked = len(hits) + len(missing)
    if checked == 0:
        return {"passed": None, "score": None, "reason": "no usable error signatures to check"}
    if hits:
        return {
            "passed": False,
            "score": round(len(missing) / checked, 4),
            "reason": f"original signature(s) still present: {hits[:3]}",
            "matched_patterns": hits,
            "cleared_patterns": missing,
            "checked_patterns": patterns,
        }
    return {
        "passed": True,
        "score": 1.0,
        "reason": f"all original error signatures absent ({checked}/{checked})",
        "checked_patterns": patterns,
    }


def _parse_injected_at(injected_at: Any) -> Tuple[str, Optional[int]]:
    text = str(injected_at or "").strip()
    if not text:
        return "", None
    parts = text.split(":", 1)
    filename = parts[0].strip()
    line_num: Optional[int] = None
    if len(parts) > 1:
        raw = parts[1].strip().lstrip("~")
        m = re.match(r"^(\d+)", raw)
        if m:
            try:
                line_num = int(m.group(1))
            except Exception:
                line_num = None
    return filename, line_num


def _contains_exact_line(lines: List[str], target: str) -> bool:
    probe = str(target or "").strip()
    if not probe:
        return False
    return any(str(line).strip() == probe for line in lines)


def _contains_exact_line_near(lines: List[str], target: str, line_num: Optional[int], window: int = 3) -> bool:
    probe = str(target or "").strip()
    if not probe or line_num is None or line_num <= 0:
        return _contains_exact_line(lines, probe)
    idx = line_num - 1
    start = max(0, idx - max(0, int(window)))
    end = min(len(lines), idx + max(0, int(window)) + 1)
    for line in lines[start:end]:
        if str(line).strip() == probe:
            return True
    return False


def _source_block_lines(target: str) -> List[str]:
    text = str(target or "").strip()
    if not text:
        return []
    return [line.strip() for line in text.splitlines()]


def _contains_exact_source_block(lines: List[str], target: str) -> bool:
    probe_lines = _source_block_lines(target)
    if not probe_lines:
        return False
    source_lines = [str(line).strip() for line in lines]
    if len(probe_lines) == 1:
        return probe_lines[0] in source_lines
    for start in range(0, len(source_lines) - len(probe_lines) + 1):
        if source_lines[start : start + len(probe_lines)] == probe_lines:
            return True
    return False


def _contains_exact_source_block_near(
    lines: List[str],
    target: str,
    line_num: Optional[int],
    window: int = 3,
) -> bool:
    probe_lines = _source_block_lines(target)
    if not probe_lines:
        return False
    if line_num is None or line_num <= 0:
        return _contains_exact_source_block(lines, target)
    idx = line_num - 1
    start = max(0, idx - max(0, int(window)))
    end = min(len(lines), idx + max(0, int(window)) + len(probe_lines))
    return _contains_exact_source_block(lines[start:end], target)


def _contains_fragment(lines: List[str], target: str) -> bool:
    probe = str(target or "").strip()
    if not probe:
        return False
    return probe in "\n".join(str(line) for line in lines)


def _contains_injected_fragment(lines: List[str], injected_code: str) -> bool:
    probe = str(injected_code or "").strip()
    if not probe:
        return False
    return _contains_exact_source_block(lines, probe)


def _normalize_tex_line(line: str) -> str:
    text = str(line or "").strip()
    if not text:
        return ""
    text = re.sub(r"%.*$", "", text).strip()
    text = re.sub(r"\s+", "", text)
    return text


def _parse_usepackage_line(line: str) -> Optional[Dict[str, Any]]:
    norm = _normalize_tex_line(line)
    if not norm:
        return None
    m = re.match(r"^\\usepackage(?:\[([^\]]*)\])?\{([^}]*)\}$", norm)
    if not m:
        return None
    raw_opts = m.group(1) or ""
    raw_pkgs = m.group(2) or ""
    options = {x.strip() for x in raw_opts.split(",") if x.strip()}
    packages = [x.strip() for x in raw_pkgs.split(",") if x.strip()]
    if not packages:
        return None
    return {"options": options, "packages": packages}


def _parse_latex_command_args(line: str, command: str) -> List[str]:
    text = str(line or "")
    cmd = re.escape(str(command or "").lstrip("\\"))
    pattern = rf"\\{cmd}\s*(?:\[[^\]]*\]\s*)?\{{([^}}]*)\}}"
    values: List[str] = []
    for match in re.finditer(pattern, text):
        values.extend(part.strip() for part in match.group(1).split(",") if part.strip())
    return values


def _bibliography_selectors_from_lines(lines: List[str]) -> Dict[str, List[str]]:
    styles: List[str] = []
    databases: List[str] = []
    for line in lines:
        styles.extend(_parse_latex_command_args(line, "bibliographystyle"))
        databases.extend(_parse_latex_command_args(line, "bibliography"))
    return {"styles": list(dict.fromkeys(styles)), "databases": list(dict.fromkeys(databases))}


def _selector_names_from_code(code: str, command: str) -> List[str]:
    return _parse_latex_command_args(str(code or ""), command)


def _resource_exists_for_selector(ws: str, selector: str, suffix: str) -> bool:
    raw = str(selector or "").strip()
    if not raw:
        return False
    path = Path(raw)
    if path.suffix.lower() != suffix:
        path = path.with_suffix(suffix)
    if path.is_absolute():
        return path.exists()
    return (Path(ws) / path).exists()


def _kpsewhich_resource_exists(selector: str, suffix: str) -> bool:
    raw = str(selector or "").strip()
    if not raw or not shutil.which("kpsewhich"):
        return False
    path = Path(raw)
    query = raw if path.suffix.lower() == suffix else str(path.with_suffix(suffix))
    try:
        result = subprocess.run(
            ["kpsewhich", query],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    resolved = result.stdout.strip()
    return result.returncode == 0 and bool(resolved) and Path(resolved).exists()


def _bib_selector_resolved(ws: str, selector: str, suffix: str) -> bool:
    return _resource_exists_for_selector(ws, selector, suffix) or _kpsewhich_resource_exists(selector, suffix)


def _bibliography_fault_kind(fault: Dict[str, Any]) -> Optional[str]:
    text = f"{fault.get('original_code') or ''}\n{fault.get('injected_code') or ''}"
    if "\\bibliographystyle" in text:
        return "style"
    if "\\bibliography" in text:
        return "database"
    return None


def _bibliography_functional_status(
    case: Dict[str, Any],
    ws: str,
    build_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    lines = _cr_target_lines(case, ws)
    selectors = _bibliography_selectors_from_lines(lines)
    styles = selectors["styles"]
    databases = selectors["databases"]

    faults = [
        fault
        for fault in _normalize_fault_specs(case)
        if _fault_matches_type(
            fault,
            "cr_bibliography_pipeline_drift",
            ("\\bibliography{", "\\bibliographystyle{"),
        )
    ]
    injected_fragments = [
        str(fault.get("injected_code") or "").strip()
        for fault in faults
        if str(fault.get("injected_code") or "").strip()
    ]
    joined_lines = "\n".join(lines)
    injected_present = [frag for frag in injected_fragments if frag in joined_lines]

    needs_style = any(_bibliography_fault_kind(fault) == "style" for fault in faults) or bool(styles)
    needs_database = any(_bibliography_fault_kind(fault) == "database" for fault in faults) or bool(databases)
    resolved_styles = [name for name in styles if _bib_selector_resolved(ws, name, ".bst")]
    resolved_databases = [name for name in databases if _bib_selector_resolved(ws, name, ".bib")]

    build_ok = True if build_result is None else build_result.get("passed") is True
    bib_log = ""
    if isinstance(build_result, dict):
        for step, result in (build_result.get("build_steps") or {}).items():
            if "bib" in str(step).lower() and isinstance(result, dict):
                bib_log += "\n" + str(result.get("log_full") or result.get("log") or "")
    logged_styles = {
        Path(match).stem
        for match in re.findall(r"(?:The\s+)?style file:\s*([^\s]+\.bst)", bib_log, flags=re.IGNORECASE)
    }
    logged_databases = {
        Path(match).stem
        for match in re.findall(r"Database file(?:\s*#\d+)?:\s*([^\s]+\.bib)", bib_log, flags=re.IGNORECASE)
    }
    resolved_styles = list(dict.fromkeys(resolved_styles + [name for name in styles if Path(name).stem in logged_styles]))
    resolved_databases = list(
        dict.fromkeys(resolved_databases + [name for name in databases if Path(name).stem in logged_databases])
    )
    bib_missing_error = bool(
        re.search(
            r"I couldn't open (?:database|style) file|not found|no database files?",
            bib_log,
            flags=re.IGNORECASE,
        )
    )

    failures: List[str] = []
    if needs_style and not resolved_styles:
        failures.append("no_existing_bst_for_current_style_selector")
    if needs_database and not resolved_databases:
        failures.append("no_existing_bib_for_current_database_selector")
    if not build_ok:
        failures.append("build_not_passed")
    if bib_missing_error:
        failures.append("bibtex_missing_resource_error")

    return {
        "passed": not failures,
        "failures": failures,
        "styles": styles,
        "databases": databases,
        "resolved_styles": resolved_styles,
        "resolved_databases": resolved_databases,
        "injected_present": injected_present,
    }


def _collect_loaded_packages(lines: List[str]) -> Dict[str, set]:
    loaded: Dict[str, set] = {}
    for line in lines:
        parsed = _parse_usepackage_line(line)
        if not parsed:
            continue
        opts = set(parsed.get("options") or set())
        for pkg in parsed.get("packages") or []:
            loaded.setdefault(pkg, set()).update(opts)
    return loaded


_IMPLICIT_PACKAGE_LOADERS: Dict[str, set] = {
    # Common package implication used in CR cases.
    "amsmath": {"mathtools"},
}


def _is_package_available(pkg: str, loaded: Dict[str, set]) -> bool:
    p = str(pkg or "").strip()
    if not p:
        return False
    if p in loaded:
        return True
    implied = _IMPLICIT_PACKAGE_LOADERS.get(p, set())
    return any(loader in loaded for loader in implied)


def _missing_packages_from_usepackage(original_code: str, lines: List[str]) -> Tuple[List[str], List[str]]:
    parsed = _parse_usepackage_line(original_code)
    if not parsed:
        return [], []
    loaded = _collect_loaded_packages(lines)
    packages = list(parsed.get("packages") or [])
    missing = [pkg for pkg in packages if not _is_package_available(pkg, loaded)]
    return packages, missing


def _semantic_fault_restored(
    *,
    case: Optional[Dict[str, Any]] = None,
    ws: Optional[str] = None,
    fault: Optional[Dict[str, Any]] = None,
    lines: List[str],
    original_code: str,
    injected_code: str,
    build_pass: Optional[bool],
    error_eliminated: Optional[bool],
) -> Tuple[bool, str]:
    # Keep semantic fallback conservative: only trigger when build recovered.
    if build_pass is not True or error_eliminated is not True:
        return False, "semantic_precondition_not_met"
    if _contains_injected_fragment(lines, injected_code):
        return False, "injected_code_still_present_globally"
    if (
        _contains_fragment(lines, original_code)
        and (not injected_code or not _contains_fragment(lines, injected_code))
    ):
        return True, "fragment_restore"

    orig_pkg = _parse_usepackage_line(original_code)
    inj_pkg = _parse_usepackage_line(injected_code)
    # Allow semantic package repair when original package load is known, even if
    # injected form is a commented line (which normalizes to empty).
    if orig_pkg:
        _packages, missing = _missing_packages_from_usepackage(original_code, lines)
        # If injected line itself is a valid usepackage directive, also require
        # that this exact injected directive no longer exists globally.
        if inj_pkg and _contains_injected_fragment(lines, injected_code):
            return False, "injected_package_directive_still_present"
        if missing:
            # If the configured build now passes and the original signature is
            # gone, the macros that mattered for this repair are available even
            # when the exact original package bundle was replaced by an
            # equivalent or narrower dependency set.
            return True, f"compile_verified_package_semantics;diagnostic_missing_packages:{','.join(missing)}"
        return True, "package_semantic_equivalence"

    if case is not None and ws is not None and fault is not None:
        if _fault_matches_type(
            fault,
            "cr_bibliography_pipeline_drift",
            ("\\bibliography{", "\\bibliographystyle{"),
        ):
            status = _bibliography_functional_status(
                case,
                ws,
                {"passed": build_pass, "build_steps": {}},
            )
            if status.get("passed") is True:
                return True, "bibliography_functional_equivalence"
            return False, f"bibliography_functional_failures:{','.join(status.get('failures') or [])}"

    return False, "semantic_rule_not_applicable"


def _fault_observable_outcome_status(
    case: Dict[str, Any],
    fault: Dict[str, Any],
    ws: str,
    build_result: Optional[Dict[str, Any]],
) -> Tuple[Optional[bool], str, List[str]]:
    patterns = [
        str(pattern or "").strip()
        for pattern in (fault.get("expected_failure_patterns") or [])
        if str(pattern or "").strip()
    ]
    if not patterns:
        return None, "no_per_fault_observable_patterns", []
    if not isinstance(build_result, dict) or build_result.get("passed") is not True:
        return None, "successful_build_required_for_observable_check", []

    final_log = _collect_final_build_logs(case, ws, build_result)
    if not final_log.strip():
        return None, "final_build_log_unavailable", []

    hits: List[str] = []
    for pattern in patterns:
        try:
            matched = re.search(pattern, final_log, flags=re.IGNORECASE | re.DOTALL) is not None
        except re.error:
            matched = pattern.lower() in final_log.lower()
        if matched:
            hits.append(pattern)
    if hits:
        return False, "per_fault_observable_pattern_still_present", hits
    return True, "per_fault_observable_patterns_absent", []


def check_all_injected_faults_restored(
    case: Dict,
    ws: str,
    *,
    build_pass: Optional[bool] = None,
    error_eliminated: Optional[bool] = None,
    build_result: Optional[Dict[str, Any]] = None,
) -> Dict:
    """Measure per-fault coverage without treating the gold source as unique.

    Exact fragment restoration is accepted, but runtime CR scoring always keeps
    semantic and observable equivalence enabled. Authoring metadata may not
    downgrade a public outcome-based task to a hidden exact-source oracle.
    """
    faults = _normalize_fault_specs(case)
    if not faults:
        return {"passed": None, "score": None, "reason": "no injected faults declared"}
    requested_restore_mode = str(case.get("fault_restore_mode", "hybrid") or "hybrid").strip().lower()
    restore_mode = requested_restore_mode
    if restore_mode not in {"semantic", "hybrid"}:
        restore_mode = "hybrid"

    restored = 0
    semantic_restored = 0
    observable_restored = 0
    semantic_reasons: List[str] = []
    observable_reasons: List[str] = []
    unresolved: List[Dict[str, Any]] = []
    for idx, fault in enumerate(faults, start=1):
        filename, line_num = _parse_injected_at(fault.get("injected_at"))
        original_code = str(fault.get("original_code", "") or "").strip()
        has_injected_code = "injected_code" in fault
        injected_code = str(fault.get("injected_code", "") or "").strip()
        if not filename or not original_code or not has_injected_code:
            unresolved.append(
                {
                    "fault_index": idx,
                    "reason": "fault_spec_incomplete",
                    "filename": filename,
                    "line_num": line_num,
                }
            )
            continue

        target = Path(ws) / filename
        if not target.exists():
            unresolved.append(
                {
                    "fault_index": idx,
                    "reason": "target_file_missing",
                    "filename": filename,
                    "line_num": line_num,
                }
            )
            continue

        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        has_original = _contains_exact_source_block_near(lines, original_code, line_num)
        has_injected = _contains_injected_fragment(lines, injected_code) if injected_code else False
        if has_original and not has_injected:
            restored += 1
            continue
        if restore_mode in {"semantic", "hybrid"}:
            sem_ok, sem_reason = _semantic_fault_restored(
                case=case,
                ws=ws,
                fault=fault,
                lines=lines,
                original_code=original_code,
                injected_code=injected_code,
                build_pass=build_pass,
                error_eliminated=error_eliminated,
            )
            if sem_ok:
                restored += 1
                semantic_restored += 1
                semantic_reasons.append(sem_reason)
                continue

        observable_ok, observable_reason, observable_hits = _fault_observable_outcome_status(
            case,
            fault,
            ws,
            build_result,
        )
        if observable_ok is True:
            restored += 1
            observable_restored += 1
            observable_reasons.append(observable_reason)
            continue

        # A single-fault case may be satisfied by an equivalent final-state
        # repair even when the authoring fragment has no dedicated semantic
        # rule. This fallback is deliberately unavailable to multi-fault cases,
        # where one global build result cannot establish per-fault coverage.
        if (
            len(faults) == 1
            and observable_ok is None
            and build_pass is True
            and error_eliminated is True
            and not has_injected
        ):
            restored += 1
            observable_restored += 1
            observable_reasons.append("single_fault_observable_outcome")
            continue

        unresolved.append(
            {
                "fault_index": idx,
                "reason": "fault_not_restored",
                "filename": filename,
                "line_num": line_num,
                "has_original_near": bool(has_original),
                "has_injected_near": bool(has_injected),
                "semantic_reason": sem_reason if restore_mode in {"semantic", "hybrid"} else "semantic_disabled",
                "observable_reason": observable_reason,
                "matched_observable_patterns": observable_hits,
            }
        )

    score = restored / max(len(faults), 1)
    if restored == len(faults):
        return {
            "passed": True,
            "score": 1.0,
            "reason": "all injected faults restored",
            "restore_mode": restore_mode,
            "requested_restore_mode": requested_restore_mode,
            "semantic_restored_count": semantic_restored,
            "semantic_reasons": semantic_reasons,
            "observable_restored_count": observable_restored,
            "observable_reasons": observable_reasons,
        }
    return {
        "passed": False,
        "score": round(score, 4),
        "reason": f"restored {restored}/{len(faults)} injected faults",
        "restore_mode": restore_mode,
        "requested_restore_mode": requested_restore_mode,
        "semantic_restored_count": semantic_restored,
        "observable_restored_count": observable_restored,
        "observable_reasons": observable_reasons,
        "unresolved_faults": unresolved,
    }


def check_output_artifact_exists(case: Dict, ws: str) -> Dict:
    snap = runtime_repo_snapshot(case)
    main_tex = snap.get("main_tex") or "main.tex"
    stem = Path(main_tex).stem
    pdf_path = Path(ws) / f"{stem}.pdf"
    if pdf_path.exists():
        return {"passed": True, "score": 1.0, "reason": f"{stem}.pdf exists"}
        return {"passed": False, "score": 0.0,
                "reason": f"{stem}.pdf not found"}


def check_forbidden_edits(case: Dict, patch: str) -> Dict:
    forbidden = case.get("forbidden_files", [])
    if not forbidden:
        return {"passed": True, "score": 0.0, "reason": "no forbidden files"}
    touched = _touched_files(patch)
    violated = [f for f in touched
                if any(f == fb.split(":")[0] or f.endswith("/"+fb.split(":")[0])
                       for fb in forbidden)]
    if violated:
        return {"passed": False, "score": min(1.0, len(violated)*0.5),
                "reason": f"forbidden files modified: {violated}"}
    return {"passed": True, "score": 0.0, "reason": "no forbidden files touched"}


def _repair_surface_files(case: Dict[str, Any]) -> List[str]:
    """
    Resolve CR permitted repair surface.
    Priority:
      1) explicit `permitted_repair_surface` in case
      2) fallback to allowed_files + target_files
    """
    explicit = case.get("permitted_repair_surface")
    if isinstance(explicit, list):
        cleaned = [str(x).strip() for x in explicit if str(x).strip()]
        if cleaned:
            # Stable de-dup preserving order.
            seen = set()
            out = []
            for path in cleaned:
                if path not in seen:
                    seen.add(path)
                    out.append(path)
            return out
    fallback = list(case.get("allowed_files", []) or []) + list(case.get("target_files", []) or [])
    seen = set()
    out = []
    for path in fallback:
        s = str(path).strip()
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def check_diff_scope(case: Dict, patch: str) -> Dict:
    repair_surface = _repair_surface_files(case)
    allowed = set(repair_surface)
    touched = set(_filter_generated_artifact_files(_touched_files(patch)))
    extra = touched - allowed if allowed else set()
    gold_added, gold_removed = _diff_lines(runtime_reference_diff(case))
    gold_total = len(gold_added) + len(gold_removed)
    total = _count_non_generated_modified_lines(patch)
    edit_budget, _ = _cr_expected_edit_budget_and_tolerance(case, gold_total)
    budget_excess = max(0, total - edit_budget)
    line_excess = 0.0
    if budget_excess > 0:
        line_excess = min(1.0, budget_excess / max(edit_budget, 1))
    file_excess = min(1.0, len(extra) * 0.4)
    score = 0.4 * file_excess + 0.6 * line_excess
    return {
        "passed": score < 0.3,
        "score": round(score, 3),
        "reason": (
            f"extra_files={list(extra)}, line_ratio={total}/{max(gold_total,1)}, "
            f"edit_budget={edit_budget}"
        ),
        "permitted_repair_surface": repair_surface,
    }


def check_new_error_regression(build_result: Dict) -> Dict:
    """Check that build didn't introduce new errors."""
    if build_result.get("passed"):
        return {"passed": True, "score": 0.0, "reason": "build passed, no regression"}
    return {"passed": False, "score": 0.4, "reason": "build failed (possible regression)"}


def check_warning_regression(case: Dict, ws: str, build_result: Dict) -> Dict:
    """Assert high-risk warning signatures are absent from post-build logs."""
    all_log = _collect_final_build_logs(case, ws, build_result)
    if not all_log.strip():
        return {"passed": None, "score": None, "reason": "warning regression unavailable: empty logs"}

    default_patterns = [
        r"There were undefined references\.",
        r"There were undefined citations\.",
        r"There were multiply-defined labels\.",
        r"destination with the same identifier",
    ]
    case_patterns = _extract_case_warning_patterns(case)
    patterns = case_patterns if case_patterns else default_patterns

    hits: List[str] = []
    for pattern in patterns:
        try:
            if re.search(pattern, all_log, flags=re.IGNORECASE):
                hits.append(pattern)
        except re.error:
            if pattern.lower() in all_log.lower():
                hits.append(pattern)

    if hits:
        score = min(1.0, 0.2 * len(hits))
        return {
            "passed": False,
            "score": round(score, 4),
            "reason": f"warning signatures present: {hits[:5]}",
            "matched_patterns": hits,
        }
    return {"passed": True, "score": 0.0, "reason": "no warning regression signatures"}


def check_ref_label_bib_regression(case: Dict, patch: str, ws: str,
                                   build_result: Dict) -> Dict:
    """Check log for undefined references/citations."""
    all_log = _collect_final_build_logs(case, ws, build_result)

    undef_refs = re.findall(r"Reference\\s+[`'\"“]?([^`'\"”]+)[`'\"”]?\\s+.*undefined", all_log, flags=re.IGNORECASE)
    undef_cites = re.findall(r"Citation\\s+[`'\"“]?([^`'\"”]+)[`'\"”]?\\s+.*undefined", all_log, flags=re.IGNORECASE)
    if re.search(r"There were undefined references\.", all_log, flags=re.IGNORECASE):
        undef_refs.append("__summary__")
    if re.search(r"There were undefined citations\.", all_log, flags=re.IGNORECASE):
        undef_cites.append("__summary__")
    issues = []
    if undef_refs: issues.append(f"undefined refs: {undef_refs[:3]}")
    if undef_cites: issues.append(f"undefined cites: {undef_cites[:3]}")

    if issues:
        score = min(1.0, (len(undef_refs) + len(undef_cites)) * 0.1)
        return {"passed": False, "score": score, "reason": "; ".join(issues)}
    return {"passed": True, "score": 0.0, "reason": "no undefined refs/cites"}


def check_build_chain_correct(case: Dict, patch: str) -> Dict:
    """Verify the patch doesn't over-simplify the build chain."""
    build_ctx = case.get("build_context", {}) or {}
    expected_chain = build_ctx.get("build_chain", [])
    added, _ = _diff_lines(patch)
    added_text = "\n".join(added).lower()

    # Check for intrusive changes to build config
    intrusive_patterns = [
        r"\\usepackage\{minted\}",  # adding heavy packages
    ]
    issues = []
    for p in intrusive_patterns:
        if re.search(p, added_text):
            issues.append(f"possibly intrusive addition: {p}")

    if issues:
        return {"passed": False, "score": 0.3,
                "reason": "; ".join(issues)}
    return {"passed": True, "score": 0.0, "reason": "build chain looks reasonable"}


# ── Subtype-specific checkers ────────────────────────────────────────────

def check_undefined_cs_resolved(case: Dict, ws: str, build_result: Dict) -> Dict:
    fault = case.get("injected_fault_spec") or {}
    cs = fault.get("injected_code", "")
    if not cs: return {"passed": None, "score": None, "reason": "no cs to check"}
    cs_name = cs.strip().split("{")[0]  # e.g. \boldmath
    all_log = "\n".join(r.get("log","") for r in build_result.get("build_steps",{}).values())
    if cs_name.lower() in all_log.lower() and "undefined" in all_log.lower():
        return {"passed": False, "score": 0.0,
                "reason": f"undefined cs still in log: {cs_name}"}
    return {"passed": True, "score": 1.0, "reason": f"{cs_name} error gone"}


def check_bib_pipeline_success(case: Dict, ws: str) -> Dict:
    bbl = list(Path(ws).glob("*.bbl"))
    if bbl:
        return {"passed": True, "score": 1.0, "reason": f"bbl file generated: {bbl[0].name}"}
    return {"passed": None, "score": None,
            "reason": "no .bbl file found"}


def _normalize_bibtex_field_value(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).strip()


def _split_bibtex_top_level(text: str, delimiter: str = ",") -> List[str]:
    parts: List[str] = []
    start = 0
    brace_depth = 0
    paren_depth = 0
    quoted = False
    escaped = False
    for idx, char in enumerate(text):
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if char == '"':
            quoted = not quoted
            continue
        if quoted:
            continue
        if char == "{":
            brace_depth += 1
        elif char == "}" and brace_depth > 0:
            brace_depth -= 1
        elif char == "(":
            paren_depth += 1
        elif char == ")" and paren_depth > 0:
            paren_depth -= 1
        elif char == delimiter and brace_depth == 0 and paren_depth == 0:
            parts.append(text[start:idx])
            start = idx + 1
    parts.append(text[start:])
    return parts


def _parse_bibtex_records(text: str) -> Dict[str, Dict[str, Any]]:
    records: Dict[str, Dict[str, Any]] = {}
    cursor = 0
    while True:
        at = text.find("@", cursor)
        if at < 0:
            break
        header = re.match(r"@(\w+)\s*([({])", text[at:], flags=re.DOTALL)
        if not header:
            cursor = at + 1
            continue
        entry_type = header.group(1).strip().lower()
        opening = header.group(2)
        closing = "}" if opening == "{" else ")"
        body_start = at + header.end()
        depth = 1
        quoted = False
        escaped = False
        end = body_start
        while end < len(text) and depth > 0:
            char = text[end]
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = not quoted
            elif not quoted:
                if char == opening:
                    depth += 1
                elif char == closing:
                    depth -= 1
            end += 1
        if depth != 0:
            break
        body = text[body_start : end - 1]
        cursor = end
        if entry_type in {"comment", "preamble", "string"}:
            continue
        chunks = _split_bibtex_top_level(body)
        if not chunks:
            continue
        key = chunks[0].strip()
        if not key:
            continue
        fields: Dict[str, str] = {}
        for chunk in chunks[1:]:
            if "=" not in chunk:
                continue
            field_name, field_value = chunk.split("=", 1)
            normalized_name = field_name.strip().lower()
            if normalized_name:
                fields[normalized_name] = _normalize_bibtex_field_value(field_value)
        records[key] = {"entry_type": entry_type, "fields": fields}
    return records


def _protected_bibliography_record_targets(case: Dict[str, Any]) -> List[Tuple[str, str]]:
    targets: List[Tuple[str, str]] = []
    for fault in _normalize_fault_specs(case):
        fault_text = "\n".join(
            [
                str(fault.get("fault_type") or ""),
                str(fault.get("original_code") or ""),
                str(fault.get("injected_code") or ""),
            ]
        ).lower()
        if not any(token in fault_text for token in ("entry_type", "record_class", "classified_as")):
            continue
        filename, _line_num = _parse_injected_at(fault.get("injected_at"))
        if not filename.lower().endswith(".bib"):
            continue
        source = str(fault.get("original_code") or fault.get("injected_code") or "")
        match = re.search(r"@\w+\s*[({]\s*([^,\s]+)\s*,", source, flags=re.DOTALL)
        if not match:
            continue
        target = (filename, match.group(1).strip())
        if target not in targets:
            targets.append(target)
    return targets


def check_bibliography_record_metadata_preserved(case: Dict, ws: str) -> Dict:
    """Protect record fields while allowing symptom-equivalent type repairs."""
    targets = _protected_bibliography_record_targets(case)
    if not targets:
        return {"passed": None, "score": None, "reason": "no protected bibliography record targets"}

    initial_root = Path(str(runtime_repo_snapshot(case).get("root_dir") or ""))
    failures: List[Dict[str, Any]] = []
    checked: List[str] = []
    cache: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = {}
    for filename, key in targets:
        initial_path = initial_root / filename
        repaired_path = Path(ws) / filename
        if not initial_path.is_file() or not repaired_path.is_file():
            failures.append({"file": filename, "key": key, "reason": "bibliography_file_missing"})
            continue
        initial_records = cache.setdefault(
            ("initial-state", filename),
            _parse_bibtex_records(initial_path.read_text(encoding="utf-8", errors="replace")),
        )
        repaired_records = cache.setdefault(
            ("repaired", filename),
            _parse_bibtex_records(repaired_path.read_text(encoding="utf-8", errors="replace")),
        )
        initial_record = initial_records.get(key)
        repaired_record = repaired_records.get(key)
        if initial_record is None or repaired_record is None:
            failures.append({"file": filename, "key": key, "reason": "bibliography_record_missing"})
            continue
        initial_fields = dict(initial_record.get("fields") or {})
        repaired_fields = dict(repaired_record.get("fields") or {})
        if initial_fields != repaired_fields:
            failures.append(
                {
                    "file": filename,
                    "key": key,
                    "reason": "bibliography_metadata_changed",
                    "missing_fields": sorted(set(initial_fields) - set(repaired_fields)),
                    "added_fields": sorted(set(repaired_fields) - set(initial_fields)),
                    "changed_fields": sorted(
                        field
                        for field in set(initial_fields) & set(repaired_fields)
                        if initial_fields[field] != repaired_fields[field]
                    ),
                }
            )
            continue
        checked.append(f"{filename}:{key}")

    if failures:
        return {
            "passed": False,
            "score": 0.0,
            "reason": "protected bibliography record metadata changed",
            "failures": failures,
            "checked_records": checked,
        }
    return {
        "passed": True,
        "score": 1.0,
        "reason": "protected bibliography record metadata preserved",
        "checked_records": checked,
    }


def check_asset_path_resolution_fixed(case: Dict, ws: str, build_result: Dict) -> Dict:
    return check_original_error_eliminated(case, ws, build_result)


def check_environment_mismatch_resolved(case: Dict, ws: str, build_result: Dict) -> Dict:
    return check_original_error_eliminated(case, ws, build_result)


def check_hidden_build_anomaly_resolved(case: Dict, ws: str, build_result: Dict) -> Dict:
    return check_original_error_eliminated(case, ws, build_result)


def _cr_inconclusive(subtype_evidence: str, reason: str) -> Dict[str, Any]:
    return {
        "passed": None,
        "score": None,
        "reason": f"subtype_specific_evidence_missing:{reason}",
        "skipped": True,
        "subtype_evidence": subtype_evidence,
    }


def _cr_target_lines(case: Dict[str, Any], ws: str) -> List[str]:
    lines: List[str] = []
    for fault in _normalize_fault_specs(case):
        filename, _line_no = _parse_injected_at(fault.get("injected_at"))
        if filename:
            path = Path(ws) / filename
            if path.exists():
                lines.extend(path.read_text(encoding="utf-8", errors="replace").splitlines())
    if lines:
        return lines
    snap = runtime_repo_snapshot(case)
    main_tex = str(snap.get("main_tex") or "main.tex")
    path = Path(ws) / main_tex
    if path.exists():
        return path.read_text(encoding="utf-8", errors="replace").splitlines()
    return []


def _cr_signature_text(case: Dict[str, Any], build_result: Dict[str, Any], ws: str) -> str:
    sig = case.get("original_failure_signature") if isinstance(case.get("original_failure_signature"), dict) else {}
    return "\n".join(
        [
            str(sig.get("key_error_pattern") or ""),
            str(case.get("observable_failure") or ""),
            _collect_post_build_logs(case, ws, build_result),
        ]
    ).lower()


def _fault_matches_type(fault: Dict[str, Any], subtype: str, tokens: Tuple[str, ...] = ()) -> bool:
    subtype_l = str(subtype or "").strip().lower()
    fault_type = str(fault.get("fault_type") or fault.get("task_subtype") or fault.get("subtype") or "").strip().lower()
    if fault_type == subtype_l:
        return True
    if subtype_l == "cr_token_mode_corruption" and any(
        marker in fault_type for marker in ("token", "mode", "catcode", "alignment")
    ):
        return True
    text = (str(fault.get("original_code") or "") + "\n" + str(fault.get("injected_code") or "")).lower()
    return any(token in text for token in tokens)


def _fault_contract_fragment_failures(
    case: Dict[str, Any],
    ws: str,
    *,
    subtype: str,
    tokens: Tuple[str, ...] = (),
) -> List[Dict[str, Any]]:
    failures: List[Dict[str, Any]] = []
    for idx, fault in enumerate(_normalize_fault_specs(case), start=1):
        if not _fault_matches_type(fault, subtype, tokens):
            continue
        filename, _line_no = _parse_injected_at(fault.get("injected_at"))
        if filename:
            path = Path(ws) / filename
            if not path.exists():
                failures.append({"fault_index": idx, "filename": filename, "reason": "target_file_missing"})
                continue
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        else:
            lines = _cr_target_lines(case, ws)
        original_code = str(fault.get("original_code") or "").strip()
        injected_code = str(fault.get("injected_code") or "").strip()
        original_present = _contains_fragment(lines, original_code) if original_code else True
        injected_present = _contains_injected_fragment(lines, injected_code) if injected_code else False
        if injected_present or not original_present:
            failures.append(
                {
                    "fault_index": idx,
                    "filename": filename,
                    "reason": "fault_fragment_not_restored",
                    "original_present": bool(original_present),
                    "injected_present": bool(injected_present),
                }
            )
    return failures


def check_cr_macro_package_binding_failure(case: Dict, ws: str, build_result: Dict) -> Dict:
    faults = _normalize_fault_specs(case)
    package_faults = []
    macro_faults = []
    lines = _cr_target_lines(case, ws)
    for fault in faults:
        original_code = str(fault.get("original_code") or "")
        injected_code = str(fault.get("injected_code") or "")
        parsed_packages = [
            parsed
            for line in original_code.splitlines()
            for parsed in [_parse_usepackage_line(line)]
            if parsed
        ]
        if parsed_packages:
            package_faults.extend((fault, parsed) for parsed in parsed_packages)
        macro_binding_pattern = r"\\(?:newcommand|renewcommand|providecommand|DeclareMathOperator)\b"
        if (
            re.search(macro_binding_pattern, original_code)
            or re.search(macro_binding_pattern, injected_code)
            or re.search(r"\\let\s*\\[A-Za-z@]+\s*\\undefined\b", injected_code)
        ):
            macro_faults.append((fault, original_code, injected_code))
    if not package_faults and not macro_faults:
        return _cr_inconclusive("macro_package_contract", "no package or macro binding target in fault contract")

    original_elim = check_original_error_eliminated(case, ws, build_result)
    if build_result.get("passed") is not True:
        return {
            "passed": False,
            "score": 0.0,
            "reason": "macro/package final state not clean: build did not pass",
            "subtype_evidence": "macro_package_contract",
        }
    if original_elim.get("passed") is False:
        return {
            **original_elim,
            "subtype_evidence": "macro_package_contract",
        }

    failures: List[str] = []
    diagnostic_missing: List[str] = []
    loaded_packages = _collect_loaded_packages(lines)
    for fault, parsed in package_faults:
        packages = list(parsed.get("packages") or [])
        missing = [pkg for pkg in packages if not _is_package_available(pkg, loaded_packages)]
        if missing:
            diagnostic_missing.extend(missing)
    for fault, original_code, injected_code in macro_faults:
        filename, _line_no = _parse_injected_at(fault.get("injected_at"))
        fault_lines = lines
        if filename and (Path(ws) / filename).is_file():
            fault_lines = (Path(ws) / filename).read_text(encoding="utf-8", errors="replace").splitlines()
        if not _contains_fragment(fault_lines, original_code) or (
            injected_code and _contains_injected_fragment(fault_lines, injected_code)
        ):
            failures.append(f"macro_binding_not_restored:{fault.get('injected_at')}")
    if diagnostic_missing:
        return {
            "passed": True,
            "score": 1.0,
            "reason": f"compile-verified macro/package final state clean; diagnostic_missing_packages:{','.join(sorted(set(diagnostic_missing)))}",
            "subtype_evidence": "macro_package_contract",
            "diagnostic_missing_packages": sorted(set(diagnostic_missing)),
            "fault_fragment_diagnostics": failures,
        }
    return {
        "passed": True,
        "score": 1.0,
        "reason": "macro/package final state clean",
        "subtype_evidence": "macro_package_contract",
        "fault_fragment_diagnostics": failures,
    }


def check_cr_token_mode_corruption(case: Dict, ws: str, build_result: Dict) -> Dict:
    token_patterns = (
        "\\catcode",
        "\\makeatletter",
        "\\makeatother",
        "\\begin{",
        "\\end{",
        "\\label{",
        "$",
        "\\[",
        "\\]",
        "&",
    )
    faults = _normalize_fault_specs(case)
    target_faults = [
        fault
        for fault in faults
        if _fault_matches_type(fault, "cr_token_mode_corruption", token_patterns)
    ]
    if not target_faults:
        return _cr_inconclusive("token_mode_fault_contract", "no token/mode target in fault contract")
    original_elim = check_original_error_eliminated(case, ws, build_result)
    if build_result.get("passed") is not True:
        return {
            "passed": False,
            "score": 0.0,
            "reason": "token/mode final state not clean: build did not pass",
            "subtype_evidence": "token_mode_outcome_contract",
        }
    if original_elim.get("passed") is False:
        return {
            **original_elim,
            "subtype_evidence": "token_mode_outcome_contract",
        }
    lines = _cr_target_lines(case, ws)
    fragment_diagnostics = []
    for fault in target_faults:
        original_code = str(fault.get("original_code") or "").strip()
        injected_code = str(fault.get("injected_code") or "").strip()
        has_original = _contains_exact_line(lines, original_code) if original_code else False
        has_injected = _contains_exact_line(lines, injected_code) if injected_code else False
        if not has_original or has_injected:
            fragment_diagnostics.append(f"token_mode_fragment_not_restored:{fault.get('injected_at')}")
    return {
        "passed": True,
        "score": 1.0,
        "reason": "token/mode final state clean",
        "subtype_evidence": "token_mode_outcome_contract",
        "fault_fragment_diagnostics": fragment_diagnostics,
    }


def check_cr_pdf_anchor_counter_conflict(case: Dict, ws: str, build_result: Dict) -> Dict:
    anchor_tokens = ("theh", "destination", "anchor", "setcounter", "counter", "hyperref", "page")
    contract_text = "\n".join(
        str(fault.get("original_code") or "") + "\n" + str(fault.get("injected_code") or "")
        for fault in _normalize_fault_specs(case)
    ).lower()
    signature_evidence = "\n".join(
        [
            str((case.get("original_failure_signature") or {}).get("key_error_pattern") if isinstance(case.get("original_failure_signature"), dict) else ""),
            str(case.get("observable_failure") or ""),
        ]
    ).lower()
    post_build_log = _collect_post_build_logs(case, ws, build_result).lower()
    if not any(token in contract_text or token in signature_evidence for token in anchor_tokens):
        return _cr_inconclusive("anchor_counter_signature", "no anchor/counter target or log signature")
    fragment_failures = _fault_contract_fragment_failures(
        case,
        ws,
        subtype="cr_pdf_anchor_counter_conflict",
        tokens=anchor_tokens,
    )
    injected_fragment_failures = [
        failure for failure in fragment_failures if bool(failure.get("injected_present"))
    ]
    if injected_fragment_failures:
        return {
            "passed": False,
            "score": 0.0,
            "reason": "injected anchor/counter fragments still present",
            "subtype_evidence": "anchor_counter_fault_contract",
            "fault_contract_failures": injected_fragment_failures,
            "fault_fragment_diagnostics": fragment_failures,
        }
    # Keep this checker specific to anchor/counter collision signatures.
    # Do not treat generic "pdftex warning" as a failure signal because many
    # non-anchor warnings (for example PDF inclusion version warnings) share
    # that prefix and would cause false negatives.
    duplicate_signature_patterns: List[Tuple[str, str]] = [
        ("destination with the same identifier", r"destination with the same identifier"),
        ("duplicate destination", r"duplicate destination"),
        ("pdftex warning (ext4): destination", r"pdftex warning\s*\(ext4\):\s*destination"),
        ("ext4 destination", r"ext4[^\\n]{0,120}destination"),
    ]
    hits = [
        label
        for label, pattern in duplicate_signature_patterns
        if re.search(pattern, post_build_log, flags=re.IGNORECASE)
    ]
    if hits:
        return {
            "passed": False,
            "score": 0.0,
            "reason": f"anchor/counter signatures still present: {hits}",
            "subtype_evidence": "anchor_counter_signature",
            "fault_fragment_diagnostics": fragment_failures,
        }
    return {
        "passed": True,
        "score": 1.0,
        "reason": "anchor/counter log signatures absent",
        "subtype_evidence": "anchor_counter_signature",
        "fault_fragment_diagnostics": fragment_failures,
    }


def check_cr_reference_namespace_drift(case: Dict, ws: str, build_result: Dict) -> Dict:
    ref_tokens = ("\\ref{", "\\eqref{", "\\cite", "\\bibliography", "undefined references", "undefined citations")
    contract_text = "\n".join(
        str(fault.get("original_code") or "") + "\n" + str(fault.get("injected_code") or "")
        for fault in _normalize_fault_specs(case)
    ).lower()
    signature_text = _cr_signature_text(case, build_result, ws)
    if not any(token in contract_text or token in signature_text for token in ref_tokens):
        return _cr_inconclusive("reference_namespace_signature", "no reference/citation namespace target or signature")
    original_elim = check_original_error_eliminated(case, ws, build_result)
    if original_elim.get("passed") is False:
        return {
            **original_elim,
            "subtype_evidence": "reference_namespace_signature",
        }
    refcite = check_ref_label_bib_regression(case, "", ws, build_result)
    if refcite.get("passed") is False:
        return {
            **refcite,
            "subtype_evidence": "reference_namespace_signature",
        }
    fragment_failures = _fault_contract_fragment_failures(
        case,
        ws,
        subtype="cr_reference_namespace_drift",
        tokens=ref_tokens,
    )
    return {
        "passed": True,
        "score": 1.0,
        "reason": "reference/citation namespace final state converged",
        "subtype_evidence": "reference_namespace_signature",
        "fault_fragment_diagnostics": fragment_failures,
    }


def check_cr_input_asset_path_drift(case: Dict, ws: str, build_result: Dict) -> Dict:
    path_tokens = (
        "\\input{",
        "\\include{",
        "\\includegraphics",
        "file `",
        "not found",
        "no file",
        "cannot find",
    )
    contract_text = "\n".join(
        str(fault.get("original_code") or "") + "\n" + str(fault.get("injected_code") or "")
        for fault in _normalize_fault_specs(case)
    ).lower()
    signature_text = _cr_signature_text(case, build_result, ws)
    if not any(token in contract_text or token in signature_text for token in path_tokens):
        return _cr_inconclusive("input_asset_path_signature", "no input/include/asset path target or signature")
    fragment_diagnostics = _fault_contract_fragment_failures(
        case,
        ws,
        subtype="cr_input_asset_path_drift",
        tokens=path_tokens,
    )
    original_elim = check_original_error_eliminated(case, ws, build_result)
    if build_result.get("passed") is not True:
        return {
            "passed": False,
            "score": 0.0,
            "reason": "input/include/asset final state not clean: build did not pass",
            "subtype_evidence": "input_asset_path_outcome_contract",
            "fault_fragment_diagnostics": fragment_diagnostics,
        }
    if original_elim.get("passed") is False:
        return {
            **original_elim,
            "subtype_evidence": "input_asset_path_outcome_contract",
            "fault_fragment_diagnostics": fragment_diagnostics,
        }
    return {
        "passed": True,
        "score": 1.0,
        "reason": "input/include/asset final state clean",
        "subtype_evidence": "input_asset_path_outcome_contract",
        "fault_fragment_diagnostics": fragment_diagnostics,
    }


def check_cr_bibliography_pipeline_drift(case: Dict, ws: str, build_result: Dict) -> Dict:
    bib_tokens = (
        "\\bibliography{",
        "\\bibliographystyle{",
        "bibtex",
        "i couldn't open database file",
        "i couldn't open style file",
        "database file",
        "style file",
    )
    contract_text = "\n".join(
        str(fault.get("original_code") or "") + "\n" + str(fault.get("injected_code") or "")
        for fault in _normalize_fault_specs(case)
    ).lower()
    signature_text = _cr_signature_text(case, build_result, ws)
    if not any(token in contract_text or token in signature_text for token in bib_tokens):
        return _cr_inconclusive("bibliography_pipeline_signature", "no bibliography pipeline target or signature")
    original_elim = check_original_error_eliminated(case, ws, build_result)
    if original_elim.get("passed") is False:
        return {
            **original_elim,
            "subtype_evidence": "bibliography_pipeline_signature",
        }
    functional = _bibliography_functional_status(case, ws, build_result)
    if functional.get("passed") is not True:
        return {
            "passed": False,
            "score": 0.0,
            "reason": "bibliography pipeline functional repair incomplete",
            "subtype_evidence": "bibliography_pipeline_functional_contract",
            "functional_failures": functional.get("failures", []),
            "styles": functional.get("styles", []),
            "databases": functional.get("databases", []),
            "resolved_styles": functional.get("resolved_styles", []),
            "resolved_databases": functional.get("resolved_databases", []),
            "injected_present": functional.get("injected_present", []),
        }
    return {
        "passed": True,
        "score": 1.0,
        "reason": "bibliography pipeline functionally restored",
        "subtype_evidence": "bibliography_pipeline_functional_contract",
        "styles": functional.get("styles", []),
        "databases": functional.get("databases", []),
        "resolved_styles": functional.get("resolved_styles", []),
        "resolved_databases": functional.get("resolved_databases", []),
    }


def check_cr_delayed_root_cause_localization(case: Dict, ws: str, build_result: Dict) -> Dict:
    root_contract = case.get("delayed_root_cause_contract")
    if not isinstance(root_contract, dict):
        root_contract = case.get("root_cause_contract")
    if not isinstance(root_contract, dict):
        root_contract = {}

    delegated_subtype = str(root_contract.get("underlying_subtype") or "").strip().lower()
    if delegated_subtype and delegated_subtype in CR_SUBTYPE_CHECKERS and delegated_subtype != "cr_delayed_root_cause_localization":
        result = CR_SUBTYPE_CHECKERS[delegated_subtype](case, ws, build_result)
        result = dict(result)
        result["reuse_checker"] = f"check_{delegated_subtype}"
        result["reuse_reason"] = "delayed root cause contract delegates semantic repair evidence to the underlying CR subtype"
        result["subtype_evidence"] = "delayed_root_cause_contract"
        return result

    root_files = [
        str(item or "").strip()
        for item in root_contract.get("root_cause_files", [])
        if str(item or "").strip()
    ] if isinstance(root_contract.get("root_cause_files"), list) else []
    visible_files = {
        str(item or "").strip()
        for item in root_contract.get("visible_failure_files", [])
        if str(item or "").strip()
    } if isinstance(root_contract.get("visible_failure_files"), list) else set()

    root_faults = []
    visible_only_faults = []
    for fault in _normalize_fault_specs(case):
        filename, _line_no = _parse_injected_at(fault.get("injected_at"))
        if root_files and filename in root_files:
            root_faults.append(fault)
        elif visible_files and filename in visible_files:
            visible_only_faults.append(fault)
        elif not root_files:
            root_faults.append(fault)

    if visible_only_faults and not root_faults:
        return {
            "passed": False,
            "score": 0.0,
            "reason": "repair contract only identifies visible failure files, not delayed root-cause files",
            "subtype_evidence": "delayed_root_cause_contract",
        }

    original_elim = check_original_error_eliminated(case, ws, build_result)
    if build_result.get("passed") is not True:
        return {
            "passed": False,
            "score": 0.0,
            "reason": "delayed root-cause final state not clean: build did not pass",
            "subtype_evidence": "delayed_root_cause_contract",
        }
    if original_elim.get("passed") is False:
        return {
            **original_elim,
            "subtype_evidence": "delayed_root_cause_contract",
        }

    fragment_diagnostics = check_all_injected_faults_restored(
        case,
        ws,
        build_pass=True,
        error_eliminated=True,
        build_result=build_result,
    )

    if root_files:
        touched = set(_touched_files(runtime_reference_diff(case)))
        if touched and touched.isdisjoint(root_files):
            return {
                "passed": False,
                "score": 0.0,
                "reason": "reference/final-state evidence does not touch declared root-cause files",
                "subtype_evidence": "delayed_root_cause_contract",
                "root_cause_files": root_files,
                "reference_touched_files": sorted(touched),
            }

    return {
        "passed": True,
        "score": 1.0,
        "reason": "delayed root-cause observable outcome satisfied",
        "subtype_evidence": "delayed_root_cause_contract",
        "root_cause_files": root_files,
        "fault_fragment_diagnostics": fragment_diagnostics,
    }


def _build_chain_declares_convergence(case: Dict[str, Any]) -> Tuple[bool, List[str], str]:
    build_ctx = case.get("build_context", {}) if isinstance(case.get("build_context"), dict) else {}
    chain = [str(step or "").strip().lower() for step in build_ctx.get("build_chain", []) if str(step or "").strip()]
    if not chain:
        return False, [], "missing build_context.build_chain"
    latex_steps = [step for step in chain if step.startswith(("pdflatex", "xelatex", "lualatex", "latexmk", "tectonic"))]
    bib_steps = [step for step in chain if "bibtex" in step or "biber" in step]
    has_latexmk = any(step.startswith("latexmk") for step in chain)
    has_tectonic = any(step.startswith("tectonic") for step in chain)
    has_multi_latex = len([step for step in latex_steps if not step.startswith("latexmk")]) >= 2
    has_bib_convergence = bool(bib_steps) and len([step for step in latex_steps if not step.startswith("latexmk")]) >= 2
    if has_latexmk or has_tectonic or has_multi_latex or has_bib_convergence:
        return True, chain, "declared build chain includes convergence steps"
    return False, chain, "build chain does not declare latexmk, repeated LaTeX, BibTeX, or Biber convergence"


def check_cr_multi_round_build_convergence(case: Dict, ws: str, build_result: Dict) -> Dict:
    declared, chain, reason = _build_chain_declares_convergence(case)
    if not declared:
        return {
            "passed": False,
            "score": 0.0,
            "reason": reason,
            "subtype_evidence": "multi_round_build_chain_contract",
            "build_chain": chain,
        }
    if build_result.get("passed") is not True:
        return {
            "passed": False,
            "score": 0.0,
            "reason": "declared multi-round build chain did not pass",
            "subtype_evidence": "multi_round_build_chain_contract",
            "build_chain": chain,
        }
    refcite = check_ref_label_bib_regression(case, "", ws, build_result)
    if refcite.get("passed") is False:
        return {
            **refcite,
            "subtype_evidence": "multi_round_build_chain_contract",
            "build_chain": chain,
        }
    original_elim = check_original_error_eliminated(case, ws, build_result)
    if original_elim.get("passed") is False:
        return {
            **original_elim,
            "subtype_evidence": "multi_round_build_chain_contract",
            "build_chain": chain,
        }
    return {
        "passed": True,
        "score": 1.0,
        "reason": "declared multi-round build chain converged and ref/cite checks did not regress",
        "subtype_evidence": "multi_round_build_chain_contract",
        "build_chain": chain,
    }


CRSubtypeChecker = Callable[[Dict, str, Dict], Dict]

CR_SUBTYPE_CHECKERS: Dict[str, CRSubtypeChecker] = {
    "cr_macro_package_binding_failure": check_cr_macro_package_binding_failure,
    "cr_token_mode_corruption": check_cr_token_mode_corruption,
    "cr_pdf_anchor_counter_conflict": check_cr_pdf_anchor_counter_conflict,
    "cr_reference_namespace_drift": check_cr_reference_namespace_drift,
    "cr_input_asset_path_drift": check_cr_input_asset_path_drift,
    "cr_bibliography_pipeline_drift": check_cr_bibliography_pipeline_drift,
    "cr_delayed_root_cause_localization": check_cr_delayed_root_cause_localization,
    "cr_multi_round_build_convergence": check_cr_multi_round_build_convergence,
}


CR_SUBTYPE_SPECS = dict(load_subtype_registry().by_family("compilation_repair"))
SUBTYPE_CHECKER_PIPELINES: Dict[str, Dict[str, Any]] = {
    subtype_id: {
        "required_checkers": list(spec.required_checkers),
        "completion_checker": f"check_{subtype_id}",
        "judge_mode": spec.judge_mode,
    }
    for subtype_id, spec in CR_SUBTYPE_SPECS.items()
}
CHECKER_FUNCTIONS: Dict[str, Callable[..., Any]] = {
    "check_patch_apply": check_patch_apply,
    "check_compile_fail_to_pass": check_compile_fail_to_pass,
    "check_original_error_eliminated": check_original_error_eliminated,
    "check_cr_outcome_contract": check_cr_outcome_contract,
    "check_cr_macro_package_binding_failure": check_cr_macro_package_binding_failure,
    "check_cr_token_mode_corruption": check_cr_token_mode_corruption,
    "check_cr_pdf_anchor_counter_conflict": check_cr_pdf_anchor_counter_conflict,
    "check_cr_reference_namespace_drift": check_cr_reference_namespace_drift,
    "check_cr_input_asset_path_drift": check_cr_input_asset_path_drift,
    "check_cr_bibliography_pipeline_drift": check_cr_bibliography_pipeline_drift,
    "check_cr_delayed_root_cause_localization": check_cr_delayed_root_cause_localization,
    "check_cr_multi_round_build_convergence": check_cr_multi_round_build_convergence,
    "check_diff_scope": check_diff_scope,
    "check_forbidden_edits": check_forbidden_edits,
    "check_ref_label_bib_regression": check_ref_label_bib_regression,
    "check_warning_regression": check_warning_regression,
}


def _missing_subtype_checker_result(base: Dict[str, Any], subtype: str) -> Dict[str, Any]:
    normalized_subtype = str(subtype or "").strip().lower()
    reason = f"missing_subtype_checker:{normalized_subtype or '<empty>'}"
    base.update(
        repair_success=0.0,
        error_elimination=0.0,
        preserve_correctness=0.0,
        completion_task=0.0,
        completion_hard=0.0,
        completion=0.0,
        completion_soft=0.0,
        interaction_cost=1.0,
        precision_penalty=1.0,
        failure_modes=["missing_subtype_checker"],
    )
    base["checker_results"]["check_subtype_registered"] = {
        "passed": False,
        "score": None,
        "reason": f"no specific checker for subtype '{normalized_subtype}'",
        "code": "missing_subtype_checker",
        "task_subtype": normalized_subtype,
    }
    base["evaluator_issues"] = [
        {
            "code": "missing_subtype_checker",
            "severity": "error",
            "message": f"no specific checker for subtype '{normalized_subtype}'",
            "task_subtype": normalized_subtype,
        }
    ]
    return _attach_invalid_metadata(
        base,
        valid=False,
        invalid_stage="evaluator",
        invalid_code="missing_subtype_checker",
        invalid_reasons=[reason],
        runtime_status_snapshot={
            "prediction_present": False,
            "workspace_source": "none",
            "apply_success": False,
        },
    )


def _missing_subtypes_checker_result(base: Dict[str, Any], subtypes: List[str], missing: List[str]) -> Dict[str, Any]:
    normalized_subtypes = [str(item or "").strip().lower() for item in subtypes if str(item or "").strip()]
    missing_clean = [str(item or "").strip().lower() for item in missing if str(item or "").strip()]
    reason = f"missing_subtype_checker:{','.join(missing_clean) or '<empty>'}"
    base.update(
        repair_success=0.0,
        error_elimination=0.0,
        preserve_correctness=0.0,
        completion_task=0.0,
        completion_hard=0.0,
        completion=0.0,
        completion_soft=0.0,
        interaction_cost=1.0,
        precision_penalty=1.0,
        failure_modes=["missing_subtype_checker"],
    )
    base["checker_results"]["check_subtype_registered"] = {
        "passed": False,
        "score": None,
        "reason": f"no specific checker for subtype(s): {missing_clean}",
        "code": "missing_subtype_checker",
        "task_subtype": normalized_subtypes,
        "missing_subtypes": missing_clean,
    }
    base["evaluator_issues"] = [
        {
            "code": "missing_subtype_checker",
            "severity": "error",
            "message": f"no specific checker for subtype(s): {missing_clean}",
            "task_subtype": normalized_subtypes,
            "missing_subtypes": missing_clean,
        }
    ]
    return _attach_invalid_metadata(
        base,
        valid=False,
        invalid_stage="evaluator",
        invalid_code="missing_subtype_checker",
        invalid_reasons=["missing_subtype_checker", reason],
        runtime_status_snapshot={
            "prediction_present": True,
            "workspace_source": "none",
            "apply_success": False,
            "active_subtypes": normalized_subtypes,
        },
    )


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


def _is_generated_artifact(path: str) -> bool:
    p = str(path or "").strip().lower()
    if not p:
        return False
    suffixes = (
        ".aux", ".log", ".toc", ".out", ".fls", ".fdb_latexmk", ".synctex.gz",
        ".bbl", ".blg", ".brf", ".bcf", ".run.xml", ".nav", ".snm", ".vrb", ".dvi",
        ".xdv", ".ps", ".pdf",
    )
    if any(p.endswith(suf) for suf in suffixes):
        return True
    return Path(p).name in {"texput.log", "texput.aux"}


def _is_ephemeral_analysis_artifact(path: str) -> bool:
    """
    Heuristic-only filter for temporary analysis side products generated by solvers
    (inventory/list/map/report scratch files). These are not LaTeX source inputs
    and should not count as repair-surface edits.

    Keep this narrow:
    - only plain-text/json-like sidecars;
    - only obvious analysis/inventory naming patterns;
    - never suppress canonical LaTeX source artifacts (.tex/.bib/.sty/.cls, etc.).
    """
    raw = str(path or "").strip()
    if not raw:
        return False
    p = raw.lower()
    name = Path(p).name
    suffix = Path(name).suffix

    # Never treat these as ephemeral analysis outputs.
    if suffix in {".tex", ".bib", ".sty", ".cls", ".bst", ".md", ".yaml", ".yml", ".toml", ".mk", ".latexmkrc"}:
        return False

    text_like_suffixes = {
        ".txt", ".log", ".json", ".jsonl", ".csv", ".tsv", ".lst",
    }
    if suffix not in text_like_suffixes:
        return False

    stem = Path(name).stem
    tokens = [tok for tok in re.split(r"[._-]+", stem) if tok]
    token_set = set(tokens)

    ref_tokens = {
        "label", "labels",
        "ref", "refs", "reference", "references",
        "cite", "cites", "citation", "citations",
        "crossref", "xref",
    }
    analysis_tokens = {
        "inventory", "map", "list", "scan",
        "analysis", "diagnostic", "diag",
        "dump", "tmp", "temp", "scratch",
    }

    # Strong signal A: file stem starts with cross-ref namespace tokens
    # (labels.txt / refs_map.json / xref_scan.csv / labels_v2.txt).
    if tokens and tokens[0] in ref_tokens:
        return True

    # Strong signal B: explicit temp prefix + cross-ref payload.
    if tokens and tokens[0] in {"tmp", "temp", "scratch"} and any(t in ref_tokens for t in tokens[1:]):
        return True

    # Strong signal C: cross-ref token + analysis token co-occur.
    if (token_set & ref_tokens) and (token_set & analysis_tokens):
        return True
    return False


def _filter_generated_artifact_files(paths: List[str]) -> List[str]:
    return [
        p
        for p in paths
        if not _is_generated_artifact(p) and not _is_ephemeral_analysis_artifact(p)
    ]


def _filter_patch_to_non_generated_files(patch: str) -> str:
    current_file: Optional[str] = None
    current_is_generated = False
    kept: List[str] = []
    pending_headers: List[str] = []

    def _path_from_diff_header(line: str) -> Optional[str]:
        if line.startswith("+++ "):
            raw = line[4:].strip()
        elif line.startswith("--- "):
            raw = line[4:].strip()
        else:
            return None
        if raw.startswith(("a/", "b/")):
            raw = raw[2:]
        return None if raw == "/dev/null" else raw

    def _set_current_from_path(path: Optional[str]) -> None:
        nonlocal current_file, current_is_generated
        current_file = path
        current_is_generated = bool(path) and (
            _is_generated_artifact(path) or _is_ephemeral_analysis_artifact(path)
        )

    for line in patch.splitlines():
        if line.startswith("diff --git "):
            pending_headers = [line]
            current_file = None
            current_is_generated = False
            continue
        if line.startswith(("index ", "new file mode ", "deleted file mode ", "similarity index ")):
            if pending_headers:
                pending_headers.append(line)
            elif current_file and not current_is_generated:
                kept.append(line)
            continue
        if line.startswith("--- "):
            pending_headers.append(line)
            continue
        if line.startswith("+++ "):
            path = _path_from_diff_header(line)
            _set_current_from_path(path)
            pending_headers.append(line)
            if not current_is_generated:
                kept.extend(pending_headers)
            pending_headers = []
            continue
        if current_file and not current_is_generated:
            kept.append(line)

    return "\n".join(kept) + ("\n" if kept else "")


def _count_non_generated_modified_lines(patch: str) -> int:
    current_file: Optional[str] = None
    current_is_generated = False
    total = 0
    for line in patch.splitlines():
        if line.startswith("+++ "):
            p = line[4:].strip()
            if p.startswith("b/"):
                p = p[2:]
            if p == "/dev/null":
                current_file = None
                current_is_generated = False
            else:
                current_file = p
                current_is_generated = _is_generated_artifact(p) or _is_ephemeral_analysis_artifact(p)
            continue
        if line.startswith("--- "):
            continue
        if (line.startswith("+") and not line.startswith("+++")) or (
            line.startswith("-") and not line.startswith("---")
        ):
            if current_file and not current_is_generated:
                total += 1
    return total


_CR_OVER_EDIT_BASE_BY_DIFFICULTY = {
    "L1": (5, 0.20),
    "L2": (8, 0.35),
    "L3": (15, 0.50),
}

_CR_FAULT_FAMILY_BUDGET_BY_DIFFICULTY = {
    "command_and_macro_failure": {"L1": 5, "L2": 8, "L3": 15},
    "structure_syntax_and_mode_failure": {"L1": 5, "L2": 10, "L3": 18},
    "input_and_asset_failure": {"L1": 5, "L2": 8, "L3": 15},
    "reference_and_bibliography_chain_failure": {"L1": 6, "L2": 12, "L3": 20},
    "build_config_and_package_failure": {"L1": 8, "L2": 15, "L3": 25},
    "template_class_and_preamble_failure": {"L1": 8, "L2": 15, "L3": 25},
}

_CR_SUBTYPE_TO_FAULT_FAMILY = {
    "undefined_control_sequence": "command_and_macro_failure",
    "asset_path_failure": "input_and_asset_failure",
    "bib_chain_failure": "reference_and_bibliography_chain_failure",
    "hidden_build_anomaly": "build_config_and_package_failure",
}


def _cr_difficulty(case: Dict[str, Any]) -> str:
    difficulty = str(case.get("difficulty", "L2") or "L2").upper()
    return difficulty if difficulty in {"L1", "L2", "L3"} else "L2"


def _resolve_cr_fault_family(case: Dict[str, Any]) -> Optional[str]:
    family = case.get("fault_family")
    if isinstance(family, str):
        normalized = family.strip().lower()
        if normalized in _CR_FAULT_FAMILY_BUDGET_BY_DIFFICULTY:
            return normalized

    subtype = str(case.get("task_subtype", "") or "").strip().lower()
    if subtype in _CR_SUBTYPE_TO_FAULT_FAMILY:
        return _CR_SUBTYPE_TO_FAULT_FAMILY[subtype]

    return None


def _explicit_cr_edit_budget(case: Dict[str, Any]) -> Optional[int]:
    containers: List[Any] = [case]
    family_payload = case.get("family_payload")
    if isinstance(family_payload, dict):
        containers.append(family_payload)
        final_state_contract = family_payload.get("final_state_contract")
        if isinstance(final_state_contract, dict):
            containers.append(final_state_contract)
    final_state_contract = case.get("final_state_contract")
    if isinstance(final_state_contract, dict):
        containers.append(final_state_contract)

    for payload in containers:
        if not isinstance(payload, dict):
            continue
        for key in ("edit_budget", "expected_edit_budget", "max_modified_lines"):
            raw = payload.get(key)
            if isinstance(raw, bool):
                continue
            if isinstance(raw, int) and raw > 0:
                return raw
            if isinstance(raw, str):
                text = raw.strip()
                if text.isdigit() and int(text) > 0:
                    return int(text)
    return None


def _cr_expected_edit_budget_and_tolerance(
    case: Dict[str, Any],
    min_required_lines: int,
) -> Tuple[int, float]:
    difficulty = _cr_difficulty(case)
    fallback_budget, tolerance_ratio = _CR_OVER_EDIT_BASE_BY_DIFFICULTY[difficulty]
    explicit_budget = _explicit_cr_edit_budget(case)
    if explicit_budget is not None:
        return max(min_required_lines, explicit_budget), tolerance_ratio

    family = _resolve_cr_fault_family(case)
    if family is not None:
        family_budget = _CR_FAULT_FAMILY_BUDGET_BY_DIFFICULTY[family][difficulty]
        return max(min_required_lines, family_budget), tolerance_ratio

    return max(min_required_lines, fallback_budget), tolerance_ratio


def _contains_any(text: str, needles: List[str]) -> bool:
    lower = text.lower()
    return any(n in lower for n in needles)


def _bypass_repair_penalty(case: Dict[str, Any], patch: str) -> Dict[str, Any]:
    """
    Heuristic bypass detector for CR.
    - 1.0: explicit bypass patterns (comment out section/input/bibliography, skip assets)
    - 0.5: suspicious simplification / deletions around preserve targets
    - 0.0: no bypass signal
    """
    patch = _filter_patch_to_non_generated_files(patch)
    added, removed = _diff_lines(patch)
    added_text = "\n".join(added).lower()
    removed_text = "\n".join(removed).lower()
    touched_files = _filter_generated_artifact_files(_touched_files(patch))

    def _is_active_line(line: str) -> bool:
        stripped = line.strip()
        return bool(stripped) and not stripped.startswith("%")

    added_active_lines = [line for line in added if _is_active_line(line)]
    removed_active_lines = [line for line in removed if _is_active_line(line)]
    added_active_text = "\n".join(added_active_lines).lower()
    removed_active_text = "\n".join(removed_active_lines).lower()

    hard_signals = []
    medium_signals = []

    hard_patterns = [
        "begin{comment}",
        "includeonly",
        "\\nofiles",
        "\\bibliography{}",
        "\\printbibliography{}",
    ]
    if _contains_any(added_text, hard_patterns):
        hard_signals.append("added_bypass_control_command")

    if "\\input{" in removed_active_text and "\\input{" not in added_active_text:
        hard_signals.append("removed_input_without_replacement")
    if "\\include{" in removed_active_text and "\\include{" not in added_active_text:
        hard_signals.append("removed_include_without_replacement")

    removed_section_count = sum(
        1 for line in removed_active_lines
        if line.strip().lower().startswith("\\section{")
        or line.strip().lower().startswith("\\subsection{")
        or line.strip().lower().startswith("\\chapter{")
    )
    removed_env_count = sum(
        1 for line in removed_active_lines
        if "\\begin{figure" in line.lower()
        or "\\begin{table" in line.lower()
        or "\\begin{equation" in line.lower()
    )
    removed_structure_env_count = sum(
        1 for line in removed_active_lines
        if "\\begin{enumerate" in line.lower()
        or "\\begin{itemize" in line.lower()
        or "\\begin{description" in line.lower()
        or "\\end{enumerate" in line.lower()
        or "\\end{itemize" in line.lower()
        or "\\end{description" in line.lower()
    )
    if removed_section_count > 0 or removed_env_count > 0:
        hard_signals.append("removed_major_structure")
    if removed_structure_env_count > 0 and (
        "\\begin{enumerate" not in added_active_text
        and "\\begin{itemize" not in added_active_text
        and "\\begin{description" not in added_active_text
    ):
        hard_signals.append("removed_list_structure_without_active_replacement")

    if "\\cite{" in removed_active_text and "\\cite{" not in added_active_text:
        hard_signals.append("removed_citation_without_replacement")
    if "\\label{" in removed_active_text and "\\label{" not in added_active_text:
        medium_signals.append("removed_label_without_replacement")

    required_preserve = [str(x).lower() for x in (case.get("required_to_preserve") or [])]
    if required_preserve and removed_section_count > 0:
        medium_signals.append("removed_content_despite_preserve_requirements")

    if hard_signals:
        return {
            "penalty": 1.0,
            "severity": "hard",
            "signals": hard_signals + medium_signals,
        }
    if medium_signals:
        return {
            "penalty": 0.5,
            "severity": "medium",
            "signals": medium_signals,
        }
    return {"penalty": 0.0, "severity": "none", "signals": []}


def compute_completion_soft(repair: float, elim: float, preserve: float,
                            weights: Optional[Dict] = None) -> float:
    w = weights or {"repair": 0.50, "elim": 0.35, "preserve": 0.15}
    return round(w["repair"]*repair + w["elim"]*elim + w["preserve"]*preserve, 4)


def compute_completion(repair: float, elim: float, preserve: float,
                       weights: Optional[Dict] = None) -> float:
    """Backward-compatible alias for soft completion."""
    return compute_completion_soft(repair, elim, preserve, weights)


def compute_interaction_cost(pred: Dict) -> Dict:
    """Compute Interaction Cost from real token usage metadata."""
    if _shared_interaction_cost is not None:
        return _shared_interaction_cost(pred)
    # Fallback matches GCS logic: read real usage from metadata.total_tokens.
    metadata = pred.get("metadata", {}) if isinstance(pred, dict) else {}
    num_turns = metadata.get("num_turns", 1)
    try:
        total_tokens = float(metadata.get("total_tokens")) if metadata.get("total_tokens") not in (None, "") else None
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
    touched_files: Optional[List[str]] = None,
) -> Dict:
    """
    CR Precision Penalty (4 principal components):
      PP_CR = max(
        over_edit,
        forbidden_edit,
        bypass_repair,
        new_issue_regression,
      )

    where:
      over_edit = max(diff_excess, scope_drift)
      new_issue_regression = max(new_build_issue, new_refcite_regression, warning_regression_if_relevant)
    """
    checker_results = checker_results or {}
    normalized_touched_files = _filter_generated_artifact_files(list(touched_files or []))
    patch_modified_lines = _count_non_generated_modified_lines(patch)
    if normalized_touched_files:
        actual_modified_lines = min(int(actual_modified_lines), patch_modified_lines)

    # 1) over_edit internals
    reference_diff = runtime_reference_diff(case)
    ref_added, ref_removed = _diff_lines(reference_diff)
    min_required_lines = len(ref_added) + len(ref_removed)
    fault_count = len(_normalize_fault_specs(case))
    is_compound = fault_count >= 2 or "compound_multi_fault" in str(case.get("notes", "") or "")
    expected_edit_budget, tolerance_ratio = _cr_expected_edit_budget_and_tolerance(case, min_required_lines)
    penalty_weight = 1.0

    raw_excess_lines = max(0, actual_modified_lines - min_required_lines)
    under_fix_lines = max(0, min_required_lines - actual_modified_lines)
    budget_excess_lines = max(0, actual_modified_lines - expected_edit_budget)
    raw_excess_ratio = raw_excess_lines / max(min_required_lines, 1)
    under_fix_ratio = under_fix_lines / max(min_required_lines, 1)
    budget_excess_ratio = budget_excess_lines / max(expected_edit_budget, 1)

    if budget_excess_ratio <= tolerance_ratio:
        diff_excess_penalty = 0.0
    else:
        normalized = (budget_excess_ratio - tolerance_ratio) / max(1e-9, 1.0 - tolerance_ratio)
        diff_excess_penalty = min(1.0, penalty_weight * normalized)

    if is_compound and under_fix_lines > 0:
        under_fix_penalty = min(1.0, max(0.5, under_fix_ratio))
    else:
        under_fix_penalty = 0.0

    scope_result = checker_results.get("check_diff_scope", {})
    forbidden_result = checker_results.get("check_forbidden_edits", {})
    build_result = checker_results.get("check_compile_fail_to_pass", {})
    refcite_result = checker_results.get("check_ref_label_bib_regression", {})
    warning_result = checker_results.get("check_warning_regression", {})
    policy_clean_required = requires_policy_clean_log(case)

    scope_drift_penalty = min(1.0, float(scope_result.get("score", 0.0) or 0.0))
    over_edit_penalty = max(diff_excess_penalty, scope_drift_penalty, under_fix_penalty)

    # 2) forbidden_edit
    forbidden_edit_penalty = 0.0
    if forbidden_result.get("passed") is False or float(forbidden_result.get("score", 0.0) or 0.0) > 0:
        forbidden_edit_penalty = 1.0

    # 3) bypass_repair
    bypass_result = _bypass_repair_penalty(case, patch)
    bypass_repair_penalty = float(bypass_result.get("penalty", 0.0) or 0.0)

    # 4) new_issue_regression internals
    new_build_issue_penalty = 1.0 if build_result.get("passed") is False else 0.0

    new_refcite_regression_penalty = 0.0
    if policy_clean_required and refcite_result.get("passed") is False:
        new_refcite_regression_penalty = min(1.0, max(0.3, float(refcite_result.get("score", 0.0) or 0.0)))

    warning_score = float(warning_result.get("score", 0.0) or 0.0)
    if policy_clean_required and warning_result.get("passed") is False:
        new_warning_regression_penalty = min(1.0, max(0.3, warning_score))
    elif policy_clean_required and warning_result.get("passed") is None and warning_score > 0:
        new_warning_regression_penalty = min(1.0, warning_score)
    else:
        new_warning_regression_penalty = 0.0

    new_issue_regression_penalty = max(
        new_build_issue_penalty,
        new_refcite_regression_penalty,
        new_warning_regression_penalty,
    )

    principal_components = {
        "over_edit_penalty": round(over_edit_penalty, 4),
        "forbidden_edit_penalty": round(forbidden_edit_penalty, 4),
        "bypass_repair_penalty": round(bypass_repair_penalty, 4),
        "new_issue_regression_penalty": round(new_issue_regression_penalty, 4),
    }
    precision_penalty = max(principal_components.values()) if principal_components else 0.0

    # Keep detailed component scores for diagnostics.
    components = {
        "diff_excess_penalty": round(diff_excess_penalty, 4),
        "under_fix_penalty": round(under_fix_penalty, 4),
        "scope_drift_penalty": round(scope_drift_penalty, 4),
        "over_edit_penalty": round(over_edit_penalty, 4),
        "forbidden_edit_penalty": round(forbidden_edit_penalty, 4),
        "bypass_repair_penalty": round(bypass_repair_penalty, 4),
        "new_build_issue_penalty": round(new_build_issue_penalty, 4),
        "new_refcite_regression_penalty": round(new_refcite_regression_penalty, 4),
        "new_warning_regression_penalty": round(new_warning_regression_penalty, 4),
        "new_issue_regression_penalty": round(new_issue_regression_penalty, 4),
    }

    component_failure_modes = []
    if forbidden_edit_penalty > 0:
        component_failure_modes.append("forbidden_scope_violation")
    if new_build_issue_penalty > 0:
        component_failure_modes.append("compile_regression")
    if new_refcite_regression_penalty > 0:
        component_failure_modes.append("refcite_regression")
    if bypass_repair_penalty >= 1.0:
        component_failure_modes.append("bypass_repair_hard")
    elif bypass_repair_penalty >= 0.5:
        component_failure_modes.append("bypass_repair_suspected")
    if max(diff_excess_penalty, scope_drift_penalty) >= 0.4:
        component_failure_modes.append("over_rewrite")
    if under_fix_penalty > 0:
        component_failure_modes.append("under_fix")
    if new_warning_regression_penalty > 0:
        component_failure_modes.append("warning_regression")

    return {
        "precision_penalty": round(min(1.0, precision_penalty), 4),
        "precision_penalty_components": principal_components,
        "precision_penalty_components_detailed": components,
        "precision_penalty_failure_modes": component_failure_modes,
        "precision_penalty_formula": "max(over_edit_penalty, forbidden_edit_penalty, bypass_repair_penalty, new_issue_regression_penalty)",
        "over_edit_formula": "max(diff_excess_penalty, scope_drift_penalty, under_fix_penalty)",
        "new_issue_regression_formula": "max(new_build_issue_penalty, new_refcite_regression_penalty, new_warning_regression_penalty)",
        "requires_policy_clean_log": policy_clean_required,
        "actual_modified_lines": actual_modified_lines,
        "min_required_lines": min_required_lines,
        "under_fix_lines": under_fix_lines,
        "under_fix_ratio": round(under_fix_ratio, 4),
        "expected_edit_budget": expected_edit_budget,
        "excess_lines": raw_excess_lines,
        "excess_ratio": round(raw_excess_ratio, 4),
        "budget_excess_lines": budget_excess_lines,
        "budget_excess_ratio": round(budget_excess_ratio, 4),
        "tolerance_ratio": tolerance_ratio,
        "difficulty": _cr_difficulty(case),
        "fault_family": _resolve_cr_fault_family(case),
        "bypass_repair_signals": list(bypass_result.get("signals", [])),
        "bypass_repair_severity": str(bypass_result.get("severity", "none")),
    }


# ===========================================================================
# Per-case evaluation
# ===========================================================================

def evaluate_case(
    case: Dict,
    pred: Optional[Dict],
    keep_workspace: bool = False,
) -> Dict:
    cid = case["case_id"]
    active_subtypes = _active_cr_subtypes(case)
    primary_subtype = str(_shared_get_primary_subtype(case) or "").strip().lower()
    subtype = primary_subtype or (active_subtypes[0] if active_subtypes else "")
    prov = case.get("provenance_type", "")
    diff = case.get("difficulty", "")

    base = {
        "case_id": cid,
        "task_subtype": subtype,
        "completion_tree_id": case.get("completion_tree_id") or "cr_default_v1",
        "task_subtypes": active_subtypes,
        "provenance_type": prov,
        "difficulty": diff,
        "apply_success": False,
        "checker_results": {},
        "failure_modes": [],
        "strong_judge_needed": False,
        "strong_judge_reason": "",
        "notes": [],
    }
    workspace_source = "patch_apply_workspace"

    if bool(case.get("needs_llm_judge", False)):
        base["llm_judge"] = {
            "requested": False,
            "status": "forbidden",
            "reason": "compilation_repair is script-only; case must not request LLM judge",
            "semantic_score": None,
            "judge_breakdown": {},
            "aggregator_breakdown": {},
            "invalid_reasons": ["llm_judge_forbidden_for_family"],
        }
        base.update(dict(
            repair_success=0.0,
            error_elimination=0.0,
            preserve_correctness=0.0,
            completion_task=0.0,
            completion_hard=0.0,
            completion=0.0,
            completion_soft=0.0,
            interaction_cost=1.0,
            precision_penalty=1.0,
            failure_modes=["llm_judge_forbidden_for_family"],
        ))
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

    if not active_subtypes:
        return _missing_subtypes_checker_result(base, active_subtypes, [subtype])

    missing_subtypes = [st for st in active_subtypes if st not in CR_SUBTYPE_CHECKERS]
    if missing_subtypes:
        return _missing_subtypes_checker_result(base, active_subtypes, missing_subtypes)

    required_checkers_set: Set[str] = set()
    for st in active_subtypes:
        required_checkers_set.update(_shared_required_checker_names_for_subtype(st, CR_SUBTYPE_SPECS))
    required_checkers = sorted(required_checkers_set)

    missing_impl = _shared_validate_required_checker_implementations(required_checkers, CHECKER_FUNCTIONS)
    if missing_impl:
        base["checker_results"]["check_required_checker_registry"] = {
            "passed": False,
            "score": None,
            "reason": f"required checker implementation missing: {missing_impl}",
            "active_subtypes": active_subtypes,
        }
        base.update(dict(
            repair_success=0.0,
            error_elimination=0.0,
            preserve_correctness=0.0,
            completion_task=0.0,
            completion_hard=0.0,
            completion=0.0,
            completion_soft=0.0,
            interaction_cost=1.0,
            precision_penalty=1.0,
            failure_modes=["missing_required_checker"],
        ))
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
                "active_subtypes": active_subtypes,
            },
        )

    # No prediction
    if pred is None:
        base.update(dict(
            repair_success=0.0, error_elimination=0.0, preserve_correctness=0.0,
            completion_task=0.0,
            completion_hard=0.0,
            completion=0.0,
            completion_soft=0.0,
            interaction_cost=1.0,  # 最高的交互成本
            precision_penalty=1.0,  # 最高的精准度惩罚
            failure_modes=["no_prediction"]
        ))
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

    # Instead of applying a patch, we directly use the workspace modified by the runner!
    pred_status = str(pred.get("status", "") or "").strip().lower()
    workspace_path = _resolve_runner_workspace(case, pred)
    if pred_status in {"failed", "timeout"} and workspace_path:
        base["notes"].append(
            "runner_status_failed_but_workspace_present: evaluating final workspace state"
        )

    if not workspace_path or not os.path.exists(workspace_path):
        patch = _prediction_diff(pred)
        if patch.strip():
            try:
                ws = prepare_workspace(case)
            except RepoSnapshotUnresolvableError as exc:
                base["checker_results"]["prepare_workspace"] = {
                    "passed": False,
                    "score": None,
                    "reason": str(exc),
                }
                base.update(dict(
                    repair_success=0.0,
                    error_elimination=0.0,
                    preserve_correctness=0.0,
                    completion=0.0,
                    completion_soft=0.0,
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
                        "prediction_status": str(pred.get("status", "") or "").strip().lower(),
                        "workspace_source": "prediction_diff",
                        "apply_success": False,
                    },
                )

            workspace_source = "prediction_diff"
            apply_r = check_patch_apply(patch, ws)
            base["apply_success"] = apply_r["passed"]
            base["checker_results"]["check_patch_apply"] = apply_r
            if not apply_r["passed"]:
                cleanup_workspace(case, keep=keep_workspace)
                base.update(dict(
                    repair_success=0.0,
                    error_elimination=0.0,
                    preserve_correctness=0.0,
                    completion=0.0,
                    completion_soft=0.0,
                    interaction_cost=1.0,
                    precision_penalty=1.0,
                    failure_modes=["patch_not_applied"],
                ))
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
            raw_workspace_path = str(pred.get("workspace_path", "") or "").strip()
            reason = (
                f"runner workspace missing: {raw_workspace_path or workspace_path or '<empty>'}; "
                "prediction contains no runner-captured diff for replay"
            )
            logger.warning(reason)
            base.update(dict(
                repair_success=0.0,
                error_elimination=0.0,
                preserve_correctness=0.0,
                completion=0.0,
                completion_soft=0.0,
                interaction_cost=1.0,
                precision_penalty=1.0,
                failure_modes=["missing_runner_workspace", "missing_prediction_diff"],
            ))
            return _attach_invalid_metadata(
                base,
                valid=False,
                invalid_stage="runner",
                invalid_code="missing_prediction_diff",
                invalid_reasons=["missing_prediction_diff", reason],
                runtime_status_snapshot={
                    "prediction_present": True,
                    "prediction_status": str(pred.get("status", "") or "").strip().lower(),
                    "workspace_source": "missing",
                    "apply_success": False,
                },
            )
    else:
        logger.info("Using runner-provided workspace directly. Extracting diff...")
        ws = workspace_path
        workspace_source = "runner_workspace"

        canonical_delta = _canonical_workspace_delta(ws)
        patch = canonical_delta.patch_text
        base["canonical_delta_touched_paths"] = canonical_delta.touched_paths
        base["canonical_delta_ignored_paths"] = canonical_delta.ignored_paths

        # Since files are already modified in the workspace, patch application is automatically successful
        apply_r = {
            "passed": True if patch else False,
            "score": 1.0 if patch else 0.0,
            "reason": "Canonical workspace delta extracted from final runner snapshot" if patch else "no canonical workspace delta extracted",
        }
        base["apply_success"] = apply_r["passed"]
        base["checker_results"]["check_patch_apply"] = apply_r

    # Stage 2
    cr = base["checker_results"]

    # Build
    build_r = check_compile_fail_to_pass(case, ws)
    cr["check_compile_fail_to_pass"] = build_r

    if bool(build_r.get("infrastructure_failure")):
        missing_tools = [str(item) for item in build_r.get("missing_tools", []) if str(item).strip()]
        if not keep_workspace and workspace_source == "patch_apply_workspace":
            shutil.rmtree(ws, ignore_errors=True)
        base["case_context"] = case
        base.update(dict(
            repair_success=0.0,
            error_elimination=0.0,
            preserve_correctness=0.0,
            completion_task=0.0,
            completion_hard=0.0,
            completion=0.0,
            completion_soft=0.0,
            interaction_cost=1.0,
            precision_penalty=0.0,
            failure_modes=["tex_toolchain_missing"],
        ))
        return _attach_invalid_metadata(
            base,
            valid=False,
            invalid_stage="infra",
            invalid_code="tex_toolchain_missing",
            invalid_reasons=[
                "tex_toolchain_missing",
                *[f"missing_tool:{tool}" for tool in missing_tools],
            ],
            runtime_status_snapshot={
                "prediction_present": True,
                "prediction_status": str(pred.get("status", "") or "").strip().lower(),
                "workspace_source": workspace_source,
                "apply_success": bool(base.get("apply_success")),
                "compile_passed": None,
                "missing_tools": missing_tools,
            },
        )

    # Repair success = compile passes
    repair_success = 1.0 if build_r.get("passed") else 0.0

    # Error elimination
    elim_r = check_original_error_eliminated(case, ws, build_r)
    cr["check_original_error_eliminated"] = elim_r
    error_elim = elim_r.get("score", 0.0) or 0.0

    # Fault-restore check is reported for diagnostics; the runtime_case/v1
    # success gate is outcome-based.
    fault_restore_r = check_all_injected_faults_restored(
        case,
        ws,
        build_pass=build_r.get("passed"),
        error_eliminated=elim_r.get("passed"),
        build_result=build_r,
    )
    cr["check_all_injected_faults_restored"] = fault_restore_r

    # Artifact
    artifact_r = check_output_artifact_exists(case, ws)
    cr["check_output_artifact_exists"] = artifact_r

    # Ref/cite regression
    refcite_r = check_ref_label_bib_regression(case, patch, ws, build_r)
    cr["check_ref_label_bib_regression"] = refcite_r

    # New error regression
    new_err_r = check_new_error_regression(build_r)
    cr["check_new_error_regression"] = new_err_r

    # Warning regression
    warning_r = check_warning_regression(case, ws, build_r)
    cr["check_warning_regression"] = warning_r
    bib_metadata_r = check_bibliography_record_metadata_preserved(case, ws)
    cr["check_bibliography_record_metadata_preserved"] = bib_metadata_r
    policy_clean_required = requires_policy_clean_log(case)
    outcome_r = check_cr_outcome_contract(
        case,
        build_r,
        error_elim_result=elim_r,
        refcite_result=refcite_r,
        warning_result=warning_r,
    )
    cr["check_cr_outcome_contract"] = outcome_r

    # Preserve correctness
    preserve_correctness = 1.0
    if policy_clean_required and refcite_r.get("passed") is False:
        preserve_correctness -= refcite_r.get("score", 0.0)
    preserve_correctness = max(0.0, preserve_correctness)

    # Edit cost sub-scores
    scope_r = check_diff_scope(case, patch)
    cr["check_diff_scope"] = scope_r

    forbidden_r = check_forbidden_edits(case, patch)
    cr["check_forbidden_edits"] = forbidden_r

    chain_r = check_build_chain_correct(case, patch)
    cr["check_build_chain_correct"] = chain_r

    # Subtype-specific (multi-subtype): execute all declared subtype checkers.
    subtype_checker_results: Dict[str, Dict[str, Any]] = {}
    for st in active_subtypes:
        checker = CR_SUBTYPE_CHECKERS[st]
        subtype_r = checker(case, ws, build_r)
        checker_name = f"check_{st}"
        cr[checker_name] = subtype_r
        subtype_checker_results[checker_name] = subtype_r

    subtype_required_checks_pass = all(
        result.get("passed") is True
        for result in subtype_checker_results.values()
    ) if subtype_checker_results else False

    cr["check_required_checker_registry"] = {
        "passed": True,
        "score": 1.0,
        "reason": "all required checkers have executable implementations",
        "active_subtypes": active_subtypes,
    }

    required_unverifiable = _shared_required_checker_unverifiable(cr, required_checkers)
    if required_unverifiable:
        base.update(dict(
            repair_success=0.0,
            error_elimination=0.0,
            preserve_correctness=0.0,
            completion_task=0.0,
            completion_hard=0.0,
            completion=0.0,
            completion_soft=0.0,
            interaction_cost=1.0,
            precision_penalty=1.0,
            failure_modes=["unverifiable_required_checks"],
        ))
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
            },
        )

    # Success policy (hard): compile success + error eliminated + no new
    # regression + subtype-specific checks + (when fault contract exists)
    # fault restore pass.
    no_new_regression = (
        new_err_r.get("passed") is True
        and ((refcite_r.get("passed") is True and warning_r.get("passed") is True) if policy_clean_required else True)
    )
    final_state_score = compute_final_state_score(
        build_passed=new_err_r.get("passed") is True,
        refcite_passed=refcite_r.get("passed") is True,
        warning_passed=warning_r.get("passed") is True,
        policy_clean_required=policy_clean_required,
    )
    fault_contract_expected = _fault_contract_expected(case)
    fault_contract_ok = fault_restore_r.get("passed") is True
    outcome_contract_ok = outcome_r.get("passed") is True
    bib_metadata_ok = bib_metadata_r.get("passed") is not False
    completion_task = (
        _as_float01(fault_restore_r.get("score"))
        if fault_contract_expected
        else _as_float01(outcome_r.get("score"))
    )

    repair_success_hard = 1.0 if (
        build_r.get("passed") is True
        and elim_r.get("passed") is True
        and no_new_regression
        and outcome_contract_ok
        and bib_metadata_ok
        and (not fault_contract_expected or fault_contract_ok)
        and subtype_required_checks_pass
    ) else 0.0
    repair_success = repair_success_hard

    scope_exc = scope_r.get("score", 0.0) or 0.0
    forbidden_cost = forbidden_r.get("score", 0.0) or 0.0
    regression_cost = 0.0
    if build_r.get("passed") is False: regression_cost += 0.5
    if policy_clean_required and refcite_r.get("passed") is False: regression_cost += refcite_r.get("score", 0.0) * 0.5
    regression_cost = min(1.0, regression_cost)
    intrusive_cost = chain_r.get("score", 0.0) or 0.0

    completion_soft = compute_completion_soft(repair_success, error_elim, preserve_correctness)
    completion_hard = 1.0 if float(repair_success_hard or 0.0) >= 1.0 else 0.0
    legacy_completion_scheme_c = compute_legacy_completion_scheme_c(
        completion_task=completion_task,
        error_eliminated=(elim_r.get("passed") is True),
        no_new_regression=final_state_score,
    )

    # 计算新的指标体系
    # 1. Interaction Cost（交互成本）
    interaction_result = compute_interaction_cost(pred)
    interaction_cost = float(interaction_result.get("interaction_cost") or 0.0)

    # 2. Precision Penalty（精准度惩罚）
    # 计算实际修改的行数
    actual_added, actual_removed = _diff_lines(patch)
    actual_modified_lines = len(actual_added) + len(actual_removed)
    precision_result = compute_precision_penalty(
        case,
        patch,
        actual_modified_lines,
        checker_results=cr,
        touched_files=_touched_files(patch),
    )
    precision_penalty = precision_result["precision_penalty"]
    precision_components = precision_result.get("precision_penalty_components", {})
    precision_components_detailed = precision_result.get("precision_penalty_components_detailed", {})
    precision_component_failure_modes = precision_result.get("precision_penalty_failure_modes", [])

    # Failure modes
    fms = []
    if not build_r.get("passed"): fms.append("compile_regression")
    if not elim_r.get("passed"): fms.append("original_error_not_eliminated")
    if outcome_r.get("passed") is False:
        fms.append("outcome_contract_incomplete")
    if fault_contract_expected and not fault_contract_ok:
        fms.append("fault_restore_incomplete")
    if not bib_metadata_ok:
        fms.append("bibliography_metadata_changed")
    if subtype_checker_results and not subtype_required_checks_pass:
        fms.append("subtype_gate_not_satisfied")
    if (precision_components.get("forbidden_edit_penalty", 0.0) or 0.0) > 0:
        fms.append("forbidden_region_modified")
    if max(
        float(precision_components_detailed.get("diff_excess_penalty", 0.0) or 0.0),
        float(precision_components_detailed.get("scope_drift_penalty", 0.0) or 0.0),
    ) >= 0.4:
        fms.append("over_rewrite")
    if (precision_components_detailed.get("under_fix_penalty", 0.0) or 0.0) > 0:
        fms.append("under_fix")
    if (precision_components_detailed.get("new_refcite_regression_penalty", 0.0) or 0.0) > 0:
        fms.append("ref_label_bib_regression")
    if (precision_components.get("bypass_repair_penalty", 0.0) or 0.0) >= 1.0:
        fms.append("bypass_repair")
    elif (precision_components.get("bypass_repair_penalty", 0.0) or 0.0) >= 0.5:
        fms.append("bypass_repair_suspected")
    if interaction_result.get("token_record_status") == "not_found":
        fms.append("token_not_found")
    for fm in precision_component_failure_modes:
        if fm not in fms:
            fms.append(fm)
    if 0 < completion_soft < 0.5:
        fms.append("partial_success")

    if not keep_workspace and workspace_source == "patch_apply_workspace":
        shutil.rmtree(ws, ignore_errors=True)

    critical_rule_application = _shared_apply_critical_rules(
        case=case,
        checker_results=cr,
        subtype_spec=CR_SUBTYPE_SPECS.get(subtype or (active_subtypes[0] if active_subtypes else "")),
        difficulty=diff,
        valid=True,
        completion=completion_hard,
        invalid_reasons=[],
        failure_modes=fms,
    )
    completion_hard = critical_rule_application["completion"]
    if completion_hard == 0.0:
        completion_soft = 0.0
    fms = critical_rule_application["failure_modes"]

    base.update(dict(
        case_context=case,
        patch_text=patch,
        # Completion 相关
        repair_success=round(repair_success, 4),
        error_elimination=round(error_elim, 4),
        preserve_correctness=round(preserve_correctness, 4),
        completion_task=round(completion_task, 4),
        completion_hard=round(completion_hard, 4),
        legacy_completion_scheme_c=legacy_completion_scheme_c,
        completion_soft=completion_soft,
        final_state_score=final_state_score,
        no_new_regression=bool(no_new_regression),

        # 新指标体系
        interaction_cost=interaction_cost,
        total_tokens=interaction_result.get("total_tokens"),
        num_turns=interaction_result.get("num_turns", 1),
        token_record_status=interaction_result.get("token_record_status", "not_found"),
        precision_penalty=precision_penalty,
        requires_policy_clean_log=policy_clean_required,
        actual_modified_lines=precision_result.get("actual_modified_lines", actual_modified_lines),
        min_required_lines=precision_result.get("min_required_lines", 0),
        under_fix_lines=precision_result.get("under_fix_lines", 0),
        under_fix_ratio=precision_result.get("under_fix_ratio", 0.0),
        excess_lines=precision_result.get("excess_lines", 0),
        expected_edit_budget=precision_result.get("expected_edit_budget", 0),
        budget_excess_lines=precision_result.get("budget_excess_lines", 0),
        budget_excess_ratio=precision_result.get("budget_excess_ratio", 0.0),
        precision_penalty_components=precision_components,
        precision_penalty_failure_modes=precision_component_failure_modes,

        # 保留子指标用于调试
        scope_excess=round(scope_exc, 4),
        forbidden_edit_cost=round(forbidden_cost, 4),
        regression_cost=round(regression_cost, 4),
        build_chain_intrusiveness=round(intrusive_cost, 4),

        failure_modes=fms,
        critical_rules_result=critical_rule_application["critical_rules_result"],
    ))
    return _attach_invalid_metadata(
        base,
        valid=bool(critical_rule_application["valid"]),
        invalid_stage=critical_rule_application["invalid_stage"],
        invalid_code=critical_rule_application["invalid_code"],
        invalid_reasons=critical_rule_application["invalid_reasons"],
        runtime_status_snapshot={
            "prediction_present": True,
            "prediction_status": str(pred.get("status", "") or "").strip().lower(),
            "workspace_source": workspace_source,
            "apply_success": bool(base.get("apply_success")),
            "compile_passed": build_r.get("passed"),
            "error_eliminated": elim_r.get("passed"),
            "no_new_regression": no_new_regression,
            "requires_policy_clean_log": policy_clean_required,
            "policy_clean_checks_diagnostic_only": not policy_clean_required,
            "fault_contract_expected": fault_contract_expected,
            "fault_restore_passed": fault_restore_r.get("passed"),
            "outcome_contract_passed": outcome_r.get("passed"),
            "active_subtypes": active_subtypes,
            "subtype_required_checks_passed": subtype_required_checks_pass,
            "completion_task": completion_task,
            "completion_hard": completion_hard,
            "completion_soft": completion_soft,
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
    completion_success = sum(
        1 for r in scoring_rows
        if r.get("completion") is not None and float(r.get("completion") or 0.0) >= 1.0
    )
    legacy_repair_ok = sum(
        1 for r in scoring_rows
        if float((r.get("legacy_compatibility") or {}).get("completion_hard", r.get("repair_success", 0.0)) or 0.0) >= 1.0
    )

    # Completion
    comps = [float(r.get("completion")) for r in scoring_rows if r.get("completion") is not None]
    comps_task = [float((r.get("legacy_compatibility") or {}).get("completion_task", 0.0) or 0.0) for r in scoring_rows]
    comps_hard = [float((r.get("legacy_compatibility") or {}).get("completion_hard", r.get("repair_success", 0.0)) or 0.0) for r in scoring_rows]
    comps_soft = [float((r.get("legacy_compatibility") or {}).get("completion_soft", 0.0) or 0.0) for r in scoring_rows]

    # 新指标
    interaction_costs = [float(r.get("interaction_cost")) for r in scoring_rows if r.get("interaction_cost") is not None]
    interaction_costs_all = [float(r.get("interaction_cost")) for r in results if r.get("interaction_cost") is not None]
    total_tokens = [float(r.get("total_tokens")) for r in scoring_rows if r.get("total_tokens") is not None]
    num_turns = [float(r.get("num_turns", 1) or 1) for r in scoring_rows]
    token_not_found_count = sum(1 for r in scoring_rows if r.get("token_record_status") == "not_found")
    token_not_found_count_all = sum(1 for r in results if r.get("token_record_status") == "not_found")

    fm_counts: Counter = Counter()
    by_sub: Dict[str, dict] = defaultdict(lambda: {"count": 0, "c": [], "ct": [], "ch": [], "cs": [], "ic": []})
    by_diff: Dict[str, dict] = defaultdict(lambda: {"count": 0, "c": [], "ct": [], "ch": [], "cs": [], "ic": []})
    by_prov: Dict[str, dict] = defaultdict(lambda: {"count": 0, "c": [], "ct": [], "ch": [], "cs": [], "ic": []})

    for r in scoring_rows:
        for fm in r.get("failure_modes", []):
            fm_counts[fm] += 1
        st = r.get("task_subtype", "?")
        by_sub[st]["count"] += 1
        if r.get("completion") is not None:
            by_sub[st]["c"].append(float(r.get("completion")))
        legacy = r.get("legacy_compatibility") or {}
        by_sub[st]["ct"].append(float(legacy.get("completion_task", 0.0) or 0.0))
        by_sub[st]["ch"].append(float(legacy.get("completion_hard", r.get("repair_success", 0.0)) or 0.0))
        by_sub[st]["cs"].append(float(legacy.get("completion_soft", 0.0) or 0.0))
        if r.get("interaction_cost") is not None:
            by_sub[st]["ic"].append(float(r.get("interaction_cost")))

        d = r.get("difficulty", "?")
        by_diff[d]["count"] += 1
        if r.get("completion") is not None:
            by_diff[d]["c"].append(float(r.get("completion")))
        legacy = r.get("legacy_compatibility") or {}
        by_diff[d]["ct"].append(float(legacy.get("completion_task", 0.0) or 0.0))
        by_diff[d]["ch"].append(float(legacy.get("completion_hard", r.get("repair_success", 0.0)) or 0.0))
        by_diff[d]["cs"].append(float(legacy.get("completion_soft", 0.0) or 0.0))
        if r.get("interaction_cost") is not None:
            by_diff[d]["ic"].append(float(r.get("interaction_cost")))

        pv = r.get("provenance_type", "?")
        by_prov[pv]["count"] += 1
        if r.get("completion") is not None:
            by_prov[pv]["c"].append(float(r.get("completion")))
        legacy = r.get("legacy_compatibility") or {}
        by_prov[pv]["ct"].append(float(legacy.get("completion_task", 0.0) or 0.0))
        by_prov[pv]["ch"].append(float(legacy.get("completion_hard", r.get("repair_success", 0.0)) or 0.0))
        by_prov[pv]["cs"].append(float(legacy.get("completion_soft", 0.0) or 0.0))
        if r.get("interaction_cost") is not None:
            by_prov[pv]["ic"].append(float(r.get("interaction_cost")))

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
                "legacy_compatibility_summary": {
                    "avg_completion_task": avg(v["ct"]),
                    "avg_completion_hard": avg(v["ch"]),
                    "avg_completion_soft": avg(v["cs"]),
                },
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
        "repair_success_rate": round(completion_success / n_valid, 4) if n_valid else None,
        "avg_completion": avg(comps),
        "legacy_compatibility_summary": {
            "avg_completion_task": avg(comps_task),
            "avg_completion_hard": avg(comps_hard),
            "avg_completion_soft": avg(comps_soft),
            "legacy_repair_success_rate": round(legacy_repair_ok / n_valid, 4) if n_valid else None,
        },
        "avg_interaction_cost": avg(interaction_costs) if interaction_costs else None,
        "avg_interaction_cost_all_cases": avg(interaction_costs_all) if interaction_costs_all else None,
        "total_tokens_sum": sum(total_tokens) if total_tokens else None,
        "avg_tokens_per_case": avg(total_tokens) if total_tokens else None,
        "avg_turns_per_case": avg(num_turns),
        "token_not_found_count": token_not_found_count,
        "token_not_found_count_all_cases": token_not_found_count_all,
        "by_subtype": agg(by_sub),
        "by_difficulty": agg(by_diff),
        "by_provenance_type": agg(by_prov),
        "failure_mode_counts": dict(fm_counts),
    }
    summary.update(_tree_summarize_node_results(results))
    return summary


# ===========================================================================
# CLI
# ===========================================================================

def parse_args():
    p = argparse.ArgumentParser(description="Compilation Repair Evaluator",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--cases", default="../dataset/compilation_repair/compilation_repair_runtime_cases.jsonl")
    p.add_argument("--predictions", default="predictions/compilation_repair_predictions.jsonl")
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
                    "provenance_type": case.get("provenance_type", ""),
                    "difficulty": case.get("difficulty", ""),
                    "apply_success": False,
                    "checker_results": {},
                    "failure_modes": [f"evaluation_exception:{type(exc).__name__}"],
                    "strong_judge_needed": False,
                    "strong_judge_reason": "",
                    "notes": [f"Evaluation exception: {exc}"],
                    "repair_success": 0.0,
                    "error_elimination": 0.0,
                    "preserve_correctness": 0.0,
                    "completion": 0.0,
                    "completion_soft": 0.0,
                    "interaction_cost": 1.0,
                    "precision_penalty": 1.0,
                    "total_tokens": None,
                    "num_turns": 1,
                    "token_record_status": "not_found",
                    "actual_modified_lines": 0,
                    "min_required_lines": 0,
                    "under_fix_lines": 0,
                    "under_fix_ratio": 0.0,
                    "excess_lines": 0,
                    "expected_edit_budget": 0,
                    "budget_excess_lines": 0,
                    "budget_excess_ratio": 0.0,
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
        legacy = r.get("legacy_compatibility") or {}
        logger.info(
            f"  completion={_fmt_float(r.get('completion'))}  "
            f"legacy_completion_soft={float(legacy.get('completion_soft', 0.0) or 0.0):.3f}  "
            f"interaction_cost={_fmt_float(r.get('interaction_cost'))}  "
            f"apply={'✓' if r.get('apply_success') else '✗'}"
        )

    # Save
    eval_path = out_dir / f"compilation_repair_eval_results{tag}.json"
    with open(eval_path, "w") as f: json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info(f"Results saved: {eval_path}")

    summary = summarize_results(results)
    summary["evaluated_at"] = datetime.datetime.utcnow().isoformat()+"Z"
    summary["predictions_file"] = str(args.predictions)
    sum_path = out_dir / f"compilation_repair_summary{tag}.json"
    with open(sum_path, "w") as f: json.dump(summary, f, indent=2, ensure_ascii=False)
    logger.info(f"Summary saved: {sum_path}")
    apply_rate_text = "n/a" if summary.get("apply_rate") is None else f"{float(summary['apply_rate']):.1%}"
    repair_success_rate_text = (
        "n/a" if summary.get("repair_success_rate") is None else f"{float(summary['repair_success_rate']):.1%}"
    )
    logger.info(
        f"  apply_rate={apply_rate_text}  "
        f"repair_success_rate={repair_success_rate_text}  "
        f"avg_completion={_fmt_float(summary.get('avg_completion'))}  "
        f"legacy_avg_completion_task={_fmt_float((summary.get('legacy_compatibility_summary') or {}).get('avg_completion_task'))}  "
        f"legacy_avg_completion_hard={_fmt_float((summary.get('legacy_compatibility_summary') or {}).get('avg_completion_hard'))}  "
        f"legacy_avg_completion_soft={_fmt_float((summary.get('legacy_compatibility_summary') or {}).get('avg_completion_soft'))}"
    )

    # README
    readme = out_dir / "compilation_repair_eval_README.md"
    if not readme.exists():
        readme.write_text(_readme_text())
    logger.info("Done.")


def _readme_text() -> str:
    return """\
# Compilation Repair Evaluator

## How to run

```bash
python -m latex_bench.eval.build_compilation_repair_evaluator \\
    --cases dataset/compilation_repair/compilation_repair_runtime_cases.jsonl \\
    --predictions predictions/my_run.jsonl \\
    --output-dir results/
```

## Input data organisation

```
dataset/compilation_repair/
  manifest.json
  compilation_repair_runtime_cases.jsonl   ← aggregated JSONL (one case per line)
  summary.json
  cases/
    cr_0001.json  …  cr_0020.json  ← individual case JSONs
```

## Prediction file format (JSONL)

```json
{
  "case_id": "cr_0001",
  "repo_id": "2603.11408v2",
  "output_type": "workspace_edit",
  "workspace_path": "/path/to/final/runner/workspace",
  "workspace_diff": "diagnostic canonical delta, optional compatibility field",
  "metadata": {"backend": "openai", "model_name": "gpt-4o", "run_name": "pilot"}
}
```

Agents edit the workspace directly; they are not required to output a diff.
The evaluator computes the official canonical repository delta from
`workspace_path` and ignores LaTeX build/cache artifacts. `patch_text` remains
only a compatibility fallback when the final workspace snapshot is unavailable.

## Metrics

| Metric | Formula | 说明 |
|--------|---------|------|
| Completion | `cr_default_v1` hierarchical completion tree root score | 唯一官方总分 |
| Node Results | all gate / weighted / leaf node scores | 失败分析与能力维度分析 |
| Gate Failures | failed required children for gate nodes | hard constraints；任一根路径 gate 失败则 Completion=0 |
| Legacy Compatibility | legacy `completion_task` / `completion_hard` / `completion_soft` values | 诊断对照；不作为官方总分 |
| Interaction Cost | 0.70·token_cost + 0.30·turn_cost | 交互成本（基于 Token + 轮数，0-1，越低越好） |
| Precision Penalty | max(component penalties) | 编辑纪律聚合惩罚（0-1，越低越好） |

### Success policy

Official `completion` is produced only by the completion tree:

- `DeliverableGate`: patch applied and required artifact exists
- `ProtectedContentGate`: forbidden files untouched and protected content intact
- `WeightedTaskScore`: `0.95 * TaskCompletion + 0.05 * UnrelatedContentPreservation`
- `TaskCompletion`: `0.70 * FaultCoverage + 0.15 * OutcomeContract + 0.15 * BuildIntegrity`
- `FaultCoverage`: per-fault observable or semantic restoration; exact fragment restoration is only one accepted proof path
- `BuildIntegrity`: clean build plus build/reference/bibliography convergence

Legacy hard/soft/task scores are retained under `legacy_compatibility` only.

### 独立指标说明

**Interaction Cost（交互成本）：**
- `token_cost`: min(1.0, total_tokens / 10000.0)
- `turn_cost`: min(1.0, num_turns / 10.0)
- 衡量 Agent 解决问题所需的资源消耗

**Deprecated metrics：**
- 旧 `precision_penalty` 仅可保留在 `deprecated_metrics` 兼容命名空间。
- 官方 completion、主 summary、排序和 skill evolution 不再使用它。

## Currently implemented checkers (rule-based)

- check_patch_apply
- check_compile_fail_to_pass  (requires pdflatex/bibtex on PATH)
- check_original_error_eliminated
- check_output_artifact_exists
- check_forbidden_edits
- check_diff_scope
- check_new_error_regression
- check_ref_label_bib_regression
- check_build_chain_correct
- check_undefined_cs_resolved  (subtype-specific)
- check_bib_pipeline_success   (subtype-specific)

## Stubs (not yet fully implemented)

- check_engine_match        (needs runtime engine detection)
- check_hidden_build_anomaly_resolved  (case-by-case logic)

## Extending to new subtypes

1. Add a `check_<subtype>_resolved` function.
2. Call it in `evaluate_case()` when `subtype == "<subtype>"`.
3. Feed its score into `preserve_correctness` or `error_elim`.

## naturally_occurring vs controlled_repair

Both case types are evaluated identically. The `provenance_type` field is
used for stratified reporting in `by_provenance_type` summary stats.
"""


if __name__ == "__main__":
    main()
