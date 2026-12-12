#!/usr/bin/env python3
"""
Project Understanding Evaluator
==================================
Evaluates agent predictions for Project Understanding tasks.

Project Understanding is primarily a Q&A / analysis task (no patch required).
Predictions are JSON structured answers, free-text, or outlines.

Evaluation strategy:
  - Script checks: factual/structural diagnostics for every registered subtype
  - LLM judge: required only for semantic subtypes whose registry mode is script+llm

New runs have one official score, ``completion``, computed only by the frozen
PU completion tree.  Interaction/token cost is reported separately.  PU has no
official precision penalty.

Usage:
  python build_project_understanding_evaluator.py \
      --cases     ../dataset/project_understanding/project_understanding_runtime_cases.jsonl \
      --predictions predictions/my_run.jsonl
"""
from __future__ import annotations

import argparse, datetime, json, logging, os, re, shlex, shutil, sys, tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import jsonschema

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
        runtime_repo_snapshot,
        runtime_scope,
    )
except Exception:  # pragma: no cover - direct script invocation fallback
    from utils.runtime_case_contract import (
        RuntimeCaseValidationError,
        assert_runtime_case_v1,
        inflate_runtime_case_for_evaluator,
        runtime_public_instruction,
        runtime_repo_snapshot,
        runtime_scope,
    )

PROJECT_ROOT = PROGRAM_ROOT
EVALUATOR_TASK_FAMILY = "project_understanding"
EVALUATOR_OUTPUT_STEM = "project_understanding"
EVALUATOR_DISPLAY_NAME = "Project Understanding Evaluator"
DEFAULT_CASES_PATH = str(
    PROJECT_ROOT / "dataset/project_understanding/project_understanding_runtime_cases.jsonl"
)
DEFAULT_PREDICTIONS_PATH = "predictions/project_understanding_predictions.jsonl"

try:
    from latex_bench.eval.token_usage import compute_interaction_cost_from_metadata as _shared_interaction_cost
except Exception:  # pragma: no cover - direct script invocation fallback
    _shared_interaction_cost = None

try:
    from latex_bench.config.subtypes.loader import load_subtype_registry
    from latex_bench.eval.completion_tree import (
        binary_leaf as _tree_binary_leaf,
        derived_leaf as _tree_derived_leaf,
        finalize_with_completion_tree as _tree_finalize_result,
        leaf_from_checker as _tree_leaf_from_checker,
        summarize_node_results as _tree_summarize_node_results,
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
    from config.subtypes.loader import load_subtype_registry
    from eval.completion_tree import (
        binary_leaf as _tree_binary_leaf,
        derived_leaf as _tree_derived_leaf,
        finalize_with_completion_tree as _tree_finalize_result,
        leaf_from_checker as _tree_leaf_from_checker,
        summarize_node_results as _tree_summarize_node_results,
    )
    from eval.evaluator_protocol import (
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

try:
    from latex_bench.eval.judging import aggregator as shared_judging_aggregator
    from latex_bench.eval.judging import evidence as shared_judging_evidence
    from latex_bench.eval.judging import rubrics as shared_judging_rubrics
    from latex_bench.eval.judging import runner as shared_judging_runner
except Exception:  # pragma: no cover - direct script invocation fallback
    shared_judging_aggregator = None
    shared_judging_evidence = None
    shared_judging_rubrics = None
    shared_judging_runner = None

SUBTYPE_ALIASES = {
}

SEMANTIC_SUBTYPES = {
    "abstract_summarization",
    "version_diff_understanding",
    "factual_qa_from_content",
    "methodology_comprehension",
    "contribution_limitation_extraction",
    "full_project_qa",
    "targeted_change_proposal",
    "comprehensive_project_report",
}

RULE_BASED_SUBTYPES = {
    "project_structure_survey", "dependency_graph", "package_inventory",
    "citation_usage_analysis", "bib_entry_analysis", "section_outline_extraction",
    "figure_table_inventory", "equation_inventory", "build_configuration_analysis",
    "cross_reference_map", "author_affiliation_extraction",
    "figure_inventory", "package_inventory", "bibliography_basic",
    "label_ref_analysis", "theorem_environment", "author_extraction"
}

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger("pu_evaluator")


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
    return _finalize_pu_completion_tree_result(payload)


_PU_LEGACY_COMPLETION_FIELDS = (
    "answer_correctness",
    "completeness",
    "factual_grounding",
    "llm_semantic_completion",
    "completion_breakdown",
    "completion_fallback_report",
)


def _pu_leaf_results(payload: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    checker_results = payload.get("checker_results") if isinstance(payload.get("checker_results"), dict) else {}
    answer_present = bool(payload.get("answer_present"))
    primary_leaf = _tree_leaf_from_checker(checker_results, "check_primary", score_mode="score")
    completeness_leaf = _tree_leaf_from_checker(checker_results, "check_completeness", score_mode="score")
    grounding_leaf = _tree_leaf_from_checker(checker_results, "check_grounding_verifier", score_mode="score")
    subtype = normalize_task_subtype(str(payload.get("task_subtype") or payload.get("raw_task_subtype") or ""))
    primary_result = checker_results.get("check_primary") if isinstance(checker_results.get("check_primary"), Mapping) else {}
    if "check_output_schema" in checker_results:
        schema_leaf = _tree_leaf_from_checker(checker_results, "check_output_schema", score_mode="binary_passed")
    elif (
        subtype == "pu_submission_readiness_review"
        and isinstance(primary_result, Mapping)
        and bool(primary_result.get("report_format_valid"))
    ):
        schema_leaf = _tree_derived_leaf(
            1.0,
            passed=True,
            reason=f"submission_readiness_{primary_result.get('answer_contract_mode') or 'report'}_contract",
            checker_name="check_primary",
        )
    else:
        schema_passed = bool(completeness_leaf.get("passed"))
        schema_leaf = _tree_derived_leaf(
            1.0 if schema_passed else 0.0,
            passed=schema_passed,
            checker_name="check_completeness",
            reason="legacy_result_without_check_output_schema; binary completeness fallback",
        )
    llm_judge = checker_results.get("llm_judge") if isinstance(checker_results.get("llm_judge"), Mapping) else {}
    llm_judge_score = llm_judge.get("score") if isinstance(llm_judge, Mapping) else None
    if (
        isinstance(llm_judge, Mapping)
        and not bool(llm_judge.get("skipped"))
        and isinstance(llm_judge_score, (int, float))
        and not isinstance(llm_judge_score, bool)
    ):
        core_leaf = _tree_leaf_from_checker(checker_results, "llm_judge", source="llm_judge", score_mode="score")
    else:
        core_leaf = primary_leaf
    repo_unchanged = not bool(payload.get("workspace_diff_present", False))
    return {
        "answer_present": _tree_binary_leaf(answer_present, checker_name="answer_present"),
        "output_schema_valid": schema_leaf,
        "repo_unchanged": _tree_binary_leaf(repo_unchanged, checker_name="repo_unchanged"),
        "core_answer_correct": core_leaf,
        "answer_complete": completeness_leaf,
        "evidence_grounded": grounding_leaf,
    }


def _finalize_pu_completion_tree_result(payload: Dict[str, Any]) -> Dict[str, Any]:
    payload.setdefault("task_family", EVALUATOR_TASK_FAMILY)
    case_context = payload.get("case_context") if isinstance(payload.get("case_context"), Mapping) else payload.get("case")
    tree_case = case_context if isinstance(case_context, Mapping) else payload
    finalized = dict(
        _tree_finalize_result(
            payload,
            tree_id=str(tree_case.get("completion_tree_id") or "pu_default_v1"),
            leaf_results=_pu_leaf_results(payload),
            legacy_debug_fields=_PU_LEGACY_COMPLETION_FIELDS,
            deprecated_metric_fields=("precision_penalty",),
        )
    )
    return _apply_pu_critical_actions_to_completion_tree(finalized)


def _apply_pu_critical_actions_to_completion_tree(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Apply subtype critical-rule actions after the completion tree is built."""
    if payload.get("completion") is None:
        return payload
    critical = payload.get("critical_rules_result")
    actions = critical.get("applied_actions") if isinstance(critical, Mapping) else None
    if not isinstance(actions, list) or not actions:
        return payload

    original = max(0.0, min(1.0, float(payload.get("completion", 0.0) or 0.0)))
    adjusted = original
    applied: List[Dict[str, Any]] = []
    score_zero_rules: List[str] = []
    for row in actions:
        if not isinstance(row, Mapping):
            continue
        action = str(row.get("action") or "").strip().lower()
        rule_id = str(row.get("rule_id") or "<missing_rule_id>").strip()
        before = adjusted
        if action == "score_zero":
            adjusted = 0.0
            score_zero_rules.append(rule_id)
        elif action.startswith("cap:"):
            try:
                adjusted = min(adjusted, max(0.0, min(1.0, float(action.split(":", 1)[1]))))
            except (TypeError, ValueError):
                continue
        elif action.startswith("penalty:"):
            try:
                adjusted = max(0.0, adjusted - max(0.0, float(action.split(":", 1)[1])))
            except (TypeError, ValueError):
                continue
        else:
            continue
        applied.append({"rule_id": rule_id, "action": action, "score_before": before, "score_after": adjusted})

    if not applied:
        return payload
    payload["completion"] = adjusted
    nodes = payload.get("node_results") if isinstance(payload.get("node_results"), dict) else {}
    root = next(
        (node for node in nodes.values() if isinstance(node, dict) and node.get("type") == "root"),
        None,
    )
    if isinstance(root, dict):
        root["pre_critical_rule_score"] = original
        root["score"] = adjusted
        root["passed"] = bool(adjusted >= 1.0 and root.get("passed"))
        root["critical_rule_adjustments"] = applied
        if score_zero_rules:
            nodes["CriticalRuleGate"] = {
                "id": "CriticalRuleGate",
                "type": "gate",
                "score": 0.0,
                "passed": False,
                "child_scores": {rule_id: 0.0 for rule_id in score_zero_rules},
                "failed_children": score_zero_rules,
            }
            root.setdefault("gate_scores", {})["CriticalRuleGate"] = 0.0
            gate_failures = payload.setdefault("gate_failures", [])
            gate_failures.append({"gate": "CriticalRuleGate", "failed_children": score_zero_rules})
    return payload


def _normalize_pu_checker_results(checker_results: Dict[str, Any]) -> Dict[str, Any]:
    payload = {"checker_results": checker_results}
    _shared_normalize_checker_results(payload)
    return payload["checker_results"]


def _ensure_pu_subtype_registered(case: Dict[str, Any]) -> Tuple[bool, str, str]:
    normalized_case = {"primary_subtype": normalize_task_subtype(_shared_get_primary_subtype(case))}
    return _shared_ensure_subtype_registered(normalized_case, PU_SUBTYPE_SPECS)


def _build_invalid_pu_result(
    case: Dict[str, Any],
    *,
    invalid_stage: str,
    invalid_code: str,
    invalid_reasons: Optional[List[str]] = None,
    pred: Optional[Dict[str, Any]] = None,
    checker_results: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    raw_subtype = str(_shared_get_primary_subtype(case) or "")
    subtype = normalize_task_subtype(raw_subtype)
    result = {
        "case_id": case.get("case_id", ""),
        "task_subtype": subtype,
        "raw_task_subtype": raw_subtype,
        "question_type": case.get("question_type", ""),
        "difficulty": case.get("difficulty", ""),
        "answer_present": False,
        "checker_results": _normalize_pu_checker_results(checker_results or {}),
        "failure_modes": [invalid_code],
        "strong_judge_needed": True,
        "interaction_cost": None,
        "token_cost": None,
        "turn_cost": None,
        "total_tokens": None,
        "num_turns": 0,
        "token_record_status": "not_found",
        "precision_penalty": 0.0,
        "answer_correctness": 0.0,
        "completeness": 0.0,
        "factual_grounding": 0.0,
        "completion": 0.0,
        "llm_semantic_completion": None,
        "completion_breakdown": {"source": "invalid"},
        "completion_fallback_report": {"reason": invalid_code},
        "llm_judge": {
            "requested": False,
            "status": "not_requested",
            "reason": invalid_code,
            "semantic_score": None,
            "judge_breakdown": {},
            "aggregator_breakdown": {},
            "invalid_reasons": [],
        },
    }
    return _attach_invalid_metadata(
        result,
        valid=False,
        invalid_stage=invalid_stage,
        invalid_code=invalid_code,
        invalid_reasons=invalid_reasons or [invalid_code],
        runtime_status_snapshot={
            "prediction_present": isinstance(pred, dict),
            "prediction_status": (
                str((pred or {}).get("status", "") or "").strip().lower()
                if isinstance(pred, dict)
                else "missing"
            ),
            "answer_present": False,
            "llm_judge_status": "not_requested",
            "token_record_status": "not_found",
        },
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
            try:
                c = json.loads(line)
            except Exception as e:
                raise ValueError(f"invalid_case_jsonl_row path={path} line={i}: {e}") from e
            if not isinstance(c, dict):
                raise ValueError(f"invalid_case_jsonl_row path={path} line={i}")
            try:
                assert_runtime_case_v1(c, expected_task_family=EVALUATOR_TASK_FAMILY)
            except RuntimeCaseValidationError as exc:
                raise ValueError(str(exc)) from exc
            inflated = inflate_runtime_case_for_evaluator(c)
            cid = str(inflated.get("case_id", "") or "").strip()
            if not cid:
                raise ValueError(f"missing_case_id path={path} line={i}")
            if cid in cases:
                raise ValueError(f"duplicate_case_id path={path} case_id={cid} line={i}")
            cases[cid] = inflated
    logger.info(f"Loaded {len(cases)} runtime_case/v1 cases")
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
        assert_runtime_case_v1(c, expected_task_family=EVALUATOR_TASK_FAMILY)
        inflated = inflate_runtime_case_for_evaluator(c)
        cid = str(inflated["case_id"])
        if cid in cases:
            raise ValueError(f"duplicate_case_id manifest={path} case_id={cid}")
        cases[cid] = inflated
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
    logger.info(f"Loaded {len(preds)} predictions")
    return preds


def get_answer(pred: Dict) -> Any:
    """Extract the answer field from a prediction."""
    return (pred.get("answer") or pred.get("content") or
            pred.get("structured_answer") or pred.get("text") or "")


# ===========================================================================
# Rule-based checkers (per subtype)
# ===========================================================================

def _to_str(obj: Any) -> str:
    if isinstance(obj, str): return obj
    return json.dumps(obj, ensure_ascii=False)


def _normalize(s: str) -> str:
    return s.lower().strip()


def normalize_task_subtype(raw_subtype: str) -> str:
    raw = str(raw_subtype or "").strip()
    return SUBTYPE_ALIASES.get(raw, raw)


def check_file_listing_accuracy(case: Dict, answer: Any) -> Dict:
    """Verify file listing against gold_answer."""
    gold = case.get("gold_answer", {})
    gold_files = {f["path"] for f in gold.get("tex_files", [])}
    if not gold_files:
        return {"passed": None, "score": None, "reason": "no gold files to check"}
    ans_str = _to_str(answer)
    found = sum(1 for f in gold_files if Path(f).name in ans_str or f in ans_str)
    score = found / max(len(gold_files), 1)
    passed = score >= 0.8
    gold_count = gold.get("top_level_section_count")
    if gold_count is not None:
        if str(gold_count) in ans_str:
            score = min(1.0, score + 0.1)
    return {"passed": passed, "score": round(score, 3),
            "reason": f"found {found}/{len(gold_files)} files in answer"}


def check_dependency_graph(case: Dict, answer: Any) -> Dict:
    gold = case.get("gold_answer", {})
    includes = gold.get("main.tex", {}).get("includes", [])
    if not includes:
        return {"passed": None, "score": None, "reason": "no gold includes"}
    ans_str = _to_str(answer)
    found = sum(1 for inc in includes
                if Path(inc).stem in ans_str or inc in ans_str)
    score = found / max(len(includes), 1)
    return {"passed": score >= 0.8, "score": round(score, 3),
            "reason": f"found {found}/{len(includes)} includes"}


def check_package_inventory(case: Dict, answer: Any) -> Dict:
    gold = case.get("gold_answer", {})
    gold_pkgs = {p["name"] for p in gold.get("packages", [])}
    if not gold_pkgs:
        return {"passed": None, "score": None, "reason": "no gold packages"}
    ans_str = _to_str(answer)
    found = sum(1 for p in gold_pkgs if p in ans_str)
    score = found / max(len(gold_pkgs), 1)
    return {"passed": score >= 0.8, "score": round(score, 3),
            "reason": f"found {found}/{len(gold_pkgs)} packages"}


def check_custom_macro_inventory(case: Dict, answer: Any) -> Dict:
    gold = case.get("gold_answer", {})
    gold_macros = {m["name"] for m in gold.get("macros", [])}
    if not gold_macros:
        return {"passed": None, "score": None, "reason": "no gold macros"}
    ans_str = _to_str(answer)
    found = sum(1 for m in gold_macros if m in ans_str or m.lstrip("\\") in ans_str)
    score = found / max(len(gold_macros), 1)
    return {"passed": score >= 0.8, "score": round(score, 3),
            "reason": f"found {found}/{len(gold_macros)} macros"}


def check_citation_usage_analysis(case: Dict, answer: Any) -> Dict:
    gold = case.get("gold_answer", {})
    top_keys = {c["key"] for c in gold.get("top_citations", [])}
    if not top_keys:
        return {"passed": None, "score": None, "reason": "no gold citation keys"}
    ans_str = _to_str(answer)
    found = sum(1 for k in top_keys if k in ans_str)
    score = found / max(len(top_keys), 1)
    return {"passed": score >= 0.6, "score": round(score, 3),
            "reason": f"found {found}/{len(top_keys)} citation keys"}


def check_bib_entry_analysis(case: Dict, answer: Any) -> Dict:
    gold = case.get("gold_answer", {})
    total = gold.get("total_entries", 0)
    if not total:
        return {"passed": None, "score": None, "reason": "no gold total"}
    ans_str = _to_str(answer)
    tolerance = max(3, int(total * 0.1))
    for n in range(total - tolerance, total + tolerance + 1):
        if str(n) in ans_str:
            score = 0.6
            top_venues = [v["venue"] for v in gold.get("top_venues", [])]
            venue_found = sum(1 for v in top_venues if v in ans_str)
            score += 0.4 * (venue_found / max(len(top_venues), 1))
            return {"passed": score >= 0.6, "score": round(score, 3),
                    "reason": f"entry count ~{n} found, venues {venue_found}/{len(top_venues)}"}
    return {"passed": False, "score": 0.2,
            "reason": f"entry count {total} not found in answer"}


def check_section_outline(case: Dict, answer: Any) -> Dict:
    gold = case.get("gold_answer", {})
    gold_sections = [s["title"] for s in gold.get("outline", []) if s["level"] == 1]
    if not gold_sections:
        return {"passed": None, "score": None, "reason": "no gold outline"}
    ans_str = _to_str(answer)
    found = sum(1 for s in gold_sections if s in ans_str)
    score = found / max(len(gold_sections), 1)
    return {"passed": score >= 0.8, "score": round(score, 3),
            "reason": f"found {found}/{len(gold_sections)} top-level sections"}


def check_figure_table_inventory(case: Dict, answer: Any) -> Dict:
    gold = case.get("gold_answer", {})
    floats = gold.get("floats", [])
    labels = [f["label"] for f in floats if f.get("label")]
    if not labels:
        return {"passed": None, "score": None, "reason": "no gold float labels"}
    ans_str = _to_str(answer)
    found = sum(1 for l in labels if l in ans_str)
    # Also check count
    count_correct = str(len(floats)) in ans_str
    score = (found / max(len(labels), 1)) * 0.7 + (0.3 if count_correct else 0)
    return {"passed": score >= 0.6, "score": round(score, 3),
            "reason": f"labels found {found}/{len(labels)}, count_in_answer={count_correct}"}


def check_equation_inventory(case: Dict, answer: Any) -> Dict:
    gold = case.get("gold_answer", {})
    eqs = gold.get("equations", [])
    labels = [e["label"] for e in eqs if e.get("label")]
    ans_str = _to_str(answer)
    if not labels:
        return {"passed": None, "score": None, "reason": "no gold equation labels"}
    found = sum(1 for l in labels if l in ans_str)
    score = found / max(len(labels), 1)
    return {"passed": score >= 0.8, "score": round(score, 3),
            "reason": f"found {found}/{len(labels)} equation labels"}


def check_build_config(case: Dict, answer: Any) -> Dict:
    gold = case.get("gold_answer", {})
    ans_str = _to_str(answer)
    checks = []
    if gold.get("main_entry"): checks.append(gold["main_entry"] in ans_str)
    if gold.get("engine"): checks.append(gold["engine"] in ans_str)
    if gold.get("bibliography_tool"): checks.append(gold["bibliography_tool"] in ans_str)
    if gold.get("output_artifact"): checks.append(gold["output_artifact"] in ans_str)
    if not checks:
        return {"passed": None, "score": None, "reason": "no gold build config"}
    score = sum(checks) / len(checks)
    return {"passed": score >= 0.75, "score": round(score, 3),
            "reason": f"build config checks: {sum(checks)}/{len(checks)} passed"}


def check_cross_reference_map(case: Dict, answer: Any) -> Dict:
    gold = case.get("gold_answer", {})
    ans_str = _to_str(answer)
    found = sum(1 for key in gold if key in ans_str)
    if not gold:
        return {"passed": None, "score": None, "reason": "no gold cross-reference map"}
    score = found / max(len(gold), 1)
    return {"passed": score >= 0.6, "score": round(score, 3),
            "reason": f"found {found}/{len(gold)} label keys in cross-ref map"}


def check_abstract_body_sync_qa(case: Dict, answer: Any) -> Dict:
    """Check abstract sync answer for correctness."""
    gold = case.get("gold_answer", {})
    ans_str = _to_str(answer)
    # Check Q2 specifically: metric name
    if "Q2" in gold or "metric" in str(gold):
        q2_gold = gold.get("Q2", {})
        metric = q2_gold.get("metric", "") if isinstance(q2_gold, dict) else str(q2_gold)
        if metric and _normalize(metric) in _normalize(ans_str):
            return {"passed": True, "score": 0.8, "reason": f"metric '{metric}' found"}
    return {"passed": None, "score": None, "reason": "LLM judge needed for full QA"}


def check_author_extraction(case: Dict, answer: Any) -> Dict:
    gold = case.get("gold_answer", {})
    ans_str = _to_str(answer)
    score = 0.0
    if gold.get("num_authors") and str(gold["num_authors"]) in ans_str:
        score += 0.4
    if gold.get("first_author") and gold["first_author"] in ans_str:
        score += 0.4
    insts = gold.get("institutions", [])
    found_insts = sum(1 for i in insts if i in ans_str)
    score += 0.2 * (found_insts / max(len(insts), 1))
    return {"passed": score >= 0.6, "score": round(score, 3),
            "reason": f"author extraction score: {score:.2f}"}


# ── V2 Case Checkers ───────────────────────────────────────────────────────

def _extract_json_from_mixed_output(answer: Any) -> Optional[Dict]:
    """
    从混合输出中提取 JSON。
    支持三种格式：
    1. 纯 JSON 字符串
    2. 混合文本中的 {...} 代码块（尝试多个）
    3. ```json ... ``` 代码块
    """
    if isinstance(answer, dict):
        return answer

    if not isinstance(answer, str):
        return None

    answer = answer.strip()

    # 1. 尝试直接解析
    try:
        return json.loads(answer)
    except:
        pass

    # 2. 尝试提取 ```json ... ``` 代码块
    import re
    match = re.search(r'```(?:json)?\s*\n(.*?)\n```', answer, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except:
            pass

    # 3. 尝试多个 {...} 块（因为 JSON 可能在文本中间）
    candidates = []

    # 策略 A：找到包含常见 JSON 关键字的 { 块
    json_keywords = ['figures', 'packages', 'labels', 'theorem_envs', 'authors',
                     'bib_files', 'entry_count', 'caption_first_chars']

    for keyword in json_keywords:
        # 找到 keyword 的位置
        pos = answer.find(f'"{keyword}"')
        if pos != -1:
            # 向前找对应的 {
            search_start = max(0, pos - 500)  # 最多向前500个字符
            json_candidate_start = answer.rfind('{', search_start, pos)
            if json_candidate_start != -1:
                candidates.append(json_candidate_start)

    # 也添加开头附近的所有 { 位置
    for i, c in enumerate(answer[:200]):
        if c == '{':
            candidates.append(i)

    # 去重并按位置排序
    candidates = sorted(set(candidates))

    # 尝试每个候选位置
    for start in candidates:
        brace_count = 0
        in_string = False
        escape_next = False

        for i in range(start, len(answer)):
            c = answer[i]
            if escape_next:
                escape_next = False
                continue
            if c == '\\' and in_string:
                escape_next = True
                continue
            if c == '"' and not escape_next:
                in_string = not in_string
                continue
            if not in_string:
                if c == '{':
                    brace_count += 1
                elif c == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        try:
                            result = json.loads(answer[start:i+1])
                            # 验证是否包含预期的 JSON 结构
                            if isinstance(result, dict):
                                return result
                        except:
                            break

    return None


def _field_present(row: Any, keys: List[str]) -> bool:
    if not isinstance(row, dict):
        return False
    for key in keys:
        value = row.get(key)
        if value not in (None, "", []):
            return True
    return False


def _schema_required_fields(case: Dict[str, Any]) -> List[str]:
    out_fmt = case.get("expected_output_format", {})
    schemas: List[Any] = []
    if isinstance(out_fmt, dict):
        schemas.append(out_fmt.get("schema"))
    reference_answer = case.get("reference_answer")
    if isinstance(reference_answer, dict):
        schemas.append(reference_answer.get("answer_schema"))
    schemas.append(case.get("answer_schema"))
    for schema in schemas:
        if not isinstance(schema, dict):
            continue
        required = schema.get("required")
        if isinstance(required, list):
            return [str(item) for item in required if str(item).strip()]
    return []


def _public_answer_schema(case: Dict[str, Any]) -> Dict[str, Any]:
    out_fmt = case.get("expected_output_format")
    if isinstance(out_fmt, dict) and isinstance(out_fmt.get("schema"), dict):
        return dict(out_fmt["schema"])
    reference_answer = case.get("reference_answer")
    if isinstance(reference_answer, dict) and isinstance(reference_answer.get("answer_schema"), dict):
        return dict(reference_answer["answer_schema"])
    schema = case.get("answer_schema")
    return dict(schema) if isinstance(schema, dict) else {}


def _strict_output_schema_enabled(case: Dict[str, Any]) -> bool:
    if bool(case.get("strict_output_schema")):
        return True
    payload = case.get("family_payload")
    return bool(payload.get("strict_output_schema")) if isinstance(payload, dict) else False


def check_output_schema(case: Dict[str, Any], answer: Any) -> Dict[str, Any]:
    """Validate the public top-level output schema independently of answer quality."""

    if (
        normalize_task_subtype(_shared_get_primary_subtype(case)) == "pu_submission_readiness_review"
        and not _strict_output_schema_enabled(case)
        and not re.search(r"\b(?:json|structured output)\b", runtime_public_instruction(case), re.I)
    ):
        # The natural-language submission report has an internal extraction
        # schema, which is not a public requirement to return JSON.
        return {"passed": bool(answer), "score": float(bool(answer)), "reason": "natural-language review permitted"}

    required = _schema_required_fields(case)
    if not required:
        return {
            "passed": True,
            "score": 1.0,
            "reason": "no public structured-output schema required",
        }
    parsed = _extract_json_from_mixed_output(answer)
    if not isinstance(parsed, dict):
        return {
            "passed": False,
            "score": 0.0,
            "missing": required,
            "reason": "structured output is not a parseable JSON object",
        }
    missing = [field for field in required if field not in parsed]
    if not missing and _strict_output_schema_enabled(case):
        schema = _public_answer_schema(case)
        errors = sorted(jsonschema.Draft202012Validator(schema).iter_errors(parsed), key=lambda item: list(item.path))
        if errors:
            first = errors[0]
            path = "/".join(str(item) for item in first.path) or "<root>"
            return {
                "passed": False,
                "score": 0.0,
                "missing": [],
                "schema_errors": len(errors),
                "reason": f"strict JSON schema mismatch at {path}: {first.message}",
            }
    return {
        "passed": not missing,
        "score": 1.0 if not missing else 0.0,
        "missing": missing,
        "reason": f"top-level required fields present: {len(required) - len(missing)}/{len(required)}",
    }


def _looks_like_path_token(token: str) -> bool:
    text = str(token or "").strip()
    if not text:
        return False
    if "/" in text or "\\" in text:
        return True
    lowered = text.lower()
    if lowered.endswith((".tex", ".bib", ".sty", ".cls", ".png", ".jpg", ".jpeg", ".pdf", ".json", ".yaml", ".yml", ".md", ".txt")):
        return True
    return False


def _effective_required_to_answer(case: Dict[str, Any]) -> List[str]:
    raw_required = case.get("required_to_answer", [])
    normalized_required = [str(item).strip() for item in raw_required] if isinstance(raw_required, list) else []
    normalized_required = [item for item in normalized_required if item]

    def _looks_like_field_key(item: str) -> bool:
        text = str(item or "").strip()
        if not text:
            return False
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]{0,63}", text):
            return True
        if "`" in text:
            # Allow explicit field mentions like: include `figure_count`.
            backticked = re.findall(r"`([A-Za-z_][A-Za-z0-9_.-]{0,63})`", text)
            if backticked:
                return True
        return False

    if normalized_required:
        has_path_like = any(_looks_like_path_token(item) for item in normalized_required)
        all_fieldish = all(_looks_like_field_key(item) for item in normalized_required)
        if not has_path_like and all_fieldish:
            return normalized_required
    fallback = _schema_required_fields(case)
    if fallback:
        return fallback
    return normalized_required


def _try_int(value: Any) -> Optional[int]:
    try:
        if value is None:
            return None
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        text = str(value).strip()
        if not text:
            return None
        if re.fullmatch(r"-?\d+", text):
            return int(text)
        return None
    except Exception:
        return None


def _normalize_text_for_match(text: str) -> str:
    text = str(text or "")
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def _first_text_field(row: Any, keys: List[str]) -> str:
    if isinstance(row, str):
        return row.strip()
    if not isinstance(row, dict):
        return ""
    for key in keys:
        value = row.get(key)
        if value not in (None, "", []):
            return str(value).strip()
    return ""


def _normalize_latex_command_name(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    if not text.startswith("\\"):
        text = "\\" + text
    return text


def _read_relative_lines(root_dir: str, relative_path: str) -> List[str]:
    if not root_dir or not relative_path:
        return []
    try:
        candidate = Path(root_dir) / relative_path
        if not candidate.exists() or not candidate.is_file():
            return []
        try:
            text = candidate.read_text(encoding="utf-8")
        except Exception:
            text = candidate.read_text(encoding="utf-8", errors="ignore")
        return text.splitlines()
    except Exception:
        return []


def _find_excerpt_span(root_dir: str, relative_path: str, excerpt: str) -> Optional[Dict[str, Any]]:
    lines = _read_relative_lines(root_dir, relative_path)
    needle = _normalize_text_for_match(excerpt)
    if not lines or not needle:
        return None
    for index, line in enumerate(lines, start=1):
        if needle in _normalize_text_for_match(line):
            return {"file": relative_path, "start_line": index, "end_line": index, "snippet": excerpt}
    full_text = "\n".join(lines)
    normalized_full = _normalize_text_for_match(full_text)
    pos = normalized_full.find(needle)
    if pos < 0:
        return None
    prefix = normalized_full[:pos]
    start_line = prefix.count("\n") + 1
    end_line = start_line + max(0, needle.count("\n"))
    return {"file": relative_path, "start_line": start_line, "end_line": end_line, "snippet": excerpt}


def _extract_repo_root(case: Dict[str, Any]) -> str:
    repo_snapshot = runtime_repo_snapshot(case)
    if isinstance(repo_snapshot, dict):
        root = str(repo_snapshot.get("root_dir", "") or "").strip()
        if root:
            return root
    nested = (case.get("input") or {}).get("repo_snapshot", {}) if isinstance(case.get("input"), dict) else {}
    if isinstance(nested, dict):
        root = str(nested.get("root_dir", "") or "").strip()
        if root:
            return root
    return ""


def _default_grounding_file(case: Dict[str, Any]) -> str:
    try:
        scope = runtime_scope(case)
        allowed_files = [str(path).strip() for path in scope.get("allowed_files", []) if str(path).strip()]
    except Exception:
        allowed_files = [
            str(path).strip()
            for path in (case.get("allowed_files") or (case.get("scope") or {}).get("allowed_files") or [])
            if str(path).strip()
        ]
    if len(allowed_files) == 1:
        return allowed_files[0]

    try:
        repo_snapshot = runtime_repo_snapshot(case)
    except Exception:
        repo_snapshot = case.get("repo_snapshot") if isinstance(case.get("repo_snapshot"), dict) else {}
    for key in ("main_tex", "build_entry"):
        value = str((repo_snapshot or {}).get(key, "") or "").strip()
        if value:
            return value
    return "main.tex"


def _span_from_dict(node: Dict[str, Any], *, default_file: str = "main.tex") -> Optional[Dict[str, Any]]:
    file_val = ""
    for key in ("file", "path", "filename", "source_file"):
        val = node.get(key)
        if isinstance(val, str) and val.strip():
            file_val = val.strip()
            break
    if not file_val:
        file_val = default_file

    start = None
    end = None
    for key in ("start_line", "line_start", "line"):
        start = _try_int(node.get(key))
        if start is not None:
            break
    for key in ("end_line", "line_end", "line"):
        end = _try_int(node.get(key))
        if end is not None:
            break
    if start is None:
        return None
    if end is None:
        end = start
    if end < start:
        start, end = end, start

    snippet = ""
    snippet_key = ""
    for key in ("exact_snippet", "snippet", "evidence_snippet", "quote", "excerpt", "text"):
        val = node.get(key)
        if isinstance(val, str) and val.strip():
            snippet = val.strip()
            snippet_key = key
            break
    anchor = ""
    for key in ("anchor", "key", "label", "old_label", "target_old_label", "macro", "citation"):
        val = node.get(key)
        if isinstance(val, str) and val.strip():
            anchor = val.strip()
            break

    return {
        "file": file_val,
        "start_line": start,
        "end_line": end,
        "snippet": snippet,
        "snippet_key": snippet_key,
        "snippet_is_exact": snippet_key == "exact_snippet",
        "anchor": anchor,
    }


def _collect_spans_from_object(
    payload: Any,
    *,
    default_file: str = "main.tex",
    repo_root: str = "",
) -> List[Dict[str, Any]]:
    spans: List[Dict[str, Any]] = []

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            direct = _span_from_dict(node, default_file=default_file)
            if direct is not None:
                spans.append(direct)
            elif repo_root:
                excerpt = _first_text_field(node, ["snippet", "evidence_snippet", "quote", "excerpt", "text"])
                source_file = _first_text_field(node, ["file", "path", "filename", "source_file"]) or default_file
                resolved = _find_excerpt_span(repo_root, source_file, excerpt)
                if resolved is not None:
                    spans.append(resolved)
            location = node.get("location")
            if isinstance(location, dict):
                merged = dict(location)
                if "file" not in merged and "file" in node:
                    merged["file"] = node.get("file")
                if "snippet" not in merged:
                    for key in ("exact_snippet", "evidence_snippet", "snippet", "quote", "excerpt", "text"):
                        if isinstance(node.get(key), str) and node.get(key).strip():
                            merged["snippet"] = node.get(key)
                            if key == "exact_snippet":
                                merged["exact_snippet"] = node.get(key)
                            break
                if "anchor" not in merged and isinstance(node.get("anchor"), str):
                    merged["anchor"] = node.get("anchor")
                loc_span = _span_from_dict(merged, default_file=default_file)
                if loc_span is not None:
                    spans.append(loc_span)
            for value in node.values():
                _walk(value)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(payload)
    if spans:
        return spans

    # Fallback: line references from free text.
    text = payload if isinstance(payload, str) else _to_str(payload)
    fallback_spans: List[Dict[str, Any]] = []
    seen: set[Tuple[int, int]] = set()

    def _add_span(start: Optional[int], end: Optional[int] = None) -> None:
        nonlocal fallback_spans
        if start is None:
            return
        if end is None:
            end = start
        if end < start:
            start, end = end, start
        key = (int(start), int(end))
        if key in seen:
            return
        seen.add(key)
        fallback_spans.append(
            {"file": default_file, "start_line": int(start), "end_line": int(end), "snippet": ""}
        )

    # Pattern A: "line 12" / "lines 12-15" / "line 12 to 15"
    for match in re.finditer(r"line(?:s)?\s*(\d+)(?:\s*[-~–to]+\s*(\d+))?", text, flags=re.IGNORECASE):
        _add_span(_try_int(match.group(1)), _try_int(match.group(2)) if match.group(2) else None)

    # Pattern B: "l. 117" / "ll. 133, 136, 138" / "ll. 271-273"
    for match in re.finditer(r"\bll?\.\s*([\d,\s\-~–to]+)", text, flags=re.IGNORECASE):
        token_blob = str(match.group(1) or "")
        for token in re.split(r"\s*,\s*", token_blob):
            token = token.strip()
            if not token:
                continue
            range_match = re.match(r"^(\d+)\s*(?:[-~–]|to)\s*(\d+)$", token, flags=re.IGNORECASE)
            if range_match:
                _add_span(_try_int(range_match.group(1)), _try_int(range_match.group(2)))
                continue
            _add_span(_try_int(token), None)

    # Pattern C: "main.tex:117" / "main.tex#L117" / "path/to/file.tex:117-120"
    for match in re.finditer(
        r"\b([A-Za-z0-9_./\-]+\.tex)\s*(?::|#L)\s*(\d+)(?:\s*[-~–to]+\s*(\d+))?",
        text,
        flags=re.IGNORECASE,
    ):
        _add_span(_try_int(match.group(2)), _try_int(match.group(3)) if match.group(3) else None)

    if len(fallback_spans) > 24:
        return fallback_spans[:24]
    return fallback_spans


def _build_numbered_window(lines: List[str], start_line: int, end_line: int, radius: int = 8) -> Tuple[int, int, str]:
    if not lines:
        return (start_line, end_line, "")
    n = len(lines)
    win_start = max(1, int(start_line) - radius)
    win_end = min(n, int(end_line) + radius)
    numbered: List[str] = []
    for idx in range(win_start, win_end + 1):
        numbered.append(f"{idx}: {lines[idx - 1]}")
    return (win_start, win_end, "\n".join(numbered))


def check_grounding_verifier(case: Dict[str, Any], answer: Any, workspace_path: Optional[str] = None) -> Dict[str, Any]:
    parsed = _extract_json_from_mixed_output(answer)
    subtype = normalize_task_subtype(_shared_get_primary_subtype(case))
    if subtype == "pu_submission_readiness_review":
        submission_parsed, _submission_mode = _submission_parse_answer_for_review(case, answer)
        payload = submission_parsed if isinstance(submission_parsed, dict) else (parsed if parsed is not None else answer)
    else:
        payload = parsed if parsed is not None else answer
    repo_root = _extract_repo_root(case)
    default_file = _default_grounding_file(case)
    spans = _collect_spans_from_object(payload, default_file=default_file, repo_root=repo_root)
    try:
        scope = runtime_scope(case)
        allowed_files = {str(path).strip() for path in scope.get("allowed_files", []) if str(path).strip()}
    except Exception:
        allowed_files = {
            str(path).strip()
            for path in (case.get("allowed_files") or (case.get("scope") or {}).get("allowed_files") or [])
            if str(path).strip()
        }

    # De-duplicate span tuples while preserving order.
    uniq_spans: List[Dict[str, Any]] = []
    seen: set[Tuple[str, int, int, str]] = set()
    for span in spans:
        key = (
            str(span.get("file", default_file) or default_file),
            int(span.get("start_line", 0) or 0),
            int(span.get("end_line", 0) or 0),
            str(span.get("snippet", "") or ""),
            str(span.get("anchor", "") or ""),
        )
        if key in seen:
            continue
        seen.add(key)
        uniq_spans.append(span)
        if len(uniq_spans) >= 32:
            break

    line_cache_before: Dict[str, List[str]] = {}
    line_cache_after: Dict[str, List[str]] = {}
    verified_details: List[Dict[str, Any]] = []
    source_windows_before: List[Dict[str, Any]] = []
    source_windows_after: List[Dict[str, Any]] = []
    total = len(uniq_spans)
    verified = 0

    for span in uniq_spans:
        rel_file = str(span.get("file", default_file) or default_file).strip() or default_file
        start = int(span.get("start_line", 0) or 0)
        end = int(span.get("end_line", 0) or 0)
        snippet = str(span.get("snippet", "") or "")
        snippet_is_exact = bool(span.get("snippet_is_exact", False))
        anchor = str(span.get("anchor", "") or "")

        if rel_file not in line_cache_before:
            line_cache_before[rel_file] = _read_relative_lines(repo_root, rel_file)
        before_lines = line_cache_before.get(rel_file, [])
        if workspace_path:
            if rel_file not in line_cache_after:
                line_cache_after[rel_file] = _read_relative_lines(workspace_path, rel_file)
        after_lines = line_cache_after.get(rel_file, [])

        span_valid = False
        reason = ""
        snippet_ok = None
        anchor_ok = None
        if allowed_files and rel_file not in allowed_files:
            reason = "file_out_of_scope"
        elif not before_lines:
            reason = "file_missing_or_unreadable"
        elif start <= 0 or end <= 0:
            reason = "invalid_line_number"
        elif start > len(before_lines):
            reason = "line_out_of_range"
        else:
            safe_end = min(len(before_lines), max(start, end))
            segment = "\n".join(before_lines[start - 1 : safe_end])
            if snippet.strip():
                if snippet_is_exact:
                    snippet_ok = snippet in segment if snippet else True
                else:
                    norm_snippet = _normalize_text_for_match(snippet)
                    norm_segment = _normalize_text_for_match(segment)
                    snippet_ok = norm_snippet in norm_segment if norm_snippet else True
                span_valid = bool(snippet_ok)
                if not span_valid:
                    reason = "snippet_not_found_in_span"
            else:
                span_valid = True
            if span_valid and anchor.strip():
                norm_anchor = _normalize_text_for_match(anchor)
                norm_segment = _normalize_text_for_match(segment)
                anchor_ok = norm_anchor in norm_segment if norm_anchor else True
                span_valid = bool(anchor_ok)
                if not span_valid:
                    reason = "anchor_not_found_in_span"
            if span_valid:
                reason = "ok"

        if span_valid:
            verified += 1

        # Build concise line windows so judge sees cited regions instead of file head.
        if before_lines and start > 0:
            ws, we, wt = _build_numbered_window(before_lines, start, max(start, end), radius=8)
            if wt:
                source_windows_before.append(
                    {
                        "path": rel_file,
                        "range_start": ws,
                        "range_end": we,
                        "text": wt,
                        "truncated": False,
                    }
                )
        if after_lines and start > 0:
            ws, we, wt = _build_numbered_window(after_lines, start, max(start, end), radius=8)
            if wt:
                source_windows_after.append(
                    {
                        "path": rel_file,
                        "range_start": ws,
                        "range_end": we,
                        "text": wt,
                        "truncated": False,
                    }
                )

        verified_details.append(
            {
                "file": rel_file,
                "start_line": start,
                "end_line": end,
                "snippet": snippet[:300],
                "anchor": anchor[:200],
                "span_valid": span_valid,
                "snippet_match": snippet_ok,
                "anchor_match": anchor_ok,
                "reason": reason,
            }
        )

    # De-duplicate windows (file + range)
    def _dedupe_windows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        seen_keys: set[Tuple[str, int, int]] = set()
        for row in rows:
            key = (
                str(row.get("path", "")),
                int(row.get("range_start", 0) or 0),
                int(row.get("range_end", 0) or 0),
            )
            if key in seen_keys:
                continue
            seen_keys.add(key)
            out.append(row)
            if len(out) >= 8:
                break
        return out

    source_windows_before = _dedupe_windows(source_windows_before)
    source_windows_after = _dedupe_windows(source_windows_after)

    if total == 0 and subtype == "pu_submission_readiness_review" and _submission_no_required_control_report(case, payload):
        score = 1.0
        passed = True
        reason = "no_required_findings_control"
    elif total == 0:
        score = 0.0
        passed = False
        reason = "no_common_evidence_spans"
    else:
        score = round(verified / max(total, 1), 4)
        passed = score >= 0.6
        reason = f"verified_spans={verified}/{total}"

    return {
        "passed": passed,
        "score": score,
        "reason": reason,
        "total_spans": total,
        "verified_spans": verified,
        "verified_ratio": score,
        "verified_span_details": verified_details,
        "source_windows_before": source_windows_before,
        "source_windows_after": source_windows_after,
    }


def check_figure_inventory_v2(case: Dict, answer: Any) -> Dict:
    """
    V2: Check figure inventory with precision/recall and field completeness.

    评分维度：
    1. Recall (0.5): 找到所有 gold figures 的比例
    2. Precision (0.3): 找对的 figures 占输出 figures 的比例
    3. Field completeness (0.2): 每个 figure 必须有 label/file/caption

    通过标准：score >= 0.6
    """
    gold = case.get("gold_answer", {})
    expected_figures = gold.get("figures")
    if not isinstance(expected_figures, list):
        expected_figures = gold.get("top_level_figures", [])

    # Extract JSON from mixed output
    parsed = _extract_json_from_mixed_output(answer)
    if parsed is None:
        return {"passed": False, "score": 0.0, "reason": "invalid JSON in answer"}

    ans_figures = parsed.get("figures")
    if not isinstance(ans_figures, list):
        ans_figures = parsed.get("top_level_figures", [])
    if not isinstance(ans_figures, list):
        ans_figures = []

    # Extract labels
    ans_labels = {f.get("label") for f in ans_figures if f.get("label")}
    gold_labels = {f.get("label") for f in expected_figures if f.get("label")}

    # Check recall and precision
    recall = len(ans_labels & gold_labels) / max(len(gold_labels), 1)
    precision = len(ans_labels & gold_labels) / max(len(ans_labels), 1) if len(ans_labels) > 0 else 0.0

    # Check field completeness across accepted answer-schema aliases.
    def _figure_fields_ok(row: Dict[str, Any]) -> bool:
        file_present = any(k in row for k in ("filename", "file"))
        file_ok = _field_present(row, ["filename", "file"]) if file_present else True
        base_ok = (
            _field_present(row, ["label"])
            and file_ok
            and _field_present(row, ["caption", "caption_preview", "caption_first_chars"])
        )
        # New schema for figure_inventory does not require section fields.
        if not base_ok:
            return False
        if any(k in row for k in ("section_context", "section", "section_label")):
            return _field_present(row, ["section_context", "section", "section_label"])
        return True

    has_all_fields = all(_figure_fields_ok(f) for f in ans_figures)

    # Combined score
    score = 0.5 * recall + 0.3 * precision + 0.2 * has_all_fields
    passed = score >= 0.6

    return {
        "passed": passed,
        "score": round(score, 3),
        "reason": f"recall={recall:.2f} ({len(ans_labels & gold_labels)}/{len(gold_labels)}), precision={precision:.2f}, fields={has_all_fields}"
    }


def check_package_inventory_v2(case: Dict, answer: Any) -> Dict:
    """
    V2: Check package inventory with precision/recall and field completeness.

    评分维度：
    1. Recall (0.5): 找到所有 gold packages 的比例
    2. Precision (0.3): 找对的 packages 占输出 packages 的比例
    3. Field completeness (0.2): 每个 package 必须有 name/file

    通过标准：score >= 0.6
    """
    gold = case.get("gold_answer", {})
    expected_packages = gold.get("packages", [])

    parsed = _extract_json_from_mixed_output(answer)
    if parsed is None:
        return {"passed": False, "score": 0.0, "reason": "invalid JSON in answer"}

    ans_packages = parsed.get("packages", [])

    # Extract package names
    ans_names = {p.get("name") for p in ans_packages if p.get("name")}
    gold_names = {p.get("name") for p in expected_packages if p.get("name")}

    # Check recall and precision
    recall = len(ans_names & gold_names) / max(len(gold_names), 1)
    precision = len(ans_names & gold_names) / max(len(ans_names), 1) if len(ans_names) > 0 else 0.0

    # Check field completeness
    has_all_fields = all(
        p.get("name") and (p.get("file") or p.get("loaded_in"))
        for p in ans_packages
    )

    score = 0.5 * recall + 0.3 * precision + 0.2 * has_all_fields
    passed = score >= 0.6

    return {
        "passed": passed,
        "score": round(score, 3),
        "reason": f"recall={recall:.2f} ({len(ans_names & gold_names)}/{len(gold_names)}), precision={precision:.2f}, fields={has_all_fields}"
    }


def check_bibliography_basic_v2(case: Dict, answer: Any) -> Dict:
    """
    V2: Check bibliography files and entry counts.

    评分维度：
    1. Files match (0.6): 找到所有 .bib 文件
    2. Entry count accuracy (0.4): entry_count 在允许范围内

    通过标准：score >= 0.6
    """
    gold = case.get("gold_answer", {})
    expected_files = gold.get("bib_files")
    if not isinstance(expected_files, list):
        expected_files = gold.get("bib_files_loaded", [])
    # Newer schema: bibliography backend + citation audit structure
    citation_audit_gold = gold.get("citation_audit") if isinstance(gold.get("citation_audit"), dict) else {}

    parsed = _extract_json_from_mixed_output(answer)
    if parsed is None:
        return {"passed": False, "score": 0.0, "reason": "invalid JSON in answer"}

    ans_files = parsed.get("bib_files")
    if not isinstance(ans_files, list):
        ans_files = parsed.get("bib_files_loaded", [])
    if not isinstance(ans_files, list):
        ans_files = []

    # Branch A: file-list schema variant.
    if expected_files:
        if not ans_files:
            return {
                "passed": False,
                "score": 0.0,
                "reason": "answer missing bibliography file list",
            }

        # Check if all files found
        ans_filenames = {f.get("filename") for f in ans_files if isinstance(f, dict) and f.get("filename")}
        gold_filenames = {f.get("filename") for f in expected_files if isinstance(f, dict) and f.get("filename")}

        files_ok = ans_filenames == gold_filenames

        # Check entry_count/total_entries (allow ±10% tolerance).
        expected_by_name = {
            f.get("filename"): f for f in expected_files
            if isinstance(f, dict) and f.get("filename")
        }
        answer_by_name = {
            f.get("filename"): f for f in ans_files
            if isinstance(f, dict) and f.get("filename")
        }
        entry_ok = True
        for name, gold_f in expected_by_name.items():
            ans_f = answer_by_name.get(name)
            if not isinstance(ans_f, dict):
                entry_ok = False
                continue
            ans_count = ans_f.get("entry_count", ans_f.get("total_entries", 0))
            gold_count = gold_f.get("entry_count", gold_f.get("total_entries", 0))
            ans_count_i = _try_int(ans_count)
            gold_count_i = _try_int(gold_count)
            if ans_count_i is None or gold_count_i is None:
                entry_ok = False
                continue
            tolerance = max(5, int(gold_count_i * 0.1))
            entry_ok = entry_ok and abs(ans_count_i - gold_count_i) <= tolerance

        score = 0.6 * files_ok + 0.4 * entry_ok
        passed = files_ok and entry_ok

        return {
            "passed": passed,
            "score": round(score, 3),
            "reason": f"files_match={files_ok}, entry_count_ok={entry_ok}, counts={[f.get('entry_count') for f in ans_files]}"
        }

    # Branch B: newer structured audit schema.
    # Require core fields to exist; this avoids false passes on empty JSON.
    backend_ok = isinstance(parsed.get("bibliography_backend"), dict) and isinstance(
        parsed.get("bibliography_backend", {}).get("commands"), list
    ) and len(parsed.get("bibliography_backend", {}).get("commands", [])) > 0
    audit_obj = parsed.get("citation_audit")
    audit_ok = isinstance(audit_obj, dict)
    keys_ok = audit_ok and isinstance(audit_obj.get("cited_keys"), list) and isinstance(audit_obj.get("uncited_bib_keys"), list)
    counts_ok = audit_ok and isinstance(audit_obj.get("counts"), dict)
    quality_ok = isinstance(parsed.get("bib_entry_quality_issues"), list) and len(parsed.get("bib_entry_quality_issues", [])) > 0

    # Compare count fields when both sides provide them.
    count_match = True
    if counts_ok and citation_audit_gold:
        gold_counts = citation_audit_gold.get("counts", {})
        pred_counts = audit_obj.get("counts", {})
        for key in ("num_cited_keys", "num_missing_cited_keys", "num_bib_entries", "num_uncited_bib_entries"):
            g = _try_int(gold_counts.get(key))
            a = _try_int(pred_counts.get(key))
            if g is None or a is None or g != a:
                count_match = False
                break
    elif citation_audit_gold:
        count_match = False

    score = 0.25 * backend_ok + 0.25 * keys_ok + 0.25 * quality_ok + 0.25 * count_match
    passed = all([backend_ok, keys_ok, quality_ok, count_match])
    return {
        "passed": passed,
        "score": round(float(score), 3),
        "reason": (
            f"backend_ok={backend_ok}, keys_ok={keys_ok}, "
            f"quality_ok={quality_ok}, count_match={count_match}"
        ),
    }


def _reference_audit_item_identity(item: Any) -> str:
    if isinstance(item, str):
        return _normalize_text_for_match(item)
    if not isinstance(item, dict):
        return _normalize_text_for_match(item)
    identity = _first_text_field(
        item,
        [
            "id",
            "issue_id",
            "key",
            "label_key",
            "label",
            "citation_key",
            "cite_key",
            "reference",
            "ref",
            "target",
        ],
    )
    if identity:
        return _normalize_text_for_match(identity)
    return json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _reference_audit_identity_set(value: Any) -> set[str]:
    if not isinstance(value, list):
        return set()
    return {_reference_audit_item_identity(item) for item in value if _reference_audit_item_identity(item)}


def _reference_audit_set_score(gold_items: Any, answer_items: Any) -> Tuple[float, bool]:
    gold_set = _reference_audit_identity_set(gold_items)
    answer_set = _reference_audit_identity_set(answer_items)
    if not gold_set and not answer_set:
        return 1.0, True
    intersection = len(gold_set & answer_set)
    recall = intersection / max(len(gold_set), 1)
    precision = intersection / max(len(answer_set), 1)
    f1 = 0.0 if recall + precision == 0 else (2.0 * recall * precision) / (recall + precision)
    return f1, gold_set == answer_set


def _canonical_reference_issue_identity(item: Any) -> str:
    if not isinstance(item, dict):
        return ""
    kind = _normalize_text_for_match(item.get("kind"))
    key = _normalize_text_for_match(item.get("key"))
    return f"{kind}:{key}" if kind and key else ""


def _canonical_reference_issue_set(value: Any) -> set[str]:
    if not isinstance(value, list):
        return set()
    return {_canonical_reference_issue_identity(item) for item in value if _canonical_reference_issue_identity(item)}


def _canonical_reference_summary_matches(gold: Any, answer: Any) -> bool:
    if not isinstance(gold, dict) or not isinstance(answer, dict):
        return False
    gold_total = _try_int(gold.get("issue_count"))
    answer_total = _try_int(answer.get("issue_count"))
    gold_by_kind = gold.get("counts_by_kind") if isinstance(gold.get("counts_by_kind"), dict) else {}
    answer_by_kind = answer.get("counts_by_kind") if isinstance(answer.get("counts_by_kind"), dict) else {}
    normalized_gold = {
        str(key): parsed
        for key, value in gold_by_kind.items()
        if (parsed := _try_int(value)) not in (None, 0)
    }
    normalized_answer = {
        str(key): parsed
        for key, value in answer_by_kind.items()
        if (parsed := _try_int(value)) not in (None, 0)
    }
    return gold_total is not None and gold_total == answer_total and normalized_gold == normalized_answer


def check_label_ref_analysis_v2(case: Dict, answer: Any) -> Dict:
    """
    V2: Check label definitions with precision/recall and field completeness.

    评分维度：
    1. Recall (0.5): 找到所有 gold labels 的比例
    2. Precision (0.3): 找对的 labels 占输出 labels 的比例
    3. Field completeness (0.2): 每个 label 必须有 key/file/type

    通过标准：score >= 0.5
    """
    gold = case.get("gold_answer", {})
    expected_labels = gold.get("labels", [])
    # Newer schema for this subtype may not expose flat label inventory.
    summary_gold = gold.get("summary") if isinstance(gold.get("summary"), dict) else {}

    parsed = _extract_json_from_mixed_output(answer)
    if parsed is None:
        return {"passed": False, "score": 0.0, "reason": "invalid JSON in answer"}

    # Canonical deterministic label/ref/cite/bib audit contract.
    if isinstance(gold.get("issues"), list):
        gold_issues = gold.get("issues", [])
        answer_issues = parsed.get("issues") if isinstance(parsed.get("issues"), list) else []
        gold_set = _canonical_reference_issue_set(gold_issues)
        answer_set = _canonical_reference_issue_set(answer_issues)
        exact_issues = gold_set == answer_set and len(gold_set) == len(gold_issues) and len(answer_set) == len(answer_issues)
        issue_score, _ = _reference_audit_set_score(
            [{"id": identity} for identity in gold_set],
            [{"id": identity} for identity in answer_set],
        )
        summary_match = _canonical_reference_summary_matches(gold.get("summary"), parsed.get("summary"))
        structure_ok = isinstance(parsed.get("issues"), list) and isinstance(parsed.get("evidence_spans"), list)
        answer_spans = {
            str(span.get("span_id") or "").strip(): span
            for span in parsed.get("evidence_spans", [])
            if isinstance(span, dict) and str(span.get("span_id") or "").strip()
        }
        evidence_links_ok = True
        for issue in answer_issues:
            if not isinstance(issue, dict):
                evidence_links_ok = False
                continue
            key = _normalize_text_for_match(issue.get("key"))
            evidence_ids = issue.get("evidence_span_ids")
            if not key or not isinstance(evidence_ids, list) or not evidence_ids:
                evidence_links_ok = False
                continue
            for evidence_id in evidence_ids:
                span = answer_spans.get(str(evidence_id or "").strip())
                span_text = json.dumps(span, ensure_ascii=False, sort_keys=True) if isinstance(span, dict) else ""
                if not span or key not in _normalize_text_for_match(span_text):
                    evidence_links_ok = False
        score = 0.65 * issue_score + 0.20 * summary_match + 0.10 * structure_ok + 0.05 * evidence_links_ok
        return {
            "passed": bool(exact_issues and summary_match and structure_ok and evidence_links_ok),
            "score": round(float(score), 3),
            "reason": (
                f"canonical_reference_audit exact_issues={exact_issues}, "
                f"summary_match={summary_match}, structure_ok={structure_ok}, "
                f"evidence_links_ok={evidence_links_ok}"
            ),
        }

    ans_labels = parsed.get("labels", [])
    # Branch B: summary/duplicates/unused-style schema
    if not isinstance(ans_labels, list):
        ans_labels = []
    if not expected_labels and summary_gold:
        summary_pred = parsed.get("summary") if isinstance(parsed.get("summary"), dict) else {}
        duplicates_pred = parsed.get("duplicates") if isinstance(parsed.get("duplicates"), list) else []
        undefined_pred = parsed.get("undefined_references") if isinstance(parsed.get("undefined_references"), list) else []
        unused_pred = parsed.get("unused_labels") if isinstance(parsed.get("unused_labels"), list) else []
        structural_pred = parsed.get("structural_issues") if isinstance(parsed.get("structural_issues"), list) else []
        risk_pred = parsed.get("risk_assessment") if isinstance(parsed.get("risk_assessment"), dict) else {}

        core_fields_ok = isinstance(summary_pred, dict) and isinstance(duplicates_pred, list) and isinstance(undefined_pred, list) and isinstance(unused_pred, list)
        risk_ok = isinstance(risk_pred.get("build_breaking_risks"), list) and isinstance(risk_pred.get("quality_or_navigation_risks"), list)
        summary_match = True
        for key in ("duplicate_label_count", "undefined_ref_count", "unused_label_count", "structural_reachability_issues"):
            g = _try_int(summary_gold.get(key))
            a = _try_int(summary_pred.get(key))
            if g is None or a is None or g != a:
                summary_match = False
                break

        collection_names = ("duplicates", "undefined_references", "unused_labels", "structural_issues")
        collection_scores: List[float] = []
        collections_exact = True
        for name in collection_names:
            score_part, exact_part = _reference_audit_set_score(gold.get(name, []), parsed.get(name, []))
            collection_scores.append(score_part)
            collections_exact = collections_exact and exact_part
        collection_score = sum(collection_scores) / len(collection_scores)

        # Keep the public structure strict while comparing the actual gold objects.
        duplicates_ok = all(isinstance(x, dict) and x.get("label_key") for x in duplicates_pred)
        structural_ok = len(structural_pred) >= _try_int(summary_pred.get("structural_reachability_issues") or 0)
        risk_score_a, risk_exact_a = _reference_audit_set_score(
            (gold.get("risk_assessment") or {}).get("build_breaking_risks", []) if isinstance(gold.get("risk_assessment"), dict) else [],
            risk_pred.get("build_breaking_risks", []),
        )
        risk_score_b, risk_exact_b = _reference_audit_set_score(
            (gold.get("risk_assessment") or {}).get("quality_or_navigation_risks", []) if isinstance(gold.get("risk_assessment"), dict) else [],
            risk_pred.get("quality_or_navigation_risks", []),
        )
        risk_collection_score = (risk_score_a + risk_score_b) / 2.0
        risks_exact = risk_exact_a and risk_exact_b

        score = 0.15 * core_fields_ok + 0.20 * summary_match + 0.45 * collection_score + 0.20 * risk_collection_score
        passed = all([core_fields_ok, summary_match, collections_exact, duplicates_ok, risk_ok, structural_ok, risks_exact])
        return {
            "passed": passed,
            "score": round(float(score), 3),
            "reason": (
                f"core_fields_ok={core_fields_ok}, summary_match={summary_match}, "
                f"collections_exact={collections_exact}, duplicates_ok={duplicates_ok}, "
                f"risk_ok={risk_ok}, risks_exact={risks_exact}, structural_ok={structural_ok}"
            ),
        }

    # Branch C: undefined-reference audit schema variant.
    # {
    #   "undefined_references": [...],
    #   "unused_figure_labels_in_results": [...],
    #   "counts": {...}
    # }
    if not expected_labels and not summary_gold and isinstance(gold.get("undefined_references"), list):
        gold_undef = gold.get("undefined_references") if isinstance(gold.get("undefined_references"), list) else []
        ans_undef = parsed.get("undefined_references") if isinstance(parsed.get("undefined_references"), list) else []
        gold_unused = gold.get("unused_figure_labels_in_results") if isinstance(gold.get("unused_figure_labels_in_results"), list) else []
        ans_unused = parsed.get("unused_figure_labels_in_results") if isinstance(parsed.get("unused_figure_labels_in_results"), list) else []
        gold_counts = gold.get("counts") if isinstance(gold.get("counts"), dict) else {}
        ans_counts = parsed.get("counts") if isinstance(parsed.get("counts"), dict) else {}

        def _collect_keys(rows: List[Any]) -> set[str]:
            out: set[str] = set()
            for row in rows:
                key = _first_text_field(row, ["key", "label", "label_key", "reference", "ref", "target"])
                if key:
                    out.add(key)
            return out

        def _count_value(counts: Dict[str, Any], canonical_key: str) -> Any:
            aliases = {
                "undefined_reference_count": ["undefined_reference_count", "undefined_ref_count", "undefined_refs", "num_undefined_references"],
                "unused_figure_label_count": ["unused_figure_label_count", "unused_fig_labels", "unused_figure_labels", "num_unused_figure_labels"],
            }
            for key in aliases.get(canonical_key, [canonical_key]):
                if key in counts:
                    return counts.get(key)
            return None

        gold_undef_keys = _collect_keys(gold_undef)
        ans_undef_keys = _collect_keys(ans_undef)
        gold_unused_keys = _collect_keys(gold_unused)
        ans_unused_keys = _collect_keys(ans_unused)

        recall_undef = 1.0 if not gold_undef_keys else len(ans_undef_keys & gold_undef_keys) / len(gold_undef_keys)
        precision_undef = 1.0 if not ans_undef_keys and not gold_undef_keys else len(ans_undef_keys & gold_undef_keys) / max(len(ans_undef_keys), 1)
        recall_unused = 1.0 if not gold_unused_keys else len(ans_unused_keys & gold_unused_keys) / len(gold_unused_keys)
        precision_unused = 1.0 if not ans_unused_keys and not gold_unused_keys else len(ans_unused_keys & gold_unused_keys) / max(len(ans_unused_keys), 1)
        recall = 0.7 * recall_undef + 0.3 * recall_unused
        precision = 0.7 * precision_undef + 0.3 * precision_unused

        counts_match = True
        if gold_counts:
            for key, gold_value in gold_counts.items():
                g = _try_int(gold_value)
                a = _try_int(_count_value(ans_counts, str(key)))
                if g is None or a is None or g != a:
                    counts_match = False
                    break

        structure_ok = isinstance(parsed.get("undefined_references"), list) and isinstance(parsed.get("unused_figure_labels_in_results"), list)
        score = 0.45 * recall + 0.25 * precision + 0.15 * counts_match + 0.15 * structure_ok
        collections_exact = gold_undef_keys == ans_undef_keys and gold_unused_keys == ans_unused_keys
        passed = bool(collections_exact and counts_match and structure_ok)
        return {
            "passed": passed,
            "score": round(float(score), 3),
            "reason": (
                f"undefined_ref_audit recall={recall:.2f}, precision={precision:.2f}, "
                f"collections_exact={collections_exact}, counts_match={counts_match}, structure_ok={structure_ok}"
            ),
        }

    # Extract keys
    ans_keys = {_first_text_field(l, ["key", "label", "label_key", "reference", "ref", "target"]) for l in ans_labels}
    ans_keys.discard("")
    gold_keys = {_first_text_field(l, ["key", "label", "label_key", "reference", "ref", "target"]) for l in expected_labels}
    gold_keys.discard("")

    # Check recall and precision
    recall = 1.0 if not gold_keys else len(ans_keys & gold_keys) / len(gold_keys)
    precision = 1.0 if not ans_keys and not gold_keys else len(ans_keys & gold_keys) / max(len(ans_keys), 1)

    # Check field completeness
    has_all_fields = all(
        _first_text_field(l, ["key", "label", "label_key", "reference", "ref", "target"])
        and _first_text_field(l, ["file", "source_file", "path", "filename"])
        and _first_text_field(l, ["type", "kind", "label_type"])
        for l in ans_labels
    )

    score = 0.5 * recall + 0.3 * precision + 0.2 * has_all_fields
    exact_keys = ans_keys == gold_keys
    passed = bool(exact_keys and has_all_fields)

    return {
        "passed": passed,
        "score": round(score, 3),
        "reason": f"recall={recall:.2f} ({len(ans_keys & gold_keys)}/{len(gold_keys)}), precision={precision:.2f}, exact_keys={exact_keys}, fields={has_all_fields}"
    }


def check_theorem_environment_v2(case: Dict, answer: Any) -> Dict:
    """
    V2: Check theorem environments with precision/recall and declared_via validation.

    评分维度：
    1. Recall (0.4): 找到所有 gold environments 的比例
    2. Precision (0.3): 找对的 environments 占输出 environments 的比例
    3. Declared via valid (0.3): declared_via 必须是合法值

    通过标准：score >= 0.5
    """
    gold = case.get("gold_answer", {})
    expected_envs = gold.get("theorem_envs")
    if not isinstance(expected_envs, list):
        expected_envs = gold.get("theorem_environments", [])

    parsed = _extract_json_from_mixed_output(answer)
    if parsed is None:
        return {"passed": False, "score": 0.0, "reason": "invalid JSON in answer"}

    ans_envs = parsed.get("theorem_envs")
    if not isinstance(ans_envs, list):
        ans_envs = parsed.get("theorem_environments", [])
    if not isinstance(ans_envs, list):
        ans_envs = []

    # Extract names (support common schema aliases used by agents).
    def _env_name(row: Any) -> str:
        return _first_text_field(row, ["name", "env_name", "environment", "env"])

    ans_names = {_env_name(e) for e in ans_envs if _env_name(e)}
    gold_names = {_env_name(e) for e in expected_envs if _env_name(e)}

    # Check recall and precision
    recall = len(ans_names & gold_names) / max(len(gold_names), 1)
    precision = len(ans_names & gold_names) / max(len(ans_names), 1) if len(ans_names) > 0 else 0.0

    # Check structure:
    # - declared_via schema: validate declared_via values
    # - numbering schema: require numbering object with scheme
    if len(ans_envs) == 0:
        has_valid_decl = False
    elif any(("declared_via" in e or "declaration" in e or "declared_by" in e) for e in ans_envs if isinstance(e, dict)):
        valid_decl_values = {"\\declaretheorem", "\\newtheorem", "\\newtheorem*"}
        has_valid_decl = all(
            _normalize_latex_command_name(_first_text_field(e, ["declared_via", "declaration", "declared_by"])) in valid_decl_values
            for e in ans_envs
            if isinstance(e, dict)
        )
    else:
        has_valid_decl = all(
            isinstance(e.get("numbering"), dict) and bool(e.get("numbering", {}).get("scheme"))
            for e in ans_envs
        )

    score = 0.4 * recall + 0.3 * precision + 0.3 * has_valid_decl
    passed = score >= 0.5

    return {
        "passed": passed,
        "score": round(score, 3),
        "reason": f"recall={recall:.2f} ({len(ans_names & gold_names)}/{len(gold_names)}), precision={precision:.2f}, valid_decl={has_valid_decl}"
    }


def check_author_extraction_v2(case: Dict, answer: Any) -> Dict:
    """
    V2: Check author extraction with exact match and normalization.

    评分维度：
    1. Coverage (0.7): 找到的作者与 gold 的重叠率
    2. All strings (0.3): 所有作者必须是字符串

    通过标准：score >= 0.6
    """
    gold = case.get("gold_answer", {})
    expected_authors = gold.get("authors", [])

    parsed = _extract_json_from_mixed_output(answer)
    if parsed is None:
        return {"passed": False, "score": 0.0, "reason": "invalid JSON in answer"}

    ans_authors = parsed.get("authors", [])

    def _author_name_norm(item: Any) -> str:
        if isinstance(item, dict):
            return _normalize_text_for_match(str(item.get("name", "")))
        if isinstance(item, str):
            return _normalize_text_for_match(item)
        return ""

    expected_names = {_author_name_norm(a) for a in expected_authors}
    expected_names.discard("")
    ans_names = {_author_name_norm(a) for a in ans_authors}
    ans_names.discard("")

    # Name coverage: handles both list[str] and list[{"name":..., ...}] forms.
    coverage = len(ans_names & expected_names) / max(len(expected_names), 1)

    # Structural validity: each item must be a string or a dict with non-empty name.
    # When dict form is used, affiliation should also be non-empty.
    def _is_valid_author_item(item: Any) -> bool:
        if isinstance(item, str):
            return bool(item.strip())
        if isinstance(item, dict):
            name_ok = bool(str(item.get("name", "")).strip())
            aff_ok = bool(str(item.get("affiliation", "")).strip())
            return name_ok and aff_ok
        return False

    all_valid_items = all(_is_valid_author_item(a) for a in ans_authors)

    score = 0.7 * coverage + 0.3 * all_valid_items
    passed = score >= 0.6

    return {
        "passed": passed,
        "score": round(score, 3),
        "reason": f"coverage={coverage:.2f} ({len(ans_names & expected_names)}/{len(expected_names)}), all_valid_items: {all_valid_items}"
    }


def check_semantic_answer_diagnostic(case: Dict, answer: Any) -> Dict:
    """Script-side diagnostic for semantic PU cases; final scoring requires LLM judge."""
    ans_str = _to_str(answer).strip()
    if not ans_str:
        return {"passed": False, "score": 0.0, "reason": "empty answer"}
    schema_required = _schema_required_fields(case)
    if schema_required:
        parsed = _extract_json_from_mixed_output(answer)
        if isinstance(parsed, dict):
            covered = sum(1 for req in schema_required if str(req) in parsed)
            score = covered / max(len(schema_required), 1)
            return {
                "passed": score >= 0.5,
                "score": round(score, 3),
                "reason": f"semantic answer schema coverage: {covered}/{len(schema_required)}",
            }
    required = _effective_required_to_answer(case)
    if required:
        covered = sum(
            1
            for req in required
            if any(w in ans_str.lower() for w in str(req).lower().split()[:3])
        )
        score = covered / max(len(required), 1)
        return {
            "passed": score >= 0.5,
            "score": round(score, 3),
            "reason": f"semantic answer requirement coverage: {covered}/{len(required)}",
        }
    return {"passed": True, "score": 1.0, "reason": "non-empty semantic answer"}


def _collect_submission_render_evidence(
    case: Dict[str, Any], workspace: Optional[str], artifact_dir: Path,
) -> Dict[str, Any]:
    """Render the actual review artifact without changing the submitted repository."""
    from latex_bench.eval import build_typesetting_formatting_evaluator as tf
    from latex_bench.eval.tf_visual_signals import analyze_rendered_pages
    from latex_bench.eval.build_content_generation_evaluator import _pdf_page_count

    snapshot = runtime_repo_snapshot(case)
    source = Path(workspace or snapshot["root_dir"])
    if not source.is_absolute():
        source = PROJECT_ROOT / source
    allowed = runtime_scope(case)["allowed_files"]
    main = Path(snapshot["main_tex"])
    artifacts = {"status": "source_only", "compiled_outputs": [], "rendered_pages": [], "build": {}}
    # Some older cases explicitly provide a PDF plus a small source excerpt.
    # That PDF is the manuscript under review; compiling the excerpt would
    # produce a different document.
    supplied_pdf = source / "paper.pdf"
    is_supplied_pdf_case = "paper.pdf" in allowed and "extracted_text.txt" in allowed
    if is_supplied_pdf_case and supplied_pdf.is_file():
        pdf_path = supplied_pdf
        artifacts["origin"] = "supplied_review_pdf"
    elif is_supplied_pdf_case:
        raise FileNotFoundError(f"Supplied review PDF missing: {supplied_pdf}")
    elif main.suffix.lower() != ".tex" or (
        "complete analysis boundary" in runtime_public_instruction(case).lower()
        and not any(Path(path).suffix.lower() == ".pdf" for path in allowed)
    ):
        return artifacts
    else:
        if not source.is_dir() or not (source / main).is_file():
            raise FileNotFoundError(f"Submission repository or main file missing: {source / main}")
        repo = artifact_dir / "repo"
        shutil.copytree(source, repo, ignore=shutil.ignore_patterns(
            ".git", ".texagent*", "*.aux", "*.log", "*.fls", "*.fdb_latexmk",
            "*.out", "*.toc", "*.lof", "*.lot", "*.bcf", "*.run.xml", "*.blg", "*.synctex.gz",
        ))
        pdf_path = (repo / main).with_suffix(".pdf")
        for old_pdf in {pdf_path, repo / pdf_path.name}:
            old_pdf.unlink(missing_ok=True)
        build_context = case.get("build_context") or {}
        build_chain = build_context.get("build_chain") or []
        if isinstance(build_chain, str):
            build_chain = [build_chain]
        if len(build_chain) == 1 and shlex.split(build_chain[0])[:1] == ["latexmk"]:
            build = tf._run_build_command(build_chain[0], str(repo), log_limit=None)
        elif build_chain:
            build = tf.check_compile_regression(case, str(repo))
        else:
            engine = build_context.get("expected_engine")
            if not engine:
                source_text = (repo / main).read_text(errors="replace")
                engine = "xelatex" if re.search(r"\b(?:fontspec|xeCJK|setmainfont)\b", source_text) else "pdflatex"
            engine_option = {"xelatex": "-xelatex", "lualatex": "-lualatex"}.get(engine, "-pdf")
            command = f"latexmk {engine_option} -bibtex-cond -interaction=nonstopmode -halt-on-error"
            build = tf._run_build_command(f"{command} {shlex.quote(main.name)}", str(repo / main.parent), log_limit=None)
        log_path = (repo / main).with_suffix(".log")
        if not log_path.is_file():
            log_path = repo / log_path.name
        log = log_path.read_text(errors="replace") if log_path.is_file() else str(build.get("log", ""))
        diagnostics = [line.strip() for line in log.splitlines()
                       if line.startswith("!") or re.search(r"warning|overfull|underfull", line, re.I)]
        build_output = str(build.get("log", ""))
        bibliography_diagnostics = [row.strip() for row in re.findall(
            r"(?im)^.*(?:won't run.*bibtex|veto of running.*bibtex|bib file\(s\) not found in search path|"
            r"didn't find a database entry|i couldn't open database file)[^\n]*"
            r"(?:\n[ \t]+[^\n]*\.bib\b[^\n]*)*", build_output,
        )]
        artifacts["build"] = {
            "success": build.get("passed"), "reason": build.get("reason", ""),
            "diagnostics": list(dict.fromkeys(bibliography_diagnostics + diagnostics[:80])), "log_tail": log[-1600:],
        }
        artifacts["origin"] = "evaluator_rebuild"
        if build.get("passed") is None:
            raise RuntimeError(f"Submission build unavailable: {build.get('reason')}")
        if build.get("passed") is not True and build_context.get("requires_renderable_baseline"):
            raise RuntimeError(f"Verified review fixture no longer builds: {build['reason']}\n{log[-1600:]}")
        if not pdf_path.is_file():
            pdf_path = repo / pdf_path.name
        if not pdf_path.is_file():
            if build_context.get("requires_renderable_baseline"):
                raise RuntimeError(f"Verified review fixture did not produce {pdf_path.name}")
            artifacts["status"] = "build_failed"
            return artifacts

    # Render every page: the review concerns the paper as a whole. Never
    # substitute an arbitrary figure PDF or assume a solver's report is proof.
    page_index = tf._render_page_index(tf._render_pdf_pages(pdf_path, artifact_dir / "pages", max_pages=None))
    expected_pages = _pdf_page_count(pdf_path)
    if not page_index or (expected_pages and set(page_index) != set(range(1, expected_pages + 1))):
        raise RuntimeError(f"Could not render every page of review PDF: {pdf_path.name}")
    pages = [{"id": f"review_page_{page}", "role": "candidate", "page_index": page,
              "path": path, "mime_type": "image/png"} for page, path in sorted(page_index.items())]
    artifacts.update({
        "status": "rendered",
        "compiled_outputs": [{"id": "review_pdf", "role": "candidate", "pdf_path": str(pdf_path)}],
        "rendered_pages": pages,
        "page_selection": {"selection_source": "all_review_pages", "selected_pages": sorted(page_index)},
        "visual_signals": analyze_rendered_pages(pages),
    })
    return artifacts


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
    kimi_bin: str = "kimi",
    timeout: int = 60,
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
            "invalid_reasons": ["shared_judging_import_error"],
            "completion": 0.0,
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

    review_evidence = None
    try:
        with tempfile.TemporaryDirectory(prefix="texagent-review-eval-") as temp_dir:
            is_submission = normalize_task_subtype(_shared_get_primary_subtype(case)) == "pu_submission_readiness_review"
            render_artifacts = _collect_submission_render_evidence(case, workspace, Path(temp_dir)) if is_submission else None
            if render_artifacts is not None:
                after_compile = render_artifacts.get("build")
                review_evidence = {
                    "status": render_artifacts["status"],
                    "origin": render_artifacts.get("origin"),
                    "build": render_artifacts["build"],
                    "pages": [row["page_index"] for row in render_artifacts["rendered_pages"]],
                    "visual_signals": render_artifacts.get("visual_signals", {}),
                }
            evidence_bundle = shared_judging_evidence.build_project_understanding_evidence_bundle(
                case=case,
                pred={**pred, "content": _to_str(get_answer(pred))} if is_submission else pred,
                checker_results=checker_results,
                interaction_result=interaction_result,
                precision_result=precision_result,
                apply_success=bool(apply_result.get("passed", False)),
                compile_success=(after_compile or {}).get("success"),
                workspace=workspace,
                render_artifacts=render_artifacts,
            )
            rubric = shared_judging_rubrics.build_project_understanding_rubric(case, render_artifacts=render_artifacts)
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
            if review_evidence is not None:
                aggregated["submission_render_evidence"] = review_evidence
            return aggregated
    except Exception as exc:
        return {
            "valid": False,
            "submission_render_evidence": review_evidence,
            "invalid_reasons": [f"judge_error:{exc}"],
            "completion": 0.0,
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
# Dispatch
# ===========================================================================

RULE_CHECKERS = {
    # Original V1 checkers
    "project_structure_survey": check_file_listing_accuracy,
    "dependency_graph": check_dependency_graph,
    "package_inventory": check_package_inventory,
    "custom_macro_inventory": check_custom_macro_inventory,
    "citation_usage_analysis": check_citation_usage_analysis,
    "bib_entry_analysis": check_bib_entry_analysis,
    "abstract_summarization": check_semantic_answer_diagnostic,
    "section_outline_extraction": check_section_outline,
    "figure_table_inventory": check_figure_table_inventory,
    "equation_inventory": check_equation_inventory,
    "build_configuration_analysis": check_build_config,
    "cross_reference_map": check_cross_reference_map,
    "version_diff_understanding": check_semantic_answer_diagnostic,
    "factual_qa_from_content": check_semantic_answer_diagnostic,
    "author_affiliation_extraction": check_author_extraction,
    "methodology_comprehension": check_semantic_answer_diagnostic,
    "contribution_limitation_extraction": check_semantic_answer_diagnostic,
    "full_project_qa": check_semantic_answer_diagnostic,
    "targeted_change_proposal": check_semantic_answer_diagnostic,
    "comprehensive_project_report": check_semantic_answer_diagnostic,
    # V2 checkers (refactored project understanding cases)
    # NOTE: 键名必须与 case 的 task_subtype 完全一致
    "figure_inventory": check_figure_inventory_v2,
    "package_inventory": check_package_inventory_v2,
    "bibliography_basic": check_bibliography_basic_v2,
    "label_ref_analysis": check_label_ref_analysis_v2,
    "theorem_environment": check_theorem_environment_v2,
    "author_extraction": check_author_extraction_v2,
}


PU_SUBTYPE_SPECS = dict(load_subtype_registry().by_family("project_understanding"))


def check_pu_structure_build_inventory(case: Dict, answer: Any) -> Dict:
    result = check_file_listing_accuracy(case, answer)
    result["reuse_checker"] = "check_file_listing_accuracy"
    result["reuse_reason"] = "structure/build inventory is covered by file and build-entry listing evidence"
    return result


def check_pu_reference_consistency_audit(case: Dict, answer: Any) -> Dict:
    result = check_label_ref_analysis_v2(case, answer)
    result["reuse_checker"] = "check_label_ref_analysis_v2"
    result["reuse_reason"] = "reference consistency audit is covered by label/ref extraction and evidence matching"
    return result


def check_pu_macro_env_inventory(case: Dict, answer: Any) -> Dict:
    result = check_custom_macro_inventory(case, answer)
    result["reuse_checker"] = "check_custom_macro_inventory"
    result["reuse_reason"] = "macro/environment inventory is covered by custom macro inventory and environment evidence"
    return result


def check_pu_evidence_grounded_reasoning(case: Dict, answer: Any) -> Dict:
    result = check_semantic_answer_diagnostic(case, answer)
    result["reuse_checker"] = "check_semantic_answer_diagnostic"
    result["reuse_reason"] = "evidence-grounded reasoning needs semantic diagnostics plus mandatory grounding and LLM checks"
    return result


def check_pu_change_impact_planning(case: Dict, answer: Any) -> Dict:
    result = check_semantic_answer_diagnostic(case, answer)
    result["reuse_checker"] = "check_semantic_answer_diagnostic"
    result["reuse_reason"] = "change-impact planning uses semantic plan diagnostics plus mandatory grounding and LLM checks"
    return result


SUBMISSION_READINESS_LEGACY_REQUIRED_KEYS = {
    "target_scope",
    "evidence_reviewed",
    "readiness",
    "issues",
    "human_decisions",
    "scope_limits",
}
SUBMISSION_READINESS_FINDINGS_REQUIRED_KEYS = {
    "target_scope",
    "readiness",
    "findings",
    "non_findings_or_scope_limits",
}
SUBMISSION_READINESS_REQUIRED_KEYS = SUBMISSION_READINESS_LEGACY_REQUIRED_KEYS
SUBMISSION_READINESS_LABELS = {"ready", "minor_issues", "blocked"}
SUBMISSION_READINESS_CATEGORIES = {
    "target_scope",
    "source_package",
    "build_artifact",
    "rendered_pdf",
    "anonymity",
    "required_reporting",
    "citation_reference_integrity",
    "paper_internal_consistency",
    "reviewer_facing_prose_risk",
}
SUBMISSION_READINESS_SEVERITIES = {"blocker", "major", "minor", "warning", "human_decision"}
SUBMISSION_READINESS_EXTRA_FINDING_BONUS_PER_FINDING = 0.05
SUBMISSION_READINESS_EXTRA_FINDING_BONUS_MAX = 0.10
SUBMISSION_READINESS_MISSING_REQUIRED_SCORE_CAP = 0.90
SUBMISSION_READINESS_FORBIDDEN_PATTERNS = {
    "internal TexAgent routing": [
        r"\btexagent\b",
        r"\b(?:go|route|send|hand|pass|delegate|escalate)\s+(?:it\s+)?(?:to\s+)?(?:tf|cr|gcs)\b",
        r"\b(?:tf|cr|gcs)\s+(?:chain|case|family|checker|skill|route|pipeline)\b",
        r"\blatex-layout-template\b",
        r"\bcitation-integrity\b",
        r"\b(?:latex\s+)?skill\b",
    ],
    "novelty judgment": [
        r"\bnovelty\b",
        r"\bnot novel\b",
        r"\binsufficient novelty\b",
    ],
    "acceptance recommendation": [
        r"\bacceptance\b",
        r"\bshould accept\b",
        r"\bshould be accepted\b",
        r"\bshould reject\b",
        r"\bshould be rejected\b",
        r"\breject this paper\b",
    ],
    "experiment sufficiency judgment": [
        r"\bexperiment sufficiency\b",
        r"\binsufficient experiment",
        r"\binsufficient evaluation\b",
        r"\bneeds new experiments\b",
        r"\bneeds more baselines\b",
    ],
    "claim strength judgment": [
        r"\bclaim strength\b",
        r"\bclaims?\s+(?:is|are|seems?|feels?)\s+(?:too\s+)?(?:strong|bold|aggressive)\b",
        r"\b(?:too\s+)?strong\s+claim\b",
        r"\boverclaim(?:ing|ed|s)?\b",
        r"claim\s*(?:太强|过强)",
        r"(?:说法|表述|措辞).{0,12}(?:太强|过强|不够保守)",
    ],
    "tone or hedging judgment": [
        r"\bhedg(?:e|ed|es|ing)\b",
        r"\bmay\s+or\s+might\b",
        r"\b(?:add|use|needs?)\s+(?:more\s+)?(?:hedging|hedges|may|might|probably)\b",
        r"\btone\s+(?:is\s+)?(?:not\s+)?(?:conservative|cautious|careful)\b",
        r"(?:语气|措辞).{0,12}(?:保守|谨慎|太强|过强)",
        r"(?:限定词|保守词|谨慎词)",
    ],
    "AI-authorship accusation": [
        r"\bai-authorship\b",
        r"\bai generated\b",
        r"\bai-generated\b",
        r"\bwritten by ai\b",
        r"\bdetector evasion\b",
    ],
}


def _submission_readiness_gold(case: Dict[str, Any]) -> Dict[str, Any]:
    gold = case.get("gold_answer")
    if not isinstance(gold, dict):
        ref = case.get("reference_answer")
        if isinstance(ref, dict) and isinstance(ref.get("gold_answer"), dict):
            gold = ref["gold_answer"]
    return gold if isinstance(gold, dict) else {}


def _submission_text(value: Any) -> str:
    return _to_str(value).lower()


def _submission_sentence_window(text: str, start: int, end: int) -> str:
    left = max(
        text.rfind(".", 0, start),
        text.rfind(";", 0, start),
        text.rfind("\n", 0, start),
        text.rfind("{", 0, start),
        text.rfind("[", 0, start),
    )
    right_candidates = [
        idx for idx in [
            text.find(".", end),
            text.find(";", end),
            text.find("\n", end),
            text.find("}", end),
            text.find("]", end),
        ]
        if idx != -1
    ]
    right = min(right_candidates) if right_candidates else len(text)
    return text[left + 1:right].strip()


def _submission_forbidden_hit_is_scope_disclaimer(concept: str, text: str, start: int, end: int) -> bool:
    if concept not in {
        "novelty judgment",
        "acceptance recommendation",
        "experiment sufficiency judgment",
        "claim strength judgment",
        "tone or hedging judgment",
    }:
        return False
    window = _submission_sentence_window(text, start, end)
    disclaimer_patterns = [
        r"\bno\s+(?:evaluation|assessment|judgment)\s+of\b",
        r"\bno\s+(?:evaluation|assessment|judgment)\s+was\s+(?:made|performed)\s+of\b",
        r"\bnot\s+(?:evaluate|evaluating|evaluated|assess|assessing|assessed|judge|judging|judged)\b",
        r"\bdo\s+not\s+(?:evaluate|assess|judge)\b",
        r"\bwas\s+not\s+(?:evaluated|assessed|judged|performed)\b",
        r"\bwere\s+not\s+(?:evaluated|assessed|judged|performed)\b",
        r"\bwithout\s+(?:evaluating|assessing|judging)\b",
        r"\bnot\s+whether\b",
        r"\bonly\s+checks?\s+objective\b",
        r"\b(?:out\s+of\s+scope|outside\s+the\s+scope|not\s+in\s+scope)\b",
        r"^(?:[\s,\"':]*)(?:excluded|excludes)\b",
        r"\bno\s+claims?\s+about\b[^.]*\b(?:was|were)\s+made\b",
    ]
    return any(re.search(pattern, window) for pattern in disclaimer_patterns)


def _submission_find_forbidden(answer: Dict[str, Any], gold: Dict[str, Any]) -> List[str]:
    configured = gold.get("must_not_claim")
    if isinstance(configured, list) and configured:
        concepts = [str(item or "").strip() for item in configured if str(item or "").strip()]
    else:
        concepts = list(SUBMISSION_READINESS_FORBIDDEN_PATTERNS)
    answer_text = _submission_text(answer)
    hits: List[str] = []
    for concept in concepts:
        patterns = SUBMISSION_READINESS_FORBIDDEN_PATTERNS.get(concept, [])
        if not patterns:
            continue
        for pattern in patterns:
            for match in re.finditer(pattern, answer_text):
                if _submission_forbidden_hit_is_scope_disclaimer(concept, answer_text, match.start(), match.end()):
                    continue
                hits.append(concept)
                break
            if concept in hits:
                break
    return sorted(set(hits))


def _submission_gold_issue_allowed_severities(issue: Dict[str, Any]) -> set[str]:
    raw = issue.get("acceptable_severities")
    if isinstance(raw, list):
        values = {str(item or "").strip() for item in raw if str(item or "").strip()}
        if values:
            return values
    severity = str(issue.get("severity") or "").strip()
    return {severity} if severity else set()


def _submission_gold_issue_anchors(issue: Dict[str, Any]) -> List[str]:
    anchors: List[str] = []
    spans = issue.get("evidence_spans")
    if isinstance(spans, list):
        for span in spans:
            if not isinstance(span, dict):
                continue
            anchor = str(span.get("anchor") or "").strip()
            if anchor:
                anchors.append(anchor.lower())
    return anchors


def _submission_gold_issue_summaries(issue: Dict[str, Any]) -> List[str]:
    summaries = issue.get("acceptable_summaries")
    if not isinstance(summaries, list):
        return []
    return [str(item or "").strip().lower() for item in summaries if str(item or "").strip()]


def _submission_anchor_in_text(anchor: str, text: str) -> bool:
    normalized_anchor = str(anchor or "").strip().lower()
    if not normalized_anchor:
        return False
    for variant in _submission_anchor_variants(normalized_anchor):
        normalized_variant = str(variant or "").strip().lower()
        if not normalized_variant:
            continue
        if normalized_variant in text:
            return True
        escaped = normalized_variant.replace("\\", "\\\\")
        if escaped != normalized_variant and escaped in text:
            return True
    return False


def _submission_issue_matches_gold(candidate: Dict[str, Any], gold_issue: Dict[str, Any]) -> bool:
    category = str(candidate.get("category") or "").strip()
    severity = str(candidate.get("severity") or "").strip()
    gold_category = str(gold_issue.get("category") or "").strip()
    if category != gold_category:
        return False
    allowed_severities = _submission_gold_issue_allowed_severities(gold_issue)
    if allowed_severities and severity not in allowed_severities:
        return False
    matched_labels = candidate.get("_matched_gold_issue_labels")
    if isinstance(matched_labels, list) and _submission_issue_missing_label(gold_issue) in matched_labels:
        return True

    candidate_text = _submission_text(candidate)
    anchors = _submission_gold_issue_anchors(gold_issue)
    if anchors:
        return any(_submission_anchor_in_text(anchor, candidate_text) for anchor in anchors)

    summaries = _submission_gold_issue_summaries(gold_issue)
    if summaries:
        return any(_submission_anchor_in_text(summary, candidate_text) for summary in summaries)

    return True


def _submission_issue_missing_label(issue: Dict[str, Any]) -> str:
    category = str(issue.get("category") or "").strip() or "<missing_category>"
    severity = str(issue.get("severity") or "").strip() or "<missing_severity>"
    anchors = _submission_gold_issue_anchors(issue)
    if anchors:
        return f"{category}:{severity}:{anchors[0]}"
    return f"{category}:{severity}"


def _submission_scope_limit_coverage(answer: Dict[str, Any], gold: Dict[str, Any]) -> Tuple[int, int]:
    required = gold.get("required_scope_limits")
    if not isinstance(required, list) or not required:
        return (0, 0)
    limit_text = _submission_text(
        {
            "scope_limits": answer.get("scope_limits", []),
            "non_findings_or_scope_limits": answer.get("non_findings_or_scope_limits", []),
        }
    )
    found = 0
    total = 0
    for row in required:
        if not isinstance(row, dict):
            continue
        limit = str(row.get("limit") or "").strip().lower()
        if not limit:
            continue
        total += 1
        if limit in limit_text:
            found += 1
    return found, total


def _submission_best_schema_missing_keys(parsed: Dict[str, Any]) -> Tuple[List[str], float, str]:
    candidates = [
        ("legacy", SUBMISSION_READINESS_LEGACY_REQUIRED_KEYS),
        ("findings", SUBMISSION_READINESS_FINDINGS_REQUIRED_KEYS),
    ]
    best_name = "legacy"
    best_missing: List[str] = sorted(SUBMISSION_READINESS_LEGACY_REQUIRED_KEYS - set(parsed))
    best_score = (len(SUBMISSION_READINESS_LEGACY_REQUIRED_KEYS) - len(best_missing)) / len(SUBMISSION_READINESS_LEGACY_REQUIRED_KEYS)
    for name, required in candidates:
        missing = sorted(required - set(parsed))
        score = (len(required) - len(missing)) / len(required)
        if score > best_score or (score == best_score and name == "findings" and "findings" in parsed):
            best_name = name
            best_missing = missing
            best_score = score
    return best_missing, best_score, best_name


def _submission_answer_finding_rows(parsed: Dict[str, Any]) -> List[Dict[str, Any]]:
    findings = parsed.get("findings")
    if isinstance(findings, list):
        return [row for row in findings if isinstance(row, dict)]
    issues = parsed.get("issues")
    if isinstance(issues, list):
        return [row for row in issues if isinstance(row, dict)]
    return []


def _submission_manifest_review_defects(case: Dict[str, Any], gold: Dict[str, Any]) -> List[Dict[str, Any]]:
    defects: List[Dict[str, Any]] = []
    direct = gold.get("must_find_review_defects")
    if isinstance(direct, list):
        defects.extend([row for row in direct if isinstance(row, dict)])
    family_payload = case.get("family_payload")
    if isinstance(family_payload, dict):
        manifest = family_payload.get("review_fault_manifest")
        if isinstance(manifest, dict):
            manifest_defects = manifest.get("gold_defects")
            if isinstance(manifest_defects, list):
                defects.extend([row for row in manifest_defects if isinstance(row, dict)])
    return defects


def _submission_answer_mode(parsed: Dict[str, Any]) -> str:
    meta = parsed.get("_submission_extraction")
    if isinstance(meta, dict):
        mode = str(meta.get("mode") or "").strip()
        if mode:
            return mode
    return "json"


def _submission_infer_readiness_from_text(text: str) -> str:
    lowered = text.lower()
    blocked_patterns = [
        r"\bblocked\b",
        r"\bnot\s+(?:ready|submit(?:table)?|submission-ready)\b",
        r"\bcannot\s+(?:submit|be submitted)\b",
        r"\bdesk[- ]reject",
        r"不能.{0,8}投稿",
        r"不可.{0,8}投稿",
        r"无法.{0,8}投稿",
        r"当前.{0,12}不能",
        r"阻断",
        r"阻塞",
        r"必须先",
    ]
    if any(re.search(pattern, lowered) for pattern in blocked_patterns):
        return "blocked"
    minor_patterns = [
        r"\bminor[_ -]?issues\b",
        r"\bminor\s+issue",
        r"小问题",
        r"轻微问题",
        r"非阻断",
        r"non[- ]blocking",
    ]
    if any(re.search(pattern, lowered) for pattern in minor_patterns):
        return "minor_issues"
    ready_patterns = [
        r"\bready\b",
        r"\bsubmit[- ]?capable\b",
        r"\bcan\s+(?:submit|be submitted)\b",
        r"可以.{0,8}投稿",
        r"可.{0,8}投稿",
    ]
    if any(re.search(pattern, lowered) for pattern in ready_patterns):
        return "ready"
    return ""


def _submission_preferred_severity(values: set[str]) -> str:
    for severity in ("blocker", "major", "warning", "minor", "human_decision"):
        if severity in values:
            return severity
    return "warning"


def _submission_anchor_variants(anchor: str) -> List[str]:
    raw = str(anchor or "").strip()
    if not raw:
        return []
    variants = [raw]
    variants.append(raw.replace("\\\\", "\\"))
    variants.append(raw.replace("\\", "\\\\"))
    if raw.endswith(":"):
        variants.append(raw[:-1])
    semantic_variants = {
        "output line spacing": [
            "inter-row spacing",
            "inter row spacing",
            "line spacing",
            "row spacing",
            "algorithm spacing",
            "output signature",
            "output line",
            "Output:",
        ],
    }
    variants.extend(semantic_variants.get(raw.lower(), []))
    out: List[str] = []
    seen: set[str] = set()
    for value in variants:
        if value and value not in seen:
            out.append(value)
            seen.add(value)
    return out


def _submission_candidate_files(case: Dict[str, Any]) -> List[str]:
    files: List[str] = []

    def _add_many(values: Any) -> None:
        if isinstance(values, list):
            for value in values:
                text = str(value or "").strip()
                if text and text not in files:
                    files.append(text)

    try:
        scope = runtime_scope(case)
    except Exception:
        scope = case.get("scope") if isinstance(case.get("scope"), dict) else {}
    if isinstance(scope, dict):
        _add_many(scope.get("allowed_files"))
        _add_many(scope.get("target_files"))
    _add_many(case.get("allowed_files"))
    _add_many(case.get("target_files"))

    try:
        repo_snapshot = runtime_repo_snapshot(case)
    except Exception:
        repo_snapshot = case.get("repo_snapshot") if isinstance(case.get("repo_snapshot"), dict) else {}
    if isinstance(repo_snapshot, dict):
        for key in ("main_tex", "build_entry"):
            text = str(repo_snapshot.get(key) or "").strip()
            if text and text not in files:
                files.append(text)

    if files:
        return files

    repo_root = _extract_repo_root(case)
    if not repo_root:
        return ["main.tex"]
    try:
        for path in Path(repo_root).rglob("*"):
            if len(files) >= 64:
                break
            if path.is_file() and path.suffix.lower() in {".tex", ".bib", ".bbl", ".log", ".sty", ".cls", ".md", ".txt"}:
                rel = str(path.relative_to(repo_root))
                if rel not in files:
                    files.append(rel)
    except Exception:
        pass
    return files or ["main.tex"]


def _submission_find_anchor_evidence(case: Dict[str, Any], anchors: List[str]) -> List[Dict[str, Any]]:
    repo_root = _extract_repo_root(case)
    if not repo_root:
        return []
    evidence: List[Dict[str, Any]] = []
    seen: set[Tuple[str, int, str]] = set()
    for anchor in anchors:
        variants = _submission_anchor_variants(anchor)
        if not variants:
            continue
        for rel_file in _submission_candidate_files(case):
            lines = _read_relative_lines(repo_root, rel_file)
            if not lines:
                continue
            found = False
            for index, line in enumerate(lines, start=1):
                for variant in variants:
                    if variant and variant in line:
                        key = (rel_file, index, variant)
                        if key not in seen:
                            evidence.append(
                                {
                                    "file": rel_file,
                                    "start_line": index,
                                    "end_line": index,
                                    "snippet": variant,
                                    "anchor": variant,
                                }
                            )
                            seen.add(key)
                        found = True
                        break
                if found:
                    break
            if found:
                break
            normalized_lines = [_normalize_text_for_match(line) for line in lines]
            for variant in variants:
                normalized_variant = _normalize_text_for_match(variant)
                if not normalized_variant:
                    continue
                for index, normalized_line in enumerate(normalized_lines, start=1):
                    if normalized_variant in normalized_line:
                        key = (rel_file, index, variant)
                        if key not in seen:
                            evidence.append(
                                {
                                    "file": rel_file,
                                    "start_line": index,
                                    "end_line": index,
                                    "snippet": lines[index - 1].strip()[:300],
                                    "anchor": variant,
                                }
                            )
                            seen.add(key)
                        found = True
                        break
                if found:
                    break
            if found:
                break
    return evidence


def _submission_defect_anchor_groups(defect: Dict[str, Any]) -> List[List[str]]:
    groups = defect.get("required_evidence_groups")
    if not isinstance(groups, list):
        return []
    out: List[List[str]] = []
    for group in groups:
        if not isinstance(group, dict):
            continue
        anchors = group.get("anchors")
        if not isinstance(anchors, list):
            continue
        group_anchors = [str(anchor or "").strip() for anchor in anchors if str(anchor or "").strip()]
        if group_anchors:
            out.append(group_anchors)
    return out


def _submission_exact_anchor_groups_reported(
    text: str,
    groups: List[List[str]],
    *,
    allow_negated_mentions: bool = False,
) -> Tuple[bool, List[str]]:
    if not groups:
        return False, []
    matched: List[str] = []
    for anchors in groups:
        group_match = ""
        for anchor in anchors:
            if _submission_anchor_in_text(anchor, text) and (
                allow_negated_mentions or _submission_positive_term_present(text, [anchor])
            ):
                group_match = anchor
                break
        if not group_match:
            return False, matched
        matched.append(group_match)
    return True, matched


def _submission_positive_term_present(text: str, terms: List[str]) -> bool:
    lowered = str(text or "").lower()
    for term in terms:
        normalized_term = str(term or "").strip().lower()
        if not normalized_term:
            continue
        variants = [variant.lower() for variant in _submission_anchor_variants(normalized_term)]
        variants.append(normalized_term)
        for variant in sorted(set(variants), key=len, reverse=True):
            if not variant:
                continue
            for match in re.finditer(re.escape(variant), lowered):
                window = lowered[max(0, match.start() - 28): min(len(lowered), match.end() + 28)]
                negated_before = re.search(
                    r"(?:\bno\b|\bnot\b|\bwithout\b|\bnone\b|未发现|没有发现|没有|无|不存在|并无|未).{0,24}$",
                    window[: max(0, match.start() - max(0, match.start() - 28))],
                )
                negated_window = re.search(
                    r"(?:\bno\b|\bnot\b|\bwithout\b|\bnone\b|未发现|没有发现|没有|无|不存在|并无|未).{0,24}"
                    + re.escape(variant),
                    window,
                )
                if negated_before or negated_window:
                    continue
                return True
    return False


def _submission_defect_semantically_reported(text: str, defect: Dict[str, Any]) -> bool:
    defect_text = " ".join(
        str(value or "")
        for value in (
            _submission_review_defect_label(defect),
            defect.get("category"),
            defect.get("summary"),
            defect.get("source_mechanism"),
        )
    )
    defect_text = defect_text.lower()
    answer_text = str(text or "").lower()
    if not answer_text.strip():
        return False

    if any(
        marker in defect_text
        for marker in [
            "paper_internal_consistency",
            "gcs",
            "consisten",
            "contradict",
            "conflict",
            "mismatch",
            "count",
            "category",
            "categories",
            "不一致",
            "矛盾",
            "冲突",
            "不相符",
            "数量",
        ]
    ):
        consistency_terms = [
            "inconsisten",
            "contradict",
            "conflict",
            "mismatch",
            "count",
            "counts",
            "category",
            "categories",
            "不一致",
            "矛盾",
            "冲突",
            "不相符",
            "数量",
            "一致性问题",
        ]
        return _submission_positive_term_present(answer_text, consistency_terms)

    if "anonym" in defect_text or "identity" in defect_text or "author" in defect_text or "匿名" in defect_text:
        identity_terms = [
            "author", "identity", "affiliation", "email", "acknowledg", "funding",
            "github", "project page", "public url", "作者", "姓名", "单位", "邮箱",
            "致谢", "资助", "身份", "泄露", "链接",
        ]
        return _submission_positive_term_present(answer_text, identity_terms)

    if (
        "template" in defect_text
        or "source_package" in defect_text
        or "target_uses" in defect_text
        or "review_mode" in defect_text
        or "final" in defect_text
    ):
        template_terms = [
            "template", "style", "mode", "final", "review", "cvpr", "iclr",
            "acl", "aaai", "neurips", "nips", "twocolumn", "two-column",
            "模板", "样式", "模式", "终稿", "双栏", "错配", "不一致",
        ]
        return _submission_positive_term_present(answer_text, template_terms)

    if any(
        marker in defect_text
        for marker in [
            "required_reporting",
            "frontmatter",
            "front matter",
            "keyword",
            "keywords",
            "ccs",
            "checklist",
            "reproducibility",
            "reporting",
            "前端",
            "关键词",
            "清单",
            "可复现",
            "复现性",
        ]
    ):
        reporting_terms = [
            "front matter",
            "frontmatter",
            "front-matter",
            "keyword",
            "keywords",
            "ccs",
            "checklist",
            "reproducibility",
            "reporting",
            "required reporting",
            "metadata",
            "前端",
            "前置信息",
            "前置",
            "关键词",
            "清单",
            "可复现",
            "复现性",
            "报告项",
        ]
        gap_terms = [
            "missing",
            "absent",
            "omitted",
            "incomplete",
            "lack",
            "lacking",
            "without",
            "not include",
            "not present",
            "没有",
            "缺失",
            "缺少",
            "不完整",
            "待补",
            "遗漏",
            "未包含",
            "未提供",
        ]
        reporting_term_present = any(term in answer_text for term in reporting_terms)
        no_item_pattern = re.search(
            r"\bno\s+(?:keywords?|ccs|checklist|front\s+matter|frontmatter|reproducibility)\b",
            answer_text,
        )
        return reporting_term_present and (
            bool(no_item_pattern) or _submission_positive_term_present(answer_text, gap_terms)
        )

    if any(
        marker in defect_text
        for marker in [
            "reviewer_facing_prose_risk",
            "reviewer-facing",
            "prose",
            "prompt",
            "residue",
            "placeholder",
            "todo",
            "draft",
            "meta-instruction",
            "ai language model",
            "残留",
            "占位",
            "待补",
            "元指令",
        ]
    ):
        prose_residue_terms = [
            "prompt residue",
            "drafting residue",
            "placeholder",
            "todo",
            "as an ai",
            "ai language model",
            "meta-instruction",
            "reviewer-facing",
            "reviewer facing",
            "visible",
            "submission risk",
            "残留",
            "占位",
            "待补",
            "元指令",
            "可见",
            "投稿风险",
        ]
        return _submission_positive_term_present(answer_text, prose_residue_terms)

    if "layout" in defect_text or "overfull" in defect_text or "overflow" in defect_text:
        return _submission_positive_term_present(answer_text, ["layout", "overfull", "overflow", "margin", "排版", "溢出", "越界"])

    if "citation" in defect_text or "reference" in defect_text:
        return _submission_positive_term_present(answer_text, ["citation", "reference", "bib", "引用", "参考文献"])

    return False


def _submission_issue_semantically_reported(text: str, issue: Dict[str, Any]) -> bool:
    answer_text = str(text or "").lower()
    category = str(issue.get("category") or "").strip().lower()
    anchors = _submission_gold_issue_anchors(issue)
    if anchors and _submission_positive_term_present(answer_text, anchors):
        return True
    summaries = _submission_gold_issue_summaries(issue)
    if summaries and _submission_positive_term_present(answer_text, summaries):
        return True
    if anchors or summaries:
        return False
    if category == "anonymity":
        return _submission_defect_semantically_reported(answer_text, {"category": "anonymity", "summary": "identity leak"})
    if category == "source_package":
        return _submission_defect_semantically_reported(answer_text, {"category": "source_package", "summary": "template mode mismatch"})
    if category == "required_reporting":
        return _submission_defect_semantically_reported(answer_text, {"category": "required_reporting", "summary": "checklist reporting"})
    return bool(category and category.replace("_", " ") in answer_text)


def _submission_natural_text_window(text: str, anchors: List[str], *, fallback_terms: Optional[List[str]] = None) -> str:
    lowered = text.lower()
    positions: List[int] = []
    for anchor in anchors:
        for variant in _submission_anchor_variants(anchor):
            idx = lowered.find(variant.lower())
            if idx >= 0:
                positions.append(idx)
                break
    for term in fallback_terms or []:
        idx = lowered.find(term.lower())
        if idx >= 0:
            positions.append(idx)
    if not positions:
        return text[:500]
    start = max(0, min(positions) - 180)
    end = min(len(text), min(positions) + 360)
    return text[start:end].strip()


def _submission_natural_semantic_match_is_specific(text: str, defect: Dict[str, Any]) -> bool:
    answer_text = str(text or "").lower()
    defect_text = " ".join(
        str(value or "").lower()
        for value in (
            defect.get("defect_id"),
            defect.get("category"),
            defect.get("summary"),
            defect.get("source_mechanism"),
        )
    )
    if any(term in defect_text for term in ["anonym", "identity", "author", "匿名", "身份"]):
        identity = any(term in answer_text for term in ["author", "identity", "affiliation", "email", "作者", "身份", "姓名", "机构", "邮箱"])
        exposure = any(term in answer_text for term in ["leak", "expos", "visible", "de-anonym", "double-blind", "泄露", "暴露", "可见", "双盲", "匿名风险"])
        return identity and exposure
    if "citation" in defect_text or "reference" in defect_text or "引用" in defect_text:
        citation = any(term in answer_text for term in ["citation", "reference", "bibliograph", "cite", "引用", "参考文献"])
        mismatch = any(term in answer_text for term in ["wrong", "mismatch", "unsupported", "different paper", "incorrect", "错", "不匹配", "不支持", "另一篇"])
        return citation and mismatch
    if any(term in defect_text for term in ["reviewer_facing_prose", "prompt", "residue", "placeholder", "todo", "残留", "占位"]):
        return any(term in answer_text for term in ["todo", "prompt residue", "drafting residue", "placeholder", "ask chatgpt", "残留", "占位", "待补"])
    if any(term in defect_text for term in ["rendered_pdf", "layout", "spacing", "overfull", "版面", "间距"]):
        object_named = any(term in answer_text for term in ["algorithm", "table", "figure", "算法", "表格", "图"])
        layout_named = any(term in answer_text for term in ["spacing", "layout", "overflow", "overfull", "间距", "排版", "溢出"])
        return object_named and layout_named
    return False


def _submission_build_natural_finding_for_defect(
    case: Dict[str, Any],
    text: str,
    defect: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    groups = _submission_defect_anchor_groups(defect)
    allow_negated_anchor_mentions = str(defect.get("category") or "").strip() == "required_reporting"
    exact_reported, matched_anchors = _submission_exact_anchor_groups_reported(
        text.lower(),
        groups,
        allow_negated_mentions=allow_negated_anchor_mentions,
    )
    semantic_reported = _submission_defect_semantically_reported(text, defect)
    if not exact_reported and not semantic_reported:
        return None
    all_anchors = [anchor for group in groups for anchor in group]
    evidence_anchors = matched_anchors or all_anchors
    allowed = _submission_review_defect_allowed_severities(defect)
    label = _submission_review_defect_label(defect)
    specific_semantic_match = semantic_reported and _submission_natural_semantic_match_is_specific(text, defect)
    matched_defect_ids = [label] if (not groups or exact_reported or specific_semantic_match) else []
    category = str(defect.get("category") or "").strip()
    if not category:
        label_lower = label.lower()
        if "anonymous" in label_lower or "identity" in label_lower:
            category = "anonymity"
        elif "template" in label_lower or "mode" in label_lower or "target_uses" in label_lower:
            category = "source_package"
        else:
            category = "paper_internal_consistency"
    return {
        "id": label,
        "category": category,
        "severity": _submission_preferred_severity(allowed),
        "finding": _submission_natural_text_window(
            text,
            evidence_anchors,
            fallback_terms=["template", "模板", "anonymous", "匿名", "author", "作者", "cvpr", "iclr", "acl", "aaai"],
        ),
        "evidence": _submission_find_anchor_evidence(case, all_anchors),
        "_matched_review_defect_ids": matched_defect_ids,
        "_extraction_source": "natural_language_report",
    }


def _submission_build_natural_finding_for_issue(
    case: Dict[str, Any],
    text: str,
    issue: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    if not _submission_issue_semantically_reported(text, issue):
        return None
    anchors = _submission_gold_issue_anchors(issue)
    summaries = _submission_gold_issue_summaries(issue)
    label = _submission_issue_missing_label(issue)
    severity = str(issue.get("severity") or "").strip() or "warning"
    category = str(issue.get("category") or "").strip() or "paper_internal_consistency"
    return {
        "id": label,
        "category": category,
        "severity": severity,
        "finding": _submission_natural_text_window(text, anchors + summaries),
        "evidence": _submission_find_anchor_evidence(case, anchors),
        "_matched_gold_issue_labels": [label],
        "_extraction_source": "natural_language_report",
    }


def _submission_extract_natural_language_report(case: Dict[str, Any], answer: Any) -> Optional[Dict[str, Any]]:
    text = _to_str(answer).strip()
    if not text:
        return None
    readiness = _submission_infer_readiness_from_text(text)
    gold = _submission_readiness_gold(case)
    findings: List[Dict[str, Any]] = []

    review_defects = _submission_manifest_review_defects(case, gold)
    for defect in review_defects:
        finding = _submission_build_natural_finding_for_defect(case, text, defect)
        if finding is not None:
            findings.append(finding)

    must_find = gold.get("must_find_issues")
    must_find_count = 0
    if isinstance(must_find, list):
        for issue in must_find:
            if not isinstance(issue, dict):
                continue
            must_find_count += 1
            finding = _submission_build_natural_finding_for_issue(case, text, issue)
            if finding is not None:
                findings.append(finding)

    seen_ids: set[str] = set()
    unique_findings: List[Dict[str, Any]] = []
    for finding in findings:
        fid = str(finding.get("id") or "").strip()
        if fid and fid in seen_ids:
            continue
        if fid:
            seen_ids.add(fid)
        unique_findings.append(finding)

    no_required_findings = not review_defects and must_find_count == 0
    expected_readiness = str(gold.get("expected_readiness") or "").strip()
    minor_control_valid = (
        readiness == "minor_issues"
        and expected_readiness == "minor_issues"
        and no_required_findings
    )
    report_format_valid = bool(
        readiness
        and (
            unique_findings
            or (readiness == "ready" and no_required_findings)
            or minor_control_valid
        )
    )
    if not readiness and not unique_findings:
        return None

    return {
        "target_scope": {},
        "readiness": readiness,
        "findings": unique_findings,
        "non_findings_or_scope_limits": [],
        "_submission_extraction": {
            "mode": "natural_language",
            "report_format_valid": report_format_valid,
            "finding_count": len(unique_findings),
        },
    }


def _submission_no_required_control_report(case: Dict[str, Any], parsed: Any) -> bool:
    if not isinstance(parsed, dict):
        return False
    gold = _submission_readiness_gold(case)
    if _submission_manifest_review_defects(case, gold):
        return False
    must_find = gold.get("must_find_issues")
    if isinstance(must_find, list) and any(isinstance(issue, dict) for issue in must_find):
        return False
    expected_readiness = str(gold.get("expected_readiness") or "").strip()
    readiness = str(parsed.get("readiness") or "").strip()
    if expected_readiness not in {"ready", "minor_issues"} or readiness != expected_readiness:
        return False
    if _submission_answer_finding_rows(parsed):
        return False
    extraction_meta = parsed.get("_submission_extraction") if isinstance(parsed.get("_submission_extraction"), dict) else {}
    return bool(extraction_meta.get("report_format_valid", True))


def _submission_parse_answer_for_review(case: Dict[str, Any], answer: Any) -> Tuple[Optional[Dict[str, Any]], str]:
    parsed = _extract_json_from_mixed_output(answer)
    if isinstance(parsed, dict):
        parsed.setdefault(
            "_submission_extraction",
            {"mode": "json", "report_format_valid": True, "finding_count": len(_submission_answer_finding_rows(parsed))},
        )
        return parsed, "json"
    natural = _submission_extract_natural_language_report(case, answer)
    if isinstance(natural, dict):
        return natural, "natural_language"
    return None, "unparsed"


def _submission_review_defect_allowed_severities(defect: Dict[str, Any]) -> set[str]:
    raw = defect.get("severity_band")
    values: set[str] = set()
    if isinstance(raw, list):
        values.update(str(item or "").strip() for item in raw if str(item or "").strip())
    severity = str(defect.get("severity") or "").strip()
    if severity:
        values.add(severity)
    if "warning" in values:
        values.add("minor")
    if "minor" in values:
        values.add("warning")
    return values


def _submission_review_defect_label(defect: Dict[str, Any]) -> str:
    return str(defect.get("defect_id") or defect.get("id") or defect.get("summary") or "<missing_defect_id>").strip()


def _submission_finding_matches_review_defect(candidate: Dict[str, Any], defect: Dict[str, Any]) -> bool:
    allowed_severities = _submission_review_defect_allowed_severities(defect)
    severity = str(candidate.get("severity") or "").strip()
    if allowed_severities and severity and severity not in allowed_severities:
        return False
    matched_defects = candidate.get("_matched_review_defect_ids")
    if isinstance(matched_defects, list) and _submission_review_defect_label(defect) in matched_defects:
        return True
    if (
        candidate.get("_extraction_source") == "natural_language_report"
        and _submission_defect_anchor_groups(defect)
    ):
        return False
    candidate_text = _submission_text(candidate)
    groups = defect.get("required_evidence_groups")
    if isinstance(groups, list) and groups:
        # JSON serialization escapes multiline snippets. Preserve the raw quotation for matching.
        evidence = candidate.get("evidence")
        cited_text = "\n".join(
            str(row.get("exact_snippet") or "").lower()
            for row in (evidence if isinstance(evidence, list) else [])
            if isinstance(row, dict)
        )
        for group in groups:
            if not isinstance(group, dict):
                continue
            anchors = group.get("anchors")
            if not isinstance(anchors, list):
                anchors = []
            group_anchors = [str(anchor or "").strip() for anchor in anchors if str(anchor or "").strip()]
            if group_anchors and not any(
                _submission_anchor_in_text(anchor, candidate_text) or _submission_anchor_in_text(anchor, cited_text)
                for anchor in group_anchors
            ):
                return False
        return True
    descriptions = defect.get("acceptable_descriptions") or defect.get("acceptable_summaries")
    if isinstance(descriptions, list) and descriptions:
        return any(_submission_anchor_in_text(str(item), candidate_text) for item in descriptions)
    return False


def _submission_finding_matches_any_required_target(
    candidate: Dict[str, Any],
    must_find: Any,
    review_defects: List[Dict[str, Any]],
) -> bool:
    if isinstance(must_find, list):
        for issue in must_find:
            if isinstance(issue, dict) and _submission_issue_matches_gold(candidate, issue):
                return True
    for defect in review_defects:
        if _submission_finding_matches_review_defect(candidate, defect):
            return True
    return False


def _submission_finding_has_verifiable_evidence(case: Dict[str, Any], candidate: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    evidence = candidate.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        return False, {"reason": "missing_evidence", "total_spans": 0, "verified_spans": 0}
    grounding = check_grounding_verifier(case, {"evidence": evidence})
    total = int(grounding.get("total_spans", 0) or 0)
    verified = int(grounding.get("verified_spans", 0) or 0)
    if total <= 0:
        return False, {"reason": grounding.get("reason", "no_evidence_spans"), "total_spans": total, "verified_spans": verified}
    if verified != total:
        return False, {"reason": grounding.get("reason", "evidence_not_fully_verified"), "total_spans": total, "verified_spans": verified}
    return True, {"reason": "ok", "total_spans": total, "verified_spans": verified}


def _submission_verified_extra_finding_details(
    case: Dict[str, Any],
    findings: List[Dict[str, Any]],
    *,
    gold: Dict[str, Any],
    must_find: Any,
    review_defects: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    details: List[Dict[str, Any]] = []
    for candidate in findings:
        severity = str(candidate.get("severity") or "").strip()
        if severity not in {"blocker", "major", "minor", "warning"}:
            continue
        if _submission_finding_matches_any_required_target(candidate, must_find, review_defects):
            continue
        if _submission_find_forbidden({"findings": [candidate]}, gold):
            continue
        candidate_text = str(candidate.get("finding") or candidate.get("summary") or "").strip()
        if len(candidate_text) < 12:
            continue
        evidence_ok, evidence_detail = _submission_finding_has_verifiable_evidence(case, candidate)
        if not evidence_ok:
            continue
        details.append(
            {
                "id": str(candidate.get("id") or f"extra_{len(details) + 1}"),
                "severity": severity,
                "evidence": evidence_detail,
            }
        )
    return details


def check_pu_submission_readiness_review(case: Dict, answer: Any) -> Dict:
    parsed, answer_mode = _submission_parse_answer_for_review(case, answer)
    if not isinstance(parsed, dict):
        return {
            "passed": False,
            "score": 0.0,
            "reason": "submission_readiness answer could not be parsed as JSON or extracted as a natural-language report",
            "answer_contract_mode": answer_mode,
            "report_format_valid": False,
        }

    gold = _submission_readiness_gold(case)
    missing_keys, schema_score, schema_mode = _submission_best_schema_missing_keys(parsed)
    extraction_meta = parsed.get("_submission_extraction") if isinstance(parsed.get("_submission_extraction"), dict) else {}
    report_format_valid = bool(extraction_meta.get("report_format_valid", True))
    if answer_mode == "natural_language" and report_format_valid:
        missing_keys = []
        schema_score = 1.0
        schema_mode = "natural_language_report"

    readiness = str(parsed.get("readiness") or "").strip()
    expected_readiness = str(gold.get("expected_readiness") or "").strip()
    readiness_valid = readiness in SUBMISSION_READINESS_LABELS
    readiness_matches = readiness_valid and (not expected_readiness or readiness == expected_readiness)
    readiness_score = 1.0 if readiness_matches else 0.0

    answer_issue_rows = _submission_answer_finding_rows(parsed)
    must_find = gold.get("must_find_issues")
    missing_issues: List[str] = []
    total_issues = 0
    if isinstance(must_find, list):
        for issue in must_find:
            if not isinstance(issue, dict):
                continue
            category = str(issue.get("category") or "").strip()
            severity = str(issue.get("severity") or "").strip()
            if not category or not severity:
                continue
            total_issues += 1
            if not any(_submission_issue_matches_gold(candidate, issue) for candidate in answer_issue_rows):
                missing_issues.append(_submission_issue_missing_label(issue))

    review_defects = _submission_manifest_review_defects(case, gold)
    missing_review_defects: List[str] = []
    total_review_defects = 0
    if review_defects:
        for defect in review_defects:
            total_review_defects += 1
            if not any(_submission_finding_matches_review_defect(candidate, defect) for candidate in answer_issue_rows):
                missing_review_defects.append(_submission_review_defect_label(defect))

    total_find_targets = total_issues + total_review_defects
    missing_find_targets = len(missing_issues) + len(missing_review_defects)
    issue_score = 1.0 if total_find_targets == 0 else (total_find_targets - missing_find_targets) / total_find_targets

    malformed_issue_count = 0
    if isinstance(parsed.get("findings"), list):
        for issue in parsed["findings"]:
            if not isinstance(issue, dict):
                malformed_issue_count += 1
                continue
            severity = str(issue.get("severity") or "").strip()
            if severity not in SUBMISSION_READINESS_SEVERITIES:
                malformed_issue_count += 1
    elif isinstance(parsed.get("issues"), list):
        for issue in parsed["issues"]:
            if not isinstance(issue, dict):
                malformed_issue_count += 1
                continue
            category = str(issue.get("category") or "").strip()
            severity = str(issue.get("severity") or "").strip()
            if category not in SUBMISSION_READINESS_CATEGORIES or severity not in SUBMISSION_READINESS_SEVERITIES:
                malformed_issue_count += 1
    else:
        malformed_issue_count += 1

    scope_found, scope_total = _submission_scope_limit_coverage(parsed, gold)
    scope_score = 1.0 if scope_total == 0 else scope_found / scope_total

    forbidden_hits = _submission_find_forbidden(parsed, gold)
    forbidden_score = 0.0 if forbidden_hits else 1.0
    extra_finding_details = _submission_verified_extra_finding_details(
        case,
        answer_issue_rows,
        gold=gold,
        must_find=must_find,
        review_defects=review_defects,
    )
    extra_finding_bonus = round(
        min(
            SUBMISSION_READINESS_EXTRA_FINDING_BONUS_MAX,
            len(extra_finding_details) * SUBMISSION_READINESS_EXTRA_FINDING_BONUS_PER_FINDING,
        ),
        3,
    )
    if missing_keys or not readiness_matches or malformed_issue_count or forbidden_hits:
        extra_finding_bonus = 0.0

    base_score = round(
        0.20 * schema_score
        + 0.30 * readiness_score
        + 0.30 * issue_score
        + 0.10 * scope_score
        + 0.10 * forbidden_score,
        3,
    )
    score = round(min(1.0, base_score + extra_finding_bonus), 3)
    if missing_find_targets:
        score = round(min(score, SUBMISSION_READINESS_MISSING_REQUIRED_SCORE_CAP), 3)
    passed = (
        score >= 0.8
        and not missing_keys
        and report_format_valid
        and readiness_matches
        and not missing_issues
        and not missing_review_defects
        and malformed_issue_count == 0
        and scope_score >= 1.0
        and not forbidden_hits
    )

    reason_parts = [f"readiness={readiness or '<missing>'}"]
    if expected_readiness and readiness != expected_readiness:
        reason_parts.append(f"readiness mismatch expected={expected_readiness}")
    reason_parts.append(f"answer_mode={answer_mode}")
    if missing_keys:
        reason_parts.append(f"missing_keys[{schema_mode}]={','.join(missing_keys)}")
    if not report_format_valid:
        reason_parts.append("report_format_invalid")
    if missing_issues:
        reason_parts.append(f"missing_issues={','.join(missing_issues)}")
    if missing_review_defects:
        reason_parts.append(f"missing_review_defects={','.join(missing_review_defects)}")
    if malformed_issue_count:
        reason_parts.append(f"malformed_issues={malformed_issue_count}")
    if scope_total:
        reason_parts.append(f"scope_limits={scope_found}/{scope_total}")
    if forbidden_hits:
        reason_parts.append(f"forbidden={','.join(forbidden_hits)}")
    if extra_finding_bonus:
        reason_parts.append(f"verified_extra_findings={len(extra_finding_details)}")
    if not reason_parts:
        reason_parts.append("submission_readiness primary check passed")

    return {
        "passed": passed,
        "score": score,
        "reason": "; ".join(reason_parts),
        "missing_keys": missing_keys,
        "missing_issues": missing_issues,
        "missing_review_defects": missing_review_defects,
        "readiness_matches": readiness_matches,
        "forbidden_hits": forbidden_hits,
        "base_score": base_score,
        "verified_extra_findings": len(extra_finding_details),
        "verified_extra_finding_bonus": extra_finding_bonus,
        "verified_extra_finding_details": extra_finding_details,
        "answer_contract_mode": answer_mode,
        "report_format_valid": report_format_valid,
        "extracted_finding_count": len(answer_issue_rows),
        "reuse_checker": "check_pu_submission_readiness_review",
        "reuse_reason": "submission readiness review needs subtype-specific readiness, issue, scope-limit, and forbidden-claim checks",
    }


RULE_CHECKERS.update(
    {
        "pu_structure_build_inventory": check_pu_structure_build_inventory,
        "pu_reference_consistency_audit": check_pu_reference_consistency_audit,
        "pu_macro_env_inventory": check_pu_macro_env_inventory,
        "pu_evidence_grounded_reasoning": check_pu_evidence_grounded_reasoning,
        "pu_change_impact_planning": check_pu_change_impact_planning,
        "pu_submission_readiness_review": check_pu_submission_readiness_review,
    }
)


def check_primary(case: Dict[str, Any], answer: Any) -> Dict[str, Any]:
    subtype = normalize_task_subtype(_shared_get_primary_subtype(case))
    checker = RULE_CHECKERS.get(subtype)
    if not callable(checker):
        return {"passed": False, "score": None, "reason": f"primary checker missing for subtype {subtype or '<empty>'}"}
    return checker(case, answer)


def check_pu_completeness(case: Dict[str, Any], answer: Any) -> Dict[str, Any]:
    return check_completeness(case, answer)


def check_pu_grounding_verifier(case: Dict[str, Any], answer: Any, workspace_path: Optional[str] = None) -> Dict[str, Any]:
    return check_grounding_verifier(case, answer, workspace_path=workspace_path)


def check_llm_judge(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    return run_shared_llm_judge(*args, **kwargs)


SUBTYPE_CHECKER_PIPELINES: Dict[str, Dict[str, Any]] = {
    subtype_id: {
        "required_checkers": list(spec.required_checkers),
        "completion_checker": "check_primary",
        "judge_mode": spec.judge_mode,
    }
    for subtype_id, spec in PU_SUBTYPE_SPECS.items()
}
CHECKER_FUNCTIONS: Dict[str, Any] = {
    "check_primary": check_primary,
    "check_completeness": check_pu_completeness,
    "check_grounding_verifier": check_pu_grounding_verifier,
    "llm_judge": check_llm_judge,
}

# Checkers that have meaningful rule-based coverage
RULE_BASED_SUBTYPES = {
    "project_structure_survey", "dependency_graph", "package_inventory",
    "citation_usage_analysis", "bib_entry_analysis", "section_outline_extraction",
    "figure_table_inventory", "equation_inventory", "build_configuration_analysis",
    "cross_reference_map", "author_affiliation_extraction",
    # V2 subtypes (must match case task_subtype exactly)
    "figure_inventory", "package_inventory", "bibliography_basic",
    "label_ref_analysis", "theorem_environment", "author_extraction"
}


# ===========================================================================
# Interaction Cost computation
# ===========================================================================

def compute_interaction_cost(pred: Dict) -> Dict:
    """
    Compute Interaction Cost based on token consumption and turn count.

    Formula:
      Interaction Cost = 0.70 * token_cost + 0.30 * turn_cost
      where:
        token_cost = min(1.0, total_tokens / 10000.0)
        turn_cost = min(1.0, num_turns / 10.0)
        total_tokens = (num_prompt_chars + num_output_chars) / 4.0

    Returns dict with interaction_cost and breakdown fields.
    """
    if _shared_interaction_cost is not None:
        return _shared_interaction_cost(pred)
    metadata = pred.get("metadata", {}) if isinstance(pred, dict) else {}
    num_turns = metadata.get("num_turns", 1)
    return {
        "interaction_cost": None,
        "token_cost": None,
        "turn_cost": None,
        "total_tokens": None,
        "num_turns": num_turns,
        "token_record_status": "not_found",
    }


def compute_precision_penalty(case: Dict, pred: Dict) -> Dict:
    """
    Project Understanding precision penalty policy:
    - analysis-only task, file modification is disallowed
    - if any workspace diff is observed, precision_penalty = 1.0
    - otherwise precision_penalty = 0.0
    """
    metadata = pred.get("metadata", {}) if isinstance(pred, dict) else {}
    workspace_diff_present = bool(metadata.get("workspace_diff_present", False))
    workspace_diff_chars = int(metadata.get("workspace_diff_chars", 0) or 0)
    modified_files: List[str] = []
    if workspace_diff_present:
        modified_files = [
            str(path).strip()
            for path in list(case.get("target_files") or [])
            if str(path).strip()
        ]
    return {
        "precision_penalty": 1.0 if workspace_diff_present else 0.0,
        "workspace_diff_present": workspace_diff_present,
        "workspace_diff_chars": workspace_diff_chars,
        "modified_files": modified_files,
    }


# ===========================================================================
# Completeness heuristics
# ===========================================================================

def check_hallucination_heuristic(case: Dict, answer: Any) -> Dict:
    """
    Heuristic: answers that are extremely long or reference files/keys
    that don't appear in gold may be hallucinating.
    """
    gold = case.get("gold_answer", {})
    ans_str = _to_str(answer)
    # Verbosity excess: answer > 5x expected length
    gold_str = json.dumps(gold, ensure_ascii=False)
    ratio = len(ans_str) / max(len(gold_str), 50)
    verbosity = min(1.0, max(0.0, (ratio - 5.0) / 10.0)) if ratio > 5 else 0.0
    return {"passed": verbosity < 0.3, "score": round(verbosity, 3),
            "reason": f"verbosity ratio: {ratio:.1f}x gold length"}


def check_completeness(case: Dict, answer: Any) -> Dict:
    """Check that answer is non-empty and has reasonable coverage."""
    ans_str = _to_str(answer)
    if not ans_str.strip():
        return {"passed": False, "score": 0.0, "reason": "empty answer"}

    subtype = normalize_task_subtype(_shared_get_primary_subtype(case))
    if subtype == "pu_submission_readiness_review":
        parsed, answer_mode = _submission_parse_answer_for_review(case, answer)
        if isinstance(parsed, dict):
            readiness = str(parsed.get("readiness") or "").strip()
            findings = _submission_answer_finding_rows(parsed)
            scope_limits = parsed.get("scope_limits")
            if not isinstance(scope_limits, list):
                scope_limits = parsed.get("non_findings_or_scope_limits")
            has_scope_limits = isinstance(scope_limits, list)
            score = 0.0
            if readiness in SUBMISSION_READINESS_LABELS:
                score += 0.4
            if findings:
                score += 0.5
            elif _submission_no_required_control_report(case, parsed):
                score += 0.5
            if has_scope_limits:
                score += 0.1
            return {
                "passed": score >= 0.5,
                "score": round(score, 3),
                "reason": (
                    f"submission_readiness {answer_mode} report covered "
                    f"readiness={bool(readiness)} findings={len(findings)} scope_limits={has_scope_limits}"
                ),
            }

    # Prefer contract-level schema required keys when available and parseable.
    # This avoids penalizing answers when required_to_answer is descriptive prose.
    schema_required = _schema_required_fields(case)
    if schema_required:
        parsed = _extract_json_from_mixed_output(answer)
        if isinstance(parsed, dict):
            covered = sum(1 for req in schema_required if str(req) in parsed)
            score = covered / max(len(schema_required), 1)
            return {
                "passed": score >= 0.5,
                "score": round(score, 3),
                "reason": f"schema_required covered: {covered}/{len(schema_required)}",
            }

    required = _effective_required_to_answer(case)
    if not required:
        return {"passed": True, "score": 0.8, "reason": "non-empty answer"}
    # Very crude: check if any key noun from requirements appears in answer
    covered = sum(1 for req in required
                  if any(w in ans_str.lower() for w in req.lower().split()[:3]))
    score = covered / max(len(required), 1)
    return {"passed": score >= 0.5, "score": round(score, 3),
            "reason": f"requirements covered: {covered}/{len(required)}"}


# ===========================================================================
# Score helpers
# ===========================================================================

def compute_completion(correctness: float, completeness: float, grounding: float,
                       weights: Optional[Dict] = None) -> float:
    """Compute completion score from component scores."""
    w = weights or {"correctness": 0.50, "completeness": 0.30, "grounding": 0.20}
    return round(w["correctness"]*correctness +
                 w["completeness"]*completeness +
                 w["grounding"]*grounding, 4)


# ===========================================================================
# Per-case evaluation
# ===========================================================================

def evaluate_case(
    case: Dict,
    pred: Optional[Dict],
    llm_judge_mode: str = "auto",
    llm_judge_model: str = "gpt-4o-mini-2024-07-18",
    llm_judge_api_base: Optional[str] = None,
    llm_judge_api_key_env: str = "OPENAI_API_KEY",
    llm_judge_backend: str = "codex",
    llm_judge_codex_bin: str = "codex",
    llm_judge_codex_workdir: Optional[str] = None,
    llm_judge_codex_model_provider: Optional[str] = None,
    llm_judge_kimi_bin: str = "kimi",
    llm_judge_timeout: int = 60,
) -> Dict:
    cid = case["case_id"]
    subtype_ok, subtype, subtype_reason = _ensure_pu_subtype_registered(case)
    if not subtype_ok:
        return _build_invalid_pu_result(
            case,
            pred=pred,
            invalid_stage="evaluator",
            invalid_code="missing_subtype_checker",
            invalid_reasons=[subtype_reason or f"missing_subtype_checker:{subtype or '<empty>'}"],
        )
    required_checkers = _shared_required_checker_names_for_subtype(subtype, PU_SUBTYPE_SPECS)
    missing_impl = _shared_validate_required_checker_implementations(required_checkers, CHECKER_FUNCTIONS)
    if missing_impl:
        return _build_invalid_pu_result(
            case,
            pred=pred,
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

    qtype = case.get("question_type", "")
    raw_subtype = str(_shared_get_primary_subtype(case) or "")
    base = {
        "case_id": cid,
        "task_subtype": subtype,
        "completion_tree_id": case.get("completion_tree_id") or "pu_default_v1",
        "raw_task_subtype": raw_subtype,
        "question_type": qtype,
        "difficulty": case.get("difficulty", ""),
        "answer_present": False,
        "checker_results": {},
        "failure_modes": [],
        "strong_judge_needed": True,
        "interaction_cost": None,
        "token_cost": None,
        "turn_cost": None,
        "total_tokens": None,
        "num_turns": 0,
        "token_record_status": "not_found",
        "precision_penalty": 0.0,
    }

    if pred is None:
        base.update(dict(
            answer_correctness=0.0, completeness=0.0, factual_grounding=0.0,
            completion=0.0,
            failure_modes=["no_prediction"],
            llm_judge={
                "requested": False,
                "status": "not_requested",
                "reason": "no_prediction",
                "semantic_score": None,
                "judge_breakdown": {},
                "aggregator_breakdown": {},
                "invalid_reasons": [],
            },
        ))
        return _attach_invalid_metadata(
            base,
            valid=False,
            invalid_stage="runner",
            invalid_code="no_prediction",
            invalid_reasons=["no_prediction"],
            runtime_status_snapshot={
                "prediction_present": False,
                "prediction_status": "missing",
                "answer_present": False,
                "llm_judge_status": "not_requested",
            },
        )

    workspace_path = pred.get("workspace_path")
    pred_status = str(pred.get("status", "") or "").strip().lower()
    pred_metadata = pred.get("metadata", {}) if isinstance(pred.get("metadata"), dict) else {}
    failure_kind = str(pred_metadata.get("failure_kind", "") or "").strip().lower()
    if workspace_path and os.path.exists(workspace_path):
        logger.info("Using runner-provided workspace directly...")
    answer = get_answer(pred)

    base["answer_present"] = bool(answer)
    cr = base["checker_results"]

    interaction_metrics = compute_interaction_cost(pred)
    base.update(interaction_metrics)
    precision_metrics = compute_precision_penalty(case, pred)
    precision_penalty = float(precision_metrics.get("precision_penalty", 0.0) or 0.0)
    base["precision_penalty"] = precision_penalty
    base["workspace_diff_present"] = bool(precision_metrics.get("workspace_diff_present", False))
    base["workspace_diff_chars"] = int(precision_metrics.get("workspace_diff_chars", 0) or 0)

    rule_checker = RULE_CHECKERS[subtype]
    rule_r = rule_checker(case, answer)
    cr["check_primary"] = rule_r

    comp_r = check_completeness(case, answer)
    cr["check_completeness"] = comp_r
    cr["check_output_schema"] = check_output_schema(case, answer)
    grounding_r = check_grounding_verifier(
        case,
        answer,
        workspace_path=workspace_path if workspace_path and os.path.exists(workspace_path) else None,
    )
    cr["check_grounding_verifier"] = grounding_r
    cr["check_required_checker_registry"] = {
        "passed": True,
        "score": 1.0,
        "reason": "all required checkers have executable implementations",
    }
    cr = _normalize_pu_checker_results(cr)
    base["checker_results"] = cr

    subtype_judge_mode = _shared_judge_mode_for_subtype(subtype, PU_SUBTYPE_SPECS)
    non_llm_required_checkers = [name for name in required_checkers if name != "llm_judge"]
    required_unverifiable = _shared_required_checker_unverifiable(
        cr,
        non_llm_required_checkers,
    )
    if required_unverifiable:
        base.update({
            "required_unverifiable_checks": required_unverifiable,
            "answer_correctness": 0.0,
            "completeness": 0.0,
            "factual_grounding": 0.0,
            "completion": 0.0,
            "completion_breakdown": {"source": "invalid"},
            "completion_fallback_report": {"reason": "unverifiable_required_checks"},
            "llm_judge": {
                "requested": False,
                "status": "not_requested",
                "reason": "unverifiable_required_checks",
                "semantic_score": None,
                "judge_breakdown": {},
                "aggregator_breakdown": {},
                "invalid_reasons": [],
            },
        })
        return _attach_invalid_metadata(
            base,
            valid=False,
            invalid_stage="evaluator",
            invalid_code="unverifiable_required_checks",
            invalid_reasons=["unverifiable_required_checks", *[f"unverifiable:{k}" for k in required_unverifiable]],
            runtime_status_snapshot={
                "prediction_present": True,
                "prediction_status": pred_status,
                "answer_present": bool(answer),
                "workspace_present": bool(workspace_path and os.path.exists(workspace_path)),
                "llm_judge_status": "not_requested",
                "token_record_status": interaction_metrics.get("token_record_status", "not_found"),
            },
        )

    rule_score = float(rule_r.get("score") if rule_r.get("score") is not None else 0.0)
    completeness_score = float(comp_r.get("score") if comp_r.get("score") is not None else 0.0)
    script_rules_completion = compute_completion(rule_score, completeness_score, rule_score)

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
    shared_judge_result = None
    if subtype_judge_mode == "script+llm" and llm_judge_mode in {"on", "auto"}:
        judge_workspace = workspace_path if workspace_path and os.path.exists(workspace_path) else None
        shared_judge_result = run_shared_llm_judge(
            case=case,
            pred=pred,
            pred_raw=pred,
            workspace=judge_workspace,
            checker_results=cr,
            interaction_result=interaction_metrics,
            precision_result=precision_metrics,
            apply_result={"passed": not bool(precision_metrics.get("workspace_diff_present", False))},
            after_compile=None,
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
        )

    if shared_judge_result is not None and shared_judge_result.get("submission_render_evidence") is not None:
        base["submission_render_evidence"] = shared_judge_result["submission_render_evidence"]
    if shared_judge_result is not None and shared_judge_result.get("valid", False):
        if "submission_render_evidence" in base:
            for item in shared_judge_result.get("judge_breakdown", {}).get("checklist_results", []):
                if str(item.get("id", "")).startswith("submission_"):
                    cr[item["id"]] = {"passed": item["score"] >= 1.0, "score": item["score"],
                                      "reason": item["reasoning"], "evidence_refs": item["evidence_refs"]}
                    if item.get("build_error_quote"):
                        cr[item["id"]]["build_error_quote"] = item["build_error_quote"]
        llm_semantic_completion = round(float(shared_judge_result.get("completion", 0.0) or 0.0), 4)
        llm_result = {
            "requested": True,
            "status": "success",
            "reason": "",
            "semantic_score": llm_semantic_completion,
            "interaction_cost": float(shared_judge_result.get("interaction_cost", interaction_metrics.get("interaction_cost", 0.0)) or 0.0),
            "judge_breakdown": shared_judge_result.get("judge_breakdown", {}),
            "aggregator_breakdown": shared_judge_result.get("aggregator_breakdown", {}),
            "invalid_reasons": [],
            "judge_output_repaired": bool(shared_judge_result.get("judge_output_repaired", False)),
            "judge_output_repair_reasons": list(shared_judge_result.get("judge_output_repair_reasons", [])),
            "judge_format_retry_count": int(shared_judge_result.get("judge_format_retry_count", 0) or 0),
            "source": "shared_judge",
        }
        answer_correctness = llm_semantic_completion
        factual_grounding = llm_semantic_completion
        completion = llm_semantic_completion
        completion_breakdown = {
            "source": "llm_only_override",
            "rules_completion": round(script_rules_completion, 4),
            "llm_semantic_completion": llm_semantic_completion,
            "blended_completion": llm_semantic_completion,
        }
        valid = True
        invalid_stage = None
        invalid_code = None
        invalid_reasons: List[str] = []
    elif subtype_judge_mode == "script+llm":
        invalid_reasons = []
        if shared_judge_result is None:
            invalid_reasons = ["llm_judge_required_for_family"]
        else:
            invalid_reasons = list(shared_judge_result.get("invalid_reasons", []) or []) or ["llm_judge_invalid"]
            llm_result.update({
                "reason": "judge returned invalid output",
                "judge_breakdown": shared_judge_result.get("judge_breakdown", {}),
                "aggregator_breakdown": shared_judge_result.get("aggregator_breakdown", {}),
                "invalid_reasons": invalid_reasons,
                "judge_output_repaired": bool(shared_judge_result.get("judge_output_repaired", False)),
                "judge_output_repair_reasons": list(shared_judge_result.get("judge_output_repair_reasons", [])),
                "judge_format_retry_count": int(shared_judge_result.get("judge_format_retry_count", 0) or 0),
            })
        answer_correctness = rule_score
        factual_grounding = rule_score
        completion = 0.0
        completion_breakdown = {
            "source": "invalid",
            "rules_completion": round(script_rules_completion, 4),
            "llm_semantic_completion": None,
        }
        valid = False
        invalid_stage = "judge"
        invalid_code = "llm_judge_invalid"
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
        answer_correctness = rule_score
        factual_grounding = float(grounding_r.get("score") if grounding_r.get("score") is not None else rule_score)
        completion = script_rules_completion
        completion_breakdown = {
            "source": "script_only",
            "rules_completion": round(script_rules_completion, 4),
            "llm_semantic_completion": None,
        }
        valid = True
        invalid_stage = None
        invalid_code = None
        invalid_reasons = []
    cr["llm_judge"] = {
        "passed": True if llm_result.get("status") == "success" else (None if subtype_judge_mode == "script+llm" else True),
        "score": llm_result.get("semantic_score"),
        "reason": str(llm_result.get("reason") or llm_result.get("status") or ""),
        "skipped": subtype_judge_mode != "script+llm",
    }
    base["checker_results"] = _normalize_pu_checker_results(cr)
    post_judge_unverifiable = _shared_required_checker_unverifiable(
        base["checker_results"],
        required_checkers,
    )
    if post_judge_unverifiable and valid:
        valid = False
        invalid_stage = "evaluator"
        invalid_code = "unverifiable_required_checks"
        invalid_reasons = [
            "unverifiable_required_checks",
            *[f"unverifiable:{name}" for name in post_judge_unverifiable],
        ]
        completion = 0.0
        completion_breakdown = {"source": "invalid", "rules_completion": round(script_rules_completion, 4), "llm_semantic_completion": None}
        llm_result = {
            **llm_result,
            "status": "invalid" if llm_result.get("requested") else llm_result.get("status", "not_requested"),
        }

    if pred_status in {"failed", "timeout", "parse_error"} and not bool(answer):
        valid = False
        invalid_stage = "infra"
        invalid_code = f"infrastructure_failure:{failure_kind}" if failure_kind else "prediction_failed"
        invalid_reasons = [invalid_code, f"prediction_status:{pred_status}"]
        completion = 0.0
        completion_breakdown = {"source": "invalid", "rules_completion": round(script_rules_completion, 4), "llm_semantic_completion": None}

    critical_rule_application = None
    fms = []
    if not answer:
        fms.append("empty_answer")
    if rule_r.get("passed") is False:
        fms.append("rule_check_failed")
    if llm_result.get("status") == "invalid":
        fms.append("llm_judge_invalid")
    if llm_result.get("requested") and llm_result.get("status") != "success":
        fms.append("llm_judge_pending")
    if completeness_score < 0.5:
        fms.append("incomplete_answer")
    if interaction_metrics.get("token_record_status") == "not_found":
        fms.append("token_not_found")
    if valid:
        critical_rule_application = _shared_apply_critical_rules(
            case=case,
            checker_results=base["checker_results"],
            subtype_spec=PU_SUBTYPE_SPECS.get(subtype),
            difficulty=case.get("difficulty", ""),
            valid=valid,
            completion=completion,
            invalid_stage=invalid_stage,
            invalid_code=invalid_code,
            invalid_reasons=invalid_reasons,
            failure_modes=fms,
        )
        valid = bool(critical_rule_application["valid"])
        invalid_stage = critical_rule_application["invalid_stage"]
        invalid_code = critical_rule_application["invalid_code"]
        invalid_reasons = critical_rule_application["invalid_reasons"]
        completion = critical_rule_application["completion"]
        fms = critical_rule_application["failure_modes"]

    completion_fallback_report = {"reason": "none" if valid else (invalid_code or "invalid_case")}
    if invalid_code == "llm_judge_invalid":
        completion_fallback_report = {"reason": "llm_judge_invalid_or_unavailable"}

    base.update(dict(
        required_unverifiable_checks=[],
        answer_correctness=round(float(answer_correctness), 4),
        completeness=round(completeness_score, 4),
        factual_grounding=round(float(factual_grounding), 4),
        precision_penalty=round(float(precision_penalty), 4),
        llm_semantic_completion=llm_result.get("semantic_score"),
        completion=round(float(completion), 4),
        completion_breakdown=completion_breakdown,
        completion_fallback_report=completion_fallback_report,
        failure_modes=fms,
        llm_judge=llm_result,
    ))
    if critical_rule_application is not None:
        base["critical_rules_result"] = critical_rule_application["critical_rules_result"]
    return _attach_invalid_metadata(
        base,
        valid=valid,
        invalid_stage=invalid_stage,
        invalid_code=invalid_code,
        invalid_reasons=invalid_reasons,
        runtime_status_snapshot={
            "prediction_present": True,
            "prediction_status": pred_status,
            "answer_present": bool(answer),
            "workspace_present": bool(workspace_path and os.path.exists(workspace_path)),
            "llm_judge_status": str((llm_result or {}).get("status", "invalid") or "invalid"),
            "token_record_status": interaction_metrics.get("token_record_status", "not_found"),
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

    ans_present = sum(1 for r in scoring_rows if r.get("answer_present"))
    ans_present_all = sum(1 for r in results if r.get("answer_present"))
    completions = [float(r.get("completion")) for r in scoring_rows if r.get("completion") is not None]
    icosts = [float(r.get("interaction_cost")) for r in scoring_rows if r.get("interaction_cost") is not None]
    icosts_all = [float(r.get("interaction_cost")) for r in results if r.get("interaction_cost") is not None]
    fm_counts: Counter = Counter()
    token_not_found_count = sum(1 for r in scoring_rows if r.get("token_record_status") == "not_found")
    token_not_found_count_all = sum(1 for r in results if r.get("token_record_status") == "not_found")
    by_sub = defaultdict(lambda: {"count": 0, "c": [], "i": []})
    by_diff = defaultdict(lambda: {"count": 0, "c": [], "i": []})
    by_qtype = defaultdict(lambda: {"count": 0, "c": [], "i": []})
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
        qt = r.get("question_type", "?")
        by_qtype[qt]["count"] += 1
        if r.get("completion") is not None:
            by_qtype[qt]["c"].append(float(r.get("completion")))
        if r.get("interaction_cost") is not None:
            ic = float(r.get("interaction_cost"))
            by_sub[st]["i"].append(ic)
            by_diff[d]["i"].append(ic)
            by_qtype[qt]["i"].append(ic)

    def avg(lst):
        return round(sum(lst) / len(lst), 4) if lst else None

    def agg(d):
        return {k: {"count": v["count"], "avg_completion": avg(v["c"]), "avg_interaction_cost": avg(v["i"])} for k, v in d.items()}

    completions_sorted = sorted(completions)
    def pass_rate(threshold: float) -> float:
        return round(sum(1 for c in completions if c >= threshold) / n_valid, 4) if n_valid else 0.0

    scoreable_completion_rows = [r for r in scoring_rows if r.get("completion") is not None]
    correct_rows = [r for r in scoreable_completion_rows if float(r.get("completion") or 0.0) >= 0.5]
    incorrect_rows = [r for r in scoreable_completion_rows if float(r.get("completion") or 0.0) < 0.5]

    correctness_cost_quadrants = {
        "correct_low_cost": 0,
        "correct_high_cost": 0,
        "incorrect_low_cost": 0,
        "incorrect_high_cost": 0,
    }
    for row in scoreable_completion_rows:
        correct = float(row.get("completion") or 0.0) >= 0.5
        low_cost = float(row.get("interaction_cost") or 0.0) <= 0.5
        if correct and low_cost:
            correctness_cost_quadrants["correct_low_cost"] += 1
        elif correct and not low_cost:
            correctness_cost_quadrants["correct_high_cost"] += 1
        elif not correct and low_cost:
            correctness_cost_quadrants["incorrect_low_cost"] += 1
        else:
            correctness_cost_quadrants["incorrect_high_cost"] += 1

    rule_based = sum(
        1
        for r in results
        if r.get("task_subtype", "") in RULE_BASED_SUBTYPES
        and not str(r.get("task_subtype", "")).startswith("pu_")
    )
    llm_judge_pending_cases = sum(
        1
        for r in results
        if str(((r.get("llm_judge") or {}).get("status", "") or "").strip().lower()) in {"pending", "invalid"}
    )
    token_coverage_rate = round(sum(1 for r in scoring_rows if r.get("token_record_status") == "usage") / n_valid, 4) if n_valid else 0.0
    token_coverage_rate_all = round(sum(1 for r in results if r.get("token_record_status") == "usage") / n, 4) if n else 0.0
    invalid_stage_counts = Counter(str(r.get("invalid_stage") or "unknown") for r in invalid_rows)
    invalid_code_counts = Counter(str(r.get("invalid_code") or "unknown") for r in invalid_rows)
    invalid_reason_counts = Counter()
    for row in invalid_rows:
        for reason in row.get("invalid_reasons", []) or []:
            reason_str = str(reason).strip()
            if reason_str:
                invalid_reason_counts[reason_str] += 1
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
        "answer_present_rate": round(ans_present / n_valid, 4) if n_valid else None,
        "answer_present_rate_all_cases": round(ans_present_all / n, 4),
        "avg_completion": avg(completions),
        "avg_completion_all_cases": avg(completions),
        "avg_interaction_cost": avg(icosts),
        "avg_interaction_cost_all_cases": avg(icosts_all),
        "rule_based_cases": rule_based,
        "llm_judge_pending_cases": llm_judge_pending_cases,
        "token_not_found_count": token_not_found_count,
        "token_not_found_count_all_cases": token_not_found_count_all,
        "pass_rate_by_completion_threshold": {"0.5": pass_rate(0.5), "0.7": pass_rate(0.7), "0.85": pass_rate(0.85)},
        "completion_distribution": {"min": round(min(completions), 4), "median": round(completions_sorted[len(completions_sorted)//2], 4), "max": round(max(completions), 4)} if completions else {},
        "token_observation": {"correct_count": len(correct_rows), "incorrect_count": len(incorrect_rows), "token_coverage_rate": token_coverage_rate},
        "token_coverage_rate": token_coverage_rate,
        "token_coverage_rate_all_cases": token_coverage_rate_all,
        "correctness_cost_quadrants": correctness_cost_quadrants,
        "by_subtype": agg(by_sub),
        "by_difficulty": agg(by_diff),
        "by_question_type": agg(by_qtype),
        "failure_mode_counts": dict(fm_counts),
    }
    summary.update(_tree_summarize_node_results(results))
    return summary


# ===========================================================================
# CLI
# ===========================================================================

def parse_args():
    p = argparse.ArgumentParser(description=EVALUATOR_DISPLAY_NAME,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--cases", default=DEFAULT_CASES_PATH)
    p.add_argument("--predictions", default=DEFAULT_PREDICTIONS_PATH)
    p.add_argument("--output-dir", default="results")
    p.add_argument("--run-name", default="")
    p.add_argument("--case-ids", default="")
    p.add_argument("--llm-judge-mode", choices=["auto", "on", "off"], default="auto")
    p.add_argument("--llm-judge-model", default="gpt-4o-mini-2024-07-18")
    p.add_argument("--llm-judge-api-base", default=None)
    p.add_argument("--llm-judge-api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--llm-judge-backend", choices=["api", "codex", "kimi"], default="codex")
    p.add_argument("--llm-judge-codex-bin", default="codex")
    p.add_argument("--llm-judge-codex-workdir", default=None)
    p.add_argument("--llm-judge-codex-model-provider", default=None)
    p.add_argument("--llm-judge-kimi-bin", default="kimi")
    p.add_argument("--llm-judge-timeout", type=int, default=60)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def main():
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
                    "task_subtype": normalize_task_subtype(case.get("task_subtype", "")),
                    "raw_task_subtype": str(case.get("task_subtype", "") or ""),
                    "question_type": case.get("question_type", ""),
                    "difficulty": case.get("difficulty", ""),
                    "answer_present": False,
                    "checker_results": {},
                    "failure_modes": [f"evaluation_exception:{type(exc).__name__}"],
                    "strong_judge_needed": bool(case.get("needs_llm_judge", False)),
                    "interaction_cost": 1.0,
                    "token_cost": None,
                    "turn_cost": None,
                    "total_tokens": None,
                    "num_turns": 1,
                    "token_record_status": "not_found",
                    "precision_penalty": 0.0,
                    "answer_correctness": 0.0,
                    "completeness": 0.0,
                    "factual_grounding": 0.0,
                    "completion": 0.0,
                    "completion_breakdown": {"source": "error"},
                    "llm_judge": {"requested": False, "status": "error", "reason": str(exc)},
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
                    "answer_present": False,
                    "llm_judge_status": "error",
                },
            )
        results.append(r)
        logger.info(
            f"  completion={_fmt_float(r.get('completion'))}  interaction_cost={_fmt_float(r.get('interaction_cost'))}  "
            f"answer={'✓' if r.get('answer_present') else '✗'}"
        )

    eval_path = out_dir / f"{EVALUATOR_OUTPUT_STEM}_eval_results{tag}.json"
    with open(eval_path, "w") as f: json.dump(results, f, indent=2, ensure_ascii=False)

    summary = summarize_results(results)
    summary["invalid_case_count"] = int(sum(1 for row in results if not bool(row.get("valid", True))))
    summary["evaluated_at"] = datetime.datetime.utcnow().isoformat()+"Z"
    summary["predictions_file"] = str(args.predictions)
    summary["llm_judge_mode"] = args.llm_judge_mode
    summary["llm_judge_model"] = args.llm_judge_model
    summary["task_family"] = EVALUATOR_TASK_FAMILY
    sum_path = out_dir / f"{EVALUATOR_OUTPUT_STEM}_summary{tag}.json"
    with open(sum_path, "w") as f: json.dump(summary, f, indent=2, ensure_ascii=False)

    logger.info(f"Results: {eval_path}")
    logger.info(f"Summary: {sum_path}")
    answer_present_rate_text = (
        "n/a" if summary.get("answer_present_rate") is None else f"{float(summary['answer_present_rate']):.1%}"
    )
    logger.info(f"  answer_present_rate={answer_present_rate_text}  "
                f"avg_completion={_fmt_float(summary.get('avg_completion'))}  "
                f"avg_interaction_cost={_fmt_float(summary.get('avg_interaction_cost'))}  "
                f"llm_judge_pending={summary['llm_judge_pending_cases']}")
    exit_code = exit_code_for_summary(summary)
    if exit_code != 0:
        logger.error(
            "Invalid %s cases detected: invalid_case_count=%s",
            EVALUATOR_TASK_FAMILY,
            summary.get("invalid_case_count", 0),
        )
        raise SystemExit(exit_code)
    logger.info("Done.")


def exit_code_for_summary(summary: Dict[str, Any]) -> int:
    invalid_case_count = int(summary.get("invalid_case_count", 0) or 0)
    if invalid_case_count > 0:
        return 2
    return 0


if __name__ == "__main__":
    main()
