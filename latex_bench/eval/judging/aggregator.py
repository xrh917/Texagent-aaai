"""Aggregate validated judge outputs into benchmark-facing scores."""

from __future__ import annotations

import re
from typing import Any, Dict, List

from . import contracts


_SEMANTIC_BLOCKER_CAPS = {
    "cross_reference_target_mismatch": 0.75,
    "unsupported_evidence_pointer": 0.75,
    "missing_required_artifact_component": 0.65,
}


def _weighted_mean(results: Dict[str, float], items: List[Dict[str, Any]]) -> float:
    total_weight = 0.0
    weighted_sum = 0.0
    for item in items:
        weight = float(item["weight"])
        score = float(results[item["id"]])
        weighted_sum += weight * score
        total_weight += weight
    if total_weight == 0:
        return 0.0
    return weighted_sum / total_weight


def _script_metric_from_evidence(
    evidence_bundle: Dict[str, Any],
    metric: str,
) -> float:
    if metric == "interaction_cost":
        value = evidence_bundle.get("evidence", {}).get("interaction_facts", {}).get("interaction_cost")
        return float(value or 0.0)
    raise ValueError(f"Unsupported script metric: {metric}")


def _eval_condition(evidence_bundle: Dict[str, Any], condition: str) -> bool:
    match = re.fullmatch(r"(?P<pointer>/[^\s]+)\s*==\s*(?P<value>true|false|null|-?\d+(?:\.\d+)?|\".*?\")", condition)
    if not match:
        raise ValueError(f"Unsupported hard gate condition: {condition}")
    pointer = match.group("pointer")
    raw_expected = match.group("value")
    actual = contracts._json_pointer_get(evidence_bundle, pointer)
    if raw_expected == "true":
        expected = True
    elif raw_expected == "false":
        expected = False
    elif raw_expected == "null":
        expected = None
    elif raw_expected.startswith('"') and raw_expected.endswith('"'):
        expected = raw_expected[1:-1]
    else:
        expected = float(raw_expected) if "." in raw_expected else int(raw_expected)
    return actual == expected


def aggregate_scores(
    rubric: Dict[str, Any],
    evidence_bundle: Dict[str, Any],
    judge_output: Dict[str, Any],
) -> Dict[str, Any]:
    contracts.validate_rubric(rubric)
    contracts.validate_judge_output(rubric, evidence_bundle, judge_output)

    per_item_scores = {
        result["id"]: float(result["score"])
        for result in judge_output["checklist_results"]
    }

    metric_checklists = rubric["metric_checklists"]
    metrics: Dict[str, float] = {}
    for metric in ("completion", "interaction_cost"):
        items = metric_checklists.get(metric, []) or []
        if items:
            metrics[metric] = round(_weighted_mean(per_item_scores, items), 4)
        else:
            metrics[metric] = round(_script_metric_from_evidence(evidence_bundle, metric), 4)

    applied_hard_gates: List[str] = []
    for gate in rubric.get("aggregator_policy", {}).get("hard_gates", []):
        condition = gate["condition"]
        if _eval_condition(evidence_bundle, condition):
            applied_hard_gates.append(f"hard_gate:{condition}")
            if "set_completion" in gate:
                metrics["completion"] = float(gate["set_completion"])
            if "set_interaction_cost" in gate:
                metrics["interaction_cost"] = float(gate["set_interaction_cost"])

    visual_blockers = {
        str(item).strip()
        for item in list(judge_output.get("visual_blockers", []) or [])
        if str(item or "").strip()
    }
    if visual_blockers and not rubric.get("aggregator_policy", {}).get("submission_review"):
        if metrics.get("completion", 0.0) > 0.4:
            metrics["completion"] = 0.4
        blockers_str = ",".join(sorted(visual_blockers))
        applied_hard_gates.append(f"visual_blocker_cap:{blockers_str}")

    semantic_blockers = [
        str(item).strip()
        for item in list(judge_output.get("semantic_blockers", []) or [])
        if str(item or "").strip() in _SEMANTIC_BLOCKER_CAPS
    ]
    for blocker in sorted(set(semantic_blockers), key=semantic_blockers.index):
        cap = _SEMANTIC_BLOCKER_CAPS[blocker]
        if metrics.get("completion", 0.0) > cap:
            metrics["completion"] = cap
        applied_hard_gates.append(f"semantic_blocker_cap:{blocker}:{cap:.2f}")

    return {
        "valid": True,
        "invalid_reasons": [],
        "completion": round(metrics["completion"], 4),
        "interaction_cost": round(metrics["interaction_cost"], 4),
        "judge_breakdown": {
            "checklist_results": judge_output["checklist_results"],
            "semantic_blockers": semantic_blockers,
            "visual_blockers": sorted(visual_blockers),
            "findings": judge_output.get("findings", []),
            "overall_reasoning": judge_output.get("overall_reasoning", ""),
        },
        "aggregator_breakdown": {
            "completion_formula": rubric["aggregator_policy"]["metric_formulas"]["completion"],
            "interaction_cost_formula": rubric["aggregator_policy"]["metric_formulas"]["interaction_cost"],
            "applied_hard_gates": applied_hard_gates,
        },
    }
