"""Validation helpers for shared LLM judging contracts."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Tuple


_EXPECTED_POLARITY = {
    "completion": "reward",
    "interaction_cost": "penalty",
}


def _json_pointer_get(payload: Dict[str, Any], pointer: str) -> Any:
    if not pointer.startswith("/"):
        raise ValueError(f"Invalid JSON pointer: {pointer}")
    pointer = {
        "/scope": "/evidence/discipline_metadata/allowed_scope",
        "/scope/allowed_files": "/evidence/discipline_metadata/allowed_scope",
        "/allowed_files": "/evidence/discipline_metadata/allowed_scope",
        "/target_files": "/target_files",
    }.get(pointer, pointer)
    current: Any = payload
    for raw_part in pointer.split("/")[1:]:
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if isinstance(current, list):
            try:
                current = current[int(part)]
            except Exception as exc:  # pragma: no cover - defensive
                raise ValueError(f"JSON pointer not found: {pointer}") from exc
        elif isinstance(current, dict) and part in current:
            current = current[part]
        else:
            raise ValueError(f"JSON pointer not found: {pointer}")
    return current


def _is_large_text_container(value: Any) -> bool:
    return isinstance(value, dict) and ("content" in value or "text" in value)


def iter_rubric_items(rubric: Dict[str, Any]) -> Iterable[Tuple[str, Dict[str, Any]]]:
    metric_checklists = rubric.get("metric_checklists", {})
    for metric, items in metric_checklists.items():
        for item in items:
            yield metric, item


def validate_rubric(rubric: Dict[str, Any]) -> Dict[str, Any]:
    metric_checklists = rubric.get("metric_checklists")
    if not isinstance(metric_checklists, dict) or not metric_checklists:
        raise ValueError("rubric.metric_checklists is required")

    seen_ids = set()
    for metric, items in metric_checklists.items():
        if metric not in _EXPECTED_POLARITY:
            raise ValueError(f"Unknown metric checklist: {metric}")
        if not isinstance(items, list):
            raise ValueError(f"rubric.metric_checklists.{metric} must be a list")
        if metric == "completion" and not items:
            raise ValueError("rubric.metric_checklists.completion must be a non-empty list")
        if not items:
            continue
        for item in items:
            item_id = item.get("id")
            if not item_id:
                raise ValueError(f"rubric.metric_checklists.{metric} item missing id")
            if item_id in seen_ids:
                raise ValueError(f"Duplicate checklist item id: {item_id}")
            seen_ids.add(item_id)
            if item.get("metric", metric) != metric:
                raise ValueError(f"Checklist item {item_id} metric mismatch: {item.get('metric')} != {metric}")
            polarity = item.get("polarity")
            if polarity != _EXPECTED_POLARITY[metric]:
                raise ValueError(f"Checklist item {item_id} polarity mismatch: {polarity} != {_EXPECTED_POLARITY[metric]}")
            weight = item.get("weight")
            if not isinstance(weight, (int, float)) or float(weight) <= 0:
                raise ValueError(f"Checklist item {item_id} weight must be > 0")
            expected_evidence = item.get("expected_evidence")
            if not isinstance(expected_evidence, list) or not expected_evidence:
                raise ValueError(f"Checklist item {item_id} expected_evidence must be a non-empty list")

    aggregator_policy = rubric.get("aggregator_policy")
    if not isinstance(aggregator_policy, dict):
        raise ValueError("rubric.aggregator_policy is required")
    return rubric


def validate_evidence_ref(evidence_bundle: Dict[str, Any], ref: str) -> None:
    if ref.startswith("excerpt:"):
        excerpt_id = ref.split(":", 1)[1]
        excerpts = evidence_bundle.get("evidence", {}).get("selected_excerpts", [])
        if not any(item.get("id") == excerpt_id for item in excerpts):
            raise ValueError(f"Excerpt reference not found: {ref}")
        return

    value = _json_pointer_get(evidence_bundle, ref)
    if _is_large_text_container(value):
        raise ValueError(f"Large text containers must be cited via excerpt refs: {ref}")


def validate_judge_output(
    rubric: Dict[str, Any],
    evidence_bundle: Dict[str, Any],
    judge_output: Dict[str, Any],
) -> Dict[str, Any]:
    checklist_results = judge_output.get("checklist_results")
    if not isinstance(checklist_results, list):
        raise ValueError("judge_output.checklist_results must be a list")

    expected = {(metric, item["id"]): item for metric, item in iter_rubric_items(rubric)}
    actual = {}

    for result in checklist_results:
        metric = result.get("metric")
        item_id = result.get("id")
        key = (metric, item_id)
        if key in actual:
            raise ValueError(f"Duplicate checklist result: {key}")
        if key not in expected:
            raise ValueError(f"Unexpected checklist result: {key}")
        score = result.get("score")
        if not isinstance(score, (int, float)) or not 0.0 <= float(score) <= 1.0:
            raise ValueError(f"Invalid checklist score for {key}: {score}")
        reasoning = str(result.get("reasoning", "") or "")
        if float(score) < 1.0 and not reasoning.strip():
            raise ValueError(f"Checklist result {key} must include reasoning when score < 1.0")
        refs = result.get("evidence_refs")
        if not isinstance(refs, list) or not refs:
            raise ValueError(f"Checklist result {key} must include evidence_refs")
        for ref in refs:
            validate_evidence_ref(evidence_bundle, str(ref))
        actual[key] = result

    missing = sorted(set(expected) - set(actual))
    if missing:
        raise ValueError(f"Missing checklist results: {missing}")
    return judge_output
