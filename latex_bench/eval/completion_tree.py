"""Hierarchical completion tree engine for TexAgentBench evaluators."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, MutableMapping, Optional

import yaml


class CompletionTreeError(ValueError):
    """Base error for completion tree configuration or evaluation failures."""


class CompletionTreeValidationError(CompletionTreeError):
    """Raised when a completion tree config is malformed."""


class MissingLeafError(CompletionTreeError):
    """Raised when a required leaf result is absent."""


LeafMap = Mapping[str, Mapping[str, Any]]
NodeResults = Dict[str, Dict[str, Any]]


VALID_LEAF_SOURCES = {"checker", "llm_judge", "derived", "missing"}
MISSING_POLICY_FAIL = "fail"
MISSING_POLICY_SCORE_ZERO = "score_zero"
COMPLETION_TREE_SCHEMA_VERSION = "completion_tree/v1"
_TREE_OUTPUT_FIELDS = {
    "completion_tree_id",
    "completion_tree_hash",
    "completion_tree_schema_version",
    "node_results",
    "gate_failures",
}


def clamp_score(value: Any) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        score = 0.0
    if score < 0.0:
        return 0.0
    if score > 1.0:
        return 1.0
    return score


def make_leaf_result(
    *,
    score: Any,
    passed: Optional[bool] = None,
    source: str = "checker",
    evidence_refs: Optional[Iterable[Any]] = None,
    reason: str = "",
    checker_name: str = "",
    **extra: Any,
) -> Dict[str, Any]:
    """Normalize one atomic leaf score to the public node result schema."""

    normalized_score = clamp_score(score)
    normalized_passed = bool(normalized_score >= 1.0) if passed is None else bool(passed)
    normalized_source = str(source or "checker").strip() or "checker"
    if normalized_source not in VALID_LEAF_SOURCES:
        normalized_source = "derived"
    result = {
        "type": "leaf",
        "score": normalized_score,
        "passed": normalized_passed,
        "source": normalized_source,
        "evidence_refs": list(evidence_refs or []),
        "reason": str(reason or ""),
        "checker_name": str(checker_name or ""),
    }
    result.update(extra)
    return result


def leaf_from_checker(
    checker_results: Mapping[str, Any],
    checker_name: str,
    *,
    source: str = "checker",
    score_mode: str = "binary_passed",
    default_score: float = 0.0,
    default_passed: Optional[bool] = None,
    reason_prefix: str = "",
) -> Dict[str, Any]:
    """Adapt an existing checker result into a completion-tree leaf.

    ``score_mode`` values:
    - ``binary_passed``: score is 1/0 from ``passed``.
    - ``score``: checker ``score`` is already a success score in [0, 1].
    - ``inverse_score``: checker ``score`` is a penalty; leaf score is ``1 - score``.
    """

    raw = checker_results.get(checker_name)
    if not isinstance(raw, Mapping):
        return make_leaf_result(
            score=default_score,
            passed=bool(default_score >= 1.0) if default_passed is None else default_passed,
            source=source,
            reason=f"{reason_prefix}checker_missing:{checker_name}".strip(":"),
            checker_name=checker_name,
        )
    passed_raw = raw.get("passed")
    passed = bool(passed_raw) if passed_raw is not None else default_passed
    if score_mode == "score":
        score = clamp_score(raw.get("score", default_score))
        if passed is None:
            passed = bool(score >= 1.0)
    elif score_mode == "inverse_score":
        score = 1.0 - clamp_score(raw.get("score", 1.0 - default_score))
        if passed is None:
            passed = bool(score >= 1.0)
    else:
        score = 1.0 if passed is True else 0.0
        if passed is None:
            score = default_score
            passed = bool(score >= 1.0)
    reason = str(raw.get("reason") or raw.get("message") or "")
    evidence_refs = raw.get("evidence_refs")
    if not isinstance(evidence_refs, list):
        evidence_refs = []
    result = make_leaf_result(
        score=score,
        passed=bool(passed),
        source=source,
        evidence_refs=evidence_refs,
        reason=reason,
        checker_name=checker_name,
    )
    for key in ("details", "failures", "warnings", "matched", "missing", "unexpected"):
        if key in raw:
            result[key] = copy.deepcopy(raw[key])
    return result


def derived_leaf(
    score: Any,
    *,
    passed: Optional[bool] = None,
    reason: str = "",
    checker_name: str = "",
    source: str = "derived",
) -> Dict[str, Any]:
    return make_leaf_result(
        score=score,
        passed=passed,
        source=source,
        reason=reason,
        checker_name=checker_name,
    )


def binary_leaf(
    passed: Any,
    *,
    reason: str = "",
    checker_name: str = "",
    source: str = "derived",
) -> Dict[str, Any]:
    ok = bool(passed)
    return make_leaf_result(
        score=1.0 if ok else 0.0,
        passed=ok,
        source=source,
        reason=reason,
        checker_name=checker_name,
    )


def combine_leaf_results(
    leaf_id: str,
    children: Iterable[Mapping[str, Any]],
    *,
    source: str = "derived",
    checker_name: str = "",
    mode: str = "all",
    reason: str = "",
) -> Dict[str, Any]:
    """Combine several leaves into a derived leaf for gates or preservation nodes."""

    child_list = [child for child in children if isinstance(child, Mapping)]
    if not child_list:
        return make_leaf_result(
            score=0.0,
            passed=False,
            source=source,
            reason=reason or "no_child_evidence",
            checker_name=checker_name or leaf_id,
        )
    scores = [clamp_score(child.get("score")) for child in child_list]
    if mode == "any":
        score = max(scores)
        passed = any(bool(child.get("passed")) for child in child_list)
    elif mode == "average":
        score = sum(scores) / len(scores)
        passed = score >= 1.0
    else:
        score = min(scores)
        passed = all(bool(child.get("passed")) for child in child_list)
    failed = [
        str(child.get("checker_name") or child.get("id") or idx)
        for idx, child in enumerate(child_list)
        if not bool(child.get("passed"))
    ]
    return make_leaf_result(
        score=score,
        passed=passed,
        source=source,
        reason=reason or (";".join(failed) if failed else ""),
        checker_name=checker_name or leaf_id,
        children=[copy.deepcopy(dict(child)) for child in child_list],
    )


def hash_tree_config(config: Mapping[str, Any]) -> str:
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def default_completion_tree_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "config" / "completion_trees"


def load_completion_tree(tree_id: str, config_dir: Optional[str | Path] = None) -> Dict[str, Any]:
    base = Path(config_dir) if config_dir is not None else default_completion_tree_dir()
    tree_path = base / f"{tree_id}.yaml"
    if not tree_path.exists():
        raise FileNotFoundError(f"missing_completion_tree:{tree_path}")
    payload = yaml.safe_load(tree_path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, Mapping):
        raise CompletionTreeValidationError(f"completion_tree_schema_error:{tree_path}:root_required_object")
    config = copy.deepcopy(dict(payload))
    declared_tree_id = str(config.get("tree_id") or "").strip()
    if declared_tree_id and declared_tree_id != tree_id:
        raise CompletionTreeValidationError(
            f"completion_tree_schema_error:{tree_path}:tree_id_mismatch:{declared_tree_id}"
        )
    if not declared_tree_id:
        config["tree_id"] = tree_id
    config.setdefault("schema_version", COMPLETION_TREE_SCHEMA_VERSION)
    validate_completion_tree(config)
    return config


def _node_id(value: Any, *, path: str) -> str:
    node_id = str(value or "").strip()
    if not node_id:
        raise CompletionTreeValidationError(f"completion_tree_schema_error:{path}:missing_id")
    return node_id


def _children(node: Mapping[str, Any], *, path: str) -> list[Mapping[str, Any]]:
    raw = node.get("children", [])
    if not isinstance(raw, list) or not raw:
        raise CompletionTreeValidationError(f"completion_tree_schema_error:{path}.children:required_nonempty_list")
    out: list[Mapping[str, Any]] = []
    for idx, child in enumerate(raw):
        if not isinstance(child, Mapping):
            raise CompletionTreeValidationError(
                f"completion_tree_schema_error:{path}.children[{idx}]:required_object"
            )
        _node_id(child.get("id"), path=f"{path}.children[{idx}].id")
        out.append(child)
    return out


def validate_completion_tree(config: Mapping[str, Any]) -> None:
    schema_version = str(config.get("schema_version") or COMPLETION_TREE_SCHEMA_VERSION).strip()
    if schema_version != COMPLETION_TREE_SCHEMA_VERSION:
        raise CompletionTreeValidationError(
            f"completion_tree_schema_error:schema_version:expected_{COMPLETION_TREE_SCHEMA_VERSION}_got_{schema_version}"
        )
    tree_id = str(config.get("tree_id") or "").strip()
    if not tree_id:
        raise CompletionTreeValidationError("completion_tree_schema_error:tree_id:required")
    root = config.get("root")
    if not isinstance(root, Mapping):
        raise CompletionTreeValidationError("completion_tree_schema_error:root:required_object")
    if str(root.get("type") or "").strip() != "root":
        raise CompletionTreeValidationError("completion_tree_schema_error:root.type:expected_root")
    _node_id(root.get("id"), path="root.id")
    score_node = _node_id(root.get("score"), path="root.score")
    gates = root.get("gates", [])
    if not isinstance(gates, list):
        raise CompletionTreeValidationError("completion_tree_schema_error:root.gates:required_list")
    nodes = config.get("nodes", {})
    if not isinstance(nodes, Mapping):
        raise CompletionTreeValidationError("completion_tree_schema_error:nodes:required_object")
    if score_node not in nodes:
        raise CompletionTreeValidationError(f"completion_tree_schema_error:root.score:unknown_node:{score_node}")
    for gate_id in gates:
        gate_id_str = _node_id(gate_id, path="root.gates[]")
        if gate_id_str not in nodes:
            raise CompletionTreeValidationError(f"completion_tree_schema_error:root.gates:unknown_node:{gate_id_str}")
    for node_id, node in nodes.items():
        if not isinstance(node, Mapping):
            raise CompletionTreeValidationError(f"completion_tree_schema_error:nodes.{node_id}:required_object")
        node_type = str(node.get("type") or "").strip()
        if node_type not in {"weighted", "gate", "product", "minimum"}:
            raise CompletionTreeValidationError(f"completion_tree_schema_error:nodes.{node_id}.type:invalid:{node_type}")
        children = _children(node, path=f"nodes.{node_id}")
        if node_type == "weighted":
            for idx, child in enumerate(children):
                weight = child.get("weight")
                try:
                    weight_float = float(weight)
                except (TypeError, ValueError):
                    raise CompletionTreeValidationError(
                        f"completion_tree_schema_error:nodes.{node_id}.children[{idx}].invalid_weight"
                    )
                if weight_float <= 0.0:
                    raise CompletionTreeValidationError(
                        f"completion_tree_schema_error:nodes.{node_id}.children[{idx}].invalid_weight"
                    )
        if node_type == "gate":
            for child in children:
                if "required" in child and not isinstance(child.get("required"), bool):
                    raise CompletionTreeValidationError(
                        f"completion_tree_schema_error:nodes.{node_id}.children.required:expected_bool"
                    )
        if node_type == "product":
            for child in children:
                if "weight" in child:
                    raise CompletionTreeValidationError(
                        f"completion_tree_schema_error:nodes.{node_id}.children.weight:unexpected_for_product"
                    )
        if node_type == "minimum":
            for child in children:
                if "weight" in child:
                    raise CompletionTreeValidationError(
                        f"completion_tree_schema_error:nodes.{node_id}.children.weight:unexpected_for_minimum"
                    )


def _missing_policy(config: Mapping[str, Any]) -> str:
    policy = str(config.get("missing_policy") or MISSING_POLICY_FAIL).strip()
    if policy not in {MISSING_POLICY_FAIL, MISSING_POLICY_SCORE_ZERO}:
        raise CompletionTreeValidationError(f"completion_tree_schema_error:missing_policy:invalid:{policy}")
    return policy


def _missing_leaf(leaf_id: str, config: Mapping[str, Any]) -> Dict[str, Any]:
    if _missing_policy(config) == MISSING_POLICY_SCORE_ZERO:
        return make_leaf_result(
            score=0.0,
            passed=False,
            source="missing",
            reason="missing_leaf",
            checker_name=leaf_id,
        )
    raise MissingLeafError(f"missing_leaf:{leaf_id}")


def _eval_ref(
    ref_id: str,
    config: Mapping[str, Any],
    leaf_results: LeafMap,
    node_results: NodeResults,
    stack: tuple[str, ...],
) -> Dict[str, Any]:
    if ref_id in node_results:
        return node_results[ref_id]
    nodes = config.get("nodes", {})
    if ref_id in nodes:
        if ref_id in stack:
            raise CompletionTreeValidationError(f"completion_tree_schema_error:cycle:{'->'.join(stack + (ref_id,))}")
        return _eval_node(ref_id, nodes[ref_id], config, leaf_results, node_results, stack + (ref_id,))
    raw_leaf = leaf_results.get(ref_id)
    if raw_leaf is None:
        leaf = _missing_leaf(ref_id, config)
    else:
        if not isinstance(raw_leaf, Mapping):
            raise CompletionTreeValidationError(f"completion_tree_schema_error:leaf_result:{ref_id}:required_object")
        leaf = make_leaf_result(
            score=raw_leaf.get("score", 0.0),
            passed=raw_leaf.get("passed"),
            source=str(raw_leaf.get("source") or "checker"),
            evidence_refs=raw_leaf.get("evidence_refs") if isinstance(raw_leaf.get("evidence_refs"), list) else [],
            reason=str(raw_leaf.get("reason") or ""),
            checker_name=str(raw_leaf.get("checker_name") or ref_id),
            **{
                key: copy.deepcopy(value)
                for key, value in raw_leaf.items()
                if key
                not in {
                    "type",
                    "score",
                    "passed",
                    "source",
                    "evidence_refs",
                    "reason",
                    "checker_name",
                }
            },
        )
    leaf["id"] = ref_id
    node_results[ref_id] = leaf
    return leaf


def _eval_node(
    node_id: str,
    node: Mapping[str, Any],
    config: Mapping[str, Any],
    leaf_results: LeafMap,
    node_results: NodeResults,
    stack: tuple[str, ...],
) -> Dict[str, Any]:
    node_type = str(node.get("type") or "").strip()
    if node_type == "weighted":
        total = 0.0
        weight_sum = 0.0
        child_scores: Dict[str, float] = {}
        missing_optional: list[str] = []
        for child in _children(node, path=f"nodes.{node_id}"):
            child_id = _node_id(child.get("id"), path=f"nodes.{node_id}.children.id")
            optional = bool(child.get("optional", False))
            if optional and child_id not in config.get("nodes", {}) and child_id not in leaf_results:
                missing_optional.append(child_id)
                continue
            child_result = _eval_ref(child_id, config, leaf_results, node_results, stack)
            weight = float(child.get("weight"))
            total += weight * clamp_score(child_result.get("score"))
            weight_sum += weight
            child_scores[child_id] = clamp_score(child_result.get("score"))
        if weight_sum <= 0.0:
            raise CompletionTreeValidationError(f"completion_tree_schema_error:nodes.{node_id}:zero_weight_sum")
        score = total / weight_sum
        result = {
            "id": node_id,
            "type": "weighted",
            "score": clamp_score(score),
            "passed": score >= 1.0,
            "child_scores": child_scores,
            "weights": {
                _node_id(child.get("id"), path=f"nodes.{node_id}.children.id"): float(child.get("weight"))
                for child in _children(node, path=f"nodes.{node_id}")
            },
            "missing_optional_children": missing_optional,
        }
    elif node_type == "gate":
        child_scores: Dict[str, float] = {}
        failed_children: list[str] = []
        for child in _children(node, path=f"nodes.{node_id}"):
            child_id = _node_id(child.get("id"), path=f"nodes.{node_id}.children.id")
            child_result = _eval_ref(child_id, config, leaf_results, node_results, stack)
            child_scores[child_id] = clamp_score(child_result.get("score"))
            required = bool(child.get("required", True))
            if required and not bool(child_result.get("passed")):
                failed_children.append(child_id)
        passed = len(failed_children) == 0
        result = {
            "id": node_id,
            "type": "gate",
            "score": 1.0 if passed else 0.0,
            "passed": passed,
            "child_scores": child_scores,
            "failed_children": failed_children,
        }
    elif node_type == "product":
        score = 1.0
        child_scores: Dict[str, float] = {}
        failed_children: list[str] = []
        for child in _children(node, path=f"nodes.{node_id}"):
            child_id = _node_id(child.get("id"), path=f"nodes.{node_id}.children.id")
            child_result = _eval_ref(child_id, config, leaf_results, node_results, stack)
            child_score = clamp_score(child_result.get("score"))
            score *= child_score
            child_scores[child_id] = child_score
            if not bool(child_result.get("passed")):
                failed_children.append(child_id)
        result = {
            "id": node_id,
            "type": "product",
            "score": clamp_score(score),
            "passed": score >= 1.0,
            "child_scores": child_scores,
            "failed_children": failed_children,
        }
    elif node_type == "minimum":
        child_scores: Dict[str, float] = {}
        for child in _children(node, path=f"nodes.{node_id}"):
            child_id = _node_id(child.get("id"), path=f"nodes.{node_id}.children.id")
            child_result = _eval_ref(child_id, config, leaf_results, node_results, stack)
            child_scores[child_id] = clamp_score(child_result.get("score"))
        score = min(child_scores.values())
        result = {
            "id": node_id,
            "type": "minimum",
            "score": score,
            "passed": score >= 1.0,
            "child_scores": child_scores,
            "limiting_children": [
                child_id for child_id, child_score in child_scores.items() if child_score == score
            ],
        }
    else:
        raise CompletionTreeValidationError(f"completion_tree_schema_error:nodes.{node_id}.type:invalid:{node_type}")
    node_results[node_id] = result
    return result


def evaluate_completion_tree(config: Mapping[str, Any], leaf_results: LeafMap) -> Dict[str, Any]:
    validate_completion_tree(config)
    tree_config = copy.deepcopy(dict(config))
    tree_config.setdefault("schema_version", COMPLETION_TREE_SCHEMA_VERSION)
    node_results: NodeResults = {}
    root = tree_config["root"]
    score_node_id = _node_id(root.get("score"), path="root.score")
    score_result = _eval_ref(score_node_id, tree_config, leaf_results, node_results, ())
    gate_failures = []
    gates_product = 1.0
    for gate_id_raw in root.get("gates", []):
        gate_id = _node_id(gate_id_raw, path="root.gates[]")
        gate_result = _eval_ref(gate_id, tree_config, leaf_results, node_results, ())
        if not bool(gate_result.get("passed")):
            gates_product = 0.0
            gate_failures.append(
                {
                    "gate": gate_id,
                    "failed_children": list(gate_result.get("failed_children") or []),
                }
            )
    raw_score = clamp_score(score_result.get("score"))
    completion = raw_score * gates_product
    root_id = _node_id(root.get("id"), path="root.id")
    node_results[root_id] = {
        "id": root_id,
        "type": "root",
        "score": completion,
        "raw_score": raw_score,
        "passed": bool(gates_product >= 1.0 and raw_score >= 1.0),
        "gate_scores": {
            str(gate_id): clamp_score(node_results[str(gate_id)].get("score"))
            for gate_id in root.get("gates", [])
            if str(gate_id) in node_results
        },
        "score_node": score_node_id,
        "gate_failure_policy": "zero_completion",
    }
    root_score = clamp_score(node_results[root_id].get("score"))
    if clamp_score(completion) != root_score:
        raise CompletionTreeError(
            f"completion_tree_inconsistent_root_score:completion={completion}:root_score={root_score}"
        )
    return {
        "completion": completion,
        "completion_tree_id": str(tree_config.get("tree_id")),
        "completion_tree_hash": hash_tree_config(tree_config),
        "completion_tree_schema_version": str(tree_config.get("schema_version") or COMPLETION_TREE_SCHEMA_VERSION),
        "node_results": node_results,
        "gate_failures": gate_failures,
    }


def attach_completion_tree_result(result: MutableMapping[str, Any], tree_result: Mapping[str, Any]) -> None:
    result["completion"] = clamp_score(tree_result.get("completion"))
    result["completion_tree_id"] = tree_result.get("completion_tree_id")
    result["completion_tree_hash"] = tree_result.get("completion_tree_hash")
    result["completion_tree_schema_version"] = tree_result.get(
        "completion_tree_schema_version",
        COMPLETION_TREE_SCHEMA_VERSION,
    )
    result["node_results"] = copy.deepcopy(dict(tree_result.get("node_results") or {}))
    result["gate_failures"] = copy.deepcopy(list(tree_result.get("gate_failures") or []))
    root_id = None
    for node_id, node in result["node_results"].items():
        if isinstance(node, Mapping) and node.get("type") == "root":
            root_id = node_id
            break
    if root_id is not None and clamp_score(result["completion"]) != clamp_score(result["node_results"][root_id].get("score")):
        raise CompletionTreeError(
            f"completion_tree_attach_inconsistent_root_score:completion={result['completion']}:root={root_id}"
        )


def attach_invalid_completion_result(result: MutableMapping[str, Any], *, reason: str = "") -> None:
    """Mark an evaluator/judge failure as not scoreable.

    Infrastructure/evaluator invalidity is not a model task failure. It should
    not be converted to a zero completion or included in node averages.
    """

    for field in _TREE_OUTPUT_FIELDS:
        result.pop(field, None)
    result["completion"] = None
    result["valid"] = False
    result["invalid"] = True
    result["scoring_eligible"] = False
    code = str(reason or result.get("invalid_code") or result.get("scoring_exclusion_reason") or "invalid_evaluation")
    result["evaluation_invalid_reason"] = code
    result["scoring_exclusion_reason"] = code
    result["node_results"] = {}
    result["gate_failures"] = []


def select_completion_tree_id(
    *,
    case: Mapping[str, Any],
    subtype_specs: Optional[Mapping[str, Any]] = None,
    default_tree_id: str,
    profile_tree_ids: Optional[Mapping[str, str]] = None,
) -> str:
    explicit = str(case.get("completion_tree_id") or "").strip()
    if explicit:
        return explicit
    primary = str(case.get("primary_subtype") or case.get("task_subtype") or "").strip()
    if profile_tree_ids and primary in profile_tree_ids:
        return profile_tree_ids[primary]
    if subtype_specs:
        spec = subtype_specs.get(primary)
        tree_id = str(getattr(spec, "completion_tree_id", "") or "").strip() if spec is not None else ""
        if tree_id:
            return tree_id
    return default_tree_id


def finalize_with_completion_tree(
    result: MutableMapping[str, Any],
    *,
    tree_id: str,
    leaf_results: LeafMap,
    tree_config_dir: Optional[str | Path] = None,
    tree_config: Optional[Mapping[str, Any]] = None,
    legacy_debug_fields: Iterable[str] = (),
    deprecated_metric_fields: Iterable[str] = (),
) -> MutableMapping[str, Any]:
    """Evaluate a frozen completion tree and make it the sole top-level score."""

    legacy = dict(result.get("legacy_compatibility") or {})
    old_completion_debug = result.pop("completion_debug", None)
    if isinstance(old_completion_debug, Mapping):
        legacy.update(copy.deepcopy(dict(old_completion_debug)))
    for field in legacy_debug_fields:
        if field in result:
            legacy[field] = result.pop(field)
    if "legacy_completion" not in legacy and "completion" in result:
        legacy["legacy_completion"] = result.get("completion")
    if legacy:
        result["legacy_compatibility"] = legacy

    deprecated = dict(result.get("deprecated_metrics") or {})
    for field in deprecated_metric_fields:
        if field in result:
            deprecated[field] = result.pop(field)
    if deprecated:
        deprecated.setdefault(
            "warning",
            "Deprecated metrics are retained for compatibility only and are not official scores.",
        )
        result["deprecated_metrics"] = deprecated

    for field in _TREE_OUTPUT_FIELDS:
        result.pop(field, None)

    scoring_eligible = result.get("scoring_eligible")
    if scoring_eligible is False or (
        scoring_eligible is None and (result.get("valid") is False or result.get("invalid") is True)
    ):
        attach_invalid_completion_result(
            result,
            reason=str(result.get("invalid_code") or result.get("scoring_exclusion_reason") or "invalid_evaluation"),
        )
        return result

    frozen_tree_config = copy.deepcopy(dict(tree_config)) if tree_config is not None else load_completion_tree(tree_id, config_dir=tree_config_dir)
    frozen_tree_config.setdefault("tree_id", tree_id)
    frozen_tree_config.setdefault("schema_version", COMPLETION_TREE_SCHEMA_VERSION)
    tree_result = evaluate_completion_tree(frozen_tree_config, leaf_results)
    attach_completion_tree_result(result, tree_result)
    return result


def summarize_node_results(results: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    gate_counts: Dict[str, int] = {}
    node_totals: Dict[str, float] = {}
    node_counts: Dict[str, int] = {}
    by_family: Dict[str, Dict[str, Dict[str, float]]] = {}
    by_subtype: Dict[str, Dict[str, Dict[str, float]]] = {}

    for result in results:
        if result.get("scoring_eligible") is False:
            continue
        for failure in result.get("gate_failures") or []:
            if isinstance(failure, Mapping):
                gate = str(failure.get("gate") or "").strip()
                if gate:
                    gate_counts[gate] = gate_counts.get(gate, 0) + 1
        family = str(result.get("task_family") or "").strip()
        subtype = str(result.get("task_subtype") or result.get("primary_subtype") or "").strip()
        nodes = result.get("node_results")
        if not isinstance(nodes, Mapping):
            continue
        for node_id, node_result in nodes.items():
            if not isinstance(node_result, Mapping):
                continue
            score = node_result.get("score")
            if score is None:
                continue
            numeric = clamp_score(score)
            node_totals[str(node_id)] = node_totals.get(str(node_id), 0.0) + numeric
            node_counts[str(node_id)] = node_counts.get(str(node_id), 0) + 1
            if family:
                bucket = by_family.setdefault(family, {}).setdefault(str(node_id), {"total": 0.0, "count": 0})
                bucket["total"] += numeric
                bucket["count"] += 1
            if subtype:
                bucket = by_subtype.setdefault(subtype, {}).setdefault(str(node_id), {"total": 0.0, "count": 0})
                bucket["total"] += numeric
                bucket["count"] += 1

    def _averages(raw: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
        return {
            key: {
                node_id: values["total"] / values["count"]
                for node_id, values in nodes.items()
                if values["count"]
            }
            for key, nodes in raw.items()
        }

    return {
        "gate_failure_counts": gate_counts,
        "node_average_scores": {
            node_id: node_totals[node_id] / node_counts[node_id]
            for node_id in sorted(node_totals)
            if node_counts[node_id]
        },
        "family_node_average_scores": _averages(by_family),
        "subtype_node_average_scores": _averages(by_subtype),
    }
