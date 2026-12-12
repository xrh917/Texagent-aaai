"""Shared strict evaluator result protocol helpers."""

from __future__ import annotations

import inspect
import re
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple


VALID_INVALID_STAGES = {"runner", "infra", "evaluator", "judge", "none"}
NON_EXECUTABLE_CHECKER_SOURCE_FRAGMENTS = (
    "not this placeholder",
    "stub (requires",
    "would compare",
    "delegated to subtype script checker",
    "default pass",
)


def _clean_reasons(invalid_reasons: Optional[Iterable[Any]]) -> List[str]:
    return [str(item).strip() for item in (invalid_reasons or []) if str(item).strip()]


def normalize_checker_result(value: Any) -> Dict[str, Any]:
    if not isinstance(value, dict):
        return {
            "passed": None,
            "score": None,
            "reason": "checker returned non-dict result",
            "raw_result": value,
        }
    out = dict(value)
    if "passed" not in out:
        if "success" in out:
            out["passed"] = bool(out.get("success"))
        elif out.get("skipped"):
            out["passed"] = None
        else:
            out["passed"] = None
    if "score" not in out:
        if out.get("skipped") or out.get("passed") is None:
            out["score"] = None
        elif out.get("passed") is True:
            out["score"] = 1.0
        elif out.get("passed") is False:
            out["score"] = 0.0
        else:
            out["score"] = None
    if "reason" not in out:
        details = out.get("details")
        if isinstance(details, dict):
            out["reason"] = str(details.get("error") or details.get("reason") or "")
        else:
            out["reason"] = ""
    if out.get("skipped") and out.get("passed") is not None:
        out["passed"] = None
    return out


def normalize_checker_results(payload: Dict[str, Any]) -> Dict[str, Any]:
    checker_results = payload.get("checker_results")
    if not isinstance(checker_results, dict):
        payload["checker_results"] = {}
        return payload
    payload["checker_results"] = {
        str(key): normalize_checker_result(value)
        for key, value in checker_results.items()
    }
    return payload


def attach_invalid_metadata(
    payload: Dict[str, Any],
    *,
    valid: bool,
    invalid_stage: Optional[str] = None,
    invalid_code: Optional[str] = None,
    invalid_reasons: Optional[Iterable[Any]] = None,
    runtime_status_snapshot: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    reasons = _clean_reasons(invalid_reasons)
    is_valid = bool(valid) and not reasons
    if is_valid:
        stage = "none"
        code = "none"
        reasons = []
    else:
        stage = str(invalid_stage or "evaluator").strip().lower()
        if stage not in VALID_INVALID_STAGES or stage == "none":
            stage = "evaluator"
        code = str(invalid_code or "").strip() or (reasons[0] if reasons else "invalid_case")
        if not reasons:
            reasons = [code]

    scoring_eligible = is_valid or stage == "runner"
    payload["valid"] = is_valid
    payload["invalid"] = not is_valid
    payload["invalid_stage"] = stage
    payload["invalid_code"] = code
    payload["invalid_reasons"] = reasons
    payload["scoring_eligible"] = scoring_eligible
    payload["scoring_exclusion_reason"] = None if scoring_eligible else code
    payload["runtime_status_snapshot"] = runtime_status_snapshot or {}
    normalize_checker_results(payload)
    return payload


def mark_invalid(
    payload: Dict[str, Any],
    *,
    invalid_stage: str,
    invalid_code: str,
    invalid_reasons: Optional[Iterable[Any]] = None,
    runtime_status_snapshot: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return attach_invalid_metadata(
        payload,
        valid=False,
        invalid_stage=invalid_stage,
        invalid_code=invalid_code,
        invalid_reasons=invalid_reasons or [invalid_code],
        runtime_status_snapshot=runtime_status_snapshot,
    )


def required_checker_unverifiable(
    checker_results: Mapping[str, Any],
    required_names: Iterable[str],
) -> List[str]:
    missing_or_unverifiable: List[str] = []
    for name in required_names:
        result = checker_results.get(name)
        if not isinstance(result, dict):
            missing_or_unverifiable.append(str(name))
            continue
        normalized = normalize_checker_result(result)
        if normalized.get("skipped") or normalized.get("passed") is None:
            missing_or_unverifiable.append(str(name))
    return sorted(set(missing_or_unverifiable))


def ensure_subtype_registered(
    case: Mapping[str, Any],
    registry: Mapping[str, Any],
    *,
    aliases: Optional[Mapping[str, str]] = None,
) -> Tuple[bool, str, str]:
    raw_subtype = str(case.get("primary_subtype") or case.get("task_subtype", "") or "").strip()
    subtype = str((aliases or {}).get(raw_subtype, raw_subtype)).strip()
    if subtype and subtype in registry:
        return True, subtype, ""
    display = subtype or "<empty>"
    return False, subtype, f"missing_subtype_checker:{display}"


def get_primary_subtype(case: Mapping[str, Any]) -> str:
    return str(case.get("primary_subtype") or case.get("task_subtype", "") or "").strip()


def required_checker_names_for_subtype(
    subtype: str,
    subtype_specs: Mapping[str, Any],
) -> List[str]:
    spec = subtype_specs.get(str(subtype or "").strip())
    required = getattr(spec, "required_checkers", None)
    if required is None and isinstance(spec, Mapping):
        required = spec.get("required_checkers")
    return [str(item).strip() for item in (required or []) if str(item).strip()]


def judge_mode_for_subtype(subtype: str, subtype_specs: Mapping[str, Any]) -> str:
    spec = subtype_specs.get(str(subtype or "").strip())
    mode = getattr(spec, "judge_mode", None)
    if mode is None and isinstance(spec, Mapping):
        mode = spec.get("judge_mode")
    return str(mode or "script").strip()


def validate_required_checker_implementations(
    required_names: Iterable[str],
    checker_functions: Mapping[str, Callable[..., Any]],
) -> List[str]:
    missing: List[str] = []
    for name in required_names:
        checker_name = str(name or "").strip()
        if not checker_name:
            continue
        executable, _reason = is_executable_checker(checker_functions.get(checker_name))
        if not executable:
            missing.append(checker_name)
    return sorted(set(missing))


def is_executable_checker(fn: Any) -> Tuple[bool, str]:
    if not callable(fn):
        return False, "not_callable"
    name = getattr(fn, "__name__", "")
    if name == "<lambda>":
        return False, "lambda_placeholder"
    lowered_name = str(name or "").lower()
    if "placeholder" in lowered_name or "stub" in lowered_name:
        return False, f"placeholder_name:{name}"
    try:
        source = inspect.getsource(fn).lower()
    except (OSError, TypeError):
        source = ""
    for fragment in NON_EXECUTABLE_CHECKER_SOURCE_FRAGMENTS:
        if fragment in source:
            return False, f"placeholder_source:{fragment}"
    return True, ""


_CRITICAL_RULE_EXPR_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\s*(==|>=|<=)\s*"
    r"(true|false|null|[+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*$",
    flags=re.IGNORECASE,
)


def _rule_attr(rule: Any, name: str, default: Any = None) -> Any:
    if isinstance(rule, Mapping):
        return rule.get(name, default)
    return getattr(rule, name, default)


def normalize_difficulty_level(difficulty: Any) -> str:
    text = str(difficulty or "").strip().upper()
    match = re.search(r"\bL([123])\b", text)
    if match:
        return f"L{match.group(1)}"
    match = re.search(r"L([123])", text)
    if match:
        return f"L{match.group(1)}"
    return text or "L1"


def parse_critical_rule_expr(expr: Any) -> Dict[str, Any]:
    text = str(expr or "").strip()
    match = _CRITICAL_RULE_EXPR_RE.match(text)
    if not match:
        return {
            "ok": False,
            "reason": "unsupported_expression_syntax",
            "expr": text,
        }
    checker_name, field, operator, raw_value = match.groups()
    field = field.lower()
    operator = operator.strip()
    raw_value_l = raw_value.lower()
    if field == "passed":
        if operator != "==":
            return {
                "ok": False,
                "reason": "passed_supports_only_equality",
                "expr": text,
                "checker_name": checker_name,
                "field": field,
            }
        if raw_value_l not in {"true", "false", "null"}:
            return {
                "ok": False,
                "reason": "passed_requires_true_false_or_null",
                "expr": text,
                "checker_name": checker_name,
                "field": field,
            }
        expected = {"true": True, "false": False, "null": None}[raw_value_l]
    elif field == "score":
        if raw_value_l in {"true", "false", "null"}:
            return {
                "ok": False,
                "reason": "score_requires_numeric_literal",
                "expr": text,
                "checker_name": checker_name,
                "field": field,
            }
        expected = float(raw_value)
    elif raw_value_l in {"true", "false", "null"}:
        if operator != "==":
            return {
                "ok": False,
                "reason": "boolean_fields_support_only_equality",
                "expr": text,
                "checker_name": checker_name,
                "field": field,
            }
        expected = {"true": True, "false": False, "null": None}[raw_value_l]
    else:
        expected = float(raw_value)
    return {
        "ok": True,
        "expr": text,
        "checker_name": checker_name,
        "field": field,
        "operator": operator,
        "expected": expected,
    }


def evaluate_critical_rule_expr(
    expr: Any,
    checker_results: Mapping[str, Any],
) -> Dict[str, Any]:
    parsed = parse_critical_rule_expr(expr)
    if not parsed.get("ok"):
        return {
            "passed": False,
            "reason": f"expression_parse_error:{parsed.get('reason')}",
            "parsed": parsed,
        }
    checker_name = str(parsed["checker_name"])
    field = str(parsed["field"])
    if checker_name not in checker_results:
        return {
            "passed": False,
            "reason": f"checker_not_found:{checker_name}",
            "parsed": parsed,
        }
    result = checker_results.get(checker_name)
    if not isinstance(result, Mapping):
        return {
            "passed": False,
            "reason": f"checker_result_not_object:{checker_name}",
            "parsed": parsed,
        }
    if field not in result:
        return {
            "passed": False,
            "reason": f"field_not_found:{checker_name}.{field}",
            "parsed": parsed,
        }
    actual = result.get(field)
    expected = parsed["expected"]
    operator = str(parsed["operator"])
    if isinstance(expected, bool) or expected is None:
        passed = actual is expected
    else:
        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            return {
                "passed": False,
                "reason": f"field_not_numeric:{checker_name}.{field}",
                "parsed": parsed,
                "actual": actual,
            }
        actual_f = float(actual)
        expected_f = float(expected)
        if operator == ">=":
            passed = actual_f >= expected_f
        elif operator == "<=":
            passed = actual_f <= expected_f
        elif operator == "==":
            passed = abs(actual_f - expected_f) <= 1e-9
        else:
            return {
                "passed": False,
                "reason": f"unsupported_operator:{operator}",
                "parsed": parsed,
                "actual": actual,
            }
    return {
        "passed": bool(passed),
        "reason": "ok" if passed else f"expr_false:{parsed.get('expr')}",
        "parsed": parsed,
        "actual": actual,
    }


def validate_critical_rule_binding(
    rule: Any,
    checker_functions: Mapping[str, Callable[..., Any]],
) -> Dict[str, Any]:
    parsed = parse_critical_rule_expr(_rule_attr(rule, "expr", ""))
    rule_id = str(_rule_attr(rule, "id", "") or "").strip()
    base = {
        "rule_id": rule_id,
        "expr": str(_rule_attr(rule, "expr", "") or "").strip(),
        "checker_name": parsed.get("checker_name"),
        "field": parsed.get("field"),
    }
    if not parsed.get("ok"):
        return {**base, "passed": False, "reason": f"expression_parse_error:{parsed.get('reason')}"}
    field = str(parsed.get("field") or "")
    checker_name = str(parsed.get("checker_name") or "")
    executable, reason = is_executable_checker(checker_functions.get(checker_name))
    if not executable:
        return {**base, "passed": False, "reason": f"checker_not_executable:{reason}"}
    return {**base, "passed": True, "reason": "ok"}


def apply_critical_rules(
    *,
    case: Mapping[str, Any],
    checker_results: Mapping[str, Any],
    subtype_spec: Any,
    difficulty: Any,
    valid: bool,
    completion: Any,
    invalid_stage: Optional[str] = None,
    invalid_code: Optional[str] = None,
    invalid_reasons: Optional[Iterable[Any]] = None,
    failure_modes: Optional[Iterable[Any]] = None,
) -> Dict[str, Any]:
    current_level = normalize_difficulty_level(difficulty or case.get("difficulty"))
    reasons = _clean_reasons(invalid_reasons)
    modes = _clean_reasons(failure_modes)
    current_valid = bool(valid)
    current_invalid_stage = invalid_stage
    current_invalid_code = invalid_code
    try:
        current_completion = float(completion if completion is not None else 0.0)
    except Exception:
        current_completion = 0.0

    critical_rules = list(_rule_attr(subtype_spec, "critical_rules", ()) or ())
    executed_rules: List[Dict[str, Any]] = []
    skipped_rules: List[Dict[str, Any]] = []
    failed_rules: List[Dict[str, Any]] = []
    applied_actions: List[Dict[str, str]] = []

    for rule in critical_rules:
        rule_id = str(_rule_attr(rule, "id", "") or "").strip() or "<missing_rule_id>"
        rule_levels = [
            normalize_difficulty_level(level)
            for level in (_rule_attr(rule, "levels", ()) or ())
            if str(level or "").strip()
        ]
        if rule_levels and current_level not in set(rule_levels):
            skipped_rules.append({"id": rule_id, "reason": f"level_not_applicable:{current_level}"})
            continue

        expr = str(_rule_attr(rule, "expr", "") or "").strip()
        eval_result = evaluate_critical_rule_expr(expr, checker_results)
        executed_rules.append(
            {
                "id": rule_id,
                "expr": expr,
                "passed": bool(eval_result.get("passed")),
                "reason": str(eval_result.get("reason", "") or ""),
            }
        )
        if eval_result.get("passed") is True:
            continue

        failed_rule = {
            "id": rule_id,
            "expr": expr,
            "reason": str(eval_result.get("reason", "") or ""),
            "on_fail": str(_rule_attr(rule, "on_fail", "") or "").strip(),
        }
        failed_rules.append(failed_rule)
        failure_code = f"critical_rule_failed:{rule_id}"

        action = str(_rule_attr(rule, "on_fail", "") or "").strip().lower()
        if action == "score_zero":
            current_completion = 0.0
            if failure_code not in modes:
                modes.append(failure_code)
            applied_actions.append({"rule_id": rule_id, "action": "score_zero"})
        elif action.startswith("cap:"):
            try:
                cap_value = max(0.0, min(1.0, float(action.split(":", 1)[1])))
            except (TypeError, ValueError):
                cap_value = None
            if cap_value is None:
                current_valid = False
                unknown_code = f"{failure_code}:invalid_cap_action:{action}"
                if unknown_code not in reasons:
                    reasons.append(unknown_code)
                if unknown_code not in modes:
                    modes.append(unknown_code)
                if not current_invalid_code:
                    current_invalid_stage = "evaluator"
                    current_invalid_code = failure_code
                applied_actions.append({"rule_id": rule_id, "action": "invalid"})
            else:
                current_completion = min(current_completion, cap_value)
                if failure_code not in modes:
                    modes.append(failure_code)
                applied_actions.append({"rule_id": rule_id, "action": action})
        elif action.startswith("penalty:"):
            try:
                penalty_value = max(0.0, float(action.split(":", 1)[1]))
            except (TypeError, ValueError):
                penalty_value = None
            if penalty_value is None:
                current_valid = False
                unknown_code = f"{failure_code}:invalid_penalty_action:{action}"
                if unknown_code not in reasons:
                    reasons.append(unknown_code)
                if unknown_code not in modes:
                    modes.append(unknown_code)
                if not current_invalid_code:
                    current_invalid_stage = "evaluator"
                    current_invalid_code = failure_code
                applied_actions.append({"rule_id": rule_id, "action": "invalid"})
            else:
                current_completion = max(0.0, current_completion - penalty_value)
                if failure_code not in modes:
                    modes.append(failure_code)
                applied_actions.append({"rule_id": rule_id, "action": action})
        elif action == "record":
            if failure_code not in modes:
                modes.append(failure_code)
            applied_actions.append({"rule_id": rule_id, "action": "record"})
        elif action == "invalid":
            if failure_code not in reasons:
                reasons.append(failure_code)
            if current_valid:
                current_valid = False
                current_invalid_stage = "evaluator"
                current_invalid_code = failure_code
            elif not current_invalid_code:
                current_invalid_stage = current_invalid_stage or "evaluator"
                current_invalid_code = failure_code
            if failure_code not in modes:
                modes.append(failure_code)
            applied_actions.append({"rule_id": rule_id, "action": "invalid"})
        else:
            current_valid = False
            unknown_code = f"{failure_code}:unknown_on_fail:{action or '<empty>'}"
            if unknown_code not in reasons:
                reasons.append(unknown_code)
            if unknown_code not in modes:
                modes.append(unknown_code)
            if not current_invalid_code:
                current_invalid_stage = "evaluator"
                current_invalid_code = failure_code
            applied_actions.append({"rule_id": rule_id, "action": "invalid"})

    return {
        "valid": current_valid,
        "invalid_stage": current_invalid_stage,
        "invalid_code": current_invalid_code,
        "invalid_reasons": reasons,
        "failure_modes": modes,
        "completion": current_completion,
        "critical_rules_result": {
            "executed_count": len(executed_rules),
            "executed_rules": executed_rules,
            "skipped_rules": skipped_rules,
            "failed_rules": failed_rules,
            "applied_actions": applied_actions,
        },
    }
