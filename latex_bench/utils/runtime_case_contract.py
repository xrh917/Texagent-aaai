from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
from typing import Any, Dict, List, Mapping, Optional, Tuple

try:
    from latex_bench.utils.cr_fault_contract import (
        PACKAGE_COMMENT_OUT_FORBIDDEN_REASON,
        cr_package_comment_out_fault_paths,
    )
except Exception:  # pragma: no cover - direct script fallback
    from utils.cr_fault_contract import (  # type: ignore
        PACKAGE_COMMENT_OUT_FORBIDDEN_REASON,
        cr_package_comment_out_fault_paths,
    )

RUNTIME_SCHEMA_VERSION = "runtime_case/v1"
AUTHORING_SCHEMA_VERSION = "authoring_meta/v1"

TASK_FAMILY_ALIASES = {
    "ce": "constrained_editing",
    "cg": "content_generation",
    "cr": "compilation_repair",
    "gcs": "global_consistency_sync",
    "pu": "project_understanding",
    "tf": "typesetting_formatting",
    "compilation_repair": "compilation_repair",
    "compilation repair": "compilation_repair",
    "constrained_editing": "constrained_editing",
    "constrained editing": "constrained_editing",
    "content_generation": "content_generation",
    "content generation": "content_generation",
    "global_consistency_sync": "global_consistency_sync",
    "global consistency, compliance, and synchronization": "global_consistency_sync",
    "global consistency sync": "global_consistency_sync",
    "project_understanding": "project_understanding",
    "project understanding": "project_understanding",
    "typesetting_formatting": "typesetting_formatting",
    "typesetting and formatting": "typesetting_formatting",
}

PATCH_OUTPUT_TYPES = {"patch", "workspace_edit"}
ANSWER_OUTPUT_TYPES = {"structured_answer", "json", "json_report", "answer"}

REQUIRED_RUNTIME_PATHS = (
    "schema_version",
    "case_id",
    "task_family",
    "task_subtype",
    "difficulty",
    "prompt.public_instruction",
    "repo_snapshot.root_dir",
    "repo_snapshot.main_tex",
    "repo_snapshot.build_entry",
    "scope.target_files",
    "scope.allowed_files",
    "scope.forbidden_files",
    "expected_output_format.type",
    "success_conditions",
)

FAMILY_PAYLOAD_REQUIRED_KEYS = {
    "compilation_repair": ("problem_statement", "observable_failure", "weak_signature"),
    "constrained_editing": ("edit_contract", "atomic_operations"),
    "content_generation": ("task_type", "payload", "constraints"),
    "global_consistency_sync": ("sync_contract", "impact_set"),
    "project_understanding": ("question_type", "required_to_answer", "validator_hint"),
    "typesetting_formatting": ("visible_symptom", "render_goal", "page_scope", "template_policy"),
}


@dataclass
class RuntimeCaseValidationError(Exception):
    case_id: str
    missing_path: str
    detail: str = ""

    def __str__(self) -> str:
        suffix = f" ({self.detail})" if self.detail else ""
        return f"runtime_case_validation_error case_id={self.case_id} missing_path={self.missing_path}{suffix}"


def normalize_task_family(value: Any) -> str:
    token = str(value or "").strip().lower()
    if token in TASK_FAMILY_ALIASES:
        return TASK_FAMILY_ALIASES[token]
    if token:
        return token.replace(" ", "_")
    return ""


def _is_template_migration_case(case: Mapping[str, Any]) -> bool:
    subtype = str(case.get("task_subtype", "") or "").strip().lower()
    if subtype in {"template_migration", "tf_template_mode_migration"}:
        return True
    metatask_type = str(case.get("metatask_type", "") or "").strip().lower()
    if metatask_type == "template_migration":
        return True
    family_payload = case.get("family_payload")
    if isinstance(family_payload, Mapping):
        template_policy = family_payload.get("template_policy")
        if isinstance(template_policy, Mapping):
            payload_metatask = str(template_policy.get("metatask_type", "") or "").strip().lower()
            if payload_metatask == "template_migration":
                return True
    return False


def _is_reference_diff_optional_case(case: Mapping[str, Any]) -> bool:
    subtype = str(case.get("task_subtype", "") or "").strip().lower()
    return _is_template_migration_case(case) or subtype in {
        "external_paperfit_typesetting",
        "tf_column_mode_switch",
        "tf_docx_to_latex_reconstruction",
    }


def _safe_case_id(case: Mapping[str, Any]) -> str:
    cid = str(case.get("case_id", "") or "").strip()
    return cid or "<missing_case_id>"


def get_nested(obj: Mapping[str, Any], path: str) -> Any:
    cur: Any = obj
    for part in path.split("."):
        if not isinstance(cur, Mapping):
            return None
        cur = cur.get(part)
    return cur


def _is_non_empty_scalar(value: Any) -> bool:
    return isinstance(value, (str, int, float, bool)) and str(value).strip() != ""


def _is_non_empty_list(value: Any) -> bool:
    return isinstance(value, list) and len(value) > 0


def _is_non_empty_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, Mapping):
        return len(value) > 0
    if isinstance(value, list):
        return len(value) > 0
    return True


def _is_valid_required_value(path: str, value: Any) -> bool:
    if path in {
        "scope.target_files",
        "scope.allowed_files",
        "success_conditions",
    }:
        return _is_non_empty_list(value)
    if path == "scope.forbidden_files":
        return isinstance(value, list)
    return _is_non_empty_scalar(value)


def collect_runtime_case_errors(
    case: Mapping[str, Any],
    *,
    expected_task_family: Optional[str] = None,
) -> List[Tuple[str, str]]:
    errors: List[Tuple[str, str]] = []
    case_id = _safe_case_id(case)

    for path in REQUIRED_RUNTIME_PATHS:
        value = get_nested(case, path)
        if not _is_valid_required_value(path, value):
            errors.append((path, "required_field_missing_or_empty"))

    schema_version = str(get_nested(case, "schema_version") or "").strip()
    if schema_version and schema_version != RUNTIME_SCHEMA_VERSION:
        errors.append(("schema_version", f"expected_{RUNTIME_SCHEMA_VERSION}_got_{schema_version}"))

    task_family = normalize_task_family(get_nested(case, "task_family"))
    if expected_task_family:
        expected_slug = normalize_task_family(expected_task_family)
        if expected_slug and task_family and task_family != expected_slug:
            errors.append(("task_family", f"expected_{expected_slug}_got_{task_family}"))

    output_type = str(get_nested(case, "expected_output_format.type") or "").strip().lower()
    if output_type in PATCH_OUTPUT_TYPES:
        reference_diff = str(case.get("reference_diff", "") or "").strip()
        if not reference_diff and not _is_reference_diff_optional_case(case):
            errors.append(("reference_diff", "required_for_patch_or_workspace_edit"))

    if output_type in ANSWER_OUTPUT_TYPES:
        gold_answer = get_nested(case, "reference_answer.gold_answer")
        answer_schema = get_nested(case, "reference_answer.answer_schema")
        has_gold_answer = _is_non_empty_value(gold_answer)
        has_answer_schema = isinstance(answer_schema, Mapping) and len(answer_schema) > 0
        if not has_gold_answer and not has_answer_schema:
            errors.append(("reference_answer", "gold_answer_or_answer_schema_required_for_answer_task"))

    gcs_structured_sync_subtypes = {
        "gcs_numeric_claim_sync",
        "gcs_formal_statement_sync",
        "gcs_terminology_macro_sync",
        "gcs_cross_file_object_sync",
    }

    family_payload = case.get("family_payload")
    if not isinstance(family_payload, Mapping):
        errors.append(("family_payload", "required_object"))
    else:
        required_payload_keys = FAMILY_PAYLOAD_REQUIRED_KEYS.get(task_family, ())
        for key in required_payload_keys:
            value = family_payload.get(key)
            if isinstance(value, list):
                ok = len(value) > 0
            elif isinstance(value, Mapping):
                ok = len(value) > 0
            else:
                ok = _is_non_empty_scalar(value)
            if not ok:
                errors.append((f"family_payload.{key}", "required_by_task_family"))
        if task_family == "compilation_repair":
            for path in cr_package_comment_out_fault_paths(family_payload, base_path="family_payload"):
                errors.append((path, PACKAGE_COMMENT_OUT_FORBIDDEN_REASON))
        if task_family == "global_consistency_sync":
            subtype = str(case.get("task_subtype", "") or "").strip()
            if subtype in gcs_structured_sync_subtypes:
                sync_contract = family_payload.get("sync_contract") if isinstance(family_payload, Mapping) else None
                contract_targets = (
                    sync_contract.get("data_sync_targets")
                    if isinstance(sync_contract, Mapping)
                    else None
                )
                top_level_targets = case.get("data_sync_targets")
                if not _is_non_empty_list(contract_targets) and not _is_non_empty_list(top_level_targets):
                    errors.append(("family_payload.sync_contract.data_sync_targets", "required_by_gcs_sync_subtype"))

    _ = case_id
    return errors


def assert_runtime_case_v1(
    case: Mapping[str, Any],
    *,
    expected_task_family: Optional[str] = None,
) -> None:
    case_id = _safe_case_id(case)
    errors = collect_runtime_case_errors(case, expected_task_family=expected_task_family)
    if errors:
        missing_path, detail = errors[0]
        raise RuntimeCaseValidationError(case_id=case_id, missing_path=missing_path, detail=detail)


def runtime_public_instruction(case: Mapping[str, Any]) -> str:
    case_id = _safe_case_id(case)
    value = get_nested(case, "prompt.public_instruction")
    text = str(value or "").strip()
    if not text:
        raise RuntimeCaseValidationError(case_id=case_id, missing_path="prompt.public_instruction", detail="empty")
    return text


def runtime_expected_output_type(case: Mapping[str, Any]) -> str:
    case_id = _safe_case_id(case)
    value = str(get_nested(case, "expected_output_format.type") or "").strip().lower()
    if not value:
        raise RuntimeCaseValidationError(case_id=case_id, missing_path="expected_output_format.type", detail="empty")
    return value


def runtime_repo_snapshot(case: Mapping[str, Any]) -> Dict[str, Any]:
    case_id = _safe_case_id(case)
    snap = case.get("repo_snapshot")
    if not isinstance(snap, Mapping):
        raise RuntimeCaseValidationError(case_id=case_id, missing_path="repo_snapshot", detail="required_object")
    out = {
        "root_dir": str(snap.get("root_dir", "") or "").strip(),
        "main_tex": str(snap.get("main_tex", "") or "").strip(),
        "build_entry": str(snap.get("build_entry", "") or "").strip(),
    }
    for key, value in out.items():
        if not value:
            raise RuntimeCaseValidationError(case_id=case_id, missing_path=f"repo_snapshot.{key}", detail="empty")
    return out


def runtime_scope(case: Mapping[str, Any]) -> Dict[str, List[str]]:
    case_id = _safe_case_id(case)
    scope = case.get("scope")
    if not isinstance(scope, Mapping):
        raise RuntimeCaseValidationError(case_id=case_id, missing_path="scope", detail="required_object")

    def _as_list(name: str) -> List[str]:
        raw = scope.get(name)
        if not isinstance(raw, list):
            raise RuntimeCaseValidationError(case_id=case_id, missing_path=f"scope.{name}", detail="required_list")
        out = [str(x).strip() for x in raw if str(x).strip()]
        if name != "forbidden_files" and not out:
            raise RuntimeCaseValidationError(case_id=case_id, missing_path=f"scope.{name}", detail="empty_list")
        return out

    return {
        "target_files": _as_list("target_files"),
        "allowed_files": _as_list("allowed_files"),
        "forbidden_files": _as_list("forbidden_files"),
    }


def runtime_reference_diff(case: Mapping[str, Any]) -> str:
    case_id = _safe_case_id(case)
    text = str(case.get("reference_diff", "") or "").strip()
    if not text and not _is_reference_diff_optional_case(case):
        raise RuntimeCaseValidationError(case_id=case_id, missing_path="reference_diff", detail="required_for_patch_or_workspace_edit")
    return text


def runtime_task_family(case: Mapping[str, Any]) -> str:
    value = normalize_task_family(case.get("task_family"))
    if not value:
        raise RuntimeCaseValidationError(case_id=_safe_case_id(case), missing_path="task_family", detail="empty")
    return value


def runtime_case_summary(case: Mapping[str, Any]) -> Dict[str, Any]:
    assert_runtime_case_v1(case)
    return {
        "case_id": _safe_case_id(case),
        "task_family": runtime_task_family(case),
        "task_subtype": str(case.get("task_subtype", "") or "").strip(),
        "difficulty": str(case.get("difficulty", "") or "").strip(),
        "output_type": runtime_expected_output_type(case),
    }


def build_missing_path_errors(case: Mapping[str, Any], expected_task_family: Optional[str] = None) -> List[Dict[str, str]]:
    case_id = _safe_case_id(case)
    out: List[Dict[str, str]] = []
    for path, detail in collect_runtime_case_errors(case, expected_task_family=expected_task_family):
        out.append(
            {
                "case_id": case_id,
                "missing_path": path,
                "detail": detail,
            }
        )
    return out


def inflate_runtime_case_for_evaluator(case: Mapping[str, Any]) -> Dict[str, Any]:
    """Build evaluator-friendly aliases from a strict runtime_case/v1 row.

    Evaluators can consume these aliases while still requiring runtime_case/v1
    at input boundaries.
    """
    assert_runtime_case_v1(case)
    out: Dict[str, Any] = deepcopy(dict(case))
    family = runtime_task_family(case)

    public_instruction = runtime_public_instruction(case)
    out["instruction"] = public_instruction
    out["public_instruction"] = public_instruction

    repo_snapshot = runtime_repo_snapshot(case)
    out["repo_snapshot"] = dict(repo_snapshot)

    scope = runtime_scope(case)
    out["target_files"] = list(scope["target_files"])
    out["allowed_files"] = list(scope["allowed_files"])
    out["forbidden_files"] = list(scope["forbidden_files"])
    out.setdefault("forbidden_paths", list(scope["forbidden_files"]))
    out.setdefault(
        "allowed_edit_scope",
        {
            "target_files": list(scope["target_files"]),
            "allowed_files": list(scope["allowed_files"]),
            "forbidden_files": list(scope["forbidden_files"]),
        },
    )

    output_type = runtime_expected_output_type(case)
    if output_type in PATCH_OUTPUT_TYPES:
        out["reference_diff"] = runtime_reference_diff(case)

    payload = case.get("family_payload")
    family_payload = dict(payload) if isinstance(payload, Mapping) else {}

    def _copy_optional_contract_field(name: str) -> None:
        value = case.get(name)
        if value is None and name in family_payload:
            value = family_payload.get(name)
        if value is not None and name not in out:
            out[name] = deepcopy(value)

    for _contract_field in (
        "required_actions",
        "protected_objects",
        "allowed_semantic_changes",
    ):
        _copy_optional_contract_field(_contract_field)

    if family == "content_generation":
        task_type = str(family_payload.get("task_type", "G2") or "G2").strip() or "G2"
        payload_obj = dict(family_payload.get("payload", {})) if isinstance(family_payload.get("payload"), Mapping) else {}
        constraints = dict(family_payload.get("constraints", {})) if isinstance(family_payload.get("constraints"), Mapping) else {}
        merged_payload = dict(payload_obj)
        if "constraints" not in merged_payload:
            merged_payload["constraints"] = constraints
        out["input"] = {
            "task_type": task_type,
            "repo_snapshot": dict(repo_snapshot),
            "payload": merged_payload,
        }

    elif family == "constrained_editing":
        out["atomic_operations"] = list(family_payload.get("atomic_operations", [])) if isinstance(family_payload.get("atomic_operations"), list) else []
        edit_contract = family_payload.get("edit_contract")
        if isinstance(edit_contract, Mapping):
            out["ce_contract"] = dict(edit_contract)

    elif family == "compilation_repair":
        for key in (
            "problem_statement",
            "observable_failure",
            "weak_signature",
            "injected_fault_spec",
            "injected_fault_specs",
            "original_failure_signature",
            "fault_family",
            "permitted_repair_surface",
            "provenance_type",
            "requires_policy_clean_log",
            "delayed_root_cause_contract",
            "root_cause_contract",
            "final_state_contract",
        ):
            if key in family_payload and key not in out:
                out[key] = family_payload.get(key)
        if "permitted_repair_surface" in out and "allowed_edit_scope" in out:
            allowed_scope = dict(out["allowed_edit_scope"]) if isinstance(out["allowed_edit_scope"], Mapping) else {}
            permitted_surface = out.get("permitted_repair_surface")
            if isinstance(permitted_surface, list):
                allowed_scope["allowed_files"] = [str(x).strip() for x in permitted_surface if str(x).strip()]
                out["allowed_edit_scope"] = allowed_scope

    elif family == "global_consistency_sync":
        sync_contract = family_payload.get("sync_contract")
        if isinstance(sync_contract, Mapping):
            for key in (
                "consistency_dimension",
                "contract_mode",
                "target_match_mode",
                "data_sync_targets",
                "data_preserve_targets",
            ):
                if key in sync_contract and key not in out:
                    out[key] = deepcopy(sync_contract.get(key))
            if "required_actions" not in out:
                targets = sync_contract.get("data_sync_targets")
                if isinstance(targets, list):
                    out["required_actions"] = deepcopy(targets)
            if "protected_objects" not in out:
                preserve_targets = sync_contract.get("data_preserve_targets")
                if isinstance(preserve_targets, list):
                    out["protected_objects"] = deepcopy(preserve_targets)
        impact_set = family_payload.get("impact_set")
        if isinstance(impact_set, list):
            out["impact_set"] = list(impact_set)

    elif family == "project_understanding":
        question_type = family_payload.get("question_type")
        required_to_answer = family_payload.get("required_to_answer")
        if isinstance(question_type, str) and question_type.strip():
            out["question_type"] = question_type.strip()
        if isinstance(required_to_answer, list):
            out["required_to_answer"] = [str(x).strip() for x in required_to_answer if str(x).strip()]
        validator_hint = family_payload.get("validator_hint")
        if isinstance(validator_hint, list):
            out["validator_hint"] = [str(x).strip() for x in validator_hint if str(x).strip()]

        reference_answer = out.get("reference_answer")
        if isinstance(reference_answer, Mapping):
            gold_answer = reference_answer.get("gold_answer")
            answer_schema = reference_answer.get("answer_schema")
            if isinstance(gold_answer, Mapping):
                out["gold_answer"] = dict(gold_answer)
            if isinstance(answer_schema, Mapping):
                eof = out.get("expected_output_format")
                if not isinstance(eof, dict):
                    eof = {"type": output_type}
                eof["schema"] = dict(answer_schema)
                out["expected_output_format"] = eof

    elif family == "typesetting_formatting":
        visible_symptom = family_payload.get("visible_symptom")
        render_goal = family_payload.get("render_goal")
        if isinstance(visible_symptom, str) and visible_symptom.strip():
            out["visible_symptom"] = visible_symptom.strip()
        if isinstance(render_goal, str) and render_goal.strip():
            out["render_goal"] = render_goal.strip()

        page_scope = family_payload.get("page_scope")
        if isinstance(page_scope, Mapping):
            pages = page_scope.get("primary_target_pages")
            if isinstance(pages, list):
                out["primary_target_pages"] = list(pages)
            if "neighbor_page_window" in page_scope:
                out["neighbor_page_window"] = int(page_scope.get("neighbor_page_window", 0) or 0)

        template_policy = family_payload.get("template_policy")
        if isinstance(template_policy, Mapping):
            policy = template_policy.get("template_edit_policy")
            metatask_type = template_policy.get("metatask_type")
            if isinstance(policy, str) and policy.strip():
                out["template_edit_policy"] = policy.strip()
            if isinstance(metatask_type, str) and metatask_type.strip():
                out["metatask_type"] = metatask_type.strip()

        template_assets = family_payload.get("template_assets")
        if isinstance(template_assets, list):
            out["template_assets"] = [str(x).strip() for x in template_assets if str(x).strip()]

        template_migration_contract = family_payload.get("template_migration_contract")
        if isinstance(template_migration_contract, Mapping):
            out["template_migration_contract"] = dict(template_migration_contract)
            if "required_actions" not in out:
                out["required_actions"] = deepcopy(
                    template_migration_contract.get("requirements")
                    or template_migration_contract.get("required_actions")
                    or []
                )
            if "protected_objects" not in out:
                out["protected_objects"] = deepcopy(
                    template_migration_contract.get("protected_objects")
                    or template_migration_contract.get("must_preserve")
                    or []
                )
        column_mode_contract = family_payload.get("column_mode_contract")
        if isinstance(column_mode_contract, Mapping):
            out["column_mode_contract"] = dict(column_mode_contract)

    out.setdefault("required_actions", [])
    out.setdefault("protected_objects", [])
    out.setdefault("allowed_semantic_changes", [])

    return out


def load_runtime_cases_from_jsonl(path: Any, *, expected_task_family: Optional[str] = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    from pathlib import Path
    import json

    p = Path(path)
    with p.open("r", encoding="utf-8", errors="replace") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            payload = json.loads(line)
            if not isinstance(payload, Mapping):
                raise ValueError(f"runtime_case_jsonl_invalid_line path={p} line={line_no}")
            row = dict(payload)
            assert_runtime_case_v1(row, expected_task_family=expected_task_family)
            rows.append(row)
    return rows
