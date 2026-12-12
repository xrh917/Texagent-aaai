#!/usr/bin/env python3
"""Migrate legacy task_subtype IDs to the strict subtype registry.

This script rewrites only subtype identity fields. It does not fabricate case
contracts, reference diffs, build entries, allowed files, or checker evidence.
Unmapped rows are reported explicitly; disabled ids such as wild_repo_failure
fail instead of being mapped to a generic subtype.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = ROOT.parent
for _path in (PROJECT_ROOT, ROOT):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

try:
    from latex_bench.config.subtypes.loader import load_subtype_registry
except Exception:  # pragma: no cover - direct script invocation fallback
    from loader import load_subtype_registry  # type: ignore


FAMILY_ALIASES = {
    "compilation repair": "compilation_repair",
    "compilation-repair": "compilation_repair",
    "compilation_repair": "compilation_repair",
    "cr": "compilation_repair",
    "constrained editing": "constrained_editing",
    "constrained-editing": "constrained_editing",
    "constrained_editing": "constrained_editing",
    "ce": "constrained_editing",
    "content generation": "content_generation",
    "content-generation": "content_generation",
    "content_generation": "content_generation",
    "cg": "content_generation",
    "global consistency sync": "global_consistency_sync",
    "global consistency, compliance, and synchronization": "global_consistency_sync",
    "global_consistency,_compliance,_and_synchronization": "global_consistency_sync",
    "global_consistency_compliance_and_synchronization": "global_consistency_sync",
    "global-consistency-sync": "global_consistency_sync",
    "global_consistency_sync": "global_consistency_sync",
    "gcs": "global_consistency_sync",
    "project understanding": "project_understanding",
    "project-understanding": "project_understanding",
    "project_understanding": "project_understanding",
    "pu": "project_understanding",
    "typesetting formatting": "typesetting_formatting",
    "typesetting and formatting": "typesetting_formatting",
    "typesetting-formatting": "typesetting_formatting",
    "typesetting_formatting": "typesetting_formatting",
    "typesetting_and_formatting": "typesetting_formatting",
    "tf": "typesetting_formatting",
}

DISABLED_SUBTYPES = {"wild_repo_failure"}

LEGACY_SUBTYPE_MAP_BY_FAMILY: Dict[str, Dict[str, str]] = {
    "compilation_repair": {
        "asset_path_failure": "cr_reference_namespace_drift",
        "build_config_and_package_failure": "cr_pdf_anchor_counter_conflict",
        "command_and_macro_failure": "cr_macro_package_binding_failure",
        "counter_anchor_conflict": "cr_pdf_anchor_counter_conflict",
        "cr_legacy_missing_package": "cr_macro_package_binding_failure",
        "environment_mismatch": "cr_token_mode_corruption",
        "hidden_build_anomaly": "cr_pdf_anchor_counter_conflict",
        "input_and_asset_failure": "cr_reference_namespace_drift",
        "macro_package_binding_failure": "cr_macro_package_binding_failure",
        "missing_package": "cr_macro_package_binding_failure",
        "package_option_clash": "cr_macro_package_binding_failure",
        "pdf_anchor_conflict": "cr_pdf_anchor_counter_conflict",
        "pdf_anchor_counter_conflict": "cr_pdf_anchor_counter_conflict",
        "reference_namespace_drift": "cr_reference_namespace_drift",
        "structure_syntax_and_mode_failure": "cr_token_mode_corruption",
        "token_mode_corruption": "cr_token_mode_corruption",
        "undefined_control_sequence": "cr_macro_package_binding_failure",
    },
    "constrained_editing": {
        "bounded_insertion": "ce_bounded_insertion",
        "claim_replacement": "ce_local_claim_rewrite",
        "claim_rewrite": "ce_local_claim_rewrite",
        "local_claim_rewrite": "ce_local_claim_rewrite",
        "local_numeric_update": "ce_local_numeric_update",
        "method_insertion": "ce_bounded_insertion",
        "numeric_update": "ce_local_numeric_update",
        "paragraph_compression": "ce_paragraph_compression",
        "ref_cite_edit": "ce_local_ref_cite_edit",
        "reference_citation_edit": "ce_local_ref_cite_edit",
        "table_value_update": "ce_local_numeric_update",
        "text_insertion": "ce_bounded_insertion",
    },
    "content_generation": {
        "agentized_equation_generation": "cg_repo_grounded_artifact_insertion",
        "agentized_table_generation": "cg_repo_grounded_artifact_insertion",
        "algorithm_generation": "cg_repo_grounded_artifact_insertion",
        "artifact_generation": "cg_repo_grounded_artifact_insertion",
        "corrupted_generation": "cg_repo_grounded_artifact_insertion",
        "corruption_repair": "cg_repo_grounded_artifact_insertion",
        "corruption_repair_generation": "cg_repo_grounded_artifact_insertion",
        "demo_equation_generation": "cg_repo_grounded_artifact_insertion",
        "demo_file_backed_table_generation": "cg_repo_grounded_artifact_insertion",
        "demo_insert_generation": "cg_repo_grounded_artifact_insertion",
        "demo_reverse_table_generation": "cg_repo_grounded_artifact_insertion",
        "demo_table_generation": "cg_repo_grounded_artifact_insertion",
        "equation_generation": "cg_repo_grounded_artifact_insertion",
        "figure_generation": "cg_repo_grounded_artifact_insertion",
        "framework_comparison_summary_table_generation": "cg_repo_grounded_artifact_insertion",
        "generative_model_taxonomy_table_generation": "cg_repo_grounded_artifact_insertion",
        "insert_generation": "cg_repo_grounded_artifact_insertion",
        "repair_generation": "cg_repo_grounded_artifact_insertion",
        "reverse_reconstruction": "cg_repo_grounded_artifact_insertion",
        "reverse_table_generation": "cg_repo_grounded_artifact_insertion",
        "structured_reverse_reconstruction": "cg_repo_grounded_artifact_insertion",
        "table_generation": "cg_repo_grounded_artifact_insertion",
        "table_insertion": "cg_repo_grounded_artifact_insertion",
        "tabular_table_generation": "cg_repo_grounded_artifact_insertion",
    },
    "global_consistency_sync": {
        "broken_ref_repair": "gcs_reference_chain_sync",
        "claim_positioning_sync": "gcs_formal_statement_sync",
        "dangling_label_cleanup": "gcs_reference_chain_sync",
        "data_consistency": "gcs_numeric_claim_sync",
        "footnote_numbering_sync": "gcs_reference_chain_sync",
        "formal_scientific_consistency": "gcs_formal_statement_sync",
        "formal_statement_sync": "gcs_formal_statement_sync",
        "label_ref_sync": "gcs_reference_chain_sync",
        "macro_migration": "gcs_terminology_macro_sync",
        "macro_sync": "gcs_terminology_macro_sync",
        "numeric_evidence_synchronization": "gcs_numeric_claim_sync",
        "reference_chain_synchronization": "gcs_reference_chain_sync",
        "reference_chain_sync": "gcs_reference_chain_sync",
        "reference_consistency": "gcs_reference_chain_sync",
        "ref_label_sync": "gcs_reference_chain_sync",
        "scientific_consistency": "gcs_formal_statement_sync",
        "scientific_data_consistency": "gcs_numeric_claim_sync",
        "terminology_macro_migration": "gcs_terminology_macro_sync",
        "terminology_sync": "gcs_terminology_macro_sync",
        "undefined_macro_repair": "gcs_terminology_macro_sync",
    },
    "project_understanding": {
        "abstract_summarization": "pu_evidence_grounded_reasoning",
        "author_affiliation_extraction": "pu_evidence_grounded_reasoning",
        "author_extraction": "pu_evidence_grounded_reasoning",
        "bibliography_basic": "pu_reference_consistency_audit",
        "bibliography_usage_audit": "pu_reference_consistency_audit",
        "build_configuration_analysis": "pu_structure_build_inventory",
        "build_inventory": "pu_structure_build_inventory",
        "change_impact_planning": "pu_change_impact_planning",
        "change_impact_reasoning": "pu_change_impact_planning",
        "citation_usage_analysis": "pu_reference_consistency_audit",
        "comprehensive_project_report": "pu_evidence_grounded_reasoning",
        "contribution_limitation_extraction": "pu_evidence_grounded_reasoning",
        "cross_reference_map": "pu_reference_consistency_audit",
        "cross_reference_integrity_audit": "pu_reference_consistency_audit",
        "dependency_graph": "pu_structure_build_inventory",
        "environment_inventory": "pu_macro_env_inventory",
        "evidence_grounded_reasoning": "pu_evidence_grounded_reasoning",
        "factual_qa_from_content": "pu_evidence_grounded_reasoning",
        "figure_and_image_inventory": "pu_structure_build_inventory",
        "figure_inventory": "pu_structure_build_inventory",
        "full_project_qa": "pu_evidence_grounded_reasoning",
        "label_definition_extraction": "pu_reference_consistency_audit",
        "label_ref_analysis": "pu_reference_consistency_audit",
        "macro_env_inventory": "pu_macro_env_inventory",
        "macro_inventory": "pu_macro_env_inventory",
        "methodology_comprehension": "pu_evidence_grounded_reasoning",
        "package_inventory": "pu_macro_env_inventory",
        "project_structure": "pu_structure_build_inventory",
        "project_structure_survey": "pu_structure_build_inventory",
        "reference_consistency_audit": "pu_reference_consistency_audit",
        "research_question_qa": "pu_evidence_grounded_reasoning",
        "repo_structure": "pu_structure_build_inventory",
        "semantic_reasoning": "pu_evidence_grounded_reasoning",
        "structure_build_inventory": "pu_structure_build_inventory",
        "structure_inventory": "pu_structure_build_inventory",
        "targeted_change_proposal": "pu_change_impact_planning",
        "theorem_environment": "pu_macro_env_inventory",
        "theorem_environment_and_notation_convention_analysis": "pu_macro_env_inventory",
        "theorem_environment_extraction": "pu_macro_env_inventory",
    },
    "typesetting_formatting": {
        "appendix_pageflow_compaction": "tf_float_reflow_reordering",
        "appendix_table_restore": "tf_float_reflow_reordering",
        "camera_ready_migration": "tf_template_mode_migration",
        "column_mode_switch": "tf_column_mode_switch",
        "column_layout": "tf_column_mode_switch",
        "final_table_bibliography_collision": "tf_float_reflow_reordering",
        "float_layout": "tf_float_reflow_reordering",
        "float_layout_repair": "tf_float_reflow_reordering",
        "font_command_update": "tf_template_mode_migration",
        "float_reflow": "tf_float_reflow_reordering",
        "float_reflow_reordering": "tf_float_reflow_reordering",
        "global_float_order_recovery": "tf_float_reflow_reordering",
        "front_matter_cleanup": "tf_template_mode_migration",
        "layout_repair": "tf_float_reflow_reordering",
        "running_header_cleanup": "tf_template_mode_migration",
        "single_column_switch": "tf_column_mode_switch",
        "table_column_style": "tf_column_mode_switch",
        "template_migration": "tf_template_mode_migration",
        "template_mode_migration": "tf_template_mode_migration",
        "terminal_implementation_table_and_circuit_pageflow": "tf_float_reflow_reordering",
        "two_column_switch": "tf_column_mode_switch",
    },
}

# Compatibility for older tests/importers that inspected a flat map.
LEGACY_SUBTYPE_MAP: Dict[str, str] = {
    key: value for family_map in LEGACY_SUBTYPE_MAP_BY_FAMILY.values() for key, value in family_map.items()
}

CG_LEGACY_CASE_FAMILY_MAP: Dict[str, str] = {
    "cg_grounded_forward_generation": "grounded_whole_artifact_generation",
    "grounded_forward_generation": "grounded_whole_artifact_generation",
    "agentized_equation_generation": "grounded_whole_artifact_generation",
    "agentized_table_generation": "grounded_whole_artifact_generation",
    "algorithm_generation": "grounded_whole_artifact_generation",
    "artifact_generation": "grounded_whole_artifact_generation",
    "demo_equation_generation": "grounded_whole_artifact_generation",
    "demo_file_backed_table_generation": "grounded_whole_artifact_generation",
    "demo_insert_generation": "grounded_whole_artifact_generation",
    "demo_table_generation": "grounded_whole_artifact_generation",
    "equation_generation": "grounded_whole_artifact_generation",
    "figure_generation": "grounded_whole_artifact_generation",
    "framework_comparison_summary_table_generation": "grounded_whole_artifact_generation",
    "generative_model_taxonomy_table_generation": "grounded_whole_artifact_generation",
    "insert_generation": "grounded_whole_artifact_generation",
    "table_generation": "grounded_whole_artifact_generation",
    "table_insertion": "grounded_whole_artifact_generation",
    "tabular_table_generation": "grounded_whole_artifact_generation",
    "cg_structured_reverse_reconstruction": "structured_reverse_reconstruction",
    "structured_reverse_reconstruction": "structured_reverse_reconstruction",
    "reverse_reconstruction": "structured_reverse_reconstruction",
    "demo_reverse_table_generation": "structured_reverse_reconstruction",
    "reverse_table_generation": "structured_reverse_reconstruction",
    "cg_corruption_repair_generation": "corruption_repair",
    "corruption_repair_generation": "corruption_repair",
    "corruption_repair": "corruption_repair",
    "corrupted_generation": "corruption_repair",
    "repair_generation": "corruption_repair",
}


def _clean(value: Any) -> str:
    return str(value or "").strip()


def normalize_family(value: Any) -> str:
    text = _clean(value)
    if not text:
        return ""
    lowered = text.lower()
    spaced = lowered.replace("_", " ").replace("-", " ")
    underscored = lowered.replace(" ", "_").replace("-", "_")
    return FAMILY_ALIASES.get(lowered, FAMILY_ALIASES.get(spaced, FAMILY_ALIASES.get(underscored, underscored)))


def _read_payload(path: Path) -> Tuple[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        rows: List[Dict[str, Any]] = []
        for line_no, raw in enumerate(text.splitlines(), start=1):
            line = raw.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"invalid_jsonl_row:{path}:{line_no}:expected_object")
            rows.append(row)
        return "jsonl", rows
    payload = json.loads(text) if text.strip() else []
    return "json", payload


def _iter_cases(payload: Any) -> Iterable[Dict[str, Any]]:
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                yield item
        return
    if isinstance(payload, dict):
        cases = payload.get("cases")
        if isinstance(cases, list):
            for item in cases:
                if isinstance(item, dict):
                    yield item
        else:
            yield payload


def _case_id(case: Mapping[str, Any], index: int) -> str:
    return _clean(case.get("case_id")) or f"<index:{index}>"


def _family_for_case(case: Mapping[str, Any], fallback_family: str = "") -> str:
    explicit = normalize_family(case.get("task_family") or case.get("family") or fallback_family)
    if explicit:
        return explicit
    primary, _ = _raw_subtypes(case)
    if not primary or primary in DISABLED_SUBTYPES:
        return ""
    matches: List[str] = []
    for family, family_map in LEGACY_SUBTYPE_MAP_BY_FAMILY.items():
        if primary in family_map or primary.lower() in family_map:
            matches.append(family)
    canonical_by_family = _registry_by_family()
    for family, canonical in canonical_by_family.items():
        if primary in canonical:
            matches.append(family)
    matches = sorted(set(matches))
    return matches[0] if len(matches) == 1 else ""


def _registry_by_family() -> Dict[str, set[str]]:
    registry = load_subtype_registry()
    return {family: set(registry.by_family(family)) for family in registry.families}


def _map_subtype(
    *,
    family: str,
    subtype_id: str,
    canonical_by_family: Mapping[str, set[str]],
) -> Tuple[Optional[str], Optional[str]]:
    raw = _clean(subtype_id)
    if not raw:
        return None, "missing_subtype"
    if raw in DISABLED_SUBTYPES:
        return None, f"disabled_subtype:{raw}"
    canonical = canonical_by_family.get(family, set())
    if raw in canonical:
        return raw, None
    mapped = LEGACY_SUBTYPE_MAP_BY_FAMILY.get(family, {}).get(raw) or LEGACY_SUBTYPE_MAP_BY_FAMILY.get(family, {}).get(raw.lower())
    if not mapped and family == "content_generation" and raw.lower().endswith("_generation"):
        mapped = "cg_repo_grounded_artifact_insertion"
    if mapped and mapped in canonical:
        return mapped, None
    return None, f"unmapped_subtype:{raw}"


def _raw_subtypes(case: Mapping[str, Any]) -> Tuple[str, List[str]]:
    primary = _clean(case.get("primary_subtype")) or _clean(case.get("task_subtype"))
    values: List[str] = []
    if isinstance(case.get("task_subtypes"), list):
        values.extend(_clean(item) for item in case.get("task_subtypes") if _clean(item))
    if primary and primary not in values:
        values.insert(0, primary)
    task_subtype = _clean(case.get("task_subtype"))
    if task_subtype and task_subtype not in values:
        values.append(task_subtype)
    return primary, values


def migrate_case(
    case: Dict[str, Any],
    *,
    index: int = 1,
    fallback_family: str = "",
    canonical_by_family: Optional[Mapping[str, set[str]]] = None,
) -> Tuple[bool, Dict[str, Any]]:
    canonical_by_family = canonical_by_family or _registry_by_family()
    cid = _case_id(case, index)
    primary, all_subtypes = _raw_subtypes(case)
    if primary in DISABLED_SUBTYPES:
        return False, {
            "case_id": cid,
            "family": _family_for_case(case, fallback_family),
            "subtype_id": primary,
            "reason": f"disabled_subtype:{primary}",
        }
    family = _family_for_case(case, fallback_family)
    if not family or family not in canonical_by_family:
        return False, {"case_id": cid, "family": family, "reason": f"unknown_family:{family or '<empty>'}"}
    mapped_primary, error = _map_subtype(family=family, subtype_id=primary, canonical_by_family=canonical_by_family)
    if error:
        return False, {"case_id": cid, "family": family, "subtype_id": primary, "reason": error}
    mapped_subtypes: List[str] = []
    for raw in all_subtypes or [primary]:
        mapped, subtype_error = _map_subtype(family=family, subtype_id=raw, canonical_by_family=canonical_by_family)
        if subtype_error:
            return False, {"case_id": cid, "family": family, "subtype_id": raw, "reason": subtype_error}
        if mapped and mapped not in mapped_subtypes:
            mapped_subtypes.append(mapped)
    if mapped_primary and mapped_primary not in mapped_subtypes:
        mapped_subtypes.insert(0, mapped_primary)
    if mapped_primary and mapped_subtypes and mapped_subtypes[0] != mapped_primary:
        mapped_subtypes = [mapped_primary] + [item for item in mapped_subtypes if item != mapped_primary]

    original_primary = primary
    case["task_family"] = family
    case["task_subtype"] = mapped_primary
    case["primary_subtype"] = mapped_primary
    case["task_subtypes"] = mapped_subtypes
    inferred_case_family = ""
    if family == "content_generation" and not _clean(case.get("case_family")):
        for raw_subtype in [original_primary, *all_subtypes]:
            inferred_case_family = CG_LEGACY_CASE_FAMILY_MAP.get(raw_subtype) or CG_LEGACY_CASE_FAMILY_MAP.get(raw_subtype.lower())
            if inferred_case_family:
                case["case_family"] = inferred_case_family
                break
    return True, {
        "case_id": cid,
        "family": family,
        "from": original_primary,
        "to": mapped_primary,
        "changed": original_primary != mapped_primary,
        "original_primary_subtype": original_primary,
        "primary_subtype": mapped_primary,
        "task_subtypes": mapped_subtypes,
        "case_family": _clean(case.get("case_family")),
    }


def migrate_payload(payload: Any, *, fallback_family: str = "") -> Dict[str, Any]:
    canonical_by_family = _registry_by_family()
    mapped: List[Dict[str, Any]] = []
    failed: List[Dict[str, Any]] = []
    migrated_cases: List[Dict[str, Any]] = []
    changed = 0
    total = 0
    for index, case in enumerate(_iter_cases(payload), start=1):
        total += 1
        ok, event = migrate_case(
            case,
            index=index,
            fallback_family=fallback_family,
            canonical_by_family=canonical_by_family,
        )
        if ok:
            mapped.append(event)
            migrated_cases.append(case)
            if event.get("changed"):
                changed += 1
        else:
            legacy_reason = str(event.get("reason", ""))
            if legacy_reason.startswith("disabled_subtype:wild_repo_failure"):
                legacy_reason = "disabled_subtype:wild_repo_failure removed; no safe canonical subtype mapping exists"
            failed.append({**event, "reason": legacy_reason})
    return {
        "schema_version": "subtype_legacy_migration/v1",
        "total_input_cases": total,
        "mapped_count": len(mapped),
        "failed_count": len(failed),
        "changed_count": changed,
        "mapped": mapped,
        "failed": failed,
        "migrated_cases": migrated_cases,
        "payload": payload,
    }


def _write_payload(path: Path, fmt: str, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "jsonl":
        rows = list(_iter_cases(payload))
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        return
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _strict_report(result: Mapping[str, Any], *, input_path: Path, output_path: Path, report_path: Path) -> Dict[str, Any]:
    failures: List[Dict[str, Any]] = []
    for item in list(result.get("failed") or []):
        reason = str(item.get("reason", ""))
        if reason.startswith("disabled_subtype:wild_repo_failure"):
            reason = "disabled_subtype:wild_repo_failure"
        failures.append({**dict(item), "reason": reason})
    return {
        "schema_version": "subtype_legacy_migration/v1",
        "input": str(input_path),
        "output": str(output_path),
        "report": str(report_path),
        "total_input_cases": int(result.get("total_input_cases", 0) or 0),
        "mapped_cases": int(result.get("mapped_count", 0) or 0),
        "failed_cases": int(result.get("failed_count", 0) or 0),
        "changed_cases": int(result.get("changed_count", 0) or 0),
        "mapped": list(result.get("mapped") or []),
        "failures": failures,
    }


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path, help="Legacy files for compatibility mode.")
    parser.add_argument("--input", type=Path, help="Single legacy JSON/JSONL input for strict output mode.")
    parser.add_argument("--output", type=Path, help="Migrated JSON/JSONL output for strict mode.")
    parser.add_argument("--family", default="", help="Optional family hint for cases without task_family.")
    parser.add_argument("--write", action="store_true", help="Compatibility mode: rewrite input files only when every case maps successfully.")
    parser.add_argument("--report", type=Path, help="Write migration report JSON.")
    return parser.parse_args(argv)


def _run_strict_mode(args: argparse.Namespace) -> int:
    if not args.input or not args.output or not args.report:
        raise SystemExit("--input, --output, and --report are required together")
    fmt, payload = _read_payload(args.input)
    result = migrate_payload(payload, fallback_family=normalize_family(args.family))
    output_payload: Any
    if fmt == "json":
        output_payload = list(result.get("migrated_cases") or [])
    else:
        output_payload = list(result.get("migrated_cases") or [])
    _write_payload(args.output, fmt, output_payload)
    report = _strict_report(result, input_path=args.input, output_path=args.output, report_path=args.report)
    _write_json(args.report, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if int(report.get("failed_cases", 0) or 0) == 0 else 2


def _run_compat_mode(args: argparse.Namespace) -> int:
    if not args.paths:
        raise SystemExit("either --input/--output/--report or at least one path is required")
    reports: List[Dict[str, Any]] = []
    exit_code = 0
    for path in args.paths:
        fmt, payload = _read_payload(path)
        result = migrate_payload(payload, fallback_family=normalize_family(args.family))
        report = {
            "path": str(path),
            "mapped": result["mapped"],
            "failed": result["failed"],
            "mapped_count": result["mapped_count"],
            "failed_count": result["failed_count"],
            "changed_count": result["changed_count"],
        }
        reports.append(report)
        if result["failed_count"]:
            exit_code = 2
        elif args.write and result["changed_count"]:
            _write_payload(path, fmt, result["payload"])
    output = {"schema_version": "subtype_legacy_migration/v1", "reports": reports}
    if args.report:
        _write_json(args.report, output)
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return exit_code


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    if args.input or args.output:
        return _run_strict_mode(args)
    return _run_compat_mode(args)


if __name__ == "__main__":
    raise SystemExit(main())
