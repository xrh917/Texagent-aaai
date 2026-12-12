#!/usr/bin/env python3
"""Run one authoritative, cached CG closure check with a two-source budget."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


STATE_SCHEMA = "cg-validation-state/v2"
RESULT_SCHEMA = "cg-checked-closure/v2"


def _hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stable_hash(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _run_json(command: list[str]) -> tuple[int, dict[str, Any], str]:
    process = subprocess.run(command, capture_output=True, text=True, check=False)
    text = process.stdout.strip()
    payload: dict[str, Any] = {}
    try:
        candidate = json.loads(text)
        if isinstance(candidate, dict):
            payload = candidate
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        for offset, character in enumerate(text):
            if character != "{":
                continue
            try:
                candidate, _ = decoder.raw_decode(text[offset:])
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict):
                payload = candidate
                break
    return process.returncode, payload, process.stderr.strip()


def _state_path(root: Path, requested: str | None) -> Path:
    if requested:
        path = Path(requested).expanduser()
        return path.resolve() if path.is_absolute() else (root / path).resolve()
    external_root = str(os.environ.get("CG_VALIDATION_LEDGER_ROOT") or "").strip()
    if external_root:
        path = Path(external_root).expanduser()
        if not path.is_absolute():
            raise SystemExit("CG_VALIDATION_LEDGER_ROOT must be absolute")
        return path.resolve() / ".cg_toolchain_state.json"
    return root / ".cg_toolchain_state.json"


def _load_state(path: Path) -> dict[str, Any]:
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                loaded.setdefault("runs", [])
                return loaded
        except json.JSONDecodeError:
            pass
    return {"schema_version": STATE_SCHEMA, "runs": []}


def _write_state(path: Path, state: dict[str, Any]) -> None:
    state["schema_version"] = STATE_SCHEMA
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _compact_build(payload: dict[str, Any]) -> dict[str, Any]:
    build = payload.get("build") if isinstance(payload.get("build"), dict) else {}
    return {
        "executed": bool(build.get("executed")),
        "returncode": build.get("returncode"),
        "command": build.get("command"),
        "fresh_compile": bool(payload.get("fresh_compile")),
    }


def _compact_render(payload: dict[str, Any]) -> dict[str, Any]:
    render = payload.get("render") if isinstance(payload.get("render"), dict) else {}
    return {
        "available": bool(render.get("available")),
        "requested_pages": render.get("requested_pages", []),
        "rendered_pages": render.get("rendered_pages", []),
        "target_pages": payload.get("target_pages", {}),
        "pdf_layout_guard": payload.get("pdf_layout_guard", {}),
    }


def _successful_next_action(visual: dict[str, Any]) -> str:
    return "inspect_rendered_pages" if visual.get("rendered_pages") else "close_immediately"


def _repair_recipe(blockers: list[str], payload: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    payload = payload or {}
    recipes: list[dict[str, Any]] = []

    def add(recipe: dict[str, Any]) -> None:
        recipe.update(
            {
                "repair_target": "current_source",
                "rerun_cg_apply": False,
                "manual_build_allowed": False,
                "read_helper_source": False,
            }
        )
        recipes.append(recipe)

    for blocker in sorted(set(blockers)):
        if blocker == "no_source_change":
            add(
                {
                    "blocker": blocker,
                    "action": "restore_the_requested_source_edit",
                    "validate_again": True,
                }
            )
        elif blocker == "new_severe_overfull_in_changed_lines":
            owned = payload.get("severe_overfull_in_changed_lines")
            add(
                {
                    "blocker": blocker,
                    "action": "apply_the_plan_localization_source_setup_or_shorten_only_the_reported_changed_lines",
                    "owned_lines": owned if isinstance(owned, list) else [],
                    "threshold_override_allowed": False,
                    "font_or_engine_search_allowed": False,
                    "validate_again": True,
                }
            )
        elif blocker == "build_failed":
            build = payload.get("build") if isinstance(payload.get("build"), dict) else {}
            add(
                {
                    "blocker": blocker,
                    "action": "repair_the_first_fatal_in_the_bounded_build_tail",
                    "stderr_tail": str(build.get("stderr_tail") or "")[-1200:],
                    "stdout_tail": str(build.get("stdout_tail") or "")[-1200:],
                    "validate_again": True,
                }
            )
        elif blocker.startswith("scope_drift:"):
            add(
                {
                    "blocker": blocker,
                    "action": "remove_only_the_reported_out_of_scope_paths",
                    "validate_again": True,
                }
            )
        elif blocker.startswith("formula_provenance_missing:"):
            add(
                {
                    "blocker": blocker,
                    "action": "add_one_nearby_cg_evidence_comment_and_derived_or_reconstruction_wording_to_the_reported_formula_block",
                    "validate_again": True,
                }
            )
        elif blocker.startswith("formula_evidence_pointer_missing:"):
            add(
                {
                    "blocker": blocker,
                    "action": "add_one_exact_local_equation_section_or_visual_evidence_pointer_to_the_reported_formula_block",
                    "validate_again": True,
                }
            )
        elif blocker.startswith("table_row_evidence_missing:"):
            add(
                {
                    "blocker": blocker,
                    "action": "add_one_exact_cg_evidence_comment_to_the_reported_scientific_table_row_or_remove_the_unsupported_row",
                    "validate_again": True,
                }
            )
        elif blocker in {
            "two_column_four_column_table_requires_table_star",
            "single_column_table_estimated_width_exceeds_column",
            "single_column_prose_table_requires_wide_carrier",
            "single_column_table_declared_width_exceeds_linewidth",
            "wide_prose_table_requires_wrapping_columns",
        }:
            action = (
                "replace_all_natural_columns_in_the_current_table_star_with_the_returned_wrapping_column_spec"
                if blocker == "wide_prose_table_requires_wrapping_columns"
                else "replace_the_single_column_table_carrier_with_table_star_or_a_compact_definition_list_without_scaling"
            )
            add(
                {
                    "blocker": blocker,
                    "action": action,
                    "allowed_carriers": ["table*", "definition_list"],
                    "wrapping_column_spec": r"p{0.12\textwidth}p{0.13\textwidth}p{0.24\textwidth}p{0.27\textwidth}",
                    "validate_again": True,
                }
            )
        elif blocker == "added_references_unresolved":
            add(
                {
                    "blocker": blocker,
                    "action": "repair_only_the_reported_added_label_or_reference_then_use_the_same_closure_command",
                    "unresolved": payload.get("unresolved_added_references", []),
                    "validate_again": True,
                }
            )
        elif blocker in {"visual_target_pages_unresolved", "visual_render_unavailable"}:
            add(
                {
                    "blocker": blocker,
                    "action": "add_one_label_inside_the_requested_artifact_or_use_the_plan_target_page_then_validate_once",
                    "validate_again": True,
                }
            )
        elif blocker == "pdf_cross_column_text_overlap":
            add(
                {
                    "blocker": blocker,
                    "action": "change_only_the_overlapping_artifact_to_table_star_figure_star_or_a_shorter_native_carrier_without_scaling",
                    "overlaps": payload.get("pdf_layout_guard", {}).get("overlaps", []),
                    "validate_again": True,
                }
            )
    return recipes


def _repair_decision(
    blockers: list[str],
    payload: dict[str, Any],
    *,
    budget_allows: bool,
) -> tuple[bool, list[dict[str, Any]]]:
    recipes = _repair_recipe(blockers, payload)
    covered = {str(item.get("blocker")) for item in recipes}
    repairable = bool(blockers) and all(blocker in covered for blocker in blockers)
    return budget_allows and repairable, recipes


def _base_result(
    *,
    status: str,
    stage: str,
    source_hash: str,
    config_hash: str,
    lane: str,
    root: Path,
    state_file: Path,
    blockers: list[str],
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": RESULT_SCHEMA,
        "status": status,
        "stage": stage,
        "execution_lane": lane,
        "source_hash": source_hash,
        "config_hash": config_hash,
        "blockers": sorted(set(blockers)),
        "warnings": sorted(set(warnings or [])),
        "closure_allowed": False,
        "repair_allowed": False,
        "next_action": "stop_unresolved",
        "ledger_path": str(state_file),
        "ledger_external": state_file.parent != root,
        "authoritative": True,
        "cache": {"hit": False},
        "budgets": {"max_distinct_source_validations": 2},
        "repair_recipe": _repair_recipe(blockers),
    }


def _record_result(
    state_file: Path,
    state: dict[str, Any],
    result: dict[str, Any],
) -> None:
    runs = state.get("runs") if isinstance(state.get("runs"), list) else []
    runs.append(
        {
            "source_hash": result["source_hash"],
            "config_hash": result["config_hash"],
            "status": result["status"],
            "closure_allowed": result["closure_allowed"],
            "result": result,
        }
    )
    state["runs"] = runs
    _write_state(state_file, state)


def _emit(result: dict[str, Any]) -> int:
    print(json.dumps(result, ensure_ascii=True, indent=2, sort_keys=True))
    return 0 if result.get("closure_allowed") else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--source", required=True, help="Source path relative to --root")
    parser.add_argument("--lane", choices=("fast", "deep"), default="fast")
    parser.add_argument("--build-command")
    parser.add_argument("--pdf")
    parser.add_argument("--log")
    parser.add_argument("--initial-log")
    parser.add_argument("--visual-required", action="store_true")
    parser.add_argument("--pages", nargs="+", default=[])
    parser.add_argument("--render-dir")
    parser.add_argument("--allow-no-build", action="store_true")
    parser.add_argument("--overfull-threshold", type=float, default=10.0)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--state-file")
    parser.add_argument("--cleanup", action="store_true")
    parser.add_argument("--plain-artifact", action="store_true", help="Direct LaTeX input does not require manifest provenance annotations")
    args = parser.parse_args()

    root = args.root.resolve()
    source = (root / args.source).resolve()
    if root != source and root not in source.parents:
        raise SystemExit("source escapes --root")
    if not source.is_file():
        raise SystemExit(f"source not found: {source}")

    page_parts = [
        part
        for value in args.pages
        for part in re.split(r"[\s,]+", str(value).strip())
        if part
    ]
    visual_required = bool(args.visual_required or args.lane == "deep")
    state_file = _state_path(root, args.state_file)
    source_hash = _hash_file(source)
    config = {
        "lane": args.lane,
        "plain_artifact": args.plain_artifact,
        "build_command": args.build_command or "",
        "pdf": args.pdf or "",
        "log": args.log or "",
        "initial_log": args.initial_log or "",
        "visual_required": visual_required,
        "pages": page_parts,
        "allow_no_build": bool(args.allow_no_build),
        "overfull_threshold": args.overfull_threshold,
    }
    config_hash = _stable_hash(config)
    state = _load_state(state_file)
    runs = state.get("runs") if isinstance(state.get("runs"), list) else []

    for run in reversed(runs):
        if run.get("source_hash") != source_hash:
            continue
        cached = run.get("result")
        if isinstance(cached, dict):
            result = dict(cached)
            result["cache"] = {
                "hit": True,
                "do_not_repeat": True,
                "requested_config_matches": run.get("config_hash") == config_hash,
            }
            if run.get("config_hash") != config_hash:
                result.setdefault("warnings", []).append(
                    "validation_configuration_change_ignored_for_unchanged_source"
                )
            result["next_action"] = (
                _successful_next_action(result.get("visual") or {})
                if result.get("closure_allowed")
                else "repair_source_once"
                if result.get("repair_allowed")
                else "stop_unresolved"
            )
            return _emit(result)

    distinct_hashes = {str(run.get("source_hash")) for run in runs if run.get("source_hash")}
    repair_after_this = len(distinct_hashes | {source_hash}) < 2
    if source_hash not in distinct_hashes and len(distinct_hashes) >= 2:
        result = _base_result(
            status="fail",
            stage="budget",
            source_hash=source_hash,
            config_hash=config_hash,
            lane=args.lane,
            root=root,
            state_file=state_file,
            blockers=["validation_budget_exhausted"],
        )
        result["budget_exhausted"] = True
        return _emit(result)

    if args.lane == "fast" and visual_required:
        result = _base_result(
            status="fail",
            stage="lane_contract",
            source_hash=source_hash,
            config_hash=config_hash,
            lane=args.lane,
            root=root,
            state_file=state_file,
            blockers=["fast_lane_cannot_require_visual_validation"],
        )
        _record_result(state_file, state, result)
        return _emit(result)

    script_dir = Path(__file__).resolve().parent
    lint_rc, lint_result, lint_stderr = _run_json(
        [sys.executable, str(script_dir / "cg_contract_lint.py"), "--root", str(root), "--source", args.source]
    )
    if args.plain_artifact and lint_result:
        lint_result["blockers"] = [b for b in lint_result.get("blockers", []) if not b.startswith("table_row_evidence_missing:")]
        lint_result["status"] = "fail" if lint_result["blockers"] else "pass"
        lint_rc = 1 if lint_result["blockers"] else 0
    if lint_rc != 0 or lint_result.get("status") == "fail":
        result = _base_result(
            status="fail",
            stage="contract_lint",
            source_hash=source_hash,
            config_hash=config_hash,
            lane=args.lane,
            root=root,
            state_file=state_file,
            blockers=list(lint_result.get("blockers") or ["contract_lint_failed"]),
            warnings=list(lint_result.get("warnings") or []),
        )
        repair_allowed, recipes = _repair_decision(
            result["blockers"], lint_result, budget_allows=repair_after_this
        )
        result["repair_allowed"] = repair_allowed
        result["next_action"] = "repair_source_once" if result["repair_allowed"] else "stop_unresolved"
        result["repair_recipe"] = recipes
        result["diagnostic_excerpt"] = lint_stderr[-500:]
        _record_result(state_file, state, result)
        return _emit(result)

    if args.plain_artifact:
        formula_rc, formula_result, formula_stderr = 0, {"status": "not_applicable", "reason": "plain_artifact_has_no_provenance_fields"}, ""
    else:
        formula_rc, formula_result, formula_stderr = _run_json(
            [sys.executable, str(script_dir / "cg_formula_guard.py"), "--root", str(root), "--source", args.source]
        )
    if formula_rc != 0 or formula_result.get("status") == "fail":
        result = _base_result(
            status="fail",
            stage="formula_guard",
            source_hash=source_hash,
            config_hash=config_hash,
            lane=args.lane,
            root=root,
            state_file=state_file,
            blockers=list(formula_result.get("blockers") or ["formula_guard_failed"]),
            warnings=list(formula_result.get("warnings") or []),
        )
        repair_allowed, recipes = _repair_decision(
            result["blockers"], formula_result, budget_allows=repair_after_this
        )
        result["repair_allowed"] = repair_allowed
        result["next_action"] = "repair_source_once" if result["repair_allowed"] else "stop_unresolved"
        result["repair_recipe"] = recipes
        result["diagnostic_excerpt"] = formula_stderr[-500:]
        _record_result(state_file, state, result)
        return _emit(result)

    ledger_dir = state_file.parent
    ledger_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = ledger_dir / f"cg-closure-{source_hash[:12]}.json"
    render_dir = (
        Path(args.render_dir).expanduser().resolve()
        if args.render_dir
        else ledger_dir / f"render-{source_hash[:12]}"
    )
    validator_command = [
        sys.executable,
        str(script_dir / "validate_cg_edit.py"),
        "--root",
        str(root),
        "--source",
        args.source,
        "--receipt",
        str(receipt_path),
        "--render-dir",
        str(render_dir),
        "--timeout",
        str(args.timeout),
        "--overfull-threshold",
        str(args.overfull_threshold),
        "--cleanup-generated",
    ]
    for flag, value in (
        ("--build-command", args.build_command),
        ("--pdf", args.pdf),
        ("--log", args.log),
        ("--initial-log", args.initial_log),
    ):
        if value:
            validator_command.extend([flag, value])
    if args.plain_artifact or visual_required:
        validator_command.append("--auto-target-pages")
    if visual_required:
        validator_command.extend(["--visual-required", "--strict-visual"])
    if args.allow_no_build:
        validator_command.append("--allow-no-build")
    if page_parts:
        validator_command.extend(["--pages", ",".join(page_parts)])

    validator_rc, validator_result, validator_stderr = _run_json(validator_command)
    status = "fail" if validator_rc != 0 else str(validator_result.get("status") or "fail")
    closure_allowed = validator_rc == 0 and status in {"pass", "warn"}
    blockers = list(validator_result.get("blockers") or [])
    warnings = list(validator_result.get("warnings") or [])
    result = _base_result(
        status=status,
        stage="build_render",
        source_hash=source_hash,
        config_hash=config_hash,
        lane=args.lane,
        root=root,
        state_file=state_file,
        blockers=blockers,
        warnings=warnings,
    )
    repair_allowed, recipes = _repair_decision(
        blockers, validator_result, budget_allows=repair_after_this
    )
    result.update(
        {
            "closure_allowed": closure_allowed,
            "repair_allowed": not closure_allowed and repair_allowed,
            "next_action": (
                _successful_next_action(_compact_render(validator_result))
                if closure_allowed
                else "repair_source_once"
                if repair_allowed
                else "stop_unresolved"
            ),
            "compile": _compact_build(validator_result),
            "visual": _compact_render(validator_result),
            "layout": validator_result.get("layout", {}),
            "state_hash": validator_result.get("state_hash"),
            "pdf": validator_result.get("pdf"),
            "receipt_path": str(receipt_path),
            "generated_artifacts": validator_result.get("generated_artifacts", []),
            "generated_artifacts_removed": validator_result.get("generated_artifacts_removed", []),
            "blocker_evidence": {
                "diff": validator_result.get("diff", {}),
                "severe_overfull_in_changed_lines": validator_result.get(
                    "severe_overfull_in_changed_lines", []
                ),
                "target_pages": validator_result.get("target_pages", {}),
                "pdf_layout_guard": validator_result.get("pdf_layout_guard", {}),
            },
            "repair_recipe": recipes,
            "diagnostic_excerpt": validator_stderr[-500:],
        }
    )
    _record_result(state_file, state, result)

    if args.cleanup and state_file.parent == root:
        receipt_path.unlink(missing_ok=True)
    return _emit(result)


if __name__ == "__main__":
    raise SystemExit(main())
