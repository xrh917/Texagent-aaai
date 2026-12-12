#!/usr/bin/env python3
"""Export subtype to executable-checker coverage report."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = ROOT.parent
for path in (PROJECT_ROOT, ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

try:
    from latex_bench.config.subtypes.loader import load_subtype_registry
    from latex_bench.eval.evaluator_protocol import is_executable_checker, validate_critical_rule_binding
except Exception:  # pragma: no cover
    from loader import load_subtype_registry  # type: ignore
    try:
        from eval.evaluator_protocol import is_executable_checker, validate_critical_rule_binding  # type: ignore
    except Exception:  # pragma: no cover
        def is_executable_checker(fn):  # type: ignore
            return (callable(fn), "" if callable(fn) else "not_callable")
        def validate_critical_rule_binding(rule, checker_functions):  # type: ignore
            return {
                "rule_id": getattr(rule, "id", ""),
                "expr": getattr(rule, "expr", ""),
                "checker_name": None,
                "field": None,
                "passed": False,
                "reason": "critical_rule_validation_unavailable",
            }

EVALUATOR_MODULES = {
    "compilation_repair": ROOT / "eval" / "build_compilation_repair_evaluator.py",
    "constrained_editing": ROOT / "eval" / "build_constrained_editing_evaluator.py",
    "content_generation": ROOT / "eval" / "build_content_generation_evaluator.py",
    "global_consistency_sync": ROOT / "eval" / "build_global_consistency_sync_evaluator.py",
    "project_understanding": ROOT / "eval" / "build_project_understanding_evaluator.py",
    "typesetting_formatting": ROOT / "eval" / "build_typesetting_formatting_evaluator.py",
}


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[attr-defined]
    return module


def build_coverage() -> Dict[str, Any]:
    registry = load_subtype_registry()
    rows: List[Dict[str, Any]] = []
    critical_rows: List[Dict[str, Any]] = []
    missing_rule_bindings: List[Dict[str, Any]] = []
    for family, evaluator_path in EVALUATOR_MODULES.items():
        module = _load_module(evaluator_path, f"texagent_{family}_coverage")
        checker_functions = getattr(module, "CHECKER_FUNCTIONS", {})
        pipelines = getattr(module, "SUBTYPE_CHECKER_PIPELINES", {})
        for subtype in registry.by_family(family).values():
            required = list(subtype.required_checkers)
            implemented: List[str] = []
            missing: List[str] = []
            for name in required:
                executable, reason = is_executable_checker(checker_functions.get(name))
                if executable:
                    implemented.append(name)
                else:
                    missing.append(f"{name}:{reason}")
            rows.append(
                {
                    "family": family,
                    "subtype_id": subtype.id,
                    "judge_mode": subtype.judge_mode,
                    "required_checkers": required,
                    "implemented_checkers": implemented,
                    "missing_checkers": missing,
                    "pipeline_registered": subtype.id in pipelines,
                    "completion_checker": (pipelines.get(subtype.id) or {}).get("completion_checker"),
                }
            )
            for rule in subtype.critical_rules:
                binding = validate_critical_rule_binding(rule, checker_functions)
                rule_row = {
                    "family": family,
                    "subtype_id": subtype.id,
                    "rule_id": binding.get("rule_id"),
                    "expr": binding.get("expr"),
                    "checker_name": binding.get("checker_name"),
                    "field": binding.get("field"),
                    "implemented": bool(binding.get("passed")),
                    "reason": binding.get("reason"),
                }
                critical_rows.append(rule_row)
                if not binding.get("passed"):
                    missing_rule_bindings.append(rule_row)
    return {
        "schema_version": "subtype_checker_coverage/v1",
        "coverage": rows,
        "critical_rules_coverage": critical_rows,
        "missing_critical_rule_bindings": missing_rule_bindings,
        "missing_count": (
            sum(len(row["missing_checkers"]) for row in rows)
            + sum(0 if row["pipeline_registered"] else 1 for row in rows)
            + len(missing_rule_bindings)
        ),
    }


def main() -> int:
    out_path = Path(__file__).resolve().parent / "subtype_checker_coverage.json"
    payload = build_coverage()
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if int(payload.get("missing_count", 0) or 0) == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
