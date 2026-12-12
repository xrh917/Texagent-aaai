#!/usr/bin/env python3
"""Lint a LaTeX CG edit for scope, layout, and machine-level hazards."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path


GENERATED_SUFFIXES = {
    ".aux", ".bbl", ".bcf", ".blg", ".fdb_latexmk", ".fls", ".log",
    ".lof", ".lot", ".out", ".pdf", ".run.xml", ".synctex.gz", ".toc", ".xdv",
}
GENERATED_DIRS = {".tf_judge_render", ".texagent_visual", ".cg_toolchain_visual"}
GENERATED_FILES = {".cg_toolchain_state.json", ".cg_toolchain_receipt.json"}
GENERATED_BASENAME_RE = re.compile(r"\.synctex(?:\(busy\))?$", re.I)
UNICODE_ESCAPE_RE = re.compile(r"\\u[0-9a-fA-F]{4}")
PACKAGE_RE = re.compile(r"^\+\s*\\usepackage(?:\[[^]]*\])?\{([^}]+)\}")
PACKAGE_ANY_RE = re.compile(r"\\usepackage(?:\[[^]]*\])?\{([^}]+)\}")
LABEL_RE = re.compile(r"\\label\s*\{([^}]+)\}")
BEGIN_RE = re.compile(r"\\begin\s*\{\s*([A-Za-z*]+)\s*\}")
END_RE = re.compile(r"\\end\s*\{\s*([A-Za-z*]+)\s*\}")
FIXED_WIDTH_RE = re.compile(r"[pmb]\s*\{\s*[0-9.]+\s*(?:cm|mm|in|pt)\s*\}")
TABULAR_RE = re.compile(r"\\begin\{tabular\}\{((?:[^{}]|\{[^{}]*\})*)\}")
TABULAR_BLOCK_RE = re.compile(
    r"\\begin\{tabular\}\{((?:[^{}]|\{[^{}]*\})*)\}(.*?)\\end\{tabular\}",
    re.S,
)
WIDTH_FRACTION_RE = re.compile(
    r"[pmb]\{\s*([0-9]*\.?[0-9]+)\s*\\(?:line|column|text)width\s*\}"
)


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=False
    )
    return result.stdout


def _relative(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _added_diff(root: Path, source: Path) -> tuple[str, set[str]]:
    relative = _relative(root, source)
    diff = _git(root, "diff", "HEAD", "--no-ext-diff", "--unified=0", "--", relative)
    added = "\n".join(
        line[1:] for line in diff.splitlines() if line.startswith("+") and not line.startswith("+++")
    )
    status_lines = _git(root, "status", "--short").splitlines()
    changed: set[str] = set()
    for line in status_lines:
        if not line.strip():
            continue
        path = line[3:].strip()
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        normalized = path.rstrip("/")
        path_parts = set(Path(normalized).parts)
        basename = Path(normalized).name
        if path_parts.intersection(GENERATED_DIRS) or basename in GENERATED_FILES:
            continue
        generated = any(normalized.lower().endswith(suffix) for suffix in GENERATED_SUFFIXES)
        generated = generated or bool(GENERATED_BASENAME_RE.search(basename))
        if not generated:
            changed.add(path)
    if diff and not changed:
        changed.add(relative)
    return added, changed


def _environment_counts(text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for match in BEGIN_RE.finditer(text):
        counts[match.group(1)] = counts.get(match.group(1), 0) + 1
    return counts


def _duplicate_labels(text: str) -> list[str]:
    counts: dict[str, int] = {}
    for label in LABEL_RE.findall(text):
        counts[label] = counts.get(label, 0) + 1
    return sorted(label for label, count in counts.items() if count > 1)


def _package_counts(text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for group in PACKAGE_ANY_RE.findall(text):
        for package in (part.strip() for part in group.split(",")):
            if package:
                counts[package] = counts.get(package, 0) + 1
    return counts


def _is_twocolumn(text: str) -> bool:
    class_match = re.search(r"\\documentclass(?:\[([^]]*)\])?\{([^}]+)\}", text)
    if not class_match:
        return bool(re.search(r"\\twocolumn\b", text))
    options = {part.strip() for part in (class_match.group(1) or "").split(",")}
    class_name = class_match.group(2)
    if "onecolumn" in options:
        return False
    return "twocolumn" in options or class_name in {"aa", "aanda", "mnras", "IEEEtran", "ieeetran"}


def _tabular_columns(spec: str) -> int:
    stripped = re.sub(r"[pmb]\{[^{}]*\}", "P", spec)
    stripped = re.sub(r"[@!><]\{[^{}]*\}", "", stripped)
    return len(re.findall(r"[lcrXP]", stripped))


def _table_fit(spec: str, body: str) -> dict[str, object]:
    columns = _tabular_columns(spec)
    declared = sum(float(value) for value in WIDTH_FRACTION_RE.findall(spec))
    paragraph_columns = len(WIDTH_FRACTION_RE.findall(spec))
    natural_columns = max(0, columns - paragraph_columns)
    estimated = declared + natural_columns * 0.18 + columns * 0.04
    visible = re.sub(r"\\[A-Za-z@]+\*?(?:\[[^]]*\])?", "", body)
    visible = re.sub(r"[{}$]", "", visible)
    rows = [part.strip() for part in re.split(r"\\\\", visible) if part.strip()]
    return {
        "columns": columns,
        "natural_columns": natural_columns,
        "wrapping_columns": paragraph_columns,
        "declared_fraction": round(declared, 3),
        "estimated_fraction_with_natural_columns_and_padding": round(estimated, 3),
        "max_row_chars": max((len(row) for row in rows), default=0),
    }


def _table_row_evidence_gaps(added: str) -> list[str]:
    gaps: list[str] = []
    row_number = 0
    for match in TABULAR_BLOCK_RE.finditer(added):
        body = match.group(2)
        nearby_tail = added[match.end() : match.end() + 500]
        table_level_evidence = bool(re.search(r"%\s*cg-evidence\s*:", nearby_tail, re.I))
        for raw in body.splitlines():
            line = raw.strip()
            if "&" not in line or not re.search(r"\\\\\s*(?:%.*)?$", line):
                continue
            if re.search(r"(?:toprule|midrule|bottomrule|hline)", line):
                continue
            lowered = line.lower()
            if lowered.startswith(("symbol &", "component &", "field &", "item &", "variable &")):
                continue
            row_number += 1
            visible = re.sub(r"\\[A-Za-z@]+\*?(?:\{[^{}]*\})?", "", line)
            if len(visible) < 24:
                continue
            if "% cg-evidence:" not in lowered and not table_level_evidence:
                gaps.append(f"table_row_evidence_missing:row_{row_number}")
    return gaps


def _has_nested_float(text: str) -> bool:
    stack: list[str] = []
    floats = {"figure", "figure*", "table", "table*"}
    for match in re.finditer(r"\\(?:begin|end)\s*\{\s*([A-Za-z*]+)\s*\}", text):
        environment = match.group(1)
        if match.group(0).lstrip().startswith("\\begin"):
            if environment in floats and any(item in floats for item in stack):
                return True
            stack.append(environment)
        elif environment in stack:
            stack.pop()
    return False


def lint(args: argparse.Namespace) -> dict[str, object]:
    root = args.root.resolve()
    source = (root / args.source).resolve()
    if root != source and root not in source.parents:
        raise SystemExit("source escapes --root")
    if not source.is_file():
        raise SystemExit(f"source not found: {source}")
    text = source.read_text(encoding="utf-8", errors="replace")
    added, changed_files = _added_diff(root, source)
    relative_source = _relative(root, source)
    baseline_text = _git(root, "show", f"HEAD:{relative_source}")
    blockers: list[str] = []
    warnings: list[str] = []

    unexpected = sorted(path for path in changed_files if path != relative_source)
    if unexpected:
        blockers.append("scope_drift:" + ",".join(unexpected))
    if relative_source not in changed_files:
        blockers.append("no_source_change")

    unicode_lines = [
        index for index, line in enumerate(text.splitlines(), 1) if UNICODE_ESCAPE_RE.search(line)
    ]
    if unicode_lines:
        blockers.append("literal_unicode_escape")

    added_packages = sorted({package for line in added.splitlines() for package in PACKAGE_RE.findall("+" + line)})
    if added_packages:
        warnings.append("new_package_command_requires_preflight:" + ",".join(added_packages))

    duplicate_labels = _duplicate_labels(text)
    if duplicate_labels:
        blockers.append("duplicate_label:" + ",".join(duplicate_labels))
    current_package_counts = _package_counts(text)
    baseline_package_counts = _package_counts(baseline_text)
    duplicate_packages = sorted(
        package
        for package, count in current_package_counts.items()
        if count > max(1, baseline_package_counts.get(package, 0))
    )
    if duplicate_packages:
        blockers.append("duplicate_package:" + ",".join(duplicate_packages))

    added_counts = _environment_counts(added)
    float_count = sum(added_counts.get(name, 0) for name in ("figure", "figure*", "table", "table*"))
    if float_count > args.max_floats:
        warnings.append(f"artifact_float_count>{args.max_floats}")
    if added.count("\n") + (1 if added else 0) > args.max_added_lines:
        warnings.append(f"artifact_added_lines>{args.max_added_lines}")
    if FIXED_WIDTH_RE.search(added):
        warnings.append("fixed_width_table_columns_require_visual_check")
    table_fits = [_table_fit(spec, body) for spec, body in TABULAR_BLOCK_RE.findall(added)]
    added_table_columns = [int(row["columns"]) for row in table_fits]
    if _is_twocolumn(text) and added_counts.get("table", 0) and any(count > 3 for count in added_table_columns):
        blockers.append("two_column_four_column_table_requires_table_star")
    if _is_twocolumn(text) and added_counts.get("table", 0):
        if any(float(row["estimated_fraction_with_natural_columns_and_padding"]) > 1.0 for row in table_fits):
            blockers.append("single_column_table_estimated_width_exceeds_column")
        if any(
            int(row["natural_columns"]) >= 3 and int(row["max_row_chars"]) > 80
            for row in table_fits
        ):
            blockers.append("single_column_prose_table_requires_wide_carrier")
    if added_counts.get("table*", 0):
        if any(
            int(row["natural_columns"]) >= 3 and int(row["max_row_chars"]) > 120
            for row in table_fits
        ):
            blockers.append("wide_prose_table_requires_wrapping_columns")
    if "\\begin{tikzpicture}" in added and "\\begin{figure*}" not in added:
        warnings.append("tikz_not_in_figure_star")
    if _has_nested_float(added):
        blockers.append("nested_or_adjacent_float_block")
    blockers.extend(_table_row_evidence_gaps(added))
    if any(name in added_counts for name in ("figure", "figure*", "table", "table*")):
        warnings.append("float_block_present_visual_check_required")
    status = "fail" if blockers else "warn" if warnings else "pass"
    return {
        "schema_version": "cg-contract-lint/v1",
        "status": status,
        "root": str(root),
        "source": str(source),
        "changed_files": sorted(changed_files),
        "added_lines": added.count("\n") + (1 if added else 0),
        "environment_counts": added_counts,
        "unicode_escape_lines": unicode_lines,
        "added_packages": added_packages,
        "duplicate_labels": duplicate_labels,
        "duplicate_packages": duplicate_packages,
        "added_table_columns": added_table_columns,
        "table_fits": table_fits,
        "blockers": blockers,
        "warnings": warnings,
        "budgets": {
            "max_added_lines": args.max_added_lines,
            "max_floats": args.max_floats,
            "max_compile_runs": 2,
            "max_visual_inspections": 1,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--source", required=True, help="Source path relative to --root")
    parser.add_argument("--max-added-lines", type=int, default=100)
    parser.add_argument("--max-floats", type=int, default=1)
    args = parser.parse_args()
    result = lint(args)
    print(json.dumps(result, ensure_ascii=True, indent=2, sort_keys=True))
    return 1 if result["status"] == "fail" else 0


if __name__ == "__main__":
    raise SystemExit(main())
