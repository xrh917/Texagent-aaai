#!/usr/bin/env python3
"""Fast risk gate for TF LaTeX layout/template tasks.

This script is intentionally cheap: it scans the final or in-progress diff plus
small source signals and tells the agent which expensive visual checks are
actually risk-triggered. It does not compile, render, or edit source files.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence


LAST_STDOUT = ""

STAR_FLOAT_RE = re.compile(r"\\(?:begin|end)\s*\{(?:table|figure)\*\}|\\(?:begin|end)\s*\{(?:table|figure)\*\}", re.IGNORECASE)
NEGATIVE_VSPACE_RE = re.compile(r"\\vspace\s*\{?\s*-\s*\d", re.IGNORECASE)
TABLE_SHRINK_RE = re.compile(r"\\(?:footnotesize|scriptsize|tiny)\b|\\setlength\s*\{\s*\\tabcolsep\s*\}\s*\{", re.IGNORECASE)
BOUNDARY_RE = re.compile(r"\\(?:bibliography|printbibliography|bibliographystyle|appendix|input\s*\{\s*appendix|include\s*\{\s*appendix)\b", re.IGNORECASE)
VISUAL_CARRIER_RE = re.compile(
    r"\\(?:includegraphics|caption|label|begin\s*\{(?:figure|table|figure\*|table\*)\}|end\s*\{(?:figure|table|figure\*|table\*)\})",
    re.IGNORECASE,
)
TEMPLATE_RESIDUE_RE = re.compile(
    r"\\(?:providecommand|newcommand|renewcommand)\s*\{?\s*\\(?:maketitlesupplementary|cvpr|iccv|eccv)\b|\\(?:confName|confYear|cvprfinalcopy|iccvfinalcopy|eccvfinalcopy)\b",
    re.IGNORECASE,
)


def _read_text(path: Optional[Path]) -> str:
    if path is None or not path.is_file():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def _added_or_changed_lines(diff_text: str) -> list[tuple[str, int, str]]:
    current_file = ""
    new_line = 0
    result: list[tuple[str, int, str]] = []
    fallback_lines: list[tuple[str, int, str]] = []
    for raw_line in str(diff_text or "").splitlines():
        if raw_line.startswith("diff --git "):
            parts = raw_line.split()
            current_file = parts[3][2:] if len(parts) >= 4 and parts[3].startswith("b/") else ""
            new_line = 0
            continue
        if raw_line.startswith("+++ b/"):
            current_file = raw_line[6:]
            continue
        if raw_line.startswith("@@"):
            match = re.search(r"\+(\d+)(?:,\d+)?", raw_line)
            if match:
                new_line = int(match.group(1))
            continue
        if raw_line.startswith("+++") or raw_line.startswith("---") or raw_line.startswith("index "):
            continue
        if raw_line.startswith("+"):
            result.append((current_file, new_line, raw_line[1:]))
            new_line += 1
        elif raw_line.startswith("-"):
            continue
        else:
            if raw_line.strip() and not raw_line.startswith("\\ No newline"):
                fallback_lines.append((current_file, new_line, raw_line))
            new_line += 1
    return result if result else fallback_lines


def _risk(
    risk_id: str,
    severity: str,
    evidence: str,
    *,
    file: str = "",
    line: int = 0,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "id": risk_id,
        "severity": severity,
        "evidence": evidence[:180],
    }
    if file:
        item["file"] = file
    if line:
        item["line"] = line
    return item


def scan_diff_risks(diff_text: str) -> list[dict[str, Any]]:
    risks: list[dict[str, Any]] = []
    visual_carrier_count = 0
    seen_ids: set[str] = set()

    def add(item: dict[str, Any]) -> None:
        key = f"{item.get('id')}::{item.get('file')}::{item.get('line')}"
        if key not in seen_ids:
            seen_ids.add(key)
            risks.append(item)

    for file, line, content in _added_or_changed_lines(diff_text):
        if STAR_FLOAT_RE.search(content):
            add(_risk("star_float_changed", "high", content, file=file, line=line))
        if NEGATIVE_VSPACE_RE.search(content):
            add(_risk("negative_vspace_changed", "high", content, file=file, line=line))
        if TABLE_SHRINK_RE.search(content):
            add(_risk("table_spacing_shrink_changed", "medium", content, file=file, line=line))
        if BOUNDARY_RE.search(content):
            add(_risk("bibliography_or_appendix_boundary_changed", "medium", content, file=file, line=line))
        if TEMPLATE_RESIDUE_RE.search(content):
            add(_risk("source_template_residue_changed", "high", content, file=file, line=line))
        if VISUAL_CARRIER_RE.search(content):
            visual_carrier_count += 1

    if visual_carrier_count >= 10:
        add(
            _risk(
                "broad_visual_carrier_edit",
                "medium",
                f"{visual_carrier_count} added/changed visual carrier lines",
            )
        )
    return risks


def _git_diff(workspace: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "diff", "--no-ext-diff", "--"],
            cwd=workspace,
            check=False,
            text=True,
            capture_output=True,
            timeout=10,
        )
    except Exception:
        return ""
    return result.stdout or ""


def _source_risks(workspace: Path, main_tex: str | Path) -> list[dict[str, Any]]:
    main = Path(main_tex)
    main_path = main if main.is_absolute() else workspace / main
    text = _read_text(main_path)
    risks: list[dict[str, Any]] = []
    if TEMPLATE_RESIDUE_RE.search(text):
        risks.append(_risk("source_template_residue_present", "high", "source-template macro residue present", file=str(main_tex)))
    if "\\documentclass[twocolumn]" in text:
        risks.append(_risk("source_column_mode_may_conflict", "medium", "documentclass twocolumn option present", file=str(main_tex)))
    return risks


def _dedupe(items: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    result: list[dict[str, Any]] = []
    for item in items:
        key = f"{item.get('id')}::{item.get('file')}::{item.get('line')}::{item.get('evidence')}"
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def _required_deep_checks(risks: Sequence[dict[str, Any]]) -> list[str]:
    ids = {str(item.get("id", "")) for item in risks}
    checks: list[str] = []
    if "star_float_changed" in ids or "negative_vspace_changed" in ids:
        checks.extend(["run_star_float_neighbor_gate", "render_float_page_and_neighbors"])
    if "table_spacing_shrink_changed" in ids:
        checks.append("run_wide_table_or_table_readability_gate")
    if "bibliography_or_appendix_boundary_changed" in ids:
        checks.append("inspect_bibliography_appendix_boundary")
    if "source_template_residue_changed" in ids or "source_template_residue_present" in ids:
        checks.append("run_source_template_residue_gate")
    if "broad_visual_carrier_edit" in ids:
        checks.append("run_script_visual_preflight_or_priority_page_scan")
    return sorted(dict.fromkeys(checks))


def _risk_families(risks: Sequence[dict[str, Any]]) -> list[str]:
    ids = {str(item.get("id", "")) for item in risks}
    families: list[str] = []
    if "star_float_changed" in ids or "negative_vspace_changed" in ids:
        families.extend(
            [
                "table* float/body overlap",
                "table_text_overlap",
                "A4-column-imbalance",
                "A5-column-void",
                "A2-trailing-whitespace",
                "appendix/reference boundary",
                "visual_blocker_cap",
            ]
        )
    if "table_spacing_shrink_changed" in ids:
        families.append("tables_readable")
    if "bibliography_or_appendix_boundary_changed" in ids:
        families.append("appendix/reference boundary")
    if "source_template_residue_changed" in ids or "source_template_residue_present" in ids:
        families.append("source-template residue")
    if "broad_visual_carrier_edit" in ids:
        families.append("broad changed visual carriers")
    return sorted(dict.fromkeys(families))


def build_quick_gate_report(
    *,
    workspace: str | Path,
    main_tex: str | Path = "main.tex",
    diff_text: str = "",
) -> dict[str, Any]:
    root = Path(workspace).resolve()
    diff = diff_text if diff_text else _git_diff(root)
    risks = _dedupe([*scan_diff_risks(diff), *_source_risks(root, main_tex)])
    required = _required_deep_checks(risks)
    families = _risk_families(risks)
    passed = not any(str(item.get("severity")) == "high" for item in risks)
    status = "pass" if passed else "risk_triggered_deep_checks_required"
    return {
        "schema_version": "tf_layout_quick_gate/v1",
        "pass": passed,
        "status": status,
        "workspace": str(root),
        "main_tex": str(main_tex),
        "risk_items": risks,
        "required_deep_checks": required,
        "risk_families": families,
        "always_run_checks": [
            "layout_contract",
            "root_build_discovery",
            "source_vs_target_wrapper_scan",
            "final_diff_hygiene",
        ],
        "next_action": "continue_with_cheap_checks" if passed else "run_only_required_deep_checks_then_closure",
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--main", default="main.tex")
    parser.add_argument("--diff-file", type=Path)
    args = parser.parse_args(argv)

    diff_text = _read_text(args.diff_file)
    payload = build_quick_gate_report(workspace=args.workspace, main_tex=args.main, diff_text=diff_text)
    global LAST_STDOUT
    LAST_STDOUT = json.dumps(payload, indent=2)
    print(LAST_STDOUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
