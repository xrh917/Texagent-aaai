#!/usr/bin/env python3
"""Emit bounded, machine-readable facts before a LaTeX authoring edit."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path


DOCUMENTCLASS_RE = re.compile(r"\\documentclass(?:\[[^]]*\])?\{([^}]+)\}")
DOCUMENTCLASS_OPTIONS_RE = re.compile(r"\\documentclass\[([^]]*)\]")
PACKAGE_RE = re.compile(r"\\usepackage(?:\[[^]]*\])?\{([^}]+)\}")
ANCHOR_RE = re.compile(r"\\(?:section|subsection|subsubsection|paragraph)\s*\{([^}]+)\}")
LITERAL_ESCAPE_RE = re.compile(r"\\u[0-9a-fA-F]{4}")


def _split_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def _line_for_anchor(lines: list[str], text: str | None, pattern: str | None) -> int | None:
    if text:
        for index, line in enumerate(lines, 1):
            if text in line:
                return index
    if pattern:
        compiled = re.compile(pattern)
        for index, line in enumerate(lines, 1):
            if compiled.search(line):
                return index
    return None


def _build_hints(root: Path, source: Path) -> list[str]:
    hints: list[str] = []
    names = {item.name.lower() for item in root.iterdir() if item.is_file()}
    sibling_names = {item.name.lower() for item in source.parent.iterdir() if item.is_file()}
    if "makefile" in names or "makefile" in sibling_names:
        hints.append("make")
    if any(name.endswith(".fdb_latexmk") for name in sibling_names):
        hints.append("latexmk")
    if any(name.endswith(".log") for name in sibling_names):
        hints.append("pdflatex")
    for command in ("latexmk", "pdflatex", "xelatex", "lualatex"):
        if shutil.which(command):
            hints.append(f"available:{command}")
    return hints


def preflight(args: argparse.Namespace) -> dict[str, object]:
    root = args.root.resolve()
    source = (root / args.source).resolve()
    if root != source and root not in source.parents:
        raise SystemExit("source escapes --root")
    if not source.is_file():
        raise SystemExit(f"source not found: {source}")

    text = source.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    class_match = DOCUMENTCLASS_RE.search(text)
    option_match = DOCUMENTCLASS_OPTIONS_RE.search(text)
    class_name = class_match.group(1) if class_match else None
    options = _split_csv(option_match.group(1)) if option_match else []
    packages: list[str] = []
    for match in PACKAGE_RE.finditer(text):
        packages.extend(_split_csv(match.group(1)))
    packages = sorted(set(packages))
    visual_renderers = [name for name in ("pdftoppm",) if shutil.which(name)]
    anchor_line = _line_for_anchor(lines, args.anchor_text, args.anchor_regex)
    literal_escapes = [
        index for index, line in enumerate(lines, 1) if LITERAL_ESCAPE_RE.search(line)
    ]
    twocolumn = "twocolumn" in options or bool(re.search(r"\\twocolumn\b", text))
    if class_name in {"aa", "aanda", "mnras", "IEEEtran", "ieeetran"} and "onecolumn" not in options:
        twocolumn = True

    context_start = max(1, (anchor_line or 1) - args.window)
    context_end = min(len(lines), (anchor_line or len(lines)) + args.window)
    result: dict[str, object] = {
        "schema_version": "cg-preflight/v1",
        "root": str(root),
        "source": str(source),
        "source_line_count": len(lines),
        "document_class": class_name,
        "document_class_options": options,
        "twocolumn": twocolumn,
        "packages": packages,
        "has_tikz": any(package == "tikz" for package in packages),
        "has_tabularx": any(package == "tabularx" for package in packages),
        "visual_renderer_available": bool(visual_renderers),
        "visual_renderers": visual_renderers,
        "anchor_line": anchor_line,
        "anchor_context": {"start": context_start, "end": context_end},
        "literal_unicode_escape_lines": literal_escapes,
        "build_hints": _build_hints(root, source),
        "recommended_read": {
            "first": f"{source}:{context_start}-{context_end}",
            "max_source_reads": 2,
            "max_compile_runs": 2,
            "max_visual_inspections": 1,
        },
    }
    if args.include_headings:
        result["headings"] = [
            {"line": index, "title": match.group(1)}
            for index, line in enumerate(lines, 1)
            for match in [ANCHOR_RE.search(line)]
            if match
        ]
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--source", required=True, help="Source path relative to --root")
    parser.add_argument("--anchor-text")
    parser.add_argument("--anchor-regex")
    parser.add_argument("--window", type=int, default=80)
    parser.add_argument("--include-headings", action="store_true")
    args = parser.parse_args()
    print(json.dumps(preflight(args), ensure_ascii=True, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
