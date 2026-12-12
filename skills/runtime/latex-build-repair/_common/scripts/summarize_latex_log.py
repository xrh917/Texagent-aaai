#!/usr/bin/env python3
"""Print compact fatal, priority-signature, and policy-warning context from a LaTeX log."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Pattern

FATAL_MARKERS = ("! ", "LaTeX Error:", "Package pdftex.def Error:", "Emergency stop")
TEX_PRIMITIVE_FATAL_RE = re.compile(
    r"(?:Misplaced\s+\\(?:omit|noalign|alignment\s+tab)|"
    r"Extra\s+alignment\s+tab|Runaway\s+argument|Emergency\s+stop|"
    r"TeX\s+capacity\s+exceeded|Undefined\s+control\s+sequence|"
    r"File\s+ended\s+while\s+scanning\s+use\s+of|"
    r"Paragraph\s+ended\s+before|Missing\s+\\endgroup\s+inserted|"
    r"Missing\s+number,\s+treated\s+as\s+zero|Illegal\s+parameter\s+number|"
    r"Too\s+many\s+}'s|Argument\s+of\s+.+\s+has\s+an\s+extra\s+})",
    re.I,
)
DEFAULT_POLICY_WARNING_PATTERNS = (
    r"There were undefined references\.",
    r"There were undefined citations\.",
    r"destination with the same identifier",
)
DIAGNOSTIC_ONLY_PATTERNS = (
    ("overfull_hbox", re.compile(r"Overfull \\hbox")),
    ("underfull_hbox", re.compile(r"Underfull \\hbox")),
    ("font_warning", re.compile(r"LaTeX Font Warning:")),
    ("rerun_hint", re.compile(r"Rerun to get cross-references right")),
)
UNDEFINED_REF_RE = re.compile(r"(?:Reference|Hyper reference) `([^']+)' .*undefined")
UNDEFINED_CITE_RE = re.compile(r"Citation `([^']+)' .*undefined")
DUPLICATE_DEST_RE = re.compile(r"destination with the same identifier\s+\(name\{([^}]+)\}\)")


def _compile_patterns(patterns: list[str]) -> list[Pattern[str]]:
    compiled: list[Pattern[str]] = []
    for pattern in patterns:
        compiled.append(re.compile(pattern))
    return compiled


def _window(lines: list[str], idx: int) -> str:
    start = max(0, idx - 3)
    end = min(len(lines), idx + 8)
    return "\n".join(lines[start:end])


def _find_first_fatal(lines: list[str]) -> tuple[int, str] | None:
    for i, line in enumerate(lines):
        if (
            line.startswith(FATAL_MARKERS)
            or any(marker in line for marker in FATAL_MARKERS[1:])
            or TEX_PRIMITIVE_FATAL_RE.search(line)
        ):
            return i, _window(lines, i)
    return None


def _find_policy_hits(lines: list[str], patterns: list[Pattern[str]]) -> list[tuple[str, int, str]]:
    hits: list[tuple[str, int, str]] = []
    for i, line in enumerate(lines):
        for pattern in patterns:
            if pattern.search(line):
                hits.append((pattern.pattern, i, _window(lines, i)))
                break
    return hits


def _unique_matches(lines: list[str], pattern: Pattern[str]) -> list[str]:
    seen: set[str] = set()
    values: list[str] = []
    for line in lines:
        for match in pattern.finditer(line):
            value = match.group(1)
            if value not in seen:
                seen.add(value)
                values.append(value)
    return values


def _diagnostic_only_hits(lines: list[str]) -> list[str]:
    hits: list[str] = []
    for name, pattern in DIAGNOSTIC_ONLY_PATTERNS:
        if any(pattern.search(line) for line in lines):
            hits.append(name)
    return hits


def _anchor_prefixes(duplicate_dests: list[str]) -> list[str]:
    seen: set[str] = set()
    prefixes: list[str] = []
    for dest in duplicate_dests:
        prefix = re.split(r"[.\-:/]", dest, maxsplit=1)[0].strip()
        if prefix and prefix not in seen:
            seen.add(prefix)
            prefixes.append(prefix)
    return prefixes


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize fatal, priority-signature, and policy warning context from a LaTeX log."
    )
    parser.add_argument("log_file", help="Path to LaTeX .log file")
    parser.add_argument(
        "--priority-pattern",
        action="append",
        default=[],
        help=(
            "Regex for required signatures that should be resolved first "
            "(e.g., evaluator key signatures). Can be passed multiple times."
        ),
    )
    parser.add_argument(
        "--policy-warning-pattern",
        action="append",
        default=[],
        help=(
            "Regex for policy-critical warning families. "
            "Can be passed multiple times. Defaults include undefined refs/cites and duplicate destinations."
        ),
    )
    parser.add_argument(
        "--max-policy-hits",
        type=int,
        default=5,
        help="Maximum number of policy-warning windows to print (default: 5).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    lines = Path(args.log_file).read_text(errors="ignore").splitlines()
    priority_patterns = _compile_patterns(args.priority_pattern or [])
    user_patterns = args.policy_warning_pattern or []
    all_patterns = list(DEFAULT_POLICY_WARNING_PATTERNS) + user_patterns
    compiled_policy_patterns = _compile_patterns(all_patterns)

    fatal = _find_first_fatal(lines)
    priority_hits = _find_policy_hits(lines, priority_patterns)
    policy_hits = _find_policy_hits(lines, compiled_policy_patterns)
    undefined_refs = _unique_matches(lines, UNDEFINED_REF_RE)
    undefined_cites = _unique_matches(lines, UNDEFINED_CITE_RE)
    duplicate_dests = _unique_matches(lines, DUPLICATE_DEST_RE)
    diagnostic_only = _diagnostic_only_hits(lines)

    if fatal is None:
        print("No fatal LaTeX error marker found.")
    else:
        i, context = fatal
        print(f"[fatal] first_hit_line={i + 1}")
        print(context)

    if priority_patterns:
        if not priority_hits:
            print("[priority] no required-signature hit found.")
        else:
            print(f"[priority] matched_hits={len(priority_hits)}")
            for pattern, idx, context in priority_hits[: max(0, args.max_policy_hits)]:
                print(f"--- [priority-hit] line={idx + 1} pattern={pattern}")
                print(context)

    if undefined_refs:
        print("[refs] undefined_references=" + ",".join(undefined_refs))
    if undefined_cites:
        print("[cites] undefined_citations=" + ",".join(undefined_cites))
    if duplicate_dests:
        print("[anchors] duplicate_destinations=" + ",".join(duplicate_dests))
        prefixes = _anchor_prefixes(duplicate_dests)
        if prefixes:
            print("[anchor-owner-hints] prefixes=" + ",".join(prefixes))
            for prefix in prefixes[: max(0, args.max_policy_hits)]:
                print(
                    "[anchor-owner-next] "
                    f"prefix={prefix} search=\"\\\\newcounter{{{prefix}}}|\\\\refstepcounter{{{prefix}}}|\\\\theH{prefix}|\\\\renewcommand{{\\\\theH{prefix}}}\""
                )

    blocking_final: list[str] = []
    if undefined_refs:
        blocking_final.append("undefined_references")
    if undefined_cites:
        blocking_final.append("undefined_citations")
    if duplicate_dests:
        blocking_final.append("duplicate_destinations")
    if blocking_final:
        print("[blocking-final-diagnostics] " + ",".join(blocking_final))
        print("[next] fatal-cleared builds are not complete while these final diagnostics remain; build concrete ref/cite/anchor maps before editing.")
    else:
        print("[blocking-final-diagnostics] none")

    if diagnostic_only:
        print("[diagnostic-only] " + ",".join(diagnostic_only))

    if not policy_hits:
        print("[policy] no critical warning hit found.")
        return 0

    print(f"[policy] matched_hits={len(policy_hits)}")
    for pattern, idx, context in policy_hits[: max(0, args.max_policy_hits)]:
        print(f"--- [policy-hit] line={idx + 1} pattern={pattern}")
        print(context)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
