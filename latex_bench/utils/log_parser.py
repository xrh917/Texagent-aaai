"""Helpers for parsing LaTeX compile logs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List


_OVERFULL_RE = re.compile(r"Overfull \\hbox", re.IGNORECASE)
_UNDERFULL_RE = re.compile(r"Underfull \\hbox", re.IGNORECASE)
_EQUATION_OVERFLOW_RE = re.compile(
    r"(overfull .*?(equation|align|display math))|(display math .*? too wide)",
    re.IGNORECASE,
)


def find_log_files(repo_path: Path) -> List[Path]:
    """Return all LaTeX .log files in a repository."""
    return sorted(p for p in repo_path.rglob("*.log") if p.is_file())


def read_log_file(log_path: Path) -> str:
    """Read a log file using UTF-8 with replacement."""
    return log_path.read_text(encoding="utf-8", errors="replace")


def parse_log_typesetting_warnings(log_content: str) -> Dict[str, int]:
    """Parse typesetting warnings from one log text."""
    overfull = len(_OVERFULL_RE.findall(log_content))
    underfull = len(_UNDERFULL_RE.findall(log_content))
    equation_overflow = len(_EQUATION_OVERFLOW_RE.findall(log_content))
    return {
        "overfull_hbox": overfull,
        "underfull_hbox": underfull,
        "equation_overflow_from_log": equation_overflow,
    }


def aggregate_log_warnings(repo_path: Path) -> Dict[str, int]:
    """Aggregate warning counters across all available LaTeX logs."""
    totals = {
        "overfull_hbox": 0,
        "underfull_hbox": 0,
        "equation_overflow_from_log": 0,
    }
    for log_file in find_log_files(repo_path):
        parsed = parse_log_typesetting_warnings(read_log_file(log_file))
        for key in totals:
            totals[key] += parsed.get(key, 0)
    return totals

