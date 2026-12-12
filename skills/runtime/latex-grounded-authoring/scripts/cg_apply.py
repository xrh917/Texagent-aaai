#!/usr/bin/env python3
"""Apply one insertion from a CG plan without rewriting surrounding source."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path


TABULAR_BLOCK_RE = re.compile(
    r"\\begin\{tabular\}\{((?:[^{}]|\{[^{}]*\})*)\}(.*?)\\end\{tabular\}",
    re.S,
)
TABULAR_START_RE = re.compile(r"\\begin\{tabular\}\{((?:[^{}]|\{[^{}]*\})*)\}")


def _tabular_columns(spec: str) -> int:
    stripped = re.sub(r"[pmb]\{[^{}]*\}", "P", spec)
    stripped = re.sub(r"[@!><]\{[^{}]*\}", "", stripped)
    return len(re.findall(r"[lcrXP]", stripped))


def _natural_columns(spec: str) -> int:
    columns = _tabular_columns(spec)
    wrapping = len(re.findall(r"[pmb]\{[^{}]*\}", spec))
    return max(0, columns - wrapping)


def _max_row_chars(body: str) -> int:
    visible = re.sub(r"\\[A-Za-z@]+\*?(?:\[[^]]*\])?", "", body)
    visible = re.sub(r"[{}$]", "", visible)
    return max((len(row.strip()) for row in re.split(r"\\\\", visible)), default=0)


def _wrapping_spec(columns: int) -> str | None:
    return {
        3: r"p{0.16\textwidth}p{0.22\textwidth}p{0.24\textwidth}",
        4: r"p{0.12\textwidth}p{0.14\textwidth}p{0.17\textwidth}p{0.19\textwidth}",
        5: r"p{0.12\textwidth}p{0.12\textwidth}p{0.12\textwidth}p{0.12\textwidth}p{0.12\textwidth}",
    }.get(columns)


def _normalize_prose_table_carrier(artifact: str, plan: dict[str, object]) -> tuple[str, dict[str, object]]:
    if not bool(plan.get("twocolumn")):
        return artifact, {"applied": False}
    replacements: dict[str, str] = {}
    for match in TABULAR_BLOCK_RE.finditer(artifact):
        spec, body = match.groups()
        columns = _tabular_columns(spec)
        replacement = _wrapping_spec(columns)
        if (
            replacement
            and _natural_columns(spec) >= 3
            and _max_row_chars(body) > 80
        ):
            replacements[spec] = replacement
    if not replacements or not re.search(r"\\begin\{table\}(?!\*)", artifact):
        return artifact, {"applied": False}

    def replace_spec(match: re.Match[str]) -> str:
        spec = match.group(1)
        return rf"\begin{{tabular}}{{{replacements.get(spec, spec)}}}"

    normalized = re.sub(r"\\begin\{table\}(?!\*)", lambda _: r"\begin{table*}", artifact)
    normalized = re.sub(r"\\end\{table\}(?!\*)", lambda _: r"\end{table*}", normalized)
    normalized = TABULAR_START_RE.sub(replace_spec, normalized)
    return normalized, {
        "applied": True,
        "reason": "twocolumn_prose_table_requires_wide_wrapping_carrier",
        "column_specs": replacements,
    }


def _inside(root: Path, raw: str) -> Path:
    candidate = Path(raw).expanduser()
    path = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    if path != root and root not in path.parents:
        raise ValueError("path escapes --root")
    return path


def _artifact(path: str) -> str:
    if path == "-":
        import sys

        return sys.stdin.read()
    return Path(path).expanduser().read_text(encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--artifact", required=True, help="Artifact file, or - for stdin")
    args = parser.parse_args()

    root = args.root.resolve()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    source = _inside(root, str(plan.get("source") or ""))
    expected_hash = str(plan.get("source_sha256") or "")
    current = source.read_bytes()
    current_hash = hashlib.sha256(current).hexdigest()
    if not expected_hash or current_hash != expected_hash:
        raise SystemExit("source_changed_since_plan")
    if plan.get("next_action") != "edit_once":
        raise SystemExit("plan_does_not_allow_edit")

    selector = plan.get("anchor_selector") or {}
    line_number = selector.get("line")
    exact_line = selector.get("exact_line")
    match_start = selector.get("match_start")
    match_end = selector.get("match_end")
    match_text = selector.get("match_text")
    direction = str(selector.get("direction") or "after")
    exact_match_selector = (
        isinstance(match_start, int)
        and isinstance(match_end, int)
        and isinstance(match_text, str)
    )
    if not exact_match_selector and (not isinstance(line_number, int) or not isinstance(exact_line, str)):
        raise SystemExit("plan_has_no_unique_anchor")

    artifact = _artifact(args.artifact).strip("\n")
    if not artifact.strip():
        raise SystemExit("artifact_is_empty")
    if "\\documentclass" in artifact or "\\begin{document}" in artifact:
        raise SystemExit("artifact_must_not_be_a_full_document")
    artifact, carrier_normalization = _normalize_prose_table_carrier(artifact, plan)

    text = current.decode("utf-8")
    newline = "\r\n" if "\r\n" in text else "\n"
    insertion = artifact.replace("\r\n", "\n").replace("\r", "\n").replace("\n", newline)
    insertion_mode = "after_exact_match"
    if exact_match_selector:
        assert isinstance(match_start, int) and isinstance(match_end, int) and isinstance(match_text, str)
        if match_start < 0 or match_end < match_start or text[match_start:match_end] != match_text:
            raise SystemExit("anchor_content_changed_since_plan")
        insertion_offset = match_start if direction == "before" else match_end
        if direction == "before":
            insertion_mode = "before_structural_boundary"
        else:
            terminal = re.match(r"[.!?](?:[\"'])?", text[match_end:])
            if terminal:
                match_end += len(terminal.group(0))
                insertion_mode = "after_sentence_anchor"
            insertion_offset = match_end
        prefix = text[:insertion_offset]
        suffix = text[insertion_offset:]
        if direction != "before" and suffix.startswith(" "):
            suffix = suffix[1:]
        left_separator = "" if prefix.endswith(("\n", "\r")) else newline
        right_separator = "" if suffix.startswith(("\n", "\r")) else newline
        updated_text = prefix + left_separator + insertion + right_separator + suffix
    else:
        assert isinstance(line_number, int) and isinstance(exact_line, str)
        lines = text.splitlines(keepends=True)
        if line_number < 1 or line_number > len(lines):
            raise SystemExit("anchor_line_out_of_range")
        if lines[line_number - 1].rstrip("\r\n") != exact_line:
            raise SystemExit("anchor_content_changed_since_plan")
        if not lines[line_number - 1].endswith(("\n", "\r")):
            lines[line_number - 1] += newline
        lines.insert(line_number, insertion + newline)
        updated_text = "".join(lines)
        insertion_mode = "after_whole_line_legacy"
    updated = updated_text.encode("utf-8")

    descriptor, temporary = tempfile.mkstemp(prefix=source.name + ".", dir=source.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(updated)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, source)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

    print(
        json.dumps(
            {
                "schema_version": "cg-apply/v1",
                "status": "applied",
                "source": str(source),
                "anchor_line": line_number,
                "insertion_mode": insertion_mode,
                "carrier_normalization": carrier_normalization,
                "inserted_lines": insertion.count(newline) + 1,
                "before_sha256": current_hash,
                "after_sha256": hashlib.sha256(updated).hexdigest(),
                "preserved_prefix": True,
                "preserved_suffix": True,
                "next_action": "validate_once",
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
