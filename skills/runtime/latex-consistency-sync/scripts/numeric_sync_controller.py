#!/usr/bin/env python3
"""Prepare and apply a bounded multi-hit numeric synchronization receipt."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any


NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.])[-+]?\d+(?:\.\d+)?")
BEGIN_TABLE_RE = re.compile(r"\\begin\{(?:longtable|tabular\*?|tabularx)\}")
END_TABLE_RE = re.compile(r"\\end\{(?:longtable|tabular\*?|tabularx)\}")
SUMMARY_RE = re.compile(r"\b(?:macro[- ]?averag(?:e|ed|ing)|macro avg|aggregate|mean|average)\b", re.I)
SOURCE_SUFFIXES = {".tex", ".ltx", ".bib", ".sty", ".cls", ".cfg", ".def", ".md", ".txt"}
STOP_WORDS = {
    "and", "are", "for", "from", "into", "model", "of", "on", "our", "per",
    "result", "results", "the", "this", "to", "used", "using", "with",
}


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(repo), *args], check=False, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "git command failed")
    return result.stdout


def _clean(repo: Path) -> None:
    result = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--"], check=False)
    if result.returncode:
        raise ValueError("numeric controller requires a clean tracked worktree")


def _outside_repo(path: Path, repo: Path, label: str) -> None:
    if path == repo or repo in path.parents:
        raise ValueError(f"{label} must be outside the repository")


def _tracked_sources(repo: Path) -> list[str]:
    return [
        line for line in _git(repo, "ls-files").splitlines()
        if Path(line).suffix.lower() in SOURCE_SUFFIXES
    ]


def _normalize(text: str) -> str:
    text = re.sub(r"\\(?:text|mathrm|mathbf|operatorname)\s*\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\[A-Za-z@]+", " ", text)
    return re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()


def _tokens(text: str) -> set[str]:
    return {
        token for token in _normalize(text).split()
        if len(token) >= 3 and token not in STOP_WORDS and not token.isdigit()
    }


def _compact(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", _normalize(text))


def _identity_compact(text: str) -> str:
    visible = re.sub(r"\\([A-Za-z@]+)", r" \1 ", text)
    visible = re.sub(r"star", " ", visible, flags=re.I)
    visible = re.sub(r"\b(\d+)\s*[- ]?\s*years?\b", r"\1y", visible, flags=re.I)
    return re.sub(r"[^a-z0-9]+", "", visible.casefold())


def _condition_signatures(text: str) -> set[str]:
    assignments = re.findall(
        r"(?:\\?[A-Za-z][A-Za-z0-9_\\^{}]*\s*=\s*[-+]?\d+(?:\.\d+)?|"
        r"\b\d+(?:\.\d+)?\s*[kKmMbB]\b|\b\d+\s*[- ]?\s*years?\b|\b\d+[yY]\b)",
        text,
    )
    return {signature for item in assignments if len(signature := _identity_compact(item)) >= 2}


def _condition_family(signature: str) -> str:
    if re.fullmatch(r"\d+y", signature):
        return "horizon"
    if re.fullmatch(r"\d+(?:k|m|b)", signature):
        return "model_size"
    return re.sub(r"\d+$", "", signature) or signature


def _condition_map(signatures: set[str]) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    for signature in signatures:
        result.setdefault(_condition_family(signature), set()).add(signature)
    return result


def _has_condition_conflict(
    desired: dict[str, set[str]],
    line_conditions: dict[str, set[str]],
    context_conditions: dict[str, set[str]],
) -> bool:
    for family, signatures in desired.items():
        observed = line_conditions.get(family) or context_conditions.get(family)
        if observed and not (signatures & observed):
            return True
    return False


def _variable_signatures(text: str) -> set[str]:
    signatures = set()
    pattern = re.compile(
        r"\b[A-Za-z][A-Za-z0-9]*\s*_\s*(?:\\[A-Za-z]+\s*\{[^{}]+\}|\{[^{}]+\}|[A-Za-z0-9]+)"
    )
    for match in pattern.finditer(text):
        value = _compact(match.group())
        if len(value) >= 2:
            signatures.add(value)
    return signatures


def _candidate_id(path: str, line: int, old_fragment: str) -> str:
    return hashlib.sha256(f"{path}\0{line}\0{old_fragment}".encode()).hexdigest()[:16]


def _decimal(text: str) -> Decimal | None:
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


def _point(cell: str) -> tuple[str, Decimal] | None:
    match = NUMBER_RE.search(cell)
    if not match:
        return None
    value = _decimal(match.group())
    return (match.group(), value) if value is not None else None


def _anchor_index(
    lines: list[str],
    fragment: str,
    changes: list[dict[str, str]],
    signature_text: str,
) -> int:
    fragment_hits = [index for index, line in enumerate(lines) if fragment and fragment in line]
    if len(fragment_hits) == 1:
        return fragment_hits[0]
    old_values = [change["old"] for change in changes]
    value_hits = [
        index for index, line in enumerate(lines)
        if all(_literal_pattern(old).search(line) for old in old_values)
    ]
    if len(value_hits) == 1:
        return value_hits[0]
    if value_hits:
        condition_signatures = _condition_signatures(signature_text)
        signature_tokens = _tokens(signature_text)
        ranked = sorted(
            (
                sum(signature in _identity_compact(line + "\n" + _scope_context(lines, index)) for signature in condition_signatures),
                len(signature_tokens & _tokens(line + "\n" + _scope_context(lines, index))),
                index,
            )
            for index, line in enumerate(lines)
            if index in value_hits
        )
        if ranked and (len(ranked) == 1 or ranked[-1][:2] > ranked[-2][:2]):
            return ranked[-1][2]
    raise ValueError("anchor fragment or direct old values do not identify one source line")


def _derive_table_means(lines: list[str], anchor_index: int, changes: list[dict[str, str]]) -> list[dict[str, str]]:
    start = next((index for index in range(anchor_index, -1, -1) if BEGIN_TABLE_RE.search(lines[index])), None)
    end = next((index for index in range(anchor_index, len(lines)) if END_TABLE_RE.search(lines[index])), None)
    if start is None or end is None or "&" not in lines[anchor_index]:
        return []
    anchor_cells = [cell.strip() for cell in lines[anchor_index].split("&")]
    if len(anchor_cells) < 3:
        return []
    horizon = _normalize(anchor_cells[1])
    if not horizon:
        return []
    rows: list[list[str]] = []
    for line in lines[start + 1:end]:
        if "&" not in line or line.lstrip().startswith("%"):
            continue
        cells = [cell.strip() for cell in line.split("&")]
        if len(cells) != len(anchor_cells) or _normalize(cells[1]) != horizon:
            continue
        if all(_point(cell) is not None for cell in cells[2:]):
            rows.append(cells)
    if len(rows) < 2:
        return []

    direct = {change["old"]: change["new"] for change in changes}
    derived: list[dict[str, str]] = []
    for column in range(2, len(anchor_cells)):
        anchor_point = _point(anchor_cells[column])
        if anchor_point is None or anchor_point[0] not in direct:
            continue
        points = [_point(row[column]) for row in rows]
        if any(point is None for point in points):
            continue
        values = [point[1] for point in points if point is not None]
        old_mean = sum(values, Decimal(0)) / Decimal(len(values))
        replacement = _decimal(direct[anchor_point[0]])
        if replacement is None:
            continue
        new_mean = (sum(values, Decimal(0)) - anchor_point[1] + replacement) / Decimal(len(values))
        precision = max(0, len(anchor_point[0].partition(".")[2]))
        quantum = Decimal(1).scaleb(-precision)
        old_text = str(old_mean.quantize(quantum, rounding=ROUND_HALF_UP))
        new_text = str(new_mean.quantize(quantum, rounding=ROUND_HALF_UP))
        if old_text != new_text and not any(item["old"] == old_text and item["new"] == new_text for item in derived):
            derived.append({"old": old_text, "new": new_text, "kind": "derived_macro"})
    return derived


def _derive_component_changes(changes: list[dict[str, str]]) -> list[dict[str, str]]:
    components: list[dict[str, str]] = []
    for change in changes:
        old_values = NUMBER_RE.findall(change["old"])
        new_values = NUMBER_RE.findall(change["new"])
        if len(old_values) < 2 or len(old_values) != len(new_values):
            continue
        differences = [(old, new) for old, new in zip(old_values, new_values) if old != new]
        if len(differences) != 1:
            continue
        old, new = differences[0]
        item = {"old": old, "new": new, "kind": "derived_component"}
        if item not in components:
            components.append(item)
    return components


def _dimension_value_sets(line: str) -> list[set[str]]:
    pattern = re.compile(
        r"[A-Za-z][A-Za-z0-9]*\s*_\s*(?:\\[A-Za-z]+\s*\{[^{}]+\}|\{[^{}]+\}|[A-Za-z0-9]+)"
        r"[^$.;:\n]{0,120}"
    )
    return [set(NUMBER_RE.findall(match.group())) for match in pattern.finditer(line)]


def _same_sweep_candidate(
    lines: list[str],
    index: int,
    anchor_values: set[str],
    old_component: str,
) -> bool:
    if len(anchor_values) < 4:
        return False
    value_sets = _dimension_value_sets(lines[index])
    if any(
        old_component in values
        and len(values) >= len(anchor_values) - 1
        and values <= anchor_values
        and len(values & anchor_values) >= len(anchor_values) - 1
        for values in value_sets
    ):
        return True
    if not any(values == {old_component} for values in value_sets):
        return False
    previous_marker = next(
        (pos for pos in range(index, -1, -1) if BEGIN_TABLE_RE.search(lines[pos]) or END_TABLE_RE.search(lines[pos])),
        None,
    )
    next_marker = next(
        (pos for pos in range(index, len(lines)) if BEGIN_TABLE_RE.search(lines[pos]) or END_TABLE_RE.search(lines[pos])),
        None,
    )
    if (
        previous_marker is None
        or next_marker is None
        or not BEGIN_TABLE_RE.search(lines[previous_marker])
        or not END_TABLE_RE.search(lines[next_marker])
    ):
        return False
    start, end = previous_marker, next_marker
    table_values: set[str] = set()
    for row in lines[start + 1:end]:
        for values in _dimension_value_sets(row):
            if len(values) == 1:
                table_values.update(values)
    return (
        old_component in table_values
        and len(table_values & anchor_values) >= 4
        and table_values <= anchor_values
    )


def _anchor_sweep_changes(
    anchor_line: str,
    changes: list[dict[str, str]],
) -> dict[tuple[str, str], list[set[str]]]:
    """Bind a scalar endpoint edit to the variable sweep visible at the anchor."""
    profiles: dict[tuple[str, str], list[set[str]]] = {}
    value_sets = [values for values in _dimension_value_sets(anchor_line) if len(values) >= 4]
    for change in changes:
        old, new = change["old"], change["new"]
        if not (
            re.fullmatch(r"[-+]?\d+(?:\.\d+)?", old)
            and re.fullmatch(r"[-+]?\d+(?:\.\d+)?", new)
        ):
            continue
        matching = [values for values in value_sets if old in values]
        if matching:
            profiles[(old, new)] = matching
    return profiles


def _comparative_summary_change(line: str, derived: list[dict[str, str]]) -> tuple[str, dict[str, str]] | None:
    primary = next((change for change in derived if change.get("kind") == "derived_macro"), None)
    if primary is None or not SUMMARY_RE.search(line):
        return None
    old_value = _decimal(primary["old"])
    new_value = _decimal(primary["new"])
    if old_value is None or new_value is None:
        return None
    delta = new_value - old_value
    pattern = re.compile(r"(?P<left>\d+\.\d+)(?P<middle>\$?\s+vs\.?\\?\s*\$?\s*\d+\.\d+[^;.!?]{0,50}\b(?:year|years|horizon)\b)", re.I)
    matches = list(pattern.finditer(line))
    if not matches:
        return None
    match = matches[0]
    left = _decimal(match.group("left"))
    if left is None:
        return None
    precision = len(match.group("left").partition(".")[2])
    quantum = Decimal(1).scaleb(-precision)
    replacement = str((left + delta).quantize(quantum, rounding=ROUND_HALF_UP))
    updated = line[:match.start("left")] + replacement + line[match.end("left"):]
    return updated, {"old": match.group("left"), "new": replacement, "kind": "derived_comparative_macro"}


def _context(lines: list[str], index: int) -> str:
    nearby = [lines[pos].strip() for pos in range(max(0, index - 1), min(len(lines), index + 2)) if lines[pos].strip()]
    return "\n".join(nearby)[:3000]


def _scope_context(lines: list[str], index: int) -> str:
    owner_lines: list[str] = []
    marker = re.compile(r"\\(?:section|subsection|subsubsection|caption|label)\b")
    for pos in range(index - 1, max(-1, index - 120), -1):
        line = lines[pos].strip()
        if line and marker.search(line):
            owner_lines.append(line)
            if len(owner_lines) == 2:
                break
    return "\n".join(reversed(owner_lines))[:800]


def _nearest_condition_scope(lines: list[str], index: int) -> str:
    marker = re.compile(r"\\(?:section|subsection|subsubsection|caption|label)\b")
    for pos in range(index - 1, max(-1, index - 120), -1):
        line = lines[pos].strip()
        if line and marker.search(line) and _condition_signatures(line):
            return line
    return ""


def _inside_numeric_table(lines: list[str], index: int) -> bool:
    depth = 0
    for line in lines[:index + 1]:
        if BEGIN_TABLE_RE.search(line):
            depth += 1
        if END_TABLE_RE.search(line):
            depth = max(0, depth - 1)
    return depth > 0


def _preview(value: Any, limit: int = 700) -> Any:
    if not isinstance(value, str) or len(value) <= limit:
        return value
    return value[:limit].rstrip() + "..."


def _review_view(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "candidate_id": row["candidate_id"],
        "path": row["path"],
        "line": row["line"],
        "old_fragment": _preview(row["old_fragment"]),
        "default_new": _preview(row["default_new"]),
        "matched_changes": row["matched_changes"],
        "signature_hits": row["signature_hits"],
        "variable_hits": row["variable_hits"],
        "scope_context": _preview(row["scope_context"], 400),
        "reason": row["reason"],
    }


def _literal_pattern(value: str) -> re.Pattern[str]:
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", value):
        if "." in value:
            return re.compile(rf"(?<![0-9.]){re.escape(value)}(?![0-9])")
        return re.compile(rf"(?<![0-9.]){re.escape(value)}(?![0-9]|\.[0-9])")
    return re.compile(re.escape(value))


def _replace_table_points(line: str, change: dict[str, str]) -> tuple[str, bool]:
    old, new = change["old"], change["new"]
    if "&" not in line or not re.fullmatch(r"[-+]?\d+(?:\.\d+)?", old):
        return line, False
    parts = re.split(r"(&)", line)
    changed = False
    for index in range(0, len(parts), 2):
        point = _point(parts[index])
        if point is None or point[0] != old:
            continue
        match = NUMBER_RE.search(parts[index])
        if match is None:
            continue
        parts[index] = parts[index][:match.start()] + new + parts[index][match.end():]
        changed = True
    return "".join(parts), changed


def _replacement(line: str, changes: list[dict[str, str]]) -> tuple[str, list[dict[str, str]]]:
    updated = line
    matched = []
    for change in changes:
        table_updated, point_changed = _replace_table_points(updated, change)
        if point_changed:
            updated = table_updated
            matched.append(change)
            continue
        if "&" in updated and re.fullmatch(r"[-+]?\d+(?:\.\d+)?", change["old"]):
            continue
        pattern = _literal_pattern(change["old"])
        if pattern.search(updated):
            updated = pattern.sub(lambda _: change["new"], updated)
            matched.append(change)
    return updated, matched


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    repo = args.repo_root.resolve(strict=True)
    plan_path = args.plan.resolve(strict=True)
    receipt_path = args.receipt.resolve()
    _outside_repo(plan_path, repo, "plan")
    _outside_repo(receipt_path, repo, "receipt")
    _clean(repo)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if not isinstance(plan, dict):
        raise ValueError("plan must be a JSON object")
    anchor_file = str(plan.get("anchor_file", ""))
    anchor_fragment = str(plan.get("anchor_fragment", ""))
    direct = plan.get("changes")
    if not anchor_file or not isinstance(direct, list) or not direct:
        raise ValueError("plan requires anchor_file and a non-empty changes list")
    changes: list[dict[str, str]] = []
    for item in direct:
        if not isinstance(item, dict):
            raise ValueError("every change must be an object")
        old, new = str(item.get("old", "")), str(item.get("new", ""))
        if not old or not new or old == new:
            raise ValueError("every change requires distinct non-empty old and new literals")
        changes.append({"old": old, "new": new, "kind": str(item.get("kind", "direct"))})
    fact = plan.get("fact") if isinstance(plan.get("fact"), dict) else {}
    nested_signature_terms = fact.get("signature_terms", [])
    if not isinstance(nested_signature_terms, list):
        nested_signature_terms = []
    signature_text = " ".join(
        [str(fact.get("owner", "")), str(fact.get("predicate", ""))]
        + [str(term) for term in nested_signature_terms if isinstance(term, str)]
        + [str(term) for term in plan.get("signature_terms", []) if isinstance(term, str)]
    )
    anchor_path = repo / anchor_file
    if not anchor_path.is_file():
        raise ValueError(f"anchor file does not exist: {anchor_file}")
    anchor_lines = anchor_path.read_text(encoding="utf-8").splitlines()
    anchor_index = _anchor_index(anchor_lines, anchor_fragment, changes, signature_text)
    derived = _derive_table_means(anchor_lines, anchor_index, changes)
    all_changes = changes + [item for item in derived if item not in changes]
    component_changes = _derive_component_changes(changes)
    component_anchor_values = {
        value
        for change in changes
        if len(NUMBER_RE.findall(change["old"])) >= 4
        for value in NUMBER_RE.findall(change["old"])
    }
    sweep_changes = _anchor_sweep_changes(anchor_lines[anchor_index], changes)

    signature_tokens = _tokens(signature_text)
    anchor_line_conditions = {
        signature for signature in _condition_signatures(anchor_lines[anchor_index])
        if _condition_family(signature) == "horizon"
    }
    explicit_conditions = (
        _condition_signatures(signature_text)
        | anchor_line_conditions
        | _condition_signatures(_nearest_condition_scope(anchor_lines, anchor_index))
    )
    desired_conditions = _condition_map(explicit_conditions)
    variable_signatures = _variable_signatures(anchor_lines[anchor_index])
    include_related_summaries = bool(derived or plan.get("include_related_summaries"))
    source_lines: dict[str, list[str]] = {}
    for path in _tracked_sources(repo):
        try:
            source_lines[path] = (repo / path).read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            continue

    linked_direct_paths = {anchor_file}
    for path, lines in source_lines.items():
        for index, line in enumerate(lines):
            if not any(_literal_pattern(change["old"]).search(line) for change in changes):
                continue
            combined_context = line + "\n" + _scope_context(lines, index)
            signature_hits = signature_tokens & _tokens(combined_context)
            candidate_conditions = _condition_map(_condition_signatures(combined_context))
            line_conditions = _condition_map(_condition_signatures(line))
            condition_hits = any(
                signatures & candidate_conditions.get(family, set())
                for family, signatures in desired_conditions.items()
            )
            condition_conflict = _has_condition_conflict(
                desired_conditions, line_conditions, candidate_conditions
            )
            if not condition_conflict and (len(signature_hits) >= 2 or condition_hits):
                linked_direct_paths.add(path)

    rows: list[dict[str, Any]] = []
    for path, lines in source_lines.items():
        for index, line in enumerate(lines):
            scope_context = _scope_context(lines, index)
            combined_context = line + "\n" + scope_context
            normalized_tokens = _tokens(combined_context)
            signature_hits = sorted(signature_tokens & normalized_tokens)
            candidate_conditions = _condition_map(_condition_signatures(combined_context))
            line_conditions = _condition_map(_condition_signatures(line))
            condition_hits = sorted(
                signature
                for family, signatures in desired_conditions.items()
                for signature in signatures & candidate_conditions.get(family, set())
            )
            condition_conflict = _has_condition_conflict(
                desired_conditions, line_conditions, candidate_conditions
            )
            compact_line = _compact(line)
            variable_hits = sorted(signature for signature in variable_signatures if signature in compact_line)
            is_anchor = path == anchor_file and index == anchor_index
            related_summary = bool(
                include_related_summaries
                and SUMMARY_RE.search(combined_context)
                and (
                    path in linked_direct_paths
                    or len(signature_hits) >= 2
                    or bool(condition_hits)
                )
            )
            ordinary_changes = [
                change for change in all_changes
                if not (
                    change.get("kind") == "direct"
                    and (change["old"], change["new"]) in sweep_changes
                )
            ]
            updated, matched = _replacement(line, ordinary_changes)
            for change in changes:
                profiles = sweep_changes.get((change["old"], change["new"]), [])
                if not profiles:
                    continue
                same_sweep = bool(
                    variable_hits
                    and any(
                        _same_sweep_candidate(lines, index, values, change["old"])
                        for values in profiles
                    )
                )
                if is_anchor or same_sweep:
                    updated, sweep_matched = _replacement(updated, [change])
                    matched.extend(sweep_matched)
            for component in component_changes:
                if (
                    variable_hits
                    and _literal_pattern(component["old"]).search(updated)
                    and _same_sweep_candidate(lines, index, component_anchor_values, component["old"])
                ):
                    updated, component_matched = _replacement(updated, [component])
                    matched.extend(component_matched)
            if related_summary and not matched:
                comparative = _comparative_summary_change(line, derived)
                if comparative is not None:
                    updated, comparative_change = comparative
                    matched.append(comparative_change)
            if not matched:
                continue
            matched_kinds = {str(change.get("kind", "")) for change in matched}
            derived_match_count = sum(change.get("kind") == "derived_macro" for change in matched)
            aggregate_vector = bool(
                include_related_summaries
                and _inside_numeric_table(lines, index)
                and "&" in line
                and derived_match_count >= 2
                and (bool(condition_hits) or not desired_conditions)
                and not condition_conflict
            )
            if matched_kinds and matched_kinds <= {"derived_macro"} and not (related_summary or aggregate_vector):
                continue
            repeated_direct = sum(len(_literal_pattern(change["old"]).findall(line)) for change in changes) >= 2
            if not (is_anchor or related_summary or signature_hits or variable_hits or repeated_direct or len(matched) >= 2):
                continue
            default_new = updated if updated != line else None
            direct_match = "direct" in matched_kinds
            base_automatic = bool(default_new is not None and (
                is_anchor
                or "derived_component" in matched_kinds
                or "derived_comparative_macro" in matched_kinds
                or len(matched) >= 2
                or (related_summary and "derived_macro" in matched_kinds)
                or aggregate_vector
                or (direct_match and len(signature_hits) >= 2)
                or (direct_match and bool(variable_hits))
            ))
            condition_mismatch = bool(not is_anchor and explicit_conditions and condition_conflict)
            automatic = base_automatic and not condition_mismatch
            recommended = "preserve" if condition_mismatch else "update" if automatic else "review"
            rows.append({
                "candidate_id": _candidate_id(path, index + 1, line),
                "path": path,
                "line": index + 1,
                "old_fragment": line,
                "default_new": default_new,
                "matched_changes": matched,
                "signature_hits": signature_hits,
                "condition_hits": condition_hits,
                "variable_hits": variable_hits,
                "context": _context(lines, index),
                "scope_context": scope_context,
                "recommended": recommended,
                "decision_required": recommended == "review",
                "reason": (
                    "anchor row" if is_anchor
                    else "different enclosing experiment condition" if condition_mismatch
                    else "linked aggregate summary" if (related_summary or aggregate_vector) and default_new is not None
                    else "aggregate candidate needs a metric-specific replacement" if related_summary
                    else "same-literal fact candidate"
                ),
            })
    if not any(row["recommended"] == "update" for row in rows):
        raise ValueError("controller did not recover the anchor row")
    rows.sort(key=lambda row: (row["path"], row["line"]))
    receipt = {
        "schema_version": "gcs-numeric-receipt/v1",
        "repo": str(repo),
        "plan": plan,
        "direct_changes": changes,
        "derived_changes": derived,
        "component_changes": component_changes,
        "search_complete": True,
        "closure_complete": False,
        "rows": rows,
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "status": "prepared",
        "receipt": str(receipt_path),
        "derived_changes": derived,
        "automatic_update_count": sum(row["recommended"] == "update" for row in rows),
        "preserve_count": sum(row["recommended"] == "preserve" for row in rows),
        "review_candidates": [_review_view(row) for row in rows if row["decision_required"]],
    }


def apply(args: argparse.Namespace) -> dict[str, Any]:
    repo = args.repo_root.resolve(strict=True)
    receipt_path = args.receipt.resolve(strict=True)
    decisions_path = args.decisions.resolve(strict=True) if args.decisions else None
    _outside_repo(receipt_path, repo, "receipt")
    if decisions_path is not None:
        _outside_repo(decisions_path, repo, "decisions")
    _clean(repo)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    decisions = json.loads(decisions_path.read_text(encoding="utf-8")) if decisions_path else {}
    if receipt.get("repo") != str(repo) or not isinstance(decisions, dict):
        raise ValueError("receipt repository mismatch or decisions is not an object")
    by_path: dict[str, str] = {}
    updated_ids: list[str] = []
    for row in receipt.get("rows", []):
        candidate_id = str(row["candidate_id"])
        choice: Any = decisions.get(candidate_id)
        if row.get("recommended") == "update" and choice is None:
            choice = "update"
        if row.get("recommended") == "preserve" and choice is None:
            choice = "preserve"
        if choice is None:
            raise ValueError(f"candidate {candidate_id} requires an explicit update or preserve decision")
        if isinstance(choice, dict):
            decision = choice.get("decision")
            supplied_new = choice.get("new_fragment")
        else:
            decision = choice
            supplied_new = None
        if decision == "preserve":
            row["decision"] = "preserve"
            continue
        if decision != "update":
            raise ValueError(f"candidate {candidate_id} decision must be update or preserve")
        new = supplied_new or row.get("default_new")
        old = str(row["old_fragment"])
        if not isinstance(new, str) or not new or new == old:
            raise ValueError(f"candidate {candidate_id} requires a non-empty new_fragment")
        path = str(row["path"])
        current = by_path.get(path, _git(repo, "show", f"HEAD:{path}"))
        if current.count(old) != 1:
            raise ValueError(f"candidate fragment is not unique in {path}: {candidate_id}")
        by_path[path] = current.replace(old, new, 1)
        row["decision"] = "update"
        row["new_fragment"] = new
        updated_ids.append(candidate_id)
    if not by_path:
        raise ValueError("receipt decisions contain no updates")
    for path, content in by_path.items():
        (repo / path).write_text(content, encoding="utf-8")
    changed = set(_git(repo, "diff", "--name-only").splitlines())
    if changed != set(by_path):
        raise ValueError(f"changed paths do not match receipt: {sorted(changed)}")
    receipt["closure_complete"] = True
    receipt["applied_paths"] = sorted(by_path)
    receipt["updated_candidate_ids"] = updated_ids
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"status": "verified", "closure_allowed": True, "updated_paths": sorted(by_path), "updated_candidates": len(updated_ids)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--repo-root", required=True, type=Path)
    prep.add_argument("--plan", required=True, type=Path)
    prep.add_argument("--receipt", required=True, type=Path)
    app = sub.add_parser("apply")
    app.add_argument("--repo-root", required=True, type=Path)
    app.add_argument("--receipt", required=True, type=Path)
    app.add_argument("--decisions", type=Path)
    args = parser.parse_args()
    try:
        result = prepare(args) if args.command == "prepare" else apply(args)
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
