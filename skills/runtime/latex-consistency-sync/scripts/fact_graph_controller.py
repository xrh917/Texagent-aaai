#!/usr/bin/env python3
"""Build, decide, apply, and verify a bounded LaTeX fact-carrier graph."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any


SOURCE_SUFFIXES = {".tex", ".bib", ".sty", ".cls"}
GENERATED_SUFFIXES = {".aux", ".bbl", ".blg", ".fdb_latexmk", ".fls", ".log", ".out", ".toc"}
SECTION_RE = re.compile(
    r"\\(?P<command>part|chapter|section|subsection|subsubsection|paragraph)\*?\s*\{(?P<title>.*)\}"
)
LABEL_RE = re.compile(r"\\label\s*\{([^{}]+)\}")
REF_RE = re.compile(r"\\(?:auto|page|name|[Cc])?ref\s*\{([^{}]+)\}")
CITE_RE = re.compile(
    r"\\(?:cite|citep|citet|citealp|parencite|textcite|autocite)(?:\[[^]]*\])?\s*\{([^{}]+)\}"
)
MACRO_DEF_RE = re.compile(r"\\(?:newcommand|renewcommand|providecommand|def)\*?\s*\{?\\([A-Za-z@]+)")
MACRO_USE_RE = re.compile(r"\\([A-Za-z@]+)")
BIB_ENTRY_RE = re.compile(r"^\s*@\w+\s*\{\s*([^,\s]+)")
LEVELS = {"part": 0, "chapter": 1, "section": 2, "subsection": 3, "subsubsection": 4, "paragraph": 5}
SUMMARY_NAMES = {"abstract", "introduction", "discussion", "conclusion", "conclusions", "summary"}
RELATION_CUE_RE = re.compile(
    r"\b(?:application|describe|detail|expand|future|introduc|purpose|role|support|use)\w*\b",
    re.I,
)
IGNORED_MACROS = {
    "begin", "end", "label", "ref", "cref", "Cref", "pageref", "section",
    "subsection", "subsubsection", "paragraph", "caption", "textbf", "textit",
    "cite", "citep", "citet", "includegraphics", "item",
}
REQUESTED_CARRIERS = {
    "title", "exact_mentions", "linked_references", "target_body", "summaries"
}
STOP_WORDS = {
    "a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "of", "on", "or", "the", "to", "with"
}


class ControllerError(RuntimeError):
    pass


@dataclass
class Carrier:
    path: str
    line: int
    text: str
    kind: str
    scope_title: str = ""
    scope_label: str = ""
    heading_level: int | None = None
    heading_label: str = ""
    labels: list[str] = field(default_factory=list)
    refs: list[str] = field(default_factory=list)
    cites: list[str] = field(default_factory=list)
    macro_defs: list[str] = field(default_factory=list)
    macro_uses: list[str] = field(default_factory=list)
    bib_key: str = ""


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], check=False, capture_output=True, text=True
    )
    if result.returncode:
        raise ControllerError(result.stderr.strip() or "git command failed")
    return result.stdout


def _source_paths(repo: Path) -> list[str]:
    paths = []
    for raw in _git(repo, "ls-files").splitlines():
        path = PurePosixPath(raw)
        if path.suffix.lower() not in SOURCE_SUFFIXES or path.suffix.lower() in GENERATED_SUFFIXES:
            continue
        if any(part.startswith(".") and part != "." for part in path.parts):
            continue
        paths.append(raw)
    return sorted(paths)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _compact(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _visible(text: str) -> str:
    value = re.sub(r"\\[A-Za-z@]+\*?", " ", text)
    value = re.sub(r"[{}$~_^]", " ", value)
    return _compact(value).casefold()


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", _visible(text))
        if len(token) >= 3 and token not in STOP_WORDS
    }


def _semantic_delta(changes: list[dict[str, str]]) -> dict[str, list[str]]:
    old_tokens = set().union(*(_tokens(change["old"]) for change in changes))
    new_tokens = set().union(*(_tokens(change["new"]) for change in changes))
    return {
        "removed": sorted(old_tokens - new_tokens),
        "introduced": sorted(new_tokens - old_tokens),
    }


def _literal_pattern(value: str, kind: str) -> re.Pattern[str]:
    escaped = re.escape(value)
    if kind == "numeric":
        return re.compile(rf"(?<![A-Za-z0-9_.]){escaped}(?![A-Za-z0-9_.])")
    if re.fullmatch(r"\\[A-Za-z@]+", value):
        return re.compile(rf"{escaped}(?![A-Za-z@])")
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        return re.compile(rf"(?<![A-Za-z0-9_-]){escaped}(?![A-Za-z0-9_-])")
    return re.compile(escaped)


def _replace_literal(text: str, old: str, new: str, kind: str) -> tuple[str, int]:
    return _literal_pattern(old, kind).subn(lambda _: new, text)


def _carrier_kind(path: str, line: str) -> str:
    stripped = line.lstrip()
    if PurePosixPath(path).suffix.lower() == ".bib":
        if BIB_ENTRY_RE.search(line):
            return "bib_entry"
        return "bib_field"
    if stripped.startswith("%"):
        return "comment"
    if SECTION_RE.search(line):
        return "heading"
    if "\\caption" in line:
        return "caption"
    if MACRO_DEF_RE.search(line):
        return "macro_definition"
    if "&" in line or re.search(r"\\(?:top|mid|bottom)rule\b", line):
        return "table_row"
    if CITE_RE.search(line):
        return "citation_context"
    if REF_RE.search(line):
        return "reference_context"
    if LABEL_RE.search(line):
        return "label"
    return "prose"


def _index_repo(repo: Path) -> tuple[list[Carrier], dict[str, str]]:
    carriers: list[Carrier] = []
    hashes: dict[str, str] = {}
    for path in _source_paths(repo):
        text = (repo / path).read_text(encoding="utf-8")
        hashes[path] = _sha256(text)
        lines = text.splitlines()
        section_stack: list[tuple[int, str, str]] = []
        pending_heading: tuple[int, int] | None = None
        bib_key = ""
        file_carriers: list[Carrier] = []
        for index, line in enumerate(lines):
            heading = SECTION_RE.search(line)
            labels = LABEL_RE.findall(line)
            if heading:
                level = LEVELS[heading.group("command")]
                title = heading.group("title")
                section_stack = [item for item in section_stack if item[0] < level]
                section_stack.append((level, title, labels[0] if labels else ""))
            entry = BIB_ENTRY_RE.search(line)
            if entry:
                bib_key = entry.group(1)
            if labels and not heading and pending_heading and index - pending_heading[1] <= 3:
                stack_level, stack_title, _ = section_stack[-1]
                section_stack[-1] = (stack_level, stack_title, labels[0])
                heading_carrier = file_carriers[pending_heading[0]]
                heading_carrier.heading_label = labels[0]
                heading_carrier.scope_label = labels[0]
            scope_level, scope_title, scope_label = section_stack[-1] if section_stack else (None, "", "")
            carrier = Carrier(
                path=path,
                line=index + 1,
                text=line,
                kind=_carrier_kind(path, line),
                scope_title=scope_title,
                scope_label=scope_label,
                heading_level=scope_level if heading else None,
                heading_label=labels[0] if heading and labels else "",
                labels=labels,
                refs=[key for group in REF_RE.findall(line) for key in group.split(",")],
                cites=[key.strip() for group in CITE_RE.findall(line) for key in group.split(",")],
                macro_defs=MACRO_DEF_RE.findall(line),
                macro_uses=[name for name in MACRO_USE_RE.findall(line) if name not in IGNORED_MACROS],
                bib_key=bib_key if PurePosixPath(path).suffix.lower() == ".bib" else "",
            )
            file_carriers.append(carrier)
            if heading:
                pending_heading = (len(file_carriers) - 1, index)
        carriers.extend(file_carriers)
    return carriers, hashes


def _validate_plan(
    plan: dict[str, Any],
) -> tuple[str, list[dict[str, str]], dict[str, Any], dict[str, Any]]:
    kind = str(plan.get("kind", "auto")).strip().casefold()
    if kind not in {"auto", "numeric", "term", "title", "citation"}:
        raise ControllerError("plan.kind must be auto, numeric, term, title, or citation")
    raw_changes = plan.get("changes")
    if raw_changes is None:
        raw_changes = [{"old": plan.get("old"), "new": plan.get("new")}]
    if not isinstance(raw_changes, list) or not raw_changes:
        raise ControllerError("plan requires a non-empty changes list")
    changes: list[dict[str, str]] = []
    for raw in raw_changes:
        if not isinstance(raw, dict):
            raise ControllerError("every change must be an object")
        old, new = str(raw.get("old", "")), str(raw.get("new", ""))
        if not old or not new or old == new:
            raise ControllerError("every change requires distinct non-empty old and new values")
        change = {"old": old, "new": new}
        if change not in changes:
            changes.append(change)
    fact = plan.get("fact") if isinstance(plan.get("fact"), dict) else {}
    anchor = plan.get("anchor") if isinstance(plan.get("anchor"), dict) else {}
    anchor_file = str(anchor.get("file", ""))
    if anchor_file and (PurePosixPath(anchor_file).is_absolute() or ".." in PurePosixPath(anchor_file).parts):
        raise ControllerError("anchor.file must be repository-relative")
    requested = plan.get("requested_carriers", [])
    if not isinstance(requested, list) or any(value not in REQUESTED_CARRIERS for value in requested):
        raise ControllerError(f"requested_carriers must use: {sorted(REQUESTED_CARRIERS)}")
    if kind == "title" and "title" not in requested:
        raise ControllerError("title plans require requested_carriers including title")
    return kind, changes, fact, anchor


def _anchor_candidates(
    carriers: list[Carrier],
    kind: str,
    changes: list[dict[str, str]],
    fact: dict[str, Any],
    anchor: dict[str, Any],
) -> list[tuple[int, Carrier]]:
    anchor_file = str(anchor.get("file", ""))
    fragment = _compact(str(anchor.get("fragment", "")).strip(". "))
    requested_line = int(anchor.get("line", 0) or 0)
    fact_text = " ".join(
        [str(fact.get("owner", "")), str(fact.get("predicate", ""))]
        + [str(value) for value in fact.get("conditions", []) if isinstance(value, str)]
    )
    fact_tokens = _tokens(fact_text)
    patterns = [
        _literal_pattern(change["old"], "numeric" if kind == "numeric" else "term")
        for change in changes
    ]
    ranked: list[tuple[int, Carrier]] = []
    for carrier in carriers:
        if anchor_file and carrier.path != anchor_file:
            continue
        if requested_line and carrier.line != requested_line:
            continue
        compact_line = _compact(carrier.text)
        if fragment and fragment not in compact_line:
            continue
        if not any(pattern.search(carrier.text) for pattern in patterns):
            continue
        context = f"{carrier.text} {carrier.scope_title}"
        score = 100 if fragment else 0
        score += 50 if requested_line else 0
        score += 2 * len(fact_tokens & _tokens(context))
        score += 2 if carrier.kind in {"heading", "macro_definition", "bib_entry", "table_row"} else 0
        ranked.append((score, carrier))
    return sorted(ranked, key=lambda item: (-item[0], item[1].path, item[1].line))


def _candidate_id(carrier: Carrier, relation: str) -> str:
    raw = f"{carrier.path}\0{carrier.line}\0{relation}\0{carrier.text}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _summary_scope(carrier: Carrier) -> bool:
    title = _visible(carrier.scope_title)
    return any(title.startswith(name) for name in SUMMARY_NAMES)


def _substantive_prose(carrier: Carrier) -> bool:
    stripped = carrier.text.strip()
    return bool(stripped) and not re.match(
        r"^\\(?:begin|end|label|input|include|centering|vspace|hspace)\b", stripped
    )


def _change_excerpt(
    text: str,
    changes: list[dict[str, str]],
    kind: str,
    *,
    use_new: bool = False,
    limit: int = 280,
) -> str:
    if len(text) <= limit:
        return text
    match_kind = "numeric" if kind == "numeric" else "term"
    positions = []
    for change in changes:
        value = change["new"] if use_new else change["old"]
        match = _literal_pattern(value, match_kind).search(text)
        if match:
            positions.append(match.start())
    center = min(positions) if positions else 0
    start = max(0, center - limit // 3)
    end = min(len(text), start + limit)
    start = max(0, end - limit)
    return ("..." if start else "") + text[start:end] + ("..." if end < len(text) else "")


def _relation_spans(
    text: str,
    semantic_terms: list[str],
    limit: int = 190,
    maximum: int = 4,
) -> list[str]:
    matches: dict[int, tuple[int, re.Match[str]]] = {}
    for term in semantic_terms:
        stem = term[:5] if len(term) > 5 else term
        for match in re.finditer(rf"\b{re.escape(stem)}\w*\b", text, re.I):
            matches[match.start()] = (10, match)
    for match in RELATION_CUE_RE.finditer(text):
        score = 5 if match.group().casefold().startswith(("future", "support", "use")) else 2
        previous = matches.get(match.start())
        if previous is None or previous[0] < score:
            matches[match.start()] = (score, match)
    chosen = sorted(
        sorted(matches.values(), key=lambda item: (-item[0], item[1].start()))[:maximum],
        key=lambda item: item[1].start(),
    )
    spans: list[str] = []
    covered_until = -1
    for _, match in chosen:
        if match.start() < covered_until:
            continue
        start = max(0, match.start() - limit // 3)
        end = min(len(text), start + limit)
        start = max(0, end - limit)
        spans.append(("..." if start else "") + text[start:end] + ("..." if end < len(text) else ""))
        covered_until = end
    return spans


def _build_candidates(
    carriers: list[Carrier],
    anchor: Carrier,
    kind: str,
    changes: list[dict[str, str]],
    authorizations: dict[str, Any],
    requested_carriers: set[str],
) -> list[dict[str, Any]]:
    match_kind = "numeric" if kind == "numeric" else "term"
    patterns = [(_literal_pattern(change["old"], match_kind), change) for change in changes]
    anchor_tokens = _tokens(anchor.text + " " + anchor.scope_title)
    anchor_subject_macros = set(anchor.macro_uses) | set(anchor.macro_defs)
    anchor_label = anchor.heading_label or anchor.scope_label
    target_labels = {anchor_label} if anchor_label else set()
    if anchor.kind == "heading" and anchor.heading_level is not None:
        in_target = False
        for carrier in carriers:
            if carrier.path != anchor.path:
                continue
            if carrier.line == anchor.line:
                in_target = True
                continue
            if not in_target:
                continue
            if carrier.kind == "heading" and carrier.heading_level is not None and carrier.heading_level <= anchor.heading_level:
                break
            target_labels.update(carrier.labels)

    selected: dict[tuple[str, int], tuple[str, str]] = {(anchor.path, anchor.line): ("anchor", "update")}
    for carrier in carriers:
        key = (carrier.path, carrier.line)
        if key == (anchor.path, anchor.line):
            continue
        exact_old = any(pattern.search(carrier.text) for pattern, _ in patterns)
        relation = ""
        decision = "review"
        if exact_old:
            same_label = bool(anchor_label and (anchor_label in carrier.labels or carrier.heading_label == anchor_label))
            same_macro = bool(set(anchor.macro_defs) & (set(carrier.macro_defs) | set(carrier.macro_uses)))
            same_citation = bool(set(anchor.cites or ([anchor.bib_key] if anchor.bib_key else [])) & set(carrier.cites or ([carrier.bib_key] if carrier.bib_key else [])))
            if target_labels and set(carrier.refs) & target_labels:
                relation = "reference_edge"
            elif carrier.kind == "comment":
                if authorizations.get("comments") is True:
                    relation = "literal_only"
                else:
                    relation, decision = "protected_comment", "preserve"
            elif carrier.kind in {"bib_entry", "bib_field"} and kind != "citation" and authorizations.get("bibliography") is not True:
                relation, decision = "protected_bibliography", "preserve"
            elif (kind == "title" and same_label) or (anchor.kind == "macro_definition" and same_macro) or (kind == "citation" and same_citation):
                relation, decision = "exact_identity", "update"
            elif anchor.scope_label and carrier.scope_label == anchor.scope_label:
                relation = "same_scope_exact"
            else:
                relation = "literal_only"
        elif "linked_references" in requested_carriers and target_labels and set(carrier.refs) & target_labels:
            relation = "reference_edge"
        elif "target_body" in requested_carriers and anchor.kind == "heading" and carrier.path == anchor.path and carrier.scope_label == anchor_label:
            if carrier.kind in {"prose", "citation_context", "reference_context"} and _substantive_prose(carrier):
                relation = "target_scope"
        elif "summaries" in requested_carriers and anchor.kind == "heading" and _summary_scope(carrier):
            shared = anchor_tokens & _tokens(carrier.text)
            shared_macros = anchor_subject_macros & set(carrier.macro_uses)
            if len(shared) >= 2 or (shared_macros and RELATION_CUE_RE.search(carrier.text)):
                relation = "summary_similarity"
        if not relation:
            continue
        existing = selected.get(key)
        priority = {"anchor": 0, "exact_identity": 1, "protected_comment": 2, "protected_bibliography": 2, "reference_edge": 3, "target_scope": 4, "same_scope_exact": 5, "summary_similarity": 6, "literal_only": 7}
        if existing and priority[existing[0]] <= priority[relation]:
            continue
        selected[key] = (relation, decision)

    rows: list[dict[str, Any]] = []
    for carrier in carriers:
        relation_decision = selected.get((carrier.path, carrier.line))
        if not relation_decision:
            continue
        relation, decision = relation_decision
        semantic_role = (
            "target"
            if relation == "anchor"
            else "same_identity"
            if relation == "exact_identity"
            else "summary_of_target"
            if relation == "reference_edge" and RELATION_CUE_RE.search(carrier.text)
            else "pointer_to_target"
            if relation == "reference_edge"
            else "target_body"
            if relation == "target_scope"
            else "summary_candidate"
            if relation == "summary_similarity"
            else "protected"
            if relation in {"protected_comment", "protected_bibliography"}
            else "literal_candidate"
        )
        coverage_class = (
            "title"
            if relation == "anchor" and kind == "title"
            else "linked_references"
            if semantic_role == "summary_of_target"
            else "target_body"
            if semantic_role == "target_body"
            else "summaries"
            if semantic_role == "summary_candidate"
            else "exact_mentions"
        )
        default_new = carrier.text
        count = 0
        matched_changes = []
        for _, change in patterns:
            default_new, changed = _replace_literal(
                default_new, change["old"], change["new"], match_kind
            )
            if changed:
                count += changed
                matched_changes.append(change)
        rows.append(
            {
                "candidate_id": _candidate_id(carrier, relation),
                "path": carrier.path,
                "line": carrier.line,
                "carrier_kind": carrier.kind,
                "relation": relation,
                "semantic_role": semantic_role,
                "coverage_class": coverage_class,
                "scope": carrier.scope_label or carrier.scope_title,
                "old_fragment": carrier.text,
                "default_new": default_new if count else None,
                "matched_changes": matched_changes,
                "recommended": decision,
                "decision_required": decision == "review",
            }
        )
    rows.sort(key=lambda row: (row["path"], row["line"], row["candidate_id"]))
    return rows


def prepare(repo: Path, plan_path: Path, receipt_path: Path) -> dict[str, Any]:
    repo = repo.resolve()
    if repo in receipt_path.resolve().parents:
        raise ControllerError("receipt must be outside the repository")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    kind, changes, fact, anchor_spec = _validate_plan(plan)
    authorizations = plan.get("authorizations") if isinstance(plan.get("authorizations"), dict) else {}
    requested_carriers = set(plan.get("requested_carriers", []))
    carriers, hashes = _index_repo(repo)
    ranked = _anchor_candidates(carriers, kind, changes, fact, anchor_spec)
    if not ranked:
        raise ControllerError("no anchor candidate matches the plan")
    top_score = ranked[0][0]
    top = [carrier for score, carrier in ranked if score == top_score]
    if len(top) != 1:
        preview = [{"path": row.path, "line": row.line, "text": row.text[:180]} for row in top[:6]]
        raise ControllerError("anchor is ambiguous: " + json.dumps(preview, ensure_ascii=False))
    anchor = top[0]
    resolved_kind = kind
    if kind == "auto":
        resolved_kind = "title" if anchor.kind == "heading" else "citation" if anchor.kind in {"bib_entry", "bib_field", "citation_context"} else "numeric" if all(re.fullmatch(r"[-+]?\d+(?:\.\d+)?", change["old"]) for change in changes) else "term"
    rows = _build_candidates(
        carriers, anchor, resolved_kind, changes, authorizations, requested_carriers
    )
    review = [row for row in rows if row["decision_required"]]
    if len(review) > 40:
        raise ControllerError(f"review set too large ({len(review)}); strengthen the fact signature or anchor")
    receipt = {
        "schema_version": "gcs-fact-graph-receipt/v1",
        "repo": str(repo),
        "plan": plan,
        "resolved_kind": resolved_kind,
        "changes": changes,
        "semantic_delta": _semantic_delta(changes),
        "requested_carriers": sorted(requested_carriers),
        "anchor": {"path": anchor.path, "line": anchor.line, "text": anchor.text},
        "source_hashes": hashes,
        "search_complete": True,
        "rows": rows,
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    compact_review = [
        {
            "id": row["candidate_id"],
            "path": row["path"],
            "line": row["line"],
            "kind": row["carrier_kind"],
            "relation": row["relation"],
            "semantic_role": row["semantic_role"],
            "coverage_class": row["coverage_class"],
            "scope": row["scope"],
            "text": _change_excerpt(row["old_fragment"], row["matched_changes"], resolved_kind),
            "default_new": _change_excerpt(row["default_new"], row["matched_changes"], resolved_kind, use_new=True) if row["default_new"] else None,
            "matched_changes": row["matched_changes"],
            "evidence_spans": _relation_spans(
                row["old_fragment"],
                receipt["semantic_delta"]["removed"] + receipt["semantic_delta"]["introduced"],
            )
            if row["semantic_role"] in {"summary_of_target", "target_body", "summary_candidate"}
            else [],
            "edit_contract": (
                "preserve LaTeX, relation verbs, cardinality, and head nouns; replace only the changed predicate modifier"
                if row["semantic_role"] in {"summary_of_target", "target_body", "summary_candidate"}
                else "exact literal decision"
            ),
        }
        for row in review
    ]
    return {
        "status": "prepared",
        "receipt": str(receipt_path),
        "anchor": receipt["anchor"],
        "semantic_delta": receipt["semantic_delta"],
        "requested_carriers": receipt["requested_carriers"],
        "automatic_update_count": sum(row["recommended"] == "update" for row in rows),
        "automatic_preserve_count": sum(row["recommended"] == "preserve" for row in rows),
        "review_candidates": compact_review,
    }


def _load_decisions(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ControllerError("decisions must be a JSON object keyed by candidate ID")
    return payload


def _decision(value: Any) -> tuple[str, str | None, list[dict[str, str]]]:
    if isinstance(value, str) and value in {"update", "preserve"}:
        return str(value), None, []
    if isinstance(value, dict) and value.get("decision") in {"update", "preserve"}:
        fragment = value.get("new_fragment")
        if fragment is not None and (not isinstance(fragment, str) or "\n" in fragment):
            raise ControllerError("new_fragment must be one line")
        raw_replacements = value.get("replacements", [])
        if not isinstance(raw_replacements, list):
            raise ControllerError("replacements must be a list")
        replacements = []
        for raw in raw_replacements:
            if not isinstance(raw, dict):
                raise ControllerError("every replacement must be an object")
            old, new = raw.get("old"), raw.get("new")
            if not isinstance(old, str) or not isinstance(new, str) or not old or old == new:
                raise ControllerError("every replacement requires distinct non-empty old and new text")
            if "\n" in old or "\n" in new:
                raise ControllerError("replacement text must stay on one line")
            replacements.append({"old": old, "new": new})
        if fragment is not None and replacements:
            raise ControllerError("use new_fragment or replacements, not both")
        return str(value["decision"]), fragment, replacements
    raise ControllerError("each decision must be update, preserve, or a decision object")


def _atomic_write(path: Path, text: str) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def apply(repo: Path, receipt_path: Path, decisions_path: Path | None) -> dict[str, Any]:
    repo = repo.resolve()
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("schema_version") != "gcs-fact-graph-receipt/v1" or receipt.get("repo") != str(repo):
        raise ControllerError("receipt does not belong to this repository")
    decisions = _load_decisions(decisions_path)
    rows = receipt.get("rows", [])
    required_ids = {row["candidate_id"] for row in rows if row.get("decision_required")}
    if set(decisions) != required_ids:
        missing = sorted(required_ids - set(decisions))
        extra = sorted(set(decisions) - required_ids)
        raise ControllerError(f"decisions must cover exactly the review set; missing={missing}, extra={extra}")
    touched_paths = sorted({row["path"] for row in rows})
    preexisting_changes = sorted(
        line for line in _git(repo, "diff", "--name-only").splitlines() if line
    )
    if preexisting_changes:
        raise ControllerError(f"repository has pre-existing source changes: {preexisting_changes}")
    originals: dict[str, str] = {}
    for path in touched_paths:
        current = (repo / path).read_text(encoding="utf-8")
        originals[path] = current
        if _sha256(current) != receipt["source_hashes"][path]:
            raise ControllerError(f"source changed after prepare: {path}")
    resolved: list[dict[str, Any]] = []
    for row in rows:
        if row.get("decision_required"):
            action, custom, replacements = _decision(decisions[row["candidate_id"]])
        else:
            action, custom, replacements = str(row["recommended"]), None, []
        if action == "update":
            new_fragment = custom
            if replacements:
                new_fragment = row["old_fragment"]
                for replacement in replacements:
                    if new_fragment.count(replacement["old"]) != 1:
                        raise ControllerError(
                            f"replacement old text must occur exactly once: {row['candidate_id']}"
                        )
                    new_fragment = new_fragment.replace(
                        replacement["old"], replacement["new"], 1
                    )
            if new_fragment is None:
                new_fragment = row.get("default_new")
            if not isinstance(new_fragment, str) or new_fragment == row["old_fragment"]:
                raise ControllerError(f"update requires a concrete changed fragment: {row['candidate_id']}")
        else:
            new_fragment = row["old_fragment"]
        resolved.append(
            {
                **row,
                "decision": action,
                "new_fragment": new_fragment,
                "decision_replacements": replacements,
            }
        )
    for coverage in receipt.get("requested_carriers", []):
        if coverage in {"title", "exact_mentions"}:
            continue
        coverage_rows = [row for row in resolved if row.get("coverage_class") == coverage]
        if coverage_rows and not any(row["decision"] == "update" for row in coverage_rows):
            raise ControllerError(
                f"requested carrier class has candidates but no update: {coverage}"
            )
    by_path: dict[str, list[dict[str, Any]]] = {}
    for row in resolved:
        by_path.setdefault(row["path"], []).append(row)
    staged: dict[str, str] = {}
    for path, path_rows in by_path.items():
        source = originals[path]
        lines = source.splitlines(keepends=True)
        for row in sorted(path_rows, key=lambda item: item["line"], reverse=True):
            index = row["line"] - 1
            current = lines[index].rstrip("\r\n")
            if current != row["old_fragment"]:
                raise ControllerError(f"candidate line drifted: {row['candidate_id']}")
            if row["decision"] == "update":
                ending = lines[index][len(current):]
                lines[index] = row["new_fragment"] + ending
        staged[path] = "".join(lines)
    changed_expected = sorted(path for path, text in staged.items() if text != originals[path])
    if not changed_expected:
        raise ControllerError("apply produced no source diff")
    authorized = {row["path"] for row in resolved if row["decision"] == "update"}
    unauthorized = [path for path in changed_expected if path not in authorized]
    if unauthorized:
        raise ControllerError(f"unauthorized changed paths: {unauthorized}")
    written: list[str] = []
    try:
        for path in changed_expected:
            _atomic_write(repo / path, staged[path])
            written.append(path)
        changed = sorted(
            line for line in _git(repo, "diff", "--name-only").splitlines() if line
        )
        if changed != changed_expected:
            raise ControllerError(
                f"post-apply changed paths differ from authorization: {changed}"
            )
        for row in resolved:
            current = (repo / row["path"]).read_text(encoding="utf-8").splitlines()[row["line"] - 1]
            expected = row["new_fragment"] if row["decision"] == "update" else row["old_fragment"]
            if current != expected:
                raise ControllerError(f"post-apply verification failed: {row['candidate_id']}")
    except Exception:
        for path in written:
            _atomic_write(repo / path, originals[path])
        raise
    return {
        "status": "verified",
        "closure_allowed": True,
        "updated_candidates": sum(row["decision"] == "update" for row in resolved),
        "preserved_candidates": sum(row["decision"] == "preserve" for row in resolved),
        "updated_paths": changed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare_parser = sub.add_parser("prepare")
    prepare_parser.add_argument("--repo-root", required=True, type=Path)
    prepare_parser.add_argument("--plan", required=True, type=Path)
    prepare_parser.add_argument("--receipt", required=True, type=Path)
    apply_parser = sub.add_parser("apply")
    apply_parser.add_argument("--repo-root", required=True, type=Path)
    apply_parser.add_argument("--receipt", required=True, type=Path)
    apply_parser.add_argument("--decisions", type=Path)
    args = parser.parse_args()
    try:
        result = (
            prepare(args.repo_root, args.plan, args.receipt)
            if args.command == "prepare"
            else apply(args.repo_root, args.receipt, args.decisions)
        )
    except (ControllerError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
