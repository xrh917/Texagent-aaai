#!/usr/bin/env python3
"""Emit a compact, deterministic inventory for an object-sync ledger."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

SUMMARY_ZONE_NAMES = {"abstract", "introduction", "conclusion", "conclusions", "discussion"}
SECTION_RE = re.compile(r"\\(?:sub)*section\*?\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
STRUCTURAL_MACROS = {"section", "subsection", "subsubsection", "label", "textbf", "textit"}


def _git(repo_root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo_root), *args],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "git command failed")
    return result.stdout


def _source_text(repo_root: Path, path: str, revision: str | None) -> str:
    if revision is None:
        return (repo_root / path).read_text(encoding="utf-8")
    return _git(repo_root, "show", f"{revision}:{path}")


def _concept_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()


def _contains_concept(text: str, concept: str) -> bool:
    text_key = f" {_concept_key(text)} "
    concept_key = f" {_concept_key(concept)} "
    return bool(concept_key.strip()) and concept_key in text_key


def _describes_changed_scope(text: str) -> bool:
    tokens = _concept_key(text).split()
    action_stems = ("support", "enabl", "expand", "highlight", "describ", "introduc")
    scope_stems = (
        "applic",
        "direction",
        "emerg",
        "frontier",
        "future",
        "opportunit",
        "paradigm",
        "potential",
        "scope",
    )
    return any(token.startswith(action_stems) for token in tokens) and any(
        token.startswith(scope_stems) for token in tokens
    )


def _opening_replacement_hint(fragment: str, introduced: list[str]) -> str | None:
    if not introduced:
        return None
    match = re.fullmatch(
        r"(?P<lead>.+?) of (?P<subject>\\[A-Za-z@]+(?:\{\})?) is (?P<tail>.+)",
        fragment,
    )
    if not match:
        return None
    concept = introduced[0].strip().casefold()
    determiner = "these" if concept.endswith("s") else "this"
    return (
        f"{match.group('lead')} behind {determiner} {concept} of "
        f"{match.group('subject')} is {match.group('tail')}"
    )


def _visible_line(line: str) -> str:
    match = re.search(r"(?<!\\)%", line)
    return line[: match.start()] if match else line


def _sentences(line: str) -> list[str]:
    visible = _visible_line(line).strip()
    if not visible:
        return []
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", visible) if part.strip()]


def _zones(lines: list[str]) -> list[str | None]:
    result: list[str | None] = []
    current: str | None = None
    in_abstract = False
    for line in lines:
        lowered = line.casefold()
        if "\\begin{abstract}" in lowered:
            in_abstract = True
            current = "abstract"
        match = SECTION_RE.search(line)
        if match and not in_abstract:
            title = _concept_key(match.group(1))
            current = next((name for name in SUMMARY_ZONE_NAMES if title.startswith(name)), None)
        result.append(current)
        if "\\end{abstract}" in lowered:
            in_abstract = False
            current = None
    return result


def _nearby_label(lines: list[str], index: int) -> str | None:
    for nearby in range(index, min(len(lines), index + 4)):
        match = re.search(r"\\label\s*\{([^{}]+)\}", lines[nearby])
        if match:
            return match.group(1)
        if nearby > index and SECTION_RE.search(lines[nearby]):
            break
    return None


def _detected_kind(
    lines: list[str],
    zones: list[str | None],
    line_index: int,
    object_id: str,
) -> str:
    raw = lines[line_index]
    if raw.lstrip().startswith("%"):
        return "comment"
    if SECTION_RE.search(raw):
        return "title" if _nearby_label(lines, line_index) == object_id else "sibling_title"
    if "\\pageref" in raw or "\\tableofcontents" in raw:
        return "toc_pointer"
    if zones[line_index] in SUMMARY_ZONE_NAMES:
        return "summary"
    return "body_mention"


def _candidate_id(path: str, line: int, sentence: int, role: str, fragment: str) -> str:
    raw = f"{path}\0{line}\0{sentence}\0{role}\0{fragment}".encode()
    return hashlib.sha256(raw).hexdigest()[:20]


def discover_object_candidates(
    repo_root: Path,
    *,
    object_id: str,
    removed: list[str],
    introduced: list[str],
    requested_carriers: list[str],
    revision: str | None = "HEAD",
) -> list[dict[str, Any]]:
    paths = [line for line in _git(repo_root, "ls-files", "--", "*.tex").splitlines() if line]
    documents: list[tuple[str, list[str], list[str | None]]] = []
    target_subject_markers: set[str] = set()
    for path in paths:
        lines = _source_text(repo_root, path, revision).splitlines()
        zones = _zones(lines)
        documents.append((path, lines, zones))
        for label_index, line in enumerate(lines):
            if not re.search(r"\\label\s*\{" + re.escape(object_id) + r"\}", line):
                continue
            for title_index in range(label_index, max(-1, label_index - 5), -1):
                if not SECTION_RE.search(lines[title_index]):
                    continue
                for macro in re.findall(r"\\([A-Za-z@]+)", lines[title_index]):
                    if macro not in STRUCTURAL_MACROS:
                        target_subject_markers.add("\\" + macro)
                break
    candidates: dict[tuple[str, int, int], dict[str, Any]] = {}
    requested = set(requested_carriers)
    ref_re = re.compile(r"\\(?:auto|page|[Cc])?ref\s*\{" + re.escape(object_id) + r"\}")

    def add(
        path: str,
        lines: list[str],
        zones: list[str | None],
        line_index: int,
        sentence_index: int,
        fragment: str,
        role: str,
        required_decision: str | None = None,
        required_transition: str | None = None,
    ) -> None:
        key = (path, line_index, sentence_index)
        priority = {
            "summary_zone_opening": 0,
            "summary_subject_mention": 1,
            "semantic_match": 2,
            "target_reference": 3,
            "target_body_scope": 4,
            "target_opening": 5,
            "target_title": 6,
        }
        existing = candidates.get(key)
        if existing and priority[existing["role"]] > priority[role]:
            return
        kind = _detected_kind(lines, zones, line_index, object_id)
        candidate = {
            "candidate_id": _candidate_id(path, line_index + 1, sentence_index, role, fragment),
            "path": path,
            "line": line_index + 1,
            "sentence": sentence_index,
            "detected_kind": kind,
            "role": role,
            "source_fragment": fragment,
            "preview": fragment if len(fragment) <= 360 else fragment[:357] + "...",
        }
        if required_decision:
            candidate["required_decision"] = required_decision
        if required_transition:
            candidate["required_transition"] = required_transition
        candidates[key] = candidate

    for path, lines, zones in documents:
        target_label_lines = [
            index
            for index, line in enumerate(lines)
            if re.search(r"\\label\s*\{" + re.escape(object_id) + r"\}", line)
        ]
        for label_index in target_label_lines:
            for title_index in range(label_index, max(-1, label_index - 5), -1):
                if SECTION_RE.search(lines[title_index]):
                    title_fragment = lines[title_index].strip()
                    comment_authorized = "comment" in requested or not lines[title_index].lstrip().startswith("%")
                    add(
                        path,
                        lines,
                        zones,
                        title_index,
                        0,
                        title_fragment,
                        "target_title",
                        "update" if comment_authorized else None,
                        "replace" if comment_authorized else None,
                    )
                    break
            if requested.intersection({"body_mention", "summary"}):
                for opening_index in range(label_index + 1, len(lines)):
                    if SECTION_RE.search(lines[opening_index]):
                        break
                    sentence_parts = _sentences(lines[opening_index])
                    if not sentence_parts:
                        continue
                    opening = sentence_parts[0]
                    if opening.startswith(("\\begin", "\\end", "\\label", "\\input", "\\include")):
                        continue
                    has_introduced = any(_contains_concept(opening, value) for value in introduced)
                    add(
                        path,
                        lines,
                        zones,
                        opening_index,
                        0,
                        opening,
                        "target_opening",
                        None if has_introduced else "update",
                        None if has_introduced else "make_explicit",
                    )
                    if not has_introduced:
                        key = (path, opening_index, 0)
                        hint = _opening_replacement_hint(opening, introduced)
                        if hint:
                            candidates[key]["replacement_hint"] = hint
                    break
                for body_index in range(label_index + 1, len(lines)):
                    if SECTION_RE.search(lines[body_index]):
                        break
                    for sentence_index, fragment in enumerate(_sentences(lines[body_index])):
                        has_introduced = any(_contains_concept(fragment, value) for value in introduced)
                        if not _describes_changed_scope(fragment) or has_introduced:
                            continue
                        add(
                            path,
                            lines,
                            zones,
                            body_index,
                            sentence_index,
                            fragment,
                            "target_body_scope",
                            "update",
                            "replace",
                        )

        if "summary" in requested:
            seen_zones: set[str] = set()
            for line_index, zone in enumerate(zones):
                if zone not in SUMMARY_ZONE_NAMES:
                    continue
                sentence_parts = _sentences(lines[line_index])
                if not sentence_parts or SECTION_RE.search(lines[line_index]):
                    continue
                for sentence_index, fragment in enumerate(sentence_parts):
                    if fragment.startswith(("\\begin", "\\end", "\\label", "\\input", "\\include")):
                        continue
                    if zone not in seen_zones:
                        add(
                            path,
                            lines,
                            zones,
                            line_index,
                            sentence_index,
                            fragment,
                            "summary_zone_opening",
                        )
                        seen_zones.add(zone)
                    if (
                        zone in {"conclusion", "conclusions", "discussion"}
                        and target_subject_markers
                        and any(marker in fragment for marker in target_subject_markers)
                    ):
                        has_introduced = any(_contains_concept(fragment, value) for value in introduced)
                        requires_update = _describes_changed_scope(fragment) and not has_introduced
                        add(
                            path,
                            lines,
                            zones,
                            line_index,
                            sentence_index,
                            fragment,
                            "summary_subject_mention",
                            "update" if requires_update else None,
                            "replace" if requires_update else None,
                        )

        for line_index, line in enumerate(lines):
            sentence_parts = _sentences(line)
            if line.lstrip().startswith("%"):
                sentence_parts = [line.strip()]
            for sentence_index, fragment in enumerate(sentence_parts):
                if ref_re.search(fragment):
                    stale = any(_contains_concept(fragment, value) for value in removed)
                    has_introduced = any(_contains_concept(fragment, value) for value in introduced)
                    requires_update = stale or (_describes_changed_scope(fragment) and not has_introduced)
                    add(
                        path,
                        lines,
                        zones,
                        line_index,
                        sentence_index,
                        fragment,
                        "target_reference",
                        "update" if requires_update else None,
                        "replace" if requires_update else None,
                    )
                elif any(_contains_concept(fragment, value) for value in removed):
                    add(path, lines, zones, line_index, sentence_index, fragment, "semantic_match")

    return sorted(candidates.values(), key=lambda item: (item["path"], item["line"], item["sentence"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--object-id", required=True)
    parser.add_argument("--removed", action="append", default=[])
    parser.add_argument("--introduced", action="append", default=[])
    parser.add_argument("--requested-carrier", action="append", default=[])
    parser.add_argument("--base", default="HEAD")
    args = parser.parse_args()
    candidates = discover_object_candidates(
        args.repo_root.resolve(strict=True),
        object_id=args.object_id,
        removed=args.removed,
        introduced=args.introduced,
        requested_carriers=args.requested_carrier,
        revision=args.base,
    )
    public = [{key: value for key, value in item.items() if key != "source_fragment"} for item in candidates]
    print(json.dumps({"candidate_count": len(public), "candidates": public}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
