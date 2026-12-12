#!/usr/bin/env python3
"""Prepare and apply a bounded linked-object synchronization receipt."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


SECTION_COMMANDS = (
    "part", "chapter", "section", "subsection", "subsubsection", "paragraph"
)
SECTION_RE = re.compile(
    r"\\(?:part|chapter|section|subsection|subsubsection|paragraph)\*?\s*\{([^{}]*)\}"
)
SECTION_CMD_RE = re.compile(
    r"\\(part|chapter|section|subsection|subsubsection|paragraph)\*?\s*\{"
)
LABEL_RE = re.compile(r"\\label\s*\{([^{}]+)\}")
REF_RE = re.compile(r"\\(?:auto|page|[Cc])?ref\s*\{([^{}]+)\}")
CARDINALITY_RE = re.compile(r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+", re.I)
RELATION_CUE_RE = re.compile(
    r"\b(?:apply|application|collect|create|curat|describe|detail|emerg|future|"
    r"pipeline|present|protocol|scope|select|support|use)\w*\b",
    re.I,
)
FRAMING_CUE_RE = re.compile(
    r"\b(?:(?:data\s+)?(?:collection|creation|curation)\s+(?:pipeline|process|protocol|workflow)|"
    r"pipeline|protocol)\b",
    re.I,
)
GENERIC_POINTER_RE = re.compile(
    r"\b(?:details?|description|discussion|breakdown)\b.{0,60}"
    r"\b(?:in|provided|available|found|see)\b|"
    r"\b(?:see|refer to)\b.{0,60}\b(?:details?|description|discussion|breakdown)\b",
    re.I,
)
HIGH_SIGNAL_NAMES = {"abstract", "conclusion", "dataset", "discussion", "intro", "introduction", "summary"}
FINAL_SUMMARY_NAMES = {"abstract", "conclusion", "conclusions", "discussion", "summary"}
TITLE_FRAMING_WORDS = {
    "advancing", "building", "enabling", "evaluating", "exploring", "learning",
    "studying", "toward", "towards", "understanding", "using",
}
TOPIC_STOP_WORDS = {
    "about", "after", "also", "and", "are", "been", "being", "below", "between",
    "from", "have", "into", "more", "only", "our", "that", "the", "their", "these",
    "this", "through", "uses", "using", "with", "within",
}
LATEX_TOKEN_RE = re.compile(r"\\\\[A-Za-z@]+|\\\\.")


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(repo), *args], check=False, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "git command failed")
    return result.stdout


def _tracked_tex(repo: Path) -> list[str]:
    return [line for line in _git(repo, "ls-files", "--", "*.tex").splitlines() if line]


def _candidate_id(path: str, line: int, kind: str, old: str) -> str:
    return hashlib.sha256(f"{path}\0{line}\0{kind}\0{old}".encode()).hexdigest()[:16]


def _sentences(line: str) -> list[str]:
    visible = line.strip() if line.lstrip().startswith("%") else line.split("%", 1)[0].strip()
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", visible) if part.strip()]


def _find_label(lines: list[str], heading_index: int) -> str:
    for index in range(heading_index, min(len(lines), heading_index + 5)):
        match = LABEL_RE.search(lines[index])
        if match:
            return match.group(1)
        if index > heading_index and SECTION_RE.search(lines[index]):
            break
    raise ValueError("target section has no nearby label")


def _find_parent_label(lines: list[str], heading_index: int) -> str:
    target_level = _section_level(lines[heading_index])
    if target_level is None:
        return ""
    for index in range(heading_index - 1, -1, -1):
        level = _section_level(lines[index])
        if level is None or level >= target_level:
            continue
        try:
            return _find_label(lines, index)
        except ValueError:
            return ""
    return ""


def _section_level(line: str) -> int | None:
    match = SECTION_CMD_RE.search(line)
    if not match:
        return None
    return {
        "part": -1,
        "chapter": 0,
        "section": 1,
        "subsection": 2,
        "subsubsection": 3,
        "paragraph": 4,
    }[match.group(1)]


def _section_end(lines: list[str], heading_index: int) -> int:
    level = _section_level(lines[heading_index])
    if level is None:
        return len(lines)
    for index in range(heading_index + 1, len(lines)):
        candidate_level = _section_level(lines[index])
        if candidate_level is not None and candidate_level <= level:
            return index
    return len(lines)


def _concept_stems(old_title: str, new_title: str) -> set[str]:
    def words(value: str) -> set[str]:
        visible = re.sub(r"\\[A-Za-z@]+(?:\{\})?", " ", value)
        return {word.casefold() for word in re.findall(r"[A-Za-z]{4,}", visible)}

    old_words, new_words = words(old_title), words(new_title)
    return {word[:5] for word in old_words ^ new_words}


def _entity_macros(old_title: str, new_title: str) -> set[str]:
    return set(re.findall(r"\\[A-Za-z@]+\{\}", old_title + " " + new_title))


def _topic_phrases(text: str) -> set[str]:
    visible = re.sub(r"\\[A-Za-z@]+(?:\{[^{}]*\}|\{\})?", " ", text)
    words = [
        word.casefold() for word in re.findall(r"[A-Za-z][A-Za-z-]{2,}", visible)
        if word.casefold() not in TOPIC_STOP_WORDS
    ]
    phrases: set[str] = set()
    for size in (2, 3):
        phrases.update(" ".join(words[index:index + size]) for index in range(len(words) - size + 1))
    return phrases


def _word_stems(text: str) -> set[str]:
    visible = re.sub(r"\\[A-Za-z@]+(?:\{[^{}]*\}|\{\})?", " ", text)
    return {
        word.casefold()[:6]
        for word in re.findall(r"[A-Za-z][A-Za-z-]{3,}", visible)
        if word.casefold() not in TOPIC_STOP_WORDS
    }


def _numbered_topics(text: str) -> list[str]:
    return [
        re.sub(r"[^a-z0-9]+", " ", match.group(1).casefold()).strip()
        for match in re.finditer(r"\\textbf\s*\{\s*\(\d+\)\s*([^{}.!?]+)", text)
        if len(re.findall(r"[A-Za-z]+", match.group(1))) >= 2
    ]


def _changed_title_words(old_title: str, new_title: str) -> set[str]:
    def words(value: str) -> set[str]:
        visible = re.sub(r"\\[A-Za-z@]+(?:\{\})?", " ", value)
        return {word.casefold() for word in re.findall(r"[A-Za-z]{3,}", visible)}

    return words(old_title) ^ words(new_title)


def _framed_title_core(old_title: str, new_title: str) -> tuple[str, str] | None:
    def words(value: str) -> list[str]:
        visible = re.sub(r"\\[A-Za-z@]+(?:\{\})?", " ", value)
        return re.findall(r"[A-Za-z][A-Za-z-]*", visible)

    old_words, new_words = words(old_title), words(new_title)
    if (
        len(old_words) < 3
        or len(new_words) < 3
        or old_words[0].casefold() != new_words[0].casefold()
        or old_words[0].casefold() not in TITLE_FRAMING_WORDS
    ):
        return None
    return " ".join(old_words[1:]), " ".join(new_words[1:])


def _replace_case_matched(pattern: re.Pattern[str], text: str, replacement: str) -> str:
    def repl(match: re.Match[str]) -> str:
        value = replacement.casefold() if match.group(0).islower() else replacement
        return value

    return pattern.sub(repl, text, count=1)


def _review_excerpt(text: str, old_title: str, new_title: str, limit: int = 105) -> str:
    if len(text) <= limit:
        return text
    old_words = {word.casefold() for word in re.findall(r"[A-Za-z]{4,}", old_title)}
    introduced = [
        word.casefold()
        for word in re.findall(r"[A-Za-z]{4,}", new_title)
        if word.casefold() not in old_words
    ]
    match = next(
        (
            re.search(rf"\b{re.escape(word)}[A-Za-z-]*\b", text, re.I)
            for word in introduced
            if re.search(rf"\b{re.escape(word)}[A-Za-z-]*\b", text, re.I)
        ),
        None,
    )
    center = match.start() if match else 0
    start = max(0, center - limit // 3)
    end = min(len(text), start + limit)
    start = max(0, end - limit)
    return ("..." if start else "") + text[start:end] + ("..." if end < len(text) else "")


def _structural_labels(lines: list[str], start: int, end: int) -> set[str]:
    labels: set[str] = set()
    for index in range(start, end):
        if _section_level(lines[index]) is None:
            continue
        for pos in range(index, min(end, index + 4)):
            match = LABEL_RE.search(lines[pos])
            if match:
                labels.add(match.group(1))
                break
            if pos > index and _section_level(lines[pos]) is not None:
                break
    return labels


def _source_shape(text: str) -> tuple[list[str], int, int]:
    return LATEX_TOKEN_RE.findall(text), text.count("{"), text.count("}")


def _canonical_title(value: str) -> str:
    while "\\\\" in value:
        value = value.replace("\\\\", "\\")
    return value


def _phrase_replacement(old: str, supplied: Any) -> str | None:
    if not isinstance(supplied, dict) or supplied.get("decision", "update") != "update":
        return None
    operations = supplied.get("replacements", supplied.get("replace"))
    if not isinstance(operations, list) or not operations:
        return None
    updated = old
    for operation in operations:
        if not isinstance(operation, dict):
            raise ValueError("phrase replacements must be objects with old and new")
        source, replacement = operation.get("old"), operation.get("new")
        if not isinstance(source, str) or not isinstance(replacement, str) or not source or source == replacement:
            raise ValueError("phrase replacements require distinct non-empty old and new")
        if "\\" in source or "\\" in replacement or "\n" in source or "\n" in replacement:
            raise ValueError("phrase replacements must not contain LaTeX commands or newlines")
        if updated.count(source) != 1:
            raise ValueError(f"phrase replacement source is not unique: {source}")
        updated = updated.replace(source, replacement, 1)
    return updated


def _validate_source_shape(old: str, new: str) -> None:
    if _source_shape(old) != _source_shape(new):
        raise ValueError("replacement changes LaTeX commands or brace structure; use command-free phrase replacements")


def _clean(repo: Path) -> None:
    result = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--"], check=False)
    if result.returncode:
        raise ValueError("object controller requires a clean tracked worktree")


def _expanded_scope_hint(fragment: str, new_title: str, anchor_file: str, object_id: str) -> str | None:
    words = re.findall(r"[A-Za-z]+", re.sub(r"\\[A-Za-z@]+(?:\{\})?", " ", new_title))
    if not words or words[0].casefold() != "expanded":
        return None
    boundary = next((index for index, word in enumerate(words[1:], 1) if word.casefold() == "of"), len(words))
    scope_words = words[1:boundary]
    if not scope_words:
        return None
    scope_phrase = " ".join(scope_words).casefold()
    lowered = fragment.casefold()
    if lowered.startswith(("this appendix expands on the ", "this section expands on the ")) and scope_phrase in lowered:
        updated = CARDINALITY_RE.sub("", fragment, count=1)
        updated = updated.replace("providing detailed descriptions", "providing a detailed breakdown", 1)
        return updated if updated != fragment else None
    if object_id in fragment and "with detailed descriptions in " in fragment:
        container = "appendix" if "Appendix" in fragment or anchor_file.startswith("appendix/") else "section"
        return fragment.replace(
            "with detailed descriptions in ",
            f"with an expanded {container} breakdown in ",
            1,
        )
    return None


def _opening_transition_hint(
    fragment: str,
    old_title: str,
    new_title: str,
    entity_macros: set[str],
) -> str | None:
    def title_words(value: str) -> list[str]:
        visible = re.sub(r"\\[A-Za-z@]+(?:\{\})?", " ", value)
        return [word.casefold() for word in re.findall(r"[A-Za-z]{3,}", visible)]

    old_words = set(title_words(old_title))
    introduced = [word for word in title_words(new_title) if word not in old_words and word != "the"]
    if not introduced:
        return None
    concept = " ".join(dict.fromkeys(introduced))
    for macro in sorted(entity_macros, key=len, reverse=True):
        pattern = re.compile(
            rf"\b(?P<head>(?:A|The)\s+(?:primary\s+)?design\s+principle)\s+of\s+{re.escape(macro)}\s+is\b",
            re.I,
        )
        match = pattern.search(fragment)
        if not match:
            continue
        replacement = f"{match.group('head')} behind these {concept} of {macro} is"
        return fragment[:match.start()] + replacement + fragment[match.end():]
    if introduced[-1] in {"pipeline", "process", "protocol", "workflow"}:
        match = re.match(r"We\s+(?P<verb>[A-Za-z]+)\b", fragment)
        if match:
            verb = match.group("verb")
            if verb.endswith(("s", "x", "z", "ch", "sh")):
                inflected = verb + "es"
            elif len(verb) > 1 and verb.endswith("y") and verb[-2].casefold() not in "aeiou":
                inflected = verb[:-1] + "ies"
            else:
                inflected = verb + "s"
            return f"This {concept} {inflected}" + fragment[match.end():]
    return None


def _attributive_title_hint(fragment: str, old_title: str, new_title: str) -> str | None:
    """Preserve a carrier's head noun while translating a changed title modifier."""

    def title_words(value: str) -> list[str]:
        visible = re.sub(r"\\[A-Za-z@]+(?:\{\})?", " ", value)
        return [word.casefold() for word in re.findall(r"[A-Za-z]{3,}", visible)]

    old_words = title_words(old_title)
    new_words = title_words(new_title)
    removed = [word for word in old_words if word not in new_words]
    introduced = [word for word in new_words if word not in old_words and word != "the"]
    if not removed or not introduced:
        return None
    modifier_words = list(dict.fromkeys(introduced))
    if len(modifier_words) > 1 and modifier_words[-1].endswith("s"):
        modifier_words[-1] = modifier_words[-1][:-1]
    modifier = "-".join(modifier_words)
    updated = fragment
    for word in removed:
        pattern = re.compile(rf"\b{re.escape(word)}(?=\s+[A-Za-z][A-Za-z-]*s\b)", re.I)
        updated = pattern.sub(modifier, updated)
    return updated if updated != fragment else None


def _same_object_pointer_hint(fragment: str, old_title: str, new_title: str) -> str | None:
    updated = _attributive_title_hint(fragment, old_title, new_title)
    if updated is None:
        return None
    if re.match(r"This\s+(?:appendix|section)\s+expands\s+on\s+the\s+", updated, re.I):
        updated = CARDINALITY_RE.sub("", updated, count=1)
    return updated


def _relation_complement_hint(fragment: str, old_title: str, new_title: str) -> str | None:
    def title_words(value: str) -> list[str]:
        visible = re.sub(r"\\[A-Za-z@]+(?:\{\})?", " ", value)
        return [word.casefold() for word in re.findall(r"[A-Za-z]{3,}", visible)]

    old_words = set(title_words(old_title))
    introduced = [
        word for word in title_words(new_title)
        if word not in old_words and word != "the"
    ]
    if "future" not in introduced or not introduced:
        return None
    concept = " ".join(dict.fromkeys(introduced))
    pattern = re.compile(
        r"\b(?P<verb>support(?:s|ed|ing)?)\s+"
        r"(?P<complement>[A-Za-z][A-Za-z -]{0,50}?)"
        r"(?=(?:such as|beyond)\b)",
        re.I,
    )
    match = pattern.search(fragment)
    if not match:
        return None
    replacement = f"{match.group('verb')} {concept} "
    return fragment[:match.start()] + replacement + fragment[match.end():]


def _process_transition_hint(fragment: str, old_title: str, new_title: str) -> str | None:
    """Translate a process noun while preserving local qualifiers such as 'data'."""

    def title_words(value: str) -> list[str]:
        visible = re.sub(r"\\[A-Za-z@]+(?:\{\})?", " ", value)
        return [word.casefold() for word in re.findall(r"[A-Za-z]{3,}", visible)]

    old_words = set(title_words(old_title))
    introduced = [
        word for word in title_words(new_title)
        if word not in old_words and word != "the"
    ]
    if not introduced or introduced[-1] not in {"pipeline", "process", "protocol", "workflow"}:
        return None
    concept = " ".join(dict.fromkeys(introduced))
    pattern = re.compile(
        r"\b(?:collection|creation|curation)\s+(?:pipeline|process|protocol|workflow)\b",
        re.I,
    )
    if not pattern.search(fragment):
        return None
    updated = pattern.sub(concept, fragment, count=1)
    return updated if updated != fragment else None


def _descendant_pointer_hint(fragment: str, new_title: str) -> str | None:
    if not GENERIC_POINTER_RE.search(fragment):
        return None
    title_parts = re.split(r"(\\[A-Za-z@]+(?:\{\})?)", new_title)
    title_phrase = "".join(
        part if part.startswith("\\") else part.casefold()
        for part in title_parts
    ).strip()
    pattern = re.compile(r"\bin\s+(?=\\(?:auto|page|[Cc])?ref\s*\{)")
    if not pattern.search(fragment):
        return None
    return pattern.sub(lambda _: f"in the {title_phrase} in ", fragment, count=1)


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    repo = args.repo_root.resolve(strict=True)
    old_title = _canonical_title(args.old_title)
    new_title = _canonical_title(args.new_title)
    receipt_path = args.receipt.resolve()
    if repo == receipt_path or repo in receipt_path.parents:
        raise ValueError("receipt must be outside the repository")
    _clean(repo)
    anchor_path = repo / args.anchor_file
    if not anchor_path.is_file():
        raise ValueError(f"anchor file does not exist: {args.anchor_file}")
    lines = anchor_path.read_text(encoding="utf-8").splitlines()
    heading_pattern = re.compile(
        rf"\\(?:{'|'.join(SECTION_COMMANDS)})\*?\s*\{{{re.escape(old_title)}\}}"
    )
    hits = [index for index, line in enumerate(lines) if heading_pattern.search(line)]
    if len(hits) != 1:
        raise ValueError(f"expected one target heading in {args.anchor_file}, found {len(hits)}")
    heading_index = hits[0]
    heading_match = heading_pattern.search(lines[heading_index])
    assert heading_match is not None
    heading = heading_match.group(0)
    object_id = _find_label(lines, heading_index)
    parent_id = _find_parent_label(lines, heading_index)
    candidates: list[dict[str, Any]] = []

    def add(path: str, line_no: int, kind: str, relation: str, old: str, *, default_new: str | None = None, required: bool = False, review: bool = False, allow_shape_change: bool = False, reason: str = "") -> None:
        candidates.append({
            "candidate_id": _candidate_id(path, line_no, kind, old),
            "path": path,
            "line": line_no,
            "carrier_kind": kind,
            "relation": relation,
            "old_fragment": old,
            "default_new": default_new,
            "decision": "review" if review else ("update" if default_new is not None or required else "preserve"),
            "decision_required": required,
            "allow_shape_change": allow_shape_change,
            "reason": reason,
        })

    target_end = _section_end(lines, heading_index)
    descendant_ids = _structural_labels(lines, heading_index + 1, target_end)
    linked_ids = descendant_ids | {object_id}
    entity_macros = _entity_macros(old_title, new_title)
    concept_stems = _concept_stems(old_title, new_title)
    target_text = "\n".join(lines[heading_index:target_end])
    target_topics = _topic_phrases(target_text)
    target_stems = _word_stems(target_text)
    numbered_topics = _numbered_topics(target_text)
    changed_title_words = _changed_title_words(old_title, new_title)
    framed_core = _framed_title_core(old_title, new_title)
    semantic_review: list[tuple[int, str, int, str, list[str]]] = []

    for path in _tracked_tex(repo):
        source_lines = (repo / path).read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(source_lines):
            if old_title not in line:
                continue
            refs_target = any(match.group(1) in linked_ids for match in REF_RE.finditer(line))
            is_target = path == args.anchor_file and heading in line and index == heading_index
            nearby_label = any(
                (match := LABEL_RE.search(source_lines[pos])) and match.group(1) == object_id
                for pos in range(index, min(len(source_lines), index + 4))
            )
            if is_target:
                add(path, index + 1, "title", "target", line, default_new=line.replace(old_title, new_title, 1), reason="target heading")
            elif refs_target:
                add(path, index + 1, "toc_pointer", "reference_to_target", line, default_new=line.replace(old_title, new_title, 1), reason="same-label pointer")
            elif line.lstrip().startswith("%") and nearby_label:
                add(path, index + 1, "comment", "reference_to_target", line, default_new=line.replace(old_title, new_title, 1), reason="dormant same-label heading")
            else:
                add(path, index + 1, "sibling_title", "sibling", line, reason="different object identity")

        for index, line in enumerate(source_lines):
            if old_title in line:
                continue
            referenced_ids = {match.group(1) for match in REF_RE.finditer(line)} & linked_ids
            if not referenced_ids:
                continue
            for fragment in _sentences(line):
                if any(linked_id in fragment for linked_id in linked_ids):
                    hint = (
                        _expanded_scope_hint(fragment, new_title, args.anchor_file, object_id)
                        or _same_object_pointer_hint(fragment, old_title, new_title)
                        or _relation_complement_hint(fragment, old_title, new_title)
                    )
                    direct_object_ref = object_id in referenced_ids
                    descendant_target_pointer = bool(
                        not direct_object_ref
                        and Path(path).stem.casefold() in HIGH_SIGNAL_NAMES
                        and GENERIC_POINTER_RE.search(fragment)
                    )
                    if not direct_object_ref and path == args.anchor_file:
                        continue
                    pointer_hint = (
                        _descendant_pointer_hint(fragment, new_title)
                        if descendant_target_pointer
                        else None
                    )
                    default_hint = hint if direct_object_ref else pointer_hint
                    add(
                        path,
                        index + 1,
                        "body_mention",
                        "reference_to_target" if direct_object_ref or descendant_target_pointer else "descendant_reference_candidate",
                        fragment,
                        default_new=default_hint,
                        required=default_hint is None,
                        review=not direct_object_ref and not descendant_target_pointer,
                        allow_shape_change=pointer_hint is not None,
                        reason=(
                            "same-label prose" if direct_object_ref
                            else "target pointer through a descendant label" if descendant_target_pointer
                            else "descendant-label prose candidate"
                        ),
                    )

        for index, line in enumerate(source_lines):
            if old_title in line or not entity_macros or not any(macro in line for macro in entity_macros):
                continue
            visible = re.sub(r"\\[A-Za-z@]+(?:\{\})?", " ", line).casefold()
            concept_hits = sum(stem in visible for stem in concept_stems)
            high_signal = Path(path).stem.casefold() in HIGH_SIGNAL_NAMES
            relation_hit = bool(RELATION_CUE_RE.search(visible))
            score = 1 + 2 * concept_hits + int(high_signal) + int(relation_hit)
            if not high_signal:
                continue
            for fragment in _sentences(line):
                normalized_fragment = re.sub(r"[^a-z0-9]+", " ", re.sub(r"\\[A-Za-z@]+(?:\{[^{}]*\}|\{\})?", " ", fragment).casefold()).strip()
                shared_topics = sorted(_topic_phrases(fragment) & target_topics)
                named_hits = [topic for topic in numbered_topics if topic and topic in normalized_fragment]
                shared_stems = sorted(_word_stems(fragment) & target_stems)
                fragment_words = set(normalized_fragment.split())
                if numbered_topics:
                    relevant = bool(named_hits) and any(macro in fragment for macro in entity_macros)
                else:
                    relevant = bool(FRAMING_CUE_RE.search(fragment)) and (
                        len(shared_stems) >= 3 or bool(fragment_words & changed_title_words)
                    )
                if relevant:
                    evidence = named_hits or shared_topics[:3] or shared_stems[:3]
                    semantic_review.append((score + len(evidence), path, index + 1, fragment, evidence[:6]))

        if framed_core is not None:
            old_core, new_core = framed_core
            core_pattern = re.compile(
                r"\b" + r"\s+".join(re.escape(word) for word in old_core.split()) + r"\b",
                re.I,
            )
            for index, line in enumerate(source_lines):
                line_fragments = _sentences(line)
                matched_indexes = [
                    position
                    for position, fragment in enumerate(line_fragments)
                    if core_pattern.search(fragment)
                ]
                if not matched_indexes:
                    continue
                refs_parent = bool(parent_id and parent_id in {match.group(1) for match in REF_RE.finditer(line)})
                summary_scope = Path(path).stem.casefold() in FINAL_SUMMARY_NAMES
                numbered_scope = any("\\textbf" in line_fragments[position] for position in matched_indexes)
                if not (refs_parent or summary_scope or numbered_scope):
                    continue
                for position in matched_indexes:
                    fragment = line_fragments[position]
                    if path == args.anchor_file and heading in fragment:
                        continue
                    add(
                        path,
                        index + 1,
                        "title_alias",
                        "summary_of_target",
                        fragment,
                        default_new=_replace_case_matched(core_pattern, fragment, new_core),
                        required=True,
                        review=True,
                        reason="exact framed-title core in same-object prose",
                    )
                    if not (refs_parent or numbered_scope) or position + 1 >= len(line_fragments):
                        continue
                    continuation = line_fragments[position + 1]
                    introduced = _changed_title_words(old_core, new_core)
                    continuation_words = {
                        word.casefold() for word in re.findall(r"[A-Za-z][A-Za-z-]{2,}", continuation)
                    }
                    if not continuation_words & introduced:
                        continue
                    add(
                        path,
                        index + 1,
                        "semantic_continuation",
                        "summary_of_target",
                        continuation,
                        required=True,
                        review=True,
                        reason="continuation of exact same-object title alias",
                    )

        if path == args.anchor_file:
            environment_depth = 0
            for index in range(heading_index + 1, target_end):
                source_line = source_lines[index]
                if re.search(r"\\begin\{(?:table\*?|tabular\*?|tabularx|longtable|figure\*?)\}", source_line):
                    environment_depth += 1
                    continue
                if re.search(r"\\end\{(?:table\*?|tabular\*?|tabularx|longtable|figure\*?)\}", source_line):
                    environment_depth = max(0, environment_depth - 1)
                    continue
                if environment_depth or source_line.lstrip().startswith(("%", "\\")):
                    continue
                fragments = [
                    fragment for fragment in _sentences(source_line)
                    if not fragment.startswith(("\\label", "\\begin", "\\end", "\\input", "\\include"))
                    and not SECTION_RE.search(fragment)
                ]
                if fragments:
                    hint = (
                        _expanded_scope_hint(fragments[0], new_title, args.anchor_file, object_id)
                        or _opening_transition_hint(fragments[0], old_title, new_title, entity_macros)
                        or _attributive_title_hint(fragments[0], old_title, new_title)
                    )
                    opening_words = {
                        word.casefold() for word in re.findall(
                            r"[A-Za-z]{3,}", re.sub(r"\\[A-Za-z@]+(?:\{\})?", " ", fragments[0])
                        )
                    }
                    opening_carries_delta = bool(opening_words & changed_title_words)
                    add(
                        path,
                        index + 1,
                        "body_mention",
                        "summary_of_target",
                        fragments[0],
                        default_new=hint,
                        required=(framed_core is not None) or (hint is None and opening_carries_delta),
                        review=framed_core is not None,
                        reason=(
                            "target opening carries changed concept"
                            if hint is not None or opening_carries_delta
                            else "target opening boundary without changed concept"
                        ),
                    )
                    for fragment in fragments[1:]:
                        visible_words = {
                            word.casefold() for word in re.findall(
                                r"[A-Za-z]{3,}", re.sub(r"\\[A-Za-z@]+(?:\{\})?", " ", fragment)
                            )
                        }
                        if not (visible_words & changed_title_words):
                            continue
                        fragment_hint = _attributive_title_hint(fragment, old_title, new_title)
                        add(
                            path,
                            index + 1,
                            "body_mention",
                            "summary_of_target",
                            fragment,
                            default_new=fragment_hint,
                            required=(framed_core is not None) or fragment_hint is None,
                            review=framed_core is not None,
                            reason="target concept sentence",
                        )
                    break

    existing_fragments = {(row["path"], row["line"], row["old_fragment"]) for row in candidates}
    for _, path, line_no, fragment, shared_topics in sorted(semantic_review, key=lambda item: (-item[0], item[1], item[2]))[:8]:
        if (path, line_no, fragment) in existing_fragments:
            continue
        semantic_hint = (
            _relation_complement_hint(fragment, old_title, new_title)
            or _process_transition_hint(fragment, old_title, new_title)
        )
        add(
            path,
            line_no,
            "semantic_summary",
            "summary_of_target",
            fragment,
            default_new=semantic_hint,
            required=semantic_hint is None,
            reason=f"shares target topics: {', '.join(shared_topics)}",
        )

    unique: dict[tuple[str, int, str], dict[str, Any]] = {}
    for row in candidates:
        unique[(row["path"], row["line"], row["old_fragment"])] = row
    rows = sorted(unique.values(), key=lambda row: (row["path"], row["line"], row["carrier_kind"]))
    receipt = {
        "schema_version": "gcs-linked-object-receipt/v1",
        "repo": str(repo),
        "anchor": args.anchor_file,
        "object_id": object_id,
        "old_title": old_title,
        "new_title": new_title,
        "search_complete": True,
        "closure_complete": False,
        "rows": rows,
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "status": "prepared",
        "receipt": str(receipt_path),
        "object_id": object_id,
        "candidates": [
            {
                **{key: row[key] for key in ("candidate_id", "path", "line", "relation", "reason")},
                "evidence": _review_excerpt(row["old_fragment"], old_title, new_title),
                "default_available": row["default_new"] is not None,
                "preserve_allowed": row["decision"] == "review",
            }
            for row in rows if row["decision_required"]
        ],
        "automatic_update_count": sum(row["decision"] == "update" and not row["decision_required"] for row in rows),
        "preserve_count": sum(row["decision"] == "preserve" for row in rows),
    }


def apply(args: argparse.Namespace) -> dict[str, Any]:
    receipt_path = args.receipt.resolve(strict=True)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    repo = args.repo_root.resolve(strict=True)
    _clean(repo)
    if receipt.get("repo") != str(repo):
        raise ValueError("receipt repository does not match apply repository")
    decisions = json.loads(args.decisions.read_text(encoding="utf-8")) if args.decisions else {}
    if not isinstance(decisions, dict):
        raise ValueError("decisions must be a JSON object keyed by candidate_id")
    by_path: dict[str, str] = {}
    rows = receipt.get("rows") or []
    for row in rows:
        if row.get("decision") == "preserve":
            continue
        supplied = decisions.get(row.get("candidate_id"))
        if row.get("decision") == "review" and supplied == "preserve":
            row["decision"] = "preserve"
            continue
        old = str(row["old_fragment"])
        phrase_new = _phrase_replacement(old, supplied)
        if isinstance(supplied, dict) and supplied.get("decision") == "preserve" and row.get("decision") == "review":
            row["decision"] = "preserve"
            continue
        raw_supplied = supplied.get("new_fragment") if isinstance(supplied, dict) else supplied
        new = phrase_new or row.get("default_new") or raw_supplied
        if not isinstance(new, str) or not new or new == row.get("old_fragment"):
            raise ValueError(f"missing replacement for candidate {row.get('candidate_id')}")
        if not row.get("allow_shape_change"):
            _validate_source_shape(old, new)
        path = str(row["path"])
        current = by_path.get(path, _git(repo, "show", f"HEAD:{path}"))
        if current.count(old) != 1:
            raise ValueError(f"replacement fragment is not unique in {path}")
        by_path[path] = current.replace(old, new, 1)
        row["new_fragment"] = new
    if not by_path:
        raise ValueError("receipt contains no updates")
    for path, updated in by_path.items():
        (repo / path).write_text(updated, encoding="utf-8")
    changed = set(_git(repo, "diff", "--name-only").splitlines())
    if changed != set(by_path):
        raise ValueError(f"changed paths do not match receipt: {sorted(changed)}")
    receipt["closure_complete"] = True
    receipt["applied_paths"] = sorted(by_path)
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"status": "verified", "closure_allowed": True, "updated_paths": sorted(by_path), "candidate_count": len(rows)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--repo-root", required=True, type=Path)
    prep.add_argument("--anchor-file", required=True)
    prep.add_argument("--old-title", required=True)
    prep.add_argument("--new-title", required=True)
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
