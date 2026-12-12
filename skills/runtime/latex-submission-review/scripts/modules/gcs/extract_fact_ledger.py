#!/usr/bin/env python3
"""Extract evidence-only fact ledgers for LaTeX GCS workflows."""

from __future__ import annotations

import argparse
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import yaml


NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}

COUNT_NOUNS = {
    "reference",
    "benchmark",
    "case",
    "category",
    "class",
    "construct",
    "dataset",
    "domain",
    "example",
    "group",
    "label",
    "level",
    "metric",
    "model",
    "participant",
    "prompt",
    "question",
    "record",
    "sample",
    "task",
    "type",
}

COUNT_NOUN_PATTERN = (
    r"baselines?|benchmarks?|cases?|categories|category|classes|class|constructs?|"
    r"datasets?|domains?|examples?|groups?|labels?|levels?|metrics?|models?|"
    r"participants?|prompts?|questions?|records?|samples?|tasks?|types?"
)

TAXONOMY_NOUNS = {
    "category",
    "class",
    "construct",
    "domain",
    "group",
    "label",
    "level",
    "type",
}

OWNER_ANCHORS = [
    "benchmark",
    "dataset",
    "prompt",
    "model",
    "reference",
    "task",
    "metric",
    "evaluation",
    "taxonomy",
    "label",
    "category",
]

COUNT_RE = re.compile(
    r"\b(?P<value>"
    + "|".join(NUMBER_WORDS)
    + r"|\d{1,3}(?:,\d{3})*|\d+)"
    + r"\b(?:\s+(?P<modifiers>(?:distinct|different|current|valid|total|adopted|excluded|"
    + r"investigated|benchmark|dataset|prompt|model|evaluation|human|automatic|"
    + r"ordinal|semantic|experimental|primary|secondary)\s+){0,5})"
    + r"(?P<noun>" + COUNT_NOUN_PATTERN + r")\b",
    re.IGNORECASE,
)

PERCENT_RE = re.compile(
    r"\b(?P<value>\d+(?:\.\d+)?)\s*%\s+(?P<metric>[A-Za-z][A-Za-z0-9@/_-]*(?:\s+rate)?)",
    re.IGNORECASE,
)

INPUT_RE = re.compile(r"\\(?:input|include)\{([^}]+)\}")
SECTION_RE = re.compile(
    r"\\(?P<command>part|chapter|section|subsection|subsubsection|paragraph|subparagraph)"
    r"\*?(?:\[[^\]]*\])?\{(?P<title>[^\n{}]*(?:\{[^{}\n]*\}[^\n{}]*)*)\}"
)
LABEL_RE = re.compile(r"\\label\{(?P<label>[^}]+)\}")
REF_RE = re.compile(r"\\(?P<command>[Cc]ref|ref|autoref|pageref)\{(?P<target>[^}]+)\}")
CITE_RE = re.compile(r"\\(?P<command>citep?|citet|citealp|parencite|textcite|autocite)(?:\[[^\]]*\])?\{(?P<keys>[^}]+)\}")
CAPTION_RE = re.compile(r"\\caption(?:\[[^\]]*\])?\{(?P<caption>[^\n{}]*(?:\{[^{}\n]*\}[^\n{}]*)*)\}")
MACRO_DEF_RE = re.compile(
    r"\\(?P<command>newcommand|renewcommand|providecommand)"
    r"\s*(?:\{\\(?P<braced>[A-Za-z@]+)\}|\\(?P<bare>[A-Za-z@]+))"
)
SUMMARY_WORD_RE = re.compile(
    r"\b(introduc(?:e|ed|es)|present(?:ed|s)?|summari[sz](?:e|ed|es)|"
    r"support(?:s|ed)?|serve(?:s|d)?|refer(?:s|red)?|expand(?:s|ed)?|"
    r"detail(?:s|ed)?|conclusion|appendix|section)\b",
    re.IGNORECASE,
)


def _singular(noun: str) -> str:
    lowered = noun.lower()
    if lowered.endswith("ies"):
        return lowered[:-3] + "y"
    if lowered.endswith("s"):
        return lowered[:-1]
    return lowered


def _normalize_value(value: str) -> int | float | str:
    lowered = value.lower()
    if lowered in NUMBER_WORDS:
        return NUMBER_WORDS[lowered]
    numeric = value.replace(",", "")
    try:
        return int(numeric)
    except ValueError:
        try:
            return float(numeric)
        except ValueError:
            return value


def _line_number_for_offset(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _context_window(text: str, start: int, end: int, *, width: int = 180) -> str:
    left = max(0, start - width)
    right = min(len(text), end + width)
    window = text[left:right]
    sentence_start = max(window.rfind("."), window.rfind("\n"))
    if sentence_start > 0:
        window = window[sentence_start + 1 :]
    sentence_end = window.find(".")
    if sentence_end > 40:
        window = window[: sentence_end + 1]
    return " ".join(window.split())


def _recent_prefix(text: str, start: int, *, width: int = 700) -> str:
    return text[max(0, start - width) : start].lower()


def _carrier_type(text: str, start: int) -> str:
    prefix = _recent_prefix(text, start)
    if re.search(r"\bappendix\b|(?:^|\n)\s*[A-Z]\s+[A-Z][A-Za-z ]+", prefix[-300:]):
        return "appendix"
    if "\\caption" in prefix[-200:] or "figure " in prefix[-120:] or "table " in prefix[-120:]:
        return "caption"
    if "abstract" in prefix[-300:]:
        return "abstract"
    return "main_text"


def _owner_hint(context: str, unit: str, predicate_hint: str) -> str:
    lowered = context.lower()
    if predicate_hint == "taxonomy_cardinality":
        for anchor in ["benchmark", "prompt", "dataset", "model", "task", "evaluation"]:
            if anchor in lowered:
                return f"{anchor} taxonomy"
        return "taxonomy"
    for anchor in OWNER_ANCHORS:
        if anchor in lowered:
            return f"{anchor} count"
    return f"{unit} count"


def _scope_hint(context: str, carrier_type: str) -> str:
    lowered = context.lower()
    if "excluded" in lowered or "not adopted" in lowered or "abandon" in lowered:
        return "exclusion or not-adopted criteria"
    if "current" in lowered or "define" in lowered or "we use" in lowered:
        return "current paper definition"
    if carrier_type == "appendix":
        return "appendix"
    return ""


def _category_list_hint(text: str, match_end: int) -> list[str]:
    after = text[match_end : match_end + 220]
    colon = after.find(":")
    if colon == -1 or colon > 8:
        return []
    sentence = after[colon + 1 :].split(".", 1)[0]
    parts = re.split(r",|\band\b", sentence)
    cleaned = [part.strip(" ;:.()") for part in parts]
    return [part for part in cleaned if 2 <= len(part) <= 60]


def _make_count_fact(
    *,
    index: int,
    match: re.Match[str],
    text: str,
    source_name: str,
    source_kind: str,
) -> dict[str, Any]:
    value = _normalize_value(match.group("value"))
    noun = match.group("noun")
    unit = _singular(noun)
    context = _context_window(text, match.start(), match.end())
    carrier_type = _carrier_type(text, match.start())
    predicate_hint = "taxonomy_cardinality" if unit in TAXONOMY_NOUNS else "count"
    return {
        "id": f"obs_{index:04d}",
        "surface_text": " ".join(match.group(0).split()),
        "normalized_value": value,
        "value_kind": "count",
        "owner_hint": _owner_hint(context, unit, predicate_hint),
        "predicate_hint": predicate_hint,
        "unit": unit,
        "denominator_hint": "",
        "scope_hint": _scope_hint(context, carrier_type),
        "carrier_type": carrier_type,
        "source": {"kind": source_kind, "name": source_name},
        "location": {"line": _line_number_for_offset(text, match.start())},
        "context": context,
        "category_list_hint": _category_list_hint(text, match.end()) if predicate_hint == "taxonomy_cardinality" else [],
        "authority": "observed",
        "confidence": 0.72 if predicate_hint == "taxonomy_cardinality" else 0.62,
        "review_notes": "Downstream consistency skill must decide owner/predicate/scope.",
    }


def _make_percent_fact(
    *,
    index: int,
    match: re.Match[str],
    text: str,
    source_name: str,
    source_kind: str,
) -> dict[str, Any]:
    context = _context_window(text, match.start(), match.end())
    metric = " ".join(match.group("metric").split())
    return {
        "id": f"obs_{index:04d}",
        "surface_text": " ".join(match.group(0).split()),
        "normalized_value": float(match.group("value")),
        "value_kind": "percentage",
        "owner_hint": _owner_hint(context, metric, "metric_value"),
        "predicate_hint": "metric_value",
        "unit": metric,
        "denominator_hint": "",
        "scope_hint": _scope_hint(context, _carrier_type(text, match.start())),
        "carrier_type": _carrier_type(text, match.start()),
        "source": {"kind": source_kind, "name": source_name},
        "location": {"line": _line_number_for_offset(text, match.start())},
        "context": context,
        "authority": "observed",
        "confidence": 0.58,
        "review_notes": "Downstream consistency skill must decide owner/predicate/scope.",
    }


def _dedupe_facts(facts: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str, int]] = set()
    deduped: list[dict[str, Any]] = []
    for fact in facts:
        key = (
            str(fact.get("surface_text", "")).lower(),
            str(fact.get("source", {}).get("name", "")),
            int(fact.get("location", {}).get("line") or 0),
        )
        if key in seen:
            continue
        seen.add(key)
        fact["id"] = f"obs_{len(deduped) + 1:04d}"
        deduped.append(fact)
    return deduped


def _build_fact_chain_candidates(facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    taxonomy_rows = [
        fact
        for fact in facts
        if fact.get("predicate_hint") == "taxonomy_cardinality"
    ]
    if len(taxonomy_rows) >= 2:
        values = sorted(
            {
                fact.get("normalized_value")
                for fact in taxonomy_rows
                if isinstance(fact.get("normalized_value"), (int, float))
            }
        )
        candidates.append(
            {
                "id": "chain_0001",
                "predicate_hint": "taxonomy_cardinality",
                "owner_hint": "taxonomy or category system",
                "row_ids": [fact["id"] for fact in taxonomy_rows],
                "observed_values": values,
                "requires_consistency_review": True,
                "candidate_reason": (
                    "Multiple taxonomy/cardinality observations were found. "
                    "Agent semantic review must decide whether they share owner, predicate, denominator, and scope."
                ),
            }
        )
    return candidates


def extract_text_fact_ledger(
    text: str,
    *,
    source_name: str,
    source_kind: str,
    sync_carrier_candidates: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    facts: list[dict[str, Any]] = []
    for match in COUNT_RE.finditer(text):
        facts.append(
            _make_count_fact(
                index=len(facts) + 1,
                match=match,
                text=text,
                source_name=source_name,
                source_kind=source_kind,
            )
        )
    for match in PERCENT_RE.finditer(text):
        facts.append(
            _make_percent_fact(
                index=len(facts) + 1,
                match=match,
                text=text,
                source_name=source_name,
                source_kind=source_kind,
            )
        )
    observed_facts = _dedupe_facts(facts)
    candidates = _build_fact_chain_candidates(observed_facts)
    return {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "module": "submission-review-gcs-audit",
        "candidate_policy": "evidence_only_no_correctness_judgment",
        "source_summary": {
            "source_kind": source_kind,
            "sources": [source_name],
        },
        "summary": {
            "observed_fact_count": len(observed_facts),
            "fact_chain_candidate_count": len(candidates),
            "sync_carrier_candidate_count": len(sync_carrier_candidates or []),
        },
        "observed_facts": observed_facts,
        "fact_chain_candidates": candidates,
        "sync_carrier_candidates": sync_carrier_candidates or [],
        "unavailable_evidence": [],
    }


def _read_pdf_text(pdf_path: Path) -> str:
    completed = subprocess.run(
        ["pdftotext", "-layout", str(pdf_path), "-"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=60,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or "pdftotext failed")
    return completed.stdout


def _read_tex_with_includes(root: Path, main_tex: str | None) -> tuple[str, list[str]]:
    sources = _read_tex_sources(root, main_tex)
    return "\n".join(text for _, text in sources), [name for name, _ in sources]


def _read_tex_sources(root: Path, main_tex: str | None) -> list[tuple[str, str]]:
    if root.is_file():
        main_path = root
        base_dir = root.parent
    else:
        base_dir = root
        main_path = base_dir / main_tex if main_tex else next(base_dir.glob("*.tex"), None)
        if main_path is None:
            return []
    seen: set[Path] = set()
    sources: list[tuple[str, str]] = []

    def read_one(path: Path) -> str:
        resolved = path.resolve()
        if resolved in seen or not path.exists():
            return ""
        seen.add(resolved)
        display_name = path.relative_to(base_dir).as_posix() if path.is_relative_to(base_dir) else path.name
        raw = path.read_text(encoding="utf-8", errors="replace")
        sources.append((display_name, raw))
        parts = [raw]
        for include in INPUT_RE.findall(raw):
            include_path = include
            if not include_path.endswith(".tex"):
                include_path += ".tex"
            candidate = path.parent / include_path
            if not candidate.exists():
                candidate = base_dir / include_path
            parts.append(read_one(candidate))
        return "\n".join(parts)

    read_one(main_path)
    return sources


def _line_context(lines: list[str], line_no: int, *, radius: int = 1) -> str:
    start = max(0, line_no - radius - 1)
    end = min(len(lines), line_no + radius)
    return " ".join(" ".join(line.strip().split()) for line in lines[start:end] if line.strip())


def _candidate(
    *,
    index: int,
    path: str,
    line_no: int,
    carrier_type: str,
    surface_text: str,
    owner_anchor: str,
    object_hint: str,
    context: str,
) -> dict[str, Any]:
    return {
        "id": f"carrier_{index:04d}",
        "path": path,
        "line": line_no,
        "carrier_type": carrier_type,
        "surface_text": " ".join(surface_text.strip().split()),
        "owner_anchor": owner_anchor,
        "object_or_predicate_hint": object_hint,
        "scope_status": "unknown",
        "source": {"kind": "tex_source", "name": path},
        "context": context,
        "candidate_policy": "evidence_only_no_correctness_judgment",
        "review_notes": (
            "Candidate carrier only. Agent semantic review must classify owner identity, "
            "scope, and edit decision before any repair."
        ),
    }


def _dedupe_carrier_candidates(candidates: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, int, str, str]] = set()
    deduped: list[dict[str, Any]] = []
    for candidate in candidates:
        key = (
            str(candidate.get("path", "")),
            int(candidate.get("line") or 0),
            str(candidate.get("carrier_type", "")),
            str(candidate.get("surface_text", "")).lower(),
        )
        if key in seen:
            continue
        seen.add(key)
        candidate["id"] = f"carrier_{len(deduped) + 1:04d}"
        deduped.append(candidate)
    return deduped


def _extract_sync_carrier_candidates_from_sources(
    sources: list[tuple[str, str]]
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []

    def add(**kwargs: Any) -> None:
        candidates.append(_candidate(index=len(candidates) + 1, **kwargs))

    for path, text in sources:
        lines = text.splitlines()
        for line_no, line in enumerate(lines, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            context = _line_context(lines, line_no)
            is_comment = stripped.startswith("%")

            for match in SECTION_RE.finditer(line):
                title = match.group("title")
                add(
                    path=path,
                    line_no=line_no,
                    carrier_type="commented_pointer" if is_comment else "section_heading",
                    surface_text=match.group(0),
                    owner_anchor=title,
                    object_hint=match.group("command"),
                    context=context,
                )

            for match in LABEL_RE.finditer(line):
                add(
                    path=path,
                    line_no=line_no,
                    carrier_type="commented_pointer" if is_comment else "label",
                    surface_text=match.group(0),
                    owner_anchor=match.group("label"),
                    object_hint="label_anchor",
                    context=context,
                )

            for match in REF_RE.finditer(line):
                add(
                    path=path,
                    line_no=line_no,
                    carrier_type="commented_pointer" if is_comment else "reference_command",
                    surface_text=match.group(0),
                    owner_anchor=match.group("target"),
                    object_hint=match.group("command"),
                    context=context,
                )

            for match in CITE_RE.finditer(line):
                add(
                    path=path,
                    line_no=line_no,
                    carrier_type="commented_pointer" if is_comment else "citation_command",
                    surface_text=match.group(0),
                    owner_anchor=match.group("keys"),
                    object_hint=match.group("command"),
                    context=context,
                )

            for match in CAPTION_RE.finditer(line):
                add(
                    path=path,
                    line_no=line_no,
                    carrier_type="commented_pointer" if is_comment else "caption",
                    surface_text=match.group(0),
                    owner_anchor=match.group("caption")[:120],
                    object_hint="caption_text",
                    context=context,
                )

            for match in MACRO_DEF_RE.finditer(line):
                macro = match.group("braced") or match.group("bare") or ""
                add(
                    path=path,
                    line_no=line_no,
                    carrier_type="macro_definition",
                    surface_text=match.group(0),
                    owner_anchor="\\" + macro,
                    object_hint=match.group("command"),
                    context=context,
                )

            if "\\dotfill" in line and ("\\ref{" in line or "\\pageref{" in line):
                add(
                    path=path,
                    line_no=line_no,
                    carrier_type="toc_entry",
                    surface_text=line,
                    owner_anchor="toc_or_contents_entry",
                    object_hint="toc_pointer",
                    context=context,
                )

            if (REF_RE.search(line) or SUMMARY_WORD_RE.search(line)) and len(stripped) >= 80 and not is_comment:
                add(
                    path=path,
                    line_no=line_no,
                    carrier_type="summary_prose",
                    surface_text=line,
                    owner_anchor="summary_or_pointer_prose",
                    object_hint="prose_carrier",
                    context=context,
                )

    return _dedupe_carrier_candidates(candidates)


def _merge_reports(reports: list[dict[str, Any]]) -> dict[str, Any]:
    facts: list[dict[str, Any]] = []
    sync_carriers: list[dict[str, Any]] = []
    unavailable: list[dict[str, Any]] = []
    sources: list[str] = []
    kinds: set[str] = set()
    for report in reports:
        facts.extend(report.get("observed_facts", []))
        sync_carriers.extend(report.get("sync_carrier_candidates", []))
        unavailable.extend(report.get("unavailable_evidence", []))
        sources.extend(report.get("source_summary", {}).get("sources", []))
        kinds.add(str(report.get("source_summary", {}).get("source_kind", "")))
    observed = _dedupe_facts(facts)
    candidates = _build_fact_chain_candidates(observed)
    carrier_candidates = _dedupe_carrier_candidates(sync_carriers)
    source_kind = "mixed" if len(kinds - {""}) > 1 else next(iter(kinds - {""}), "unavailable")
    return {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "module": "submission-review-gcs-audit",
        "candidate_policy": "evidence_only_no_correctness_judgment",
        "source_summary": {
            "source_kind": source_kind,
            "sources": sorted(set(sources)),
        },
        "summary": {
            "observed_fact_count": len(observed),
            "fact_chain_candidate_count": len(candidates),
            "sync_carrier_candidate_count": len(carrier_candidates),
        },
        "observed_facts": observed,
        "fact_chain_candidates": candidates,
        "sync_carrier_candidates": carrier_candidates,
        "unavailable_evidence": unavailable,
    }


def extract_target_fact_ledger(
    target: str | Path,
    *,
    main_tex: str | None = None,
    pdf_path: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(target)
    reports: list[dict[str, Any]] = []
    if root.is_file() and root.suffix.lower() == ".pdf":
        reports.append(
            extract_text_fact_ledger(
                _read_pdf_text(root),
                source_name=root.name,
                source_kind="pdf_text",
            )
        )
    elif root.is_file() and root.suffix.lower() == ".tex":
        tex_sources = _read_tex_sources(root, None)
        text = "\n".join(source_text for _, source_text in tex_sources)
        sources = [name for name, _ in tex_sources]
        reports.append(
            extract_text_fact_ledger(
                text,
                source_name=", ".join(sources) or root.name,
                source_kind="tex_source",
                sync_carrier_candidates=_extract_sync_carrier_candidates_from_sources(tex_sources),
            )
        )
    else:
        tex_sources = _read_tex_sources(root, main_tex)
        text = "\n".join(source_text for _, source_text in tex_sources)
        sources = [name for name, _ in tex_sources]
        if text.strip():
            reports.append(
                extract_text_fact_ledger(
                    text,
                    source_name=", ".join(sources) or str(root),
                    source_kind="tex_source",
                    sync_carrier_candidates=_extract_sync_carrier_candidates_from_sources(tex_sources),
                )
            )
        else:
            reports.append(
                {
                    "schema_version": "1.0",
                    "source_summary": {"source_kind": "unavailable", "sources": []},
                    "observed_facts": [],
                    "fact_chain_candidates": [],
                    "sync_carrier_candidates": [],
                    "unavailable_evidence": [
                        {"kind": "tex_source", "reason": "No readable .tex source found."}
                    ],
                }
            )
    if pdf_path:
        pdf = Path(pdf_path)
        if pdf.exists():
            reports.append(
                extract_text_fact_ledger(
                    _read_pdf_text(pdf),
                    source_name=pdf.name,
                    source_kind="pdf_text",
                )
            )
    return _merge_reports(reports)


def write_fact_ledger_bundle(report: dict[str, Any], output_dir: str | Path) -> dict[str, str]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    observed_path = out_dir / "observed_fact_ledger.yaml"
    candidates_path = out_dir / "fact_chain_candidates.yaml"
    sync_carriers_path = out_dir / "sync_carrier_candidates.yaml"
    registry_path = out_dir / "paper_fact_registry.yaml"
    observed_path.write_text(
        yaml.safe_dump(report, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    candidates_payload = {
        "schema_version": report.get("schema_version", "1.0"),
        "generated_at": report.get("generated_at", ""),
        "module": "submission-review-gcs-audit",
        "candidate_policy": "evidence_only_no_correctness_judgment",
        "fact_chain_candidates": report.get("fact_chain_candidates", []),
    }
    candidates_path.write_text(
        yaml.safe_dump(candidates_payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    sync_carriers_payload = {
        "schema_version": report.get("schema_version", "1.0"),
        "generated_at": report.get("generated_at", ""),
        "module": "submission-review-gcs-audit",
        "candidate_policy": "evidence_only_no_correctness_judgment",
        "sync_carrier_candidates": report.get("sync_carrier_candidates", []),
    }
    sync_carriers_path.write_text(
        yaml.safe_dump(sync_carriers_payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    registry_payload = {
        "schema_version": "1.0",
        "status": "unavailable",
        "registry_policy": "canonical_only_when_source_backed",
        "canonical_facts": [],
        "unavailable_reason": "No canonical fact registry or generated result source was provided to the bundled GCS scanner.",
    }
    registry_path.write_text(
        yaml.safe_dump(registry_payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return {
        "observed_fact_ledger": observed_path.name,
        "fact_chain_candidates": candidates_path.name,
        "sync_carrier_candidates": sync_carriers_path.name,
        "paper_fact_registry": registry_path.name,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("--main-tex")
    parser.add_argument("--pdf", dest="pdf_path", type=Path)
    parser.add_argument("--text-file", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path(".texagent_gcs_audit"))
    args = parser.parse_args()

    if args.text_file:
        report = extract_text_fact_ledger(
            args.text_file.read_text(encoding="utf-8", errors="replace"),
            source_name=args.text_file.name,
            source_kind="pdf_text",
        )
    else:
        report = extract_target_fact_ledger(
            args.target,
            main_tex=args.main_tex,
            pdf_path=args.pdf_path,
        )
    write_fact_ledger_bundle(report, args.output_dir)
    print(yaml.safe_dump(report, sort_keys=False, allow_unicode=True), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
