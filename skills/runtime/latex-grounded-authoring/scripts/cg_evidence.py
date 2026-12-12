#!/usr/bin/env python3
"""Build bounded source evidence atoms and validate grounded artifact manifests."""

from __future__ import annotations

import hashlib
import copy
import json
import re
from pathlib import Path
from typing import Any


STOPWORDS = {
    "about", "after", "against", "already", "also", "artifact", "based", "before",
    "column", "columns", "content", "current", "described", "diagram", "document",
    "equation", "figure", "following", "from", "have", "immediately", "insert",
    "latex", "limitation", "lines", "manuscript", "mathematical", "modify", "new",
    "node", "nodes", "only", "part", "parts", "procedure", "section", "sentence",
    "should", "source", "table", "target", "that", "their", "these", "this", "through",
    "with", "without", "whose", "your",
}
HIGH_RISK_TERMS = {
    "calibration", "conservative", "ece", "feedback", "guarantee", "guaranteed",
    "improve", "improved", "measured", "optimal", "oracle", "robust", "shield",
    "top-3", "top3", "next sweep", "next-sweep",
}
STRUCTURAL_TOKENS = (
    r"\begin{", r"\end{", r"\documentclass", r"\usepackage", r"\input{",
    r"\include{", r"\write18", r"\openout",
)
SELECTION_TERMS = {"largest", "smallest", "maximum", "minimum", "max", "min"}
RELATION_STOPWORDS = STOPWORDS | {
    "across", "allows", "between", "feeds", "into", "maps", "stage", "step",
    "uses", "using", "value", "values",
}
ENV_RE = re.compile(
    r"\\begin\{(equation\*?|align\*?|algorithm\*?|table\*?|figure\*?)\}(.*?)\\end\{\1\}",
    re.S,
)
LABEL_RE = re.compile(r"\\label\{([^}]+)\}")
COVERAGE_ROLES = {
    "threshold",
    "comparison",
    "selection_scope",
    "frequency_to_timescale",
    "correction",
    "caveat",
}
NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
PUBLIC_CONTRACT_SCHEMA = "cg-public-task-contract/v1"


def load_task_contract(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    candidate = Path(path).expanduser()
    if not candidate.is_file():
        return {}
    try:
        value = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return _public_contract_from_instruction(value) if isinstance(value, dict) else {}


def _public_target_file(instruction: str) -> str:
    match = re.search(r"\bModify only\s+`?([^`\s,]+\.tex)`?", instruction, re.I)
    return match.group(1).strip() if match else ""


def _public_anchor(instruction: str) -> str:
    patterns = (
        r'(?:paragraph\s+containing\s+the\s+sentence|sentence)\s+"([^"]+)"',
        r'(?:paragraph\s+containing\s+the\s+sentence|sentence)\s+“([^”]+)”',
        r"(?:paragraph\s+containing\s+the\s+sentence|sentence)\s+``(.+?)''",
    )
    for pattern in patterns:
        match = re.search(pattern, instruction, re.I | re.S)
        if match:
            return re.sub(r"\s+", " ", match.group(1)).strip()
    return ""


def _public_artifact_forms(instruction: str) -> list[str]:
    text = instruction.lower()
    forms: set[str] = set()
    if re.search(r"\blocali[sz](?:e|ation|ed|ing)\b", text):
        forms.update({"paragraph", "prose"})
    if re.search(r"\b(?:equation|formula|mathematical|math)\b|\brelation\s+lines?\b", text):
        forms.add("equation")
    if re.search(r"\bstep-by-step\b.*\boutline\b|\baudit\s+outline\b|\bsolver\s+outline\b", text, re.S):
        forms.add("algorithm")
    if re.search(
        r"\btable\b|\btabular\b|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)[- ]column\b[^.;:]*\b(?:map|ledger)\b",
        text,
    ):
        forms.add("table")
    if re.search(r"\b(?:tikz|flow\s+diagram|flow\s+figure|native\s+editable\s+flow|diagram)\b", text):
        forms.update({"figure", "tikz"})
    if re.search(r"\b(?:lead-in|explanatory sentence|paragraph|prose|caption-style explanation)\b", text):
        forms.add("prose")
    return [
        form
        for form in ("algorithm", "equation", "figure", "paragraph", "prose", "table", "tikz")
        if form in forms
    ]


def _public_contract_from_instruction(raw: dict[str, Any]) -> dict[str, Any]:
    """Discard benchmark metadata and rebuild solver-visible facts from public text."""
    instruction = str(raw.get("public_instruction") or "").strip()
    if not instruction:
        return {}
    target_file = _public_target_file(instruction)
    insertion_anchor = _public_anchor(instruction)
    artifact_forms = _public_artifact_forms(instruction)
    return {
        "schema_version": PUBLIC_CONTRACT_SCHEMA,
        "public_instruction": instruction,
        "target_file": target_file,
        "insertion_anchor": insertion_anchor,
        "insertion_anchor_direction": "before" if re.search(r"\bbefore\b", instruction, re.I) else "after",
        "artifact_forms": artifact_forms,
        "contract_authority": "public_instruction",
        "agent_override_allowed": True,
        "field_provenance": {
            key: "public_instruction"
            for key, value in {
                "target_file": target_file,
                "insertion_anchor": insertion_anchor,
                "artifact_forms": artifact_forms,
            }.items()
            if value
        },
    }


def _count_value(raw: str) -> int | None:
    value = raw.strip().lower()
    if value.isdigit():
        return int(value)
    return NUMBER_WORDS.get(value)


def normalize_contract(contract: dict[str, Any]) -> dict[str, Any]:
    """Repair mechanical contract extraction errors without adding task facts."""
    if not contract:
        return {}
    normalized = copy.deepcopy(_public_contract_from_instruction(contract))
    instruction = str(normalized.get("public_instruction") or "")
    lowered = instruction.lower()
    bounds = normalized.setdefault("count_bounds", {})

    count_pattern = re.compile(
        r"(?P<lo>\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
        r"\s*(?:-|to)\s*"
        r"(?P<hi>\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
        r"\s+(?P<unit>relation\s+lines?|formula\s+lines?|nodes?|stages?|steps?)",
        re.I,
    )
    for match in count_pattern.finditer(instruction):
        minimum = _count_value(match.group("lo"))
        maximum = _count_value(match.group("hi"))
        if minimum is None or maximum is None:
            continue
        unit = match.group("unit").lower()
        prefix = lowered[max(0, match.start() - 80):match.start()]
        if "relation" in unit or "formula" in unit:
            key = "formula_lines"
        elif any(term in prefix for term in ("flow", "figure", "diagram")):
            key = "flow_nodes"
        else:
            key = "outline_steps"
        bounds.setdefault(key, {"min": minimum, "max": maximum})

    columns_match = re.search(
        r"columns?\s+(?:correspond(?:s|ing)?\s+to|are)\s+(.+?)(?:\.\s|$)",
        instruction,
        re.I | re.S,
    )
    columns = []
    if columns_match:
        columns = [
            re.sub(r"^and\s+", "", value.strip(), flags=re.I)
            for value in re.split(r"\s*,\s*|\s+and\s+", re.sub(r"\s+", " ", columns_match.group(1)).strip())
            if value.strip()
        ]
    column_match = re.search(
        r"(?:a\s+)?(?P<count>\d+|one|two|three|four|five|six|seven|eight|nine|ten)[- ]column\s+(?:table|map|ledger)",
        instruction,
        re.I,
    )
    expected_columns = _count_value(column_match.group("count")) if column_match else None
    if expected_columns and len(columns) >= expected_columns:
        columns = columns[:expected_columns]
    normalized["table_columns"] = [value.rstrip(" ;,.") for value in columns]
    parts_match = re.search(r"(?:consecutive\s+)?parts?\s*:\s*(.+?)(?:\.\s|$)", instruction, re.I | re.S)
    normalized["required_parts"] = (
        [
            re.sub(r"^(?:and\s+|a\s+|an\s+)", "", value.strip(), flags=re.I)
            for value in re.split(r"\s*;\s*", re.sub(r"\s+", " ", parts_match.group(1)).strip())
            if value.strip()
        ]
        if parts_match
        else []
    )
    normalized["forbidden_tokens"] = (
        [r"\includegraphics"]
        if re.search(r"(?:do not|without|no)\s+(?:use\s+|add\s+)?(?:\\\\)?includegraphics", instruction, re.I)
        else []
    )
    return normalized


def _line_number(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _keywords(contract: dict[str, Any]) -> set[str]:
    values = [
        str(contract.get("public_instruction") or ""),
        " ".join(str(item) for item in contract.get("required_parts") or []),
        " ".join(str(item) for item in contract.get("table_columns") or []),
    ]
    words = {
        word.lower()
        for word in re.findall(r"[A-Za-z][A-Za-z0-9_-]{3,}", " ".join(values))
        if word.lower() not in STOPWORDS
    }
    return words


def _source_blocks(text: str) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    occupied: list[tuple[int, int]] = []
    for match in ENV_RE.finditer(text):
        occupied.append(match.span())
        blocks.append(
            {
                "start": match.start(),
                "end": match.end(),
                "kind": "formula" if match.group(1).startswith(("equation", "align")) else match.group(1).rstrip("*"),
                "raw_text": match.group(0),
            }
        )
    for match in re.finditer(r"(?:^|\n\s*\n)([^\n].*?)(?=\n\s*\n|\Z)", text, re.S):
        paragraph_start, paragraph_end = match.span(1)
        if any(paragraph_start >= left and paragraph_end <= right for left, right in occupied):
            continue
        raw = match.group(1)
        boundaries = [0]
        boundaries.extend(
            item.end()
            for item in re.finditer(
                r"(?<=[.!?])\s+(?=(?:[A-Z]|%|\\(?:subsection|subsubsection|paragraph)))",
                raw,
            )
        )
        boundaries.append(len(raw))
        for left, right in zip(boundaries, boundaries[1:]):
            fragment = raw[left:right].strip()
            if not fragment:
                continue
            leading = len(raw[left:right]) - len(raw[left:right].lstrip())
            start = paragraph_start + left + leading
            if len(fragment) <= 700:
                blocks.append({"start": start, "end": start + len(fragment), "kind": "prose", "raw_text": fragment})
                continue
            for chunk_start in range(0, len(fragment), 700):
                chunk = fragment[chunk_start:chunk_start + 700]
                clipped = chunk.strip()
                if clipped:
                    offset = chunk_start + len(chunk) - len(chunk.lstrip())
                    blocks.append(
                        {
                            "start": start + offset,
                            "end": start + offset + len(clipped),
                            "kind": "prose",
                            "raw_text": clipped,
                        }
                    )
    return blocks


def build_evidence_atoms(
    *,
    source: Path,
    text: str,
    contract: dict[str, Any],
    anchor_line: int,
    limit: int = 24,
) -> list[dict[str, Any]]:
    keywords = _keywords(contract)
    ranked: list[tuple[float, dict[str, Any]]] = []
    for block in _source_blocks(text):
        raw = str(block["raw_text"])
        lowered = raw.lower()
        matched = sorted(term for term in keywords if term in lowered)
        start_line = _line_number(text, int(block["start"]))
        end_line = _line_number(text, int(block["end"]))
        distance = min(abs(start_line - anchor_line), abs(end_line - anchor_line))
        label_bonus = 3 if LABEL_RE.search(raw) else 0
        kind_bonus = 8 if block["kind"] in {"formula", "algorithm"} else 0
        proximity = max(0.0, 12.0 - min(distance, 36) / 3.0)
        semantic_bonus = 0
        if any(term in lowered for term in SELECTION_TERMS) and "timescale" in lowered:
            semantic_bonus += 6
        if any(term in lowered for term in ("rest-frame", "rest frame", "corrected by a factor")):
            semantic_bonus += 6
        if re.search(r"=\s*1\s*/\s*\\nu", raw):
            semantic_bonus += 8
        score = min(len(matched), 8) * 2 + label_bonus + kind_bonus + proximity + semantic_bonus
        if score <= 0:
            continue
        ranked.append((score, {**block, "matched_terms": matched, "start_line": start_line, "end_line": end_line}))
    ranked.sort(key=lambda item: (-item[0], item[1]["start_line"], item[1]["end_line"]))
    local_chain = [
        item
        for item in ranked
        if item[1]["kind"] == "prose"
        and int(item[1]["start_line"]) <= anchor_line <= int(item[1]["end_line"])
    ]
    local_spans = {(int(item[1]["start"]), int(item[1]["end"])) for item in local_chain}
    semantic_chain = [
        item
        for item in ranked
        if (int(item[1]["start"]), int(item[1]["end"])) not in local_spans
        and re.search(r"t[^=]{0,40}=\s*1\s*/\s*\\nu", str(item[1]["raw_text"]), re.I)
    ]
    semantic_spans = {(int(item[1]["start"]), int(item[1]["end"])) for item in semantic_chain}
    ordered = local_chain + semantic_chain + [
        item
        for item in ranked
        if (int(item[1]["start"]), int(item[1]["end"])) not in local_spans | semantic_spans
    ]

    atoms: list[dict[str, Any]] = []
    seen_spans: set[tuple[int, int]] = set()
    for _, block in ordered:
        span = (int(block["start"]), int(block["end"]))
        if span in seen_spans:
            continue
        seen_spans.add(span)
        raw = str(block["raw_text"])
        clipped = raw if len(raw) <= 700 else raw[:697] + "..."
        digest = hashlib.sha256(
            f"{source.name}:{block['start_line']}:{block['end_line']}:{raw}".encode("utf-8")
        ).hexdigest()[:10]
        lowered = raw.lower()
        transformations = ["verbatim", "derived", "audit_abstraction"]
        if any(term in lowered for term in SELECTION_TERMS):
            transformations.append("selection")
            if any(term in lowered for term in ("timescale", "inverse", "reciprocal")):
                transformations.append("selection_then_inverse")
        if any(term in lowered for term in ("corrected", "factor", "rest-frame", "rest frame")):
            transformations.append("scalar_correction")
        roles: list[str] = []
        if any(term in lowered for term in ("upper limit", "3-sigma", "3 sigma", "threshold")):
            roles.append("threshold")
        if any(term in lowered for term in ("exceed this upper limit", "exceeds this upper limit", "exceeds the", "comparison", "comparing")):
            roles.append("comparison")
        if (
            any(term in lowered for term in ("sector", "measurement", "candidate", "replicate", "trial"))
            and any(term in lowered for term in ("each", "among", "across", "separately", "multiple"))
        ):
            roles.append("selection_scope")
        if re.search(r"t[^=]{0,40}=\s*1\s*/\s*\\nu", raw, re.I):
            roles.append("frequency_to_timescale")
        if any(term in lowered for term in ("corrected", "rest-frame", "rest frame")):
            roles.append("correction")
        if any(term in lowered for term in ("unable", "constraint", "dependen", "caveat", "limitation")):
            roles.append("caveat")
        atoms.append(
            {
                "id": f"E-{digest}",
                "source_file": source.name,
                "start_line": block["start_line"],
                "end_line": block["end_line"],
                "kind": block["kind"],
                "raw_text": clipped,
                "labels": LABEL_RE.findall(raw),
                "matched_terms": block["matched_terms"],
                "allowed_transformations": transformations,
                "semantic_roles": roles,
                "authority": "exact_source_span",
            }
        )
        if len(atoms) >= limit:
            break
    return atoms


def manifest_template(contract: dict[str, Any]) -> dict[str, Any]:
    instruction = str(contract.get("public_instruction") or "").lower()
    forms = {str(item).lower() for item in contract.get("artifact_forms") or []}
    needs_flow = bool(forms.intersection({"figure", "tikz"}) or "flow diagram" in instruction)
    needs_table = "table" in forms or "table" in instruction
    needs_formula = bool(forms.intersection({"equation", "formula"}) or "equation" in instruction or "relation lines" in instruction)
    needs_outline = bool(
        "algorithm" in forms
        or "step-by-step" in instruction
        or any("outline" in str(part).lower() for part in contract.get("required_parts") or [])
    )
    return {
        "schema_version": "cg-artifact-manifest/v1",
        "lead_in": {"text": "", "evidence_ids": []},
        "formula_lines": [] if needs_formula else None,
        "outline": {"items": []} if needs_outline else None,
        "flow": {"caption": "", "label": "fig:cg-flow", "nodes": [], "edges": []} if needs_flow else None,
        "table": {
            "caption": "",
            "label": "tab:cg-summary",
            "columns": list(contract.get("table_columns") or []),
            "rows": [],
        } if needs_table else None,
        "report": {
            "all_high_risk_content_uses_evidence_ids": True,
            "unsupported_slots_are_omitted": True,
        },
    }


def manifest_item_schema() -> dict[str, Any]:
    return {
        "formula_line": {"latex": "<LaTeX fragment only>", "evidence_ids": ["E-..."], "transform": "verbatim|derived|audit_abstraction|selection_then_inverse|scalar_correction"},
        "outline_item": {"text": "<one source-grounded step>", "evidence_ids": ["E-..."]},
        "flow_node": {"id": "stable-id", "label": "<editable node label>", "evidence_ids": ["E-..."]},
        "flow_edge": {"from": "node-id", "to": "node-id", "claim": "<source-supported relationship>", "evidence_ids": ["E-..."]},
        "table_row": {"cells": ["one cell per column"], "evidence_ids": ["E-..."]},
    }


def _atom_text(evidence_ids: list[str], atoms: dict[str, dict[str, Any]]) -> str:
    return "\n".join(str(atoms[item]["raw_text"]) for item in evidence_ids if item in atoms).lower()


def _new_terms(text: str, evidence_text: str) -> list[str]:
    normalized = text.lower().replace("top 3", "top-3")
    evidence_normalized = evidence_text.lower().replace("top 3", "top-3")

    def contains(value: str, term: str) -> bool:
        return bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", value))

    return sorted(
        term
        for term in HIGH_RISK_TERMS
        if contains(normalized, term) and not contains(evidence_normalized, term)
    )


def _compact_latex(text: str) -> str:
    value = re.sub(r"(?m)%.*$", "", text.lower())
    value = re.sub(r"\\(?:begin|end)\{[^}]+\}", "", value)
    value = re.sub(r"\\(?:left|right|bigg?|biggg?|Bigg?|Biggg?)", "", value)
    value = re.sub(r"\\(?:textrm|mathrm|operatorname)\{([^{}]+)\}", r"\1", value)
    value = re.sub(r"\\rm\s*", "", value)
    value = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", value)
    return re.sub(r"\s+", "", value)


def _relation_terms(text: str) -> set[str]:
    return {
        word.lower()
        for word in re.findall(r"[A-Za-z][A-Za-z0-9_-]{3,}", text)
        if word.lower() not in RELATION_STOPWORDS
    }


def relation_support_count(text: str, evidence_text: str) -> int:
    return sum(term in evidence_text.lower() for term in _relation_terms(text))


def suggest_evidence_ids(
    text: str,
    evidence_atoms: list[dict[str, Any]],
    *,
    exclude: set[str] | None = None,
) -> list[str]:
    terms = _relation_terms(text)
    required = min(2, len(terms))
    if required == 0:
        return []
    excluded = exclude or set()
    ranked: list[tuple[int, str]] = []
    for atom in evidence_atoms:
        evidence_id = str(atom.get("id") or "")
        if not evidence_id or evidence_id in excluded:
            continue
        score = relation_support_count(text, str(atom.get("raw_text") or ""))
        if score >= required:
            ranked.append((score, evidence_id))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [evidence_id for _, evidence_id in ranked]


def _selects_inverse(text: str) -> bool:
    """Return whether prose selects an inverse instead of selecting then inverting."""
    for match in re.finditer(r"\b(?:largest|smallest|maximum|minimum)\b", text, re.I):
        tail = text[match.end():match.end() + 96]
        if re.search(r"(?:1\s*/|\\frac\s*\{\s*1\s*\}|reciprocal|inverse)", tail, re.I):
            return True
    return False


def _selection_scopes(text: str) -> set[str]:
    scopes: set[str] = set()
    for match in re.finditer(r"\b(?:largest|smallest|maximum|minimum)\b", text, re.I):
        tail = text[match.end():match.end() + 120].lower()
        for singular in ("sample", "dataset", "cohort", "sector", "measurement", "candidate", "trial", "replicate"):
            if re.search(rf"\b{singular}s?\b", tail):
                scopes.add(singular)
    return scopes


def _scope_is_explicit(scope: str, evidence_text: str) -> bool:
    plural = rf"{scope}s?"
    return bool(
        re.search(rf"\b(?:among|across|over|within|from|each)\b[^.\n]{{0,60}}\b{plural}\b", evidence_text)
        or re.search(rf"\b{plural}\b[^.\n]{{0,60}}\b(?:among|across|separately|each)\b", evidence_text)
    )


def validate_manifest(
    manifest: dict[str, Any],
    *,
    contract: dict[str, Any],
    evidence_atoms: list[dict[str, Any]],
) -> dict[str, Any]:
    atoms = {str(atom.get("id")): atom for atom in evidence_atoms}
    owners: list[dict[str, Any]] = []
    cited_ids: set[str] = set()

    def block(
        owner_id: str,
        reason: str,
        *,
        locus: str,
        evidence_ids: list[str] | None = None,
        suggested_evidence_ids: list[str] | None = None,
    ) -> None:
        owner = {
            "owner_id": owner_id,
            "status": "open",
            "blocking": True,
            "reason": reason,
            "locus": locus,
            "evidence_ids": evidence_ids or [],
        }
        if suggested_evidence_ids:
            owner["suggested_evidence_ids"] = suggested_evidence_ids[:3]
        owners.append(owner)

    def evidence_for(item: dict[str, Any], locus: str) -> tuple[list[str], str]:
        ids = [str(value) for value in item.get("evidence_ids") or []]
        cited_ids.update(ids)
        missing = [value for value in ids if value not in atoms]
        if not ids:
            block(f"missing_evidence:{locus}", "high-risk artifact component has no evidence atom", locus=locus)
        elif missing:
            block(
                f"unresolved_evidence:{locus}",
                "component cites unknown evidence atom ids: " + ",".join(missing),
                locus=locus,
                evidence_ids=ids,
            )
        return ids, _atom_text(ids, atoms)

    required_forms = {str(value).lower() for value in contract.get("artifact_forms") or []}
    lead_in = manifest.get("lead_in")
    if contract.get("required_parts") and (
        not isinstance(lead_in, dict) or not str(lead_in.get("text") or "").strip()
    ):
        block("lead_in_contract", "required lead-in is empty", locus="lead_in")
    if isinstance(lead_in, dict) and str(lead_in.get("text") or "").strip():
        ids, evidence_text = evidence_for(lead_in, "lead_in")
        new_terms = _new_terms(str(lead_in.get("text") or ""), evidence_text)
        if new_terms:
            block(
                "unsupported_terms:lead_in",
                "lead-in introduces unsupported high-risk terms: " + ",".join(new_terms),
                locus="lead_in",
                evidence_ids=ids,
            )

    formula_lines = manifest.get("formula_lines")
    if isinstance(formula_lines, list):
        bounds = (contract.get("count_bounds") or {}).get("formula_lines") or {}
        if bounds and not int(bounds.get("min", 0)) <= len(formula_lines) <= int(bounds.get("max", 10**6)):
            block(
                "formula_count_contract",
                f"formula line count {len(formula_lines)} is outside {bounds}",
                locus="formula_lines",
            )
        if required_forms.intersection({"equation", "formula"}) and not formula_lines:
            block("formula_content_empty", "runtime contract requires at least one formula line", locus="formula_lines")
        for index, item in enumerate(formula_lines, 1):
            if not isinstance(item, dict):
                block(f"formula_schema:{index}", "formula line must be an object", locus=f"formula_lines[{index}]")
                continue
            ids, evidence_text = evidence_for(item, f"formula_lines[{index}]")
            formula = str(item.get("latex") or "")
            transform = str(item.get("transform") or item.get("transformation") or "verbatim")
            allowed = set().union(*(atoms[value].get("allowed_transformations") or [] for value in ids if value in atoms))
            if transform not in allowed:
                block(
                    f"unsupported_transform:formula_{index}",
                    f"transform {transform!r} is not allowed by cited evidence",
                    locus=f"formula_lines[{index}]",
                    evidence_ids=ids,
                )
            new_terms = _new_terms(formula, evidence_text)
            if new_terms:
                block(
                    f"unsupported_terms:formula_{index}",
                    "formula introduces unsupported high-risk terms: " + ",".join(new_terms),
                    locus=f"formula_lines[{index}]",
                    evidence_ids=ids,
                )
            if transform == "verbatim" and _compact_latex(formula) not in _compact_latex(evidence_text):
                block(
                    f"verbatim_mismatch:formula_{index}",
                    "verbatim formula is not present in the cited source span",
                    locus=f"formula_lines[{index}]",
                    evidence_ids=ids,
                )
            if r"\\" in formula and r"\begin{cases}" not in formula:
                block(
                    f"multiple_relations:formula_{index}",
                    "one formula_lines item must contain exactly one relation and no row separator",
                    locus=f"formula_lines[{index}]",
                    evidence_ids=ids,
                )
            compact_formula = re.sub(r"\s+", "", formula.lower())
            if (
                "=" in compact_formula
                and re.search(r"(?:^|[^a-z])t(?:_|\{)", compact_formula)
                and r"\nu" in compact_formula
                and not re.search(r"\^\s*\{?-1\}?|1\s*/\s*\\nu|\\frac\s*\{\s*1\s*\}\s*\{\s*\\nu", formula)
            ):
                block(
                    f"frequency_timescale_relation:formula_{index}",
                    "a timescale-frequency equality must use the source-supported reciprocal relation, never t = nu",
                    locus=f"formula_lines[{index}]",
                    evidence_ids=ids,
                )
            has_aggregation = bool(re.search(r"(?<![A-Za-z{])\\(?:max|min|argmax|argmin)(?![A-Za-z])", formula))
            has_inverse = bool(re.search(r"\^\s*\{?-1\}?|\\frac\s*\{\s*1\s*\}", formula))
            if has_aggregation and has_inverse:
                compact_formula = re.sub(r"\s+", "", formula.lower())
                compact_evidence = re.sub(r"\s+", "", evidence_text)
                outer_inverse = bool(re.search(
                    r"[\[(]\\(?:max|min)(?:_\{?[^}\])]+\}?)?[^\])]*[\])]\^\{?-1\}?",
                    compact_formula,
                ))
                supported_outer_inverse = (
                    transform == "selection_then_inverse"
                    and outer_inverse
                    and any(term in evidence_text for term in SELECTION_TERMS)
                    and any(term in evidence_text for term in ("timescale", "inverse", "reciprocal"))
                )
                if compact_formula not in compact_evidence and not supported_outer_inverse:
                    block(
                        f"noncommuting_transform:formula_{index}",
                        "aggregation and inversion order is not supported by one cited source span",
                        locus=f"formula_lines[{index}]",
                        evidence_ids=ids,
                    )
            if "1+z" in re.sub(r"\s+", "", formula.lower()):
                directional_source = bool(re.search(
                    r"(?:divide|divided|multiply|multiplied|/\s*\(?1\s*\+\s*z|\\frac)",
                    evidence_text,
                ))
                if not directional_source:
                    block(
                        f"ambiguous_scalar_correction:formula_{index}",
                        "cited source names a (1+z) correction but does not support an operator direction",
                        locus=f"formula_lines[{index}]",
                        evidence_ids=ids,
                    )

    outline = manifest.get("outline")
    if isinstance(outline, dict):
        items = list(outline.get("items") or [])
        bounds = (contract.get("count_bounds") or {}).get("outline_steps") or {}
        if bounds and not int(bounds.get("min", 0)) <= len(items) <= int(bounds.get("max", 10**6)):
            block(
                "outline_count_contract",
                f"outline item count {len(items)} is outside {bounds}",
                locus="outline.items",
            )
        for index, item in enumerate(items, 1):
            if not isinstance(item, dict):
                block(f"outline_item_schema:{index}", "outline item must be an object", locus=f"outline.items[{index}]")
                continue
            ids, evidence_text = evidence_for(item, f"outline.items[{index}]")
            text = str(item.get("text") or "").strip()
            if not text:
                block(f"outline_item_empty:{index}", "outline item must contain text", locus=f"outline.items[{index}]", evidence_ids=ids)
                continue
            new_terms = _new_terms(text, evidence_text)
            if new_terms:
                block(
                    f"unsupported_terms:outline_item_{index}",
                    "outline item introduces unsupported terms: " + ",".join(new_terms),
                    locus=f"outline.items[{index}]",
                    evidence_ids=ids,
                )

    flow = manifest.get("flow")
    if isinstance(flow, dict):
        nodes = list(flow.get("nodes") or [])
        edges = list(flow.get("edges") or [])
        bounds = (contract.get("count_bounds") or {}).get("flow_nodes") or {}
        if bounds and not int(bounds.get("min", 0)) <= len(nodes) <= int(bounds.get("max", 10**6)):
            block("flow_node_count_contract", f"flow node count {len(nodes)} is outside {bounds}", locus="flow.nodes")
        if required_forms.intersection({"figure", "tikz"}) and (not nodes or not edges):
            block("flow_content_empty", "runtime contract requires non-empty flow nodes and edges", locus="flow")
        node_ids = {str(item.get("id")) for item in nodes if isinstance(item, dict)}
        for index, item in enumerate(nodes, 1):
            if not isinstance(item, dict):
                block(f"flow_node_schema:{index}", "flow node must be an object", locus=f"flow.nodes[{index}]")
                continue
            ids, evidence_text = evidence_for(item, f"flow.nodes[{index}]")
            node_label = str(item.get("label") or item.get("text") or "")
            new_terms = _new_terms(node_label, evidence_text)
            if new_terms:
                block(f"unsupported_terms:flow_node_{index}", "flow node introduces unsupported terms: " + ",".join(new_terms), locus=f"flow.nodes[{index}]", evidence_ids=ids)
        for index, item in enumerate(edges, 1):
            if not isinstance(item, dict):
                block(f"flow_edge_schema:{index}", "flow edge must be an object", locus=f"flow.edges[{index}]")
                continue
            ids, evidence_text = evidence_for(item, f"flow.edges[{index}]")
            if str(item.get("from") or "") not in node_ids or str(item.get("to") or "") not in node_ids:
                block(f"flow_edge_endpoint:{index}", "flow edge references an unknown node", locus=f"flow.edges[{index}]", evidence_ids=ids)
            edge_text = " ".join([str(item.get("label") or ""), str(item.get("claim") or "")])
            claim = str(item.get("claim") or "").strip()
            if not claim:
                block(
                    f"flow_edge_claim:{index}",
                    "flow edge must state the source-grounded relationship it represents",
                    locus=f"flow.edges[{index}]",
                    evidence_ids=ids,
                )
            else:
                claim_terms = _relation_terms(claim)
                supported_terms = {term for term in claim_terms if term in evidence_text}
                required_support = min(2, len(claim_terms))
                if claim_terms and len(supported_terms) < required_support:
                    suggestions = suggest_evidence_ids(claim, evidence_atoms, exclude=set(ids))
                    block(
                        f"unsupported_relation:flow_edge_{index}",
                        "flow edge relationship lacks lexical support in its cited source span",
                        locus=f"flow.edges[{index}]",
                        evidence_ids=ids,
                        suggested_evidence_ids=suggestions,
                    )
            new_terms = _new_terms(edge_text, evidence_text)
            if new_terms:
                block(f"unsupported_terms:flow_edge_{index}", "flow edge introduces unsupported terms: " + ",".join(new_terms), locus=f"flow.edges[{index}]", evidence_ids=ids)

    table = manifest.get("table")
    if isinstance(table, dict):
        expected_columns = [str(item).strip().lower() for item in contract.get("table_columns") or []]
        actual_columns = [str(item).strip().lower() for item in table.get("columns") or []]
        if expected_columns and actual_columns != expected_columns:
            block("table_column_contract", f"table columns {actual_columns!r} do not match {expected_columns!r}", locus="table.columns")
        if "table" in required_forms and not list(table.get("rows") or []):
            block("table_content_empty", "runtime contract requires at least one grounded table row", locus="table.rows")
        for index, item in enumerate(table.get("rows") or [], 1):
            if not isinstance(item, dict):
                block(f"table_row_schema:{index}", "table row must be an object", locus=f"table.rows[{index}]")
                continue
            ids, evidence_text = evidence_for(item, f"table.rows[{index}]")
            cells = [str(value) for value in item.get("cells") or []]
            if actual_columns and len(cells) != len(actual_columns):
                block(f"table_row_width:{index}", "table row cell count does not match columns", locus=f"table.rows[{index}]", evidence_ids=ids)
            new_terms = _new_terms(" ".join(cells), evidence_text)
            if new_terms:
                block(f"unsupported_terms:table_row_{index}", "table row introduces unsupported terms: " + ",".join(new_terms), locus=f"table.rows[{index}]", evidence_ids=ids)
            for cell_index, cell in enumerate(cells):
                if _selects_inverse(cell) and not _selects_inverse(evidence_text):
                    block(
                        f"noncommuting_transform:table_row_{index}_cell_{cell_index + 1}",
                        "table cell selects a reciprocal or inverse, but cited evidence supports selecting the source value first",
                        locus=f"table.rows[{index}].cells[{cell_index + 1}]",
                        evidence_ids=ids,
                    )
                unsupported_scopes = sorted(
                    scope for scope in _selection_scopes(cell) if not _scope_is_explicit(scope, evidence_text)
                )
                if unsupported_scopes:
                    block(
                        f"ambiguous_selection_scope:table_row_{index}_cell_{cell_index + 1}",
                        "selection scope is not explicit in cited evidence: " + ",".join(unsupported_scopes)
                        + "; cite the atom that names the comparison set and preserve that scope",
                        locus=f"table.rows[{index}].cells[{cell_index + 1}]",
                        evidence_ids=ids,
                    )
                column_name = actual_columns[cell_index] if cell_index < len(actual_columns) else ""
                if not any(term in column_name for term in ("limitation", "caveat", "boundary")):
                    continue
                terms = _relation_terms(cell)
                if terms and not any(term in evidence_text for term in terms):
                    block(
                        f"unsupported_cell:table_row_{index}_cell_{cell_index + 1}",
                        "limitation or caveat cell lacks lexical support in its cited source span",
                        locus=f"table.rows[{index}].cells[{cell_index + 1}]",
                        evidence_ids=ids,
                    )

    def strings(value: Any) -> list[str]:
        if isinstance(value, str):
            return [value]
        if isinstance(value, dict):
            return [text for child in value.values() for text in strings(child)]
        if isinstance(value, list):
            return [text for child in value for text in strings(child)]
        return []

    rendered_manifest = json.dumps(manifest, ensure_ascii=False)
    for value in strings(manifest):
        structural_value = value.replace(r"\begin{cases}", "").replace(r"\end{cases}", "")
        for token in STRUCTURAL_TOKENS:
            if token in structural_value:
                block(
                    "manifest_structure_escape",
                    f"manifest content contains renderer-owned structural token {token!r}",
                    locus="manifest",
                )
    for forbidden in contract.get("forbidden_tokens") or []:
        if str(forbidden) and str(forbidden) in rendered_manifest:
            block("forbidden_token", f"manifest contains forbidden token {forbidden!r}", locus="manifest")

    if required_forms.intersection({"equation", "formula"}) and not isinstance(formula_lines, list):
        block("formula_artifact_missing", "runtime contract requires formula content", locus="formula_lines")
    if "algorithm" in required_forms and not isinstance(outline, dict):
        block("outline_artifact_missing", "runtime contract requires a step-by-step outline", locus="outline")
    if isinstance(outline, dict) and "algorithm" in required_forms and not list(outline.get("items") or []):
        block("outline_content_empty", "runtime contract requires non-empty outline items", locus="outline.items")
    if required_forms.intersection({"figure", "tikz"}) and not isinstance(flow, dict):
        block("flow_artifact_missing", "runtime contract requires an editable flow artifact", locus="flow")
    if isinstance(flow, dict) and not required_forms.intersection({"figure", "tikz"}):
        block("unexpected_flow_artifact", "runtime contract does not request a flow artifact", locus="flow")
    if "table" in required_forms and not isinstance(table, dict):
        block("table_artifact_missing", "runtime contract requires a table artifact", locus="table")

    instruction = str(contract.get("public_instruction") or "").lower()
    if any(term in instruction for term in ("audit", "state-transition", "state transition")):
        available_roles = {
            str(role)
            for atom in atoms.values()
            for role in atom.get("semantic_roles") or []
            if str(role) in COVERAGE_ROLES
        }
        cited_roles = {
            str(role)
            for evidence_id in cited_ids
            for role in (atoms.get(evidence_id) or {}).get("semantic_roles") or []
        }
        for role in sorted(available_roles - cited_roles):
            role_ids = sorted(
                evidence_id
                for evidence_id, atom in atoms.items()
                if role in (atom.get("semantic_roles") or [])
            )
            block(
                f"missing_evidence_role:{role}",
                f"audit artifact omits the available {role} transition; cite and represent one of: "
                + ",".join(role_ids),
                locus="manifest",
                evidence_ids=role_ids,
            )

    return {
        "schema_version": "cg-semantic-guard/v1",
        "status": "fail" if owners else "pass",
        "closure_allowed": not owners,
        "blocking_owners": owners,
        "evidence_atom_count": len(atoms),
        "next_action": "repair_manifest_once" if owners else "render_apply_close",
    }
