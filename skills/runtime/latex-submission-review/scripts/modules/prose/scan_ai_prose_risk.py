#!/usr/bin/env python3
"""Generate deterministic AI-prose risk candidates for a LaTeX repository."""

from __future__ import annotations

import argparse
import hashlib
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import yaml


INPUT_RE = re.compile(r"\\(?:input|include)\s*\{(?P<path>[^{}]+)\}")
SECTION_RE = re.compile(r"\\(?:section|subsection|subsubsection)\*?\{(?P<title>[^{}]+)\}")
CAPTION_RE = re.compile(r"\\caption(?:\[[^\]]*\])?\{(?P<text>[^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", re.DOTALL)
FOOTNOTE_RE = re.compile(r"\\footnote\{(?P<text>[^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", re.DOTALL)
ENV_RE = re.compile(
    r"\\begin\{(?P<env>abstract|acknowledgments?|declaration|ethics|limitations?)\}"
    r"(?P<text>.*?)"
    r"\\end\{(?P=env)\}",
    re.DOTALL | re.IGNORECASE,
)
COMMAND_RE = re.compile(r"\\[A-Za-z@]+\*?(?:\[[^\]]*\])?(?:\{[^{}]*\})?")
COMMENT_RE = re.compile(r"(?<!\\)%.*$")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    "build",
    "dist",
    "output",
    "outputs",
    "_minted",
}

PROMPT_RESIDUE_PATTERNS = [
    r"\bas an ai language model\b",
    r"\bi cannot access\b",
    r"\bhere is (?:a|the) revised version\b",
    r"\bsure, here is\b",
    r"\bi will now\b",
    r"\bthe user asked\b",
    r"\bwe need to mention\b",
    r"\bmaybe add a citation\b",
    r"\bthis section should\b",
    r"\[insert citation here\]",
    r"\btodo:\s*verify\b",
]

GENERIC_PHRASES = [
    "provides valuable insights",
    "makes a significant contribution",
    "important problem",
    "cannot be overstated",
    "opens new avenues",
    "paves the way",
    "demonstrates effectiveness",
]

PROMOTIONAL_PHRASES = [
    "revolutionized",
    "dramatically improves",
    "fully solves",
    "outperforms all baselines",
    "groundbreaking",
    "revolutionary",
    "comprehensive solution",
]

VAGUE_MARKERS = [
    "comprehensive",
    "robust",
    "significant",
    "crucial",
    "important",
    "valuable",
    "seamless",
    "novel",
]

VAGUE_VERBS = [
    "leverage",
    "leverages",
    "enhance",
    "enhances",
    "facilitate",
    "facilitates",
    "enable",
    "enables",
    "unlock",
    "unlocks",
]

TRANSITIONS = [
    "furthermore",
    "moreover",
    "additionally",
    "in conclusion",
    "it is important to note",
]

EVIDENCE_TOKENS_RE = re.compile(
    r"(?:\\(?:cite\w*|ref|cref|Cref|autoref)\b|"
    r"\\(?:begin\{(?:table|figure|equation|align)|label)\b|"
    r"\b(?:table|figure|fig\.|section|appendix|dataset|benchmark|metric|reference)\b|"
    r"\d+(?:\.\d+)?\s*(?:%|x|times|points?)?)",
    re.IGNORECASE,
)


def _rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha_manifest(paths: Iterable[Path], root: Path) -> Dict[str, str]:
    return {_rel(path, root): _hash_file(path) for path in sorted(paths)}


def _resolve_tex_path(root: Path, current: Path, raw: str) -> Path:
    raw = raw.strip()
    candidate = (current.parent / raw).resolve()
    if candidate.suffix != ".tex":
        candidate = candidate.with_suffix(".tex")
    if candidate.exists():
        return candidate
    root_candidate = (root / raw).resolve()
    if root_candidate.suffix != ".tex":
        root_candidate = root_candidate.with_suffix(".tex")
    return root_candidate


def _guess_main_tex(root: Path) -> Path:
    candidates = sorted(root.glob("*.tex"))
    for candidate in candidates:
        text = _read(candidate)
        if "\\documentclass" in text and "\\begin{document}" in text:
            return candidate.resolve()
    if not candidates:
        raise FileNotFoundError(f"No .tex files found in {root}")
    return candidates[0].resolve()


def _discover_tex_files(root: Path, main_tex: Path) -> Tuple[List[Path], List[str]]:
    seen: Set[Path] = set()
    ordered: List[Path] = []
    gaps: List[str] = []

    def visit(path: Path, source: Optional[Path] = None) -> None:
        resolved = path.resolve()
        if resolved in seen:
            return
        if not resolved.exists():
            if source is not None:
                gaps.append(f"{_rel(source, root)} includes missing file {path}")
            return
        seen.add(resolved)
        ordered.append(resolved)
        text = _read(resolved)
        for match in INPUT_RE.finditer(text):
            visit(_resolve_tex_path(root, resolved, match.group("path")), resolved)

    visit(main_tex)
    return ordered, gaps


def _discover_auxiliary_text_files(root: Path) -> List[Path]:
    paths: List[Path] = []
    for path in root.rglob("*"):
        if any(part in SKIP_DIRS for part in path.relative_to(root).parts):
            continue
        if not path.is_file():
            continue
        lower = path.name.lower()
        if path.suffix == ".bbl" or "checklist" in lower or "supplement" in lower:
            if path.suffix in {".tex", ".bbl", ".txt", ".md"}:
                paths.append(path.resolve())
    return sorted(set(paths))


def _strip_comments(text: str) -> str:
    return "\n".join(COMMENT_RE.sub("", line) for line in text.splitlines())


def _latex_to_text(text: str) -> str:
    text = _strip_comments(text)
    text = text.replace("~", " ")
    text = re.sub(r"\\(?:cite\w*|ref|cref|Cref|autoref)\*?(?:\[[^\]]*\])*\{[^{}]*\}", " [REF] ", text)
    text = COMMAND_RE.sub(" ", text)
    text = re.sub(r"[{}$]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _line_for_offset(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _current_section(lines: Sequence[str], line_number: int) -> str:
    section = ""
    for line in lines[:line_number]:
        match = SECTION_RE.search(line)
        if match:
            section = _latex_to_text(match.group("title"))
    return section


def _split_sentences(text: str) -> List[str]:
    cleaned = _latex_to_text(text)
    if not cleaned:
        return []
    return [piece.strip() for piece in SENTENCE_SPLIT_RE.split(cleaned) if piece.strip()]


def _paragraphs(lines: Sequence[str]) -> List[Tuple[int, str]]:
    paragraphs: List[Tuple[int, str]] = []
    current: List[str] = []
    start_line = 1
    for idx, line in enumerate(lines, 1):
        if not line.strip():
            if current:
                paragraphs.append((start_line, "\n".join(current)))
                current = []
            start_line = idx + 1
            continue
        if not current:
            start_line = idx
        current.append(line)
    if current:
        paragraphs.append((start_line, "\n".join(current)))
    return paragraphs


def _contains_any(text: str, phrases: Sequence[str]) -> Optional[str]:
    lowered = text.lower()
    for phrase in phrases:
        if phrase in lowered:
            return phrase
    return None


def _marker_hits(text: str, markers: Sequence[str]) -> List[str]:
    lowered = text.lower()
    hits: List[str] = []
    for marker in markers:
        if re.search(rf"\b{re.escape(marker)}\b", lowered):
            hits.append(marker)
    return hits


def _has_evidence(text: str) -> bool:
    return bool(EVIDENCE_TOKENS_RE.search(text))


def _add_candidate_findings(
    findings: List[Dict[str, Any]],
    *,
    rel: str,
    section: str,
    line_start: int,
    line_end: int,
    raw_text: str,
    full: bool,
) -> None:
    cleaned = _latex_to_text(raw_text)
    if not cleaned:
        return
    lowered = cleaned.lower()

    def add(**kwargs: Any) -> None:
        findings.append(_base_finding(index=len(findings) + 1, **kwargs))

    residue = _contains_any(lowered, PROMPT_RESIDUE_PATTERNS)
    if residue is None:
        for pattern in PROMPT_RESIDUE_PATTERNS:
            if re.search(pattern, lowered):
                residue = pattern
                break
    if residue:
        add(
            checkpoint_id="C08",
            category="ai_inner_monologue_leakage",
            severity="major",
            file=rel,
            section=section,
            line_start=line_start,
            line_end=line_end,
            evidence_text=cleaned,
            diagnosis="Possible prompt residue, editing instruction, or generation-process text appears in submitted material.",
            action_type="human_review",
            required_evidence=["author confirmation before removal or replacement"],
            confidence=0.9,
            requires_human_review=True,
        )
        return

    generic_phrase = _contains_any(lowered, GENERIC_PHRASES)
    marker_hits = _marker_hits(cleaned, VAGUE_MARKERS)
    vague_verb_hits = _marker_hits(cleaned, VAGUE_VERBS)
    if generic_phrase or (len(marker_hits) + len(vague_verb_hits) >= 2 and not _has_evidence(raw_text)):
        add(
            checkpoint_id="C02",
            category="low_information_expression",
            severity="warning",
            file=rel,
            section=section,
            line_start=line_start,
            line_end=line_end,
            evidence_text=cleaned,
            diagnosis="Sentence contains generic academic phrasing or vague markers without local evidence tokens.",
            action_type="specificity_injection",
            required_evidence=["method name", "metric", "table or figure reference", "scope limitation"],
            confidence=0.7,
        )

    claim_markers = ["improves", "improve", "effective", "evaluation", "benchmark", "performance"]
    if any(marker in lowered for marker in claim_markers) and not _has_evidence(raw_text):
        add(
            checkpoint_id="C04",
            category="claim_evidence_gap",
            severity="warning",
            file=rel,
            section=section,
            line_start=line_start,
            line_end=line_end,
            evidence_text=cleaned,
            diagnosis="Claim-like sentence lacks an obvious citation, number, table, figure, metric, or scope anchor.",
            action_type="evidence_grounding_review",
            required_evidence=["repo-local evidence or human confirmation"],
            confidence=0.62,
            requires_human_review=True,
        )

    promotional = _contains_any(lowered, PROMOTIONAL_PHRASES)
    if promotional:
        add(
            checkpoint_id="C05",
            category="overclaim_promotional_language",
            severity="warning",
            file=rel,
            section=section,
            line_start=line_start,
            line_end=line_end,
            evidence_text=cleaned,
            diagnosis="Promotional or universal wording may exceed the evidence scope.",
            action_type="claim_calibration",
            required_evidence=["supported scope", "reference configuration", "metric", "result table"],
            confidence=0.72,
            requires_human_review=True,
        )

    if full:
        llm_markers = _marker_hits(
            cleaned,
            VAGUE_MARKERS
            + ["delve", "intricate", "underscore", "pivotal", "realm", "meticulous", "nuanced"],
        )
        if len(llm_markers) >= 2:
            add(
                checkpoint_id="C01",
                category="llm_marker_vocabulary",
                severity="info",
                file=rel,
                section=section,
                line_start=line_start,
                line_end=line_end,
                evidence_text=cleaned,
                diagnosis="Multiple marker words appear in a short span; this is only a weak style signal.",
                action_type="lexical_marker_review",
                confidence=0.5,
            )
        transition = _contains_any(lowered, TRANSITIONS)
        if transition:
            add(
                checkpoint_id="C03",
                category="mechanical_transition",
                severity="info",
                file=rel,
                section=section,
                line_start=line_start,
                line_end=line_end,
                evidence_text=cleaned,
                diagnosis="Mechanical transition may be padding unless it encodes a real logical relation.",
                action_type="transition_compression",
                confidence=0.55,
            )
        if re.search(r"\b(results?|discussion|conclusion)\b", section.lower()) and not _has_evidence(raw_text):
            add(
                checkpoint_id="C06",
                category="section_function_mismatch",
                severity="warning",
                file=rel,
                section=section,
                line_start=line_start,
                line_end=line_end,
                evidence_text=cleaned,
                diagnosis="Section-local prose may not provide the evidence or function expected for this section.",
                action_type="section_function_review",
                required_evidence=["section-specific evidence"],
                confidence=0.58,
                requires_human_review=True,
            )
        weak_subject = re.search(
            r"\b(?:this|it|these|those)\b\s+(?:is|are|was|were|can|could|may)\b|"
            r"\b(?:we|our method|our framework)\b\s+(?:leverage|leverages|enable|enables|facilitate|facilitates)\b",
            lowered,
        )
        if weak_subject and vague_verb_hits:
            add(
                checkpoint_id="C07",
                category="weak_information_flow",
                severity="info",
                file=rel,
                section=section,
                line_start=line_start,
                line_end=line_end,
                evidence_text=cleaned,
                diagnosis="Weak subject plus vague verb may obscure the actor or technical mechanism.",
                action_type="reader_expectation_review",
                confidence=0.5,
            )


def _base_finding(
    *,
    index: int,
    checkpoint_id: str,
    category: str,
    severity: str,
    file: str,
    section: str,
    line_start: int,
    line_end: int,
    evidence_text: str,
    diagnosis: str,
    action_type: str,
    required_evidence: Optional[List[str]] = None,
    confidence: float = 0.65,
    requires_human_review: bool = False,
) -> Dict[str, Any]:
    return {
        "finding_id": f"AISTYLE-{index:04d}",
        "checkpoint_id": checkpoint_id,
        "category": category,
        "severity": severity,
        "confidence": confidence,
        "location": {
            "file": file,
            "section": section,
            "paragraph_id": f"{file}:{line_start}",
            "line_start": line_start,
            "line_end": line_end,
            "pdf_page": None,
        },
        "evidence_text": evidence_text.strip(),
        "diagnosis": diagnosis,
        "basis": {
            "rule_source": "style_risk_heuristic",
            "explanation": "Deterministic candidate generated by scan_ai_prose_risk.py; agent review is required before final classification or author-facing suggestion.",
        },
        "review_action": {
            "action_type": action_type,
            "required_evidence": required_evidence or [],
            "suggested_author_action": "Review local context, confirm the risk, then decide whether to suggest author-side calibration or withhold the finding.",
        },
        "preserve": {
            "citations": True,
            "numbers": True,
            "labels": True,
            "macros": True,
            "technical_terms": True,
            "latex_environments": True,
        },
        "requires_human_review": requires_human_review,
        "agent_review": {
            "required": True,
            "reason": "script_candidate_requires_semantic_review",
        },
        "final_status": "open",
    }


def _scan_file(root: Path, path: Path, full: bool) -> List[Dict[str, Any]]:
    text = _read(path)
    lines = text.splitlines()
    rel = _rel(path, root)
    findings: List[Dict[str, Any]] = []

    def add(**kwargs: Any) -> None:
        findings.append(_base_finding(index=len(findings) + 1, **kwargs))

    for idx, line in enumerate(lines, 1):
        _add_candidate_findings(
            findings,
            rel=rel,
            section=_current_section(lines, idx),
            line_start=idx,
            line_end=idx,
            raw_text=line,
            full=full,
        )

    for pattern in (CAPTION_RE, FOOTNOTE_RE, ENV_RE):
        for match in pattern.finditer(text):
            line_start = _line_for_offset(text, match.start())
            line_end = _line_for_offset(text, match.end())
            raw = match.groupdict().get("text", match.group(0))
            _add_candidate_findings(
                findings,
                rel=rel,
                section=_current_section(lines, line_start),
                line_start=line_start,
                line_end=line_end,
                raw_text=raw,
                full=full,
            )

    for line_start, paragraph in _paragraphs(lines):
        sentences = _split_sentences(paragraph)
        if len(sentences) < 2:
            continue
        starts = [sentence.split(" ", 1)[0].lower().strip(",") for sentence in sentences if sentence]
        transition_count = sum(1 for sentence in sentences if _contains_any(sentence.lower(), TRANSITIONS))
        if transition_count >= 1 and len(sentences) >= 2:
            add(
                checkpoint_id="C09",
                category="neighboring_sentence_cohesion",
                severity="warning",
                file=rel,
                section=_current_section(lines, line_start),
                line_start=line_start,
                line_end=line_start + paragraph.count("\n"),
                evidence_text=_latex_to_text(paragraph),
                diagnosis="Paragraph contains transition-driven local flow; agent should verify whether adjacent sentences have a real logical relation.",
                action_type="discourse_cohesion_review",
                required_evidence=["three-sentence local context"],
                confidence=0.58,
                requires_human_review=True,
            )
        if len(starts) >= 3 and Counter(starts).most_common(1)[0][1] >= 3:
            add(
                checkpoint_id="C09",
                category="neighboring_sentence_cohesion",
                severity="warning",
                file=rel,
                section=_current_section(lines, line_start),
                line_start=line_start,
                line_end=line_start + paragraph.count("\n"),
                evidence_text=_latex_to_text(paragraph),
                diagnosis="Repeated sentence openings may indicate mechanical local structure.",
                action_type="discourse_cohesion_review",
                required_evidence=["paragraph-level rhetorical role"],
                confidence=0.56,
                requires_human_review=True,
            )

    return findings


def _renumber_findings(findings: List[Dict[str, Any]]) -> None:
    for index, finding in enumerate(findings, 1):
        finding["finding_id"] = f"AISTYLE-{index:04d}"


def _severity_counts(findings: Iterable[Dict[str, Any]]) -> Dict[str, int]:
    counts = {"major": 0, "warning": 0, "info": 0}
    for finding in findings:
        severity = finding.get("severity", "info")
        counts[severity] = counts.get(severity, 0) + 1
    return counts


def _findings_by_checkpoint(findings: Iterable[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = defaultdict(int)
    for finding in findings:
        counts[str(finding["checkpoint_id"])] += 1
    return dict(sorted(counts.items()))


def _sections_with_highest_risk(findings: Iterable[Dict[str, Any]]) -> List[str]:
    counts: Counter[str] = Counter()
    for finding in findings:
        section = finding.get("location", {}).get("section") or "(unknown)"
        counts[section] += 1
    return [section for section, _ in counts.most_common(5)]


def scan_repository(repo_root: str | Path, main_tex: Optional[str] = None, full: bool = False) -> Dict[str, Any]:
    root = Path(repo_root).resolve()
    main_path = (root / main_tex).resolve() if main_tex else _guess_main_tex(root)
    tex_files, coverage_gaps = _discover_tex_files(root, main_path)
    aux_files = _discover_auxiliary_text_files(root)
    included_paths = sorted(set(tex_files + aux_files))
    pre_manifest = _sha_manifest(included_paths, root)

    findings: List[Dict[str, Any]] = []
    for path in included_paths:
        findings.extend(_scan_file(root, path, full=full))

    findings.append(
        _base_finding(
            index=len(findings) + 1,
            checkpoint_id="C10",
            category="risk_calibration",
            severity="info",
            file=_rel(main_path, root),
            section="",
            line_start=1,
            line_end=1,
            evidence_text="Risk calibration: script findings are candidates, not AI-authorship evidence.",
            diagnosis="All deterministic findings require agent review before final classification or author-facing suggestion.",
            action_type="human_review",
            confidence=1.0,
            requires_human_review=False,
        )
    )
    _renumber_findings(findings)

    post_manifest = _sha_manifest(included_paths, root)
    changed = sorted(path for path, digest in pre_manifest.items() if post_manifest.get(path) != digest)
    coverage_status = "pass" if not coverage_gaps else "warning"
    integrity_status = "pass" if not changed else "fail"

    return {
        "schema_version": "1.0",
        "repo_id": root.name,
        "paper_title": "",
        "audit_time": datetime.now(timezone.utc).isoformat(),
        "diagnosis_mode": "read_only",
        "scanner": {
            "name": "scan_ai_prose_risk.py",
            "mode": "full" if full else "mvp",
            "candidate_policy": "script_candidate_requires_semantic_review",
        },
        "system_requirements": {
            "repository_coverage": {
                "status": coverage_status,
                "included_files": [_rel(path, root) for path in included_paths],
                "excluded_files": [],
                "unreadable_files": [],
                "coverage_gaps": coverage_gaps,
            },
            "read_only_integrity": {
                "status": integrity_status,
                "changed_files_during_diagnosis": changed,
                "pre_run_hash_manifest": pre_manifest,
                "post_run_hash_manifest": post_manifest,
            },
        },
        "summary": {
            "total_findings": len(findings),
            "severity_counts": _severity_counts(findings),
            "findings_by_checkpoint": _findings_by_checkpoint(findings),
            "sections_with_highest_risk": _sections_with_highest_risk(findings),
            "human_review_required": any(finding.get("agent_review", {}).get("required") for finding in findings),
        },
        "findings": findings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo_root", type=Path)
    parser.add_argument("--main-tex", dest="main_tex")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--full", action="store_true", help="include optional C01/C03/C06/C07 checkpoints")
    args = parser.parse_args()

    audit = scan_repository(args.repo_root, main_tex=args.main_tex, full=args.full)
    payload = yaml.safe_dump(audit, sort_keys=False, allow_unicode=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
