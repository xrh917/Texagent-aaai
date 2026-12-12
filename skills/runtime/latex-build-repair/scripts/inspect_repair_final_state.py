#!/usr/bin/env python3
"""Inspect LaTeX repair final-state evidence for build-repair tasks."""
from __future__ import annotations

import argparse
import difflib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

SOURCE_OWNER_RE = re.compile(
    r"\\(appendix|setcounter\{page\}|addtocounter\{page\}|pagenumbering|"
    r"frontmatter|mainmatter|backmatter|phantomsection|refstepcounter|label|"
    r"renewcommand\{\\theH)"
)
GLOBAL_TOKEN_STATE_RE = re.compile(
    r"\\(?:catcode|mathcode|lccode|uccode|delcode|globaldefs)\b"
)
SHARED_STATE_FATAL_RE = re.compile(
    r"Missing\s+\\endcsname|Undefined\s+control\s+sequence|"
    r"Misplaced\s+\\(?:omit|noalign)|Extra\s+alignment\s+tab|"
    r"Runaway\s+argument",
    re.I,
)
PAGE_RESET_RE = re.compile(r"\\(?:setcounter\{page\}\{1\}|pagenumbering\{[^}]+\})")
TRANSITION_RE = re.compile(r"\\(appendix|frontmatter|mainmatter|backmatter)")
UNRESOLVED_PDF_RE = re.compile(r"\?\?|\[\?\]|\(\?\)")
LATEX_ERROR_RE = re.compile(r"^!\s|(?:LaTeX|Package|Class)\s+.*Error:", re.I)
# TeX primitives do not consistently prefix fatal diagnostics with ``!`` or
# ``LaTeX Error:``. Keep this list generic so it describes failure classes,
# rather than any particular benchmark case.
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
MISSING_RESOURCE_RE = re.compile(
    r"(?:LaTeX Warning:\s+)?File `[^']+' not found|No file [^\s.]+(?:\.[A-Za-z0-9]+)?\.|I can't find file",
    re.I,
)
TRANSIENT_MISSING_OUTPUT_RE = re.compile(
    r"No file [^\s.]+\.(?:aux|bbl|bcf|blg|fdb_latexmk|fls|lof|log|lot|nav|out|run\.xml|snm|synctex\.gz|toc|vrb|xdv)\.",
    re.I,
)
BIB_BLOCKING_WARNING_RE = re.compile(
    r"^(?:Warning--I didn't find a database entry for .*|"
    r"Warning--can't use .*|"
    r"I (?:couldn't open|found no) (?:database|style)|"
    r"Database file .* not found|"
    r".*---line \d+ of file .*)",
    re.I,
)
BIB_ADVISORY_WARNING_RE = re.compile(r"^Warning--(?:empty|missing|repeated|duplicate|entry|there's)", re.I)
LOG_PATTERNS = {
    "undefined_references": re.compile(r"(Reference|Hyper reference) `([^']+)' .*undefined"),
    "undefined_citations": re.compile(r"Citation `([^']+)' .*undefined"),
    "duplicate_destinations": re.compile(r"destination with the same identifier|duplicate destination", re.I),
    "rerun_warnings": re.compile(r"Rerun to get cross-references right|Label\(s\) may have changed", re.I),
}
LOG_SIGNAL_KEYS = (
    "undefined_references",
    "undefined_citations",
    "duplicate_destinations",
    "rerun_warnings",
    "latex_errors",
    "missing_resources",
)
TEX_PASS_START_RE = re.compile(
    r"^This is (?:pdfTeX|XeTeX|LuaTeX|LuaHBTeX)(?:,|\s)", re.I
)
CITATION_RE = re.compile(r"\\(?:cite\w*|nocite)(?:\s*\[[^\]]*\])*\s*\{([^}]*)\}")
LABEL_RE = re.compile(r"\\label\{([^}]+)\}")
REFERENCE_RE = re.compile(r"\\(?:ref|eqref|pageref|autoref|cref|Cref)\{([^}]+)\}")
BIB_ENTRY_RE = re.compile(r"@\w+\s*\{\s*([^,\s]+)", re.I)
BIBITEM_RE = re.compile(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}")


def _rel(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _run_text(cmd: list[str], cwd: Path) -> dict[str, Any]:
    try:
        completed = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=60)
        return {
            "available": True,
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }
    except FileNotFoundError:
        return {"available": False, "returncode": None, "stdout": "", "stderr": "tool not found"}
    except subprocess.TimeoutExpired:
        return {"available": True, "returncode": None, "stdout": "", "stderr": "timeout"}


def _scan_log_lines(lines: list[str], *, line_offset: int = 0) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {key: [] for key in LOG_SIGNAL_KEYS}
    for local_idx, line in enumerate(lines, 1):
        idx = line_offset + local_idx
        for key, pattern in LOG_PATTERNS.items():
            match = pattern.search(line)
            if match:
                entry: dict[str, Any] = {"line_number": idx, "line": line}
                if key == "undefined_references":
                    entry["key"] = match.group(2)
                elif key == "undefined_citations":
                    entry["key"] = match.group(1)
                out[key].append(entry)
        if LATEX_ERROR_RE.search(line) or TEX_PRIMITIVE_FATAL_RE.search(line):
            out["latex_errors"].append({"line_number": idx, "line": line})
        if (
            MISSING_RESOURCE_RE.search(line)
            and not TRANSIENT_MISSING_OUTPUT_RE.search(line)
            and not LATEX_ERROR_RE.search(line)
            and not TEX_PRIMITIVE_FATAL_RE.search(line)
        ):
            out["missing_resources"].append({"line_number": idx, "line": line})
    return out


def _scan_log(log_path: Path | None) -> dict[str, Any]:
    exists = bool(log_path and log_path.exists())
    out: dict[str, Any] = {
        "path": str(log_path) if log_path else "",
        "exists": exists,
        "tex_pass_count": 0,
        "persistent_scope": "none",
        "transient_diagnostics": {key: [] for key in LOG_SIGNAL_KEYS},
        "undefined_references": [],
        "undefined_citations": [],
        "duplicate_destinations": [],
        "rerun_warnings": [],
        "latex_errors": [],
        "missing_resources": [],
    }
    if not exists or log_path is None:
        return out
    lines = log_path.read_text(errors="ignore").splitlines()
    pass_starts = [index for index, line in enumerate(lines) if TEX_PASS_START_RE.search(line)]
    final_start = pass_starts[-1] if pass_starts else 0
    persistent = _scan_log_lines(lines[final_start:], line_offset=final_start)
    all_passes = _scan_log_lines(lines)
    for key in LOG_SIGNAL_KEYS:
        out[key] = persistent[key]
        persistent_rows = {(entry["line_number"], entry["line"]) for entry in persistent[key]}
        out["transient_diagnostics"][key] = [
            entry
            for entry in all_passes[key]
            if (entry["line_number"], entry["line"]) not in persistent_rows
        ]
    out["tex_pass_count"] = len(pass_starts) if pass_starts else 1
    out["persistent_scope"] = "final_tex_pass" if pass_starts else "entire_log"
    for entry in out["latex_errors"][:3]:
        line_index = max(0, int(entry["line_number"]) - 1)
        entry["context"] = lines[max(0, line_index - 2) : min(len(lines), line_index + 5)]
    return out


def _read_build_status(build_exit: int | None, status_file: Path | None) -> dict[str, Any]:
    """Resolve the authoritative configured-build exit status.

    A CLI value wins over a status file. The file accepts either a plain
    integer or a small JSON object containing ``exit_code``. Any missing or
    malformed value remains unknown and therefore cannot pass closure.
    """
    if build_exit is not None:
        return {"known": True, "exit_code": build_exit, "source": "cli"}
    if status_file is None:
        return {"known": False, "exit_code": None, "source": "unknown"}
    try:
        raw = status_file.read_text(encoding="utf-8").strip()
    except OSError:
        return {"known": False, "exit_code": None, "source": "unknown"}
    if not raw:
        return {"known": False, "exit_code": None, "source": "unknown"}
    try:
        value: Any
        if raw.startswith("{"):
            value = json.loads(raw).get("exit_code")
        else:
            value = raw
        parsed = int(value)
    except (ValueError, TypeError, json.JSONDecodeError):
        return {"known": False, "exit_code": None, "source": "unknown"}
    return {"known": True, "exit_code": parsed, "source": "status_file"}


def _scan_bibliography(
    repo: Path,
    root_path: Path | None,
    artifact_root: Path | None = None,
) -> dict[str, Any]:
    blg_path: Path | None = None
    if root_path is not None and artifact_root is not None:
        candidate = artifact_root / root_path.with_suffix(".blg").name
        if candidate.is_file():
            blg_path = candidate
    if blg_path is None and root_path is not None:
        blg_path = root_path.with_suffix(".blg")
    out: dict[str, Any] = {
        "path": str(blg_path) if blg_path else "",
        "exists": bool(blg_path and blg_path.exists()),
        "owner_actionable_warnings": [],
        "advisory_warnings": [],
    }
    if not blg_path or not blg_path.exists():
        return out
    lines = blg_path.read_text(errors="ignore").splitlines()
    for idx, line in enumerate(lines, 1):
        stripped = line.strip()
        if BIB_BLOCKING_WARNING_RE.search(stripped):
            out["owner_actionable_warnings"].append(
                {"line_number": idx, "line": line, "file": _rel(blg_path, repo)}
            )
        elif BIB_ADVISORY_WARNING_RE.search(stripped):
            out["advisory_warnings"].append(
                {"line_number": idx, "line": line, "file": _rel(blg_path, repo)}
            )
    return out


def _iter_source_files(root: Path) -> list[Path]:
    skip_dirs = {".git", "__pycache__", "build", "dist", "output", "outputs", "_minted"}
    files: list[Path] = []
    for path in root.rglob("*"):
        if any(part in skip_dirs for part in path.relative_to(root).parts):
            continue
        if path.is_file() and path.suffix in {".tex", ".sty", ".cls"}:
            files.append(path)
    return sorted(files)


def _without_comment(line: str) -> str:
    for index, char in enumerate(line):
        if char != "%":
            continue
        slash_count = 0
        cursor = index - 1
        while cursor >= 0 and line[cursor] == "\\":
            slash_count += 1
            cursor -= 1
        if slash_count % 2 == 0:
            return line[:index]
    return line


def _source_inventory(root: Path, files: list[Path]) -> dict[str, Any]:
    citations: dict[str, dict[str, Any]] = {}
    references: dict[str, dict[str, Any]] = {}
    labels: dict[str, list[dict[str, Any]]] = {}
    bibliography_keys: set[str] = set()
    bibliography_files: list[str] = []

    for path in files:
        for line_number, raw_line in enumerate(path.read_text(errors="ignore").splitlines(), 1):
            line = _without_comment(raw_line)
            for match in CITATION_RE.finditer(line):
                for key in match.group(1).split(","):
                    key = key.strip()
                    if key and key != "*" and "\\" not in key:
                        citations.setdefault(
                            key,
                            {"key": key, "file": _rel(path, root), "line_number": line_number},
                        )
            for match in REFERENCE_RE.finditer(line):
                key = match.group(1).strip()
                if key and "\\" not in key:
                    references.setdefault(
                        key,
                        {"key": key, "file": _rel(path, root), "line_number": line_number},
                    )
            for match in LABEL_RE.finditer(line):
                key = match.group(1).strip()
                if key:
                    labels.setdefault(key, []).append(
                        {"key": key, "file": _rel(path, root), "line_number": line_number}
                    )

    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix not in {".bib", ".bbl"}:
            continue
        if any(part in {".git", "__pycache__", "build", "dist", "output", "outputs"} for part in path.relative_to(root).parts):
            continue
        bibliography_files.append(_rel(path, root))
        text = path.read_text(errors="ignore")
        pattern = BIB_ENTRY_RE if path.suffix == ".bib" else BIBITEM_RE
        bibliography_keys.update(match.group(1).strip() for match in pattern.finditer(text))

    bibliography_checkable = bool(bibliography_files)
    missing_citations: list[dict[str, Any]] = []
    if bibliography_checkable:
        sorted_bibliography_keys = sorted(bibliography_keys)
        for key in sorted(citations):
            if key in bibliography_keys:
                continue
            entry = dict(citations[key])
            entry["existing_key_candidates"] = difflib.get_close_matches(
                key,
                sorted_bibliography_keys,
                n=3,
                cutoff=0.72,
            )
            missing_citations.append(entry)
    missing_references = [references[key] for key in sorted(references) if key not in labels]
    duplicate_labels = [
        {"key": key, "owners": owners}
        for key, owners in sorted(labels.items())
        if len(owners) > 1
    ]
    return {
        "files_scanned": len(files),
        "bibliography_files": bibliography_files,
        "bibliography_checkable": bibliography_checkable,
        "citation_key_count": len(citations),
        "citation_uses": [citations[key] for key in sorted(citations)],
        "bibliography_key_count": len(bibliography_keys),
        "label_count": len(labels),
        "reference_key_count": len(references),
        "reference_uses": [references[key] for key in sorted(references)],
        "citations_missing_from_bibliography": missing_citations,
        "references_missing_from_labels": missing_references,
        "duplicate_labels": duplicate_labels,
    }


def _token_state_rank(entry: dict[str, Any], root_file: str) -> tuple[int, int, str, int]:
    construct_rank = {
        "catcode": 0,
        "mathcode": 1,
        "globaldefs": 2,
        "lccode": 3,
        "uccode": 3,
        "delcode": 3,
    }.get(str(entry.get("construct", "")), 4)
    file_name = str(entry.get("file", ""))
    path = Path(file_name)
    if file_name == root_file:
        location_rank = 0
    elif path.name.lower() in {"preamble.tex", "setup.tex", "macros.tex"}:
        location_rank = 1
    elif path.suffix.lower() == ".tex":
        location_rank = 2
    else:
        location_rank = 3
    return construct_rank, location_rank, file_name, int(entry.get("line_number") or 0)


def _scan_source(root: Path, root_path: Path | None = None) -> dict[str, Any]:
    owner_hits: list[dict[str, Any]] = []
    page_reset_candidates: list[dict[str, Any]] = []
    global_token_state_hits: list[dict[str, Any]] = []
    root_file = _rel(root_path, root) if root_path is not None else ""
    files = _iter_source_files(root)
    for path in files:
        lines = path.read_text(errors="ignore").splitlines()
        for idx, line in enumerate(lines, 1):
            code_line = _without_comment(line)
            state_match = GLOBAL_TOKEN_STATE_RE.search(code_line)
            if state_match:
                global_token_state_hits.append(
                    {
                        "file": _rel(path, root),
                        "line_number": idx,
                        "line": line,
                        "construct": state_match.group(0).lstrip("\\"),
                    }
                )
            if not SOURCE_OWNER_RE.search(line):
                continue
            hit = {"file": _rel(path, root), "line_number": idx, "line": line}
            owner_hits.append(hit)
            if PAGE_RESET_RE.search(line):
                prev_window = "\n".join(lines[max(0, idx - 4) : idx - 1])
                next_window = "\n".join(lines[idx : min(len(lines), idx + 3)])
                nearby = prev_window + "\n" + next_window
                nearby_code = "\n".join(_without_comment(part) for part in nearby.splitlines())
                candidate = {
                    **hit,
                    "near_transition": bool(TRANSITION_RE.search(nearby)),
                    "nearby_context": nearby.strip(),
                    "explicit_restart_evidence": bool(
                        re.search(
                            r"(restart|reset).{0,40}(appendix|page)|intentional.{0,40}page",
                            nearby_code,
                            re.I,
                        )
                    ),
                }
                page_reset_candidates.append(candidate)
    ranked_state_hits = sorted(
        global_token_state_hits,
        key=lambda entry: _token_state_rank(entry, root_file),
    )
    return {
        "files_scanned": len(files),
        "owner_hits": owner_hits,
        "page_reset_candidates": page_reset_candidates,
        "global_token_state_hits": ranked_state_hits[:3],
        "preferred_global_token_state_hit": ranked_state_hits[0] if ranked_state_hits else None,
        "inventory": _source_inventory(root, files),
    }


def _preferred_upstream_owner(
    log_result: dict[str, Any],
    source_result: dict[str, Any],
) -> dict[str, Any] | None:
    fatal_entries = list(log_result.get("latex_errors") or [])
    fatal_text = " ".join(str(entry.get("line", "")) for entry in fatal_entries[:3])
    preferred = source_result.get("preferred_global_token_state_hit")
    if not preferred or not SHARED_STATE_FATAL_RE.search(fatal_text):
        return None
    return {
        "owner_type": "shared_global_token_state_candidate",
        "file": preferred["file"],
        "line_number": preferred["line_number"],
        "construct": preferred["construct"],
        "line": preferred["line"],
        "confidence": "candidate",
        "reason": "a fatal TeX signature co-occurs with a high-priority global token-state mutation",
        "recommended_action": "inspect this exact source line once and repair it when it explains the fatal",
        "fatal_context": [
            line
            for entry in fatal_entries[:1]
            for line in list(entry.get("context") or [entry.get("line", "")])
        ],
    }


def _owner(
    owner_type: str,
    *,
    reason: str,
    recommended_action: str,
    file: str = "",
    line_number: int | None = None,
    key: str = "",
    evidence: dict[str, Any] | None = None,
    blocking: bool = True,
) -> dict[str, Any]:
    identity = [owner_type, file or "global", str(line_number or 0), key or "none"]
    return {
        "owner_id": ":".join(identity),
        "type": owner_type,
        "status": "open" if blocking else "advisory",
        "blocking": blocking,
        "file": file,
        "line_number": line_number,
        "key": key,
        "reason": reason,
        "recommended_action": recommended_action,
        "evidence": evidence or {},
    }


def _source_advisory_owners(source_result: dict[str, Any]) -> list[dict[str, Any]]:
    """Return static source findings without promoting them to task faults.

    A repository-wide scan is useful for diagnosis, but it cannot establish
    that a finding caused the current task failure.  The configured build log
    or a verified PDF transition must provide that causal evidence.
    """
    owners: list[dict[str, Any]] = []
    inventory = source_result["inventory"]
    for entry in inventory["citations_missing_from_bibliography"]:
        owners.append(
            _owner(
                "source_citation_key_mismatch",
                file=entry["file"],
                line_number=entry["line_number"],
                key=entry["key"],
                reason="citation key is absent from the available bibliography data",
                recommended_action="inspect only if the current build log names this citation as unresolved",
                evidence=entry,
                blocking=False,
            )
        )
    for entry in inventory["references_missing_from_labels"]:
        owners.append(
            _owner(
                "source_reference_label_mismatch",
                file=entry["file"],
                line_number=entry["line_number"],
                key=entry["key"],
                reason="reference target is absent from the source label inventory",
                recommended_action="inspect only if the current build log names this reference as unresolved",
                evidence=entry,
                blocking=False,
            )
        )
    for entry in inventory["duplicate_labels"]:
        first = entry["owners"][0]
        owners.append(
            _owner(
                "duplicate_source_label",
                file=first["file"],
                line_number=first["line_number"],
                key=entry["key"],
                reason="the same source label has multiple owners",
                recommended_action="inspect only when the current build or PDF reports the duplicate destination",
                evidence=entry,
                blocking=False,
            )
        )
    for candidate in source_result["page_reset_candidates"]:
        if not candidate.get("near_transition") or candidate.get("explicit_restart_evidence"):
            continue
        owners.append(
            _owner(
                "unclassified_page_reset",
                file=candidate["file"],
                line_number=candidate["line_number"],
                reason="page numbering is reset at a document transition without positive restart evidence",
                recommended_action=(
                    "inspect only; require task, template, class, or verified PDF evidence before editing"
                ),
                evidence={
                    "line": candidate["line"],
                    "near_transition": True,
                    "explicit_restart_evidence": False,
                },
                blocking=False,
            )
        )
    return owners


def _log_mentions_key(entries: list[dict[str, Any]], key: str) -> bool:
    return any(key and key in str(entry.get("line", "")) for entry in entries)


def _short_namespace_base_candidate(key: str) -> str:
    """Return a conservative base for a delimiter-separated namespace suffix."""
    match = re.fullmatch(r"(.+)[_:-]([A-Za-z]{1,3})", key)
    if match is None:
        return ""
    base = match.group(1)
    if len(base) < 6 or not any(char.isdigit() for char in base):
        return ""
    return base


def _compound_namespace_transition_owners(
    source_result: dict[str, Any],
    log_result: dict[str, Any],
) -> list[dict[str, Any]]:
    """Escalate two exact source targets only when both risks corroborate."""
    citation_uses = {
        str(entry.get("key", "")): entry
        for entry in source_result["inventory"].get("citation_uses", [])
    }
    reset_candidates = [
        entry
        for entry in source_result.get("page_reset_candidates", [])
        if entry.get("near_transition") and not entry.get("explicit_restart_evidence")
    ]
    if not reset_candidates:
        return []

    for log_entry in log_result.get("undefined_citations", []):
        key = str(log_entry.get("key", ""))
        base_candidate = _short_namespace_base_candidate(key)
        citation = citation_uses.get(key)
        if not base_candidate or citation is None:
            continue
        reset = next(
            (entry for entry in reset_candidates if entry.get("file") == citation.get("file")),
            None,
        )
        if reset is None:
            continue
        citation_evidence = {
            **citation,
            "existing_key_candidates": [base_candidate],
            "corroborating_log": log_entry,
            "corroborating_transition_reset": {
                "file": reset["file"],
                "line_number": reset["line_number"],
            },
        }
        return [
            _owner(
                "source_citation_namespace_candidate",
                file=citation["file"],
                line_number=citation["line_number"],
                key=key,
                reason=(
                    "a persistent delimiter-suffixed citation and an independent transition reset "
                    "co-occur in the same root source"
                ),
                recommended_action=(
                    "restore the citation to the repository-supported base candidate; "
                    "do not create or copy bibliography data"
                ),
                evidence=citation_evidence,
            ),
            _owner(
                "corroborated_page_reset",
                file=reset["file"],
                line_number=reset["line_number"],
                reason=(
                    "the transition reset co-occurs with an independently evidenced "
                    "namespace-shifted citation in the same root source"
                ),
                recommended_action=(
                    "remove the transition reset unless positive template or task evidence requires it"
                ),
                evidence={
                    "source_candidate": reset,
                    "corroborating_citation": {
                        "file": citation["file"],
                        "line_number": citation["line_number"],
                        "key": key,
                    },
                },
            ),
        ]
    return []


def _source_blocking_owners(
    source_result: dict[str, Any],
    log_result: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return source owners only when the current log supplies causal evidence."""
    if log_result is None:
        return []
    owners: list[dict[str, Any]] = []
    inventory = source_result["inventory"]
    for entry in inventory["citations_missing_from_bibliography"]:
        if _log_mentions_key(log_result.get("undefined_citations", []), entry["key"]):
            candidates = list(entry.get("existing_key_candidates") or [])
            owners.append(
                _owner(
                    "source_citation_key_mismatch",
                    file=entry["file"],
                    line_number=entry["line_number"],
                    key=entry["key"],
                    reason="the current final build names this missing citation key",
                    recommended_action=(
                        "restore the cited key to an existing bibliography key candidate; do not add a bibliography file"
                        if candidates
                        else "repair the cited key or its directly required bibliography resource"
                    ),
                    evidence=entry,
                )
            )
    for entry in inventory["references_missing_from_labels"]:
        if _log_mentions_key(log_result.get("undefined_references", []), entry["key"]):
            owners.append(
                _owner(
                    "source_reference_label_mismatch",
                    file=entry["file"],
                    line_number=entry["line_number"],
                    key=entry["key"],
                    reason="the current final build names this missing reference label",
                    recommended_action="repair the reference or its directly required source label owner",
                    evidence=entry,
                )
            )
    for entry in inventory["duplicate_labels"]:
        if _log_mentions_key(log_result.get("duplicate_destinations", []), entry["key"]):
            first = entry["owners"][0]
            owners.append(
                _owner(
                    "duplicate_source_label",
                    file=first["file"],
                    line_number=first["line_number"],
                    key=entry["key"],
                    reason="the current build names this duplicated source label",
                    recommended_action="make the duplicate label owners unique without removing content",
                    evidence=entry,
                )
            )
    existing_ids = {owner["owner_id"] for owner in owners}
    existing_citation_locations = {
        (owner.get("file"), owner.get("line_number"), owner.get("key"))
        for owner in owners
        if owner.get("type") == "source_citation_key_mismatch"
    }
    for owner in _compound_namespace_transition_owners(source_result, log_result):
        if (
            owner.get("type") == "source_citation_namespace_candidate"
            and (owner.get("file"), owner.get("line_number"), owner.get("key"))
            in existing_citation_locations
        ):
            continue
        if owner["owner_id"] not in existing_ids:
            owners.append(owner)
            existing_ids.add(owner["owner_id"])
    return owners


def _closure_result(
    log_result: dict[str, Any],
    source_result: dict[str, Any],
    pdf_result: dict[str, Any],
    bibliography_result: dict[str, Any],
    build_status: dict[str, Any],
) -> dict[str, Any]:
    owners: list[dict[str, Any]] = []
    advisory_owners = _source_advisory_owners(source_result)
    if not build_status["known"]:
        owners.append(
            _owner(
                "build_status_unknown",
                reason="the configured build exit status is unavailable",
                recommended_action="run the checked build wrapper and retain its authoritative exit status",
                evidence=build_status,
            )
        )
    elif build_status["exit_code"] != 0:
        owners.append(
            _owner(
                "configured_build_failed",
                reason="the configured build returned a nonzero exit status",
                recommended_action="repair the first fatal or directly evidenced shared upstream owner",
                evidence=build_status,
            )
        )

    log_owner_specs = (
        ("latex_errors", "persistent_latex_error", "repair the first persistent fatal owner"),
        ("missing_resources", "persistent_missing_resource", "repair the source selector or provide the required resource"),
        ("undefined_references", "persistent_undefined_reference", "repair the persistent reference owner"),
        ("undefined_citations", "persistent_undefined_citation", "repair the persistent citation or bibliography owner"),
        ("duplicate_destinations", "persistent_duplicate_destination", "repair the anchor or counter owner"),
        ("rerun_warnings", "persistent_rerun_warning", "run only the required convergence step or repair the unstable owner"),
    )
    for log_key, owner_type, action in log_owner_specs:
        entries = log_result[log_key]
        if not entries:
            continue
        entry = entries[0]
        owners.append(
            _owner(
                owner_type,
                line_number=entry["line_number"],
                reason=f"the final TeX pass contains {log_key.replace('_', ' ')}",
                recommended_action=action,
                evidence=entry,
            )
        )

    for entry in bibliography_result["owner_actionable_warnings"]:
        owners.append(
            _owner(
                "persistent_bibliography_warning",
                file=entry["file"],
                line_number=entry["line_number"],
                reason="the bibliography stage contains an owner-actionable warning",
                recommended_action="repair the bibliography owner and reconverge once",
                evidence=entry,
            )
        )
    # Static source scans are advisory unless the same owner is named by the
    # current final build evidence.  This prevents a class-internal regex hit
    # or an unrelated citation from becoming an edit mandate.
    owners.extend(_source_blocking_owners(source_result, log_result))
    if pdf_result.get("unresolved_markers"):
        entry = pdf_result["unresolved_markers"][0]
        owners.append(
            _owner(
                "pdf_unresolved_marker",
                line_number=entry["line_number"],
                reason="the current PDF contains an unresolved marker",
                recommended_action="repair the source owner and regenerate the PDF",
                evidence=entry,
            )
        )
    page_transition = pdf_result.get("page_transition") or {}
    if page_transition.get("restart_detected"):
        page_candidates = [
            candidate
            for candidate in source_result.get("page_reset_candidates", [])
            if candidate.get("near_transition") and not candidate.get("explicit_restart_evidence")
        ]
        page_candidate = page_candidates[0] if page_candidates else {}
        owners.append(
            _owner(
                "verified_page_reset" if page_candidate else "pdf_page_restart",
                file=str(page_candidate.get("file", "")),
                line_number=page_candidate.get("line_number"),
                reason="verified PDF evidence shows page numbering restarting at a document transition",
                recommended_action="repair the page-numbering owner or provide an explicit output contract",
                evidence={
                    "source_candidate": page_candidate,
                    "restart_hits": page_transition.get("restart_hits", []),
                },
            )
        )

    owner_ids = [owner["owner_id"] for owner in owners]
    return {
        "allowed": not owners,
        "status": "closed" if not owners else "blocked",
        "blocking_owner_count": len(owners),
        "blocking_owner_ids": owner_ids,
        "blocking_owners": owners,
        "advisory_owner_count": len(advisory_owners),
        "advisory_owner_ids": [owner["owner_id"] for owner in advisory_owners],
        "advisory_owners": advisory_owners,
    }


def _extract_standalone_page_tokens(layout_text: str) -> list[dict[str, Any]]:
    tokens: list[dict[str, Any]] = []
    for idx, line in enumerate(layout_text.splitlines(), 1):
        stripped = line.strip()
        if re.fullmatch(r"[0-9ivxlcdmIVXLCDM]+", stripped):
            tokens.append({"line_number": idx, "value": stripped})
    return tokens


def _detect_page_restart(layout_text: str) -> dict[str, Any]:
    lines = layout_text.splitlines()
    transition_lines = [
        {"line_number": idx, "line": line.strip()}
        for idx, line in enumerate(lines, 1)
        if re.match(r"^\s*(References|Appendix|[A-Z]\.\s+\S+)", line)
    ]
    page_tokens = _extract_standalone_page_tokens(layout_text)
    restart_hits: list[dict[str, Any]] = []
    for transition in transition_lines:
        tline = transition["line_number"]
        after = [token for token in page_tokens if tline < token["line_number"] <= tline + 20]
        before = [token for token in page_tokens if tline - 80 <= token["line_number"] < tline]
        if not after:
            continue
        first_after = after[0]
        if first_after["value"] not in {"1", "i", "I"}:
            continue
        numeric_before = [int(token["value"]) for token in before if token["value"].isdigit()]
        if numeric_before and max(numeric_before) > 1:
            restart_hits.append(
                {
                    "transition": transition,
                    "first_after": first_after,
                    "previous_numeric_max": max(numeric_before),
                }
            )
    return {
        "transition_lines": transition_lines,
        "standalone_page_tokens": page_tokens,
        "restart_detected": bool(restart_hits),
        "restart_hits": restart_hits,
    }


def _scan_pdf(root: Path, pdf_path: Path | None, *, mode: str = "full") -> dict[str, Any]:
    out: dict[str, Any] = {
        "path": str(pdf_path) if pdf_path else "",
        "exists": bool(pdf_path and pdf_path.exists()),
        "pdfinfo": {"available": False, "returncode": None, "stdout": "", "stderr": ""},
        "unresolved_markers": [],
    }
    if not pdf_path or not pdf_path.exists():
        return out
    info = _run_text(["pdfinfo", str(pdf_path)], cwd=root)
    out["pdfinfo"] = info
    text_result = _run_text(["pdftotext", str(pdf_path), "-"], cwd=root)
    out["pdftotext"] = {
        "available": text_result["available"],
        "returncode": text_result["returncode"],
        "stderr": text_result["stderr"],
    }
    if text_result["available"] and text_result["returncode"] == 0:
        for idx, line in enumerate(text_result["stdout"].splitlines(), 1):
            if UNRESOLVED_PDF_RE.search(line):
                out["unresolved_markers"].append({"line_number": idx, "line": line})
    if mode == "full":
        layout_result = _run_text(["pdftotext", "-layout", str(pdf_path), "-"], cwd=root)
        out["pdftotext_layout"] = {
            "available": layout_result["available"],
            "returncode": layout_result["returncode"],
            "stderr": layout_result["stderr"],
        }
        out["page_transition"] = (
            _detect_page_restart(layout_result["stdout"])
            if layout_result["available"] and layout_result["returncode"] == 0
            else {"transition_lines": [], "standalone_page_tokens": [], "restart_detected": False, "restart_hits": []}
        )
    return out


def _needs_targeted_page_transition_check(
    source_result: dict[str, Any],
    log_result: dict[str, Any],
    build_status: dict[str, Any],
) -> bool:
    """Escalate one PDF check only for a corroborated compound closure risk."""
    if not build_status.get("known") or build_status.get("exit_code") != 0:
        return False
    has_unclassified_reset = any(
        candidate.get("near_transition") and not candidate.get("explicit_restart_evidence")
        for candidate in source_result.get("page_reset_candidates", [])
    )
    has_persistent_namespace_signal = any(
        log_result.get(key)
        for key in ("undefined_references", "undefined_citations", "duplicate_destinations")
    )
    return has_unclassified_reset and has_persistent_namespace_signal


def _repair_plan(
    log_result: dict[str, Any],
    source_result: dict[str, Any],
    closure: dict[str, Any],
) -> dict[str, Any]:
    result_marker_types = {"build_status_unknown", "configured_build_failed"}
    editable_source_types = {
        "source_citation_key_mismatch",
        "source_reference_label_mismatch",
        "duplicate_source_label",
        "unclassified_page_reset",
        "verified_page_reset",
        "source_citation_namespace_candidate",
        "corroborated_page_reset",
    }
    owners = list(closure.get("blocking_owners") or [])
    result_markers = [owner for owner in owners if owner.get("type") in result_marker_types]
    editable_owners = [owner for owner in owners if owner.get("type") in editable_source_types]
    fatal_symptoms = [
        owner
        for owner in owners
        if owner not in result_markers and owner not in editable_owners
    ]
    edit_targets = [
        {
            "target_id": owner["owner_id"],
            "owner_type": owner["type"],
            "file": owner.get("file", ""),
            "line_number": owner.get("line_number"),
            "key": owner.get("key", ""),
            "existing_key_candidates": list(
                (owner.get("evidence") or {}).get("existing_key_candidates") or []
            ),
            "recommended_action": owner.get("recommended_action", ""),
        }
        for owner in editable_owners
    ]
    preferred = _preferred_upstream_owner(log_result, source_result)
    if preferred is not None:
        edit_targets.append(
            {
                "target_id": "preferred_upstream_owner",
                **preferred,
            }
        )
    return {
        "result_marker_owner_ids": [owner["owner_id"] for owner in result_markers],
        "fatal_symptom_owner_ids": [owner["owner_id"] for owner in fatal_symptoms],
        "editable_source_owner_ids": [owner["owner_id"] for owner in editable_owners],
        "advisory_owner_ids": list(closure.get("advisory_owner_ids") or []),
        "preferred_upstream_owner": preferred,
        "first_batch_edit_targets": edit_targets,
        "first_batch_must_cover_all_edit_targets": bool(edit_targets),
        "first_batch_must_address_fatal_owner": bool(fatal_symptoms),
        "advisory_findings_are_not_edit_targets": True,
        "residual_owner_requires_absence_from_initial_receipt": True,
    }


def _triage_result(
    log_result: dict[str, Any],
    source_result: dict[str, Any],
    pdf_result: dict[str, Any],
    bibliography_result: dict[str, Any],
    build_status: dict[str, Any],
    closure: dict[str, Any],
) -> dict[str, Any]:
    reasons: list[str] = []
    if not build_status["known"]:
        reasons.append("build_status_unknown")
    elif build_status["exit_code"] != 0:
        reasons.append("build_failed")
    if log_result["latex_errors"] or log_result["missing_resources"]:
        reasons.append("missing_resource_or_latex_error")
    if any(log_result[key] for key in ("undefined_references", "undefined_citations", "duplicate_destinations", "rerun_warnings")):
        reasons.append("log_ref_cite_anchor_or_rerun_signal")
    if bibliography_result["owner_actionable_warnings"]:
        reasons.append("bibliography_warning_signal")
    inventory = source_result["inventory"]
    if inventory["citations_missing_from_bibliography"]:
        reasons.append("source_citation_key_mismatch")
    if inventory["references_missing_from_labels"] or inventory["duplicate_labels"]:
        reasons.append("source_reference_or_label_mismatch")
    if any(
        candidate.get("near_transition") and not candidate.get("explicit_restart_evidence")
        for candidate in source_result["page_reset_candidates"]
    ):
        reasons.append("page_or_anchor_source_risk")
    if pdf_result.get("unresolved_markers"):
        reasons.append("pdf_unresolved_marker")
    return {
        "fast_path_allowed": not reasons and closure["allowed"],
        "deep_check_reasons": reasons,
        "closure_allowed": closure["allowed"],
        "blocking_owner_ids": closure["blocking_owner_ids"],
        "advisory_owner_ids": closure.get("advisory_owner_ids", []),
        "repair_plan": _repair_plan(log_result, source_result, closure),
    }


def inspect_final_state(
    repo_root: str | Path,
    root: str = "",
    pdf: str = "",
    log: str = "",
    mode: str = "full",
    build_exit: int | None = None,
    build_status_file: str | Path = "",
    artifact_root: str | Path = "",
) -> dict[str, Any]:
    if mode not in {"full", "triage", "inventory"}:
        raise ValueError("mode must be 'full', 'triage', or 'inventory'")
    repo = Path(repo_root).resolve()
    root_path = (repo / root).resolve() if root else None
    pdf_path = (repo / pdf).resolve() if pdf else None
    log_path = (repo / log).resolve() if log else None
    if root_path and not pdf_path:
        pdf_path = root_path.with_suffix(".pdf")
    if root_path and not log_path:
        log_path = root_path.with_suffix(".log")
    status_path = (repo / build_status_file).resolve() if build_status_file else None
    artifact_root_path = Path(artifact_root).expanduser().resolve() if artifact_root else None

    source_result = _scan_source(repo, root_path)
    if mode == "inventory":
        advisory_owners = _source_advisory_owners(source_result)
        return {
            "mode": mode,
            "repo_root": str(repo),
            "root": str(root_path) if root_path else "",
            "inventory": source_result["inventory"],
            "page_reset_candidates": source_result["page_reset_candidates"],
            "required_owners": [],
            "required_owner_ids": [],
            "advisory_owners": advisory_owners,
            "advisory_owner_ids": [owner["owner_id"] for owner in advisory_owners],
        }
    log_result = _scan_log(log_path)
    build_status = _read_build_status(build_exit, status_path)
    pdf_mode = (
        "full"
        if mode == "triage"
        and _needs_targeted_page_transition_check(source_result, log_result, build_status)
        else mode
    )
    pdf_result = _scan_pdf(repo, pdf_path, mode=pdf_mode)
    bibliography_result = _scan_bibliography(repo, root_path, artifact_root_path)
    closure = _closure_result(log_result, source_result, pdf_result, bibliography_result, build_status)
    triage = _triage_result(
        log_result,
        source_result,
        pdf_result,
        bibliography_result,
        build_status,
        closure,
    )
    if mode == "triage":
        return {
            "mode": mode,
            "repo_root": str(repo),
            "root": str(root_path) if root_path else "",
            "log": log_result,
            "bibliography": bibliography_result,
            "source": source_result,
            "pdf": pdf_result,
            "build_status": build_status,
            "triage": triage,
            "closure_allowed": closure["allowed"],
            "closure": closure,
        }
    page_transition = pdf_result.get("page_transition") or {
        "transition_lines": [],
        "standalone_page_tokens": [],
        "restart_detected": False,
        "restart_hits": [],
    }

    fixable_page_reset = [
        owner
        for owner in closure["blocking_owners"]
        if owner["type"]
        in {
            "unclassified_page_reset",
            "verified_page_reset",
            "corroborated_page_reset",
            "pdf_page_restart",
        }
    ]
    page_state_status = "closed"
    recommended_action = ""
    if fixable_page_reset:
        page_state_status = "in_scope_repair_owner"
        recommended_action = "remove page reset or preserve only with explicit template/source contract evidence"

    blocking_log = any(
        log_result[key]
        for key in (
            "undefined_references",
            "undefined_citations",
            "duplicate_destinations",
            "rerun_warnings",
            "latex_errors",
            "missing_resources",
        )
    )
    build_blocking = not build_status["known"] or build_status["exit_code"] != 0
    blocking_bibliography = bool(bibliography_result["owner_actionable_warnings"])
    blocking_source_inventory = any(
        owner["type"]
        in {"source_citation_key_mismatch", "source_reference_label_mismatch", "duplicate_source_label"}
        for owner in closure["blocking_owners"]
    )
    advisory_source_inventory = bool(closure.get("advisory_owners"))
    unresolved_pdf = bool(pdf_result.get("unresolved_markers"))
    final_state = {
        "build_log": {
            "status": "open" if (blocking_log or build_blocking) else "closed",
            "blocking": blocking_log or build_blocking,
            "build_status": build_status,
        },
        "bibliography_warnings": {
            "status": "open" if blocking_bibliography else "closed",
            "blocking": blocking_bibliography,
        },
        "source_reference_inventory": {
            "status": "open" if blocking_source_inventory else ("advisory" if advisory_source_inventory else "closed"),
            "blocking": blocking_source_inventory,
            "advisory": advisory_source_inventory,
        },
        "pdf_unresolved_markers": {
            "status": "open" if unresolved_pdf else "closed",
            "blocking": unresolved_pdf,
        },
        "page_numbering_pdf_visible": {
            "status": page_state_status,
            "recommended_action": recommended_action,
            "blocking": page_state_status == "in_scope_repair_owner",
        },
    }
    return {
        "mode": mode,
        "repo_root": str(repo),
        "root": str(root_path) if root_path else "",
        "log": log_result,
        "build_status": build_status,
        "bibliography": bibliography_result,
        "source": source_result,
        "pdf": {key: value for key, value in pdf_result.items() if key != "page_transition"},
        "page_transition": page_transition,
        "triage": triage,
        "final_state": final_state,
        "closure_allowed": closure["allowed"],
        "closure": closure,
    }


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect LaTeX build-repair final-state evidence.")
    parser.add_argument("--repo", default=".", help="Repository/workspace root.")
    parser.add_argument("--root", default="", help="Root .tex file relative to repo.")
    parser.add_argument("--pdf", default="", help="PDF file relative to repo. Defaults from --root.")
    parser.add_argument("--log", default="", help="Log file relative to repo. Defaults from --root.")
    parser.add_argument(
        "--build-exit",
        type=int,
        default=None,
        help="Authoritative exit code from the configured build command.",
    )
    parser.add_argument(
        "--build-status-file",
        default="",
        help="File containing the configured build exit code (plain integer or JSON exit_code).",
    )
    parser.add_argument(
        "--mode",
        choices=("full", "triage", "inventory"),
        default="full",
        help="Use inventory before editing and triage for the low-cost closure gate.",
    )
    parser.add_argument(
        "--artifact-root",
        default="",
        help="Fresh controlled build-output directory containing bibliography artifacts.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    result = inspect_final_state(
        args.repo,
        root=args.root,
        pdf=args.pdf,
        log=args.log,
        mode=args.mode,
        build_exit=args.build_exit,
        build_status_file=args.build_status_file,
        artifact_root=args.artifact_root,
    )
    json.dump(result, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
