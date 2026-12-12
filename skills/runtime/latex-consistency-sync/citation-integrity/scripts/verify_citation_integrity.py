#!/usr/bin/env python3
"""Run offline citation-integrity audit orchestration."""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
from pathlib import Path
from typing import Any, Dict, Mapping, Optional


SCRIPT_DIR = Path(__file__).resolve().parent
DOI_RE = re.compile(r"10\.\d{4,9}/\S+", re.IGNORECASE)
ARXIV_RE = re.compile(r"(?:arxiv:)?(\d{4}\.\d{4,5}(?:v\d+)?)", re.IGNORECASE)
GENERIC_CLAIM_TOKENS = {
    "agent",
    "agents",
    "benchmark",
    "benchmarks",
    "data",
    "dataset",
    "datasets",
    "framework",
    "gui",
    "model",
    "models",
    "scale",
    "scaling",
    "system",
    "systems",
    "task",
    "tasks",
    "web",
}
CONFIRMED_ISSUE_TYPES = {
    "missing_key",
    "duplicate_key",
    "bib_parse_error",
    "fabricated_or_not_found",
    "contradicted_claim",
    "metadata_mismatch",
    "unsupported_claim",
    "bad_reference_record",
    "build_regression",
}
VERIFICATION_UNAVAILABLE_ISSUE_TYPES = {
    "ambiguous_identity",
    "needs_human_review",
}


def _load(name: str):
    path = SCRIPT_DIR / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _first_metadata_status(metadata: Mapping[str, Any], key: str) -> str:
    return metadata.get("metadata_verification", {}).get(key, {}).get("status", "not_found")


def _support_status(evidence: Mapping[str, Any], cid: str, key: str) -> str:
    packet = evidence.get("evidence_packets", {}).get(f"{cid}:{key}", {})
    return "evidence_available" if packet.get("evidence_passages") else "not_enough_evidence"


def _review_verdict(issue_types: list[str] | set[str]) -> tuple[str, str]:
    issues = set(issue_types)
    if not issues:
        return "no_issue_under_available_evidence", "available"
    if issues & CONFIRMED_ISSUE_TYPES:
        return "confirmed_issue", "confirmed"
    if issues <= VERIFICATION_UNAVAILABLE_ISSUE_TYPES:
        return "verification_unavailable", "unavailable"
    return "candidate_needs_agent_review", "candidate"


def _entry_fields(citation_map: Mapping[str, Any], key: str) -> Mapping[str, str]:
    entries = citation_map.get("bib_entries", {}).get(key) or []
    if not entries:
        return {}
    fields = entries[0].get("fields", {})
    return fields if isinstance(fields, Mapping) else {}


def _tokens(value: str) -> set[str]:
    value = re.sub(r"([a-z])([A-Z])", r"\1 \2", value or "")
    value = re.sub(r"[^A-Za-z0-9]+", " ", value).lower()
    stop = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "for",
        "from",
        "in",
        "of",
        "on",
        "or",
        "the",
        "to",
        "via",
        "with",
    }
    return {token for token in value.split() if len(token) > 1 and token not in stop}


def _compact(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def _distinctive_tokens(value: str) -> set[str]:
    return _tokens(value) - GENERIC_CLAIM_TOKENS


def _claim_anchor(context: Mapping[str, Any]) -> str:
    local_context = str(context.get("local_context", ""))
    raw = str(context.get("raw", ""))
    if raw and raw in local_context:
        prefix = local_context.split(raw, 1)[0]
    else:
        prefix = local_context[: max(local_context.find("\\cite"), 0)]
    prefix = prefix.replace("~", " ")
    prefix = re.sub(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?(?:\{([^{}]*)\})?", r"\1", prefix)
    prefix = re.sub(r"[{}$]", " ", prefix)
    prefix = re.split(r"[.;:]", prefix)[-1]
    prefix = re.split(r"\b(?:and|or|such as|including|while|whereas)\b", prefix, flags=re.IGNORECASE)[-1]
    words = re.findall(r"[A-Za-z][A-Za-z0-9+.-]*", prefix)
    if not words:
        return ""
    candidate = " ".join(words[-4:])
    candidate = re.sub(
        r"^(?:the|a|an|standardized|representations|such|as|benchmarks|datasets|dataset)\s+",
        "",
        candidate,
        flags=re.IGNORECASE,
    ).strip()
    candidate = re.sub(
        r"^(?:for\s+instance|for\s+example|e\.?g\.?|including|such\s+as)\s+",
        "",
        candidate,
        flags=re.IGNORECASE,
    ).strip()
    if not re.search(r"[A-Z]{2,}|[A-Z][a-z]+[A-Z]|[A-Za-z]+\d|\d[A-Za-z]+", candidate):
        return ""
    return candidate


def _claim_title_mismatch_issue(
    citation_map: Mapping[str, Any],
    context: Mapping[str, Any],
    key: str,
) -> tuple[str | None, str]:
    anchor = _claim_anchor(context)
    if not anchor:
        return None, ""
    title = str(_entry_fields(citation_map, key).get("title", ""))
    if not title:
        return None, anchor
    anchor_tokens = _tokens(anchor)
    title_tokens = _tokens(title)
    if not anchor_tokens or not title_tokens:
        return None, anchor
    anchor_compact = _compact(anchor)
    title_compact = _compact(title)
    if len(anchor_compact) >= 4 and anchor_compact in title_compact:
        return None, anchor
    distinctive_anchor_tokens = _distinctive_tokens(anchor)
    if distinctive_anchor_tokens:
        if distinctive_anchor_tokens.isdisjoint(title_tokens):
            return "unsupported_claim", anchor
        return None, anchor
    if anchor_tokens.isdisjoint(title_tokens):
        return "unsupported_claim", anchor
    return None, anchor


def _norm_identifier(fields: Mapping[str, str]) -> str:
    lower = {str(key).lower(): str(value) for key, value in fields.items()}
    doi = lower.get("doi", "").strip()
    if not doi and lower.get("url"):
        match = DOI_RE.search(lower["url"])
        doi = match.group(0) if match else ""
    if doi:
        doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi, flags=re.IGNORECASE)
        return f"doi:{doi.rstrip('.,').lower()}"
    archive_prefix = lower.get("archiveprefix", "")
    eprint = lower.get("eprint", "")
    url = lower.get("url", "")
    if eprint and archive_prefix.lower() == "arxiv":
        match = ARXIV_RE.search(eprint)
        return f"arxiv:{match.group(1) if match else eprint.strip()}"
    if "arxiv.org" in url:
        match = ARXIV_RE.search(url)
        if match:
            return f"arxiv:{match.group(1)}"
    return ""


def _titles_conflict(left: str, right: str) -> bool:
    if not left or not right:
        return False
    if _compact(left) == _compact(right):
        return False
    left_tokens = _tokens(left)
    right_tokens = _tokens(right)
    if not left_tokens or not right_tokens:
        return False
    overlap = len(left_tokens & right_tokens)
    union = len(left_tokens | right_tokens)
    return union > 0 and overlap / union < 0.5


def _identifier_collision_issues(citation_map: Mapping[str, Any]) -> dict[str, list[Dict[str, Any]]]:
    groups: dict[str, list[tuple[str, str]]] = {}
    for key, entries in citation_map.get("bib_entries", {}).items():
        if not entries:
            continue
        fields = entries[0].get("fields", {})
        if not isinstance(fields, Mapping):
            continue
        identifier = _norm_identifier(fields)
        if not identifier:
            continue
        title = str(fields.get("title", ""))
        groups.setdefault(identifier, []).append((key, title))

    issues: dict[str, list[Dict[str, Any]]] = {}
    for identifier, rows in groups.items():
        if len(rows) < 2:
            continue
        for key, title in rows:
            colliding = [
                other_key
                for other_key, other_title in rows
                if other_key != key and _titles_conflict(title, other_title)
            ]
            if colliding:
                issues.setdefault(key, []).append(
                    {
                        "issue_type": "bad_reference_record",
                        "identifier": identifier,
                        "colliding_keys": sorted(set(colliding)),
                    }
                )
    return issues


def _checked_citations(
    citation_map: Mapping[str, Any],
    metadata: Mapping[str, Any],
    evidence: Mapping[str, Any],
) -> list[Dict[str, Any]]:
    missing = set(citation_map.get("diagnostics", {}).get("missing_keys", []))
    duplicate = set(citation_map.get("diagnostics", {}).get("duplicate_keys", []))
    identifier_issues = _identifier_collision_issues(citation_map)
    rows = []
    for context in citation_map.get("citation_contexts", []):
        keys = context.get("keys", [])
        primary_key = keys[0] if keys else ""
        issue_types = []
        key_statuses = []
        claim_anchor = ""
        for key in keys:
            key_issue_types = []
            if key in missing:
                key_issue_types.append("missing_key")
            if key in duplicate:
                key_issue_types.append("duplicate_key")
            metadata_status = _first_metadata_status(metadata, key)
            support_status = _support_status(evidence, context.get("cid"), key)
            collision_details = identifier_issues.get(key, [])
            if collision_details:
                key_issue_types.append("bad_reference_record")
            if metadata_status == "not_found" and key not in missing:
                key_issue_types.append("ambiguous_identity")
            elif metadata_status == "verified_major_metadata_mismatch":
                key_issue_types.append("metadata_mismatch")
            if support_status == "not_enough_evidence":
                key_issue_types.append("needs_human_review")
            claim_issue, anchor = _claim_title_mismatch_issue(citation_map, context, key)
            if anchor and not claim_anchor:
                claim_anchor = anchor
            if claim_issue:
                key_issue_types.append(claim_issue)
            issue_types.extend(key_issue_types)
            key_statuses.append(
                {
                    "citation_key": key,
                    "bib_identity_status": metadata_status,
                    "claim_support_status": support_status,
                    "issue_types": sorted(set(key_issue_types)),
                    "review_verdict": _review_verdict(key_issue_types)[0],
                    "evidence_tier": _review_verdict(key_issue_types)[1],
                    "identifier_collision": collision_details,
                }
            )
        final_issue_types = sorted(set(issue_types))
        review_verdict, evidence_tier = _review_verdict(final_issue_types)
        rows.append(
            {
                "cid": context.get("cid"),
                "location": f"{context.get('file')}:{context.get('line')}",
                "citation_keys": keys,
                "local_claim": context.get("local_context", ""),
                "bib_identity_status": _first_metadata_status(metadata, primary_key),
                "claim_support_status": _support_status(evidence, context.get("cid"), primary_key),
                "claim_anchor": claim_anchor,
                "key_statuses": key_statuses,
                "issue_types": final_issue_types,
                "review_verdict": review_verdict,
                "evidence_tier": evidence_tier,
                "evidence": [
                    f"{context.get('cid')}:{key}"
                    for key in keys
                    if f"{context.get('cid')}:{key}" in evidence.get("evidence_packets", {})
                ],
                "action": "audit_only",
                "final_status": "needs_human_review" if final_issue_types else "unchanged_correct",
            }
        )
    return rows


def run_audit(
    repo_root: str | Path,
    main_tex: Optional[str] = None,
    cache_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    scanner = _load("scan_citations.py")
    resolver = _load("resolve_authority.py")
    verifier = _load("verify_metadata.py")
    extractor = _load("extract_evidence.py")
    citation_map = scanner.scan_repository(repo_root, main_tex=main_tex)
    authority = resolver.resolve_citation_map(citation_map, cache_path=cache_path)
    metadata = verifier.verify_metadata(citation_map, authority)
    evidence = extractor.extract_evidence(citation_map, authority)
    checked = _checked_citations(citation_map, metadata, evidence)
    return {
        "mode": "audit",
        "scope": "repository" if not main_tex else main_tex,
        "checked_citations": checked,
        "files_modified": [],
        "build_verification": {
            "command": "",
            "status": "not_run",
            "citation_warnings": [],
        },
        "preservation_checks": ["audit mode made no file modifications"],
        "unresolved_items": [
            {
                "cid": row["cid"],
                "citation_keys": row["citation_keys"],
                "issue_types": row["issue_types"],
                "review_verdict": row.get("review_verdict", "candidate_needs_agent_review"),
                "evidence_tier": row.get("evidence_tier", "candidate"),
            }
            for row in checked
            if row["issue_types"]
        ],
        "artifacts": {
            "citation_map": citation_map,
            "authority_matches": authority,
            "metadata_verification": metadata,
            "evidence_packets": evidence,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo_root", type=Path)
    parser.add_argument("--main-tex", dest="main_tex")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run_audit(args.repo_root, main_tex=args.main_tex, cache_path=args.cache)
    payload = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
