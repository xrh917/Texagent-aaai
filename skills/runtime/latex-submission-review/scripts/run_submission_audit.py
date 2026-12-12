#!/usr/bin/env python3
"""Generate a submission-review preflight bundle for agent closure."""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import yaml


SKILL_DIR = Path(__file__).resolve().parents[1]
MODULES_DIR = SKILL_DIR / "scripts" / "modules"
REPOSITORY_SCRIPTS_DIR = MODULES_DIR / "repository"
LAYOUT_SCRIPTS_DIR = MODULES_DIR / "layout"
CITATION_SCRIPTS_DIR = MODULES_DIR / "citations"
GCS_AUDIT_SCRIPT_PATH = MODULES_DIR / "gcs" / "extract_fact_ledger.py"
AI_SCANNER_PATH = MODULES_DIR / "prose" / "scan_ai_prose_risk.py"
VISUAL_PREFLIGHT_PATH = LAYOUT_SCRIPTS_DIR / "tf_visual_preflight.py"
ENVIRONMENT_CHECK_PATH = SKILL_DIR / "scripts" / "check_environment.py"

PUBLIC_REPOSITORY_URL_RE = re.compile(
    r"https?://(?:www\.)?(?:github|gitlab|bitbucket)\.com/[^\s)\]}>,;]+",
    re.IGNORECASE,
)
PUBLIC_REPOSITORY_URL_FRAGMENT_RE = re.compile(
    r"(?<!:)//(?:www\.)?(?:github|gitlab|bitbucket)\.com/[^\s)\]}>,;]+",
    re.IGNORECASE,
)
PUBLIC_REPOSITORY_CONTEXT_RE = re.compile(
    r"\b(?:our\s+code|codebase|source\s+code|code\s+repository|project\s+repository|"
    r"implementation\s+(?:is\s+)?available|we\s+release|we\s+released|we\s+provide\s+code|"
    r"released\s+(?:at|on)\s+https?)\b",
    re.IGNORECASE,
)
REFERENCE_ENTRY_RE = re.compile(r"(?:^|\s)\[(?P<num>\d+)\]\s+(?P<title>.+?)\s*$")
REFERENCES_HEADING_RE = re.compile(r"^\s*(?:\d+\s+)?references\b", re.IGNORECASE)
TABLE_CAPTION_RE = re.compile(r"\bTable\s+\d+\s*[:.]\s+.+", re.IGNORECASE)
APPENDIX_HEADING_RE = re.compile(
    r"(?:^|\s)(?:APPENDIX(?:\s+[A-Z0-9].*)?|[A-Z]\s+"
    r"(?:EXPERIMENTAL|AGENT|PROOF|ADDITIONAL|HYPERPARAM|IMPLEMENTATION|PROMPT|DATA|"
    r"DATASET|RESULT|ABLATION|LIMITATION|ETHIC|TABLE|FIGURE|SUPPLEMENT|APPENDIX)\b.*)$"
)
ACKNOWLEDGMENTS_HEADING_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)?\s+)?acknowledg(?:e)?ments?\b",
    re.IGNORECASE,
)
ACKNOWLEDGMENTS_INLINE_HEADING_RE = re.compile(
    r"(?:^|\s)(?:\d+(?:\.\d+)?\s+)?acknowledg(?:e)?ments?\b",
    re.IGNORECASE,
)
PDF_AI_VAGUE_MARKERS = [
    "comprehensive",
    "robust",
    "significant",
    "crucial",
    "important",
    "valuable",
    "novel",
    "effective",
]
PDF_AI_PROMOTIONAL_PHRASES = [
    "dramatically improves",
    "fully solves",
    "outperforms all baselines",
    "groundbreaking",
    "comprehensive solution",
    "demonstrates effectiveness",
]
PDF_AI_TRANSITIONS = [
    "furthermore",
    "moreover",
    "additionally",
    "in conclusion",
    "it is important to note",
]
PDF_AI_EVIDENCE_RE = re.compile(
    r"\b(?:table|figure|fig\.|section|appendix|dataset|benchmark|metric|reference configuration|"
    r"recall|ndcg|accuracy|f1|auc)\b|\[[0-9]+\]|\d+(?:\.\d+)?\s*(?:%|x|times|points?)?",
    re.IGNORECASE,
)
CITATION_CONFIRMED_ISSUE_TYPES = {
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
CITATION_VERIFICATION_UNAVAILABLE_ISSUE_TYPES = {
    "ambiguous_identity",
    "needs_human_review",
}
CITATION_VERDICT_KEYS = [
    "confirmed_issue",
    "candidate_needs_agent_review",
    "verification_unavailable",
    "coverage_limitation",
    "no_issue_under_available_evidence",
]


def _load_ai_scanner():
    return _load_module(AI_SCANNER_PATH, "scan_ai_prose_risk")


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _rel(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _semantic_ai_findings(ai_audit: Dict[str, Any]) -> list[Dict[str, Any]]:
    """Return AI-prose findings that are not the mandatory C10 calibration note."""
    findings = ai_audit.get("findings", [])
    if not isinstance(findings, list):
        return []
    return [
        finding
        for finding in findings
        if not (
            finding.get("checkpoint_id") == "C10"
            and finding.get("category") == "risk_calibration"
        )
    ]


def _severity_counts_for_findings(findings: list[Dict[str, Any]]) -> Dict[str, int]:
    counts = {"major": 0, "warning": 0, "info": 0}
    for finding in findings:
        severity = str(finding.get("severity", "info"))
        counts[severity] = counts.get(severity, 0) + 1
    return counts


def _ai_evidence_looks_garbled(text: Any) -> bool:
    if not isinstance(text, str) or len(text) < 20:
        return False
    replacement_chars = text.count("\ufffd")
    control_chars = sum(1 for char in text if ord(char) < 32 and char not in "\t\n\r")
    nul_chars = text.count("\x00")
    noisy_chars = replacement_chars + control_chars
    return nul_chars > 0 or replacement_chars >= 3 or noisy_chars / max(len(text), 1) > 0.08


def _garbled_ai_finding_ids(ai_audit: Dict[str, Any]) -> list[str]:
    finding_ids: list[str] = []
    findings = ai_audit.get("findings", [])
    if not isinstance(findings, list):
        return finding_ids
    for index, finding in enumerate(findings, 1):
        if not isinstance(finding, dict):
            continue
        if finding.get("checkpoint_id") == "C10":
            continue
        if _ai_evidence_looks_garbled(finding.get("evidence_text", "")):
            finding_ids.append(str(finding.get("finding_id") or f"AISTYLE-{index:04d}"))
    return finding_ids


def _invalidate_garbled_ai_audit(ai_audit: Dict[str, Any]) -> Dict[str, Any]:
    if ai_audit.get("status") == "unavailable":
        return ai_audit
    garbled_ids = _garbled_ai_finding_ids(ai_audit)
    if not garbled_ids:
        return ai_audit
    invalidated = dict(ai_audit)
    invalidated["status"] = "unavailable"
    invalidated["error"] = (
        "source AI-prose scan invalidated: garbled evidence found in scanner findings; "
        "use PDF text fallback when a PDF is available"
    )
    invalidated["invalidated_source_scan"] = True
    invalidated["invalidated_reason"] = "garbled evidence in AI-prose scanner findings"
    invalidated["garbled_finding_ids"] = garbled_ids
    return invalidated


def _status_from_ai_audit(ai_audit: Dict[str, Any]) -> str:
    severity_counts = _severity_counts_for_findings(_semantic_ai_findings(ai_audit))
    if severity_counts.get("major", 0) > 0:
        return "blocked"
    if sum(severity_counts.values()) > 0:
        return "minor issues"
    return "ready"


def _merge_ai_audits(source_audit: Dict[str, Any], pdf_audit: Dict[str, Any]) -> Dict[str, Any]:
    if source_audit.get("status") == "unavailable" and pdf_audit.get("status") == "checked":
        return pdf_audit
    if source_audit.get("status") != "unavailable":
        return source_audit
    return source_audit


def _is_prompt_or_provenance_ai_finding(finding: Dict[str, Any]) -> bool:
    checkpoint = str(finding.get("checkpoint_id", ""))
    category = str(finding.get("category", "")).lower()
    return checkpoint == "C08" or "prompt" in category or "provenance" in category or "disclosure" in category


def _ai_candidate_closure_rows(findings: list[Dict[str, Any]]) -> list[Dict[str, Any]]:
    rows: list[Dict[str, Any]] = []
    for finding in findings:
        location = finding.get("location", {})
        if not isinstance(location, dict):
            location = {}
        evidence_text = " ".join(str(finding.get("evidence_text", "")).split())
        rows.append(
            {
                "finding_id": finding.get("finding_id", ""),
                "checkpoint_id": finding.get("checkpoint_id", ""),
                "severity": finding.get("severity", "info"),
                "category": finding.get("category", ""),
                "location": {
                    "file": location.get("file", ""),
                    "line_start": location.get("line_start", 0),
                    "line_end": location.get("line_end", 0),
                    "pdf_page": location.get("pdf_page"),
                },
                "evidence_text": evidence_text[:240],
                "closure_status": "requires_agent_review",
                "allowed_closure": "confirmed | downgraded | withheld | human_decision",
            }
        )
    return rows


def _source_aware_ai_scan_status(source_ai_audit: Dict[str, Any] | None, ai_audit: Dict[str, Any]) -> str:
    source = source_ai_audit or ai_audit
    if source.get("invalidated_source_scan"):
        return "invalidated_garbled_evidence"
    if source.get("status") == "unavailable":
        return "unavailable"
    if source.get("status") == "checked":
        return "checked"
    return str(source.get("status", "unknown"))


def _ai_coverage_limitation(
    ai_audit: Dict[str, Any],
    *,
    source_aware_scan_status: str,
    pdf_fallback_used: bool,
    full_ai_prose: bool,
) -> list[str]:
    coverage = ai_audit.get("system_requirements", {}).get("repository_coverage", {})
    gaps = coverage.get("coverage_gaps", [])
    limitations = [str(gap) for gap in gaps] if isinstance(gaps, list) else [str(gaps)]
    if pdf_fallback_used:
        limitations.append(
            "PDF text fallback used; source-aware full-repository AI-prose scanning is unavailable."
        )
    if source_aware_scan_status == "invalidated_garbled_evidence":
        limitations.append(
            "Source AI-prose scan was invalidated because scanner evidence contained garbled evidence."
        )
    if not full_ai_prose:
        limitations.append(
            "Default scanner mode does not by itself close full C01/C03/C06/C07 style-risk coverage; "
            "document manual coverage before reporting no broad AI-prose style risk."
        )
    return list(dict.fromkeys(item for item in limitations if item))


def _ai_module_summary(
    ai_audit: Dict[str, Any],
    artifact_name: str,
    *,
    source_ai_audit: Dict[str, Any] | None = None,
    pdf_fallback_used: bool = False,
    full_ai_prose: bool = False,
) -> Dict[str, Any]:
    summary = ai_audit.get("summary", {})
    semantic_findings = _semantic_ai_findings(ai_audit)
    semantic_counts = _severity_counts_for_findings(semantic_findings)
    unavailable = ai_audit.get("status") == "unavailable"
    prompt_findings = [
        finding for finding in semantic_findings if _is_prompt_or_provenance_ai_finding(finding)
    ]
    reviewer_style_findings = [
        finding for finding in semantic_findings if not _is_prompt_or_provenance_ai_finding(finding)
    ]
    prompt_status = (
        "unavailable"
        if unavailable
        else ("found" if prompt_findings else "not_found_under_coverage")
    )
    reviewer_style_status = (
        "unavailable"
        if unavailable
        else ("candidate_review_required" if reviewer_style_findings else "none_found_under_coverage")
    )
    source_aware_status = _source_aware_ai_scan_status(source_ai_audit, ai_audit)
    return {
        "status": "unavailable" if unavailable else "checked",
        "review_status": "unavailable_with_reason"
        if unavailable
        else (
            "script_checked_requires_agent_review"
            if semantic_findings
            else "script_checked"
        ),
        "audit_artifact": artifact_name,
        "error": ai_audit.get("error", ""),
        "total_findings": summary.get("total_findings", 0),
        "semantic_finding_count": len(semantic_findings),
        "calibration_only": len(semantic_findings) == 0,
        "severity_counts": summary.get("severity_counts", {}),
        "semantic_severity_counts": semantic_counts,
        "findings_by_checkpoint": summary.get("findings_by_checkpoint", {}),
        "agent_review_required": bool(semantic_findings),
        "candidate_closure_required": bool(semantic_findings),
        "candidate_closure": _ai_candidate_closure_rows(semantic_findings),
        "prompt_or_provenance_residue_status": prompt_status,
        "reviewer_facing_style_risk_status": reviewer_style_status,
        "coverage_limitation": _ai_coverage_limitation(
            ai_audit,
            source_aware_scan_status=source_aware_status,
            pdf_fallback_used=pdf_fallback_used,
            full_ai_prose=full_ai_prose,
        ),
        "source_aware_scan_status": source_aware_status,
        "pdf_fallback_used": pdf_fallback_used,
        "read_only_integrity": ai_audit.get("system_requirements", {})
        .get("read_only_integrity", {})
        .get("status", "unknown"),
        "coverage": ai_audit.get("system_requirements", {})
        .get("repository_coverage", {})
        .get("status", "unknown"),
    }


def _visual_major_or_critical_count(visual_summary: Dict[str, Any]) -> int:
    try:
        return max(0, int(visual_summary.get("major_or_critical_finding_count", 0) or 0))
    except (TypeError, ValueError):
        return 0


def _visual_preflight_requires_blocking_review(visual_summary: Dict[str, Any]) -> bool:
    if visual_summary.get("status") != "checked":
        return False
    gatekeeper_decision = str(visual_summary.get("gatekeeper_decision", "")).lower()
    return _visual_major_or_critical_count(visual_summary) > 0 or gatekeeper_decision == "blocked"


def _agent_review_queue(
    *,
    ai_summary: Dict[str, Any],
    citation_summary: Dict[str, Any],
    visual_summary: Dict[str, Any],
    artifact_summary: Dict[str, Any],
    pdf_semantic_summary: Dict[str, Any],
    gcs_fact_summary: Dict[str, Any],
    contract_summary: Dict[str, Any],
) -> list[Dict[str, Any]]:
    queue: list[Dict[str, Any]] = [
        {
            "module": "submission_delivery_quality",
            "status": "requires_agent_review",
            "action": "Load submission-delivery-quality.md and the selected submission-standard rule pack; close venue, anonymity, checklist, package, and artifact-readiness rows.",
            "evidence_source": "source tree, rule pack, compile_artifacts.json, visual preflight when available",
            "closure_output": "submission/package/layout issues ledger with blocker, warning, or human_decision status",
        },
        {
            "module": "gcs_consistency",
            "status": "requires_agent_review",
            "action": "Review observed_fact_ledger.yaml and fact_chain_candidates.yaml, then classify candidate fact chains as update, preserve, ambiguous, or out_of_scope.",
            "evidence_source": (
                f"{gcs_fact_summary.get('observed_fact_ledger', 'observed_fact_ledger.yaml')}, "
                f"{gcs_fact_summary.get('fact_chain_candidates', 'fact_chain_candidates.yaml')}, "
                "local source/PDF windows, captions, tables, appendix/supplement replicas, citation_integrity_audit.json"
            ),
            "closure_output": "GCS consistency ledger with owner, predicate, source fact, surface carriers, and final status",
        },
    ]

    if ai_summary.get("agent_review_required"):
        queue.append(
            {
                "module": "ai_prose_risk",
                "status": "requires_agent_review",
                "action": "Review ai_style_audit.yaml candidates in local context; confirm, downgrade, withhold, or convert each to an author-facing suggestion.",
                "evidence_source": "ai_style_audit.yaml plus source windows around each AISTYLE finding",
                "closure_output": "AI-prose risk findings with confirmed findings, withheld findings, suggested author actions, and human-review items",
            }
        )

    if (
        citation_summary.get("status") == "unavailable"
        or citation_summary.get("blockers", 0)
        or citation_summary.get("unresolved_items", 0)
    ):
        queue.append(
            {
                "module": "citation_integrity",
                "status": "requires_agent_review",
                "action": "Review citation-integrity evidence tiers before submission review is closed; treat confirmed_issue rows as blockers and verification_unavailable rows as evidence gaps or human decisions.",
                "evidence_source": citation_summary.get("audit_artifact", ""),
                "closure_output": "citation integrity status with confirmed blockers, candidate rows, verification-unavailable rows, suggested author actions, and human_decision rows",
            }
        )

    if _visual_preflight_requires_blocking_review(visual_summary):
        queue.append(
            {
                "module": "visual_layout_quality",
                "status": "requires_agent_review",
                "action": "Inspect and close major/critical visual preflight findings before treating rendered layout as submission-ready.",
                "evidence_source": visual_summary.get(
                    "audit_artifact", "visual_preflight/tf_visual_preflight_report.json"
                ),
                "closure_output": "visual findings ledger with each major/critical page/object confirmed, downgraded, withheld, or converted to human_decision",
            }
        )
    elif visual_summary.get("status") == "unavailable" and artifact_summary.get("pdf_candidates", 0):
        queue.append(
            {
                "module": "visual_layout_quality",
                "status": "requires_agent_review",
                "action": "Manually inspect the discovered PDF or rerun visual preflight with available local tools.",
                "evidence_source": artifact_summary.get("artifact_manifest", ""),
                "closure_output": "page image classification or unavailable_with_reason",
            }
        )

    if pdf_semantic_summary.get("agent_review_required"):
        queue.append(
            {
                "module": "pdf_submission_semantic_preflight",
                "status": "requires_agent_review",
                "action": "Review PDF-visible semantic preflight findings and close each as confirmed, downgraded, withheld, or human_decision.",
                "evidence_source": pdf_semantic_summary.get(
                    "audit_artifact", "pdf_submission_semantic_preflight.json"
                ),
                "closure_output": "PDF semantic finding ledger covering anonymity URLs, bibliography/appendix order, numeric scope drift, and citation-title claim alignment.",
            }
        )

    if contract_summary.get("blockers", 0) or contract_summary.get("warnings", 0):
        queue.append(
            {
                "module": "review_contract",
                "status": "requires_agent_review",
                "action": "Review contract-backed target requirements and fact-sync findings before treating the submission as ready.",
                "evidence_source": contract_summary.get("audit_artifact", "review_contract_audit.yaml"),
                "closure_output": "contract findings closed as confirmed, downgraded, withheld, or human_decision",
            }
        )

    return queue


def _citation_final_report_status(citation_summary: Dict[str, Any]) -> str:
    if citation_summary.get("status") == "unavailable":
        return "unavailable_with_reason"
    if citation_summary.get("blockers", 0) or citation_summary.get("unresolved_items", 0):
        return "requires_agent_review"
    if citation_summary.get("status") == "checked":
        return "script_checked"
    return str(citation_summary.get("status", "unknown"))


def _visual_final_report_status(
    visual_summary: Dict[str, Any],
    artifact_summary: Dict[str, Any],
) -> str:
    if _visual_preflight_requires_blocking_review(visual_summary):
        return "requires_agent_review"
    if visual_summary.get("status") == "unavailable" and artifact_summary.get("pdf_candidates", 0):
        return "unavailable_with_reason"
    if visual_summary.get("status") == "checked":
        return "script_checked"
    return str(visual_summary.get("status", "unknown"))


def _final_report_closure_gate(
    *,
    ai_summary: Dict[str, Any],
    citation_summary: Dict[str, Any],
    visual_summary: Dict[str, Any],
    artifact_summary: Dict[str, Any],
    pdf_semantic_summary: Dict[str, Any],
    gcs_fact_summary: Dict[str, Any],
    contract_summary: Dict[str, Any],
) -> Dict[str, Any]:
    required_modules = [
        {
            "module": "target_and_evidence",
            "report_section": "Target and evidence",
            "required_in_final_report": True,
            "closure_status": "requires_agent_review",
            "evidence_source": "submission contract, venue/year/track, compile_artifacts.json",
            "required_report_fields": [
                "mode",
                "venue/year or generic",
                "anonymity mode",
                "PDF/log/preflight evidence",
                "unavailable evidence",
            ],
        },
        {
            "module": "submission_delivery_quality",
            "report_section": "Submission/package/layout issues",
            "required_in_final_report": True,
            "closure_status": "requires_agent_review",
            "evidence_source": "submission-delivery-quality.md, venue rule pack, source/PDF artifacts",
            "required_report_fields": [
                "venue/template/front-matter findings",
                "package/build findings",
                "anonymity/checklist findings",
                "human-confirmation items",
            ],
        },
        {
            "module": "visual_layout_quality",
            "report_section": "Submission/package/layout issues",
            "required_in_final_report": True,
            "closure_status": _visual_final_report_status(visual_summary, artifact_summary),
            "evidence_source": visual_summary.get("audit_artifact", ""),
            "required_report_fields": [
                "status",
                "gatekeeper decision",
                "major_or_critical findings",
                "priority pages",
                "audit artifact",
            ],
        },
        {
            "module": "pdf_submission_semantic_preflight",
            "report_section": "Submission/package/layout issues",
            "required_in_final_report": True,
            "closure_status": pdf_semantic_summary.get("review_status", "unknown"),
            "evidence_source": pdf_semantic_summary.get(
                "audit_artifact", "pdf_submission_semantic_preflight.json"
            ),
            "required_report_fields": [
                "status",
                "blockers",
                "warnings",
                "findings",
                "audit artifact",
            ],
        },
        {
            "module": "review_contract",
            "report_section": "Submission/package/layout issues",
            "required_in_final_report": bool(contract_summary.get("contract_path")),
            "closure_status": contract_summary.get("review_status", "out_of_scope"),
            "evidence_source": contract_summary.get("audit_artifact", ""),
            "required_report_fields": [
                "contract path",
                "target column mode",
                "target files",
                "blockers",
                "warnings",
                "findings",
            ],
        },
        {
            "module": "gcs_consistency",
            "report_section": "GCS consistency issues",
            "required_in_final_report": True,
            "closure_status": "requires_agent_review",
            "evidence_source": (
                f"{gcs_fact_summary.get('observed_fact_ledger', 'observed_fact_ledger.yaml')}, "
                f"{gcs_fact_summary.get('fact_chain_candidates', 'fact_chain_candidates.yaml')}"
            ),
            "required_report_fields": [
                "fact ledger status",
                "observed facts",
                "candidate chains",
                "update",
                "preserve",
                "ambiguous",
                "out_of_scope",
            ],
        },
        {
            "module": "citation_integrity",
            "report_section": "GCS consistency issues",
            "required_in_final_report": True,
            "closure_status": _citation_final_report_status(citation_summary),
            "evidence_source": citation_summary.get("audit_artifact", "citation_integrity_audit.json"),
            "required_report_fields": [
                "checked contexts",
                "blockers",
                "confirmed issues",
                "candidate needs agent review",
                "verification unavailable",
                "coverage limitations",
                "evidence tiers",
                "needs_human_review",
                "audit artifact",
            ],
        },
        {
            "module": "ai_prose_risk",
            "report_section": "AI-prose risk findings",
            "required_in_final_report": True,
            "closure_status": ai_summary.get("review_status", "unknown"),
            "evidence_source": ai_summary.get("audit_artifact", "ai_style_audit.yaml"),
            "required_report_fields": [
                "source-aware scan status",
                "pdf fallback used",
                "coverage limitation",
                "prompt/provenance residue",
                "reviewer-facing style risk",
                "candidate closure",
                "suggested author actions",
            ],
        },
        {
            "module": "suggested_author_actions",
            "report_section": "Suggested author actions",
            "required_in_final_report": True,
            "closure_status": "requires_agent_review",
            "evidence_source": "confirmed module findings and withheld candidates",
            "required_report_fields": [
                "action",
                "owner",
                "evidence",
                "verification",
            ],
        },
        {
            "module": "remaining_human_decisions",
            "report_section": "Remaining human decisions",
            "required_in_final_report": True,
            "closure_status": "requires_agent_review",
            "evidence_source": "unavailable evidence, venue ambiguity, unresolved candidate closures",
            "required_report_fields": [
                "decision",
                "why human input is required",
                "evidence available",
                "allowed options",
            ],
        },
    ]
    return {
        "policy": "every_required_module_must_be_reported_even_when_no_findings",
        "allowed_closure_statuses": [
            "script_checked",
            "agent_reviewed",
            "unavailable_with_reason",
            "out_of_scope",
            "human_decision",
            "requires_agent_review",
            "script_checked_requires_agent_review",
        ],
        "required_modules": required_modules,
    }


def _load_review_contract(review_contract: str | Path | None) -> Dict[str, Any]:
    if not review_contract:
        return {}
    path = Path(review_contract)
    payload = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(payload)
    else:
        data = yaml.safe_load(payload) or {}
    if not isinstance(data, dict):
        raise ValueError("review contract must be a JSON/YAML object")
    data["_contract_path"] = str(path)
    return data


def _contract_public_instruction(contract: Mapping[str, Any]) -> str:
    prompt = contract.get("prompt")
    if isinstance(prompt, Mapping):
        return str(prompt.get("public_instruction") or "")
    return str(prompt or contract.get("public_instruction") or "")


def _contract_venue_year(contract: Mapping[str, Any], fallback: str) -> str:
    direct = str(contract.get("venue_year") or contract.get("venue") or "").strip()
    if direct:
        return direct
    target = (
        contract.get("family_payload", {})
        .get("template_migration_contract", {})
        .get("target_template", {})
    )
    if isinstance(target, Mapping):
        venue = str(target.get("venue") or "").strip()
        year = str(target.get("year") or "").strip()
        mode = str(target.get("mode") or "").strip()
        pieces = [piece for piece in [venue, year, mode] if piece]
        if pieces:
            return "-".join(pieces)
    instruction = _contract_public_instruction(contract).lower()
    for venue in ["acl", "arr", "aaai", "iclr", "icml", "neurips", "kdd"]:
        if venue in instruction:
            years = re.findall(r"20\d{2}|\b\d{2}\b", instruction)
            year = years[0] if years else ""
            if len(year) == 2:
                year = f"20{year}"
            mode = "anonymous" if "anonymous" in instruction or "review" in instruction else ""
            return "-".join(piece for piece in [venue, year, mode] if piece)
    return fallback


def _contract_target_files(contract: Mapping[str, Any], main_tex: Optional[str]) -> list[str]:
    direct = contract.get("target_files") or contract.get("allowed_files")
    if not direct:
        direct = contract.get("allowed_edit_scope", {}).get("target_files")
    files = [str(item) for item in direct] if isinstance(direct, list) else []
    return files or ([main_tex] if main_tex else [])


def _contract_target_column_mode(contract: Mapping[str, Any]) -> str:
    direct = str(contract.get("target_column_mode") or "").lower()
    if direct:
        return direct
    column_contract = contract.get("family_payload", {}).get("column_mode_contract", {})
    if isinstance(column_contract, Mapping):
        mode = str(column_contract.get("target_mode") or "").lower()
        if mode:
            return mode
    instruction = _contract_public_instruction(contract).lower()
    if "single-column" in instruction or "single column" in instruction:
        return "single-column"
    if "two-column" in instruction or "two column" in instruction:
        return "two-column"
    return ""


def _contract_fact_rows(contract: Mapping[str, Any]) -> list[Dict[str, Any]]:
    rows: list[Dict[str, Any]] = []
    direct = contract.get("contract_facts")
    if isinstance(direct, list):
        rows.extend(row for row in direct if isinstance(row, dict))
    fact_registry = contract.get("fact_registry")
    if isinstance(fact_registry, list):
        for fact in fact_registry:
            if not isinstance(fact, Mapping):
                continue
            carriers = fact.get("carriers", [])
            target_files = []
            if isinstance(carriers, list):
                for carrier in carriers:
                    if isinstance(carrier, Mapping) and carrier.get("file"):
                        target_files.append(str(carrier.get("file")))
            raw_target_files = fact.get("target_files", [])
            if isinstance(raw_target_files, list):
                target_files.extend(str(item) for item in raw_target_files if item)
            elif raw_target_files:
                target_files.append(str(raw_target_files))
            stale_values = fact.get("known_stale_values", [])
            if not isinstance(stale_values, list):
                stale_values = [stale_values] if stale_values else []
            rows.append(
                {
                    "id": fact.get("id") or f"fact_registry_{len(rows) + 1:04d}",
                    "target_files": target_files,
                    "expected_text": fact.get("canonical_value", ""),
                    "expected_text_any_of": fact.get("canonical_values", []),
                    "stale_text": str(stale_values[0]) if stale_values else "",
                    "source": "review_contract_fact_registry",
                }
            )
    sync_targets = (
        contract.get("family_payload", {})
        .get("sync_contract", {})
        .get("data_sync_targets", [])
    )
    if isinstance(sync_targets, list):
        for index, target in enumerate(sync_targets, 1):
            if not isinstance(target, dict):
                continue
            rows.append(
                {
                    "id": target.get("kind") or f"sync_target_{index:04d}",
                    "target_files": [target.get("file", "")],
                    "expected_text": target.get("new_text", ""),
                    "expected_text_any_of": target.get("new_text_any_of", []),
                    "stale_text": target.get("old_text", ""),
                    "source": "review_contract_sync_target",
                }
            )
    return rows


def _read_contract_target_text(root: Path, target_files: list[str]) -> Dict[str, str]:
    texts: Dict[str, str] = {}
    for rel_path in target_files:
        if not rel_path:
            continue
        path = (root / rel_path).resolve()
        try:
            path.relative_to(root.resolve())
        except ValueError:
            continue
        if path.is_file():
            texts[rel_path] = path.read_text(encoding="utf-8", errors="replace")
    return texts


def _contract_module_summary(
    root: Path,
    main_tex: Optional[str],
    contract: Mapping[str, Any],
    out_dir: Path,
) -> Dict[str, Any]:
    if not contract:
        return {
            "status": "not_provided",
            "review_status": "unavailable_with_reason",
            "audit_artifact": "",
            "blockers": 0,
            "warnings": 0,
            "findings": [],
            "reason": "no review contract provided",
        }
    target_files = _contract_target_files(contract, main_tex)
    target_texts = _read_contract_target_text(root, target_files)
    findings: list[Dict[str, Any]] = []
    column_mode = _contract_target_column_mode(contract)
    if column_mode == "single-column":
        for rel_path, text in target_texts.items():
            if re.search(r"\\documentclass(?:\[[^\]]*\])?\{[^{}]+\}", text) and re.search(
                r"\btwocolumn\b|\\twocolumn\b", text
            ):
                findings.append(
                    {
                        "id": "CONTRACT-column-mode-single",
                        "category": "contract_column_mode",
                        "severity": "blocker",
                        "evidence": f"{rel_path} contains two-column source controls while the review contract requires single-column output.",
                        "suggested_author_action": "Switch the manuscript to a consistent single-column layout and re-render the PDF.",
                    }
                )
                break
    elif column_mode == "two-column":
        if target_texts and not any(
            re.search(r"\btwocolumn\b|\\twocolumn\b", text) for text in target_texts.values()
        ):
            findings.append(
                {
                    "id": "CONTRACT-column-mode-two",
                    "category": "contract_column_mode",
                    "severity": "warning",
                    "evidence": "Review contract requests two-column output, but no source two-column signal was found in target files.",
                    "suggested_author_action": "Confirm the target template or rendered PDF uses the requested two-column format.",
                }
            )
    for row in _contract_fact_rows(contract):
        files = [str(item) for item in row.get("target_files", []) if item] or target_files
        scoped_text = "\n".join(target_texts.get(file, "") for file in files)
        stale_text = str(row.get("stale_text") or "")
        expected = str(row.get("expected_text") or "")
        expected_any = [str(item) for item in row.get("expected_text_any_of", []) if item]
        if stale_text and stale_text in scoped_text:
            findings.append(
                {
                    "id": f"CONTRACT-stale-fact-{row.get('id', 'unknown')}",
                    "category": "contract_fact_sync",
                    "severity": "blocker",
                    "evidence": f"Stale contract fact still appears in target files: {stale_text}",
                    "suggested_author_action": "Synchronize this fact chain against the review contract or author-maintained fact registry.",
                }
            )
        choices = expected_any or ([expected] if expected else [])
        if choices and scoped_text and not any(choice in scoped_text for choice in choices):
            findings.append(
                {
                    "id": f"CONTRACT-missing-fact-{row.get('id', 'unknown')}",
                    "category": "contract_fact_sync",
                    "severity": "warning",
                    "evidence": f"Expected contract fact was not found in target files: {' | '.join(choices[:3])}",
                    "suggested_author_action": "Check whether the visible paper text still reflects the current fact registry.",
                }
            )
    blockers = sum(1 for finding in findings if finding["severity"] == "blocker")
    warnings = sum(1 for finding in findings if finding["severity"] == "warning")
    summary = {
        "status": "checked",
        "review_status": "requires_agent_review" if findings else "script_checked",
        "audit_artifact": "review_contract_audit.yaml",
        "contract_path": str(contract.get("_contract_path", "")),
        "target_column_mode": column_mode,
        "target_files": target_files,
        "blockers": blockers,
        "warnings": warnings,
        "findings": findings,
    }
    (out_dir / "review_contract_audit.yaml").write_text(
        yaml.safe_dump(summary, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return summary


def _run_artifact_discovery(root: Path, out_dir: Path) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / "compile_artifacts.json"
    try:
        discovery = _load_module(
            REPOSITORY_SCRIPTS_DIR / "discover_compile_artifacts.py",
            "submission_review_discover_compile_artifacts",
        )
        if root.is_file() and root.suffix.lower() == ".pdf":
            stat = root.stat()
            manifest = {
                "root": str(root),
                "pdf_candidates": [
                    {
                        "path": str(root),
                        "size_bytes": stat.st_size,
                        "modified_epoch": stat.st_mtime,
                    }
                ],
                "log_candidates": [],
                "tex_candidates": [],
            }
        else:
            manifest = discovery.discover_compile_artifacts(root=root, limit=10, render_pages=0)
        output_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        pdf_candidates = manifest.get("pdf_candidates", []) or manifest.get("pdfs", [])
        log_candidates = manifest.get("log_candidates", []) or manifest.get("logs", [])
        return {
            "status": "checked",
            "artifact_manifest": output_path.name,
            "pdf_candidates": len(pdf_candidates),
            "log_candidates": len(log_candidates),
            "error": "",
            "raw": manifest,
        }
    except Exception as exc:
        fallback = {"status": "unavailable", "artifact_manifest": output_path.name, "error": str(exc)}
        output_path.write_text(json.dumps(fallback, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return fallback


def _citation_review_verdict(item: Mapping[str, Any]) -> str:
    verdict = str(item.get("review_verdict") or "").strip()
    if verdict:
        return verdict
    issues = set(item.get("issue_types", []) or [])
    if not issues:
        return "no_issue_under_available_evidence"
    if issues & CITATION_CONFIRMED_ISSUE_TYPES:
        return "confirmed_issue"
    if issues <= CITATION_VERIFICATION_UNAVAILABLE_ISSUE_TYPES:
        return "verification_unavailable"
    return "candidate_needs_agent_review"


def _citation_evidence_tiers(rows: list[Mapping[str, Any]]) -> Dict[str, int]:
    counts = {key: 0 for key in CITATION_VERDICT_KEYS}
    for row in rows:
        verdict = _citation_review_verdict(row)
        counts.setdefault(verdict, 0)
        counts[verdict] += 1
    return counts


def _run_citation_integrity(root: Path, main_tex: Optional[str], out_dir: Path) -> Dict[str, Any]:
    output_path = out_dir / "citation_integrity_audit.json"
    try:
        verifier = _load_module(
            CITATION_SCRIPTS_DIR / "verify_citation_integrity.py",
            "submission_review_verify_citation_integrity",
        )
        report = verifier.run_audit(root, main_tex=main_tex)
        output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        checked = report.get("checked_citations", [])
        unresolved = report.get("unresolved_items", [])
        evidence_tiers = _citation_evidence_tiers(checked or unresolved)
        confirmed_issues = evidence_tiers.get("confirmed_issue", 0)
        candidate_items = evidence_tiers.get("candidate_needs_agent_review", 0)
        unavailable_items = evidence_tiers.get("verification_unavailable", 0)
        coverage_limitations = evidence_tiers.get("coverage_limitation", 0)
        return {
            "status": "checked",
            "audit_artifact": output_path.name,
            "checked_contexts": len(checked),
            "unresolved_items": len(unresolved),
            "blockers": confirmed_issues,
            "confirmed_issues": confirmed_issues,
            "candidate_needs_agent_review": candidate_items,
            "verification_unavailable": unavailable_items,
            "coverage_limitations": coverage_limitations,
            "evidence_tiers": evidence_tiers,
            "build_verification": report.get("build_verification", {}),
        }
    except Exception as exc:
        fallback = {
            "status": "unavailable",
            "audit_artifact": output_path.name,
            "error": str(exc),
            "blockers": 0,
            "confirmed_issues": 0,
            "candidate_needs_agent_review": 0,
            "verification_unavailable": 0,
            "coverage_limitations": 1,
            "evidence_tiers": {
                "confirmed_issue": 0,
                "candidate_needs_agent_review": 0,
                "verification_unavailable": 0,
                "coverage_limitation": 1,
                "no_issue_under_available_evidence": 0,
            },
        }
        output_path.write_text(json.dumps(fallback, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return fallback


def _run_visual_preflight_if_possible(
    root: Path,
    main_tex: Optional[str],
    out_dir: Path,
    artifact_summary: Dict[str, Any],
) -> Dict[str, Any]:
    manifest = artifact_summary.get("raw", {}) if isinstance(artifact_summary, dict) else {}
    pdf_candidates = manifest.get("pdf_candidates", []) or manifest.get("pdfs", [])
    if not pdf_candidates:
        return {
            "status": "unavailable",
            "reason": "no compiled PDF candidate discovered",
            "audit_artifact": "",
        }
    try:
        pdf_path = Path(pdf_candidates[0]["path"] if isinstance(pdf_candidates[0], dict) else pdf_candidates[0])
        if not pdf_path.is_absolute():
            pdf_path = root / pdf_path
        log_candidates = manifest.get("log_candidates", []) or manifest.get("logs", [])
        log_path = None
        if log_candidates:
            first_log = log_candidates[0]["path"] if isinstance(log_candidates[0], dict) else log_candidates[0]
            log_path = Path(first_log)
            if not log_path.is_absolute():
                log_path = root / log_path
        visual = _load_module(VISUAL_PREFLIGHT_PATH, "submission_review_tf_visual_preflight")
        visual_out_dir = out_dir / "visual_preflight"
        report = visual.build_preflight_report(
            pdf_path=pdf_path,
            output_dir=visual_out_dir,
            log_path=log_path,
            source_root=root,
            main_tex=main_tex,
            render_all_pages=True,
        )
        report_path = Path(report.get("report_path", visual_out_dir / "tf_visual_preflight_report.json"))
        return {
            "status": "checked",
            "audit_artifact": _rel(report_path, out_dir),
            "gatekeeper_decision": report.get("gatekeeper_decision", "unknown"),
            "finding_count": report.get("finding_count", 0),
            "major_or_critical_finding_count": report.get("major_or_critical_finding_count", 0),
            "priority_pages": report.get("priority_pages", []),
            "priority_objects": report.get("priority_objects", []),
            "source_findings": report.get("source_findings", {}),
            "submission_rule_ids": report.get("submission_rule_ids", []),
            "pdf": _rel(pdf_path.resolve(), root),
            "log": _rel(log_path.resolve(), root) if log_path else "",
        }
    except Exception as exc:
        return {
            "status": "unavailable",
            "reason": f"visual preflight failed or required local tools are unavailable: {exc}",
            "audit_artifact": "",
        }


def _submission_anonymity_policy(venue_year: str) -> str:
    normalized = (venue_year or "").lower()
    normalized = re.sub(r"[_\s]+", "-", normalized)
    kdd_single_blind_tracks = [
        "datasets",
        "benchmarks",
        "dataset",
        "benchmark",
        "ai4science",
        "ai4sciences",
        "ai-for-science",
        "ai-for-sciences",
        "applied-data-science",
        "ads-track",
    ]
    if "kdd" in normalized:
        if "single-blind" in normalized or any(marker in normalized for marker in kdd_single_blind_tracks):
            return "single_blind"
        if any(marker in normalized for marker in ["research", "double-blind", "anonymous", "blind-review"]):
            return "anonymous"
        return "track_ambiguous"

    anonymous_markers = [
        "anonymous",
        "double-blind",
        "double blind",
        "blind-review",
        "iclr",
        "aaai",
        "neurips",
        "icml",
        "acl",
        "emnlp",
        "cvpr",
        "iccv",
        "eccv",
    ]
    single_blind_markers = ["single-blind", "single blind", "camera-ready", "camera ready"]
    if any(marker in normalized for marker in single_blind_markers):
        return "single_blind"
    if any(marker in normalized for marker in anonymous_markers):
        return "anonymous"
    return "generic"


def _is_anonymous_review_target(venue_year: str) -> bool:
    return _submission_anonymity_policy(venue_year) == "anonymous"


def _text_signals_anonymous_submission(text: str) -> bool:
    return bool(
        re.search(
            r"\banonymous\s+(?:acl\s+)?submission\b|\banonymous\s+review\b|\bdouble[-\s]blind\b",
            text,
            re.IGNORECASE,
        )
    )


def _normalize_pdf_text(text: str) -> str:
    normalized = (
        text.replace("\\u2264", "≤")
        .replace("\\leq", "≤")
        .replace("\\le", "≤")
        .replace("$", "")
    )
    normalized = re.sub(r"https:\s*\n\s*//", "https://", normalized)
    normalized = re.sub(r"http:\s*\n\s*//", "http://", normalized)
    return normalized


def _text_before_references(text: str) -> str:
    match = re.search(r"(?im)^\s*references\s*$", text)
    if match:
        return text[: match.start()]
    return text


def _make_pdf_semantic_finding(
    *,
    finding_id: str,
    category: str,
    severity: str,
    evidence: str,
    diagnosis: str,
    proposed_action: str,
    page: int | None = None,
    line: int | None = None,
) -> Dict[str, Any]:
    location: Dict[str, Any] = {}
    if page is not None:
        location["page"] = page
    if line is not None:
        location["line"] = line
    return {
        "id": finding_id,
        "category": category,
        "severity": severity,
        "evidence": " ".join(evidence.split()),
        "location": location,
        "diagnosis": diagnosis,
        "proposed_action": proposed_action,
        "agent_review": {
            "required": True,
            "reason": "script_candidate_requires_semantic_review",
        },
    }


def _find_anonymous_acknowledgments(
    lines: list[Dict[str, Any]],
    *,
    anonymous_review: bool,
) -> list[Dict[str, Any]]:
    if not anonymous_review:
        return []
    findings: list[Dict[str, Any]] = []
    for index, item in enumerate(lines):
        stripped = item["stripped"]
        heading_match = ACKNOWLEDGMENTS_HEADING_RE.match(stripped)
        if not heading_match:
            heading_match = ACKNOWLEDGMENTS_INLINE_HEADING_RE.search(stripped)
        if not heading_match:
            continue
        window = lines[index : min(len(lines), index + 6)]
        heading_evidence = stripped[heading_match.start() :].strip()
        evidence = " ".join(
            [heading_evidence]
            + [
                row["stripped"]
                for row in window[1:]
                if row["stripped"]
            ]
        )
        findings.append(
            _make_pdf_semantic_finding(
                finding_id="PDFSEM-anonymous-acknowledgments",
                category="anonymous_review_risk",
                severity="blocker",
                evidence=evidence or stripped,
                diagnosis=(
                    "An acknowledgments section is visible in an anonymous-review PDF."
                ),
                proposed_action=(
                    "Remove acknowledgments, thanks, funding, and collaborator-identifying text from "
                    "the anonymous review version or move it to camera-ready material."
                ),
                page=item.get("page"),
                line=item.get("line"),
            )
        )
    return findings


def _line_index(pages: list[str]) -> list[Dict[str, Any]]:
    indexed: list[Dict[str, Any]] = []
    for page_number, page_text in enumerate(pages, 1):
        for line_number, raw_line in enumerate(page_text.splitlines(), 1):
            indexed.append(
                {
                    "page": page_number,
                    "line": line_number,
                    "text": raw_line,
                    "stripped": raw_line.strip(),
                }
            )
    return indexed


def _extract_reference_titles(lines: list[Dict[str, Any]]) -> Dict[int, str]:
    titles: Dict[int, str] = {}
    in_references = False
    current_num: int | None = None
    current_parts: list[str] = []

    def flush_current() -> None:
        nonlocal current_num, current_parts
        if current_num is not None and current_parts:
            titles[current_num] = " ".join(part.strip() for part in current_parts if part.strip())
        current_num = None
        current_parts = []

    for item in lines:
        stripped = item["stripped"]
        if not in_references:
            if REFERENCES_HEADING_RE.match(stripped):
                in_references = True
            continue
        if not stripped:
            continue
        if APPENDIX_HEADING_RE.search(stripped) or TABLE_CAPTION_RE.search(stripped):
            flush_current()
            continue
        match = REFERENCE_ENTRY_RE.search(stripped)
        if match:
            if current_num is not None and match.start() > 0:
                prefix = stripped[: match.start()].strip()
                if prefix:
                    current_parts.append(prefix)
            flush_current()
            current_num = int(match.group("num"))
            title_part = re.split(r"\s\[\d+\]\s+", match.group("title"), maxsplit=1)[0]
            current_parts = [title_part]
            continue
        if current_num is not None:
            continuation = re.split(r"\s\[\d+\]\s+", stripped, maxsplit=1)[0]
            current_parts.append(continuation)
    flush_current()
    return titles


def _find_public_repository_urls(text: str, *, venue_year: str) -> list[Dict[str, Any]]:
    findings: list[Dict[str, Any]] = []
    anonymity_policy = _submission_anonymity_policy(venue_year)
    seen: set[str] = set()
    body_text = _text_before_references(text)
    line_starts: list[int] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        line_starts.append(offset)
        offset += len(line)
    all_lines = text.splitlines()

    def location_for_offset(position: int) -> tuple[int | None, str]:
        current_line = 1
        for index, line_start in enumerate(line_starts, 1):
            if line_start <= position:
                current_line = index
            else:
                break
        window = all_lines[max(0, current_line - 6) : min(len(all_lines), current_line + 5)]
        return current_line, " ".join(part.strip() for part in window if part.strip())

    matches = list(PUBLIC_REPOSITORY_URL_RE.finditer(body_text))
    matches.extend(PUBLIC_REPOSITORY_URL_FRAGMENT_RE.finditer(body_text))
    for match in matches:
        raw_url = match.group(0).rstrip(".")
        url = raw_url if raw_url.startswith("http") else f"https:{raw_url}"
        if url in seen:
            continue
        _, evidence_window = location_for_offset(match.start())
        if not PUBLIC_REPOSITORY_CONTEXT_RE.search(evidence_window):
            continue
        seen.add(url)
        if re.search(r"\b(?:anonymous|anon|doubleblind|blind-review)\b", url, re.IGNORECASE):
            severity = "warning"
            diagnosis = "Repository URL appears in the PDF and still needs anonymity review."
        else:
            if anonymity_policy == "anonymous":
                severity = "blocker"
                diagnosis = "Public repository URL is visible in an anonymous-review target."
            elif anonymity_policy == "track_ambiguous":
                severity = "warning"
                diagnosis = (
                    "Public repository URL is visible, but the venue/year contract is track ambiguous; "
                    "confirm whether the target track is double-blind or single-blind before treating it "
                    "as an anonymity blocker."
                )
            elif anonymity_policy == "single_blind":
                severity = "warning"
                diagnosis = (
                    "Public repository URL is visible in a single-blind or camera-ready target; this is "
                    "not an anonymity blocker, but confirm artifact availability and public-release rules."
                )
            else:
                severity = "warning"
                diagnosis = "Public repository URL is visible; confirm this is allowed for the submission mode."
        line_number, evidence = location_for_offset(match.start())
        findings.append(
            _make_pdf_semantic_finding(
                finding_id="PDFSEM-anonymous-public-repository-url",
                category="anonymous_review_risk",
                severity=severity,
                line=line_number,
                evidence=evidence,
                diagnosis=diagnosis,
                proposed_action=(
                    "Replace with an approved anonymous artifact link, remove until camera-ready, "
                    "or document why the venue permits the public URL."
                )
            )
        )
    return findings


def _find_bibliography_appendix_interleaving(lines: list[Dict[str, Any]]) -> list[Dict[str, Any]]:
    references_start = next(
        (index for index, item in enumerate(lines) if REFERENCES_HEADING_RE.match(item["stripped"])),
        None,
    )
    if references_start is None:
        return []

    appendix_index: int | None = None
    appendix_item: Dict[str, Any] | None = None
    for index in range(references_start + 1, len(lines)):
        stripped = lines[index]["stripped"]
        if not stripped:
            continue
        if APPENDIX_HEADING_RE.search(stripped) or TABLE_CAPTION_RE.search(stripped):
            appendix_index = index
            appendix_item = lines[index]
            break
    if appendix_index is None or appendix_item is None:
        return []

    later_reference = next(
        (
            item
            for item in lines[appendix_index + 1 :]
            if REFERENCE_ENTRY_RE.match(item["stripped"])
        ),
        None,
    )
    if later_reference is None:
        return []

    interleaved_items = [
        item["stripped"]
        for item in lines[appendix_index : lines.index(later_reference)]
        if APPENDIX_HEADING_RE.search(item["stripped"]) or TABLE_CAPTION_RE.search(item["stripped"])
    ]
    evidence = (
        f"{'; '.join(interleaved_items)} appears before later reference entry "
        f"{later_reference['stripped']}."
    )
    return [
        _make_pdf_semantic_finding(
            finding_id="PDFSEM-bibliography-appendix-interleaving",
            category="rendered_bibliography_appendix_order",
            severity="blocker",
            page=appendix_item["page"],
            line=appendix_item["line"],
            evidence=evidence,
            diagnosis=(
                "Appendix/table material starts before the references finish in the rendered PDF. "
                "This breaks the expected main text -> references -> appendix order."
            ),
            proposed_action=(
                "Recompile or constrain floats so all bibliography entries finish before appendix "
                "headings, appendix tables, and appendix captions."
            ),
        )
    ]


def _find_caption_numeric_scope_drift(text: str) -> list[Dict[str, Any]]:
    normalized = _normalize_pdf_text(text)
    compact = re.sub(r"\s+", " ", normalized)
    threshold_match = re.search(
        r"(?P<threshold>\d+(?:\.\d+)?)\s*%\s*\+[^.]{0,180}?"
        r"(?:≤|<=|up to|at most)\s*(?P<scope>\d+)\s+"
        r"(?P<unit>records?|items?|examples?|samples?|cases?|instances?|entries?)",
        compact,
        re.IGNORECASE,
    )
    if not threshold_match:
        return []
    unit = threshold_match.group("unit")
    strata_match = re.search(
        r"(?P<label>[A-Za-z][A-Za-z0-9 _/-]{0,80}?)\s*\(\s*"
        r"(?P<lo>\d+)\s*[-–]\s*(?P<hi>\d+)\s+"
        rf"(?:index\s+)?{re.escape(unit)}\s*\)\s*:\s*(?P<value>\d+(?:\.\d+)?)\s*%",
        compact,
        re.IGNORECASE,
    )
    if not strata_match:
        return []

    threshold = float(threshold_match.group("threshold"))
    scope_upper = int(threshold_match.group("scope"))
    hi = int(strata_match.group("hi"))
    value = float(strata_match.group("value"))
    if hi > scope_upper or value >= threshold:
        return []

    evidence = (
        f"Caption/global claim says {threshold_match.group('threshold')}%+ over a ≤{scope_upper} "
        f"{unit} scope, but sub-stratum {strata_match.group('lo')}-{hi} {unit} reports "
        f"{strata_match.group('value')}%."
    )
    return [
        _make_pdf_semantic_finding(
            finding_id="PDFSEM-caption-numeric-scope-drift",
            category="gcs_numeric_scope_drift",
            severity="warning",
            evidence=evidence,
            diagnosis=(
                "A caption-level aggregate claim over a bounded scope overstates a lower sub-stratum. "
                "Reviewers may read this as a contradiction or inflated conclusion."
            ),
            proposed_action=(
                "Rewrite the caption/prose to distinguish the aggregate scope from its sub-strata, and add "
                "the relevant comparison if the conclusion depends on it."
            ),
        )
    ]


def _citation_contexts(text: str) -> list[tuple[int, str]]:
    normalized = _normalize_pdf_text(text)
    contexts: list[tuple[int, str]] = []
    sentence_like = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", normalized))
    for sentence in sentence_like:
        for match in re.finditer(r"\[(\d+)\]", sentence):
            contexts.append((int(match.group(1)), sentence.strip()))
    lines = normalized.splitlines()
    for index, line in enumerate(lines):
        if "[" not in line:
            continue
        window = " ".join(
            part.strip()
            for part in lines[max(0, index - 1) : min(len(lines), index + 3)]
            if part.strip()
        )
        for match in re.finditer(r"\[(\d+)\]", line):
            contexts.append((int(match.group(1)), window))
    return contexts


def _references_text(text: str) -> str:
    match = re.search(r"(?im)^\s*(?:\d+\s+)?references\b.*$", text)
    if not match:
        return ""
    return text[match.start() :]


def _artifact_tokens(context: str) -> list[str]:
    tokens = re.findall(r"\b[A-Z][A-Za-z0-9]+(?:-[A-Z][A-Za-z0-9]+)+\b", context)
    seen: set[str] = set()
    ordered: list[str] = []
    for token in tokens:
        if token in seen:
            continue
        seen.add(token)
        ordered.append(token)
    return ordered


def _reference_window_for_artifact(text: str, artifact_token: str) -> str:
    refs = _references_text(text)
    if not refs:
        return ""
    match = re.search(re.escape(artifact_token), refs, re.IGNORECASE)
    if not match:
        return ""
    window = refs[match.start() : match.start() + 420]
    return re.sub(r"\s+", " ", window)


DOMAIN_KEYWORD_GROUPS: dict[str, tuple[str, ...]] = {
    "biomedical": (
        "protein",
        "genomic",
        "genome",
        "molecular",
        "clinical",
        "medical",
        "biological",
        "bioinformatics",
    ),
    "traffic": (
        "traffic",
        "road",
        "route",
        "vehicle",
        "mobility",
        "transportation",
        "trajectory",
    ),
    "human_visual": (
        "human",
        "actor",
        "avatar",
        "pose",
        "face",
        "gesture",
        "person",
        "rendering",
    ),
    "natural_language": (
        "language",
        "text",
        "dialogue",
        "translation",
        "summarization",
        "question answering",
    ),
    "security": (
        "security",
        "malware",
        "vulnerability",
        "attack",
        "privacy",
        "intrusion",
    ),
}


def _domain_groups(text: str) -> set[str]:
    lowered = text.lower()
    groups: set[str] = set()
    for group, keywords in DOMAIN_KEYWORD_GROUPS.items():
        if any(re.search(rf"\b{re.escape(keyword)}\b", lowered) for keyword in keywords):
            groups.add(group)
    return groups


def _find_citation_title_claim_mismatch(
    text: str, lines: list[Dict[str, Any]]
) -> list[Dict[str, Any]]:
    reference_titles = _extract_reference_titles(lines)
    findings: list[Dict[str, Any]] = []
    seen: set[tuple[int, str]] = set()
    for number, context in _citation_contexts(text):
        title = reference_titles.get(number, "")
        if not title:
            continue
        for artifact_token in _artifact_tokens(context):
            expanded_title = title
            if artifact_token.lower() not in expanded_title.lower():
                expanded = _reference_window_for_artifact(text, artifact_token)
                if expanded and expanded not in expanded_title:
                    expanded_title = f"{expanded_title} {expanded}".strip()
            if artifact_token.lower() not in expanded_title.lower():
                continue
            context_without_artifact_name = re.sub(
                re.escape(artifact_token),
                " ",
                context,
                flags=re.IGNORECASE,
            )
            context_groups = _domain_groups(context_without_artifact_name)
            title_groups = _domain_groups(expanded_title)
            if not context_groups or not title_groups or not context_groups.isdisjoint(title_groups):
                continue
            dedupe_key = (number, artifact_token.lower())
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            findings.append(
                _make_pdf_semantic_finding(
                    finding_id="PDFSEM-citation-title-claim-mismatch",
                    category="citation_claim_support",
                    severity="blocker",
                    evidence=f"Local claim: {context} Reference [{number}] title: {expanded_title}",
                    diagnosis=(
                        "The cited title appears to describe a different domain than the local semantic "
                        "explanation for the same named artifact."
                    ),
                    proposed_action=(
                        "Inspect the citation context and bibliography title; replace, remove, or qualify the "
                        "local example if the citation does not support the claimed artifact role."
                    ),
                )
            )
    return findings


def _scan_pdf_text_semantic_preflight(
    text: str,
    *,
    venue_year: str,
    pdf_name: str,
) -> Dict[str, Any]:
    normalized_text = _normalize_pdf_text(text)
    pages = normalized_text.split("\f") if "\f" in normalized_text else [normalized_text]
    lines = _line_index(pages)
    anonymous_review = _is_anonymous_review_target(venue_year) or _text_signals_anonymous_submission(
        normalized_text
    )
    findings: list[Dict[str, Any]] = []
    findings.extend(_find_public_repository_urls(normalized_text, venue_year=venue_year))
    findings.extend(_find_anonymous_acknowledgments(lines, anonymous_review=anonymous_review))
    findings.extend(_find_bibliography_appendix_interleaving(lines))
    findings.extend(_find_caption_numeric_scope_drift(normalized_text))
    findings.extend(_find_citation_title_claim_mismatch(normalized_text, lines))

    blockers = sum(1 for finding in findings if finding["severity"] == "blocker")
    warnings = sum(1 for finding in findings if finding["severity"] == "warning")
    return {
        "schema_version": "1.0",
        "status": "checked",
        "audit_time": datetime.now(timezone.utc).isoformat(),
        "pdf": pdf_name,
        "scanner": {
            "name": "pdf_submission_semantic_preflight",
            "candidate_policy": "script_candidate_requires_semantic_review",
        },
        "summary": {
            "finding_count": len(findings),
            "blockers": blockers,
            "warnings": warnings,
            "agent_review_required": bool(findings),
        },
        "findings": findings,
    }


def _extract_pdf_text_pages(pdf_path: Path) -> list[str]:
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
    return completed.stdout.split("\f")


def _pdf_candidate_paths(root: Path, artifact_summary: Dict[str, Any]) -> list[Path]:
    manifest = artifact_summary.get("raw", {}) if isinstance(artifact_summary, dict) else {}
    pdf_candidates = manifest.get("pdf_candidates", []) or manifest.get("pdfs", [])
    paths: list[Path] = []
    seen: set[Path] = set()
    if root.is_file() and root.suffix.lower() == ".pdf":
        paths.append(root)
        seen.add(root.resolve())
    if not pdf_candidates:
        return paths
    base = root if root.is_dir() else root.parent
    first = pdf_candidates[0]
    for candidate in pdf_candidates:
        pdf_path = Path(candidate["path"] if isinstance(candidate, dict) else candidate)
        if not pdf_path.is_absolute():
            pdf_path = base / pdf_path
        resolved = pdf_path.resolve()
        if resolved in seen:
            continue
        paths.append(pdf_path)
        seen.add(resolved)
    return paths


def _select_pdf_path(root: Path, artifact_summary: Dict[str, Any], venue_year: str) -> Path | None:
    candidates = _pdf_candidate_paths(root, artifact_summary)
    if not candidates:
        return None
    if root.is_file() and root.suffix.lower() == ".pdf":
        return root
    normalized_target = re.sub(r"[^a-z0-9]+", "", venue_year.lower())
    target_tokens = [
        token
        for token in {
            normalized_target,
            normalized_target.replace("20", "", 1) if normalized_target.startswith("20") else normalized_target,
            normalized_target.replace("/", ""),
            re.sub(r"\d+", "", normalized_target),
            "".join(re.findall(r"\d+", normalized_target)),
        }
        if token
    ]
    for candidate in candidates:
        name = re.sub(r"[^a-z0-9]+", "", candidate.name.lower())
        if any(token and token in name for token in target_tokens):
            return candidate
    existing = [candidate for candidate in candidates if candidate.exists()]
    if existing:
        return max(existing, key=lambda path: path.stat().st_mtime)
    return candidates[0]


def _run_pdf_semantic_preflight_if_possible(
    root: Path,
    out_dir: Path,
    artifact_summary: Dict[str, Any],
    venue_year: str,
) -> Dict[str, Any]:
    output_path = out_dir / "pdf_submission_semantic_preflight.json"
    pdf_path = _select_pdf_path(root, artifact_summary, venue_year)
    if pdf_path is None:
        report = {
            "schema_version": "1.0",
            "status": "unavailable",
            "reason": "no compiled PDF candidate discovered",
            "audit_artifact": output_path.name,
            "summary": {"finding_count": 0, "blockers": 0, "warnings": 0, "agent_review_required": False},
            "findings": [],
        }
        output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return report
    try:
        pages = _extract_pdf_text_pages(pdf_path)
        report = _scan_pdf_text_semantic_preflight(
            "\f".join(pages),
            venue_year=venue_year,
            pdf_name=_rel(pdf_path.resolve(), root),
        )
        report["audit_artifact"] = output_path.name
        output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return report
    except Exception as exc:
        report = {
            "schema_version": "1.0",
            "status": "unavailable",
            "reason": f"PDF semantic preflight failed or required local tools are unavailable: {exc}",
            "audit_artifact": output_path.name,
            "summary": {"finding_count": 0, "blockers": 0, "warnings": 0, "agent_review_required": False},
            "findings": [],
        }
        output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return report


def _pdf_ai_base_finding(
    *,
    index: int,
    checkpoint_id: str,
    category: str,
    severity: str,
    evidence_text: str,
    diagnosis: str,
    action_type: str,
    page: int | None,
    confidence: float,
) -> Dict[str, Any]:
    return {
        "finding_id": f"PDFAISTYLE-{index:04d}",
        "checkpoint_id": checkpoint_id,
        "category": category,
        "severity": severity,
        "confidence": confidence,
        "location": {
            "file": "PDF text",
            "section": "",
            "paragraph_id": "",
            "line_start": 0,
            "line_end": 0,
            "pdf_page": page,
        },
        "evidence_text": " ".join(evidence_text.split()),
        "diagnosis": diagnosis,
        "basis": {
            "rule_source": "style_risk_heuristic",
            "explanation": "PDF text candidate generated from reviewer-facing prose-risk heuristics.",
        },
        "review_action": {
            "action_type": action_type,
            "required_evidence": ["PDF-visible local context", "paper-specific method/result evidence"],
            "suggested_author_action": "Confirm in context, then decide whether the prose should be calibrated or grounded without changing facts.",
        },
        "preserve": {
            "citations": True,
            "numbers": True,
            "labels": True,
            "macros": True,
            "technical_terms": True,
            "latex_environments": True,
        },
        "requires_human_review": True,
        "agent_review": {
            "required": True,
            "reason": "script_candidate_requires_semantic_review",
        },
        "final_status": "open",
    }


def _pdf_sentences(text: str) -> list[tuple[int | None, str]]:
    sentences: list[tuple[int | None, str]] = []
    for page_number, page_text in enumerate(text.split("\f"), 1):
        cleaned = re.sub(r"\s+", " ", page_text)
        for sentence in re.split(r"(?<=[.!?])\s+", cleaned):
            stripped = sentence.strip()
            if len(stripped) < 40:
                continue
            if len(stripped) > 700:
                continue
            sentences.append((page_number, stripped))
    return sentences


def _marker_hits(text: str, markers: list[str]) -> list[str]:
    lowered = text.lower()
    return [marker for marker in markers if marker in lowered]


def _scan_pdf_text_ai_prose(text: str, *, pdf_name: str) -> Dict[str, Any]:
    normalized = _normalize_pdf_text(text)
    sentences = _pdf_sentences(normalized)
    findings: list[Dict[str, Any]] = []

    for page, sentence in sentences:
        vague_hits = _marker_hits(sentence, PDF_AI_VAGUE_MARKERS)
        promo_hits = _marker_hits(sentence, PDF_AI_PROMOTIONAL_PHRASES)
        transition_hits = _marker_hits(sentence, PDF_AI_TRANSITIONS)
        evidence_grounded = bool(PDF_AI_EVIDENCE_RE.search(sentence))

        if len(vague_hits) >= 2 and not evidence_grounded:
            findings.append(
                _pdf_ai_base_finding(
                    index=len(findings) + 1,
                    checkpoint_id="C02",
                    category="low_information_expression",
                    severity="warning",
                    page=page,
                    evidence_text=sentence,
                    diagnosis=(
                        "PDF-visible sentence contains multiple generic evaluative terms without concrete "
                        "method, dataset, metric, citation, or scope grounding."
                    ),
                    action_type="specificity_injection",
                    confidence=0.58,
                )
            )
        if promo_hits:
            findings.append(
                _pdf_ai_base_finding(
                    index=len(findings) + 1,
                    checkpoint_id="C05",
                    category="claim_strength_promotional_language",
                    severity="warning",
                    page=page,
                    evidence_text=sentence,
                    diagnosis=(
                        "PDF-visible prose uses promotional or over-strong phrasing that may read as "
                        "AI-like or under-calibrated unless tied to specific evidence."
                    ),
                    action_type="claim_calibration",
                    confidence=0.62,
                )
            )
        if not evidence_grounded and re.search(
            r"\b(?:achieves|improves|demonstrates|shows|validates|outperforms|supports)\b",
            sentence,
            re.IGNORECASE,
        ):
            findings.append(
                _pdf_ai_base_finding(
                    index=len(findings) + 1,
                    checkpoint_id="C04",
                    category="claim_specificity_evidence_gap",
                    severity="warning",
                    page=page,
                    evidence_text=sentence,
                    diagnosis=(
                        "Claim-like PDF sentence lacks visible evidence anchors such as a metric, table, "
                        "figure, dataset, citation, or scoped condition."
                    ),
                    action_type="evidence_grounding_review",
                    confidence=0.57,
                )
            )
        if transition_hits and len(sentence.split()) < 28:
            findings.append(
                _pdf_ai_base_finding(
                    index=len(findings) + 1,
                    checkpoint_id="C09",
                    category="mechanical_transition_or_padding",
                    severity="info",
                    page=page,
                    evidence_text=sentence,
                    diagnosis=(
                        "Short sentence relies on a mechanical transition phrase; inspect neighboring "
                        "sentences for padding or weak logical connection."
                    ),
                    action_type="transition_compression",
                    confidence=0.52,
                )
            )

    findings.append(
        _pdf_ai_base_finding(
            index=len(findings) + 1,
            checkpoint_id="C10",
            category="risk_calibration",
            severity="info",
            page=None,
            evidence_text="Risk calibration: PDF-text findings are reviewer-facing prose-risk candidates, not AI-authorship evidence.",
            diagnosis="All PDF-text candidates require agent review before final classification or author-facing suggestion.",
            action_type="human_review",
            confidence=1.0,
        )
    )

    severity_counts = _severity_counts_for_findings(findings)
    by_checkpoint: Dict[str, int] = {}
    for finding in findings:
        checkpoint = str(finding.get("checkpoint_id", ""))
        by_checkpoint[checkpoint] = by_checkpoint.get(checkpoint, 0) + 1
    return {
        "schema_version": "1.0",
        "status": "checked",
        "repo_id": Path(pdf_name).stem,
        "paper_title": "",
        "audit_time": datetime.now(timezone.utc).isoformat(),
        "diagnosis_mode": "read_only_pdf_text",
        "scanner": {
            "name": "pdf_ai_prose_risk",
            "candidate_policy": "script_candidate_requires_semantic_review",
        },
        "system_requirements": {
            "repository_coverage": {
                "status": "pdf_text",
                "included_files": [pdf_name],
                "excluded_files": [],
                "unreadable_files": [],
                "coverage_gaps": ["LaTeX source unavailable; PDF text fallback used."],
            },
            "read_only_integrity": {
                "status": "pass",
                "changed_files_during_diagnosis": [],
                "pre_run_hash_manifest": "",
                "post_run_hash_manifest": "",
            },
        },
        "summary": {
            "total_findings": len(findings),
            "severity_counts": severity_counts,
            "findings_by_checkpoint": dict(sorted(by_checkpoint.items())),
            "sections_with_highest_risk": [],
            "human_review_required": any(
                finding.get("agent_review", {}).get("required")
                for finding in findings
                if finding.get("checkpoint_id") != "C10"
            ),
        },
        "findings": findings,
    }


def _run_pdf_ai_prose_if_possible(
    root: Path,
    out_dir: Path,
    artifact_summary: Dict[str, Any],
    venue_year: str,
) -> tuple[Dict[str, Any], Path]:
    output_path = out_dir / "pdf_ai_style_audit.yaml"
    pdf_path = _select_pdf_path(root, artifact_summary, venue_year)
    if pdf_path is None:
        report = {
            "schema_version": "1.0",
            "status": "unavailable",
            "error": "no compiled PDF candidate discovered",
            "summary": {"total_findings": 0, "severity_counts": {}, "findings_by_checkpoint": {}},
            "findings": [],
            "system_requirements": {
                "read_only_integrity": {"status": "unavailable"},
                "repository_coverage": {"status": "unavailable", "included_files": []},
            },
        }
        output_path.write_text(yaml.safe_dump(report, sort_keys=False, allow_unicode=True), encoding="utf-8")
        return report, output_path
    try:
        pages = _extract_pdf_text_pages(pdf_path)
        report = _scan_pdf_text_ai_prose(
            "\f".join(pages),
            pdf_name=_rel(pdf_path.resolve(), root),
        )
        output_path.write_text(yaml.safe_dump(report, sort_keys=False, allow_unicode=True), encoding="utf-8")
        return report, output_path
    except Exception as exc:
        report = {
            "schema_version": "1.0",
            "status": "unavailable",
            "error": f"PDF AI-prose scan failed or required local tools are unavailable: {exc}",
            "summary": {"total_findings": 0, "severity_counts": {}, "findings_by_checkpoint": {}},
            "findings": [],
            "system_requirements": {
                "read_only_integrity": {"status": "unavailable"},
                "repository_coverage": {"status": "unavailable", "included_files": []},
            },
        }
        output_path.write_text(yaml.safe_dump(report, sort_keys=False, allow_unicode=True), encoding="utf-8")
        return report, output_path


def _pdf_semantic_module_summary(report: Dict[str, Any]) -> Dict[str, Any]:
    summary = report.get("summary", {})
    finding_count = int(summary.get("finding_count", 0) or 0)
    if report.get("status") == "checked":
        review_status = "script_checked_requires_agent_review" if finding_count else "script_checked"
    else:
        review_status = "unavailable_with_reason"
    return {
        "status": report.get("status", "unavailable"),
        "review_status": review_status,
        "audit_artifact": report.get("audit_artifact", "pdf_submission_semantic_preflight.json"),
        "reason": report.get("reason", ""),
        "finding_count": finding_count,
        "summary": summary,
        "findings": report.get("findings", []),
        "agent_review_required": bool(summary.get("agent_review_required")) or finding_count > 0,
    }


def _run_gcs_fact_ledger_if_possible(
    root: Path,
    main_tex: Optional[str],
    out_dir: Path,
    artifact_summary: Dict[str, Any],
    venue_year: str,
) -> Dict[str, Any]:
    try:
        scanner = _load_module(GCS_AUDIT_SCRIPT_PATH, "submission_review_extract_fact_ledger")
        selected_pdf = _select_pdf_path(root, artifact_summary, venue_year)
        pdf_arg: Path | None = None
        if selected_pdf is not None and not (root.is_file() and root.suffix.lower() == ".pdf"):
            pdf_arg = selected_pdf
        report = scanner.extract_target_fact_ledger(root, main_tex=main_tex, pdf_path=pdf_arg)
        artifacts = scanner.write_fact_ledger_bundle(report, out_dir)
        summary = report.get("summary", {})
        return {
            "status": "checked",
            "review_status": "script_checked_requires_agent_review",
            "observed_fact_ledger": artifacts.get("observed_fact_ledger", "observed_fact_ledger.yaml"),
            "fact_chain_candidates": artifacts.get("fact_chain_candidates", "fact_chain_candidates.yaml"),
            "paper_fact_registry": artifacts.get("paper_fact_registry", "paper_fact_registry.yaml"),
            "observed_fact_count": int(summary.get("observed_fact_count", 0) or 0),
            "fact_chain_candidate_count": int(summary.get("fact_chain_candidate_count", 0) or 0),
            "candidate_policy": report.get("candidate_policy", "evidence_only_no_correctness_judgment"),
            "agent_review_required": True,
        }
    except Exception as exc:
        fallback = {
            "schema_version": "1.0",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "module": "submission-review-gcs-audit",
            "status": "unavailable",
            "candidate_policy": "evidence_only_no_correctness_judgment",
            "source_summary": {"source_kind": "unavailable", "sources": []},
            "summary": {"observed_fact_count": 0, "fact_chain_candidate_count": 0},
            "observed_facts": [],
            "fact_chain_candidates": [],
            "unavailable_evidence": [
                {"kind": "gcs_fact_ledger", "reason": str(exc)},
            ],
        }
        observed_path = out_dir / "observed_fact_ledger.yaml"
        candidates_path = out_dir / "fact_chain_candidates.yaml"
        registry_path = out_dir / "paper_fact_registry.yaml"
        observed_path.write_text(yaml.safe_dump(fallback, sort_keys=False, allow_unicode=True), encoding="utf-8")
        candidates_path.write_text(
            yaml.safe_dump(
                {
                    "schema_version": "1.0",
                    "candidate_policy": "evidence_only_no_correctness_judgment",
                    "fact_chain_candidates": [],
                },
                sort_keys=False,
                allow_unicode=True,
            ),
            encoding="utf-8",
        )
        registry_path.write_text(
            yaml.safe_dump(
                {
                    "schema_version": "1.0",
                    "status": "unavailable",
                    "registry_policy": "canonical_only_when_source_backed",
                    "canonical_facts": [],
                    "unavailable_reason": str(exc),
                },
                sort_keys=False,
                allow_unicode=True,
            ),
            encoding="utf-8",
        )
        return {
            "status": "unavailable",
            "review_status": "unavailable_with_reason",
            "observed_fact_ledger": observed_path.name,
            "fact_chain_candidates": candidates_path.name,
            "paper_fact_registry": registry_path.name,
            "observed_fact_count": 0,
            "fact_chain_candidate_count": 0,
            "candidate_policy": "evidence_only_no_correctness_judgment",
            "agent_review_required": True,
            "error": str(exc),
        }


def _run_ai_scan(root: Path, main_tex: Optional[str], full_ai_prose: bool) -> Dict[str, Any]:
    try:
        ai_scanner = _load_ai_scanner()
        return ai_scanner.scan_repository(root, main_tex=main_tex, full=full_ai_prose)
    except Exception as exc:
        return {
            "schema_version": "1.0",
            "status": "unavailable",
            "error": str(exc),
            "summary": {"total_findings": 0, "severity_counts": {}, "findings_by_checkpoint": {}},
            "findings": [],
            "system_requirements": {
                "read_only_integrity": {"status": "unavailable"},
                "repository_coverage": {
                    "status": "unavailable",
                    "included_files": [],
                    "coverage_gaps": [str(exc)],
                },
            },
        }


def run_audit(
    repo_root: str | Path,
    *,
    main_tex: Optional[str] = None,
    output_dir: str | Path = ".texagent_submission_review",
    venue_year: str = "generic",
    full_ai_prose: bool = False,
    review_contract: str | Path | None = None,
) -> Dict[str, Any]:
    root = Path(repo_root).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    environment = _load_module(
        ENVIRONMENT_CHECK_PATH, "submission_review_check_environment"
    ).check_environment()
    contract = _load_review_contract(review_contract)
    venue_year = _contract_venue_year(contract, venue_year) if contract else venue_year
    artifact_summary = _run_artifact_discovery(root, out_dir)
    source_ai_audit = _run_ai_scan(root, main_tex, full_ai_prose)
    source_ai_audit = _invalidate_garbled_ai_audit(source_ai_audit)
    source_ai_artifact = out_dir / "ai_style_audit.yaml"
    source_ai_artifact.write_text(
        yaml.safe_dump(source_ai_audit, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    pdf_ai_audit: Dict[str, Any] | None = None
    pdf_ai_artifact: Path | None = None
    if source_ai_audit.get("status") == "unavailable":
        pdf_ai_audit, pdf_ai_artifact = _run_pdf_ai_prose_if_possible(
            root,
            out_dir,
            artifact_summary,
            venue_year,
        )
        ai_audit = _merge_ai_audits(source_ai_audit, pdf_ai_audit)
        ai_artifact = pdf_ai_artifact if ai_audit is pdf_ai_audit else source_ai_artifact
        pdf_fallback_used = ai_audit is pdf_ai_audit
    else:
        ai_audit = source_ai_audit
        ai_artifact = source_ai_artifact
        pdf_fallback_used = False
    citation_summary = _run_citation_integrity(root, main_tex, out_dir)
    visual_summary = _run_visual_preflight_if_possible(root, main_tex, out_dir, artifact_summary)
    pdf_semantic_report = _run_pdf_semantic_preflight_if_possible(
        root,
        out_dir,
        artifact_summary,
        venue_year,
    )
    pdf_semantic_summary = _pdf_semantic_module_summary(pdf_semantic_report)
    gcs_fact_summary = _run_gcs_fact_ledger_if_possible(
        root,
        main_tex,
        out_dir,
        artifact_summary,
        venue_year,
    )
    contract_summary = _contract_module_summary(root, main_tex, contract, out_dir)

    ai_summary = _ai_module_summary(
        ai_audit,
        ai_artifact.name,
        source_ai_audit=source_ai_audit,
        pdf_fallback_used=pdf_fallback_used,
        full_ai_prose=full_ai_prose,
    )
    readiness = _status_from_ai_audit(ai_audit)
    readiness_reasons: list[str] = []
    if readiness == "blocked":
        readiness_reasons.append("AI-prose blocker candidates require review")
    if citation_summary.get("blockers", 0):
        readiness = "blocked"
        readiness_reasons.append("citation-integrity blockers require review")
    visual_major_count = _visual_major_or_critical_count(visual_summary)
    if _visual_preflight_requires_blocking_review(visual_summary):
        readiness = "blocked"
        if visual_major_count:
            readiness_reasons.append(
                f"visual-layout preflight has {visual_major_count} major/critical finding(s) requiring review"
            )
        else:
            readiness_reasons.append("visual-layout preflight gatekeeper blocker requires review")
    if pdf_semantic_summary.get("summary", {}).get("blockers", 0):
        readiness = "blocked"
        readiness_reasons.append("PDF semantic blockers require review")
    elif readiness == "ready" and pdf_semantic_summary.get("summary", {}).get("warnings", 0):
        readiness = "minor issues"
    if contract_summary.get("blockers", 0):
        readiness = "blocked"
        readiness_reasons.append("review-contract blockers require review")
    elif readiness == "ready" and contract_summary.get("warnings", 0):
        readiness = "minor issues"
    agent_queue = _agent_review_queue(
        ai_summary=ai_summary,
        citation_summary=citation_summary,
        visual_summary=visual_summary,
        artifact_summary=artifact_summary,
        pdf_semantic_summary=pdf_semantic_summary,
        gcs_fact_summary=gcs_fact_summary,
        contract_summary=contract_summary,
    )
    included_files = (
        ai_audit.get("system_requirements", {})
        .get("repository_coverage", {})
        .get("included_files", [])
    )
    main_tex_display = main_tex or (included_files[0] if included_files else "")
    layout_blockers = []
    if _visual_preflight_requires_blocking_review(visual_summary):
        layout_blockers.append(
            {
                "module": "visual_layout_quality",
                "status": "requires_agent_review",
                "evidence": visual_summary.get(
                    "audit_artifact", "visual_preflight/tf_visual_preflight_report.json"
                ),
                "major_or_critical findings": visual_major_count,
                "gatekeeper decision": visual_summary.get("gatekeeper_decision", ""),
                "priority pages": visual_summary.get("priority_pages", []),
                "suggested author action": "Inspect and close the flagged rendered-layout pages/objects before submission.",
            }
        )
    final_report_gate = _final_report_closure_gate(
        ai_summary=ai_summary,
        citation_summary=citation_summary,
        visual_summary=visual_summary,
        artifact_summary=artifact_summary,
        pdf_semantic_summary=pdf_semantic_summary,
        gcs_fact_summary=gcs_fact_summary,
        contract_summary=contract_summary,
    )
    open_closure_modules = [
        item["module"]
        for item in final_report_gate.get("required_modules", [])
        if item.get("required_in_final_report")
        and item.get("closure_status")
        in {"requires_agent_review", "script_checked_requires_agent_review"}
    ]
    if agent_queue or open_closure_modules:
        readiness = "blocked"
        closure_reason = (
            "final-report closure gate has open module(s): "
            + ", ".join(open_closure_modules[:8])
        )
        if len(open_closure_modules) > 8:
            closure_reason += f", +{len(open_closure_modules) - 8} more"
        if closure_reason not in readiness_reasons:
            readiness_reasons.append(closure_reason)
    audit = {
        "schema_version": "1.0",
        "audit_time": datetime.now(timezone.utc).isoformat(),
        "mode": "review",
        "target": {
            "venue_year_or_generic": venue_year or "generic",
            "main_tex": main_tex_display,
            "repo_root": str(root),
        },
        "readiness": {
            "status": readiness,
            "reason": "; ".join(readiness_reasons)
            if readiness == "blocked"
            else "No blocking module finding from automated preflight checks",
        },
        "agent_review_queue": agent_queue,
        "final_report_closure_gate": final_report_gate,
        "modules": {
            "environment_capabilities": environment,
            "submission_delivery_quality": {
                "status": "requires_agent_review",
                "review_status": "requires_agent_review",
                "evidence_source": "submission-delivery-quality.md, rules/submission_standards, compile_artifacts.json, visual preflight",
                "closure_note": "Agent must close venue, anonymity, checklist/reporting, package, and artifact-readiness rows.",
            },
            "build_package_hygiene": artifact_summary,
            "visual_layout_quality": visual_summary,
            "pdf_submission_semantic_preflight": pdf_semantic_summary,
            "review_contract": contract_summary,
            "gcs_fact_ledger": gcs_fact_summary,
            "gcs_consistency": {
                "status": "requires_agent_review",
                "review_status": "requires_agent_review",
                "evidence_source": "observed_fact_ledger.yaml, fact_chain_candidates.yaml, source/PDF windows, captions, tables, appendix/supplement replicas, citation_integrity_audit.json, pdf_submission_semantic_preflight.json",
                "closure_note": "Agent must use the bundled fact-ledger evidence, perform owner/predicate/scope review, and classify every candidate.",
            },
            "citation_integrity": citation_summary,
            "ai_prose_risk": ai_summary,
        },
        "report_sections": {
            "Target and evidence": {
                "mode": "review",
                "venue/year or generic": venue_year or "generic",
                "review contract": contract_summary.get("contract_path", ""),
                "build command and root": "",
                "PDF/log/preflight evidence": artifact_summary.get("artifact_manifest", ""),
            },
            "Submission/package/layout issues": {
                "blockers": layout_blockers + [
                    {
                        "module": "review_contract",
                        "status": "requires_agent_review",
                        "evidence": finding.get("evidence", ""),
                        "category": finding.get("category", ""),
                        "suggested author action": finding.get("suggested_author_action", ""),
                    }
                    for finding in contract_summary.get("findings", [])
                    if finding.get("severity") == "blocker"
                ],
                "warnings": [
                    {
                        "module": "review_contract",
                        "status": "requires_agent_review",
                        "evidence": finding.get("evidence", ""),
                        "category": finding.get("category", ""),
                        "suggested author action": finding.get("suggested_author_action", ""),
                    }
                    for finding in contract_summary.get("findings", [])
                    if finding.get("severity") == "warning"
                ],
                "human-confirmation items": [],
                "visual preflight": {
                    "status": visual_summary.get("status", "unknown"),
                    "gatekeeper decision": visual_summary.get("gatekeeper_decision", ""),
                    "major_or_critical findings": visual_summary.get("major_or_critical_finding_count", 0),
                    "priority pages": visual_summary.get("priority_pages", []),
                    "audit artifact": visual_summary.get("audit_artifact", ""),
                },
                "PDF semantic preflight": {
                    "status": pdf_semantic_summary.get("status", "unknown"),
                    "blockers": pdf_semantic_summary.get("summary", {}).get("blockers", 0),
                    "warnings": pdf_semantic_summary.get("summary", {}).get("warnings", 0),
                    "findings": pdf_semantic_summary.get("finding_count", 0),
                    "audit artifact": pdf_semantic_summary.get("audit_artifact", ""),
                },
                "review contract": {
                    "status": contract_summary.get("status", "not_provided"),
                    "blockers": contract_summary.get("blockers", 0),
                    "warnings": contract_summary.get("warnings", 0),
                    "target column mode": contract_summary.get("target_column_mode", ""),
                    "target files": contract_summary.get("target_files", []),
                    "findings": contract_summary.get("findings", []),
                    "audit artifact": contract_summary.get("audit_artifact", ""),
                },
            },
            "AI-prose risk findings": {
                "review_status": ai_summary["review_status"],
                "evidence_source": ai_artifact.name,
                "closure_note": "C10 calibration-only findings are not style defects and do not require author action.",
                "source-aware scan status": ai_summary["source_aware_scan_status"],
                "pdf fallback used": ai_summary["pdf_fallback_used"],
                "coverage": ai_summary["coverage"],
                "coverage limitation": ai_summary["coverage_limitation"],
                "read-only integrity": ai_summary["read_only_integrity"],
                "diagnosis mode": ai_audit.get("diagnosis_mode", ""),
                "prompt/provenance residue": ai_summary["prompt_or_provenance_residue_status"],
                "reviewer-facing style risk": ai_summary["reviewer_facing_style_risk_status"],
                "findings by checkpoint": ai_summary["findings_by_checkpoint"],
                "severity counts": ai_summary["severity_counts"],
                "semantic severity counts": ai_summary["semantic_severity_counts"],
                "human-review items": ai_summary["agent_review_required"],
                "candidate closure required": ai_summary["candidate_closure_required"],
                "candidate closure": ai_summary["candidate_closure"],
                "suggested author actions": [],
                "audit artifact": ai_artifact.name,
            },
            "GCS consistency issues": {
                "review_status": "requires_agent_review",
                "evidence_source": "observed_fact_ledger.yaml, fact_chain_candidates.yaml, agent semantic review plus citation_integrity_audit.json and pdf_submission_semantic_preflight.json",
                "closure_note": "Close this section during Agent Closure Pass.",
                "fact ledger": {
                    "review_status": gcs_fact_summary.get("review_status", "unknown"),
                    "observed facts": gcs_fact_summary.get("observed_fact_count", 0),
                    "candidate chains": gcs_fact_summary.get("fact_chain_candidate_count", 0),
                    "observed_fact_ledger": gcs_fact_summary.get("observed_fact_ledger", "observed_fact_ledger.yaml"),
                    "fact_chain_candidates": gcs_fact_summary.get("fact_chain_candidates", "fact_chain_candidates.yaml"),
                    "paper_fact_registry": gcs_fact_summary.get("paper_fact_registry", "paper_fact_registry.yaml"),
                    "candidate_policy": gcs_fact_summary.get("candidate_policy", "evidence_only_no_correctness_judgment"),
                },
                "update": [],
                "preserve": [],
                "ambiguous": [],
                "out_of_scope": [],
                "pdf semantic preflight": {
                    "review_status": pdf_semantic_summary.get("review_status", "unknown"),
                    "blockers": pdf_semantic_summary.get("summary", {}).get("blockers", 0),
                    "warnings": pdf_semantic_summary.get("summary", {}).get("warnings", 0),
                    "findings": pdf_semantic_summary.get("findings", []),
                    "audit artifact": pdf_semantic_summary.get("audit_artifact", ""),
                },
                "citation integrity": {
                    "checked contexts": citation_summary.get("checked_contexts", 0),
                    "blockers": citation_summary.get("blockers", 0),
                    "confirmed issues": citation_summary.get("confirmed_issues", 0),
                    "candidate needs agent review": citation_summary.get(
                        "candidate_needs_agent_review", 0
                    ),
                    "verification unavailable": citation_summary.get("verification_unavailable", 0),
                    "coverage limitations": citation_summary.get("coverage_limitations", 0),
                    "evidence tiers": citation_summary.get("evidence_tiers", {}),
                    "needs_human_review": citation_summary.get("unresolved_items", 0),
                    "audit artifact": citation_summary.get("audit_artifact", ""),
                },
            },
            "Agent semantic closure": {
                "open queue items": len(agent_queue),
                "queue": agent_queue,
                "final report closure gate": final_report_gate,
                "allowed final statuses": [
                    "script_checked",
                    "agent_reviewed",
                    "unavailable_with_reason",
                    "out_of_scope",
                    "human_decision",
                ],
            },
            "Suggested author actions": [],
            "Remaining human decisions": [],
            "Suggested next steps": [
                {
                    "action": "Review ai_style_audit.yaml or pdf_ai_style_audit.yaml candidates before reporting AI-prose suggestions.",
                    "owner": "agent",
                    "verification": "Each confirmed suggestion must map to an AISTYLE finding.",
                }
            ],
        },
        "artifacts": {
            "submission_review_audit": "submission_review_audit.yaml",
            "ai_style_audit": _rel(ai_artifact, out_dir),
            "observed_fact_ledger": gcs_fact_summary.get("observed_fact_ledger", "observed_fact_ledger.yaml"),
            "fact_chain_candidates": gcs_fact_summary.get("fact_chain_candidates", "fact_chain_candidates.yaml"),
            "paper_fact_registry": gcs_fact_summary.get("paper_fact_registry", "paper_fact_registry.yaml"),
            "pdf_submission_semantic_preflight": pdf_semantic_summary.get(
                "audit_artifact", "pdf_submission_semantic_preflight.json"
            ),
            "pdf_ai_style_audit": _rel(pdf_ai_artifact, out_dir) if pdf_ai_artifact else "",
            "review_contract_audit": contract_summary.get("audit_artifact", ""),
        },
    }
    report_path = out_dir / "submission_review_audit.yaml"
    report_path.write_text(yaml.safe_dump(audit, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return audit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo_root", type=Path)
    parser.add_argument("--main-tex", dest="main_tex")
    parser.add_argument("--output-dir", type=Path, default=Path(".texagent_submission_review"))
    parser.add_argument("--venue-year", default="generic")
    parser.add_argument("--full-ai-prose", action="store_true")
    parser.add_argument("--review-contract", type=Path)
    args = parser.parse_args()

    audit = run_audit(
        args.repo_root,
        main_tex=args.main_tex,
        output_dir=args.output_dir,
        venue_year=args.venue_year,
        full_ai_prose=args.full_ai_prose,
        review_contract=args.review_contract,
    )
    print(yaml.safe_dump(audit, sort_keys=False, allow_unicode=True), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
