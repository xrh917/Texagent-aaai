#!/usr/bin/env python3
"""Generate a public submission-review contract for pre-review audits."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Mapping, Optional

import yaml


HIDDEN_SOURCE_FIELDS = [
    "hidden_evaluation_contract",
    "injected_fault_specs",
    "reference_answer",
]


def _load_mapping(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    source = Path(path)
    payload = source.read_text(encoding="utf-8")
    if source.suffix.lower() == ".json":
        data = json.loads(payload)
    else:
        data = yaml.safe_load(payload) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{source} must contain a JSON/YAML object")
    return data


def _load_fact_rows(path: str | Path | None) -> list[dict[str, Any]]:
    if not path:
        return []
    source = Path(path)
    payload = source.read_text(encoding="utf-8")
    data = json.loads(payload) if source.suffix.lower() == ".json" else yaml.safe_load(payload)
    if isinstance(data, Mapping):
        rows = data.get("facts", [])
    else:
        rows = data
    if not isinstance(rows, list):
        raise ValueError(f"{source} must contain a facts list or an object with facts")
    return [_normalize_fact_row(row, "author_fact_registry") for row in rows if isinstance(row, Mapping)]


def _public_instruction(case: Mapping[str, Any]) -> str:
    prompt = case.get("prompt")
    if isinstance(prompt, Mapping):
        return str(prompt.get("public_instruction") or "")
    return str(prompt or case.get("public_instruction") or "")


def _target_template(case: Mapping[str, Any]) -> Mapping[str, Any]:
    template = (
        case.get("family_payload", {})
        .get("template_migration_contract", {})
        .get("target_template", {})
    )
    return template if isinstance(template, Mapping) else {}


def _venue_year(case: Mapping[str, Any], override: str | None = None) -> str:
    if override:
        return override
    direct = str(case.get("venue_year") or case.get("venue") or "").strip()
    if direct:
        return direct
    template = _target_template(case)
    pieces = [
        str(template.get("venue") or "").strip().lower(),
        str(template.get("year") or "").strip(),
        str(template.get("mode") or "").strip().lower(),
    ]
    pieces = [piece for piece in pieces if piece]
    if pieces:
        return "-".join(pieces)
    instruction = _public_instruction(case).lower()
    for venue in ["acl", "arr", "aaai", "iclr", "icml", "neurips", "nips", "kdd", "icse"]:
        if venue in instruction:
            years = re.findall(r"20\d{2}|\b\d{2}\b", instruction)
            year = years[0] if years else ""
            if len(year) == 2:
                year = f"20{year}"
            mode = "anonymous" if "anonymous" in instruction or "review" in instruction else ""
            return "-".join(piece for piece in [venue, year, mode] if piece)
    return "generic"


def _anonymity(case: Mapping[str, Any]) -> str:
    direct = str(case.get("anonymity") or case.get("anonymity_mode") or "").strip()
    if direct:
        return direct
    mode = str(_target_template(case).get("mode") or "").strip().lower()
    if mode:
        return mode
    instruction = _public_instruction(case).lower()
    if "double-blind" in instruction or "anonymous" in instruction or "review" in instruction:
        return "anonymous"
    return "unknown"


def _main_tex(case: Mapping[str, Any], override: str | None = None) -> str:
    if override:
        return override
    repo_snapshot = case.get("repo_snapshot", {})
    if isinstance(repo_snapshot, Mapping):
        value = str(repo_snapshot.get("main_tex") or "").strip()
        if value:
            return value
    return str(case.get("main_tex") or "").strip()


def _target_column_mode(case: Mapping[str, Any]) -> str:
    direct = str(case.get("target_column_mode") or "").strip().lower()
    if direct:
        return direct
    column_contract = case.get("family_payload", {}).get("column_mode_contract", {})
    if isinstance(column_contract, Mapping):
        mode = str(column_contract.get("target_mode") or "").strip().lower()
        if mode:
            return mode
    instruction = _public_instruction(case).lower()
    if "single-column" in instruction or "single column" in instruction:
        return "single-column"
    if "two-column" in instruction or "two column" in instruction:
        return "two-column"
    return ""


def _as_list(value: Any) -> list[Any]:
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return value
    return [value]


def _normalize_fact_row(row: Mapping[str, Any], source: str) -> dict[str, Any]:
    canonical = row.get("canonical_value") or row.get("expected_text") or row.get("new_text") or ""
    stale_values = row.get("known_stale_values")
    if not isinstance(stale_values, list):
        stale_values = _as_list(row.get("stale_text") or row.get("old_text"))
    carriers = row.get("carriers")
    if not isinstance(carriers, list):
        carriers = []
    if row.get("file"):
        carriers = carriers + [{"file": row.get("file")}]
    target_files = row.get("target_files")
    if not isinstance(target_files, list):
        target_files = [carrier.get("file") for carrier in carriers if isinstance(carrier, Mapping) and carrier.get("file")]
    return {
        "id": str(row.get("id") or row.get("fact_id") or row.get("kind") or "fact").strip(),
        "canonical_value": str(canonical),
        "known_stale_values": [str(item) for item in stale_values if item],
        "carriers": carriers,
        "target_files": [str(item) for item in target_files if item],
        "source": source,
    }


def _case_fact_rows(case: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    direct = case.get("contract_facts")
    if isinstance(direct, list):
        rows.extend(_normalize_fact_row(row, "public_case_contract_fact") for row in direct if isinstance(row, Mapping))
    sync_targets = (
        case.get("family_payload", {})
        .get("sync_contract", {})
        .get("data_sync_targets", [])
    )
    if isinstance(sync_targets, list):
        rows.extend(
            _normalize_fact_row(row, "public_case_sync_target")
            for row in sync_targets
            if isinstance(row, Mapping)
        )
    return rows


def _contract_fact_rows(facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fact in facts:
        rows.append(
            {
                "id": fact.get("id", "fact"),
                "target_files": fact.get("target_files", []),
                "expected_text": fact.get("canonical_value", ""),
                "stale_text": (fact.get("known_stale_values") or [""])[0],
                "source": fact.get("source", ""),
            }
        )
    return rows


def generate_review_contract(
    *,
    repo_root: str | Path | None = None,
    pdf_path: str | Path | None = None,
    case_json: str | Path | None = None,
    venue_year: str | None = None,
    main_tex: str | None = None,
    fact_registry: str | Path | None = None,
) -> dict[str, Any]:
    case = _load_mapping(case_json)
    facts = _load_fact_rows(fact_registry) + _case_fact_rows(case)
    public_instruction = _public_instruction(case)
    contract = {
        "schema_version": "submission_review_contract/v1",
        "target": {
            "venue_year": _venue_year(case, venue_year),
            "anonymity": _anonymity(case),
            "main_tex": _main_tex(case, main_tex),
            "citation_scope": "whole_paper",
        },
        "required_checks": {
            "citations": "whole_paper",
            "rendered_layout": True,
            "ai_prose_risk": True,
            "gcs_consistency": True,
            "venue_rules": True,
        },
        "target_layout": {
            "column_mode": _target_column_mode(case),
        },
        "fact_registry": facts,
        "contract_facts": _contract_fact_rows(facts),
        "hidden_source_policy": {
            "policy": "exclude_hidden_benchmark_answers",
            "forbidden_fields": HIDDEN_SOURCE_FIELDS,
        },
        "source": {
            "public_instruction": public_instruction,
            "public_case_id": str(case.get("case_id") or ""),
            "repo_root": str(repo_root or ""),
            "pdf_path": str(pdf_path or ""),
        },
    }
    return contract


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path)
    parser.add_argument("--pdf-path", type=Path)
    parser.add_argument("--case-json", type=Path)
    parser.add_argument("--venue-year")
    parser.add_argument("--main-tex")
    parser.add_argument("--fact-registry", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--json", action="store_true", help="write JSON instead of YAML")
    args = parser.parse_args()

    contract = generate_review_contract(
        repo_root=args.repo_root,
        pdf_path=args.pdf_path,
        case_json=args.case_json,
        venue_year=args.venue_year,
        main_tex=args.main_tex,
        fact_registry=args.fact_registry,
    )
    if args.json:
        payload = json.dumps(contract, indent=2, ensure_ascii=False) + "\n"
    else:
        payload = yaml.safe_dump(contract, sort_keys=False, allow_unicode=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
