#!/usr/bin/env python3
"""Plan bounded citation repairs from an audit ledger."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Mapping


SAFE_IDENTITY_STATUSES = {"verified_exact", "verified_minor_metadata_mismatch"}
SAFE_SUPPORT_STATUSES = {"supports", "partially_supports"}


def plan_repairs(ledger: Mapping[str, Any]) -> Dict[str, Any]:
    allowed = []
    unresolved = []
    for item in ledger.get("checked_citations", []):
        identity = item.get("bib_identity_status")
        support = item.get("claim_support_status")
        issue_types = item.get("issue_types", [])
        if identity in SAFE_IDENTITY_STATUSES and support in SAFE_SUPPORT_STATUSES and issue_types:
            allowed.append(
                {
                    "cid": item.get("cid"),
                    "citation_keys": item.get("citation_keys", []),
                    "issue_types": issue_types,
                    "allowed_operation": "minimal_metadata_or_local_key_repair",
                }
            )
        elif issue_types:
            unresolved.append(
                {
                    "cid": item.get("cid"),
                    "citation_keys": item.get("citation_keys", []),
                    "issue_types": issue_types,
                    "reason": "insufficient_verified_evidence",
                }
            )
    return {"allowed_repair_targets": allowed, "unresolved_items": unresolved}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = plan_repairs(json.loads(args.ledger.read_text(encoding="utf-8")))
    payload = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
