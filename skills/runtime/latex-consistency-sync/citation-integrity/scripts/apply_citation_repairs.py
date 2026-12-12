#!/usr/bin/env python3
"""Safety gate for applying citation repairs.

The first version intentionally refuses free-form patches. Callers must provide
structured operations produced from an allowlist; unsupported operations are
reported rather than applied.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping


SUPPORTED_OPERATIONS = {"noop"}


def apply_repairs(repo_root: str | Path, repair_plan: Mapping[str, Any]) -> Dict[str, Any]:
    rejected: List[Dict[str, Any]] = []
    applied: List[Dict[str, Any]] = []
    for target in repair_plan.get("allowed_repair_targets", []):
        operation = target.get("operation") or "unsupported"
        if operation not in SUPPORTED_OPERATIONS:
            rejected.append(
                {
                    "cid": target.get("cid"),
                    "operation": operation,
                    "reason": "operation_not_supported_by_deterministic_applier",
                }
            )
            continue
        applied.append({"cid": target.get("cid"), "operation": operation})
    return {
        "repo_root": str(Path(repo_root).resolve()),
        "applied_repairs": applied,
        "rejected_repairs": rejected,
        "files_modified": [],
        "hunk_to_ledger_map": [],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo_root", type=Path)
    parser.add_argument("repair_plan", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = apply_repairs(args.repo_root, json.loads(args.repair_plan.read_text(encoding="utf-8")))
    payload = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
