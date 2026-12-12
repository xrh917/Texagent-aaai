#!/usr/bin/env python3
"""Block newly invented high-risk formula relations without evidence markers."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path


FORMULA_RE = re.compile(
    r"\\begin\s*\{(?:equation\*?|align\*?|aligned|gather\*?)\}(.*?)\\end\s*\{(?:equation\*?|align\*?|aligned|gather\*?)\}",
    re.S,
)
HIGH_RISK_RE = re.compile(r"\\(?:min|max|argmin|argmax|sum|prod|mathbf|mathbb|leq|geq|Rightarrow)|:=|\\begin\s*\{cases\}")
MARKER_RE = re.compile(r"(?:cg-derived|cg-evidence|derived|audit abstraction|source[- ]grounded|reconstruction|proposed)", re.I)
EVIDENCE_RE = re.compile(r"(?:%\s*cg-evidence\s*:|\\(?:eq)?ref\s*\{|\\cite[a-zA-Z*]*\s*\{|source|manuscript|from the)", re.I)


def _diff(root: Path, source: Path) -> tuple[str, str]:
    relative = source.relative_to(root).as_posix()
    result = subprocess.run(
        ["git", "-C", str(root), "diff", "HEAD", "--no-ext-diff", "--unified=0", "--", relative],
        capture_output=True,
        text=True,
        check=False,
    )
    added = "\n".join(line[1:] for line in result.stdout.splitlines() if line.startswith("+") and not line.startswith("+++"))
    return result.stdout, added


def guard(args: argparse.Namespace) -> dict[str, object]:
    root = args.root.resolve()
    source = (root / args.source).resolve()
    if root != source and root not in source.parents:
        raise SystemExit("source escapes --root")
    if not source.is_file():
        raise SystemExit(f"source not found: {source}")
    diff, added = _diff(root, source)
    blockers: list[str] = []
    warnings: list[str] = []
    blocks: list[dict[str, object]] = []
    for index, match in enumerate(FORMULA_RE.finditer(added), 1):
        body = match.group(1)
        high_risk = bool(HIGH_RISK_RE.search(body))
        marker = bool(MARKER_RE.search(body))
        evidence = bool(EVIDENCE_RE.search(body))
        row = {"index": index, "high_risk": high_risk, "provenance_marker": marker, "evidence_pointer": evidence}
        blocks.append(row)
        if high_risk and not marker:
            blockers.append(f"formula_provenance_missing:block_{index}")
        elif high_risk and not evidence:
            blockers.append(f"formula_evidence_pointer_missing:block_{index}")
        elif not high_risk and not marker:
            warnings.append(f"formula_block_unmarked:block_{index}")
    return {
        "schema_version": "cg-formula-guard/v1",
        "source": str(source),
        "diff_present": bool(diff),
        "formula_blocks": blocks,
        "blockers": blockers,
        "warnings": warnings,
        "status": "fail" if blockers else "warn" if warnings else "pass",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    result = guard(args)
    print(json.dumps(result, ensure_ascii=True, indent=2, sort_keys=True))
    return 1 if result["status"] == "fail" else 0


if __name__ == "__main__":
    raise SystemExit(main())
