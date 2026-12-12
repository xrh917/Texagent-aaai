#!/usr/bin/env python3
"""Insert or revise one LaTeX fragment inside a public two-anchor region."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path


BEGIN = "% cg-artifact-begin"
END = "% cg-artifact-end"


def _inside(root: Path, raw: str) -> Path:
    path = (root / raw).resolve()
    if path != root and root not in path.parents:
        raise SystemExit(f"path escapes root: {raw}")
    return path


def _atomic_write(path: Path, text: str) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--route", type=Path, required=True)
    parser.add_argument("--fragment", type=Path, required=True)
    args = parser.parse_args()

    root = args.root.resolve()
    route = json.loads(args.route.read_text(encoding="utf-8"))
    if route.get("blockers") or route.get("next_action") == "stop_unresolved":
        raise SystemExit("route_does_not_allow_edit")
    if route.get("execution_interface") != "bounded_anchor_pair":
        raise SystemExit("route_interface_requires_public_contract_plan")
    source = _inside(root, str(route.get("source") or ""))
    fragment = args.fragment.read_text(encoding="utf-8").strip()
    if not fragment:
        raise SystemExit("fragment_is_empty")
    if re.search(r"\\(?:documentclass|begin\{document\})", fragment):
        raise SystemExit("fragment_must_not_be_a_document")
    if re.search(r"\\includegraphics\b", fragment):
        raise SystemExit("visual_reconstruction_must_be_editable_latex")

    original = source.read_text(encoding="utf-8", errors="strict")
    if BEGIN not in original and END not in original:
        if hashlib.sha256(source.read_bytes()).hexdigest() != route.get("source_sha256"):
            raise SystemExit("source_changed_since_route")
    before = str(route.get("before_anchor") or "")
    after = str(route.get("after_anchor") or "")
    if original.count(before) != 1 or original.count(after) != 1:
        raise SystemExit("public_anchor_changed_since_route")
    before_end = original.index(before) + len(before)
    after_start = original.index(after, before_end)
    region = original[before_end:after_start]
    marked = f"{BEGIN}\n{fragment}\n{END}"
    if region.count(BEGIN) == 1 and region.count(END) == 1:
        marker_start = region.index(BEGIN)
        marker_end = region.index(END, marker_start) + len(END)
        replacement = region[:marker_start] + marked + region[marker_end:]
        mode = "replace_existing_artifact"
    elif BEGIN in region or END in region:
        raise SystemExit("artifact_markers_corrupt")
    elif region.strip():
        only_comments = all(
            not line.strip() or line.lstrip().startswith("%")
            for line in region.splitlines()
        )
        if not only_comments:
            raise SystemExit("bounded_region_not_empty")
        replacement = f"\n\n{marked}\n\n"
        mode = "insert_between_anchors"
    else:
        replacement = f"\n\n{marked}\n\n"
        mode = "insert_between_anchors"

    updated = original[:before_end] + replacement + original[after_start:]
    if updated.count(before) != 1 or updated.count(after) != 1:
        raise SystemExit("anchor_preservation_failed")
    _atomic_write(source, updated)
    inserted_start = updated.index(BEGIN)
    result = {
        "schema_version": "cg-bounded-apply/v1",
        "status": "applied",
        "mode": mode,
        "source": str(source),
        "before_sha256": hashlib.sha256(original.encode()).hexdigest(),
        "after_sha256": hashlib.sha256(updated.encode()).hexdigest(),
        "inserted_line_start": updated.count("\n", 0, inserted_start) + 1,
        "inserted_line_end": updated.count("\n", 0, inserted_start + len(marked)) + 1,
        "anchors_preserved": True,
        "next_action": "close_once",
        "close_command": (
            "python3 <scripts>/cg_close.py --root . --route /tmp/cg-route.json "
            "--fragment /tmp/cg-fragment.tex --output-dir /tmp/cg-close"
        ),
    }
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
