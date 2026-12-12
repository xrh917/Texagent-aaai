#!/usr/bin/env python3
"""Replace one visual-formula placeholder and run checked PDF closure."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
DISPLAY_RE = re.compile(r"\\begin\{(equation\*?|align\*?|gather\*?)\}.*?\\end\{\1\}", re.S)


def _load(path: Path, name: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"invalid_{name}:{exc}") from exc
    if not isinstance(value, dict):
        raise SystemExit(f"invalid_{name}:expected_object")
    return value


def _atomic_write(path: Path, text: str) -> None:
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as handle:
        handle.write(text)
        temporary = Path(handle.name)
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--artifact", required=True, type=Path)
    args = parser.parse_args()

    root = args.root.resolve()
    plan = _load(args.plan, "plan")
    packet = plan.get("authoring_packet") or {}
    if packet.get("authoring_interface") != "visual_formula_replacement":
        print(json.dumps({"status": "blocked", "next_action": "stop_wrong_interface"}))
        return 1
    source = Path(str(plan.get("source") or "")).resolve()
    if root != source and root not in source.parents:
        raise SystemExit("source escapes --root")
    if hashlib.sha256(source.read_bytes()).hexdigest() != plan.get("source_sha256"):
        print(json.dumps({"status": "blocked", "next_action": "stop_source_hash_changed"}))
        return 1
    latex = args.artifact.read_text(encoding="utf-8").strip()
    displays = DISPLAY_RE.findall(latex)
    blockers: list[str] = []
    if len(displays) != 1 or not DISPLAY_RE.fullmatch(latex):
        blockers.append("exactly_one_display_environment_required")
    forbidden = [str(value) for value in (packet.get("task_contract") or {}).get("forbidden_tokens") or []]
    for token in forbidden:
        normalized = token.lstrip("\\")
        if token in latex or (normalized and normalized in latex):
            blockers.append(f"forbidden_token:{token}")
    if "=" not in latex and not re.search(r"\\(?:le|ge|in|approx|sim)\b", latex):
        blockers.append("formula_relation_missing")
    if blockers:
        print(json.dumps({"status": "blocked", "blockers": sorted(set(blockers)), "source_mutated": False}, ensure_ascii=True, indent=2))
        return 1

    slot = packet.get("visual_formula_slot") or {}
    placeholder = str(slot.get("placeholder") or "")
    text = source.read_text(encoding="utf-8")
    if not placeholder or text.count(placeholder) != 1:
        print(json.dumps({"status": "blocked", "next_action": "stop_formula_placeholder_changed", "source_mutated": False}))
        return 1
    asset = str(slot.get("asset") or "visual source")
    latex = re.sub(
        r"(\\begin\{(?:equation\*?|align\*?|gather\*?)\})",
        rf"\1\n% cg-evidence: {asset}; reconstruction",
        latex,
        count=1,
    )
    _atomic_write(source, text.replace(placeholder, latex, 1))

    source_rel = source.relative_to(root).as_posix()
    closure = plan.get("closure_contract") or {}
    command = [
        sys.executable,
        str(SCRIPT_DIR / "cg_validate_once.py"),
        "--root",
        str(root),
        "--source",
        source_rel,
        "--lane",
        "deep",
        "--visual-required",
        "--build-command",
        str(closure.get("build_command") or plan.get("build_command") or ""),
    ]
    process = subprocess.run(command, capture_output=True, text=True, check=False)
    try:
        checked = json.loads(process.stdout)
    except json.JSONDecodeError:
        checked = {"status": "invalid_closure_output", "stderr": process.stderr[-1200:]}
    receipt = {
        "schema_version": "cg-visual-formula-replacement/v1",
        "status": "pass" if checked.get("closure_allowed") else "blocked",
        "source_mutated": True,
        "visual_asset": asset,
        "closure": checked,
        "closure_allowed": bool(checked.get("closure_allowed")),
        "next_action": checked.get("next_action", "stop_unresolved"),
    }
    print(json.dumps(receipt, ensure_ascii=True, indent=2, sort_keys=True))
    return 0 if process.returncode == 0 and checked.get("closure_allowed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
