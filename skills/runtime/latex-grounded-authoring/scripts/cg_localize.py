#!/usr/bin/env python3
"""Atomically replace requested LaTeX paragraph blocks with checked localization."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
CJK_RE = __import__("re").compile(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]")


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


def _closure(plan: dict[str, Any], root: Path, source_rel: str) -> tuple[int, dict[str, Any]]:
    closure = plan.get("closure_contract") or {}
    lane = str(plan.get("lane") or "deep")
    command = [
        sys.executable,
        str(SCRIPT_DIR / "cg_validate_once.py"),
        "--root",
        str(root),
        "--source",
        source_rel,
        "--lane",
        lane,
        "--build-command",
        str(closure.get("build_command") or plan.get("build_command") or ""),
    ]
    if lane == "deep":
        command.append("--visual-required")
    process = subprocess.run(command, capture_output=True, text=True, check=False)
    try:
        result = json.loads(process.stdout)
    except json.JSONDecodeError:
        result = {"status": "invalid_closure_output", "stderr": process.stderr[-1200:]}
    return process.returncode, result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--translations", required=True, type=Path)
    args = parser.parse_args()

    root = args.root.resolve()
    plan = _load(args.plan, "plan")
    supplied = _load(args.translations, "translations")
    packet = plan.get("authoring_packet") or {}
    if packet.get("authoring_interface") != "localization_replacement":
        print(json.dumps({"status": "blocked", "next_action": "stop_wrong_interface"}))
        return 1
    source = Path(str(plan.get("source") or "")).resolve()
    if root != source and root not in source.parents:
        raise SystemExit("source escapes --root")
    if hashlib.sha256(source.read_bytes()).hexdigest() != plan.get("source_sha256"):
        print(json.dumps({"status": "blocked", "next_action": "stop_source_hash_changed"}))
        return 1

    expected = [value for value in packet.get("localization_blocks") or [] if isinstance(value, dict)]
    provided = supplied.get("blocks")
    if not isinstance(provided, list):
        print(json.dumps({"status": "blocked", "next_action": "stop_blocks_array_required"}))
        return 1
    by_heading = {
        str(value.get("source_heading") or "").strip().rstrip("."): str(value.get("latex") or "").strip()
        for value in provided
        if isinstance(value, dict)
    }
    blockers: list[str] = []
    replacements: list[tuple[str, str]] = []
    for block in expected:
        heading = str(block.get("heading") or "").strip().rstrip(".")
        translated = by_heading.get(heading, "")
        if not translated:
            blockers.append(f"missing_translation:{heading}")
            continue
        if not translated.startswith(r"\paragraph{"):
            blockers.append(f"paragraph_carrier_missing:{heading}")
        if not CJK_RE.search(translated):
            blockers.append(f"target_script_missing:{heading}")
        if r"\includegraphics" in translated:
            blockers.append(f"forbidden_includegraphics:{heading}")
        for literal in block.get("required_texttt_literals") or []:
            if rf"\texttt{{{literal}}}" not in translated:
                blockers.append(f"required_literal_missing:{heading}:{literal}")
        for macro in block.get("required_macros") or []:
            if str(macro) not in translated:
                blockers.append(f"required_macro_missing:{heading}:{macro}")
        replacements.append((str(block.get("source_latex") or ""), translated))
    if len(by_heading) != len(expected):
        blockers.append("translation_block_count_mismatch")
    if blockers:
        print(json.dumps({"status": "blocked", "blockers": sorted(set(blockers)), "source_mutated": False}, ensure_ascii=True, indent=2))
        return 1

    text = source.read_text(encoding="utf-8")
    for original, translated in replacements:
        if not original or text.count(original) != 1:
            print(json.dumps({"status": "blocked", "next_action": "stop_source_block_changed", "source_mutated": False}))
            return 1
        text = text.replace(original, translated, 1)

    setup = ((plan.get("localization_recipe") or {}).get("source_setup") or {})
    setup_lines = [str(value) for value in setup.get("lines") or []]
    if setup_lines:
        lines = text.splitlines(keepends=True)
        insert_after = max(0, min(int(setup.get("insert_after_line") or 1), len(lines)))
        insertion = "".join(value + "\n" for value in setup_lines if value not in text)
        lines.insert(insert_after, insertion)
        text = "".join(lines)
    _atomic_write(source, text)

    source_rel = source.relative_to(root).as_posix()
    returncode, closure = _closure(plan, root, source_rel)
    receipt = {
        "schema_version": "cg-localization-replacement/v1",
        "status": "pass" if closure.get("closure_allowed") else "blocked",
        "replaced_blocks": [str(value.get("heading")) for value in expected],
        "source_mutated": True,
        "closure": closure,
        "closure_allowed": bool(closure.get("closure_allowed")),
        "next_action": closure.get("next_action", "stop_unresolved"),
    }
    print(json.dumps(receipt, ensure_ascii=True, indent=2, sort_keys=True))
    return 0 if returncode == 0 and closure.get("closure_allowed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
