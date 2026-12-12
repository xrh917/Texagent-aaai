#!/usr/bin/env python3
"""Route a public CG instruction and emit a bounded, evidence-only receipt."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
from pathlib import Path
from typing import Any


ASSET_RE = re.compile(r"(?:inspect|from|using|shown in)\s+`?([^`\s]+\.(?:png|jpe?g|webp|pdf))`?", re.I)
TARGET_RES = (
    re.compile(r"(?:latex\s+in|modify(?:\s+only)?|edit(?:\s+only)?)\s+`([^`]+\.tex)`", re.I),
    re.compile(r"(?:target(?:\s+file)?|file)\s*[:=]\s*`?([^`\s]+\.tex)`?", re.I),
)
BEFORE_RE = re.compile(r"(?m)^\s*Before:\s*(.+?)\s*$")
AFTER_RE = re.compile(r"(?m)^\s*After:\s*(.+?)\s*$")
SUBSECTION_RE = re.compile(r"subsection\s+`([^`]+)`", re.I)
RELEVANT_STYLE_RE = re.compile(
    r"\\(?:usepackage|newcommand|renewcommand|DeclareMathOperator|newenvironment)\b.*"
    r"(?:algorithm|algorithmic|algpseudocode|tikz|booktabs|array|amsmath|tensor|mathbf|bm|caption|table)",
    re.I,
)


def _inside(root: Path, raw: str) -> Path:
    path = (root / raw).resolve()
    if path != root and root not in path.parents:
        raise SystemExit(f"path escapes root: {raw}")
    return path


def _first(pattern: re.Pattern[str], text: str) -> str:
    match = pattern.search(text)
    return match.group(1).strip() if match else ""


def _target_from_task(task: str, fallback: str) -> str:
    for pattern in TARGET_RES:
        value = _first(pattern, task)
        if value:
            return value.rstrip(".,")
    return fallback


def _artifact_kind(task: str) -> str:
    lowered = task.lower()
    for kind, terms in (
        ("algorithm", ("algorithm", "pseudocode", "procedure")),
        ("table", ("table", "tabular")),
        ("diagram", ("diagram", "flowchart", "tikz", "graph")),
        ("equation", ("equation", "formula", "math expression")),
    ):
        if any(term in lowered for term in terms):
            return kind
    return "mixed" if "artifact" in lowered else "prose"


def _route(task: str, asset: str) -> str:
    lowered = task.lower()
    if any(term in lowered for term in ("translate", "localize", "localise", "翻译", "本地化")):
        return "localization"
    if asset and any(
        term in lowered
        for term in ("inspect", "reconstruct", "reproduce", "visible", "screenshot", "image", "截图", "重建")
    ):
        return "visual_reconstruction"
    return "grounded_generation"


def _find_build_root(root: Path, source: Path) -> Path:
    source_text = source.read_text(encoding="utf-8", errors="replace")
    if "\\documentclass" in source_text:
        return source
    relative = source.relative_to(root).with_suffix("").as_posix()
    candidates: list[Path] = []
    for candidate in sorted(root.glob("*.tex")):
        text = candidate.read_text(encoding="utf-8", errors="replace")
        if "\\documentclass" not in text:
            continue
        if re.search(rf"\\(?:input|include)\{{{re.escape(relative)}(?:\.tex)?\}}", text):
            return candidate
        candidates.append(candidate)
    if len(candidates) == 1:
        return candidates[0]
    raise SystemExit("build_root_not_unique")


def _style_evidence(text: str, before: str, after: str, kind: str) -> list[dict[str, Any]]:
    lines = text.splitlines()
    selected: dict[int, str] = {}
    for index, line in enumerate(lines, 1):
        if RELEVANT_STYLE_RE.search(line):
            selected[index] = line
    for anchor in (before, after):
        if not anchor:
            continue
        offset = text.find(anchor)
        if offset < 0:
            continue
        center = text.count("\n", 0, offset) + 1
        for line_no in range(max(1, center - 3), min(len(lines), center + 3) + 1):
            selected[line_no] = lines[line_no - 1]
    environment = "algorithm" if kind == "algorithm" else kind
    marker = f"\\begin{{{environment}}}"
    for index, line in enumerate(lines, 1):
        if marker in line:
            for line_no in range(index, min(len(lines), index + 7) + 1):
                selected[line_no] = lines[line_no - 1]
            break
    rows = [{"line": line_no, "text": selected[line_no]} for line_no in sorted(selected)]
    return rows[:28]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--task-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("/tmp/cg-route.json"))
    parser.add_argument("--evidence-output", type=Path, default=Path("/tmp/cg-style.txt"))
    parser.add_argument(
        "--contract-output",
        type=Path,
        default=Path("/tmp/cg-public-contract.json"),
    )
    args = parser.parse_args()

    root = args.root.resolve()
    source = _inside(root, args.source)
    if not source.is_file():
        raise SystemExit(f"source_not_found:{args.source}")
    if not args.task_file.is_file():
        raise SystemExit("public_task_file_not_found")

    task = args.task_file.read_text(encoding="utf-8").strip()
    text = source.read_text(encoding="utf-8", errors="replace")
    target = _target_from_task(task, args.source)
    before = _first(BEFORE_RE, task)
    after = _first(AFTER_RE, task)
    asset = _first(ASSET_RE, task).rstrip(".,")
    subsection = _first(SUBSECTION_RE, task)
    kind = _artifact_kind(task)
    route = _route(task, asset)
    execution_interface = (
        "bounded_anchor_pair"
        if before and after
        else "localization_replacement"
        if route == "localization"
        else "planned_generation"
    )
    blockers: list[str] = []

    if Path(target).as_posix() != Path(args.source).as_posix():
        blockers.append("public_target_mismatch")
    before_count = text.count(before) if before else 0
    after_count = text.count(after) if after else 0
    before_at = text.find(before) if before_count == 1 else -1
    after_at = text.find(after, before_at + len(before)) if after_count == 1 and before_at >= 0 else -1
    if before and before_count != 1:
        blockers.append("before_anchor_not_unique")
    if after and after_count != 1:
        blockers.append("after_anchor_not_unique")
    if before and after and not (0 <= before_at < after_at):
        blockers.append("anchor_order_invalid")
    if route == "visual_reconstruction" and not (before and after):
        blockers.append("visual_route_requires_anchor_pair")

    asset_path = _inside(root, asset) if asset else None
    if asset and (asset_path is None or not asset_path.is_file()):
        blockers.append("public_visual_asset_missing")

    build_root = _find_build_root(root, source)
    build_text = build_root.read_text(encoding="utf-8", errors="replace")
    direct_bbl = bool(re.search(r"\\input\{[^{}]*\.bbl\}", build_text))
    style = _style_evidence(text, before, after, kind)
    evidence_lines = [
        f"route={route}",
        f"artifact_kind={kind}",
        f"target={args.source}",
        f"subsection={subsection}",
        "authority=public task plus local source style",
        "rules=copy visible content only; preserve visible order, line breaks, numbering, symbols, and omissions",
        "",
    ]
    evidence_lines.extend(f"L{row['line']}: {row['text']}" for row in style)
    args.evidence_output.write_text("\n".join(evidence_lines).rstrip() + "\n", encoding="utf-8")
    args.contract_output.write_text(
        json.dumps({"public_instruction": task}, ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )

    receipt = {
        "schema_version": "cg-public-route/v1",
        "route": route,
        "execution_interface": execution_interface,
        "artifact_kind": kind,
        "source": args.source,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "build_root": build_root.relative_to(root).as_posix(),
        "direct_bbl_input": direct_bbl,
        "asset": asset,
        "subsection": subsection,
        "before_anchor": before,
        "after_anchor": after,
        "before_anchor_count": before_count,
        "after_anchor_count": after_count,
        "bounded_region": [before_at + len(before), after_at] if before_at >= 0 and after_at >= 0 else None,
        "style_evidence": str(args.evidence_output),
        "public_contract": str(args.contract_output),
        "blockers": blockers,
        "next_action": (
            "stop_unresolved" if blockers else
            "author_one_fragment" if execution_interface == "bounded_anchor_pair" else
            "prepare_public_contract_plan"
        ),
    }
    if not blockers:
        scripts = Path(__file__).resolve().parent
        if execution_interface == "bounded_anchor_pair":
            route_path = args.output.resolve()
            fragment_path = route_path.parent / "fragment.tex"
            edit_args = [
                "--root", str(root), "--route", str(route_path),
                "--fragment", str(fragment_path),
            ]
            receipt["fragment_path"] = str(fragment_path)
            receipt["apply_command"] = shlex.join([
                "python3", str(scripts / "cg_apply_bounded.py"), *edit_args,
            ])
            receipt["close_command"] = shlex.join([
                "python3", str(scripts / "cg_close.py"), *edit_args,
                "--output-dir", str(route_path.parent / "close"),
            ])
        else:
            receipt["plan_command"] = (
                "CG_TASK_CONTRACT_PATH=" + shlex.quote(str(args.contract_output.resolve()))
                + " " + shlex.join([
                    "python3", str(scripts / "cg_plan.py"), "--root", str(root),
                    "--source", args.source, "--output",
                    str(args.output.resolve().parent / "plan.json"), "--evidence-output",
                    str(args.output.resolve().parent / "plan-evidence.txt"),
                ])
            )
    args.output.write_text(json.dumps(receipt, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    compact = {
        key: receipt[key]
        for key in (
            "schema_version",
            "route",
            "execution_interface",
            "artifact_kind",
            "source",
            "build_root",
            "direct_bbl_input",
            "asset",
            "subsection",
            "before_anchor_count",
            "after_anchor_count",
            "style_evidence",
            "public_contract",
            "blockers",
            "next_action",
        )
    }
    for command_key in ("fragment_path", "apply_command", "close_command", "plan_command"):
        if command_key in receipt:
            compact[command_key] = receipt[command_key]
    print(json.dumps(compact, ensure_ascii=True, sort_keys=True))
    return 2 if blockers else 0


if __name__ == "__main__":
    raise SystemExit(main())
