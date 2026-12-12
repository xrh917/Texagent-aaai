#!/usr/bin/env python3
"""Build once and close a bounded CG edit with optional visual comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def _inside(root: Path, raw: str) -> Path:
    path = (root / raw).resolve()
    if path != root and root not in path.parents:
        raise SystemExit(f"path escapes root: {raw}")
    return path


def _latexmk() -> str:
    found = shutil.which("latexmk")
    if found:
        return found
    raise SystemExit("latexmk_not_found")


def _load_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"source_hashes": []}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"source_hashes": []}
    return value if isinstance(value, dict) else {"source_hashes": []}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--route", type=Path, required=True)
    parser.add_argument("--fragment", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--state-file", type=Path)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--visual-threshold", type=float, default=0.90)
    args = parser.parse_args()

    root = args.root.resolve()
    output_dir = args.output_dir.resolve()
    route = json.loads(args.route.read_text(encoding="utf-8"))
    source = _inside(root, str(route.get("source") or ""))
    build_root = _inside(root, str(route.get("build_root") or ""))
    source_text = source.read_text(encoding="utf-8", errors="replace")
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    before = str(route.get("before_anchor") or "")
    after = str(route.get("after_anchor") or "")
    source_contract = {
        "before_anchor_count": source_text.count(before) if before else 0,
        "after_anchor_count": source_text.count(after) if after else 0,
        "artifact_markers": [source_text.count("% cg-artifact-begin"), source_text.count("% cg-artifact-end")],
        "includegraphics_in_artifact": False,
    }
    if before and after and source_contract["before_anchor_count"] == 1 and source_contract["after_anchor_count"] == 1:
        region = source_text[source_text.index(before) + len(before) : source_text.index(after)]
        source_contract["includegraphics_in_artifact"] = bool(re.search(r"\\includegraphics\b", region))
    source_contract_passed = (
        source_contract["before_anchor_count"] == 1
        and source_contract["after_anchor_count"] == 1
        and source_contract["artifact_markers"] == [1, 1]
        and not source_contract["includegraphics_in_artifact"]
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    state_file = args.state_file.resolve() if args.state_file else (output_dir / "state.json")
    state = _load_state(state_file)
    hashes = [str(value) for value in state.get("source_hashes") or []]
    if source_hash in hashes and isinstance(state.get("last_result"), dict):
        cached = dict(state["last_result"])
        cached["cache"] = {"hit": True, "do_not_repeat": True}
        print(json.dumps(cached, ensure_ascii=True, sort_keys=True))
        return 0 if cached.get("closure_allowed") else 3
    if len(hashes) >= 2:
        result = {
            "schema_version": "cg-close/v1",
            "status": "stop_unresolved",
            "closure_allowed": False,
            "repair_allowed": False,
            "blockers": ["revision_budget_exhausted"],
            "next_action": "stop_with_best_compiling_edit",
        }
        print(json.dumps(result, sort_keys=True))
        return 3

    build_dir = output_dir / f"build-{source_hash[:10]}"
    build_dir.mkdir(parents=True, exist_ok=True)
    latexmk = _latexmk()
    command = [
        latexmk,
        "-pdf",
        "-g",
        "-interaction=nonstopmode",
        "-halt-on-error",
        "-file-line-error",
        f"-outdir={build_dir}",
        build_root.name,
    ]
    if bool(route.get("direct_bbl_input")):
        command.insert(2, "-bibtex-")
    try:
        build_env = dict(os.environ)
        build_env["PATH"] = os.pathsep.join([str(Path(latexmk).parent), build_env.get("PATH", "")])
        completed = subprocess.run(
            command,
            cwd=build_root.parent,
            env=build_env,
            capture_output=True,
            text=True,
            timeout=args.timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        completed = None
        compile_result = {"passed": False, "reason": "timeout", "log_excerpt": str(exc)[-2000:]}
    else:
        pdf = build_dir / f"{build_root.stem}.pdf"
        compile_result = {
            "passed": completed.returncode == 0 and pdf.is_file(),
            "returncode": completed.returncode,
            "pdf": str(pdf) if pdf.is_file() else "",
            "command": command,
            "log_excerpt": ((completed.stdout or "") + "\n" + (completed.stderr or ""))[-3000:],
        }

    visual: dict[str, Any] = {}
    visual_passed = True
    if compile_result.get("passed") and route.get("route") == "visual_reconstruction":
        asset = _inside(root, str(route.get("asset") or ""))
        visual_python = os.environ.get("CG_PDF_RENDER_PYTHON") or sys.executable
        visual_output = output_dir / f"visual-{source_hash[:10]}.json"
        visual_command = [
            visual_python,
            str(Path(__file__).resolve().parent / "cg_visual_compare.py"),
            "--pdf",
            str(compile_result["pdf"]),
            "--reference",
            str(asset),
            "--fragment",
            str(args.fragment),
            "--output-dir",
            str(output_dir / f"visual-{source_hash[:10]}"),
            "--output",
            str(visual_output),
        ]
        visual_run = subprocess.run(visual_command, capture_output=True, text=True, timeout=180, check=False)
        if visual_run.returncode == 0 and visual_output.is_file():
            visual = json.loads(visual_output.read_text(encoding="utf-8"))
            score = float((visual.get("metrics") or {}).get("foreground_pixel_similarity") or 0.0)
            visual_passed = score >= args.visual_threshold
        else:
            visual = {"status": "fail", "error": (visual_run.stderr or visual_run.stdout)[-2000:]}
            visual_passed = False

    closure_allowed = bool(compile_result.get("passed") and source_contract_passed and visual_passed)
    repair_allowed = not closure_allowed and bool(compile_result.get("passed")) and len(hashes) < 1
    blockers: list[str] = []
    if not source_contract_passed:
        blockers.append("source_contract_failed")
    if not compile_result.get("passed"):
        blockers.append("build_failed")
    if compile_result.get("passed") and not visual_passed:
        blockers.append("visual_fidelity_below_threshold")
    result = {
        "schema_version": "cg-close/v1",
        "status": "pass" if closure_allowed else "repair_once" if repair_allowed else "stop_unresolved",
        "closure_allowed": closure_allowed,
        "repair_allowed": repair_allowed,
        "source_contract": source_contract,
        "compile": compile_result,
        "visual": visual,
        "blockers": blockers,
        "next_action": (
            ("inspect_rendered_crop" if visual.get("candidate_crop") else "close_immediately")
            if closure_allowed
            else "inspect_reference_and_candidate_then_replace_fragment_once"
            if repair_allowed
            else "stop_with_best_compiling_edit"
        ),
    }
    hashes.append(source_hash)
    state = {"source_hashes": hashes, "last_result": result}
    state_file.write_text(json.dumps(state, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    receipt = output_dir / f"receipt-{source_hash[:10]}.json"
    receipt.write_text(json.dumps(result, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    compact_visual = {
        "score": (visual.get("metrics") or {}).get("foreground_pixel_similarity"),
        "candidate_crop": visual.get("candidate_crop"),
        "reference_line_groups": visual.get("reference_line_groups"),
        "candidate_line_groups": visual.get("candidate_line_groups"),
    }
    compact = {
        "schema_version": result["schema_version"],
        "status": result["status"],
        "closure_allowed": closure_allowed,
        "repair_allowed": repair_allowed,
        "compile_passed": compile_result.get("passed"),
        "pdf": compile_result.get("pdf"),
        "source_contract_passed": source_contract_passed,
        "visual": compact_visual,
        "blockers": blockers,
        "next_action": result["next_action"],
        "receipt": str(receipt),
    }
    print(json.dumps(compact, ensure_ascii=True, sort_keys=True))
    return 0 if closure_allowed else 2 if repair_allowed else 3


if __name__ == "__main__":
    raise SystemExit(main())
