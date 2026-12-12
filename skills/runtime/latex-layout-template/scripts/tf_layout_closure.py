#!/usr/bin/env python3
"""Skill-local final closure checks for TF LaTeX layout/template tasks."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence


LAST_STDOUT = ""

GENERATED_ARTIFACT_EXTENSIONS = {
    ".aux",
    ".bbl",
    ".bcf",
    ".blg",
    ".brf",
    ".fdb_latexmk",
    ".fls",
    ".log",
    ".out",
    ".pdf",
    ".run.xml",
    ".synctex.gz",
    ".toc",
    ".png",
    ".jpg",
    ".jpeg",
}
GENERATED_ARTIFACT_PREFIXES = (
    ".texagent",
    ".tf_judge_render",
    ".tf_visual",
    "tf_visual_preflight",
)
PROTECTED_CARRIER_TOKENS = (
    "\\includegraphics",
    "\\caption",
    "\\label",
    "\\cite",
    "\\citet",
    "\\citep",
    "\\bibliography",
    "\\bibliographystyle",
    "\\input",
    "\\include",
    "\\section",
    "\\subsection",
    "\\subsubsection",
    "\\paragraph",
    "\\begin{figure",
    "\\begin{table",
    "\\begin{equation",
    "\\begin{align",
    "\\begin{algorithm",
)
PLACEHOLDER_RE = re.compile(
    r"\\answerTODO\b|\\justificationTODO\b|\[(?:TODO|TBD|FIXME)\]|\b(?:TODO|TBD|FIXME|PLACEHOLDER)\b",
    flags=re.IGNORECASE,
)
SOURCE_ENDMATTER_RE = re.compile(
    r"\\maketitlesupplementary\b|\\setcounter\s*\{\s*page\s*\}\s*\{\s*1\s*\}|\\pagenumbering\s*\{\s*arabic\s*\}",
    flags=re.IGNORECASE,
)
SOURCE_COMPAT_SHIM_RE = re.compile(
    r"\\(?:providecommand|newcommand|renewcommand)\s*\{?\s*\\(?:maketitlesupplementary|cvpr|iccv|eccv)\b",
    flags=re.IGNORECASE,
)
SOURCE_MACRO_RESIDUE_RE = re.compile(
    r"\\(?:confName|confYear|cvprfinalcopy|iccvfinalcopy|eccvfinalcopy)\b|\\usepackage(?:\[[^\]]*\])?\{(?:cvpr|iccv|eccv)\}",
    flags=re.IGNORECASE,
)
INPUT_RE = re.compile(r"\\(?:input|include)\s*\{([^}]+)\}", flags=re.IGNORECASE)
NEURIPS_COLUMN_CONFLICT_RE = re.compile(
    r"\\documentclass\s*(?:\[[^\]]*\btwocolumn\b[^\]]*\])?\s*\{article\}|\\twocolumn\b",
    flags=re.IGNORECASE,
)


def _rel(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def _read_text(path: Optional[Path]) -> str:
    if path is None or not path.is_file():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def _strip_latex_comments(text: str) -> str:
    lines: list[str] = []
    for line in str(text or "").splitlines():
        escaped = False
        cut = len(line)
        for index, char in enumerate(line):
            if char == "\\":
                escaped = not escaped
                continue
            if char == "%" and not escaped:
                cut = index
                break
            escaped = False
        lines.append(line[:cut])
    return "\n".join(lines)


def _line_for_offset(text: str, offset: int) -> int:
    return str(text or "")[: max(0, offset)].count("\n") + 1


def _resolve_tex_include(root: Path, include_name: str) -> Optional[Path]:
    raw = str(include_name or "").strip()
    if not raw:
        return None
    candidate = (root / raw).resolve()
    candidates = [candidate]
    if candidate.suffix == "":
        candidates.append(candidate.with_suffix(".tex"))
    for path in candidates:
        try:
            path.relative_to(root.resolve())
        except ValueError:
            continue
        if path.is_file():
            return path
    return None


def collect_tex_sources(source_root: Path, main_tex: str | Path) -> list[tuple[Path, str]]:
    root = source_root.resolve()
    main = Path(main_tex)
    main_path = main if main.is_absolute() else root / main
    main_path = main_path.resolve()
    try:
        main_path.relative_to(root)
    except ValueError:
        return []
    if not main_path.is_file():
        return []

    sources: list[tuple[Path, str]] = []
    visited: set[Path] = set()

    def visit(path: Path) -> None:
        resolved = path.resolve()
        if resolved in visited:
            return
        visited.add(resolved)
        active = _strip_latex_comments(_read_text(resolved))
        sources.append((resolved, active))
        for match in INPUT_RE.finditer(active):
            child = _resolve_tex_include(root, match.group(1))
            if child is not None:
                visit(child)

    visit(main_path)
    return sources


def _diff_paths(diff_text: str) -> list[str]:
    paths: list[str] = []
    for line in str(diff_text or "").splitlines():
        path = None
        if line.startswith("diff --git "):
            parts = line.split()
            if len(parts) >= 4:
                path = parts[3]
        elif line.startswith("+++ b/"):
            path = line[6:]
        if not path:
            continue
        if path.startswith("b/"):
            path = path[2:]
        if path != "/dev/null":
            paths.append(path)
    return sorted(dict.fromkeys(paths))


def _is_generated_artifact_path(path: str) -> bool:
    normalized = str(path or "").strip()
    while normalized.startswith("./"):
        normalized = normalized[2:]
    lowered = normalized.lower()
    for prefix in GENERATED_ARTIFACT_PREFIXES:
        if prefix.startswith(".") and lowered.startswith(prefix):
            return True
        if lowered == prefix or lowered.startswith(prefix + "/"):
            return True
    if lowered.endswith(".synctex.gz") or lowered.endswith(".run.xml"):
        return True
    suffix = Path(lowered).suffix
    if suffix in GENERATED_ARTIFACT_EXTENSIONS:
        return True
    return False


def scan_diff_text(diff_text: str) -> dict[str, Any]:
    generated: list[dict[str, Any]] = []
    deleted: list[dict[str, Any]] = []
    placeholders: list[dict[str, Any]] = []

    for path in _diff_paths(diff_text):
        if _is_generated_artifact_path(path):
            generated.append(
                {
                    "path": path,
                    "reason": "generated visual/build artifact appears in final diff",
                }
            )

    current_file = ""
    old_line = 0
    new_line = 0
    for raw_line in str(diff_text or "").splitlines():
        if raw_line.startswith("diff --git "):
            parts = raw_line.split()
            current_file = parts[3][2:] if len(parts) >= 4 and parts[3].startswith("b/") else ""
            old_line = 0
            new_line = 0
            continue
        if raw_line.startswith("+++ b/"):
            current_file = raw_line[6:]
            continue
        if raw_line.startswith("@@"):
            match = re.search(r"-(\d+)(?:,\d+)?\s+\+(\d+)(?:,\d+)?", raw_line)
            if match:
                old_line = int(match.group(1))
                new_line = int(match.group(2))
            continue
        if raw_line.startswith("---") or raw_line.startswith("+++") or raw_line.startswith("index "):
            continue
        if raw_line.startswith("-"):
            content = raw_line[1:]
            for token in PROTECTED_CARRIER_TOKENS:
                if token in content:
                    deleted.append(
                        {
                            "file": current_file,
                            "line": old_line,
                            "token": token,
                            "evidence": content.strip()[:160],
                        }
                    )
                    break
            old_line += 1
            continue
        if raw_line.startswith("+"):
            content = raw_line[1:]
            match = PLACEHOLDER_RE.search(content)
            if match:
                placeholders.append(
                    {
                        "file": current_file,
                        "line": new_line,
                        "token": match.group(0),
                        "evidence": content.strip()[:160],
                    }
                )
            new_line += 1
            continue
        if raw_line and not raw_line.startswith("\\ No newline"):
            old_line += 1
            new_line += 1

    return {
        "generated_artifacts": generated,
        "protected_carrier_deletions": deleted,
        "added_placeholders": placeholders,
    }


def _source_finding(
    finding_id: str,
    path: Path,
    root: Path,
    active: str,
    match: re.Match[str],
    message: str,
    severity: str = "blocker",
) -> dict[str, Any]:
    return {
        "id": finding_id,
        "severity": severity,
        "source_file": _rel(path, root),
        "source_line": _line_for_offset(active, match.start()),
        "evidence": match.group(0)[:120],
        "message": message,
    }


def scan_source_hygiene(source_root: str | Path, main_tex: str | Path, target: str = "") -> list[dict[str, Any]]:
    root = Path(source_root)
    target_key = str(target or "").lower()
    findings: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for path, active in collect_tex_sources(root, main_tex):
        rel = _rel(path, root)
        checklist_like = "checklist" in rel.lower() or "neurips paper checklist" in active.lower()

        if checklist_like:
            for match in PLACEHOLDER_RE.finditer(active):
                key = ("checklist_placeholder_token", rel)
                if key in seen:
                    continue
                seen.add(key)
                findings.append(
                    _source_finding(
                        "checklist_placeholder_token",
                        path,
                        root,
                        active,
                        match,
                        "Checklist-like source still contains TODO or placeholder answer tokens.",
                    )
                )

        for regex, finding_id, message in (
            (
                SOURCE_COMPAT_SHIM_RE,
                "source_template_compatibility_shim",
                "Source-template macro is hidden behind a compatibility shim instead of being migrated.",
            ),
            (
                SOURCE_ENDMATTER_RE,
                "source_template_endmatter_residue",
                "Source-template supplement/endmatter control remains active after migration.",
            ),
            (
                SOURCE_MACRO_RESIDUE_RE,
                "source_template_macro_residue",
                "Source-template venue macro/package residue remains active after migration.",
            ),
        ):
            for match in regex.finditer(active):
                if finding_id == "source_template_endmatter_residue":
                    prefix = active[max(0, match.start() - 80) : match.start()]
                    if re.search(r"\\(?:providecommand|newcommand|renewcommand)\s*\{?\s*$", prefix, flags=re.IGNORECASE):
                        continue
                key = (finding_id, rel)
                if key in seen:
                    continue
                seen.add(key)
                findings.append(_source_finding(finding_id, path, root, active, match, message))

        if target_key in {"neurips", "nips"}:
            for match in NEURIPS_COLUMN_CONFLICT_RE.finditer(active):
                evidence = match.group(0)
                if "twocolumn" not in evidence.lower() and "\\twocolumn" not in active:
                    continue
                key = ("target_column_mode_conflict", rel)
                if key in seen:
                    continue
                seen.add(key)
                findings.append(
                    _source_finding(
                        "target_column_mode_conflict",
                        path,
                        root,
                        active,
                        match,
                        "Source article/twocolumn residue conflicts with the NeurIPS/NIPS target wrapper.",
                    )
                )

    return findings


def _run_json(cmd: Sequence[str], cwd: Path, timeout: int = 120) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            list(cmd),
            cwd=str(cwd),
            check=False,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
        )
        return {
            "available": True,
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }
    except FileNotFoundError:
        return {"available": False, "returncode": None, "stdout": "", "stderr": "tool not found"}
    except subprocess.TimeoutExpired:
        return {"available": True, "returncode": None, "stdout": "", "stderr": "timeout"}


def get_git_diff(workspace: Path) -> str:
    result = _run_json(["git", "diff", "--no-ext-diff", "--"], cwd=workspace, timeout=30)
    if not result["available"] or result["returncode"] != 0:
        return ""
    return str(result["stdout"] or "")


def run_compile(workspace: Path, main_tex: str | Path) -> dict[str, Any]:
    if shutil.which("latexmk") is None:
        return {
            "status": "unavailable",
            "available": False,
            "command": "latexmk",
            "returncode": None,
            "stdout_tail": "",
            "stderr_tail": "latexmk unavailable",
        }
    command = [
        "latexmk",
        "-pdf",
        "-interaction=nonstopmode",
        "-halt-on-error",
        str(main_tex),
    ]
    result = _run_json(command, cwd=workspace, timeout=180)
    return {
        "status": "pass" if result["returncode"] == 0 else "blocked",
        "available": result["available"],
        "command": " ".join(command),
        "returncode": result["returncode"],
        "stdout_tail": str(result["stdout"] or "")[-4000:],
        "stderr_tail": str(result["stderr"] or "")[-4000:],
    }


def discover_pdf_log(workspace: Path, main_tex: str | Path) -> dict[str, str]:
    main = Path(main_tex)
    stem = main.stem if main.suffix else str(main)
    main_dir = main.parent if str(main.parent) != "." else Path("")
    pdf = workspace / main_dir / f"{stem}.pdf"
    log = workspace / main_dir / f"{stem}.log"
    return {
        "pdf": str(pdf) if pdf.is_file() else "",
        "log": str(log) if log.is_file() else "",
    }


def _inspection_pages(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    images = {page["page"]: page["image_path"] for page in report.get("page_summaries", [])}
    if not images:
        return []

    reasons: dict[int, list[str]] = {page: [] for page in report.get("priority_pages", []) if page in images}
    for finding in report.get("findings", []):
        page = finding.get("page")
        description = finding.get("reason") or finding.get("description") or finding.get("defect_id")
        if page in reasons and description and description not in reasons[page]:
            reasons[page].append(description)
    reasons.setdefault(min(images), []).append("Check the title block and opening layout.")
    reasons.setdefault(max(images), []).append("Check the end of the document and trailing whitespace.")

    return [
        {"page": page, "image_path": images[page], "reasons": why}
        for page, why in reasons.items()
    ]


def run_visual_preflight(
    workspace: Path,
    main_tex: str | Path,
    evidence_dir: Path,
    pdf_path: str,
    log_path: str = "",
) -> dict[str, Any]:
    if not pdf_path:
        return {"status": "unavailable", "reason": "pdf_unavailable"}
    script_path = Path(__file__).resolve().parents[1] / "_common" / "scripts" / "tf_visual_preflight.py"
    if not script_path.is_file():
        return {"status": "unavailable", "reason": f"missing script: {script_path}"}

    out_dir = evidence_dir / "tf_visual_preflight"
    command = [
        sys.executable,
        str(script_path),
        "--pdf",
        str(pdf_path),
        "--out",
        str(out_dir),
        "--source-root",
        str(workspace),
        "--main-tex",
        str(main_tex),
    ]
    if log_path:
        command.extend(["--log", str(log_path)])
    result = _run_json(command, cwd=workspace, timeout=180)
    report_path = out_dir / "tf_visual_preflight_report.json"
    report: dict[str, Any] = {}
    if result["returncode"] == 0 and report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8", errors="replace"))
        except json.JSONDecodeError:
            report = {}
    pages_rendered = report.get("pages_rendered", 0)
    pages_analyzed = report.get("pages_analyzed", 0)
    complete = bool(report.get("gatekeeper_decision")) and 0 < pages_rendered == pages_analyzed
    return {
        "status": "completed" if complete else "blocked",
        "command": " ".join(command),
        "returncode": result["returncode"],
        "report_path": str(report_path) if report else "",
        "pages_rendered": pages_rendered,
        "pages_analyzed": pages_analyzed,
        "inspection_pages": _inspection_pages(report),
        "gatekeeper_decision": report.get("gatekeeper_decision", ""),
        "priority_pages": report.get("priority_pages", []),
        "priority_objects": report.get("priority_objects", []),
        "source_findings": report.get("source_findings", {}),
        "finding_count": len(report.get("findings", []) or []),
        "stdout_tail": str(result["stdout"] or "")[-2000:],
        "stderr_tail": str(result["stderr"] or "")[-2000:],
    }


def _blocker(blocker_id: str, message: str, repair_action: str, evidence: Optional[Any] = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": blocker_id,
        "severity": "blocker",
        "message": message,
        "repair_action": repair_action,
    }
    if evidence is not None:
        out["evidence"] = evidence
    return out


def _diff_blockers(diff_result: Mapping[str, Any]) -> list[dict[str, Any]]:
    blockers: list[dict[str, Any]] = []
    generated = list(diff_result.get("generated_artifacts") or [])
    deleted = list(diff_result.get("protected_carrier_deletions") or [])
    placeholders = list(diff_result.get("added_placeholders") or [])
    if generated:
        blockers.append(
            _blocker(
                "generated_artifacts_in_diff",
                "Generated visual/build artifacts appear in the final source diff.",
                "Remove generated artifacts from the deliverable diff; keep closure/preflight evidence under the external evidence directory.",
                generated[:20],
            )
        )
    if deleted:
        blockers.append(
            _blocker(
                "protected_carrier_deleted",
                "The diff deletes protected semantic/layout carriers such as figures, captions, labels, citations, bibliography, includes, or section carriers.",
                "Restore the deleted carrier or justify a task-scoped replacement before finalizing.",
                deleted[:20],
            )
        )
    if placeholders:
        blockers.append(
            _blocker(
                "placeholder_added_in_diff",
                "The diff adds TODO/TBD/FIXME/PLACEHOLDER tokens.",
                "Replace placeholders with concrete source content or report why the task cannot be completed.",
                placeholders[:20],
            )
        )
    return blockers


def _source_blockers(findings: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    blockers: list[dict[str, Any]] = []
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for finding in findings:
        grouped.setdefault(str(finding.get("id") or "source_hygiene"), []).append(finding)
    messages = {
        "checklist_placeholder_token": "Checklist-like source still contains TODO or placeholder answer tokens.",
        "source_template_compatibility_shim": "Source-template compatibility shims remain active.",
        "source_template_endmatter_residue": "Source-template endmatter controls remain active.",
        "source_template_macro_residue": "Source-template venue macro/package residue remains active.",
        "target_column_mode_conflict": "Source column-mode residue conflicts with the target template.",
    }
    actions = {
        "checklist_placeholder_token": "Complete or explicitly scope out checklist answers; do not leave TODO macros.",
        "source_template_compatibility_shim": "Migrate the source owner to the target template instead of defining compatibility shims.",
        "source_template_endmatter_residue": "Derive target endmatter order from target template evidence and remove source-specific controls.",
        "source_template_macro_residue": "Remove old venue macros/packages that are not supported by the target wrapper.",
        "target_column_mode_conflict": "Use the target template class/options and remove source twocolumn controls unless the target sample requires them.",
    }
    for finding_id, items in sorted(grouped.items()):
        blockers.append(
            _blocker(
                finding_id,
                messages.get(finding_id, "Source hygiene closure finding remains unresolved."),
                actions.get(finding_id, "Patch the source owner locally and re-run closure."),
                list(items)[:10],
            )
        )
    return blockers


def _preflight_blockers(preflight: Mapping[str, Any]) -> list[dict[str, Any]]:
    if preflight.get("status") == "skipped":
        return []
    if preflight.get("status") != "completed":
        return [
            _blocker(
                "visual_preflight_failed",
                "The skill-local visual preflight did not complete.",
                "Inspect the preflight command output, fix the local blocker, and re-run closure.",
                dict(preflight),
            )
        ]
    gatekeeper = str(preflight.get("gatekeeper_decision") or "")
    if gatekeeper and gatekeeper != "pass":
        return [
            _blocker(
                "visual_preflight_gate_not_pass",
                f"Visual preflight gatekeeper decision is {gatekeeper!r}, not 'pass'.",
                "Use priority pages/objects/source findings to make a local repair, then re-run closure.",
                {
                    "report_path": preflight.get("report_path", ""),
                    "priority_pages": preflight.get("priority_pages", []),
                    "priority_objects": preflight.get("priority_objects", []),
                    "source_findings": preflight.get("source_findings", {}),
                },
            )
        ]
    return []


def build_closure_report(
    workspace: str | Path,
    main_tex: str | Path,
    target: str = "",
    mode: str = "",
    *,
    skip_compile: bool = False,
    diff_text: Optional[str] = None,
    evidence_dir: Optional[str | Path] = None,
) -> dict[str, Any]:
    root = Path(workspace).resolve()
    if evidence_dir is None:
        evidence = Path(tempfile.mkdtemp(prefix="texagent-tf-layout-closure-")).resolve()
    else:
        evidence = Path(evidence_dir).resolve()
        evidence.mkdir(parents=True, exist_ok=True)

    if diff_text is None:
        diff_text = get_git_diff(root)
    diff_result = scan_diff_text(diff_text)
    source_findings = scan_source_hygiene(root, main_tex, target=target)

    compile_result: dict[str, Any]
    if skip_compile:
        compile_result = {
            "status": "skipped",
            "available": False,
            "command": "",
            "returncode": None,
            "reason": "skip_compile_requested",
        }
    else:
        compile_result = run_compile(root, main_tex)

    artifacts = discover_pdf_log(root, main_tex)
    blockers = []
    if compile_result["status"] in {"blocked", "unavailable"}:
        preflight = {"status": "skipped", "reason": "fresh_pdf_unavailable"}
        blockers.append(
            _blocker(
                "compile_failed",
                "LaTeX compilation did not complete during closure.",
                "Build the document successfully before assessing rendered layout.",
                compile_result,
            )
        )
    else:
        preflight = run_visual_preflight(
            root,
            main_tex,
            evidence,
            pdf_path=artifacts.get("pdf", ""),
            log_path=artifacts.get("log", ""),
        )
    blockers.extend(_preflight_blockers(preflight))
    blockers.extend(_diff_blockers(diff_result))
    blockers.extend(_source_blockers(source_findings))

    repair_actions = sorted(dict.fromkeys(str(item["repair_action"]) for item in blockers))
    status = "blocked" if blockers else "pass"
    return {
        "schema_version": "tf_layout_closure/v1",
        "pass": not blockers,
        "status": status,
        "blockers": blockers,
        "followup_risks": [],
        "repair_actions": repair_actions,
        "workspace": str(root),
        "main_tex": str(main_tex),
        "target": str(target or ""),
        "mode": str(mode or ""),
        "evidence_dir": str(evidence),
        "compile": compile_result,
        "artifacts": artifacts,
        "preflight": preflight,
        "diff_hygiene": diff_result,
        "content_integrity": {
            "protected_carrier_deletions": diff_result["protected_carrier_deletions"],
            "source_findings": source_findings,
        },
    }


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", default=".", help="LaTeX workspace/repository root.")
    parser.add_argument("--main", dest="main_tex", default="main.tex", help="Main TeX file relative to workspace.")
    parser.add_argument("--target", default="", help="Target venue/template key, e.g. neurips.")
    parser.add_argument("--mode", default="", help="Conversion mode, e.g. camera-ready.")
    parser.add_argument("--skip-compile", action="store_true", help="Skip latexmk compile; useful for dry closure checks/tests.")
    parser.add_argument("--diff-file", default="", help="Read unified diff from this file instead of git diff.")
    parser.add_argument("--evidence-dir", default="", help="External evidence directory. Defaults to /tmp/texagent-tf-layout-closure-*.")
    parser.add_argument("--json-out", default="", help="Also write the closure JSON to this path.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    global LAST_STDOUT
    args = _parse_args(argv)
    try:
        workspace = Path(args.workspace)
        diff_text = None
        if args.diff_file:
            diff_text = Path(args.diff_file).read_text(encoding="utf-8", errors="replace")
        report = build_closure_report(
            workspace=workspace,
            main_tex=args.main_tex,
            target=args.target,
            mode=args.mode,
            skip_compile=args.skip_compile,
            diff_text=diff_text,
            evidence_dir=args.evidence_dir or None,
        )
        payload = json.dumps(report, indent=2, sort_keys=True)
        LAST_STDOUT = payload
        print(payload)
        if args.json_out:
            out_path = Path(args.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(payload + "\n", encoding="utf-8")
        return 0
    except Exception as exc:
        error = {
            "schema_version": "tf_layout_closure/v1",
            "pass": False,
            "status": "unavailable",
            "blockers": [
                {
                    "id": "closure_script_error",
                    "severity": "blocker",
                    "message": str(exc),
                    "repair_action": "Fix the closure invocation or local script error, then re-run closure.",
                }
            ],
        }
        payload = json.dumps(error, indent=2, sort_keys=True)
        LAST_STDOUT = payload
        print(payload)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
