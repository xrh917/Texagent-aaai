#!/usr/bin/env python3
"""Validate a bounded LaTeX authoring edit and emit a stable JSON receipt."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


UNDEFINED_REF_RE = re.compile(r"(?:Reference|Hyper reference) `([^']+)' .*undefined")
UNDEFINED_CITE_RE = re.compile(r"Citation `([^']+)' .*undefined")
ADDED_REF_RE = re.compile(r"\\(?:ref|eqref|pageref|autoref|cref|Cref)\{([^}]+)\}")
ADDED_CITE_RE = re.compile(r"\\cite[a-zA-Z*]*\{([^}]+)\}")
ADDED_LABEL_RE = re.compile(r"\\label\s*\{([^}]+)\}")
OVERFULL_RE = re.compile(r"Overfull \\hbox \(([0-9.]+)pt too wide\)")
LINE_RANGE_RE = re.compile(r"lines?\s+(\d+)(?:--(\d+))?")
HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
WIDTH_FRACTION_RE = re.compile(
    r"[pmb]\{\s*([0-9]*\.?[0-9]+)\s*\\(?:line|column|text)width\s*\}"
)
FIXED_WIDTH_RE = re.compile(r"[pmb]\{\s*[0-9.]+\s*(?:cm|mm|in|pt)\s*\}")
GENERATED_SUFFIXES = {
    ".aux",
    ".bbl",
    ".bcf",
    ".blg",
    ".fdb_latexmk",
    ".fls",
    ".lof",
    ".log",
    ".lot",
    ".nav",
    ".out",
    ".pdf",
    ".run.xml",
    ".snm",
    ".synctex.gz",
    ".toc",
    ".xdv",
}
FATAL_MARKERS = (
    "LaTeX Error:",
    "Emergency stop",
    "Fatal error occurred",
    "Undefined control sequence",
    "Runaway argument",
)
ALLOWED_BUILD_EXECUTABLES = frozenset({"latexmk", "pdflatex", "xelatex", "lualatex"})
FORBIDDEN_BUILD_FLAGS = frozenset({"-shell-escape", "--shell-escape", "-enable-write18", "--enable-write18"})


@dataclass(frozen=True)
class DiffEvidence:
    text: str
    added_text: str
    removed_text: str
    added_lines: frozenset[int]
    scope: str


def sha256_file(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def parse_build_command(spec: str) -> list[str]:
    command = shlex.split(spec)
    if not command:
        raise ValueError("build command is empty")
    executable = Path(command[0]).name.lower()
    if executable not in ALLOWED_BUILD_EXECUTABLES:
        raise ValueError(f"build executable is not allowlisted: {command[0]}")
    if any(token.lower() in FORBIDDEN_BUILD_FLAGS for token in command[1:]):
        raise ValueError("shell escape is forbidden")
    if Path(command[0]).is_absolute():
        if not Path(command[0]).is_file() or not os.access(command[0], os.X_OK):
            raise ValueError(f"build executable is unavailable: {command[0]}")
    elif shutil.which(command[0]) is None:
        raise ValueError(f"build executable is unavailable: {command[0]}")
    return command


def resolve_inside(root: Path, value: str | None) -> Path | None:
    if not value:
        return None
    candidate = Path(value)
    path = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    if path != root and root not in path.parents:
        raise ValueError(f"path escapes root: {value}")
    return path


def resolve_artifact_path(root: Path, value: str | None) -> Path | None:
    """Resolve validation output inside the repo or the controller-owned ledger root."""
    if not value:
        return None
    candidate = Path(value)
    path = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    if path == root or root in path.parents:
        return path
    external_raw = str(os.environ.get("CG_VALIDATION_LEDGER_ROOT") or "").strip()
    if not external_raw:
        raise ValueError(f"artifact path escapes root without CG_VALIDATION_LEDGER_ROOT: {value}")
    external = Path(external_raw).expanduser().resolve()
    if path != external and external not in path.parents:
        raise ValueError(f"artifact path escapes controller ledger root: {value}")
    return path


def _generated_candidates(root: Path, source: Path) -> list[Path]:
    names = {source.stem + suffix for suffix in GENERATED_SUFFIXES}
    directories = {root, source.parent}
    return sorted({directory / name for directory in directories for name in names})


def snapshot_generated_files(root: Path, source: Path) -> dict[Path, bytes]:
    return {
        path: path.read_bytes()
        for path in _generated_candidates(root, source)
        if path.is_file()
    }


def normalize_generated_files_to_head(root: Path, source: Path) -> list[str]:
    """Discard manual build residue before validation without touching source files."""
    probe = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--verify", "HEAD"],
        capture_output=True,
        check=False,
    )
    if probe.returncode != 0:
        return []
    normalized: list[str] = []
    for path in _generated_candidates(root, source):
        relative = path.relative_to(root).as_posix()
        head = subprocess.run(
            ["git", "-C", str(root), "show", f"HEAD:{relative}"],
            capture_output=True,
            check=False,
        )
        if head.returncode == 0:
            if not path.is_file() or path.read_bytes() != head.stdout:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(head.stdout)
                normalized.append(relative)
        elif path.exists():
            if path.is_file() or path.is_symlink():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)
            normalized.append(relative)
    return sorted(set(normalized))


def restore_generated_files(root: Path, source: Path, snapshot: dict[Path, bytes]) -> list[str]:
    removed_or_restored: list[str] = []
    for path in _generated_candidates(root, source):
        if path in snapshot:
            if not path.is_file() or path.read_bytes() != snapshot[path]:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(snapshot[path])
                removed_or_restored.append(str(path.relative_to(root)))
        elif path.exists():
            if path.is_file() or path.is_symlink():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)
            removed_or_restored.append(str(path.relative_to(root)))
    return sorted(set(removed_or_restored))


def git_diff_evidence(root: Path, source: Path) -> DiffEvidence:
    try:
        relative = source.relative_to(root).as_posix()
    except ValueError:
        return DiffEvidence("", source.read_text(errors="ignore"), "", frozenset(), "full-file")

    result = subprocess.run(
        ["git", "-C", str(root), "diff", "HEAD", "--no-ext-diff", "--unified=0", "--", relative],
        capture_output=True,
        text=True,
        check=False,
    )
    diff = result.stdout if result.returncode == 0 else ""
    if not diff:
        tracked = subprocess.run(
            ["git", "-C", str(root), "ls-files", "--error-unmatch", "--", relative],
            capture_output=True,
            text=True,
            check=False,
        )
        if tracked.returncode == 0:
            return DiffEvidence("", "", "", frozenset(), "clean-tracked-file")
        return DiffEvidence("", source.read_text(errors="ignore"), "", frozenset(), "full-file")

    added_text: list[str] = []
    removed_text: list[str] = []
    added_lines: set[int] = set()
    new_line: int | None = None
    for line in diff.splitlines():
        match = HUNK_RE.match(line)
        if match:
            new_line = int(match.group(1))
            continue
        if new_line is None or line.startswith(("+++", "---")):
            continue
        if line.startswith("+"):
            added_text.append(line[1:])
            added_lines.add(new_line)
            new_line += 1
        elif line.startswith("-"):
            removed_text.append(line[1:])
        else:
            new_line += 1
    return DiffEvidence(
        diff,
        "\n".join(added_text),
        "\n".join(removed_text),
        frozenset(added_lines),
        "git-diff",
    )


def split_csv_keys(values: Iterable[str]) -> set[str]:
    keys: set[str] = set()
    for value in values:
        keys.update(part.strip() for part in value.split(",") if part.strip())
    return keys


def scan_log(path: Path | None) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {
            "path": str(path) if path else None,
            "present": False,
            "fatal_markers": [],
            "undefined_references": [],
            "undefined_citations": [],
            "overfull_boxes": [],
        }

    text = path.read_text(errors="ignore")
    lines = text.splitlines()
    overfull: list[dict[str, Any]] = []
    for index, line in enumerate(lines):
        match = OVERFULL_RE.search(line)
        if not match:
            continue
        context = " ".join(lines[index : min(index + 3, len(lines))])
        line_match = LINE_RANGE_RE.search(context)
        start = int(line_match.group(1)) if line_match else None
        end = int(line_match.group(2) or line_match.group(1)) if line_match else None
        overfull.append(
            {
                "width_pt": float(match.group(1)),
                "source_line_start": start,
                "source_line_end": end,
                "log_line": index + 1,
            }
        )

    return {
        "path": str(path),
        "present": True,
        "fatal_markers": sorted({marker for marker in FATAL_MARKERS if marker in text}),
        "undefined_references": sorted(set(UNDEFINED_REF_RE.findall(text))),
        "undefined_citations": sorted(set(UNDEFINED_CITE_RE.findall(text))),
        "overfull_boxes": overfull,
    }


def braced_arguments(text: str, start: int, limit: int = 2) -> list[str]:
    arguments: list[str] = []
    index = start
    while index < len(text) and len(arguments) < limit:
        if text[index].isspace():
            index += 1
            continue
        if text[index] == "[":
            end = text.find("]", index + 1)
            index = len(text) if end < 0 else end + 1
            continue
        if text[index] != "{":
            break
        depth = 1
        cursor = index + 1
        while cursor < len(text) and depth:
            if text[cursor] == "{" and (cursor == 0 or text[cursor - 1] != "\\"):
                depth += 1
            elif text[cursor] == "}" and (cursor == 0 or text[cursor - 1] != "\\"):
                depth -= 1
            cursor += 1
        if depth:
            break
        arguments.append(text[index + 1 : cursor - 1])
        index = cursor
    return arguments


def count_columns(spec: str) -> int:
    count = 0
    index = 0
    while index < len(spec):
        char = spec[index]
        if char in "lcrX":
            count += 1
            index += 1
            continue
        if char in "pmb@!><" and index + 1 < len(spec) and spec[index + 1] == "{":
            if char in "pmb":
                count += 1
            args = braced_arguments(spec, index + 1, limit=1)
            if args:
                index += len(args[0]) + 3
                continue
        index += 1
    return count


def _is_twocolumn(text: str) -> bool:
    match = re.search(r"\\documentclass(?:\[([^]]*)\])?\{([^}]+)\}", text)
    if not match:
        return bool(re.search(r"\\twocolumn\b", text))
    options = {part.strip() for part in (match.group(1) or "").split(",")}
    if "onecolumn" in options:
        return False
    return "twocolumn" in options or match.group(2) in {"aa", "aanda", "mnras", "IEEEtran", "ieeetran"}


def scan_layout(added_text: str, *, twocolumn: bool = False) -> dict[str, Any]:
    warnings: list[str] = []
    blockers: list[str] = []
    table_specs: list[dict[str, Any]] = []
    single_column_table = bool(re.search(r"\\begin\{table\}(?!\*)", added_text))

    for match in re.finditer(r"\\begin\{(tabularx?|array)\}", added_text):
        environment = match.group(1)
        args = braced_arguments(added_text, match.end(), limit=2)
        spec_index = 1 if environment == "tabularx" else 0
        if len(args) <= spec_index:
            continue
        spec = args[spec_index]
        fractions = [float(value) for value in WIDTH_FRACTION_RE.findall(spec)]
        fixed_widths = FIXED_WIDTH_RE.findall(spec)
        column_count = count_columns(spec)
        paragraph_columns = len(fractions) + len(fixed_widths)
        natural_columns = max(0, column_count - paragraph_columns)
        estimated_fraction = sum(fractions) + natural_columns * 0.18 + column_count * 0.04
        entry = {
            "source": spec.strip()[:500],
            "fractional_width_sum": round(sum(fractions), 4),
            "fixed_width_columns": len(fixed_widths),
            "estimated_columns": column_count,
            "estimated_fraction_with_natural_columns_and_padding": round(estimated_fraction, 4),
        }
        table_specs.append(entry)
        if single_column_table and sum(fractions) > 1.0:
            blockers.append("single_column_table_declared_width_exceeds_linewidth")
        elif single_column_table and sum(fractions) > 0.9:
            warnings.append("single_column_table_has_little_or_no_padding_budget")
        if single_column_table and fixed_widths:
            warnings.append("single_column_table_uses_fixed_width_columns")
        if single_column_table and column_count > 3:
            warnings.append("single_column_table_has_more_than_three_columns")
        if twocolumn and single_column_table and estimated_fraction > 1.0:
            blockers.append("single_column_table_estimated_width_exceeds_column")

    return {
        "single_column_table_added": single_column_table,
        "table_specs": table_specs,
        "blockers": sorted(set(blockers)),
        "warnings": sorted(set(warnings)),
        "manual_visual_required": bool(blockers or warnings),
    }


def overlaps_added_lines(item: dict[str, Any], added_lines: frozenset[int]) -> bool:
    start = item.get("source_line_start")
    end = item.get("source_line_end")
    if start is None or end is None:
        return False
    return any(line in added_lines for line in range(int(start), int(end) + 1))


def parse_pages(spec: str) -> list[int]:
    pages: set[int] = set()
    for chunk in spec.split(","):
        part = chunk.strip()
        if not part:
            continue
        if "-" in part:
            left, right = part.split("-", 1)
            start, end = int(left), int(right)
            pages.update(range(min(start, end), max(start, end) + 1))
        else:
            pages.add(int(part))
    if any(page < 1 for page in pages):
        raise ValueError("pages must be positive")
    return sorted(pages)


def render_pages(pdf: Path, pages: list[int], output_dir: Path) -> dict[str, Any]:
    if not pages:
        return {"requested_pages": [], "rendered_pages": [], "available": False}
    tool = shutil.which("pdftoppm")
    if tool is None:
        visual_python = str(os.environ.get("CG_PDF_RENDER_PYTHON") or "").strip()
        renderer = Path(__file__).resolve().parent / "cg_render_pdf.py"
        if not visual_python or not Path(visual_python).is_file() or not renderer.is_file():
            return {
                "requested_pages": pages,
                "rendered_pages": [],
                "available": False,
                "error": "pdf_renderer_not_found",
            }
        result = subprocess.run(
            [visual_python, str(renderer), str(pdf), str(output_dir), "--pages", *map(str, pages)],
            capture_output=True,
            text=True,
            check=False,
        )
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError:
            payload = {}
        rendered = payload.get("rendered_pages") if isinstance(payload, dict) else None
        if result.returncode != 0 or not isinstance(rendered, list):
            return {
                "requested_pages": pages,
                "rendered_pages": [],
                "available": False,
                "error": (result.stderr or result.stdout or "render_failed")[-2000:],
            }
        return {"requested_pages": pages, "rendered_pages": rendered, "available": True, "renderer": "pymupdf"}
    output_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[dict[str, Any]] = []
    for page in pages:
        prefix = output_dir / f"page-{page}"
        result = subprocess.run(
            [tool, "-png", "-singlefile", "-r", "144", "-f", str(page), "-l", str(page), str(pdf), str(prefix)],
            capture_output=True,
            text=True,
            check=False,
        )
        expected = output_dir / f"page-{page}.png"
        if result.returncode != 0 or not expected.is_file():
            return {
                "requested_pages": pages,
                "rendered_pages": rendered,
                "available": False,
                "error": (result.stderr or "render_failed")[-2000:],
            }
        rendered.append({"page": page, "path": str(expected), "sha256": sha256_file(expected)})
    return {"requested_pages": pages, "rendered_pages": rendered, "available": True}


def _aux_label_pages(aux: Path, labels: set[str]) -> dict[str, int]:
    if not aux.is_file() or not labels:
        return {}
    text = aux.read_text(encoding="utf-8", errors="replace")
    found: dict[str, int] = {}
    for label in sorted(labels):
        match = re.search(
            rf"\\newlabel\{{{re.escape(label)}\}}\{{\{{.*?\}}\{{(\d+)\}}",
            text,
        )
        if match:
            found[label] = int(match.group(1))
    return found


def _synctex_pages(root: Path, source: Path, pdf: Path, line: int) -> list[int]:
    executable = shutil.which("synctex")
    if not executable:
        return []
    probe = subprocess.run(
        [executable, "view", "-i", f"{line}:1:{source.resolve()}", "-o", str(pdf)],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    return sorted({int(page) for page in re.findall(r"^Page:(\d+)\s*$", probe.stdout, re.M)})


def _pdf_page_count(pdf: Path) -> int | None:
    pdfinfo = shutil.which("pdfinfo")
    if pdfinfo:
        result = subprocess.run([pdfinfo, str(pdf)], capture_output=True, text=True, check=False, timeout=30)
        match = re.search(r"^Pages:\s+(\d+)", result.stdout, re.M)
        if match:
            return int(match.group(1))
    visual_python = str(os.environ.get("CG_PDF_RENDER_PYTHON") or "").strip()
    if visual_python:
        result = subprocess.run(
            [visual_python, "-c", "import fitz,sys; d=fitz.open(sys.argv[1]); print(d.page_count); d.close()", str(pdf)],
            capture_output=True, text=True, check=False, timeout=30,
        )
        if result.returncode == 0 and result.stdout.strip().isdigit():
            return int(result.stdout.strip())
    return None


def infer_target_pages(
    *,
    root: Path,
    source: Path,
    pdf: Path | None,
    diff: DiffEvidence,
    requested_pages: list[int] | None = None,
) -> dict[str, Any]:
    labels = set(ADDED_LABEL_RE.findall(diff.added_text))
    label_pages = _aux_label_pages((pdf if pdf is not None else source).with_suffix(".aux"), labels)
    pages = sorted(set(label_pages.values()))
    source_page = None
    synctex_pages: list[int] = []
    if pdf is not None and pdf.is_file() and diff.added_lines:
        source_text = source.read_text(encoding="utf-8", errors="replace")
        begin_match = re.search(r"(?m)^\s*\\begin\{document\}", source_text)
        body_start = source_text.count("\n", 0, begin_match.start()) + 1 if begin_match else 1
        body_lines = sorted(line for line in diff.added_lines if line > body_start)
        probe_lines = body_lines or [min(diff.added_lines)]
        probe_lines = list(dict.fromkeys(line for value in probe_lines for line in (value, value + 1)))
        synctex_pages = sorted(set(
            page
            for line in probe_lines
            for page in _synctex_pages(root, source, pdf, line)
        ))
        source_page = synctex_pages[0] if synctex_pages else None
        pages = sorted(set(pages + synctex_pages))
    matched_pages = pages
    page_count = _pdf_page_count(pdf) if pdf is not None and pdf.is_file() else None
    pages = list(range(max(1, min(pages) - 1), min(page_count or max(pages), max(pages) + 1) + 1)) if pages else []
    pages = sorted(set(pages + (requested_pages or [])))
    if page_count is not None:
        pages = [page for page in pages if 1 <= page <= page_count]
    return {
        "pages": pages,
        "matched_pages": matched_pages,
        "requested_pages": requested_pages or [],
        "page_count": page_count,
        "labels": sorted(labels),
        "label_pages": label_pages,
        "synctex_page": source_page,
        "synctex_pages": synctex_pages,
        "source": (
            "aux_labels+synctex"
            if label_pages and source_page
            else "aux_labels"
            if label_pages
            else "synctex"
            if source_page
            else "unresolved"
        ),
    }


def inspect_pdf_layout(
    *,
    pdf: Path | None,
    pages: list[int],
    twocolumn: bool,
) -> dict[str, Any]:
    if pdf is None or not pdf.is_file() or not pages:
        return {"available": False, "status": "unavailable", "blockers": [], "overlaps": []}
    visual_python = str(os.environ.get("CG_PDF_RENDER_PYTHON") or "").strip()
    script = Path(__file__).resolve().parent / "cg_pdf_guard.py"
    if not visual_python or not Path(visual_python).is_file() or not script.is_file():
        return {"available": False, "status": "unavailable", "blockers": [], "overlaps": []}
    command = [visual_python, str(script), str(pdf), "--pages", *map(str, pages)]
    if twocolumn:
        command.append("--twocolumn")
    probe = subprocess.run(command, capture_output=True, text=True, check=False, timeout=60)
    try:
        payload = json.loads(probe.stdout)
    except json.JSONDecodeError:
        payload = {"status": "error", "blockers": [], "overlaps": []}
    payload["available"] = bool(payload.get("inspected_pages"))
    return payload


def generated_artifacts(root: Path) -> list[str]:
    result = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=all"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return []
    artifacts: list[str] = []
    for line in result.stdout.splitlines():
        path = line[3:].split(" -> ")[-1]
        if any(path.endswith(suffix) for suffix in GENERATED_SUFFIXES):
            artifacts.append(path)
        elif "/.texagent_cg_validation/" in f"/{path}" or path.startswith(".texagent_cg_validation/"):
            artifacts.append(path)
    return sorted(set(artifacts))


def run_validation(args: argparse.Namespace) -> dict[str, Any]:
    root = Path(args.root).resolve()
    if not root.is_dir():
        raise ValueError(f"root is not a directory: {root}")
    source = resolve_inside(root, args.source)
    if source is None or not source.is_file():
        raise ValueError(f"source not found: {args.source}")
    pdf = resolve_inside(root, args.pdf) if args.pdf else source.with_suffix(".pdf")
    log = resolve_inside(root, args.log) if args.log else source.with_suffix(".log")
    initial_log = resolve_inside(root, args.initial_log)
    receipt_path = resolve_artifact_path(root, args.receipt)
    render_dir = (
        resolve_artifact_path(root, args.render_dir)
        if args.render_dir
        else root / ".texagent_cg_validation"
    )

    before_source_hash = sha256_file(source)
    normalized_generated_artifacts = (
        normalize_generated_files_to_head(root, source)
        if args.cleanup_generated
        else []
    )
    generated_snapshot = snapshot_generated_files(root, source)
    render_dir_existed = render_dir.exists()
    build: dict[str, Any] = {"executed": False, "command": None, "returncode": None}
    if args.build_command:
        command = parse_build_command(args.build_command)
        executable = Path(command[0]).name.lower()
        if (args.strict_visual or args.auto_target_pages) and not any(token.startswith("-synctex") for token in command[1:]):
            command.insert(1, "-synctex=1")
        passes = 2 if args.strict_visual and executable != "latexmk" else 1
        started_ns = time.time_ns()
        stdout_parts: list[str] = []
        stderr_parts: list[str] = []
        returncode = 0
        completed_passes = 0
        for _ in range(passes):
            result = subprocess.run(
                command,
                cwd=root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                timeout=args.timeout,
            )
            completed_passes += 1
            stdout_parts.append(result.stdout)
            stderr_parts.append(result.stderr)
            returncode = result.returncode
            if returncode != 0:
                break
        build = {
            "executed": True,
            "command": command,
            "requested_passes": passes,
            "completed_passes": completed_passes,
            "started_ns": started_ns,
            "finished_ns": time.time_ns(),
            "returncode": returncode,
            "stdout_tail": "\n".join(stdout_parts)[-4000:],
            "stderr_tail": "\n".join(stderr_parts)[-4000:],
        }

    diff = git_diff_evidence(root, source)
    log_scan = scan_log(log)
    initial_scan = scan_log(initial_log)
    source_text = source.read_text(encoding="utf-8", errors="replace")
    twocolumn = _is_twocolumn(source_text)
    layout = scan_layout(diff.added_text, twocolumn=twocolumn)
    requested_pages = parse_pages(args.pages) if args.pages else []
    target_pages = infer_target_pages(root=root, source=source, pdf=pdf, diff=diff, requested_pages=requested_pages)
    pages = target_pages["pages"] if args.auto_target_pages or requested_pages else []
    render = (
        render_pages(pdf, pages, render_dir)
        if pdf is not None and pdf.is_file() and pages
        else {"requested_pages": pages, "rendered_pages": [], "available": False}
    )
    pdf_layout_guard = inspect_pdf_layout(pdf=pdf, pages=pages, twocolumn=twocolumn)

    blockers: list[str] = []
    warnings: list[str] = []
    if not diff.text:
        blockers.append("no_source_change")
    if build["executed"] and build["returncode"] != 0:
        blockers.append("build_failed")
    if not build["executed"]:
        if args.allow_no_build:
            warnings.append("fresh_build_unavailable")
        else:
            blockers.append("fresh_build_not_run")
    if sha256_file(source) != before_source_hash:
        blockers.append("source_changed_during_validation")
    if pdf is None or not pdf.is_file():
        if args.allow_no_build:
            warnings.append("pdf_missing_no_build_validation")
        else:
            blockers.append("pdf_missing")
        fresh_pdf = False
    else:
        fresh_pdf = pdf.stat().st_mtime_ns >= source.stat().st_mtime_ns
        if not fresh_pdf:
            if args.allow_no_build:
                warnings.append("stale_pdf_ignored_no_build_validation")
            else:
                blockers.append("pdf_older_than_source")

    if build["executed"] and not log_scan["present"]:
        warnings.append("latex_log_missing")

    initial_refs = set(initial_scan["undefined_references"])
    initial_cites = set(initial_scan["undefined_citations"])
    removed_refs = split_csv_keys(ADDED_REF_RE.findall(diff.removed_text))
    removed_cites = split_csv_keys(ADDED_CITE_RE.findall(diff.removed_text))
    added_refs = split_csv_keys(ADDED_REF_RE.findall(diff.added_text)) - removed_refs
    added_cites = split_csv_keys(ADDED_CITE_RE.findall(diff.added_text)) - removed_cites
    unresolved_added_refs = sorted(
        (set(log_scan["undefined_references"]) - initial_refs) & added_refs
    )
    unresolved_added_cites = sorted(
        (set(log_scan["undefined_citations"]) - initial_cites) & added_cites
    )
    if unresolved_added_refs:
        blockers.append("added_references_unresolved")
    if unresolved_added_cites:
        blockers.append("added_citations_unresolved")
    if log_scan["fatal_markers"]:
        blockers.append("fatal_latex_log_marker")

    severe_owned_overfull = [
        item
        for item in log_scan["overfull_boxes"]
        if item["width_pt"] >= args.overfull_threshold
        and overlaps_added_lines(item, diff.added_lines)
    ]
    if severe_owned_overfull:
        blockers.append("new_severe_overfull_in_changed_lines")
    elif any(item["width_pt"] >= args.overfull_threshold for item in log_scan["overfull_boxes"]):
        warnings.append("severe_overfull_present_outside_mapped_changed_lines")

    blockers.extend(layout["blockers"])
    warnings.extend(layout["warnings"])
    if args.visual_required:
        if not pages:
            blockers.append("visual_target_pages_unresolved")
        elif not render.get("available"):
            blockers.append("visual_render_unavailable")
        if args.strict_visual and not pdf_layout_guard.get("available"):
            blockers.append("pdf_layout_guard_unavailable")
    blockers.extend(pdf_layout_guard.get("blockers") or [])

    validated_pdf_hash = sha256_file(pdf)
    artifact_paths_before_cleanup = generated_artifacts(root)
    generated_artifacts_removed: list[str] = list(normalized_generated_artifacts)
    if args.cleanup_generated:
        generated_artifacts_removed = restore_generated_files(root, source, generated_snapshot)
        if render_dir != root and root in render_dir.parents and not render_dir_existed:
            shutil.rmtree(render_dir, ignore_errors=True)
            generated_artifacts_removed.append(str(render_dir.relative_to(root)))
    artifact_paths = generated_artifacts(root)
    if artifact_paths:
        warnings.append("generated_artifacts_must_be_removed_or_excluded")

    blockers = sorted(set(blockers))
    warnings = sorted(set(warnings))
    stable_state = {
        "source_hash": sha256_file(source),
        "diff_hash": stable_hash(diff.text),
        "blockers": blockers,
        "warnings": warnings,
        "unresolved_added_refs": unresolved_added_refs,
        "unresolved_added_cites": unresolved_added_cites,
        "severe_owned_overfull": severe_owned_overfull,
        "layout": layout,
        "target_pages": target_pages,
        "pdf_layout_guard": pdf_layout_guard,
        "log_semantics": {
            "fatal_markers": log_scan["fatal_markers"],
            "undefined_references": log_scan["undefined_references"],
            "undefined_citations": log_scan["undefined_citations"],
            "overfull_boxes": log_scan["overfull_boxes"],
        },
    }
    status = "fail" if blockers else "warn" if warnings else "pass"
    receipt: dict[str, Any] = {
        "schema_version": "latex-grounded-authoring-validation/v1",
        "status": status,
        "root": str(root),
        "source": str(source),
        "source_hash": stable_state["source_hash"],
        "pdf": str(pdf) if pdf else None,
        "pdf_hash": validated_pdf_hash,
        "fresh_compile": bool(build["executed"] and build["returncode"] == 0 and fresh_pdf),
        "build": build,
        "diff": {
            "scope": diff.scope,
            "sha256": stable_state["diff_hash"],
            "added_line_count": len(diff.added_lines),
            "changed": bool(diff.text),
        },
        "log": log_scan,
        "unresolved_added_references": unresolved_added_refs,
        "unresolved_added_citations": unresolved_added_cites,
        "severe_overfull_in_changed_lines": severe_owned_overfull,
        "layout": layout,
        "render": render,
        "target_pages": target_pages,
        "pdf_layout_guard": pdf_layout_guard,
        "generated_artifacts": artifact_paths,
        "generated_artifacts_detected_before_cleanup": artifact_paths_before_cleanup,
        "generated_artifacts_removed": sorted(set(generated_artifacts_removed)),
        "blockers": blockers,
        "warnings": warnings,
        "state_hash": stable_hash(stable_state),
    }
    if receipt_path is not None:
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="Repository or workspace root")
    parser.add_argument("--source", required=True, help="Build-entry TeX file, relative to root")
    parser.add_argument("--build-command", help="Existing project build command; parsed without a shell")
    parser.add_argument("--pdf", help="Expected PDF path; defaults to source with .pdf")
    parser.add_argument("--log", help="Expected LaTeX log path; defaults to source with .log")
    parser.add_argument("--initial-log", help="Optional pre-edit log for warning comparison")
    parser.add_argument("--receipt", help="Optional JSON receipt path under root or controller ledger root")
    parser.add_argument("--visual-required", action="store_true")
    parser.add_argument("--auto-target-pages", action="store_true")
    parser.add_argument("--strict-visual", action="store_true")
    parser.add_argument("--pages", default="", help="Comma-separated target pages or ranges")
    parser.add_argument("--render-dir", help="Render output directory under root")
    parser.add_argument("--allow-no-build", action="store_true")
    parser.add_argument("--overfull-threshold", type=float, default=10.0)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--cleanup-generated", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        receipt = run_validation(parse_args(argv))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"validate_cg_edit failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 1 if receipt["status"] == "fail" else 0


if __name__ == "__main__":
    raise SystemExit(main())
