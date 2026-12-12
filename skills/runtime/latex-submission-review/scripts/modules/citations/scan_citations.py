#!/usr/bin/env python3
"""Scan a LaTeX repository for citation contexts and BibTeX entries."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


CITE_RE = re.compile(
    r"\\(?P<command>cite|citet|citep|citealp|parencite|textcite|autocite)"
    r"\s*(?:\[[^\]]*\]\s*){0,2}\{(?P<keys>[^{}]+)\}"
)
INPUT_RE = re.compile(r"\\(?:input|include)\s*\{(?P<path>[^{}]+)\}")
BIB_RE = re.compile(r"\\(?:bibliography|addbibresource)\s*\{(?P<paths>[^{}]+)\}")
ENTRY_START_RE = re.compile(r"@(?P<type>[A-Za-z]+)\s*\{\s*(?P<key>[^,\s]+)\s*,")
FIELD_RE = re.compile(r"(?P<name>[A-Za-z][A-Za-z0-9_-]*)\s*=\s*(?P<value>.+)")


def _rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _resolve_tex_path(root: Path, current: Path, raw: str) -> Path:
    candidate = (current.parent / raw).resolve()
    if candidate.suffix != ".tex":
        candidate = candidate.with_suffix(".tex")
    if candidate.exists():
        return candidate
    root_candidate = (root / raw).resolve()
    if root_candidate.suffix != ".tex":
        root_candidate = root_candidate.with_suffix(".tex")
    return root_candidate


def _discover_tex_files(root: Path, main_tex: Path) -> List[Path]:
    seen: Set[Path] = set()
    ordered: List[Path] = []

    def visit(path: Path) -> None:
        resolved = path.resolve()
        if resolved in seen or not resolved.exists():
            return
        seen.add(resolved)
        ordered.append(resolved)
        text = resolved.read_text(encoding="utf-8", errors="replace")
        for match in INPUT_RE.finditer(text):
            visit(_resolve_tex_path(root, resolved, match.group("path").strip()))

    visit(main_tex)
    return ordered


def _discover_bib_files(root: Path, tex_files: Iterable[Path]) -> List[Path]:
    found: List[Path] = []
    seen: Set[Path] = set()
    for tex_file in tex_files:
        text = tex_file.read_text(encoding="utf-8", errors="replace")
        for match in BIB_RE.finditer(text):
            for raw in match.group("paths").split(","):
                name = raw.strip()
                if not name:
                    continue
                candidate = (tex_file.parent / name).resolve()
                if candidate.suffix != ".bib":
                    candidate = candidate.with_suffix(".bib")
                if not candidate.exists():
                    root_candidate = (root / name).resolve()
                    if root_candidate.suffix != ".bib":
                        root_candidate = root_candidate.with_suffix(".bib")
                    candidate = root_candidate
                if candidate.exists() and candidate not in seen:
                    seen.add(candidate)
                    found.append(candidate)
    return found


def _line_context(lines: List[str], idx: int) -> str:
    start = max(0, idx - 1)
    end = min(len(lines), idx + 2)
    return " ".join(line.strip() for line in lines[start:end] if line.strip())


def _scan_citations(root: Path, tex_files: Iterable[Path]) -> List[Dict[str, Any]]:
    contexts: List[Dict[str, Any]] = []
    for tex_file in tex_files:
        lines = tex_file.read_text(encoding="utf-8", errors="replace").splitlines()
        for idx, line in enumerate(lines):
            for match in CITE_RE.finditer(line):
                keys = [key.strip() for key in match.group("keys").split(",") if key.strip()]
                contexts.append(
                    {
                        "cid": f"CIT-{len(contexts) + 1:04d}",
                        "file": _rel(tex_file, root),
                        "line": idx + 1,
                        "command": match.group("command"),
                        "raw": match.group(0),
                        "keys": keys,
                        "local_context": _line_context(lines, idx),
                    }
                )
    return contexts


def _find_entry_end(text: str, start: int) -> int:
    brace_depth = 0
    in_entry = False
    for pos in range(start, len(text)):
        char = text[pos]
        if char == "{":
            brace_depth += 1
            in_entry = True
        elif char == "}":
            brace_depth -= 1
            if in_entry and brace_depth == 0:
                return pos + 1
    return len(text)


def _split_fields(body: str) -> List[str]:
    fields: List[str] = []
    current: List[str] = []
    brace_depth = 0
    quote_open = False
    for char in body:
        if char == '"' and brace_depth == 0:
            quote_open = not quote_open
        elif char == "{" and not quote_open:
            brace_depth += 1
        elif char == "}" and not quote_open and brace_depth > 0:
            brace_depth -= 1
        if char == "," and brace_depth == 0 and not quote_open:
            piece = "".join(current).strip()
            if piece:
                fields.append(piece)
            current = []
        else:
            current.append(char)
    piece = "".join(current).strip()
    if piece:
        fields.append(piece)
    return fields


def _clean_value(value: str) -> str:
    value = value.strip().rstrip(",").strip()
    if (value.startswith("{") and value.endswith("}")) or (
        value.startswith('"') and value.endswith('"')
    ):
        value = value[1:-1]
    return value.strip()


def parse_bib_file(path: Path, root: Optional[Path] = None) -> Tuple[List[Dict[str, Any]], List[str]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    entries: List[Dict[str, Any]] = []
    errors: List[str] = []
    root = root or path.parent
    for match in ENTRY_START_RE.finditer(text):
        start = match.start()
        end = _find_entry_end(text, start)
        raw_entry = text[start:end]
        header_end = raw_entry.find(",")
        body = raw_entry[header_end + 1 : -1] if header_end >= 0 and raw_entry.endswith("}") else ""
        fields: Dict[str, str] = {}
        for field_text in _split_fields(body):
            field_match = FIELD_RE.match(field_text.strip())
            if not field_match:
                if field_text.strip():
                    errors.append(f"{path.name}:{match.group('key')}: cannot parse field {field_text!r}")
                continue
            fields[field_match.group("name").lower()] = _clean_value(field_match.group("value"))
        entries.append(
            {
                "entry_type": match.group("type").lower(),
                "key": match.group("key").strip(),
                "file": _rel(path, root),
                "fields": fields,
                "raw": raw_entry,
            }
        )
    return entries, errors


def _parse_bibliography(root: Path, bib_files: Iterable[Path]) -> Tuple[Dict[str, List[Dict[str, Any]]], List[str]]:
    entries: Dict[str, List[Dict[str, Any]]] = {}
    errors: List[str] = []
    for bib_file in bib_files:
        file_entries, file_errors = parse_bib_file(bib_file, root)
        errors.extend(file_errors)
        for entry in file_entries:
            entries.setdefault(entry["key"], []).append(entry)
    return entries, errors


def _guess_main_tex(root: Path) -> Path:
    candidates = sorted(root.glob("*.tex"))
    for candidate in candidates:
        text = candidate.read_text(encoding="utf-8", errors="replace")
        if "\\begin{document}" in text:
            return candidate
    if not candidates:
        raise FileNotFoundError(f"No .tex files found in {root}")
    return candidates[0]


def scan_repository(repo_root: str | Path, main_tex: Optional[str] = None) -> Dict[str, Any]:
    root = Path(repo_root).resolve()
    main_path = (root / main_tex).resolve() if main_tex else _guess_main_tex(root)
    tex_files = _discover_tex_files(root, main_path)
    bib_files = _discover_bib_files(root, tex_files)
    citation_contexts = _scan_citations(root, tex_files)
    bib_entries, parse_errors = _parse_bibliography(root, bib_files)
    cited_keys = {key for context in citation_contexts for key in context["keys"]}
    missing = sorted(key for key in cited_keys if key not in bib_entries)
    duplicates = sorted(key for key, entries in bib_entries.items() if len(entries) > 1)
    return {
        "repo_root": str(root),
        "main_tex": _rel(main_path, root),
        "tex_files": [_rel(path, root) for path in tex_files],
        "bib_files": [_rel(path, root) for path in bib_files],
        "citation_contexts": citation_contexts,
        "bib_entries": bib_entries,
        "diagnostics": {
            "missing_keys": missing,
            "duplicate_keys": duplicates,
            "parse_errors": parse_errors,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo_root", type=Path)
    parser.add_argument("--main-tex", dest="main_tex")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = scan_repository(args.repo_root, args.main_tex)
    payload = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
