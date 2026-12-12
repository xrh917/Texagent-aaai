#!/usr/bin/env python3
"""Build a lightweight LaTeX repository index for navigation."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

SKIP_DIRS = {".git", "__pycache__", "build", "dist", "output", "outputs", "_minted"}
TEX_EXTS = {".tex", ".sty", ".cls"}
BUILD_CONFIG_BASENAMES = {
    "latexmkrc",
    ".latexmkrc",
    "Makefile",
    "makefile",
    "arara.yaml",
    "arara.yml",
    ".arara.yaml",
    ".arara.yml",
}
BUILD_CONFIG_EXTS = {".mk", ".toml"}
BUILD_HINT_PATTERNS = {
    "latexmk": re.compile(r"\blatexmk\b"),
    "tectonic": re.compile(r"\btectonic\b"),
    "arara": re.compile(r"\barara\b"),
    "pdflatex": re.compile(r"\bpdflatex\b"),
    "xelatex": re.compile(r"\bxelatex\b"),
    "lualatex": re.compile(r"\blualatex\b"),
    "bibtex": re.compile(r"\bbibtex\b"),
    "biber": re.compile(r"\bbiber\b"),
}
INCLUDE_GRAPH_EXTS = {".tex", ".sty", ".cls"}

PATTERNS = {
    "labels": re.compile(r"\\label\{([^}]+)\}"),
    "refs": re.compile(r"\\(?:ref|eqref|pageref|autoref|cref|Cref)\{([^}]+)\}"),
    "citations": re.compile(r"\\cite\w*(?:\s*\[[^\]]*\])?\s*\{([^}]+)\}"),
    "macros": re.compile(r"\\(?:newcommand|renewcommand|providecommand|DeclareMathOperator)\*?\s*\{?\\([A-Za-z@]+)\}?"),
    "packages": re.compile(r"\\usepackage(?:\[[^]]*\])?\{([^}]+)\}"),
    "inputs": re.compile(r"\\(?:input|include)\{([^}]+)\}"),
    "figures": re.compile(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}"),
    "tables": re.compile(r"\\begin\{(table\*?|tabular\*?|tabularx|longtable|sidewaystable)\}"),
    "algorithms": re.compile(r"\\begin\{(algorithm\*?|algorithmic)\}"),
    "theorem_envs": re.compile(r"\\newtheorem\{([^}]+)\}"),
}


def iter_files(root: Path):
    for path in root.rglob("*"):
        if any(part in SKIP_DIRS for part in path.relative_to(root).parts):
            continue
        if not path.is_file():
            continue
        if path.suffix in TEX_EXTS or path.suffix in {".bib", ".bbl"}:
            yield path
            continue
        if path.name in BUILD_CONFIG_BASENAMES or path.suffix in BUILD_CONFIG_EXTS:
            yield path


def add_hit(out, key, value, path, line):
    out.setdefault(key, []).append({"value": value, "file": str(path), "line": line})


def add_build_hints(out, text: str, rel: Path):
    for hint_name, pattern in BUILD_HINT_PATTERNS.items():
        if pattern.search(text):
            out.setdefault("compile_hint", []).append({"tool": hint_name, "file": str(rel)})


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    out = {
        "root": str(root),
        "main_file_candidates": [],
        "files_scanned": 0,
        "compile_hint": [],
        "include_graph": [],
    }

    for path in iter_files(root):
        rel = path.relative_to(root)
        out["files_scanned"] += 1
        try:
            lines = path.read_text(errors="ignore").splitlines()
        except OSError:
            continue
        text = "\n".join(lines)
        add_build_hints(out, text, rel)

        if path.suffix not in {".tex", ".sty", ".cls", ".bib", ".bbl"}:
            continue

        if path.suffix in TEX_EXTS and "\\documentclass" in text and "\\begin{document}" in text:
            out["main_file_candidates"].append(str(rel))

        if path.suffix in INCLUDE_GRAPH_EXTS:
            for i, line in enumerate(lines, 1):
                for m in PATTERNS["inputs"].finditer(line):
                    out["include_graph"].append(
                        {
                            "from": str(rel),
                            "to": m.group(1).strip(),
                            "line": i,
                        }
                    )

        if path.suffix == ".bib":
            for i, line in enumerate(lines, 1):
                m = re.match(r"\s*@\w+\s*\{\s*([^,]+)", line)
                if m:
                    add_hit(out, "bib_keys", m.group(1).strip(), rel, i)
            continue
        for i, line in enumerate(lines, 1):
            for key, pattern in PATTERNS.items():
                for m in pattern.finditer(line):
                    values = m.group(1).split(",") if key == "citations" else [m.group(1)]
                    for value in values:
                        add_hit(out, key, value.strip(), rel, i)

    # Deduplicate compile hints while preserving first-seen order.
    seen_hints = set()
    deduped_hints = []
    for hit in out["compile_hint"]:
        k = (hit["tool"], hit["file"])
        if k in seen_hints:
            continue
        seen_hints.add(k)
        deduped_hints.append(hit)
    out["compile_hint"] = deduped_hints

    json.dump(out, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
