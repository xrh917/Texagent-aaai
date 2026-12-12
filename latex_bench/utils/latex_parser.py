"""Parsing helpers for LaTeX repositories."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


_COMMENT_RE = re.compile(r"(?<!\\)%.*$")
_LABEL_RE = re.compile(r"\\label\{([^{}]+)\}")
_REF_RE = re.compile(r"\\(?:ref|eqref|autoref|pageref)\{([^{}]+)\}")
_CITE_RE = re.compile(r"\\cite[a-zA-Z*]*\{([^{}]+)\}")
_BEGIN_END_RE = re.compile(r"\\(begin|end)\{([^{}]+)\}")
_INCLUDEGRAPHICS_RE = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^{}]+)\}")
_BIBLIOGRAPHY_RE = re.compile(r"\\bibliography\{([^{}]+)\}")
_BIB_ENTRY_RE = re.compile(r"@\w+\s*\{\s*([^,\s]+)")


def read_text_file(file_path: Path) -> str:
    """Read UTF-8 text content from a file with safe replacement."""
    return file_path.read_text(encoding="utf-8", errors="replace")


def strip_comments(content: str) -> str:
    """Remove LaTeX comments while preserving escaped percent signs."""
    return "\n".join(_COMMENT_RE.sub("", line) for line in content.splitlines())


def find_tex_files(repo_path: Path) -> List[Path]:
    """Return all .tex files under a repository."""
    return sorted(p for p in repo_path.rglob("*.tex") if p.is_file())


def find_bib_files(repo_path: Path) -> List[Path]:
    """Return all .bib files under a repository."""
    return sorted(p for p in repo_path.rglob("*.bib") if p.is_file())


def load_tex_sources(repo_path: Path) -> Dict[Path, str]:
    """Load every .tex file and return a map of path to comment-stripped content."""
    return {path: strip_comments(read_text_file(path)) for path in find_tex_files(repo_path)}


def extract_labels(content: str) -> List[str]:
    """Extract all label definitions."""
    return _LABEL_RE.findall(content)


def extract_references(content: str) -> List[str]:
    """Extract all references from ref-like commands."""
    return _REF_RE.findall(content)


def extract_citations(content: str) -> List[str]:
    """Extract and split citation keys from cite-like commands."""
    keys: List[str] = []
    for raw in _CITE_RE.findall(content):
        keys.extend(k.strip() for k in raw.split(",") if k.strip())
    return keys


def extract_begin_end_tokens(content: str) -> List[Tuple[str, str]]:
    """Extract ordered \\begin/\\end tokens as (token_type, environment_name)."""
    return _BEGIN_END_RE.findall(content)


def extract_includegraphics_paths(content: str) -> List[str]:
    """Extract paths from \\includegraphics commands."""
    return _INCLUDEGRAPHICS_RE.findall(content)


def extract_bibliography_names(content: str) -> List[str]:
    """Extract bibliography names used in \\bibliography{} commands."""
    bib_names: List[str] = []
    for raw in _BIBLIOGRAPHY_RE.findall(content):
        bib_names.extend(name.strip() for name in raw.split(",") if name.strip())
    return bib_names


def extract_bib_keys(bib_content: str) -> List[str]:
    """Extract bibliography entry keys from a .bib file content."""
    return _BIB_ENTRY_RE.findall(bib_content)


def load_bib_keys(repo_path: Path) -> List[str]:
    """Load and aggregate all bib keys from repository .bib files."""
    keys: List[str] = []
    for bib_file in find_bib_files(repo_path):
        keys.extend(extract_bib_keys(read_text_file(bib_file)))
    return keys


def iter_all_tex_contents(sources: Dict[Path, str]) -> Iterable[str]:
    """Iterate over all loaded LaTeX file contents."""
    return sources.values()


def resolve_graphic_candidate_paths(base_tex_file: Path, include_path: str) -> Sequence[Path]:
    """Return candidate figure paths for one includegraphics target."""
    raw_path = Path(include_path)
    base_candidate = (base_tex_file.parent / raw_path).resolve()
    if base_candidate.suffix:
        return [base_candidate]
    suffixes = [".pdf", ".png", ".jpg", ".jpeg", ".eps", ".svg"]
    return [base_candidate.with_suffix(ext) for ext in suffixes]

