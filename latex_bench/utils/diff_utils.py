"""Repository diff utilities for evaluation."""

from __future__ import annotations

from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


def _iter_text_files(repo_path: Path) -> Iterable[Path]:
    """Yield repository text-like files relevant for LaTeX editing."""
    allowed_suffixes = {".tex", ".bib", ".cls", ".sty", ".bst", ".txt", ".md"}
    for file_path in sorted(repo_path.rglob("*")):
        if file_path.is_file() and file_path.suffix.lower() in allowed_suffixes:
            yield file_path


def _collect_file_map(repo_path: Path) -> Dict[str, Path]:
    """Map relative POSIX paths to file paths."""
    return {path.relative_to(repo_path).as_posix(): path for path in _iter_text_files(repo_path)}


def _read_text(path: Path) -> str:
    """Read UTF-8 text with replacement fallback."""
    return path.read_text(encoding="utf-8", errors="replace")


def normalized_edit_distance(text_a: str, text_b: str) -> float:
    """Compute a normalized edit distance proxy in [0, 1] using sequence matching."""
    similarity = SequenceMatcher(a=text_a, b=text_b).ratio()
    return max(0.0, min(1.0, 1.0 - similarity))


def compute_repo_edit_distance(original_repo: Path, patched_repo: Path) -> float:
    """Compute average normalized edit distance across repository text files."""
    original_map = _collect_file_map(original_repo)
    patched_map = _collect_file_map(patched_repo)
    all_rel_paths = sorted(set(original_map) | set(patched_map))
    if not all_rel_paths:
        return 0.0

    distances: List[float] = []
    for rel_path in all_rel_paths:
        if rel_path not in original_map or rel_path not in patched_map:
            distances.append(1.0)
            continue
        distances.append(
            normalized_edit_distance(_read_text(original_map[rel_path]), _read_text(patched_map[rel_path]))
        )
    return sum(distances) / len(distances)


def detect_forbidden_file_modifications(
    original_repo: Path,
    patched_repo: Path,
    allowed_edit_suffixes: Optional[Sequence[str]] = None,
) -> List[str]:
    """Return changed files that violate allowed editable suffix rules."""
    allowed_suffixes = set(allowed_edit_suffixes or [".tex", ".bib"])
    original_map = _collect_file_map(original_repo)
    patched_map = _collect_file_map(patched_repo)
    all_rel_paths = sorted(set(original_map) | set(patched_map))

    forbidden: List[str] = []
    for rel_path in all_rel_paths:
        ext = Path(rel_path).suffix.lower()
        is_changed = False
        if rel_path not in original_map or rel_path not in patched_map:
            is_changed = True
        else:
            is_changed = _read_text(original_map[rel_path]) != _read_text(patched_map[rel_path])

        if is_changed and ext not in allowed_suffixes:
            forbidden.append(rel_path)
    return forbidden

