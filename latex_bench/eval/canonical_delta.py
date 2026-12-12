"""Canonical repository delta extraction for workspace-based evaluation."""

from __future__ import annotations

import dataclasses
import fnmatch
import subprocess
from pathlib import Path
from typing import List, Sequence, Tuple

try:
    from latex_bench.eval.preservation_checks import _is_build_artifact as _shared_is_build_artifact
except Exception:  # pragma: no cover - direct script invocation fallback
    try:
        from eval.preservation_checks import _is_build_artifact as _shared_is_build_artifact  # type: ignore
    except Exception:  # pragma: no cover - standalone fallback
        _shared_is_build_artifact = None


@dataclasses.dataclass(frozen=True)
class CanonicalDelta:
    patch_text: str
    touched_paths: List[str]
    ignored_paths: List[str]


_LOCAL_BUILD_ARTIFACT_SUFFIXES = (
    ".aux",
    ".auxlock",
    ".bbl",
    ".bcf",
    ".blg",
    ".brf",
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
    ".spl",
    ".synctex.gz",
    ".toc",
    ".vrb",
    ".xdv",
    ".md5",
    ".pytxcode",
)
_LOCAL_BUILD_ARTIFACT_NAMES = {"comment.cut", "texput.log"}
_LOCAL_BUILD_ARTIFACT_NAME_SUFFIXES = (".brf.before",)
_LOCAL_GENERATED_DIRS = {
    ".texagent_shims",
    ".texagent_visual_preflight",
    ".venv",
    "__pycache__",
    ".pytest_cache",
}


def _run_git(repo: Path, args: Sequence[str], *, check: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        text=True,
        capture_output=True,
        check=check,
        encoding="utf-8",
        errors="replace",
    )


def _normalize_path(path: str) -> str:
    text = str(path or "").strip()
    if text.startswith("a/") or text.startswith("b/"):
        text = text[2:]
    return text.strip("/")


def is_ignored_delta_path(path: str) -> bool:
    normalized = _normalize_path(path)
    if not normalized or normalized == "/dev/null":
        return False
    if normalized == ".gitignore" or normalized.startswith(".git/"):
        return True
    parts = Path(normalized).parts
    if any(part in _LOCAL_GENERATED_DIRS for part in parts):
        return True
    name = Path(normalized).name
    local_ignored = (
        name in _LOCAL_BUILD_ARTIFACT_NAMES
        or any(name.endswith(suffix) for suffix in _LOCAL_BUILD_ARTIFACT_SUFFIXES)
        or any(name.endswith(suffix) for suffix in _LOCAL_BUILD_ARTIFACT_NAME_SUFFIXES)
    )
    shared_ignored = bool(_shared_is_build_artifact(normalized)) if _shared_is_build_artifact is not None else False
    return local_ignored or shared_ignored


def _expand_status_path(repo: Path, path: str) -> List[str]:
    candidate = repo / path
    if not candidate.is_dir():
        return [path]
    expanded: List[str] = []
    for child in sorted(candidate.rglob("*")):
        if child.is_file():
            expanded.append(child.relative_to(repo).as_posix())
    return expanded


def _matches_extra_ignored_path(path: str, patterns: Sequence[str]) -> bool:
    normalized = _normalize_path(path)
    return any(fnmatch.fnmatch(normalized, pattern) for pattern in patterns)


def _status_paths(
    repo: Path,
    *,
    extra_ignored_patterns: Sequence[str] = (),
) -> Tuple[List[str], List[str]]:
    result = _run_git(repo, ["status", "--porcelain=v1", "-z"], check=True)
    entries = (result.stdout or "").split("\0")
    touched: set[str] = set()
    ignored: set[str] = set()
    idx = 0
    while idx < len(entries):
        entry = entries[idx]
        idx += 1
        if not entry:
            continue
        status = entry[:2]
        payload = entry[3:]
        if status.startswith("R") or status.startswith("C"):
            old_path = payload
            new_path = entries[idx] if idx < len(entries) else ""
            idx += 1
            paths = [old_path, new_path]
        else:
            paths = [payload]
        for raw_path in paths:
            path = _normalize_path(raw_path)
            if not path:
                continue
            for expanded_path in _expand_status_path(repo, path):
                if is_ignored_delta_path(expanded_path) or _matches_extra_ignored_path(
                    expanded_path,
                    extra_ignored_patterns,
                ):
                    ignored.add(expanded_path)
                else:
                    touched.add(expanded_path)
    return sorted(touched), sorted(ignored)


def _diff_for_paths(repo: Path, paths: Sequence[str]) -> str:
    if not paths:
        return ""
    result = _run_git(repo, ["diff", "--no-ext-diff", "--binary", "HEAD", "--", *paths], check=False)
    return result.stdout or ""


def canonical_workspace_delta(
    workspace_path: str | Path,
    *,
    extra_ignored_patterns: Sequence[str] = (),
) -> CanonicalDelta:
    """Return the harness-computed source delta from a final workspace snapshot.

    The workspace must be a git repository whose ``HEAD`` is the fault-injected
    initial state. LaTeX build/cache artifacts are excluded from the official patch
    and reported only as diagnostics.
    """

    repo = Path(workspace_path).resolve()
    status = _run_git(repo, ["rev-parse", "--show-toplevel"], check=True)
    root = Path((status.stdout or "").strip()).resolve()
    if root != repo:
        repo = root

    touched_paths, ignored_paths = _status_paths(
        repo,
        extra_ignored_patterns=extra_ignored_patterns,
    )

    # Intent-to-add lets git diff render untracked source files without staging
    # their contents. Existing evaluators already mutate the index; this keeps
    # the mutation narrow and source-only.
    untracked = [
        path
        for path in touched_paths
        if _run_git(repo, ["ls-files", "--error-unmatch", "--", path], check=False).returncode != 0
    ]
    if untracked:
        _run_git(repo, ["add", "-N", "--", *untracked], check=False)

    patch_text = _diff_for_paths(repo, touched_paths)
    return CanonicalDelta(
        patch_text=patch_text,
        touched_paths=touched_paths,
        ignored_paths=ignored_paths,
    )


def canonical_workspace_patch(workspace_path: str | Path) -> str:
    return canonical_workspace_delta(workspace_path).patch_text
