"""Deterministic pre-solver workspace sanitization for compilation repair."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping


SCHEMA_VERSION = "latex-workspace-sanitization/v1"
POLICY_ID = "strict-cr-source/v1"
RECEIPT_FILENAME = "workspace-sanitization-receipt.json"

_ROOT_ARTIFACT_SUFFIXES = (
    ".abs",
    ".aux",
    ".auxlock",
    ".bbl",
    ".bcf",
    ".blg",
    ".brf",
    ".dvi",
    ".fdb_latexmk",
    ".fls",
    ".loa",
    ".lof",
    ".log",
    ".lot",
    ".nav",
    ".out",
    ".pdf",
    ".ps",
    ".run.xml",
    ".snm",
    ".spl",
    ".synctex.gz",
    ".toc",
    ".vrb",
    ".xdv",
)

# These formats are build caches rather than source-owned deliverables. They
# may be emitted for included TeX files away from the declared root directory.
_RECURSIVE_CACHE_SUFFIXES = (
    ".aux",
    ".auxlock",
    ".bcf",
    ".blg",
    ".fdb_latexmk",
    ".fls",
    ".run.xml",
    ".synctex.gz",
    ".xdv",
)
_RECURSIVE_CACHE_NAMES = {"texput.aux", "texput.log"}


class WorkspaceSanitizationError(RuntimeError):
    """Raised when a workspace cannot be sanitized without ambiguity."""


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_relative_path(value: Any, *, field: str) -> str:
    raw = str(value or "").strip().replace("\\", "/")
    if not raw:
        raise WorkspaceSanitizationError(f"{field} contains an empty path")
    candidate = PurePosixPath(raw)
    if candidate.is_absolute() or any(part in {"", ".", ".."} for part in candidate.parts):
        raise WorkspaceSanitizationError(f"{field} path escapes workspace: {raw}")
    return candidate.as_posix()


def _resolve_within_workspace(workspace: Path, relative_path: str, *, field: str) -> Path:
    candidate = workspace.joinpath(*PurePosixPath(relative_path).parts)
    try:
        candidate.resolve(strict=False).relative_to(workspace)
    except (OSError, RuntimeError, ValueError) as exc:
        raise WorkspaceSanitizationError(
            f"{field} path resolves outside workspace: {relative_path}"
        ) from exc
    return candidate


def _iter_tree_paths(workspace: Path) -> Iterable[Path]:
    for current, dirnames, filenames in os.walk(workspace, topdown=True, followlinks=False):
        current_path = Path(current)
        if current_path == workspace:
            dirnames[:] = sorted(name for name in dirnames if name != ".git")
        else:
            dirnames[:] = sorted(dirnames)
        for dirname in list(dirnames):
            yield current_path / dirname
        for filename in sorted(filenames):
            if current_path == workspace and filename == ".git":
                continue
            yield current_path / filename


def _audit_symlinks(workspace: Path) -> None:
    root_git = workspace / ".git"
    if root_git.is_symlink():
        try:
            root_git.resolve(strict=False).relative_to(workspace)
        except (OSError, RuntimeError, ValueError) as exc:
            raise WorkspaceSanitizationError(
                "workspace symlink resolves outside workspace: .git"
            ) from exc
    for path in _iter_tree_paths(workspace):
        if not path.is_symlink():
            continue
        relative = path.relative_to(workspace).as_posix()
        try:
            path.resolve(strict=False).relative_to(workspace)
        except (OSError, RuntimeError, ValueError) as exc:
            raise WorkspaceSanitizationError(
                f"workspace symlink resolves outside workspace: {relative}"
            ) from exc


def _tree_hash(workspace: Path) -> str:
    rows: list[dict[str, str]] = []
    for path in _iter_tree_paths(workspace):
        relative = path.relative_to(workspace).as_posix()
        if path.is_symlink():
            rows.append({"path": relative, "type": "symlink", "target": os.readlink(path)})
        elif path.is_file():
            rows.append({"path": relative, "type": "file", "sha256": _sha256_file(path)})
        elif path.is_dir():
            rows.append({"path": relative, "type": "directory"})
    return _sha256_bytes(_canonical_json(rows))


def _configuration(case: Mapping[str, Any]) -> dict[str, Any]:
    config: Any = case.get("workspace_sanitization")
    if config is None:
        family_payload = case.get("family_payload")
        if isinstance(family_payload, Mapping):
            config = family_payload.get("workspace_sanitization")
    if config is None:
        return {}
    if not isinstance(config, Mapping):
        raise WorkspaceSanitizationError("workspace_sanitization must be an object")
    return dict(config)


def _configured_paths(config: Mapping[str, Any], name: str) -> list[str]:
    raw = config.get(name, [])
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise WorkspaceSanitizationError(f"workspace_sanitization.{name} must be a list")
    return sorted({_normalize_relative_path(value, field=name) for value in raw})


def _root_tex(case: Mapping[str, Any]) -> str:
    snapshot = case.get("repo_snapshot")
    if not isinstance(snapshot, Mapping):
        raise WorkspaceSanitizationError("repo_snapshot must be an object")
    raw = snapshot.get("main_tex") or snapshot.get("build_entry")
    relative = _normalize_relative_path(raw, field="repo_snapshot.main_tex")
    if Path(relative).suffix.lower() != ".tex":
        raise WorkspaceSanitizationError(f"declared LaTeX root is not a .tex file: {relative}")
    return relative


def _is_preserved(relative_path: str, preserved: set[str]) -> bool:
    path = PurePosixPath(relative_path)
    return any(
        path == PurePosixPath(item)
        or PurePosixPath(item) in path.parents
        or path in PurePosixPath(item).parents
        for item in preserved
    )


def _path_record(path: Path, workspace: Path, *, classification: str) -> dict[str, Any]:
    relative = path.relative_to(workspace).as_posix()
    if path.is_symlink():
        target = os.readlink(path)
        return {
            "path": relative,
            "classification": classification,
            "type": "symlink",
            "target": target,
            "sha256": _sha256_bytes(target.encode("utf-8")),
        }
    if path.is_file():
        return {
            "path": relative,
            "classification": classification,
            "type": "file",
            "sha256": _sha256_file(path),
        }
    if path.is_dir():
        return {
            "path": relative,
            "classification": classification,
            "type": "directory",
            "sha256": _tree_hash(path),
        }
    raise WorkspaceSanitizationError(f"unsupported workspace artifact: {relative}")


def _removal_candidates(workspace: Path, root_tex: str, additional_remove: list[str]) -> dict[str, str]:
    root = PurePosixPath(root_tex)
    root_without_suffix = root.with_suffix("").as_posix()
    candidates = {
        f"{root_without_suffix}{suffix}": "root_build_artifact"
        for suffix in _ROOT_ARTIFACT_SUFFIXES
    }
    for path in _iter_tree_paths(workspace):
        if not (path.is_file() or path.is_symlink()):
            continue
        relative = path.relative_to(workspace).as_posix()
        name = path.name.lower()
        if name in _RECURSIVE_CACHE_NAMES or any(name.endswith(suffix) for suffix in _RECURSIVE_CACHE_SUFFIXES):
            candidates.setdefault(relative, "recursive_build_cache")
    for path in _iter_tree_paths(workspace):
        if path.is_dir() and not path.is_symlink() and path.name.startswith("_minted-"):
            candidates.setdefault(path.relative_to(workspace).as_posix(), "recursive_build_cache")
    for relative in additional_remove:
        candidates[relative] = "configured_additional_remove"
    return candidates


def _remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def receipt_path_for_workspace(workspace: str | Path) -> Path:
    workspace_path = Path(workspace).resolve()
    return workspace_path.parent / RECEIPT_FILENAME


def policy_hash_for_case(case: Mapping[str, Any]) -> str:
    config = _configuration(case)
    policy = {
        "policy_id": POLICY_ID,
        "root_artifact_suffixes": list(_ROOT_ARTIFACT_SUFFIXES),
        "recursive_cache_suffixes": list(_RECURSIVE_CACHE_SUFFIXES),
        "recursive_cache_names": sorted(_RECURSIVE_CACHE_NAMES),
        "preserve": _configured_paths(config, "preserve"),
        "additional_remove": _configured_paths(config, "additional_remove"),
    }
    return _sha256_bytes(_canonical_json(policy))


def sanitize_compilation_repair_workspace(
    workspace: str | Path,
    case: Mapping[str, Any],
    *,
    receipt_path: str | Path | None = None,
) -> dict[str, Any]:
    """Remove stale build evidence before a CR solver sees the workspace."""

    workspace_path = Path(workspace).resolve()
    if not workspace_path.is_dir() or workspace_path.is_symlink():
        raise WorkspaceSanitizationError(f"invalid workspace directory: {workspace}")
    _audit_symlinks(workspace_path)

    root_tex = _root_tex(case)
    root_path = _resolve_within_workspace(workspace_path, root_tex, field="repo_snapshot.main_tex")
    if not root_path.is_file() or root_path.is_symlink():
        raise WorkspaceSanitizationError(f"declared LaTeX root is missing or invalid: {root_tex}")

    config = _configuration(case)
    preserve = set(_configured_paths(config, "preserve"))
    additional_remove = _configured_paths(config, "additional_remove")
    for relative in sorted(preserve):
        path = _resolve_within_workspace(workspace_path, relative, field="preserve")
        if not path.exists() and not path.is_symlink():
            raise WorkspaceSanitizationError(f"preserved path does not exist: {relative}")
    for relative in additional_remove:
        path = _resolve_within_workspace(workspace_path, relative, field="additional_remove")
        if any(
            PurePosixPath(item) == PurePosixPath(relative)
            or PurePosixPath(relative) in PurePosixPath(item).parents
            for item in preserve
        ):
            raise WorkspaceSanitizationError(
                f"additional_remove conflicts with preserve: {relative}"
            )
        if path == workspace_path:
            raise WorkspaceSanitizationError("additional_remove cannot remove the workspace root")

    preserved_records = [
        _path_record(
            _resolve_within_workspace(workspace_path, relative, field="preserve"),
            workspace_path,
            classification="configured_preserve",
        )
        for relative in sorted(preserve)
    ]
    candidates = _removal_candidates(workspace_path, root_tex, additional_remove)
    removed_records: list[dict[str, Any]] = []
    for relative, classification in sorted(
        candidates.items(),
        key=lambda item: (-len(PurePosixPath(item[0]).parts), item[0]),
    ):
        if _is_preserved(relative, preserve):
            continue
        path = _resolve_within_workspace(workspace_path, relative, field="removal")
        if not path.exists() and not path.is_symlink():
            continue
        removed_records.append(_path_record(path, workspace_path, classification=classification))
        _remove_path(path)

    _audit_symlinks(workspace_path)
    remaining_forbidden = []
    for relative in sorted(_removal_candidates(workspace_path, root_tex, additional_remove)):
        if _is_preserved(relative, preserve):
            continue
        path = _resolve_within_workspace(workspace_path, relative, field="remaining_forbidden")
        if path.exists() or path.is_symlink():
            remaining_forbidden.append(relative)
    if remaining_forbidden:
        raise WorkspaceSanitizationError(
            f"forbidden build artifacts remain after sanitization: {remaining_forbidden[:10]}"
        )

    non_root_pdf_assets = []
    root_pdf = PurePosixPath(root_tex).with_suffix(".pdf").as_posix()
    for path in sorted(workspace_path.rglob("*.pdf")):
        if path.is_file() and not path.is_symlink():
            relative = path.relative_to(workspace_path).as_posix()
            if relative != root_pdf:
                non_root_pdf_assets.append(
                    _path_record(path, workspace_path, classification="preserved_input_asset")
                )

    receipt: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "policy_id": POLICY_ID,
        "policy_hash": policy_hash_for_case(case),
        "case_id": str(case.get("case_id") or ""),
        "root_tex": root_tex,
        "removed": sorted(removed_records, key=lambda row: row["path"]),
        "preserved": sorted(
            [*preserved_records, *non_root_pdf_assets],
            key=lambda row: (row["path"], row["classification"]),
        ),
        "remaining_forbidden": remaining_forbidden,
        "symlink_checks_passed": True,
        "sanitized_tree_hash": _tree_hash(workspace_path),
    }
    receipt["receipt_hash"] = _sha256_bytes(_canonical_json(receipt))

    output_path = Path(receipt_path) if receipt_path is not None else receipt_path_for_workspace(workspace_path)
    output_path = output_path.resolve()
    try:
        output_path.relative_to(workspace_path)
    except ValueError:
        pass
    else:
        raise WorkspaceSanitizationError("sanitization receipt must be stored outside solver workspace")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=output_path.parent,
        prefix=f".{output_path.name}.",
        delete=False,
    ) as handle:
        json.dump(receipt, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, output_path)
    return receipt


def verify_compilation_repair_sanitization(
    workspace: str | Path,
    case: Mapping[str, Any],
    receipt: Mapping[str, Any],
) -> None:
    """Fail closed when a receipt no longer describes the solver-visible tree."""

    workspace_path = Path(workspace).resolve()
    if receipt.get("schema_version") != SCHEMA_VERSION:
        raise WorkspaceSanitizationError("unsupported sanitization receipt schema")
    if receipt.get("policy_hash") != policy_hash_for_case(case):
        raise WorkspaceSanitizationError("sanitization policy hash mismatch")
    if receipt.get("remaining_forbidden"):
        raise WorkspaceSanitizationError("sanitization receipt records forbidden artifacts")
    expected_hash = str(receipt.get("receipt_hash") or "")
    unsigned = dict(receipt)
    unsigned.pop("receipt_hash", None)
    if expected_hash != _sha256_bytes(_canonical_json(unsigned)):
        raise WorkspaceSanitizationError("sanitization receipt hash mismatch")
    _audit_symlinks(workspace_path)
    if receipt.get("sanitized_tree_hash") != _tree_hash(workspace_path):
        raise WorkspaceSanitizationError("sanitized workspace tree hash mismatch")


def load_sanitization_receipt(workspace: str | Path) -> dict[str, Any]:
    path = receipt_path_for_workspace(workspace)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise WorkspaceSanitizationError(f"invalid or missing sanitization receipt: {path}") from exc
    if not isinstance(value, dict):
        raise WorkspaceSanitizationError(f"sanitization receipt is not an object: {path}")
    return value
