#!/usr/bin/env python3
"""Run a bounded LaTeX build and emit a hashable evidence receipt.

The wrapper accepts only an allowlisted executable per step and never invokes
a shell. Build output goes to a fresh directory outside the source tree, so
stale auxiliary files cannot masquerade as current evidence. The receipt
records the real child exit code; inspector output is evidence, not authority.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shlex
import signal
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Sequence

try:
    from inspect_repair_final_state import inspect_final_state
except ImportError:  # pragma: no cover - file-loaded module fallback
    _inspector_path = Path(__file__).resolve().with_name("inspect_repair_final_state.py")
    _inspector_spec = importlib.util.spec_from_file_location(
        "latex_build_repair_inspector_for_checked_build", _inspector_path
    )
    if _inspector_spec is None or _inspector_spec.loader is None:
        raise
    _inspector_module = importlib.util.module_from_spec(_inspector_spec)
    _inspector_spec.loader.exec_module(_inspector_module)
    inspect_final_state = _inspector_module.inspect_final_state


ALLOWED_EXECUTABLES = frozenset({"latexmk", "pdflatex", "xelatex", "lualatex", "bibtex", "biber"})
ENGINE_EXECUTABLES = frozenset({"pdflatex", "xelatex", "lualatex"})
OUTPUT_FLAG_NAMES = ("-outdir", "-output-directory", "-aux-directory")
FORBIDDEN_SHELL_FLAGS = frozenset({"-shell-escape", "--shell-escape", "-enable-write18", "--enable-write18"})
CACHE_SCHEMA_VERSION = "checked-build-cache/v1"
RECEIPT_SCHEMA_VERSION = "checked-build-receipt/v2"
SOURCE_SUFFIXES = frozenset(
    {".tex", ".sty", ".cls", ".bib", ".bst", ".bbx", ".cbx", ".lbx", ".cfg", ".def", ".ltx", ".json", ".yaml", ".yml", ".toml"}
)
SOURCE_NAMES = frozenset({"Makefile", "latexmkrc", ".latexmkrc", "build.sh"})
SOURCE_SKIP_DIRS = frozenset({".git", "__pycache__", "build", "dist", "output", "outputs", "_minted"})


class CheckedBuildError(ValueError):
    """Raised for an unsafe or malformed build step."""


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _source_snapshot_hash(repo: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(repo.rglob("*")):
        relative = path.relative_to(repo)
        if any(part in SOURCE_SKIP_DIRS for part in relative.parts):
            continue
        if not path.is_file() or (path.suffix.lower() not in SOURCE_SUFFIXES and path.name not in SOURCE_NAMES):
            continue
        digest.update(relative.as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _cache_identity(
    repo: Path,
    *,
    relative_root: str,
    parsed_steps: Sequence[Sequence[str]],
    inspect_mode: str,
) -> tuple[str, str]:
    source_hash = _source_snapshot_hash(repo)
    inspector_path = Path(__file__).resolve().with_name("inspect_repair_final_state.py")
    payload = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "source_hash": source_hash,
        "root": relative_root,
        "steps": [list(step) for step in parsed_steps],
        "inspect_mode": inspect_mode,
        "runtime_profile": os.environ.get("TEXAGENT_RUNTIME_PROFILE_SHA256", ""),
        "texlive_root": os.environ.get("TEXLIVE_ROOT", ""),
        "wrapper_sha256": _sha256_bytes(Path(__file__).resolve().read_bytes()),
        "inspector_sha256": _sha256_bytes(inspector_path.read_bytes()),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), source_hash


def _load_cached_receipt(path: Path, *, cache_key: str) -> dict[str, Any] | None:
    try:
        receipt = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if receipt.get("schema_version") != RECEIPT_SCHEMA_VERSION:
        return None
    if (receipt.get("cache") or {}).get("key") != cache_key:
        return None
    if not Path(str(receipt.get("combined_log", ""))).is_file():
        return None
    if not Path(str(receipt.get("output_dir", ""))).is_dir():
        return None
    cached = dict(receipt)
    cached["cache"] = {**dict(receipt.get("cache") or {}), "hit": True}
    return cached


def _executable_name(raw: str) -> str:
    name = Path(raw).name.strip().lower()
    if name not in ALLOWED_EXECUTABLES:
        raise CheckedBuildError(f"executable is not allowlisted: {raw}")
    if "/" in raw or "\\" in raw:
        resolved = Path(raw).expanduser().resolve()
        if not resolved.is_file() or not os.access(resolved, os.X_OK):
            raise CheckedBuildError(f"allowlisted executable is unavailable: {raw}")
        expected = os.environ.get(f"TEXAGENT_{name.upper()}_EXECUTABLE", "").strip()
        if expected and resolved != Path(expected).expanduser().resolve():
            raise CheckedBuildError(f"executable is not the bound toolchain binary: {raw}")
    elif shutil.which(raw) is None:
        raise CheckedBuildError(f"allowlisted executable is unavailable: {raw}")
    return name


def parse_step(spec: str) -> list[str]:
    """Parse one shell-like display string into an allowlisted argv."""
    try:
        argv = shlex.split(str(spec or ""), posix=True)
    except ValueError as exc:
        raise CheckedBuildError(f"invalid build step quoting: {exc}") from exc
    if not argv:
        raise CheckedBuildError("build step is empty")
    _executable_name(argv[0])
    lowered = {token.lower() for token in argv}
    if lowered & FORBIDDEN_SHELL_FLAGS:
        raise CheckedBuildError("shell escape is forbidden")
    if any(token in {"bash", "sh", "-c", "--command"} for token in argv):
        raise CheckedBuildError("dynamic shell execution is forbidden")
    return argv


def _controlled_output_argv(argv: Sequence[str], output_dir: Path) -> list[str]:
    """Add a controlled output directory without accepting a competing one."""
    out = output_dir.resolve()
    name = Path(argv[0]).name.lower()
    result = list(argv)
    existing: list[Path] = []
    for index, token in enumerate(result):
        for flag in OUTPUT_FLAG_NAMES:
            prefix = flag + "="
            if token.startswith(prefix):
                existing.append(Path(token[len(prefix) :]).expanduser().resolve())
            elif token == flag and index + 1 < len(result):
                existing.append(Path(result[index + 1]).expanduser().resolve())
    if existing and any(path != out for path in existing):
        raise CheckedBuildError("build step requests an uncontrolled output directory")
    if existing:
        return result
    if name == "latexmk":
        return [result[0], f"-outdir={out}", *result[1:]]
    if name in ENGINE_EXECUTABLES:
        return [result[0], f"-output-directory={out}", *result[1:]]
    return result


def _safe_repo_root(repo: str | Path, root: str) -> tuple[Path, Path, str]:
    repo_path = Path(repo).expanduser().resolve()
    if not repo_path.is_dir():
        raise CheckedBuildError(f"repo is not a directory: {repo_path}")
    root_path = (repo_path / root).expanduser().resolve()
    try:
        relative_root = root_path.relative_to(repo_path)
    except ValueError as exc:
        raise CheckedBuildError("root escapes the repository") from exc
    if not root_path.is_file() or root_path.suffix.lower() != ".tex":
        raise CheckedBuildError(f"root is not an existing .tex file: {root}")
    return repo_path, root_path, relative_root.as_posix()


def _run_process(
    argv: Sequence[str],
    *,
    cwd: Path,
    timeout_seconds: float,
    max_output_bytes: int,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    started = time.monotonic()
    timed_out = False
    output = b""
    process: subprocess.Popen[bytes] | None = None
    try:
        process = subprocess.Popen(
            list(argv),
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            output, _ = process.communicate(timeout=max(0.1, timeout_seconds))
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                output, _ = process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                output, _ = process.communicate(timeout=5)
    except OSError as exc:
        return {
            "returncode": None,
            "timed_out": False,
            "duration_seconds": round(time.monotonic() - started, 3),
            "output": f"process launch failed: {exc}\n",
            "output_truncated": False,
        }
    raw = bytes(output or b"")
    truncated = len(raw) > max_output_bytes
    limited = raw[: max(0, int(max_output_bytes))]
    return {
        "returncode": 124 if timed_out else process.returncode,
        "timed_out": timed_out,
        "duration_seconds": round(time.monotonic() - started, 3),
        "output": limited.decode("utf-8", errors="replace"),
        "output_truncated": truncated,
    }


def run_checked_build(
    *,
    repo: str | Path,
    root: str,
    steps: Sequence[str] = (),
    output_dir: str | Path = "",
    receipt_path: str | Path = "",
    step_timeout_seconds: float = 180,
    total_timeout_seconds: float = 600,
    max_output_bytes: int = 1_000_000,
    inspect_mode: str = "triage",
    cache_dir: str | Path = "",
    use_cache: bool = True,
) -> dict[str, Any]:
    repo_path, root_path, relative_root = _safe_repo_root(repo, root)
    raw_steps = list(steps) or [
        "latexmk -pdf -interaction=nonstopmode -halt-on-error -no-shell-escape " + relative_root
    ]
    parsed_steps = [parse_step(step) for step in raw_steps]
    cache_key, source_hash = _cache_identity(
        repo_path,
        relative_root=relative_root,
        parsed_steps=parsed_steps,
        inspect_mode=inspect_mode,
    )
    resolved_cache_dir = (
        Path(cache_dir).expanduser().resolve()
        if cache_dir
        else Path(tempfile.gettempdir()).resolve()
        / "latex-build-repair-cache"
        / _sha256_bytes(str(repo_path).encode("utf-8"))[:16]
    )
    cache_receipt_path = resolved_cache_dir / f"{cache_key}.json"
    if use_cache:
        cached = _load_cached_receipt(cache_receipt_path, cache_key=cache_key)
        if cached is not None:
            return cached

    if output_dir:
        build_output = Path(output_dir).expanduser().resolve()
        build_output.mkdir(parents=True, exist_ok=True)
    else:
        build_output = Path(tempfile.mkdtemp(prefix="latex-build-checked-"))
    if build_output == repo_path or repo_path in build_output.parents:
        raise CheckedBuildError("build output must not be inside the source repository")

    run_id = uuid.uuid4().hex
    combined_log = build_output / f"checked-build-{run_id}.log"
    step_receipts: list[dict[str, Any]] = []
    build_exit: int | None = 0
    deadline = time.monotonic() + max(0.1, float(total_timeout_seconds))
    build_env = os.environ.copy()
    for variable in ("BIBINPUTS", "BSTINPUTS"):
        build_env[variable] = os.pathsep.join((str(repo_path), build_env.get(variable, "")))

    with combined_log.open("w", encoding="utf-8") as log_handle:
        for index, parsed in enumerate(parsed_steps, start=1):
            executable = Path(parsed[0]).name.lower()
            argv = _controlled_output_argv(parsed, build_output)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                step_result = {
                    "returncode": 124,
                    "timed_out": True,
                    "duration_seconds": 0.0,
                    "output": "total build timeout exhausted before step launch\n",
                    "output_truncated": False,
                }
            else:
                cwd = build_output if executable in {"bibtex", "biber"} else repo_path
                step_result = _run_process(
                    argv,
                    cwd=cwd,
                    timeout_seconds=min(float(step_timeout_seconds), remaining),
                    max_output_bytes=max_output_bytes,
                    env=build_env,
                )
            output = str(step_result.pop("output", ""))
            log_handle.write(f"=== checked-build step {index}: {' '.join(argv)} ===\n")
            log_handle.write(output)
            if output and not output.endswith("\n"):
                log_handle.write("\n")
            log_handle.flush()
            step_receipts.append(
                {
                    "index": index,
                    "argv": argv,
                    "cwd": str(build_output if executable in {"bibtex", "biber"} else repo_path),
                    "log_excerpt": output,
                    **step_result,
                }
            )
            code = step_result.get("returncode")
            if code != 0:
                build_exit = int(code) if isinstance(code, int) else None
                break

    if build_exit == 0 and len(step_receipts) != len(parsed_steps):
        build_exit = 124
    build_result = "succeeded" if build_exit == 0 else ("unknown" if build_exit is None else "failed")
    inspection: dict[str, Any] | None = None
    if inspect_mode != "none":
        pdf_path = build_output / root_path.with_suffix(".pdf").name
        inspection = inspect_final_state(
            repo_path,
            root=relative_root,
            pdf=str(pdf_path),
            log=str(combined_log),
            mode=inspect_mode,
            build_exit=build_exit,
            artifact_root=str(build_output),
        )

    closure = (inspection or {}).get("closure") or {
        "allowed": inspect_mode == "none" and build_exit == 0,
        "status": "not_inspected" if inspect_mode == "none" else "blocked",
        "blocking_owner_count": 0 if inspect_mode == "none" and build_exit == 0 else 1,
        "blocking_owner_ids": [] if inspect_mode == "none" and build_exit == 0 else ["inspection_unavailable"],
        "blocking_owners": [],
    }
    if build_exit is None:
        status = "evidence_incomplete"
    elif build_exit != 0:
        status = "build_failed"
    elif inspect_mode == "none":
        status = "build_succeeded_uninspected"
    elif closure["allowed"]:
        status = "closure_allowed"
    else:
        status = "closure_blocked"

    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "run_id": run_id,
        "repo": str(repo_path),
        "root": relative_root,
        "output_dir": str(build_output),
        "combined_log": str(combined_log),
        "commands": step_receipts,
        "build_status": {"known": build_exit is not None, "exit_code": build_exit, "status": build_result},
        "status": status,
        "inspection": inspection,
        "closure_allowed": bool(closure["allowed"]),
        "closure": closure,
        "cache": {
            "schema_version": CACHE_SCHEMA_VERSION,
            "key": cache_key,
            "source_hash": source_hash,
            "hit": False,
            "receipt_path": str(cache_receipt_path),
        },
    }
    target_receipt = (
        Path(receipt_path).expanduser().resolve()
        if receipt_path
        else build_output / "checked-build-receipt.json"
    )
    target_receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt["receipt_path"] = str(target_receipt)
    target_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if use_cache:
        resolved_cache_dir.mkdir(parents=True, exist_ok=True)
        cache_receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--step", action="append", default=[], help="Allowlisted build argv as a shell-like string.")
    parser.add_argument("--output-dir", default="", help="Fresh output directory outside the source repository.")
    parser.add_argument("--receipt", dest="receipt_path", default="")
    parser.add_argument("--step-timeout", type=float, default=180)
    parser.add_argument("--total-timeout", type=float, default=600)
    parser.add_argument("--max-output-bytes", type=int, default=1_000_000)
    parser.add_argument("--inspect-mode", choices=("triage", "full", "none"), default="triage")
    parser.add_argument("--cache-dir", default="", help="Receipt cache outside the source repository.")
    parser.add_argument("--no-cache", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        receipt = run_checked_build(
            repo=args.repo,
            root=args.root,
            steps=args.step,
            output_dir=args.output_dir,
            receipt_path=args.receipt_path,
            step_timeout_seconds=args.step_timeout,
            total_timeout_seconds=args.total_timeout,
            max_output_bytes=args.max_output_bytes,
            inspect_mode=args.inspect_mode,
            cache_dir=args.cache_dir,
            use_cache=not args.no_cache,
        )
    except CheckedBuildError as exc:
        raise SystemExit(f"checked build rejected: {exc}") from exc
    print(json.dumps({
        "receipt_path": receipt["receipt_path"],
        "status": receipt["status"],
        "build_status": receipt["build_status"],
        "closure_allowed": receipt["closure_allowed"],
        "closure": receipt["closure"],
        "cache": receipt["cache"],
        "combined_log": receipt["combined_log"],
        "output_dir": receipt["output_dir"],
        "triage": (receipt.get("inspection") or {}).get("triage"),
    }, indent=2, sort_keys=True))
    exit_code = receipt["build_status"]["exit_code"]
    if exit_code != 0:
        return int(exit_code) if isinstance(exit_code, int) else 2
    return 0 if receipt["closure_allowed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
