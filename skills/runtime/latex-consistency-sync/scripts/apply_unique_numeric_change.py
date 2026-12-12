#!/usr/bin/env python3
"""Apply one unique numeric/version literal change and verify its ledger."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


SOURCE_SUFFIXES = {
    ".bib",
    ".cfg",
    ".cls",
    ".def",
    ".ltx",
    ".md",
    ".sty",
    ".tex",
    ".txt",
}


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=False,
        capture_output=True,
    )


def _tracked_source_files(repo: Path) -> list[Path]:
    result = _git(repo, "ls-files", "-z")
    if result.returncode != 0:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace").strip())
    paths = []
    for raw in result.stdout.split(b"\0"):
        if not raw:
            continue
        relative = Path(raw.decode("utf-8"))
        if relative.suffix.lower() in SOURCE_SUFFIXES:
            paths.append(relative)
    return paths


def _inside(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
    except ValueError:
        return False
    return True


def apply_unique_change(args: argparse.Namespace) -> dict[str, object]:
    repo = args.repo_root.resolve(strict=True)
    ledger = args.ledger.resolve()
    verifier = Path(__file__).resolve().with_name("verify_carrier_ledger.py")

    if not (repo / ".git").exists():
        raise ValueError("repo root must be a Git worktree")
    if not args.old or not args.new or args.old == args.new:
        raise ValueError("old and new must be distinct non-empty literals")
    if _inside(ledger, repo):
        raise ValueError("ledger must be outside the repository")
    if ledger.exists():
        raise ValueError(f"refusing to overwrite existing ledger: {ledger}")
    if not verifier.is_file():
        raise ValueError(f"verifier is missing: {verifier}")

    dirty = _git(repo, "diff", "--quiet", "HEAD", "--")
    if dirty.returncode != 0:
        raise ValueError("fast lane requires no pre-existing tracked source diff")

    source_files = _tracked_source_files(repo)
    matches: list[tuple[Path, int]] = []
    for relative in source_files:
        try:
            content = (repo / relative).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        count = content.count(args.old)
        if count:
            matches.append((relative, count))

    total = sum(count for _, count in matches)
    if total != 1:
        locations = ", ".join(f"{path}:{count}" for path, count in matches) or "none"
        raise ValueError(
            f"unique fast lane requires exactly one tracked source occurrence; found {total} ({locations})"
        )

    relative = matches[0][0]
    target = repo / relative
    original = target.read_text(encoding="utf-8")
    updated = original.replace(args.old, args.new, 1)
    payload = {
        "mode": "numeric",
        "search_complete": True,
        "closure_complete": True,
        "scope_basis": {
            "anchor": args.anchor,
            "requested_carriers": ["numeric_fact"],
            "basis": "single tracked-source literal occurrence",
        },
        "fact": {
            "old": args.old,
            "new": args.new,
            "owner": args.owner,
            "predicate": args.predicate,
        },
        "searched_paths": [relative.as_posix()],
        "scan": {
            "scope": "tracked LaTeX source files",
            "files_scanned": len(source_files),
            "literal_occurrences": 1,
        },
        "rows": [
            {
                "path": relative.as_posix(),
                "anchor": args.anchor,
                "fact_match": "same_owner_predicate",
                "scope": "in_scope",
                "decision": "update",
                "edit_style": "exact_fragment",
                "old_fragment": args.old,
                "new_fragment": args.new,
                "planned_edit": "apply the explicit unique literal transition",
            }
        ],
    }

    try:
        target.write_text(updated, encoding="utf-8")
        ledger.parent.mkdir(parents=True, exist_ok=True)
        ledger.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        verified = subprocess.run(
            [
                sys.executable,
                str(verifier),
                "--repo-root",
                str(repo),
                "--ledger",
                str(ledger),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if verified.returncode != 0:
            raise RuntimeError((verified.stdout + verified.stderr).strip())
    except Exception:
        target.write_text(original, encoding="utf-8")
        ledger.unlink(missing_ok=True)
        raise

    return {
        "status": "verified",
        "path": relative.as_posix(),
        "occurrences": 1,
        "ledger": str(ledger),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--old", required=True)
    parser.add_argument("--new", required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--predicate", required=True)
    parser.add_argument("--anchor", required=True)
    parser.add_argument("--ledger", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = apply_unique_change(args)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
