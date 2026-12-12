#!/usr/bin/env python3
"""Discover compiled paper artifacts without invoking any repair workflow."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any


def _collect(root: Path, suffixes: tuple[str, ...]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in suffixes:
            continue
        stat = path.stat()
        entries.append(
            {
                "path": str(path),
                "size_bytes": stat.st_size,
                "modified_epoch": stat.st_mtime,
            }
        )
    entries.sort(key=lambda item: (item["modified_epoch"], item["size_bytes"]), reverse=True)
    return entries


def _render_pdf_pages(pdf_path: Path, output_dir: Path, max_pages: int, dpi: int) -> list[str]:
    if shutil.which("pdftoppm") is None:
        raise RuntimeError("pdftoppm is required to render PDF pages")
    output_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "pdftoppm",
            "-png",
            "-r",
            str(dpi),
            "-f",
            "1",
            "-l",
            str(max_pages),
            str(pdf_path),
            str(output_dir / "page"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return [str(path) for path in sorted(output_dir.glob("page-*.png"))]


def discover_compile_artifacts(
    root: Path,
    limit: int = 10,
    render_pages: int = 0,
    render_dpi: int = 144,
    render_dir: Path | None = None,
) -> dict[str, Any]:
    root = root.resolve()
    manifest: dict[str, Any] = {
        "root": str(root),
        "pdf_candidates": _collect(root, (".pdf",))[:limit],
        "log_candidates": _collect(root, (".log", ".blg"))[:limit],
        "tex_candidates": _collect(root, (".tex",))[:limit],
    }
    if render_pages > 0 and manifest["pdf_candidates"]:
        pdf_path = Path(manifest["pdf_candidates"][0]["path"])
        target = render_dir.resolve() if render_dir else root / ".compile_artifacts" / "pages"
        manifest["rendered_pages"] = _render_pdf_pages(
            pdf_path, target, render_pages, render_dpi
        )
        manifest["rendered_from_pdf"] = str(pdf_path)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Discover LaTeX compile artifacts.")
    parser.add_argument("--root", required=True)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--render-pages", type=int, default=0)
    parser.add_argument("--render-dpi", type=int, default=144)
    parser.add_argument("--render-dir")
    parser.add_argument("--output-json")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    if not root.exists():
        raise SystemExit(f"Root does not exist: {root}")
    manifest = discover_compile_artifacts(
        root,
        limit=args.limit,
        render_pages=args.render_pages,
        render_dpi=args.render_dpi,
        render_dir=Path(args.render_dir).resolve() if args.render_dir else None,
    )
    payload = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    if args.output_json:
        output = Path(args.output_json).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
