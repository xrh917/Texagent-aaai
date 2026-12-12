#!/usr/bin/env python3
"""Report standalone submission-review runtime capabilities."""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from typing import Any


def check_environment() -> dict[str, Any]:
    python_ok = sys.version_info >= (3, 9)
    pyyaml_ok = importlib.util.find_spec("yaml") is not None
    commands = {
        name: shutil.which(name)
        for name in ("pdftotext", "pdftoppm", "latexmk", "pdflatex", "xelatex", "lualatex")
    }
    latex_engines = [
        name for name in ("latexmk", "pdflatex", "xelatex", "lualatex") if commands[name]
    ]
    unavailable = []
    if not commands["pdftotext"]:
        unavailable.append(
            {"module": "pdf_text", "reason": "pdftotext is not installed or not on PATH"}
        )
    if not commands["pdftoppm"]:
        unavailable.append(
            {"module": "rendered_layout", "reason": "pdftoppm is not installed or not on PATH"}
        )
    if not latex_engines:
        unavailable.append(
            {"module": "fresh_compile", "reason": "no supported LaTeX engine is on PATH"}
        )
    return {
        "status": "ready" if python_ok and pyyaml_ok else "missing_required_dependency",
        "required": {
            "python>=3.9": python_ok,
            "PyYAML": pyyaml_ok,
        },
        "optional_commands": commands,
        "available_latex_engines": latex_engines,
        "unavailable_modules": unavailable,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Check submission-review runtime dependencies.")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    args = parser.parse_args()
    report = check_environment()
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(f"status: {report['status']}")
        for name, available in report["required"].items():
            print(f"required {name}: {'available' if available else 'missing'}")
        for item in report["unavailable_modules"]:
            print(f"optional {item['module']}: unavailable ({item['reason']})")
    raise SystemExit(0 if report["status"] == "ready" else 1)


if __name__ == "__main__":
    main()
