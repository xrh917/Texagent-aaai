"""Portable runtime checks for the public evaluator package.

The internal TexAgent runner re-executes evaluators inside a pinned toolchain.
The public release instead runs in the caller's environment and documents its
Python and TeX dependencies explicitly.
"""

from __future__ import annotations

import sys


class RuntimeEnvironmentError(RuntimeError):
    """Raised when the public runtime cannot execute an evaluator."""


def ensure_runtime_role(role: str) -> None:
    """Validate the portable evaluator runtime without re-executing Python."""

    if role != "evaluator":
        raise RuntimeEnvironmentError(f"unsupported public runtime role: {role}")
    if sys.version_info < (3, 10):
        raise RuntimeEnvironmentError("Python 3.10 or newer is required")
