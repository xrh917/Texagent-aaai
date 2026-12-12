from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping


PACKAGE_COMMENT_OUT_FORBIDDEN_REASON = "package_comment_out_injection_forbidden"

_USEPACKAGE_LINE_RE = re.compile(r"^\s*\\usepackage(?:\s*\[[^\]]*\])?\s*\{[^}]+\}")


def _active_usepackage_lines(text: Any) -> List[str]:
    lines: List[str] = []
    for raw_line in str(text or "").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("%"):
            continue
        if _USEPACKAGE_LINE_RE.match(stripped):
            lines.append(stripped)
    return lines


def _payload_has_active_usepackage(text: Any, package_line: str) -> bool:
    for raw_line in str(text or "").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("%"):
            continue
        if stripped == package_line:
            return True
    return False


def _payload_has_commented_usepackage(text: Any, package_line: str) -> bool:
    for raw_line in str(text or "").splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("%") and stripped.lstrip("%").strip() == package_line:
            return True
    return False


def is_package_comment_out_fault_spec(fault: Mapping[str, Any]) -> bool:
    """Return True for CR cases that disable a package by commenting/deleting it."""
    original_code = fault.get("original_code", "")
    injected_code = fault.get("injected_code", "")
    for package_line in _active_usepackage_lines(original_code):
        if _payload_has_active_usepackage(injected_code, package_line):
            continue
        if _payload_has_commented_usepackage(injected_code, package_line):
            return True
        return True
    return False


def cr_package_comment_out_fault_paths(case: Mapping[str, Any], *, base_path: str = "") -> List[str]:
    single = case.get("injected_fault_spec")
    paths: List[str] = []
    seen = set()
    if isinstance(single, Mapping) and single and is_package_comment_out_fault_spec(single):
        path = "injected_fault_spec.injected_code"
        if base_path:
            path = f"{base_path}.{path}"
        seen.add(path)
        paths.append(path)

    multi = case.get("injected_fault_specs")
    if isinstance(multi, list):
        for idx, item in enumerate(multi):
            if not isinstance(item, Mapping) or not item:
                continue
            if not is_package_comment_out_fault_spec(item):
                continue
            path = f"injected_fault_specs[{idx}].injected_code"
            if base_path:
                path = f"{base_path}.{path}"
            if path in seen:
                continue
            seen.add(path)
            paths.append(path)
    return paths
