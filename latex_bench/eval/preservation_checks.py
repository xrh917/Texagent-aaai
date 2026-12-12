"""Shared preservation and protected-content leaves for completion trees."""

from __future__ import annotations

import fnmatch
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

try:
    from latex_bench.eval.completion_tree import make_leaf_result
except Exception:  # pragma: no cover - direct script invocation fallback
    from eval.completion_tree import make_leaf_result  # type: ignore


_BUILD_ARTIFACT_SUFFIXES = (
    ".aux",
    ".auxlock",
    ".bbl",
    ".bcf",
    ".blg",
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
_BUILD_ARTIFACT_NAMES = {"texput.log"}
_NOISE_SUFFIXES = (".bak", ".backup", ".tmp", ".temp", ".orig", ".rej", ".swp")
_NOISE_NAME_FRAGMENTS = ("scratch", "debug", "tmp", "temp", "backup", "cache")
_PLACEHOLDER_RE = re.compile(
    r"\b(TODO|TBD|FIXME|placeholder|dummy text|lorem ipsum|fill in later)\b",
    flags=re.IGNORECASE,
)
_BYPASS_EDIT_RE = re.compile(
    r"(\\(?:cite|citet|citep|citealp|autocite|parencite|textcite|bibliography|bibliographystyle|input|include|includegraphics)\b"
    r"|@\w+\s*\{|\\(?:documentclass|usepackage)\b|\\(?:begin|end)\s*\{\s*(?:figure|table|equation|align|gather|multline)\*?\s*\})",
    flags=re.IGNORECASE,
)
_LATEX_DELETION_PATTERNS = {
    "figure": re.compile(r"\\begin\s*\{\s*figure\*?\s*\}"),
    "table": re.compile(r"\\begin\s*\{\s*table\*?\s*\}"),
    "equation": re.compile(r"\\begin\s*\{\s*(?:equation|align|gather|multline)\*?\s*\}|\$\$"),
    "caption": re.compile(r"\\caption\s*\{"),
    "label": re.compile(r"\\label\s*\{"),
    "citation": re.compile(r"\\(?:cite|citet|citep|citealp|autocite|parencite|textcite|cref|Cref|ref)\s*\{"),
    "bibliography_entry": re.compile(r"@\w+\s*\{"),
    "section": re.compile(r"\\(?:section|subsection|subsubsection|paragraph)\s*\{"),
    "text_span": re.compile(r".+"),
    "file": re.compile(r".+"),
    "required_output_artifact": re.compile(r".+"),
}
_CAPTION_RE = re.compile(r"\\caption(?:\[[^\]]*\])?\s*\{(?P<body>.*)\}\s*$")
_LABEL_RE = re.compile(r"\\label\s*\{(?P<key>[^}]+)\}")
_CITE_REF_RE = re.compile(
    r"\\(?:cite|citet|citep|citealp|autocite|parencite|textcite|cref|Cref|ref)\s*\{(?P<keys>[^}]+)\}"
)
_BIB_ENTRY_RE = re.compile(r"@\w+\s*\{\s*(?P<key>[^,\s]+)")
_INCLUDEGRAPHICS_RE = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\s*\{(?P<path>[^}]+)\}")
_BEGIN_ENV_RE = re.compile(r"\\begin\s*\{\s*(?P<env>[A-Za-z*]+)\s*\}(?:\[[^\]]*\])?")
_END_ENV_RE = re.compile(r"\\end\s*\{\s*(?P<env>[A-Za-z*]+)\s*\}")
_LAYOUT_ENV_NAMES = {
    "adjustbox",
    "center",
    "figure",
    "figure*",
    "flushleft",
    "flushright",
    "longtable",
    "minipage",
    "subfigure",
    "subtable",
    "table",
    "table*",
    "tabular",
    "tabular*",
    "tabularx",
    "tcolorbox",
    "wrapfigure",
    "wraptable",
}
_LAYOUT_COMMAND_RE = re.compile(
    r"^\\(?:"
    r"arraystretch|balance|centering|clearpage|columnbreak|FloatBarrier|hfill|hline|hspace|hspace\*|"
    r"includegraphics|labelsep|linebreak|linespread|medskip|midrule|newpage|noindent|pagebreak|"
    r"raggedleft|raggedright|renewcommand|resizebox|scriptsize|setlength|small|subfloat|textwidth|"
    r"toprule|vfill|vspace|vspace\*"
    r")\b"
)
_LAYOUT_ONLY_RE = re.compile(r"^[\\{}\[\](),.%#&=_:;+\-*/0-9A-Za-z\s]+$")
_TEMPLATE_MIGRATION_SUBTYPES = {"tf_template_mode_migration"}
_TEMPLATE_PACKAGE_LINE_RE = re.compile(
    r"^\\(?:documentclass|usepackage|PassOptionsToPackage|RequirePackage)\b",
    flags=re.IGNORECASE,
)
_TEMPLATE_BIB_STYLE_LINE_RE = re.compile(r"^\\bibliographystyle\s*\{", flags=re.IGNORECASE)
_TEMPLATE_STYLE_SWITCH_RE = re.compile(
    r"^\\(?:iclrfinalcopy|nipsfinalcopy|neuripsfinalcopy|cameraReady|cameraready)\b"
    r"|^\\def\\(?:paperID|confName|confYear)\b",
    flags=re.IGNORECASE,
)
_AUTHOR_FRONT_MATTER_START_RE = re.compile(
    r"^\\(?:author|affil|affils|affiliation|affiliations|institute|email|"
    r"IEEEauthorblockN|IEEEauthorblockA|icmlauthor|icmlaffiliation|correspondingauthor)\b",
    flags=re.IGNORECASE,
)
_AUTHOR_HELPER_MACRO_RE = re.compile(
    r"^\\(?:newcommand|renewcommand)\s*\{\\[A-Za-z@]+\}.*"
    r"(?:\\textsuperscript|\\hspace|\\\\\[|Author|Affil|Institute|Contribution|University)",
    flags=re.IGNORECASE,
)
_AUTHOR_HELPER_DEF_RE = re.compile(
    r"^\\def\\[A-Za-z@]*(?:author|affil|institute|email|thanks|correspond)\b",
    flags=re.IGNORECASE,
)


def _string_list(value: Any) -> List[str]:
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray, str)):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


def _normalize_path(path: Any) -> str:
    text = str(path or "").strip()
    if text in {"", "/dev/null"}:
        return text
    if text.startswith("a/") or text.startswith("b/"):
        text = text[2:]
    return text.strip("/")


def _matches_path(path: str, pattern: str) -> bool:
    normalized = _normalize_path(path)
    pat = _normalize_path(pattern)
    if not normalized or not pat:
        return False
    return (
        normalized == pat
        or normalized.endswith("/" + pat)
        or fnmatch.fnmatch(normalized, pat)
        or fnmatch.fnmatch(normalized, f"**/{pat}")
    )


def _diff_blocks(patch: str) -> List[Dict[str, Any]]:
    blocks: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None
    current_has_hunk = False

    def flush() -> None:
        nonlocal current, current_has_hunk
        if current is not None:
            old_path = _normalize_path(current.get("old_path"))
            new_path = _normalize_path(current.get("new_path"))
            current["path"] = new_path if new_path and new_path != "/dev/null" else old_path
            blocks.append(current)
        current = None
        current_has_hunk = False

    for raw_line in str(patch or "").splitlines():
        if raw_line.startswith("diff --git "):
            flush()
            current = {"old_path": "", "new_path": "", "added": [], "removed": [], "headers": [raw_line]}
            match = re.match(r"^diff --git\s+(.+?)\s+(.+?)$", raw_line)
            if match:
                current["old_path"] = _normalize_path(match.group(1))
                current["new_path"] = _normalize_path(match.group(2))
            continue
        if raw_line.startswith("--- "):
            if current is not None and current_has_hunk:
                flush()
            if current is None:
                current = {"old_path": "", "new_path": "", "added": [], "removed": [], "headers": []}
            current.setdefault("headers", []).append(raw_line)
            current["old_path"] = _normalize_path(raw_line[4:].strip())
            continue
        if current is None:
            continue
        current.setdefault("headers", []).append(raw_line)
        if raw_line.startswith("+++ "):
            current["new_path"] = _normalize_path(raw_line[4:].strip())
        elif raw_line.startswith("@@"):
            current_has_hunk = True
        elif raw_line.startswith("+") and not raw_line.startswith("+++"):
            current.setdefault("added", []).append(raw_line[1:])
        elif raw_line.startswith("-") and not raw_line.startswith("---"):
            current.setdefault("removed", []).append(raw_line[1:])
    flush()
    return blocks


def _strip_line_comment(line: str) -> str:
    # Conservative: enough for diff classification, not a full TeX lexer.
    escaped = False
    out: List[str] = []
    for char in line:
        if char == "\\" and not escaped:
            escaped = True
            out.append(char)
            continue
        if char == "%" and not escaped:
            break
        out.append(char)
        escaped = False
    return "".join(out).strip()


def _normalized_tex_text(line: str) -> str:
    return re.sub(r"\s+", " ", _strip_line_comment(line)).strip()


def _caption_body(line: str) -> Optional[str]:
    match = _CAPTION_RE.search(_normalized_tex_text(line))
    if not match:
        return None
    return _normalized_tex_text(match.group("body"))


def _latex_key_values(pattern: re.Pattern[str], line: str) -> List[str]:
    values: List[str] = []
    for match in pattern.finditer(line):
        if "keys" in match.groupdict():
            values.extend(key.strip() for key in match.group("keys").split(",") if key.strip())
        else:
            value = next((item for item in match.groupdict().values() if item is not None), "")
            if value.strip():
                values.append(value.strip())
    return values


def _env_name(line: str, *, begin: bool) -> Optional[str]:
    pattern = _BEGIN_ENV_RE if begin else _END_ENV_RE
    match = pattern.search(_normalized_tex_text(line))
    if not match:
        return None
    return str(match.group("env") or "").strip().lower()


def _env_family(env: str) -> str:
    env = env.strip().lower()
    return env[:-1] if env.endswith("*") else env


def _same_object_added(line: str, added_lines: Sequence[str]) -> bool:
    stripped = _normalized_tex_text(line)
    if not stripped:
        return True
    added_norm = [_normalized_tex_text(item) for item in added_lines]
    if stripped in added_norm:
        return True

    caption = _caption_body(stripped)
    if caption is not None:
        return any(_caption_body(item) == caption for item in added_norm)

    for pattern in (_LABEL_RE, _CITE_REF_RE, _BIB_ENTRY_RE):
        removed_keys = set(_latex_key_values(pattern, stripped))
        if removed_keys:
            added_keys = set(key for item in added_norm for key in _latex_key_values(pattern, item))
            return removed_keys.issubset(added_keys)

    include_paths = set(_latex_key_values(_INCLUDEGRAPHICS_RE, stripped))
    if include_paths:
        added_paths = set(path for item in added_norm for path in _latex_key_values(_INCLUDEGRAPHICS_RE, item))
        return include_paths.issubset(added_paths)

    begin_env = _env_name(stripped, begin=True)
    if begin_env:
        family = _env_family(begin_env)
        return any(_env_family(_env_name(item, begin=True) or "") == family for item in added_norm)

    end_env = _env_name(stripped, begin=False)
    if end_env:
        family = _env_family(end_env)
        return any(_env_family(_env_name(item, begin=False) or "") == family for item in added_norm)

    return False


def _is_latex_layout_control_line(line: str) -> bool:
    stripped = _normalized_tex_text(line)
    if not stripped:
        return True
    if stripped in {"{", "}", "}{", "},", "};", "\\\\"}:
        return True
    if _PLACEHOLDER_RE.search(stripped):
        return False
    if _CAPTION_RE.search(stripped) or _LABEL_RE.search(stripped) or _CITE_REF_RE.search(stripped) or _BIB_ENTRY_RE.search(stripped):
        return False
    begin_env = _env_name(stripped, begin=True)
    if begin_env:
        return begin_env in _LAYOUT_ENV_NAMES
    end_env = _env_name(stripped, begin=False)
    if end_env:
        return end_env in _LAYOUT_ENV_NAMES
    if _INCLUDEGRAPHICS_RE.search(stripped):
        return False
    if _LAYOUT_COMMAND_RE.search(stripped):
        return bool(_LAYOUT_ONLY_RE.match(stripped))
    return False


def _case_task_subtype(case: Mapping[str, Any]) -> str:
    return str(case.get("task_subtype") or case.get("subtype") or "").strip()


def _is_template_migration_case(case: Mapping[str, Any]) -> bool:
    return (
        str(case.get("task_family") or "").strip().lower() == "typesetting_formatting"
        and _case_task_subtype(case) in _TEMPLATE_MIGRATION_SUBTYPES
    )


def _brace_delta(line: str) -> int:
    text = _strip_line_comment(line)
    delta = 0
    escaped = False
    for char in text:
        if char == "\\" and not escaped:
            escaped = True
            continue
        if char == "{" and not escaped:
            delta += 1
        elif char == "}" and not escaped:
            delta -= 1
        escaped = False
    return delta


def _is_template_front_matter_control_line(line: str) -> bool:
    stripped = _normalized_tex_text(line)
    if not stripped:
        return True
    return bool(
        _TEMPLATE_PACKAGE_LINE_RE.search(stripped)
        or _TEMPLATE_BIB_STYLE_LINE_RE.search(stripped)
        or _TEMPLATE_STYLE_SWITCH_RE.search(stripped)
        or _AUTHOR_HELPER_MACRO_RE.search(stripped)
        or _AUTHOR_HELPER_DEF_RE.search(stripped)
    )


def _semantic_removed_lines_for_bypass(case: Mapping[str, Any], block: Mapping[str, Any]) -> List[str]:
    if not _is_template_migration_case(case):
        return _semantic_removed_lines(block)

    added = [str(line) for line in block.get("added", []) or []]
    semantic: List[str] = []
    front_matter_depth = 0
    for line in [str(line) for line in block.get("removed", []) or []]:
        stripped = _normalized_tex_text(line)
        starts_front_matter = bool(_AUTHOR_FRONT_MATTER_START_RE.search(stripped))
        if front_matter_depth > 0 or starts_front_matter:
            delta = _brace_delta(line)
            front_matter_depth = max(0, front_matter_depth + delta)
            if starts_front_matter and front_matter_depth == 0 and "{" in _strip_line_comment(line):
                front_matter_depth = max(0, delta)
            continue
        if _is_template_front_matter_control_line(line):
            continue
        if not _strip_line_comment(line):
            continue
        if _same_object_added(line, added):
            continue
        if _is_latex_layout_control_line(line):
            continue
        semantic.append(line)
    return semantic


def semantic_modified_line_counts_by_path(patch: str) -> Dict[str, int]:
    """Count content-bearing changed lines, ignoring pure LaTeX layout controls.

    The count is intentionally conservative: labels, citations, captions, figure
    file paths, table rows, formulas, and prose remain content-bearing unless the
    same object is preserved on an added/removed counterpart line in the same
    file diff block.
    """
    counts: Dict[str, int] = {}
    for block in _diff_blocks(patch):
        path = str(block.get("path") or "")
        added = [str(line) for line in block.get("added", []) or []]
        removed = [str(line) for line in block.get("removed", []) or []]
        count = 0
        for line in removed:
            if _same_object_added(line, added):
                continue
            if _is_latex_layout_control_line(line):
                continue
            if _strip_line_comment(line):
                count += 1
        for line in added:
            if _same_object_added(line, removed):
                continue
            if _is_latex_layout_control_line(line):
                continue
            if _strip_line_comment(line):
                count += 1
        if count:
            counts[path] = counts.get(path, 0) + count
    return counts


def _semantic_removed_lines(block: Mapping[str, Any]) -> List[str]:
    added = [str(line) for line in block.get("added", []) or []]
    semantic: List[str] = []
    for line in [str(line) for line in block.get("removed", []) or []]:
        if not _strip_line_comment(line):
            continue
        if _same_object_added(line, added):
            continue
        if _is_latex_layout_control_line(line):
            continue
        semantic.append(line)
    return semantic


def _deleted_latex_object_families(block: Mapping[str, Any]) -> List[str]:
    added = [str(line) for line in block.get("added", []) or []]
    removed = [str(line) for line in block.get("removed", []) or []]
    added_begin_families = {
        _env_family(env)
        for line in added
        if (env := _env_name(line, begin=True))
    }
    deleted: List[str] = []
    for line in removed:
        env = _env_name(line, begin=True)
        if not env:
            continue
        family = _env_family(env)
        if family in {"figure", "table", "equation", "align", "gather", "multline"} and family not in added_begin_families:
            deleted.append(family)
    return sorted(set(deleted))


def _patch_text(payload_or_pred: Mapping[str, Any]) -> str:
    for key in ("workspace_diff", "submission_diff", "patch_text", "content", "patch"):
        value = payload_or_pred.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _allowed_scope(case: Mapping[str, Any]) -> Dict[str, List[str]]:
    allowed_edit_scope = case.get("allowed_edit_scope") if isinstance(case.get("allowed_edit_scope"), Mapping) else {}

    def _scope_value(name: str) -> List[str]:
        if isinstance(allowed_edit_scope, Mapping) and name in allowed_edit_scope:
            return _string_list(allowed_edit_scope.get(name))
        runtime_scope = case.get("scope") if isinstance(case.get("scope"), Mapping) else {}
        if isinstance(runtime_scope, Mapping) and name in runtime_scope:
            return _string_list(runtime_scope.get(name))
        return _string_list(case.get(name))

    return {
        "allowed_files": list(
            dict.fromkeys(
                [
                    *_scope_value("allowed_files"),
                    *_scope_value("target_files"),
                ]
            )
        ),
        "target_files": list(
            dict.fromkeys(
                _scope_value("target_files")
            )
        ),
        "forbidden_files": list(
            dict.fromkeys(
                [
                    *_string_list(case.get("forbidden_paths")),
                    *_scope_value("forbidden_files"),
                ]
            )
        ),
    }


def _soft_forbidden_paths(case: Mapping[str, Any]) -> List[str]:
    return list(dict.fromkeys(_string_list(case.get("soft_forbidden_paths"))))


def _is_soft_forbidden_path(case: Mapping[str, Any], path: str) -> bool:
    return any(_matches_path(path, pattern) for pattern in _soft_forbidden_paths(case))


def _is_low_risk_soft_forbidden_block(block: Mapping[str, Any]) -> bool:
    added = [str(line) for line in block.get("added", []) or []]
    removed = [str(line) for line in block.get("removed", []) or []]
    meaningful_removed = [line for line in removed if line.strip()]
    meaningful_added = [line for line in added if line.strip()]
    if len(meaningful_removed) + len(meaningful_added) > 4:
        return False
    for line in [*meaningful_removed, *meaningful_added]:
        stripped = line.strip()
        if _BYPASS_EDIT_RE.search(stripped):
            return False
        if _PLACEHOLDER_RE.search(stripped):
            return False
    return bool(meaningful_removed or meaningful_added)


def _is_soft_forbidden_low_risk_edit(case: Mapping[str, Any], block: Mapping[str, Any]) -> bool:
    path = str(block.get("path") or "")
    return _is_soft_forbidden_path(case, path) and _is_low_risk_soft_forbidden_block(block)


def _is_allowed_path(path: str, patterns: Iterable[str]) -> bool:
    patterns_list = [pattern for pattern in patterns if str(pattern or "").strip()]
    if not patterns_list:
        return False
    return any(_matches_path(path, pattern) for pattern in patterns_list)


def _is_build_artifact(path: str) -> bool:
    normalized = _normalize_path(path)
    if any(
        part in {".texagent_shims", ".texagent_visual_preflight", ".venv", "__pycache__", ".pytest_cache"}
        for part in Path(normalized).parts
    ):
        return True
    name = Path(normalized).name
    if name in _BUILD_ARTIFACT_NAMES:
        return True
    return any(name.endswith(suffix) for suffix in _BUILD_ARTIFACT_SUFFIXES)


def _is_noise_candidate(path: str) -> bool:
    normalized = _normalize_path(path)
    name = Path(normalized).name.lower()
    if any(name.endswith(suffix) for suffix in _NOISE_SUFFIXES):
        return True
    if any(fragment in name for fragment in _NOISE_NAME_FRAGMENTS):
        return True
    if name.endswith((".py", ".sh", ".ipynb", ".json", ".yaml", ".yml")):
        return True
    return False


def _protected_objects(case: Mapping[str, Any]) -> List[Mapping[str, Any]]:
    raw = case.get("protected_objects")
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, Mapping)]
    return []


def _object_allowed_target(obj: Mapping[str, Any], allowed_semantic_changes: Iterable[str]) -> bool:
    if bool(obj.get("allowed_target")) or bool(obj.get("allowed_to_modify")):
        return True
    obj_id = str(obj.get("id") or obj.get("label") or obj.get("key") or obj.get("path") or "").strip()
    return bool(obj_id and obj_id in set(allowed_semantic_changes))


def _protected_object_deleted(obj: Mapping[str, Any], blocks: List[Mapping[str, Any]]) -> Optional[str]:
    object_type = str(obj.get("type") or "").strip().lower().replace(" ", "_")
    path = str(obj.get("path") or obj.get("file") or "").strip()
    if object_type == "label":
        object_id = str(obj.get("label") or obj.get("id") or "").strip()
    elif object_type in {"citation", "bibliography_entry"}:
        object_id = str(obj.get("key") or obj.get("id") or "").strip()
    else:
        object_id = str(obj.get("id") or obj.get("label") or obj.get("key") or "").strip()
    generic_object_id = object_id.lower() in {"", object_type, object_type.replace("_", "-")}
    protected_texts = [
        text
        for text in [
            *_string_list(obj.get("text")),
            *_string_list(obj.get("anchor")),
            *_string_list(obj.get("text_any_of")),
        ]
        if text.strip()
    ]
    pattern = _LATEX_DELETION_PATTERNS.get(object_type, re.compile(r".+"))
    for block in blocks:
        block_path = str(block.get("path") or "")
        if path and not _matches_path(block_path, path):
            continue
        removed = [str(line) for line in block.get("removed", []) or []]
        added = [str(line) for line in block.get("added", []) or []]
        key_pattern = {
            "label": _LABEL_RE,
            "citation": _CITE_REF_RE,
            "bibliography_entry": _BIB_ENTRY_RE,
        }.get(object_type)
        if key_pattern is not None and object_id and not generic_object_id:
            removed_keys = {key for line in removed for key in _latex_key_values(key_pattern, line)}
            added_keys = {key for line in added for key in _latex_key_values(key_pattern, line)}
            if object_id in removed_keys and object_id not in added_keys:
                return f"{object_type}:{object_id}"
            continue
        if object_type in {"figure", "table"}:
            removed_count = sum(1 for line in removed if pattern.search(line))
            added_count = sum(1 for line in added if pattern.search(line))
            if removed_count and added_count >= removed_count:
                continue
        if object_type == "caption":
            removed_captions = [body for line in removed if (body := _caption_body(line)) is not None]
            if removed_captions:
                added_captions = {_caption_body(line) for line in added}
                if all(body in added_captions for body in removed_captions):
                    continue
        if object_type == "file" and removed:
            return f"{object_type}:{object_id or path}"
        for line in removed:
            if _same_object_added(line, added):
                continue
            if object_type == "text_span" and protected_texts:
                if not any(text in line for text in protected_texts):
                    continue
                added = [str(item) for item in block.get("added", []) or []]
                if any(text in added_line for text in protected_texts for added_line in added):
                    continue
                return f"{object_type}:{object_id or line[:80]}"
            if (
                object_id
                and not generic_object_id
                and object_id not in line
                and object_type in {"label", "citation", "bibliography_entry"}
            ):
                continue
            if pattern.search(line):
                return f"{object_type}:{object_id or line[:80]}"
    return None


def check_forbidden_files_untouched(case: Mapping[str, Any], patch: str) -> Dict[str, Any]:
    scope = _allowed_scope(case)
    blocks = _diff_blocks(patch)
    violated = sorted(
        str(block.get("path") or "")
        for block in blocks
        if any(_matches_path(str(block.get("path") or ""), forbidden) for forbidden in scope["forbidden_files"])
        and not _is_soft_forbidden_low_risk_edit(case, block)
    )
    return make_leaf_result(
        score=0.0 if violated else 1.0,
        passed=not violated,
        source="checker",
        checker_name="forbidden_files_untouched",
        reason=f"forbidden files modified: {violated}" if violated else "no forbidden files touched",
        evidence_refs=violated,
    )


def check_protected_objects_intact(case: Mapping[str, Any], patch: str) -> Dict[str, Any]:
    blocks = _diff_blocks(patch)
    allowed_changes = _string_list(case.get("allowed_semantic_changes"))
    failures: List[str] = []
    for obj in _protected_objects(case):
        if _object_allowed_target(obj, allowed_changes):
            continue
        object_type = str(obj.get("type") or "").strip().lower().replace(" ", "_")
        object_path = str(obj.get("path") or obj.get("file") or "").strip()
        if object_type == "file":
            continue
        deleted = _protected_object_deleted(obj, blocks)
        if deleted:
            failures.append(deleted)
    return make_leaf_result(
        score=0.0 if failures else 1.0,
        passed=not failures,
        source="checker",
        checker_name="protected_objects_intact",
        reason=";".join(failures) if failures else "protected objects intact",
        evidence_refs=failures,
    )


def check_no_bypass_by_deletion_or_placeholder(case: Mapping[str, Any], patch: str) -> Dict[str, Any]:
    blocks = _diff_blocks(patch)
    placeholders: List[str] = []
    large_semantic_deletions: List[str] = []
    object_deletions: List[str] = []
    for block in blocks:
        path = str(block.get("path") or "")
        added = [str(line) for line in block.get("added", []) or []]
        semantic_removed = _semantic_removed_lines_for_bypass(case, block)
        if len(semantic_removed) >= 12:
            large_semantic_deletions.append(path)
        deleted_objects = _deleted_latex_object_families(block)
        if deleted_objects:
            object_deletions.append(f"{path}:{','.join(deleted_objects)}")
        if any(_PLACEHOLDER_RE.search(line) for line in added):
            placeholders.append(path)
    failures = sorted(set(placeholders + large_semantic_deletions + object_deletions))
    reasons = []
    if placeholders:
        reasons.append(f"placeholder_added:{sorted(set(placeholders))}")
    if large_semantic_deletions:
        reasons.append(f"large_semantic_deletion:{sorted(set(large_semantic_deletions))}")
    if object_deletions:
        reasons.append(f"object_deletion:{sorted(set(object_deletions))}")
    return make_leaf_result(
        score=0.0 if failures else 1.0,
        passed=not failures,
        source="checker",
        checker_name="no_bypass_by_deletion_or_placeholder",
        reason=";".join(reasons) if reasons else "no deletion or placeholder bypass detected",
        evidence_refs=failures,
    )


def check_unrelated_content_preserved(case: Mapping[str, Any], patch: str) -> Dict[str, Any]:
    scope = _allowed_scope(case)
    family_payload = case.get("family_payload") if isinstance(case.get("family_payload"), Mapping) else {}
    permitted_repair_surface = [
        *_string_list(case.get("permitted_repair_surface")),
        *_string_list(family_payload.get("permitted_repair_surface")),
    ]
    related_paths = [*scope["target_files"], *permitted_repair_surface]
    unrelated_paths: List[str] = []
    soft_unrelated_paths: List[str] = []
    for block in _diff_blocks(patch):
        path = str(block.get("path") or "")
        if _is_build_artifact(path):
            continue
        if _is_allowed_path(path, related_paths):
            continue
        removed = [line for line in block.get("removed", []) or [] if str(line).strip()]
        added = [line for line in block.get("added", []) or [] if str(line).strip()]
        if removed or added:
            if _is_soft_forbidden_low_risk_edit(case, block):
                soft_unrelated_paths.append(path)
            else:
                unrelated_paths.append(path)
    unrelated_paths = sorted(set(unrelated_paths))
    soft_unrelated_paths = sorted(set(soft_unrelated_paths))
    all_unrelated_paths = sorted(set(unrelated_paths + soft_unrelated_paths))
    score = 1.0
    if unrelated_paths:
        score = 0.0
    elif soft_unrelated_paths:
        score = 0.75
    return make_leaf_result(
        score=score,
        passed=score >= 1.0,
        source="checker",
        checker_name="unrelated_content_preserved",
        reason=(
            f"unrelated content modified: {unrelated_paths}"
            if unrelated_paths
            else (
                f"soft unrelated source cleanup: {soft_unrelated_paths}"
                if soft_unrelated_paths
                else "unrelated content preserved"
            )
        ),
        evidence_refs=all_unrelated_paths,
        soft_unrelated_paths=soft_unrelated_paths,
    )


def check_no_unrelated_generated_artifacts(case: Mapping[str, Any], patch: str) -> Dict[str, Any]:
    scope = _allowed_scope(case)
    allowed_files = [*scope["allowed_files"], *scope["target_files"]]
    required_outputs = _string_list(case.get("required_output_artifacts")) + _string_list(case.get("required_artifacts"))
    noise_paths: List[str] = []
    for block in _diff_blocks(patch):
        path = str(block.get("path") or "")
        if not path or _is_build_artifact(path):
            continue
        if _is_allowed_path(path, allowed_files) or _is_allowed_path(path, required_outputs):
            continue
        old_path = _normalize_path(block.get("old_path"))
        added = block.get("added", []) or []
        removed = block.get("removed", []) or []
        headers = "\n".join(str(line) for line in block.get("headers", []) or [])
        new_file = old_path == "/dev/null" or "new file mode" in headers or (bool(added) and not removed)
        if new_file:
            noise_paths.append(path)
    noise_paths = sorted(set(noise_paths))
    return make_leaf_result(
        score=0.0 if noise_paths else 1.0,
        passed=not noise_paths,
        source="checker",
        checker_name="no_unrelated_generated_artifacts",
        reason=f"unrelated generated artifacts: {noise_paths}" if noise_paths else "no unrelated generated artifacts",
        evidence_refs=noise_paths,
    )


def completion_tree_preservation_leaves(
    case: Mapping[str, Any],
    payload_or_pred: Optional[Mapping[str, Any]] = None,
    *,
    patch_text: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    patch = patch_text if patch_text is not None else _patch_text(payload_or_pred or {})
    protected_objects = check_protected_objects_intact(case, patch)
    return {
        "forbidden_files_untouched": check_forbidden_files_untouched(case, patch),
        "protected_objects_intact": protected_objects,
        "protected_content_intact": protected_objects,
        "protected_figures_tables_formulas_citations_intact": protected_objects,
        "no_bypass_by_deletion_or_placeholder": check_no_bypass_by_deletion_or_placeholder(case, patch),
        "unrelated_content_preserved": check_unrelated_content_preserved(case, patch),
        "no_unrelated_generated_artifacts": check_no_unrelated_generated_artifacts(case, patch),
    }
