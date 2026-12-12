from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Optional, Tuple

JsonErrorHandler = Callable[[int, str, Exception], None]
NonDictHandler = Callable[[int, Any], None]


def iter_jsonl_lines(
    path: str | Path,
    *,
    encoding: str = "utf-8",
    errors: str = "replace",
) -> Iterator[Tuple[int, str]]:
    """Yield non-empty JSONL lines as (1-based line_number, stripped_line)."""
    file_path = Path(path)
    with file_path.open("r", encoding=encoding, errors=errors) as handle:
        for line_num, raw_line in enumerate(handle, 1):
            line = raw_line.strip()
            if not line:
                continue
            yield line_num, line


def iter_jsonl_objects(
    path: str | Path,
    *,
    encoding: str = "utf-8",
    errors: str = "replace",
    on_json_error: Optional[JsonErrorHandler] = None,
    require_dict: bool = False,
    on_non_dict: Optional[NonDictHandler] = None,
) -> Iterator[Tuple[int, Any]]:
    """
    Yield parsed JSONL objects as (line_number, obj) in a streaming manner.

    Invalid lines are skipped and reported through callbacks when provided.
    """
    for line_num, line in iter_jsonl_lines(path, encoding=encoding, errors=errors):
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            if on_json_error is not None:
                on_json_error(line_num, line, exc)
            continue
        if require_dict and not isinstance(obj, dict):
            if on_non_dict is not None:
                on_non_dict(line_num, obj)
            continue
        yield line_num, obj


def iter_jsonl_dicts(
    path: str | Path,
    *,
    encoding: str = "utf-8",
    errors: str = "replace",
    on_json_error: Optional[JsonErrorHandler] = None,
    on_non_dict: Optional[NonDictHandler] = None,
) -> Iterator[Tuple[int, Dict[str, Any]]]:
    """Yield only dict objects from JSONL in streaming mode."""
    for line_num, obj in iter_jsonl_objects(
        path,
        encoding=encoding,
        errors=errors,
        on_json_error=on_json_error,
        require_dict=True,
        on_non_dict=on_non_dict,
    ):
        yield line_num, obj
