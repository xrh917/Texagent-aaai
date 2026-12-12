"""Load and validate TexAgent task subtype specifications.

The YAML files in this package are the single source of truth for subtype
identity, natural-language specification, minimal critical rules, judge mode,
and required checker names. Evaluators resolve those checker names to callable
pipelines; authoring gates use the same registry to fail fast before publishing
invalid case contracts.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

import yaml


VALID_FAMILIES = {
    "compilation_repair",
    "constrained_editing",
    "content_generation",
    "global_consistency_sync",
    "project_understanding",
    "typesetting_formatting",
}
VALID_LEVELS = {"L1", "L2", "L3"}
VALID_JUDGE_MODES = {"script", "script+llm"}


@dataclass(frozen=True)
class CriticalRule:
    id: str
    levels: tuple[str, ...]
    expr: str
    on_fail: str


@dataclass(frozen=True)
class SubtypeSpec:
    id: str
    family: str
    levels: tuple[str, ...]
    judge_mode: str
    required_checkers: tuple[str, ...]
    spec_text: str
    critical_rules: tuple[CriticalRule, ...]
    completion_tree_id: Optional[str] = None


class SubtypeRegistry:
    def __init__(
        self,
        specs: Iterable[SubtypeSpec],
        completion_tree_profiles_by_family: Optional[Mapping[str, Mapping[str, str]]] = None,
    ):
        self._by_id: Dict[str, SubtypeSpec] = {}
        self._by_family: Dict[str, Dict[str, SubtypeSpec]] = {family: {} for family in VALID_FAMILIES}
        self._completion_tree_profiles_by_family: Dict[str, Dict[str, str]] = {
            family: dict((completion_tree_profiles_by_family or {}).get(family, {}))
            for family in VALID_FAMILIES
        }
        for spec in specs:
            if spec.id in self._by_id:
                raise ValueError(f"duplicate_subtype_id:{spec.id}")
            self._by_id[spec.id] = spec
            self._by_family.setdefault(spec.family, {})[spec.id] = spec

    @property
    def families(self) -> Mapping[str, Mapping[str, SubtypeSpec]]:
        return self._by_family

    @property
    def by_id(self) -> Mapping[str, SubtypeSpec]:
        return self._by_id

    def by_family(self, family: str) -> Mapping[str, SubtypeSpec]:
        return self._by_family.get(str(family or "").strip(), {})

    def completion_tree_profiles(self, family: str) -> Mapping[str, str]:
        return self._completion_tree_profiles_by_family.get(str(family or "").strip(), {})

    def get(self, subtype_id: str) -> Optional[SubtypeSpec]:
        return self._by_id.get(str(subtype_id or "").strip())

    def require(self, subtype_id: str) -> SubtypeSpec:
        spec = self.get(subtype_id)
        if spec is None:
            raise KeyError(f"unknown_subtype:{subtype_id}")
        return spec


def _as_nonempty_str(value: Any, path: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"subtype_schema_error:{path}:required_string")
    return text


def _as_nonempty_str_list(value: Any, path: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ValueError(f"subtype_schema_error:{path}:required_list")
    out = tuple(str(item or "").strip() for item in value if str(item or "").strip())
    if not out:
        raise ValueError(f"subtype_schema_error:{path}:empty_list")
    return out


def _parse_critical_rule(raw: Any, path: str) -> CriticalRule:
    if not isinstance(raw, Mapping):
        raise ValueError(f"subtype_schema_error:{path}:required_object")
    levels = _as_nonempty_str_list(raw.get("levels"), f"{path}.levels")
    invalid_levels = sorted(set(levels) - VALID_LEVELS)
    if invalid_levels:
        raise ValueError(f"subtype_schema_error:{path}.levels:invalid:{invalid_levels}")
    return CriticalRule(
        id=_as_nonempty_str(raw.get("id"), f"{path}.id"),
        levels=levels,
        expr=_as_nonempty_str(raw.get("expr"), f"{path}.expr"),
        on_fail=_as_nonempty_str(raw.get("on_fail"), f"{path}.on_fail"),
    )


def _parse_subtype(raw: Any, *, family: str, path: str) -> SubtypeSpec:
    if not isinstance(raw, Mapping):
        raise ValueError(f"subtype_schema_error:{path}:required_object")
    subtype_id = _as_nonempty_str(raw.get("id"), f"{path}.id")
    subtype_family = _as_nonempty_str(raw.get("family", family), f"{path}.family")
    if subtype_family != family:
        raise ValueError(f"subtype_schema_error:{path}.family:expected_{family}_got_{subtype_family}")
    levels = _as_nonempty_str_list(raw.get("levels"), f"{path}.levels")
    invalid_levels = sorted(set(levels) - VALID_LEVELS)
    if invalid_levels:
        raise ValueError(f"subtype_schema_error:{path}.levels:invalid:{invalid_levels}")
    judge_mode = _as_nonempty_str(raw.get("judge_mode"), f"{path}.judge_mode")
    if judge_mode not in VALID_JUDGE_MODES:
        raise ValueError(f"subtype_schema_error:{path}.judge_mode:invalid:{judge_mode}")
    required_checkers = _as_nonempty_str_list(raw.get("required_checkers"), f"{path}.required_checkers")
    spec_text = _as_nonempty_str(raw.get("spec_text"), f"{path}.spec_text")
    for marker in ("[任务定义]", "[边界]", "[难点]", "[造题规则]", "[评测规则]"):
        if marker not in spec_text:
            raise ValueError(f"subtype_schema_error:{path}.spec_text:missing_marker:{marker}")
    critical_raw = raw.get("critical_rules")
    if not isinstance(critical_raw, list) or not critical_raw:
        raise ValueError(f"subtype_schema_error:{path}.critical_rules:required_nonempty_list")
    critical_rules = tuple(
        _parse_critical_rule(item, f"{path}.critical_rules[{idx}]")
        for idx, item in enumerate(critical_raw)
    )
    completion_tree_id_raw = raw.get("completion_tree_id")
    completion_tree_id = str(completion_tree_id_raw or "").strip() or None
    return SubtypeSpec(
        id=subtype_id,
        family=subtype_family,
        levels=levels,
        judge_mode=judge_mode,
        required_checkers=required_checkers,
        spec_text=spec_text,
        critical_rules=critical_rules,
        completion_tree_id=completion_tree_id,
    )


def _parse_completion_tree_profiles(raw: Any, *, family: str, path: str) -> Dict[str, str]:
    if raw in (None, ""):
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"subtype_schema_error:{path}:required_object")
    profiles: Dict[str, str] = {}
    for key, value in raw.items():
        profile = str(key or "").strip()
        tree_id = str(value or "").strip()
        if not profile or not tree_id:
            raise ValueError(f"subtype_schema_error:{path}.{profile or '<empty>'}:required_nonempty_mapping")
        profiles[profile] = tree_id
    return profiles


def _default_config_dir() -> Path:
    return Path(__file__).resolve().parent


@lru_cache(maxsize=8)
def load_subtype_registry(config_dir: Optional[str] = None) -> SubtypeRegistry:
    base = Path(config_dir) if config_dir else _default_config_dir()
    specs: List[SubtypeSpec] = []
    completion_tree_profiles_by_family: Dict[str, Dict[str, str]] = {}
    for family in sorted(VALID_FAMILIES):
        path = base / f"{family}.yaml"
        if not path.exists():
            raise FileNotFoundError(f"missing_subtype_config:{path}")
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(payload, Mapping):
            raise ValueError(f"subtype_schema_error:{path}:root_required_object")
        declared_family = _as_nonempty_str(payload.get("family"), f"{path}.family")
        if declared_family != family:
            raise ValueError(f"subtype_schema_error:{path}.family:expected_{family}_got_{declared_family}")
        default_completion_tree_id = str(payload.get("completion_tree_id") or "").strip() or None
        completion_tree_profiles_by_family[family] = _parse_completion_tree_profiles(
            payload.get("completion_tree_profiles"),
            family=family,
            path=f"{path}.completion_tree_profiles",
        )
        raw_subtypes = payload.get("subtypes")
        if not isinstance(raw_subtypes, list) or not raw_subtypes:
            raise ValueError(f"subtype_schema_error:{path}.subtypes:required_nonempty_list")
        for idx, raw in enumerate(raw_subtypes):
            if default_completion_tree_id and isinstance(raw, Mapping) and not raw.get("completion_tree_id"):
                raw = dict(raw)
                raw["completion_tree_id"] = default_completion_tree_id
            specs.append(_parse_subtype(raw, family=family, path=f"{path}.subtypes[{idx}]"))
    return SubtypeRegistry(specs, completion_tree_profiles_by_family)


def primary_subtype(case: Mapping[str, Any]) -> str:
    value = case.get("primary_subtype")
    if value is None or not str(value).strip():
        value = case.get("task_subtype")
    return str(value or "").strip()


def task_subtypes(case: Mapping[str, Any]) -> List[str]:
    raw = case.get("task_subtypes")
    out: List[str] = []
    if isinstance(raw, list):
        out.extend(str(item or "").strip() for item in raw if str(item or "").strip())
    primary = primary_subtype(case)
    if primary and primary not in out:
        out.insert(0, primary)
    legacy = str(case.get("task_subtype", "") or "").strip()
    if legacy and legacy not in out:
        out.append(legacy)
    return out
