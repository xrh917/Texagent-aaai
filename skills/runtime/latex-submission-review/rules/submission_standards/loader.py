"""Load and validate source-backed academic submission standard assets."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping

import yaml

from .schema import SourceRef, SubmissionRule, SubmissionStandardPack, SubmissionStandardRegistry


def _default_config_dir() -> Path:
    return Path(__file__).resolve().parent


def _load_yaml(path: Path) -> Mapping[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, Mapping):
        raise ValueError(f"submission_standards_schema_error:{path}:root_required_object")
    return payload


def _as_str(value: Any, path: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"submission_standards_schema_error:{path}:required_string")
    return text


def _as_str_list(value: Any, path: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ValueError(f"submission_standards_schema_error:{path}:required_list")
    out = tuple(str(item or "").strip() for item in value if str(item or "").strip())
    if not out:
        raise ValueError(f"submission_standards_schema_error:{path}:empty_list")
    return out


def _parse_taxonomy(base: Path) -> Dict[str, Dict[str, str]]:
    payload = _load_yaml(base / "rule_taxonomy.yaml")
    taxonomy: Dict[str, Dict[str, str]] = {}
    for key in ("layers", "severities", "checker_kinds", "evidence_types", "rule_statuses"):
        raw = payload.get(key)
        if not isinstance(raw, Mapping) or not raw:
            raise ValueError(f"submission_standards_schema_error:rule_taxonomy.{key}:required_object")
        taxonomy[key] = {str(k): str(v) for k, v in raw.items()}
    return taxonomy


def _parse_sources(base: Path) -> Dict[str, SourceRef]:
    payload = _load_yaml(base / "sources.yaml")
    raw_sources = payload.get("sources")
    if not isinstance(raw_sources, Mapping) or not raw_sources:
        raise ValueError("submission_standards_schema_error:sources:required_object")
    sources: Dict[str, SourceRef] = {}
    for source_id, raw in raw_sources.items():
        if not isinstance(raw, Mapping):
            raise ValueError(f"submission_standards_schema_error:sources.{source_id}:required_object")
        sid = _as_str(source_id, f"sources.{source_id}")
        sources[sid] = SourceRef(
            source_id=sid,
            title=_as_str(raw.get("title"), f"sources.{sid}.title"),
            url=_as_str(raw.get("url"), f"sources.{sid}.url"),
            authority=_as_str(raw.get("authority"), f"sources.{sid}.authority"),
            retrieved_at=_as_str(raw.get("retrieved_at"), f"sources.{sid}.retrieved_at"),
            notes=str(raw.get("notes") or "").strip(),
        )
    return sources


def _parse_rule(
    raw: Any,
    *,
    path: str,
    taxonomy: Mapping[str, Mapping[str, str]],
    allowed_source_ids: set[str],
) -> SubmissionRule:
    if not isinstance(raw, Mapping):
        raise ValueError(f"submission_standards_schema_error:{path}:required_object")
    rule_id = _as_str(raw.get("rule_id"), f"{path}.rule_id")
    layer = _as_str(raw.get("layer"), f"{path}.layer")
    if layer not in taxonomy["layers"]:
        raise ValueError(f"submission_standards_schema_error:{path}.layer:invalid:{layer}")
    severity = _as_str(raw.get("severity"), f"{path}.severity")
    if severity not in taxonomy["severities"]:
        raise ValueError(f"submission_standards_schema_error:{path}.severity:invalid:{severity}")
    checker_kind = _as_str(raw.get("checker_kind"), f"{path}.checker_kind")
    if checker_kind not in taxonomy["checker_kinds"]:
        raise ValueError(f"submission_standards_schema_error:{path}.checker_kind:invalid:{checker_kind}")
    evidence = _as_str_list(raw.get("evidence"), f"{path}.evidence")
    invalid_evidence = sorted(set(evidence) - set(taxonomy["evidence_types"]))
    if invalid_evidence:
        raise ValueError(f"submission_standards_schema_error:{path}.evidence:invalid:{invalid_evidence}")
    source_refs = _as_str_list(raw.get("source_refs"), f"{path}.source_refs")
    missing_sources = sorted(set(source_refs) - allowed_source_ids)
    if missing_sources:
        raise ValueError(f"submission_standards_schema_error:{path}.source_refs:unknown_source_ref:{missing_sources}")
    return SubmissionRule(
        rule_id=rule_id,
        layer=layer,
        severity=severity,
        scope=_as_str_list(raw.get("scope"), f"{path}.scope"),
        mode=_as_str_list(raw.get("mode"), f"{path}.mode"),
        evidence=evidence,
        checker_kind=checker_kind,
        repair_policy=_as_str(raw.get("repair_policy"), f"{path}.repair_policy"),
        source_refs=source_refs,
        description=_as_str(raw.get("description"), f"{path}.description"),
    )


def _parse_rule_file(
    path: Path,
    *,
    taxonomy: Mapping[str, Mapping[str, str]],
    sources: Mapping[str, SourceRef],
) -> Dict[str, SubmissionRule]:
    payload = _load_yaml(path)
    raw_rules = payload.get("rules")
    if not isinstance(raw_rules, list) or not raw_rules:
        raise ValueError(f"submission_standards_schema_error:{path}.rules:required_nonempty_list")
    rules: Dict[str, SubmissionRule] = {}
    allowed_source_ids = set(sources)
    for idx, raw in enumerate(raw_rules):
        rule = _parse_rule(
            raw,
            path=f"{path}.rules[{idx}]",
            taxonomy=taxonomy,
            allowed_source_ids=allowed_source_ids,
        )
        if rule.rule_id in rules:
            raise ValueError(f"submission_standards_schema_error:{path}:duplicate_rule_id:{rule.rule_id}")
        rules[rule.rule_id] = rule
    return rules


def _parse_pack(
    path: Path,
    *,
    taxonomy: Mapping[str, Mapping[str, str]],
    sources: Mapping[str, SourceRef],
) -> SubmissionStandardPack:
    payload = _load_yaml(path)
    venue = _as_str(payload.get("venue"), f"{path}.venue").lower()
    year_raw = payload.get("year")
    year: int | str
    if isinstance(year_raw, int):
        year = year_raw
    else:
        year = _as_str(year_raw, f"{path}.year")
    pack_id = _as_str(payload.get("pack_id"), f"{path}.pack_id")
    expected_pack_id = f"{venue}/{year}"
    if pack_id != expected_pack_id:
        raise ValueError(f"submission_standards_schema_error:{path}.pack_id:expected_{expected_pack_id}_got_{pack_id}")
    rule_status = _as_str(payload.get("rule_status"), f"{path}.rule_status")
    if rule_status not in taxonomy["rule_statuses"]:
        raise ValueError(f"submission_standards_schema_error:{path}.rule_status:invalid:{rule_status}")
    source_ref_ids = _as_str_list(payload.get("source_refs"), f"{path}.source_refs")
    missing_pack_sources = sorted(set(source_ref_ids) - set(sources))
    if missing_pack_sources:
        raise ValueError(f"submission_standards_schema_error:{path}.source_refs:unknown_source_ref:{missing_pack_sources}")
    source_ids = set(source_ref_ids)
    raw_rules = payload.get("rules")
    if not isinstance(raw_rules, list) or not raw_rules:
        raise ValueError(f"submission_standards_schema_error:{path}.rules:required_nonempty_list")
    rules: Dict[str, SubmissionRule] = {}
    for idx, raw in enumerate(raw_rules):
        rule = _parse_rule(
            raw,
            path=f"{path}.rules[{idx}]",
            taxonomy=taxonomy,
            allowed_source_ids=source_ids,
        )
        if rule.rule_id in rules:
            raise ValueError(f"submission_standards_schema_error:{path}:duplicate_rule_id:{rule.rule_id}")
        rules[rule.rule_id] = rule
    return SubmissionStandardPack(
        pack_id=pack_id,
        venue=venue,
        year=year,
        version_label=_as_str(payload.get("version_label"), f"{path}.version_label"),
        rule_status=rule_status,
        update_policy=_as_str(payload.get("update_policy"), f"{path}.update_policy"),
        retrieved_at=_as_str(payload.get("retrieved_at"), f"{path}.retrieved_at"),
        source_refs=tuple(sources[sid] for sid in source_ref_ids),
        rules=rules,
    )


def _load_global_rules(
    base: Path,
    *,
    taxonomy: Mapping[str, Mapping[str, str]],
    sources: Mapping[str, SourceRef],
) -> Dict[str, SubmissionRule]:
    rules: Dict[str, SubmissionRule] = {}
    for filename in (
        "visual_layout_rules.yaml",
        "paperfit_vto_rules.yaml",
        "content_integrity_rules.yaml",
        "artifact_checklist_rules.yaml",
    ):
        for rule_id, rule in _parse_rule_file(base / filename, taxonomy=taxonomy, sources=sources).items():
            if rule_id in rules:
                raise ValueError(f"submission_standards_schema_error:duplicate_global_rule_id:{rule_id}")
            rules[rule_id] = rule
    return rules


def _load_packs(
    base: Path,
    *,
    taxonomy: Mapping[str, Mapping[str, str]],
    sources: Mapping[str, SourceRef],
) -> Dict[str, SubmissionStandardPack]:
    packs: Dict[str, SubmissionStandardPack] = {}
    for path in sorted((base / "venues").glob("*/*.yaml")):
        pack = _parse_pack(path, taxonomy=taxonomy, sources=sources)
        if pack.pack_id in packs:
            raise ValueError(f"submission_standards_schema_error:duplicate_pack_id:{pack.pack_id}")
        packs[pack.pack_id] = pack
    return packs


def _load_rule_to_checker_mapping(base: Path) -> Dict[str, str]:
    payload = _load_yaml(base / "rule_to_checker_mapping.yaml")
    raw = payload.get("mappings")
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError("submission_standards_schema_error:rule_to_checker_mapping.mappings:required_object")
    return {str(selector).strip(): _as_str(checker, f"rule_to_checker_mapping.{selector}") for selector, checker in raw.items()}


def _validate_rule_to_checker_mapping(
    mapping: Mapping[str, str],
    *,
    rule_ids: Iterable[str],
) -> None:
    known = set(rule_ids)
    for selector in mapping:
        if selector.endswith(".*"):
            prefix = selector[:-1]
            if not any(rule_id.startswith(prefix) for rule_id in known):
                raise ValueError(f"submission_standards_schema_error:rule_to_checker_mapping:unknown_prefix:{selector}")
        elif selector not in known:
            raise ValueError(f"submission_standards_schema_error:rule_to_checker_mapping:unknown_rule:{selector}")


@lru_cache(maxsize=8)
def load_submission_standard_registry(config_dir: str | None = None) -> SubmissionStandardRegistry:
    base = Path(config_dir) if config_dir else _default_config_dir()
    taxonomy = _parse_taxonomy(base)
    sources = _parse_sources(base)
    global_rules = _load_global_rules(base, taxonomy=taxonomy, sources=sources)
    packs = _load_packs(base, taxonomy=taxonomy, sources=sources)
    mapping = _load_rule_to_checker_mapping(base)
    all_rule_ids = set(global_rules)
    for pack in packs.values():
        all_rule_ids.update(pack.rules)
    _validate_rule_to_checker_mapping(mapping, rule_ids=all_rule_ids)
    return SubmissionStandardRegistry(
        taxonomy=taxonomy,
        sources=sources,
        global_rules=global_rules,
        packs=packs,
        rule_to_checker_mapping=mapping,
    )
