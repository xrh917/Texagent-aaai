"""Data model for source-backed academic submission standard rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class SourceRef:
    source_id: str
    title: str
    url: str
    authority: str
    retrieved_at: str
    notes: str = ""


@dataclass(frozen=True)
class SubmissionRule:
    rule_id: str
    layer: str
    severity: str
    scope: tuple[str, ...]
    mode: tuple[str, ...]
    evidence: tuple[str, ...]
    checker_kind: str
    repair_policy: str
    source_refs: tuple[str, ...]
    description: str


@dataclass(frozen=True)
class SubmissionStandardPack:
    pack_id: str
    venue: str
    year: int | str
    version_label: str
    rule_status: str
    update_policy: str
    retrieved_at: str
    source_refs: tuple[SourceRef, ...]
    rules: Mapping[str, SubmissionRule]


@dataclass(frozen=True)
class SubmissionStandardRegistry:
    taxonomy: Mapping[str, Mapping[str, str]]
    sources: Mapping[str, SourceRef]
    global_rules: Mapping[str, SubmissionRule]
    packs: Mapping[str, SubmissionStandardPack]
    rule_to_checker_mapping: Mapping[str, str]

    def require_pack(self, venue: str, year: int | str) -> SubmissionStandardPack:
        key = f"{str(venue).strip().lower()}/{year}"
        try:
            return self.packs[key]
        except KeyError as exc:
            raise KeyError(f"unknown_submission_standard_pack:{key}") from exc

    def latest_verified(self, venue: str) -> SubmissionStandardPack:
        venue_key = str(venue or "").strip().lower()
        candidates = [
            pack for pack in self.packs.values()
            if pack.venue == venue_key and pack.rule_status in {"pinned", "current"}
        ]
        if not candidates:
            raise KeyError(f"no_verified_submission_standard_pack:{venue_key}")

        def _sort_key(pack: SubmissionStandardPack) -> tuple[int, str]:
            if isinstance(pack.year, int):
                return (pack.year, pack.pack_id)
            return (-1, pack.pack_id)

        return sorted(candidates, key=_sort_key)[-1]

