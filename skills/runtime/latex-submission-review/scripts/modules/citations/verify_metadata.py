#!/usr/bin/env python3
"""Verify BibTeX metadata against normalized authority matches."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping


def normalize_text(value: Any) -> str:
    text = str(value or "").lower()
    text = re.sub(r"[{}]", "", text)
    text = re.sub(r"\\[a-zA-Z]+\s*", "", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_doi(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", text)
    return text.rstrip(".,")


def bib_authors(author_field: str) -> List[str]:
    authors: List[str] = []
    for raw in author_field.split(" and "):
        raw = raw.strip()
        if not raw:
            continue
        if "," in raw:
            last, first = [part.strip() for part in raw.split(",", 1)]
            raw = f"{first} {last}".strip()
        authors.append(normalize_text(raw))
    return authors


def _entry_fields(citation_map: Mapping[str, Any], key: str) -> Mapping[str, str]:
    entries = citation_map.get("bib_entries", {}).get(key) or []
    return entries[0].get("fields", {}) if entries else {}


def _first_cache_hit(matches: List[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    for match in matches:
        if match.get("match_status") != "cache_miss":
            return match
    return None


def _classify(fields: Mapping[str, str], match: Mapping[str, Any]) -> Dict[str, Any]:
    mismatches: List[Dict[str, str]] = []
    major = False
    bib_doi = normalize_doi(fields.get("doi") or fields.get("url"))
    auth_doi = normalize_doi((match.get("identifier") or {}).get("doi"))
    if bib_doi and auth_doi and bib_doi != auth_doi:
        major = True
        mismatches.append({"field": "doi", "bib": bib_doi, "authority": auth_doi})

    bib_title = normalize_text(fields.get("title"))
    auth_title = normalize_text(match.get("title"))
    if bib_title and auth_title and bib_title != auth_title:
        major = True
        mismatches.append({"field": "title", "bib": bib_title, "authority": auth_title})

    bib_year = str(fields.get("year") or "").strip()
    auth_year = str(match.get("year") or "").strip()
    if bib_year and auth_year and bib_year != auth_year:
        major = True
        mismatches.append({"field": "year", "bib": bib_year, "authority": auth_year})

    bib_author_list = bib_authors(fields.get("author", ""))
    auth_author_list = [normalize_text(author) for author in match.get("authors", [])]
    if bib_author_list and auth_author_list:
        if bib_author_list[0] != auth_author_list[0]:
            major = True
            mismatches.append({"field": "first_author", "bib": bib_author_list[0], "authority": auth_author_list[0]})
        elif len(bib_author_list) != len(auth_author_list):
            mismatches.append(
                {
                    "field": "author_count",
                    "bib": str(len(bib_author_list)),
                    "authority": str(len(auth_author_list)),
                }
            )

    bib_venue = normalize_text(fields.get("journal") or fields.get("booktitle"))
    auth_venue = normalize_text(match.get("venue"))
    if bib_venue and auth_venue and bib_venue != auth_venue:
        mismatches.append({"field": "venue", "bib": bib_venue, "authority": auth_venue})

    if major:
        status = "verified_major_metadata_mismatch"
    elif mismatches:
        status = "verified_minor_metadata_mismatch"
    else:
        status = "verified_exact"
    return {
        "status": status,
        "source_name": match.get("source_name"),
        "authority_query": match.get("query"),
        "mismatches": mismatches,
    }


def verify_metadata(citation_map: Mapping[str, Any], authority_result: Mapping[str, Any]) -> Dict[str, Any]:
    verification: Dict[str, Dict[str, Any]] = {}
    for key in citation_map.get("bib_entries", {}):
        match = _first_cache_hit(authority_result.get("authority_matches", {}).get(key, []))
        if not match:
            verification[key] = {
                "status": "not_found",
                "source_name": None,
                "authority_query": None,
                "mismatches": [],
            }
            continue
        verification[key] = _classify(_entry_fields(citation_map, key), match)
    return {"metadata_verification": verification}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("citation_map", type=Path)
    parser.add_argument("authority_matches", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify_metadata(
        json.loads(args.citation_map.read_text(encoding="utf-8")),
        json.loads(args.authority_matches.read_text(encoding="utf-8")),
    )
    payload = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
