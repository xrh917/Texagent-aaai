#!/usr/bin/env python3
"""Resolve BibTeX entries against configured authority-source routes.

This script is offline-first: it normalizes cache records when present and
records cache misses without making network requests.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional


DOI_RE = re.compile(r"10\.\d{4,9}/\S+", re.IGNORECASE)
ARXIV_RE = re.compile(r"(?:arxiv:)?(\d{4}\.\d{4,5}(?:v\d+)?)", re.IGNORECASE)
OPENREVIEW_RE = re.compile(r"openreview\.net/forum\?id=([^&#\s]+)", re.IGNORECASE)


def _norm_doi(value: str) -> str:
    value = value.strip()
    value = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", value, flags=re.IGNORECASE)
    return value.rstrip(".,").lower()


def _norm_arxiv(value: str) -> str:
    match = ARXIV_RE.search(value.strip())
    return match.group(1) if match else value.strip()


def _first_author(fields: Mapping[str, str]) -> str:
    author = fields.get("author", "")
    return author.split(" and ")[0].strip()


def route_entry(fields: Mapping[str, str]) -> List[Dict[str, str]]:
    lower = {str(k).lower(): str(v) for k, v in fields.items()}
    routes: List[Dict[str, str]] = []
    doi = lower.get("doi") or ""
    if not doi and lower.get("url"):
        match = DOI_RE.search(lower["url"])
        doi = match.group(0) if match else ""
    if doi:
        routes.append({"source": "crossref", "query": _norm_doi(doi), "confidence_rule": "exact_doi_required"})
        routes.append({"source": "datacite", "query": _norm_doi(doi), "confidence_rule": "exact_doi_required"})
        return routes

    archive_prefix = lower.get("archiveprefix", "")
    eprint = lower.get("eprint", "")
    url = lower.get("url", "")
    if eprint and archive_prefix.lower() == "arxiv":
        routes.append({"source": "arxiv", "query": _norm_arxiv(eprint), "confidence_rule": "exact_arxiv_id_required"})
        return routes
    if "arxiv.org" in url:
        routes.append({"source": "arxiv", "query": _norm_arxiv(url), "confidence_rule": "exact_arxiv_id_required"})
        return routes

    if lower.get("pmid") or lower.get("pmcid"):
        query = lower.get("pmid") or lower.get("pmcid") or ""
        routes.append(
            {
                "source": "pubmed_ncbi",
                "query": query.strip(),
                "confidence_rule": "exact_pmid_or_pmcid_required",
            }
        )
        return routes

    openreview_match = OPENREVIEW_RE.search(url)
    if openreview_match:
        routes.append(
            {
                "source": "openreview",
                "query": openreview_match.group(1),
                "confidence_rule": "forum_id_or_exact_title_author_year",
            }
        )
        return routes

    title = lower.get("title", "").strip()
    if title:
        query = " | ".join(part for part in [title, _first_author(lower), lower.get("year", "").strip()] if part)
        routes.append(
            {
                "source": "crossref",
                "query": query,
                "confidence_rule": "exact_or_near_exact_title_first_author_year",
            }
        )
        routes.append(
            {
                "source": "openalex",
                "query": query,
                "confidence_rule": "exact_or_near_exact_title_first_author_year",
            }
        )
    return routes


def _cache_key(route: Mapping[str, str]) -> str:
    return f"{route['source']}:{route['query']}"


def _load_cache(cache_path: Optional[str | Path]) -> Dict[str, Any]:
    if not cache_path:
        return {}
    path = Path(cache_path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_record(source_name: str, query: str, raw: Mapping[str, Any]) -> Dict[str, Any]:
    identifier = dict(raw.get("identifier") or {})
    for key in ("doi", "arxiv_id", "pmid", "pmcid", "openreview_forum_id", "acl_anthology_id"):
        if raw.get(key) and not identifier.get(key):
            identifier[key] = raw.get(key)
    return {
        "source_name": source_name,
        "query": query,
        "retrieved_at": raw.get("retrieved_at") or datetime.now(timezone.utc).isoformat(),
        "identifier": identifier,
        "title": raw.get("title", ""),
        "authors": raw.get("authors", []),
        "year": raw.get("year"),
        "venue": raw.get("venue", ""),
        "publication_type": raw.get("publication_type", "unknown"),
        "abstract": raw.get("abstract", ""),
        "url": raw.get("url", ""),
        "raw_record_cache_key": f"{source_name}:{query}",
        "match_status": "cache_hit",
    }


def resolve_citation_map(citation_map: Mapping[str, Any], cache_path: Optional[str | Path] = None) -> Dict[str, Any]:
    cache = _load_cache(cache_path)
    matches: Dict[str, List[Dict[str, Any]]] = {}
    route_log: Dict[str, List[Dict[str, str]]] = {}
    for key, entries in citation_map.get("bib_entries", {}).items():
        if not entries:
            continue
        fields = entries[0].get("fields", {})
        routes = route_entry(fields)
        route_log[key] = routes
        matches[key] = []
        for route in routes:
            raw = cache.get(_cache_key(route))
            if raw:
                matches[key].append(_normalize_record(route["source"], route["query"], raw))
                break
        if not matches[key]:
            matches[key].append(
                {
                    "source_name": routes[0]["source"] if routes else "none",
                    "query": routes[0]["query"] if routes else "",
                    "retrieved_at": None,
                    "identifier": {},
                    "title": "",
                    "authors": [],
                    "year": None,
                    "venue": "",
                    "publication_type": "unknown",
                    "abstract": "",
                    "url": "",
                    "raw_record_cache_key": "",
                    "match_status": "cache_miss",
                }
            )
    return {"authority_matches": matches, "routes": route_log}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("citation_map", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = resolve_citation_map(json.loads(args.citation_map.read_text(encoding="utf-8")), args.cache)
    payload = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
