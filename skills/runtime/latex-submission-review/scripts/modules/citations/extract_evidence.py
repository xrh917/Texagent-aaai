#!/usr/bin/env python3
"""Build evidence packets from normalized authority matches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Mapping


def _best_match(authority_result: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    for match in authority_result.get("authority_matches", {}).get(key, []):
        if match.get("match_status") != "cache_miss":
            return match
    matches = authority_result.get("authority_matches", {}).get(key, [])
    return matches[0] if matches else {}


def extract_evidence(citation_map: Mapping[str, Any], authority_result: Mapping[str, Any]) -> Dict[str, Any]:
    packets: Dict[str, Dict[str, Any]] = {}
    for context in citation_map.get("citation_contexts", []):
        for key in context.get("keys", []):
            match = _best_match(authority_result, key)
            abstract = str(match.get("abstract") or "").strip()
            packet_id = f"{context.get('cid')}:{key}"
            passages = []
            if abstract:
                passages.append(
                    {
                        "kind": "abstract",
                        "source_name": match.get("source_name"),
                        "text": abstract,
                        "url": match.get("url", ""),
                        "raw_record_cache_key": match.get("raw_record_cache_key", ""),
                    }
                )
            packets[packet_id] = {
                "evidence_packet_id": packet_id,
                "cid": context.get("cid"),
                "citation_key": key,
                "local_context": context.get("local_context", ""),
                "source_name": match.get("source_name"),
                "title": match.get("title", ""),
                "evidence_status": "abstract_available" if passages else "not_available",
                "evidence_passages": passages,
            }
    return {"evidence_packets": packets}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("citation_map", type=Path)
    parser.add_argument("authority_matches", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = extract_evidence(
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
