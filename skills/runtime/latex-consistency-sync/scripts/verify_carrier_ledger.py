#!/usr/bin/env python3
"""Verify a GCS diff against an external, relation-aware carrier ledger."""

from __future__ import annotations

import argparse
from collections import defaultdict
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath
from typing import Any

DECISIONS = {"update", "preserve", "out_of_scope", "ambiguous"}
OBJECT_KINDS = {"title", "body_mention", "summary", "reference_pointer", "toc_pointer", "comment", "sibling_title"}
OBJECT_RELATIONS = {"target", "reference_to_target", "summary_of_target", "sibling", "lexical_only"}
SUMMARY_ZONES = {"abstract", "introduction", "conclusion", "discussion"}
SCRATCH_PARTS = {".texagent_gcs", "__pycache__"}
SCRATCH_NAMES = ("carrier_ledger", "texagent-gcs-", ".aux", ".log", ".fls", ".fdb_latexmk", ".synctex")
GRAMMAR_WORDS = {
    "a", "an", "and", "behind", "for", "in", "of", "on", "that", "the",
    "these", "this", "those", "to", "toward", "towards", "with",
}
CARDINALITY_RE = re.compile(r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)\b", re.I)
BOUNDARY_WORDS = {"beyond", "below", "above", "within", "outside", "current", "our", "their", "immediate"}
PROTECTED_ACTION_STEMS = ("support", "enabl", "expand", "highlight", "describ", "introduc")

_DISCOVERY_PATH = Path(__file__).resolve().with_name("discover_object_carriers.py")
_DISCOVERY_SPEC = importlib.util.spec_from_file_location("gcs_object_discovery", _DISCOVERY_PATH)
if _DISCOVERY_SPEC is None or _DISCOVERY_SPEC.loader is None:
    raise RuntimeError("cannot load object carrier discovery")
_DISCOVERY_MODULE = importlib.util.module_from_spec(_DISCOVERY_SPEC)
_DISCOVERY_SPEC.loader.exec_module(_DISCOVERY_MODULE)
discover_object_candidates = _DISCOVERY_MODULE.discover_object_candidates

def _git(repo_root: Path, args: list[str]) -> list[str]:
    result = subprocess.run(["git", "-C", str(repo_root), *args], check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "git command failed")
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]

def _git_text(repo_root: Path, revision: str, path: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo_root), "show", f"{revision}:{path}"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"cannot read {path} at {revision}")
    return result.stdout

def _changed_paths(repo_root: Path, base: str | None) -> list[str]:
    diff_args = ["diff", "--name-only"]
    if base:
        diff_args.extend([base, "--"])
    return sorted(set(_git(repo_root, diff_args) + _git(repo_root, ["ls-files", "--others", "--exclude-standard"])))

def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents

def _valid_repo_path(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    path = PurePosixPath(value)
    return not path.is_absolute() and ".." not in path.parts

def _scratch_path(value: str) -> bool:
    path = PurePosixPath(value)
    name = path.name.lower()
    return bool(SCRATCH_PARTS.intersection(path.parts)) or any(name.endswith(suffix) or suffix in name for suffix in SCRATCH_NAMES)

def _require_text(mapping: dict[str, Any], fields: tuple[str, ...], prefix: str, errors: list[str]) -> None:
    missing = [field for field in fields if not isinstance(mapping.get(field), str) or not mapping[field].strip()]
    if missing:
        errors.append(f"{prefix} missing text fields: {', '.join(missing)}")

def _concept_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()

def _contains_concept(text: str, concept: str) -> bool:
    text_key = f" {_concept_key(text)} "
    concept_key = f" {_concept_key(concept)} "
    return bool(concept_key.strip()) and concept_key in text_key

def _tokens(value: str) -> list[str]:
    return _concept_key(value).split()

def _without_phrase(tokens: list[str], phrase: list[str]) -> list[str] | None:
    if not phrase:
        return None
    for index in range(len(tokens) - len(phrase) + 1):
        if tokens[index:index + len(phrase)] == phrase:
            return tokens[:index] + tokens[index + len(phrase):]
    return None

def _content_context(tokens: list[str]) -> list[str]:
    return [token for token in tokens if token not in GRAMMAR_WORDS]

def _summary_zones(repo_root: Path, revision: str) -> set[str]:
    zones: set[str] = set()
    for path in _git(repo_root, ["ls-files", "--", "*.tex"]):
        try:
            text = _git_text(repo_root, revision, path)
        except RuntimeError:
            continue
        lowered = text.casefold()
        if "\\begin{abstract}" in lowered:
            zones.add("abstract")
        if re.search(r"\\section\s*\{\s*introduction\s*\}", lowered):
            zones.add("introduction")
        if re.search(r"\\section\s*\{\s*conclusion\s*\}", lowered):
            zones.add("conclusion")
        if re.search(r"\\section\s*\{\s*discussion\s*\}", lowered):
            zones.add("discussion")
    return zones

def _verify_object_row(
    row: dict[str, Any],
    index: int,
    target_id: str,
    removed_concepts: set[str],
    introduced_concepts: set[str],
    errors: list[str],
) -> None:
    prefix = f"ledger row {index}"
    _require_text(row, ("object_id", "carrier_kind", "relation"), prefix, errors)
    kind = row.get("carrier_kind")
    relation = row.get("relation")
    if kind not in OBJECT_KINDS:
        errors.append(f"{prefix} has invalid carrier_kind")
    if relation not in OBJECT_RELATIONS:
        errors.append(f"{prefix} has invalid relation")
    if row.get("decision") != "update":
        return
    _require_text(row, ("transition_type", "introduced_concept"), prefix, errors)
    transition_type = row.get("transition_type")
    if transition_type not in {"replace", "make_explicit"}:
        errors.append(f"{prefix} transition_type must be replace or make_explicit")
    removed = row.get("removed_concept")
    introduced = row.get("introduced_concept")
    if introduced not in introduced_concepts:
        errors.append(f"{prefix} introduced_concept is absent from semantic_delta.introduced")
    old_fragment = str(row.get("old_fragment", ""))
    new_fragment = str(row.get("new_fragment", ""))
    if isinstance(introduced, str) and not _contains_concept(new_fragment, introduced):
        errors.append(f"{prefix} new_fragment does not contain introduced_concept")
    if transition_type == "replace":
        _require_text(row, ("removed_concept",), prefix, errors)
        if removed not in removed_concepts:
            errors.append(f"{prefix} removed_concept is absent from semantic_delta.removed")
        if isinstance(removed, str) and BOUNDARY_WORDS.intersection(_tokens(removed)):
            errors.append(f"{prefix} removed_concept must exclude scope qualifiers; preserve boundary words")
        if isinstance(removed, str) and any(
            token.startswith(PROTECTED_ACTION_STEMS) for token in _tokens(removed)
        ):
            errors.append(f"{prefix} removed_concept must exclude relation actions; preserve action words")
        if isinstance(removed, str) and not _contains_concept(old_fragment, removed):
            errors.append(f"{prefix} old_fragment does not contain removed_concept")
        if isinstance(removed, str) and _contains_concept(new_fragment, removed):
            errors.append(f"{prefix} new_fragment retains removed_concept")
    elif transition_type == "make_explicit":
        if kind not in {"body_mention", "summary"} or relation != "summary_of_target":
            errors.append(f"{prefix} make_explicit is only valid for a same-target body or summary")
        if isinstance(introduced, str) and _contains_concept(old_fragment, introduced):
            errors.append(f"{prefix} make_explicit old_fragment already contains introduced_concept")
    if kind in {"body_mention", "summary"} and isinstance(introduced, str):
        old_tokens = _tokens(old_fragment)
        new_context = _without_phrase(_tokens(new_fragment), _tokens(introduced))
        old_context = old_tokens
        if transition_type == "replace" and isinstance(removed, str):
            old_context = _without_phrase(old_tokens, _tokens(removed))
        if old_context is not None and new_context is not None:
            if _content_context(old_context) != _content_context(new_context):
                errors.append(f"{prefix} changes content words outside the semantic transition")
        if transition_type == "replace" and isinstance(removed, str):
            removed_tokens = _content_context(_tokens(removed))
            if CARDINALITY_RE.search(old_fragment) and len(removed_tokens) >= 2:
                head_noun = removed_tokens[-1]
                if not _contains_concept(new_fragment, head_noun):
                    errors.append(f"{prefix} cardinality carrier must preserve head noun {head_noun}")
    if kind == "sibling_title" or relation in {"sibling", "lexical_only"}:
        errors.append(f"{prefix} independent structural/lexical carrier is read-only")
        return
    if relation in {"target", "reference_to_target", "summary_of_target"} and row.get("object_id") != target_id:
        errors.append(f"{prefix} update relation does not identify the target object")
    if kind == "title" and relation != "target":
        errors.append(f"{prefix} title updates require relation=target")
    if kind == "comment" and row.get("task_authorized") is not True:
        errors.append(f"{prefix} comment update lacks explicit task authorization")
    if kind in {"reference_pointer", "toc_pointer"} and row.get("task_authorized") is not True:
        errors.append(f"{prefix} pointer update lacks task_authorized=true")

def verify(repo_root: Path, ledger_path: Path, base: str | None = None) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if _inside(ledger_path, repo_root):
        return False, ["ledger must be outside the repository"]
    payload = json.loads(ledger_path.read_text(encoding="utf-8"))
    mode = payload.get("mode")
    if mode not in {"object", "numeric"}:
        errors.append("ledger.mode must be object or numeric")
    if payload.get("search_complete") is not True:
        errors.append("ledger.search_complete must be true")
    if payload.get("closure_complete") is not True:
        errors.append("ledger.closure_complete must be true")
    scope_basis = payload.get("scope_basis")
    if not isinstance(scope_basis, dict) or not scope_basis.get("anchor") or not isinstance(scope_basis.get("requested_carriers"), list) or not scope_basis.get("requested_carriers"):
        errors.append("ledger.scope_basis must include anchor and requested_carriers")
    raw_rows = payload.get("rows")
    if not isinstance(raw_rows, list) or not raw_rows:
        return False, errors + ["ledger.rows must be a non-empty list"]
    rows = [row for row in raw_rows if isinstance(row, dict)]
    if len(rows) != len(raw_rows):
        errors.append("every ledger row must be an object")
    target_id = ""
    removed_concepts: set[str] = set()
    introduced_concepts: set[str] = set()
    searched_path_set: set[str] = set()
    if mode == "object":
        semantic_delta = payload.get("semantic_delta")
        if not isinstance(semantic_delta, dict):
            errors.append("object ledger requires semantic_delta")
        else:
            removed = semantic_delta.get("removed")
            introduced = semantic_delta.get("introduced")
            if not isinstance(removed, list) or not removed or any(not isinstance(value, str) or not value.strip() for value in removed):
                errors.append("semantic_delta.removed must be a non-empty text list")
            else:
                removed_concepts = set(removed)
            if not isinstance(introduced, list) or not introduced or any(not isinstance(value, str) or not value.strip() for value in introduced):
                errors.append("semantic_delta.introduced must be a non-empty text list")
            else:
                introduced_concepts = set(introduced)
        target = payload.get("target")
        if not isinstance(target, dict):
            errors.append("object ledger requires target")
        else:
            _require_text(target, ("object_id", "old", "new"), "ledger.target", errors)
            target_id = str(target.get("object_id", ""))
    elif mode == "numeric":
        fact = payload.get("fact")
        if not isinstance(fact, dict):
            errors.append("numeric ledger requires fact")
        else:
            _require_text(fact, ("old", "new", "owner", "predicate"), "ledger.fact", errors)
        searched_paths = payload.get("searched_paths")
        if not isinstance(searched_paths, list) or not searched_paths:
            errors.append("numeric ledger requires non-empty searched_paths")
        elif any(not _valid_repo_path(path) for path in searched_paths):
            errors.append("numeric searched_paths must be repository-relative paths")
        else:
            searched_path_set = {str(path) for path in searched_paths}
    if mode == "object" and isinstance(scope_basis, dict):
        requested = set(scope_basis.get("requested_carriers", []))
        if "summary" in requested:
            if payload.get("summary_scan_complete") is not True:
                errors.append("summary carriers require summary_scan_complete=true")
            scan = payload.get("summary_scan")
            if not isinstance(scan, list) or any(not isinstance(entry, dict) for entry in scan):
                errors.append("summary carriers require a summary_scan list")
            else:
                scanned = {entry.get("zone") for entry in scan}
                required = _summary_zones(repo_root, base or "HEAD")
                missing = sorted(required - scanned)
                if missing:
                    errors.append(f"summary_scan missing source zones: {', '.join(missing)}")
    object_candidates: dict[str, dict[str, Any]] = {}
    if mode == "object" and target_id and isinstance(scope_basis, dict):
        discovered = discover_object_candidates(
            repo_root,
            object_id=target_id,
            removed=sorted(removed_concepts),
            introduced=sorted(introduced_concepts),
            requested_carriers=[str(value) for value in scope_basis.get("requested_carriers", [])],
            revision=base or "HEAD",
        )
        object_candidates = {item["candidate_id"]: item for item in discovered}
        row_candidate_ids = [row.get("candidate_id") for row in rows]
        missing_candidates = sorted(set(object_candidates) - {value for value in row_candidate_ids if isinstance(value, str)})
        unknown_candidates = sorted(
            value for value in row_candidate_ids if isinstance(value, str) and value not in object_candidates
        )
        if missing_candidates:
            errors.append(f"object candidates absent from ledger: {', '.join(missing_candidates)}")
        if unknown_candidates:
            errors.append(f"ledger contains unknown object candidates: {', '.join(unknown_candidates)}")
        duplicates = sorted({value for value in row_candidate_ids if isinstance(value, str) and row_candidate_ids.count(value) > 1})
        if duplicates:
            errors.append(f"object candidates have duplicate ledger rows: {', '.join(duplicates)}")
    for index, row in enumerate(rows):
        prefix = f"ledger row {index}"
        _require_text(row, ("path", "anchor", "scope", "decision"), prefix, errors)
        path = row.get("path")
        if path and not _valid_repo_path(path):
            errors.append(f"{prefix} has invalid repository path")
        if row.get("decision") not in DECISIONS:
            errors.append(f"{prefix} has invalid decision")
        if row.get("decision") == "ambiguous":
            errors.append(f"{prefix} ambiguous decision prevents closure_complete=true")
        if row.get("decision") == "update":
            if row.get("scope") != "in_scope":
                errors.append(f"{prefix} update must use inferred scope=in_scope")
            _require_text(row, ("planned_edit", "edit_style", "old_fragment", "new_fragment"), prefix, errors)
            if row.get("edit_style") != "exact_fragment":
                errors.append(f"{prefix} update must use edit_style=exact_fragment")
            if row.get("old_fragment") == row.get("new_fragment"):
                errors.append(f"{prefix} old_fragment and new_fragment must differ")
        if mode == "object":
            _verify_object_row(row, index, target_id, removed_concepts, introduced_concepts, errors)
            candidate_id = row.get("candidate_id")
            if not isinstance(candidate_id, str) or not candidate_id:
                errors.append(f"{prefix} missing text fields: candidate_id")
            elif candidate_id in object_candidates:
                candidate = object_candidates[candidate_id]
                if row.get("path") != candidate["path"]:
                    errors.append(f"{prefix} path disagrees with discovered candidate")
                if row.get("carrier_kind") != candidate["detected_kind"]:
                    errors.append(
                        f"{prefix} carrier_kind disagrees with discovered kind {candidate['detected_kind']}"
                    )
                required_decision = candidate.get("required_decision")
                if required_decision and row.get("decision") != required_decision:
                    errors.append(f"{prefix} candidate requires decision={required_decision}")
                required_transition = candidate.get("required_transition")
                if required_transition and row.get("transition_type") != required_transition:
                    errors.append(f"{prefix} candidate requires transition_type={required_transition}")
                replacement_hint = candidate.get("replacement_hint")
                if replacement_hint and row.get("new_fragment") != replacement_hint:
                    errors.append(f"{prefix} new_fragment must equal the discovered replacement_hint")
                if row.get("decision") == "update":
                    old_fragment = row.get("old_fragment")
                    if isinstance(old_fragment, str) and old_fragment not in candidate["source_fragment"]:
                        errors.append(f"{prefix} old_fragment does not overlap its discovered candidate")
                    if (
                        candidate.get("role") in {"target_body_scope", "target_reference"}
                        and isinstance(old_fragment, str)
                        and CARDINALITY_RE.search(candidate["source_fragment"])
                        and not CARDINALITY_RE.search(old_fragment)
                    ):
                        errors.append(f"{prefix} old_fragment must include the candidate cardinality")
        elif mode == "numeric":
            _require_text(row, ("fact_match",), prefix, errors)
            if row.get("path") not in searched_path_set:
                errors.append(f"{prefix} path is absent from numeric searched_paths")
            if row.get("decision") == "update" and row.get("fact_match") != "same_owner_predicate":
                errors.append(f"{prefix} update does not match the same owner/predicate")
    changed = _changed_paths(repo_root, base)
    known_paths = {str(row.get("path")) for row in rows if _valid_repo_path(row.get("path"))}
    update_paths = {str(row.get("path")) for row in rows if row.get("decision") == "update" and _valid_repo_path(row.get("path"))}
    for path in changed:
        if _scratch_path(path):
            errors.append(f"generated or scratch artifact present in repository diff: {path}")
        if path not in known_paths:
            errors.append(f"changed path absent from ledger: {path}")
        elif path not in update_paths:
            errors.append(f"changed path is not marked update: {path}")
    for path in sorted(update_paths - set(changed)):
        errors.append(f"update row has no source diff: {path}")
    update_rows_by_path: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("decision") == "update" and _valid_repo_path(row.get("path")):
            update_rows_by_path[str(row["path"])].append(row)
    revision = base or "HEAD"
    for path, path_rows in sorted(update_rows_by_path.items()):
        try:
            expected = _git_text(repo_root, revision, path)
            actual = (repo_root / path).read_text(encoding="utf-8")
        except (OSError, RuntimeError) as exc:
            errors.append(f"cannot verify exact fragments for {path}: {exc}")
            continue
        for row in path_rows:
            old_fragment = row.get("old_fragment")
            new_fragment = row.get("new_fragment")
            if not isinstance(old_fragment, str) or not isinstance(new_fragment, str):
                continue
            occurrences = expected.count(old_fragment)
            if occurrences != 1:
                errors.append(f"exact old_fragment must be unique in {path}; found {occurrences}")
                continue
            expected = expected.replace(old_fragment, new_fragment, 1)
        if expected != actual:
            errors.append(f"changed content in {path} is not exactly the ledger fragment replacements")
    return not errors, errors

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--ledger", required=True, type=Path)
    parser.add_argument("--base")
    args = parser.parse_args()
    try:
        ok, errors = verify(args.repo_root.resolve(strict=True), args.ledger.resolve(strict=True), args.base)
    except (OSError, json.JSONDecodeError, RuntimeError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2
    if ok:
        print("PASS: external relation-aware carrier ledger covers the current source diff")
        return 0
    for error in errors:
        print(f"FAIL: {error}")
    return 1

if __name__ == "__main__":
    raise SystemExit(main())
