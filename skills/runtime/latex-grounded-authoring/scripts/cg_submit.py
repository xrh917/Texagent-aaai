#!/usr/bin/env python3
"""Apply a LaTeX fragment at the planned location and close once."""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from cg_evidence import _compact_latex, relation_support_count, suggest_evidence_ids, validate_manifest


JSON_ESCAPE_COLLISION_COMMANDS = {
    "b": ("begin", "beta", "bf", "big", "bm"),
    "f": ("fbox", "footnote", "frac"),
    "n": ("nabla", "neq", "newcommand", "noindent", "nonumber", "nu"),
    "r": ("ref", "resizebox", "right", "rm"),
    "t": ("tag", "tau", "text", "theta", "tilde", "times", "toprule", "triangle"),
}


def _bare_collision_command(raw: str) -> bool:
    for match in re.finditer(r"(?<!\\)\\([A-Za-z@]+)", raw):
        word = match.group(1).lower()
        if any(word.startswith(prefix) for prefix in JSON_ESCAPE_COLLISION_COMMANDS.get(word[0], ())):
            return True
    return False


def _repair_latex_json_escapes(raw: str) -> str:
    """Escape LaTeX commands that a model wrote as bare JSON backslashes."""
    repaired: list[str] = []
    in_string = False
    index = 0
    while index < len(raw):
        char = raw[index]
        if char == '"':
            in_string = not in_string
            repaired.append(char)
            index += 1
            continue
        if in_string and char == "\\" and index + 1 < len(raw):
            following = raw[index + 1]
            if following in {'"', "\\", "/"}:
                repaired.extend([char, following])
                index += 2
                continue
            if following in {"b", "f", "n", "r", "t"}:
                command = re.match(r"[A-Za-z@]+", raw[index + 1:])
                word = command.group(0).lower() if command else ""
                is_latex = any(
                    word.startswith(prefix)
                    for prefix in JSON_ESCAPE_COLLISION_COMMANDS.get(following, ())
                )
                if not is_latex:
                    repaired.extend([char, following])
                    index += 2
                    continue
            if following == "u" and re.fullmatch(r"[0-9A-Fa-f]{4}", raw[index + 2:index + 6]):
                repaired.append(char)
                index += 1
                continue
            repaired.append("\\\\")
            index += 1
            continue
        repaired.append(char)
        index += 1
    return "".join(repaired)


def _load_object(path: Path, name: str) -> dict[str, Any]:
    raw = ""
    try:
        raw = path.read_text(encoding="utf-8")
        value = json.loads(_repair_latex_json_escapes(raw) if _bare_collision_command(raw) else raw)
    except (OSError, json.JSONDecodeError) as exc:
        try:
            value = json.loads(_repair_latex_json_escapes(raw))
        except (UnboundLocalError, json.JSONDecodeError) as repaired_exc:
            raise SystemExit(f"invalid_{name}:{repaired_exc}") from exc
    if not isinstance(value, dict):
        raise SystemExit(f"invalid_{name}:expected_object")
    return value


def _label(raw: Any, fallback: str) -> str:
    value = re.sub(r"[^A-Za-z0-9:_.-]+", "-", str(raw or "").strip()).strip("-")
    return value or fallback


def _evidence_comment(ids: list[str], atoms: dict[str, dict[str, Any]]) -> str:
    pointers: list[str] = []
    for evidence_id in ids:
        atom = atoms.get(str(evidence_id))
        if not atom:
            continue
        pointers.append(
            f"{evidence_id} {atom.get('source_file')}:{atom.get('start_line')}-{atom.get('end_line')}"
        )
    return "% cg-evidence: " + "; ".join(pointers)


def _render_formulas(
    lines: list[dict[str, Any]],
    *,
    environment: str,
    atoms: dict[str, dict[str, Any]],
    label: str | None = None,
) -> list[str]:
    if not lines:
        return []
    rendered: list[str] = []
    if environment == "align":
        rendered.append(r"\begin{align}")
        for index, item in enumerate(lines):
            rendered.append(_evidence_comment(list(item.get("evidence_ids") or []), atoms))
            suffix = r" \\" if index + 1 < len(lines) else ""
            rendered.append(str(item.get("latex") or "").strip() + suffix)
        if label:
            rendered.append(rf"\label{{{_label(label, 'eq:cg-grounded-formulas')}}}")
        rendered.append(r"\end{align}")
        return rendered
    for item in lines:
        rendered.extend(
            [
                r"\begin{equation}",
                _evidence_comment(list(item.get("evidence_ids") or []), atoms),
                str(item.get("latex") or "").strip(),
                r"\end{equation}",
            ]
        )
    return rendered


def _render_outline(outline: dict[str, Any], *, atoms: dict[str, dict[str, Any]]) -> list[str]:
    items = [item for item in outline.get("items") or [] if isinstance(item, dict)]
    if not items:
        return []
    rendered = [r"\begin{enumerate}"]
    for item in items:
        rendered.append(_evidence_comment(list(item.get("evidence_ids") or []), atoms))
        rendered.append(r"\item " + str(item.get("text") or "").strip())
    rendered.append(r"\end{enumerate}")
    return rendered


def _render_flow(
    flow: dict[str, Any],
    *,
    twocolumn: bool,
    atoms: dict[str, dict[str, Any]],
) -> list[str]:
    ordered_nodes = [item for item in flow.get("nodes") or [] if isinstance(item, dict)]
    environment = "figure*" if twocolumn else "figure"
    box_width = r"0.25\textwidth" if twocolumn else r"0.27\linewidth"
    per_row = 3
    rendered = [rf"\begin{{{environment}}}[h!]", r"\centering", r"\small"]
    rows = [ordered_nodes[start:start + per_row] for start in range(0, len(ordered_nodes), per_row)]
    for row_index, logical_row in enumerate(rows):
        row = list(reversed(logical_row)) if row_index % 2 else logical_row
        boxes: list[str] = []
        for node in row:
            rendered.append(_evidence_comment(list(node.get("evidence_ids") or []), atoms))
            label = str(node.get("label") or node.get("text") or "").strip()
            boxes.append(rf"\fbox{{\parbox[c]{{{box_width}}}{{\centering {label}}}}}")
        arrow = r"\hfill$\longleftarrow$\hfill" if row_index % 2 else r"\hfill$\longrightarrow$\hfill"
        rendered.extend([r"\noindent", arrow.join(boxes) + r"\par"])
        if row_index + 1 < len(rows):
            alignment = "l" if row_index % 2 else "r"
            rendered.extend(
                [r"\smallskip", rf"\makebox[\textwidth][{alignment}]{{$\downarrow$}}\par", r"\smallskip"]
            )
    for edge in flow.get("edges") or []:
        if not isinstance(edge, dict):
            continue
        rendered.append(_evidence_comment(list(edge.get("evidence_ids") or []), atoms))
        claim = re.sub(r"[\r\n%]+", " ", str(edge.get("claim") or "")).strip()
        rendered.append("% cg-relation: " + claim)
    if ordered_nodes and any(
        isinstance(edge, dict)
        and str(edge.get("from")) == str(ordered_nodes[-1].get("id"))
        and str(edge.get("to")) == str(ordered_nodes[0].get("id"))
        for edge in flow.get("edges") or []
    ):
        rendered.extend(
            [
                r"\smallskip",
                r"\noindent\makebox[\textwidth]{%",
                r"$\uparrow$\leaders\hrule height 0.4pt\hfill"
                r"\scriptsize\ closed-loop return\ "
                r"$\longleftarrow$\leaders\hrule height 0.4pt\hfill$\uparrow$}",
            ]
        )
    rendered.extend(
        [
            rf"\caption{{{str(flow.get('caption') or '').strip()}}}",
            rf"\label{{{_label(flow.get('label'), 'fig:cg-grounded-flow')}}}",
            rf"\end{{{environment}}}",
        ]
    )
    return rendered


def _column_spec(count: int, *, unit: str = r"\textwidth") -> str:
    if count <= 0:
        return "l"
    width = {1: 0.82, 2: 0.39, 3: 0.22, 4: 0.16, 5: 0.13}.get(count, 0.10)
    return "".join(rf"p{{{width:.2f}{unit}}}" for _ in range(count))


def _render_table(
    table: dict[str, Any],
    *,
    twocolumn: bool,
    atoms: dict[str, dict[str, Any]],
) -> list[str]:
    columns = [str(value).strip() for value in table.get("columns") or []]
    wide = twocolumn and len(columns) >= 3
    environment = "table*" if wide else "table"
    width_unit = r"\textwidth" if wide or not twocolumn else r"\linewidth"
    rendered = [rf"\begin{{{environment}}}[t]", r"\centering", r"\small"]
    if table.get("caption"):
        rendered.append(rf"\caption{{{str(table.get('caption')).strip()}}}")
    rendered.extend(
        [
            rf"\label{{{_label(table.get('label'), 'tab:cg-grounded-summary')}}}",
            rf"\begin{{tabular}}{{{_column_spec(len(columns), unit=width_unit)}}}",
            r"\hline",
            " & ".join(rf"\textbf{{{value}}}" for value in columns) + r" \\",
            r"\hline",
        ]
    )
    for row in table.get("rows") or []:
        comment = _evidence_comment(list(row.get("evidence_ids") or []), atoms)
        rendered.append(
            " & ".join(str(value).strip() for value in row.get("cells") or [])
            + r" \\ "
            + comment
        )
    rendered.extend([r"\hline", r"\end{tabular}", rf"\end{{{environment}}}"])
    return rendered


def render_manifest(manifest: dict[str, Any], plan: dict[str, Any]) -> str:
    packet = plan.get("authoring_packet") or {}
    atoms = {
        str(item.get("id")): item
        for item in packet.get("evidence_atoms") or []
        if isinstance(item, dict)
    }
    rendered: list[str] = []
    lead = manifest.get("lead_in")
    if isinstance(lead, dict) and str(lead.get("text") or "").strip():
        rendered.append(_evidence_comment(list(lead.get("evidence_ids") or []), atoms))
        rendered.append(str(lead.get("text") or "").strip())
    formula_lines = manifest.get("formula_lines")
    if isinstance(formula_lines, list):
        rendered.extend(
            _render_formulas(
                formula_lines,
                environment=str((plan.get("math_contract") or {}).get("aligned_environment") or "equation"),
                atoms=atoms,
                label=str(manifest.get("formula_label") or "") or None,
            )
        )
    outline = manifest.get("outline")
    if isinstance(outline, dict):
        rendered.extend(_render_outline(outline, atoms=atoms))
    flow = manifest.get("flow")
    if isinstance(flow, dict):
        rendered.extend(_render_flow(flow, twocolumn=bool(plan.get("twocolumn")), atoms=atoms))
    table = manifest.get("table")
    if isinstance(table, dict):
        rendered.extend(_render_table(table, twocolumn=bool(plan.get("twocolumn")), atoms=atoms))
    return "\n".join(part for part in rendered if part) + "\n"


def normalize_manifest_to_contract(
    manifest: dict[str, Any], contract: dict[str, Any], evidence_atoms: list[dict[str, Any]] | None = None
) -> tuple[dict[str, Any], list[str]]:
    """Drop optional artifact branches that the immutable runtime contract forbids."""
    normalized = copy.deepcopy(manifest)
    forms = {str(value).lower() for value in contract.get("artifact_forms") or []}
    changes: list[str] = []
    atom_lookup = {
        str(atom.get("id")): atom
        for atom in evidence_atoms or []
        if isinstance(atom, dict)
    }
    formulas = normalized.get("formula_lines")
    if isinstance(formulas, list):
        for index, item in enumerate(formulas, 1):
            if not isinstance(item, dict):
                continue
            if not str(item.get("latex") or "").strip() and str(item.get("formula") or "").strip():
                item["latex"] = item.pop("formula")
                changes.append(f"formula_lines[{index}]:formula_alias_to_latex")
            if not str(item.get("transform") or item.get("transformation") or "").strip():
                ids = [str(value) for value in item.get("evidence_ids") or []]
                allowed = {
                    str(transform)
                    for evidence_id in ids
                    for transform in (atom_lookup.get(evidence_id) or {}).get("allowed_transformations") or []
                }
                item["transform"] = "derived" if "derived" in allowed else "verbatim"
                changes.append(f"formula_lines[{index}]:default_transform:{item['transform']}")
            transform = str(item.get("transform") or item.get("transformation") or "")
            ids = [str(value) for value in item.get("evidence_ids") or []]
            evidence_text = "\n".join(str((atom_lookup.get(value) or {}).get("raw_text") or "") for value in ids)
            allowed = {
                str(value)
                for evidence_id in ids
                for value in (atom_lookup.get(evidence_id) or {}).get("allowed_transformations") or []
            }
            formula = str(item.get("latex") or "")
            if (
                transform == "verbatim"
                and _compact_latex(formula) not in _compact_latex(evidence_text)
                and "derived" in allowed
            ):
                item["transform"] = "derived"
                changes.append(f"formula_lines[{index}]:verbatim_to_derived")

    table = normalized.get("table")
    if isinstance(table, dict):
        expected_columns = [str(value) for value in contract.get("table_columns") or []]
        raw_columns = list(table.get("columns") or [])
        columns = [
            str(
                value.get("label")
                or value.get("text")
                or value.get("name")
                or value.get("id")
                or ""
            ).strip()
            if isinstance(value, dict)
            else str(value).strip()
            for value in raw_columns
        ]
        if expected_columns and (not columns or len(columns) != len(expected_columns)):
            columns = expected_columns
            changes.append("table.columns:restored_contract_columns")
        elif columns != raw_columns:
            changes.append("table.columns:normalized_objects")
        table["columns"] = columns
        for row_index, row in enumerate(table.get("rows") or [], 1):
            if not isinstance(row, dict):
                continue
            row_ids = [str(value) for value in row.get("evidence_ids") or []]
            cells: list[str] = []
            for cell in row.get("cells") or []:
                if isinstance(cell, dict):
                    cells.append(str(cell.get("latex") or cell.get("text") or cell.get("value") or "").strip())
                    row_ids.extend(str(value) for value in cell.get("evidence_ids") or [])
                else:
                    cells.append(str(cell).strip())
            if cells != list(row.get("cells") or []):
                changes.append(f"table.rows[{row_index}]:normalized_cells")
            row["cells"] = cells
            row["evidence_ids"] = list(dict.fromkeys(row_ids))
    if isinstance(normalized.get("flow"), dict) and not forms.intersection({"figure", "tikz"}):
        normalized["flow"] = None
        changes.append("flow:discarded_not_requested")
    flow = normalized.get("flow")
    if isinstance(flow, dict):
        atom_map = {
            str(atom.get("id")): str(atom.get("raw_text") or "")
            for atom in evidence_atoms or []
            if isinstance(atom, dict)
        }
        for index, edge in enumerate(flow.get("edges") or [], 1):
            if not isinstance(edge, dict):
                continue
            claim = str(edge.get("claim") or "")
            ids = [str(value) for value in edge.get("evidence_ids") or []]
            current_text = "\n".join(atom_map.get(value, "") for value in ids)
            required = min(2, len(re.findall(r"[A-Za-z][A-Za-z0-9_-]{3,}", claim)))
            if required == 0 or relation_support_count(claim, current_text) >= required:
                continue
            suggestions = suggest_evidence_ids(claim, evidence_atoms or [], exclude=set(ids))
            if suggestions:
                edge["evidence_ids"] = ids + [suggestions[0]]
                changes.append(f"flow.edges[{index}]:added_evidence:{suggestions[0]}")
    formulas = normalized.get("formula_lines")
    if isinstance(formulas, list):
        atom_map = {
            str(atom.get("id")): str(atom.get("raw_text") or "").lower()
            for atom in evidence_atoms or []
            if isinstance(atom, dict)
        }
        bounds = (contract.get("count_bounds") or {}).get("formula_lines") or {}
        minimum = int(bounds.get("min", 0))
        kept: list[Any] = []
        omitted = 0
        for item in formulas:
            formula = str(item.get("latex") or "") if isinstance(item, dict) else ""
            ids = [str(value) for value in item.get("evidence_ids") or []] if isinstance(item, dict) else []
            evidence_text = "\n".join(atom_map.get(value, "") for value in ids)
            ambiguous_scalar = (
                "1+z" in re.sub(r"\s+", "", formula.lower())
                and not re.search(
                    r"(?:divide|divided|multiply|multiplied|/\s*\(?1\s*\+\s*z|\\frac)",
                    evidence_text,
                )
            )
            if ambiguous_scalar and len(formulas) - omitted - 1 >= minimum:
                omitted += 1
                changes.append(f"formula_lines[{len(kept) + omitted}]:omitted_ambiguous_scalar_direction")
                continue
            kept.append(item)
        normalized["formula_lines"] = kept
    return normalized, changes


def _repair_state_path() -> Path | None:
    raw = str(os.environ.get("CG_VALIDATION_LEDGER_ROOT") or "").strip()
    if not raw:
        return None
    root = Path(raw).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root / ".cg_manifest_repair_state.json"


def _record_semantic_failure(plan: dict[str, Any], limit: int) -> tuple[int, bool]:
    path = _repair_state_path()
    if path is None:
        return 1, False
    plan_key = str(plan.get("source_sha256") or "")
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        state = {}
    if state.get("plan_key") != plan_key:
        state = {"plan_key": plan_key, "semantic_failures": 0}
    failures = int(state.get("semantic_failures", 0))
    if failures <= limit:
        failures += 1
    state["semantic_failures"] = failures
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as handle:
        json.dump(state, handle, sort_keys=True)
        temporary = Path(handle.name)
    os.replace(temporary, path)
    return failures, failures > limit


def _run_json(command: list[str]) -> tuple[int, dict[str, Any]]:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        payload = {
            "status": "tool_error",
            "command": command,
            "stdout": result.stdout[-2000:],
            "stderr": result.stderr[-2000:],
        }
    return result.returncode, payload


def _emit(payload: dict[str, Any]) -> int:
    print(json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True))
    return 0 if payload.get("closure_allowed") else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    content = parser.add_mutually_exclusive_group(required=True)
    content.add_argument("--artifact", type=Path, help="Complete LaTeX insertion; placement comes from the plan")
    content.add_argument("--manifest", type=Path, help="Legacy structured authoring input")
    args = parser.parse_args()

    root = args.root.resolve()
    plan = _load_object(args.plan, "plan")
    packet = plan.get("authoring_packet") or {}
    if args.artifact:
        if packet.get("authoring_interface") != "grounded_artifact":
            raise SystemExit("plan_does_not_select_grounded_artifact")
        artifact = args.artifact.read_text(encoding="utf-8")
        receipt: dict[str, Any] = {
            "schema_version": "cg-submit/v2", "authoring_interface": "grounded_artifact",
            "source_mutated": False, "closure_allowed": False,
        }
    else:
        submitted_manifest = _load_object(args.manifest, "manifest")
        contract = packet.get("task_contract") or {}
        atoms = packet.get("evidence_atoms") or []
        manifest, normalized_fields = normalize_manifest_to_contract(submitted_manifest, contract, atoms)
        semantic = validate_manifest(manifest, contract=contract, evidence_atoms=atoms)
        receipt: dict[str, Any] = {
            "schema_version": "cg-submit/v1",
            "semantic_guard": semantic,
            "source_mutated": False,
            "closure_allowed": False,
            "next_action": semantic.get("next_action"),
            "normalized_manifest_fields": normalized_fields,
        }
        if semantic.get("status") != "pass":
            repair_limit = int(packet.get("manifest_repair_limit", 1))
            failure_count, exhausted = _record_semantic_failure(plan, repair_limit)
            receipt["manifest_repair"] = {
                "failure_count": failure_count,
                "repair_limit": repair_limit,
                "exhausted": exhausted,
            }
            if exhausted:
                semantic["next_action"] = "stop_semantic_repair_limit"
                receipt["next_action"] = "stop_semantic_repair_limit"
            return _emit(receipt)
        if packet.get("authoring_interface") not in {"grounded_manifest", "deterministic_manifest_builder"}:
            receipt["next_action"] = "stop_plan_does_not_select_grounded_manifest"
            return _emit(receipt)
    if plan.get("next_action") != "edit_once":
        receipt["next_action"] = "stop_plan_does_not_allow_edit"
        return _emit(receipt)

    source = Path(str(plan.get("source") or "")).resolve()
    try:
        source_arg = str(source.relative_to(root))
    except ValueError:
        receipt["next_action"] = "stop_source_outside_root"
        return _emit(receipt)
    if not args.artifact:
        artifact = render_manifest(manifest, plan)
    with tempfile.NamedTemporaryFile("w", suffix=".tex", encoding="utf-8", delete=False) as handle:
        handle.write(artifact)
        artifact_path = Path(handle.name)
    try:
        apply_rc, apply_receipt = _run_json(
            [
                sys.executable,
                str(SCRIPT_DIR / "cg_apply.py"),
                "--root",
                str(root),
                "--plan",
                str(args.plan),
                "--artifact",
                str(artifact_path),
            ]
        )
    finally:
        artifact_path.unlink(missing_ok=True)
    receipt["apply"] = apply_receipt
    if apply_rc != 0:
        receipt["next_action"] = "stop_apply_failed"
        return _emit(receipt)
    receipt["source_mutated"] = True

    closure_command = [
        sys.executable,
        str(SCRIPT_DIR / "cg_validate_once.py"),
        "--root",
        str(root),
        "--source",
        source_arg,
        "--lane",
        str(plan.get("lane") or plan.get("execution_lane") or "deep"),
        "--build-command",
        str(plan.get("build_command") or ""),
    ]
    if args.artifact:
        closure_command.append("--plain-artifact")
        if not os.environ.get("CG_VALIDATION_LEDGER_ROOT"):
            # Keep local runs inspectable using the same ledger path as runner jobs.
            closure_command[:0] = [
                "env", f"CG_VALIDATION_LEDGER_ROOT={args.plan.resolve().parent}",
            ]
    if plan.get("build_root"):
        build_root = Path(str(plan["build_root"])).resolve()
        closure_command.extend([
            "--pdf", str(build_root.with_suffix(".pdf")),
            "--log", str(build_root.with_suffix(".log")),
        ])
    closure_rc, closure = _run_json(closure_command)
    receipt["closure"] = closure
    receipt["closure_allowed"] = closure_rc == 0 and bool(closure.get("closure_allowed"))
    receipt["next_action"] = (
        "stop_complete" if receipt["closure_allowed"] and not args.artifact
        else closure.get("next_action", "stop_unresolved")
    )
    if args.artifact and (receipt["closure_allowed"] or closure.get("repair_allowed")):
        receipt["recheck_command"] = shlex.join(closure_command)
    return _emit(receipt)


if __name__ == "__main__":
    raise SystemExit(main())
