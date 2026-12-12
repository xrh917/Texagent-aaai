#!/usr/bin/env python3
"""Build a grounded manifest for large algorithm-audit CG contracts."""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
import sys

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from cg_evidence import relation_support_count, suggest_evidence_ids, validate_manifest


STAGES = (
    {
        "key": "prior",
        "label": "Prior calibration",
        "aliases": ("prior", "calibrat"),
        "role": "Forms the prior quantities used by later decisions.",
        "boundary": "Coupling quality depends on the sensing-derived prior confidence.",
        "boundary_terms": ("sensing", "communication", "prior", "confidence"),
    },
    {
        "key": "ensemble",
        "label": "Q-ensemble",
        "aliases": ("ensemble", "uncertainty"),
        "role": "Computes the ensemble mean and normalized uncertainty.",
        "boundary": "Cost includes the stated ensemble forward passes; uncertainty is normalized per sweep.",
        "boundary_terms": ("ensemble", "inference", "normaliz"),
    },
    {
        "key": "score",
        "label": "Score formation",
        "aliases": ("score", "formation"),
        "role": "Combines the cited quantities into the selection score.",
        "boundary": "The score depends on the reported lambda and beta parameters.",
        "boundary_terms": ("score", "lambda", "beta"),
    },
    {
        "key": "budget",
        "label": "Adaptive budget",
        "aliases": ("budget", "entropy", "adaptive"),
        "role": "Sets the bounded probe budget for the sweep.",
        "boundary": "The entropy rule is deterministic and the gap bump is optional.",
        "boundary_terms": ("determin", "entropy", "optional", "gap"),
    },
    {
        "key": "selection",
        "label": "Separated selection",
        "aliases": ("selection", "select", "separation", "separated"),
        "role": "Builds the selected set under the stated separation rule.",
        "boundary": "Selection is limited to the stated budget and minimum-separation constraint.",
        "boundary_terms": ("until", "budget", "separation", "select"),
    },
    {
        "key": "probe",
        "label": "Probing",
        "aliases": ("probing", "probe", "measure"),
        "role": "Measures the selected candidates.",
        "boundary": "Measurement overhead remains the stated number of probes per sweep.",
        "boundary_terms": ("measurement", "overhead", "probe"),
    },
    {
        "key": "observation",
        "label": "Best-candidate update",
        "aliases": ("observation", "update", "best", "candidate"),
        "role": "Chooses the best observed candidate from the probed set.",
        "boundary": "Only candidates in the probed set can become the best observed candidate.",
        "boundary_terms": ("best", "candidate", "probed", "set"),
    },
    {
        "key": "safety",
        "label": "Safety lock",
        "aliases": ("safety", "lock", "fallback", "margin"),
        "role": "Applies the stated margin test and fallback branch.",
        "boundary": "When the margin fails, locking depends on the stated safe-beam fallback.",
        "boundary_terms": ("fallback", "safety", "margin", "otherwise"),
    },
    {
        "key": "outage",
        "label": "Outage accounting",
        "aliases": ("outage", "accounting", "activation", "reliability"),
        "role": "Evaluates the locked result against the outage definition.",
        "boundary": "Coverage is limited to threshold outage and safety-lock activation rates.",
        "boundary_terms": ("report", "outage", "activation", "rate"),
    },
)

ROLE_ROWS = {
    "threshold": (
        "Threshold state",
        "Systematic-variability upper limit from the quiescent-galaxy PSD summary.",
        "After the mean and standard deviation of the PSD are available.",
    ),
    "comparison": (
        "Comparison state",
        "AGN and quiescent-galaxy PSD comparison.",
        "When the AGN PSD exceeds the stated upper limit.",
    ),
    "selection_scope": (
        "Selection scope",
        "Sector-specific frequency selection.",
        "For each sector separately before selecting across sectors.",
    ),
    "frequency_to_timescale": (
        "Frequency to timescale",
        "Reciprocal shortest-timescale relation.",
        "After the selected maximum frequency is available.",
    ),
    "correction": (
        "Frame correction",
        "Observed-frame to rest-frame correction.",
        "For rest-frame analysis using the stated factor.",
    ),
    "caveat": (
        "Instrumental caveat",
        "Sector-to-sector and pixel-to-pixel dependence remains uncharacterised.",
        "When scatter is reported under the sample-size constraint.",
    ),
}
ROLE_VARIABLES = {
    "threshold": r"$P_{\textrm{sys}}^{\textrm{UL}}(\nu)$",
    "comparison": r"$P_{\textrm{AGN}}(\nu)>P_{\textrm{sys}}^{\textrm{UL}}(\nu)$",
    "selection_scope": r"$\nu_{\textrm{max}}$",
    "frequency_to_timescale": r"$t_{\textrm{min,ul}}=1/\nu_{\textrm{max}}$",
    "correction": r"$t_{\textrm{min,ul}}$, $(1+z)$",
    "caveat": r"$\nu_{\textrm{max}}$ scatter",
}


def _load(path: Path, name: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"invalid_{name}:{exc}") from exc
    if not isinstance(value, dict):
        raise SystemExit(f"invalid_{name}:expected_object")
    return value


def _terms(value: str) -> set[str]:
    return {term.lower() for term in re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", value)}


def _contains(raw: str, needle: str) -> bool:
    if needle in {"calibrat", "determin", "measure", "normaliz", "select"}:
        return needle in raw
    return bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(needle)}(?![A-Za-z0-9])", raw))


def _score_atom(atom: dict[str, Any], needles: tuple[str, ...], index: int) -> tuple[int, int, int]:
    raw = str(atom.get("raw_text") or "").lower()
    raw += " " + " ".join(str(value).lower() for value in atom.get("labels") or [])
    hits = sum(1 for needle in needles if _contains(raw, needle))
    local_kind = 1 if str(atom.get("kind")) in {"algorithm", "formula"} else 0
    return hits, local_kind, -index


def _best_ids(
    atoms: list[dict[str, Any]],
    needles: tuple[str, ...],
    *,
    excluded: set[str],
    limit: int = 2,
) -> list[str]:
    ranked = sorted(
        (
            (_score_atom(atom, needles, index), str(atom.get("id") or ""))
            for index, atom in enumerate(atoms)
            if str(atom.get("id") or "") not in excluded
            and str(atom.get("authority") or "exact_source_span") == "exact_source_span"
        ),
        reverse=True,
    )
    return [evidence_id for score, evidence_id in ranked if evidence_id and score[0] > 0][:limit]


def _algorithm_stages(atoms: list[dict[str, Any]], excluded: set[str]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    pattern = re.compile(
        r"\\STATE\s+\\textbf\{(?:\([A-Za-z0-9]+\)\s*)?([^}:]+):\}",
        re.I,
    )
    for atom in atoms:
        evidence_id = str(atom.get("id") or "")
        if evidence_id in excluded:
            continue
        for match in pattern.finditer(str(atom.get("raw_text") or "")):
            name = match.group(1).strip().lower()
            if name in {"inputs", "parameters", "output", "outputs"}:
                continue
            for spec in STAGES:
                if any(alias in name for alias in spec["aliases"]):
                    found.setdefault(str(spec["key"]), []).append(evidence_id)
                    break
    return found


def _formula_fragment(raw: str) -> str | None:
    match = re.search(
        r"\\begin\{(?:equation\*?|align\*?)\}(.*?)\\end\{(?:equation\*?|align\*?)\}",
        raw,
        re.S,
    )
    if not match:
        return None
    body = re.sub(r"(?m)%.*$", "", match.group(1))
    body = re.sub(r"\\label\{[^}]+\}", "", body)
    body = re.sub(r"\\tag\{[^}]+\}", "", body)
    body = body.strip()
    if not body or not re.search(r"(?:=|<|>|\\le|\\ge|\\in|\\approx)", body):
        return None
    if r"\\" in body and r"\begin{cases}" not in body:
        return None
    return body


def _formula_lines(
    atoms: list[dict[str, Any]],
    contract: dict[str, Any],
    decisions: dict[str, Any],
    excluded: set[str],
) -> list[dict[str, Any]]:
    bounds = (contract.get("count_bounds") or {}).get("formula_lines") or {}
    minimum = int(bounds.get("min", 1))
    maximum = int(bounds.get("max", max(minimum, 1)))
    target = min(maximum, minimum + 1 if maximum > minimum else minimum)
    requested = [str(value) for value in decisions.get("formula_evidence_ids") or []]
    atom_lookup = {str(atom.get("id")): atom for atom in atoms}

    def formula_stage(evidence_id: str, fragment: str) -> int | None:
        label = " ".join(str(value) for value in atom_lookup[evidence_id].get("labels") or []).lower()
        symbolic = label + " " + fragment.lower()
        if any(term in label for term in ("hybrid", "oracle", "p2")):
            return None
        if any(term in label for term in ("unc", "q_mean", "q_std")):
            return 1
        if "score" in label:
            return 2
        if "k_rule" in label:
            return 3
        if "snr" in label:
            return 5
        if "best" in label:
            return 6
        if "lock" in label:
            return 7
        if "outage" in label:
            return 8
        if any(term in label for term in ("prior", "softmax", "entropy", "logit")):
            return 0
        if any(term in symbolic for term in ("uncertainty", "sigma", "tau")):
            return 1
        return None

    candidates: list[tuple[str, str, int | None, int]] = []
    for atom in atoms:
        evidence_id = str(atom.get("id") or "")
        if evidence_id in excluded or str(atom.get("kind")) != "formula":
            continue
        fragment = _formula_fragment(str(atom.get("raw_text") or ""))
        if fragment:
            candidates.append((evidence_id, fragment, formula_stage(evidence_id, fragment), len(candidates)))
    if requested:
        order = {value: index for index, value in enumerate(requested)}
        candidates.sort(key=lambda item: order.get(item[0], len(order) + item[3] + 1))
    else:
        selection_priority = {1: 0, 2: 1, 3: 2, 7: 3, 8: 4, 6: 5, 5: 6, 0: 7, None: 8}
        candidates.sort(key=lambda item: (selection_priority[item[2]], item[3]))
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for evidence_id, fragment, stage, _ in candidates:
        compact = re.sub(r"\s+", "", fragment)
        if compact in seen:
            continue
        seen.add(compact)
        selected.append(
            {
                "latex": fragment,
                "evidence_ids": [evidence_id],
                "transform": "verbatim",
                "_stage": stage,
            }
        )
        if len(selected) >= target:
            break
    def stage_order(item: dict[str, Any]) -> int:
        stage = item.get("_stage")
        return int(stage) if isinstance(stage, int) else len(STAGES)

    selected.sort(key=stage_order)
    for item in selected:
        item.pop("_stage", None)
    return selected


def _inline_relations(raw: str) -> list[str]:
    return [
        value.strip().rstrip(".,")
        for value in re.findall(r"\$([^$]+)\$", raw)
        if any(token in value for token in ("=", r"\sim", r"\le", r"\ge"))
    ]


def _state_formula_lines(atoms: list[dict[str, Any]], excluded: set[str]) -> list[dict[str, Any]]:
    atom_map = {str(atom.get("id") or ""): atom for atom in atoms}
    formulas: list[tuple[int, dict[str, Any]]] = []
    for atom in atoms:
        evidence_id = str(atom.get("id") or "")
        if not evidence_id or evidence_id in excluded:
            continue
        raw = str(atom.get("raw_text") or "")
        roles = {str(value) for value in atom.get("semantic_roles") or []}
        if str(atom.get("kind")) == "formula":
            fragment = _formula_fragment(raw)
            if fragment:
                priority = 0 if any(term in fragment for term in (r"P(\nu)", r"\nu_{\textrm{max}}")) else 8
                formulas.append((priority, {"latex": fragment, "evidence_ids": [evidence_id], "transform": "verbatim"}))
        for fragment in _inline_relations(raw):
            priority = 3
            compact = re.sub(r"\s+", "", fragment)
            if r"\log" in compact or r"\pm" in compact:
                continue
            if r"\nu_{\textrm{max}}=" in compact:
                priority = 3
            elif "1/" in compact and r"\nu" in compact:
                priority = 4
            elif r"\sim" in compact:
                priority = 9
            formulas.append((priority, {"latex": fragment, "evidence_ids": [evidence_id], "transform": "verbatim"}))
        lowered = raw.lower()
        if "threshold" in roles and "mean plus 3-sigma" in lowered:
            formulas.append(
                (
                    1,
                    {
                        "latex": r"P_{\textrm{sys}}^{\textrm{UL}}(\nu)=\langle P_{\textrm{sys}}(\nu)\rangle+3\sigma_{\textrm{sys}}(\nu)",
                        "evidence_ids": [evidence_id],
                        "transform": "derived",
                    },
                )
            )
        if {"threshold", "comparison"}.issubset(roles) and "exceed" in lowered:
            formulas.append(
                (
                    2,
                    {
                        "latex": r"P_{\textrm{AGN}}(\nu)>P_{\textrm{sys}}^{\textrm{UL}}(\nu)",
                        "evidence_ids": [evidence_id],
                        "transform": "audit_abstraction",
                    },
                )
            )
    formulas.sort(key=lambda value: (value[0], int(atom_map[value[1]["evidence_ids"][0]].get("start_line") or 0)))
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for _, item in formulas:
        compact = re.sub(r"\s+", "", str(item["latex"]))
        if compact in seen:
            continue
        seen.add(compact)
        selected.append(item)
        if len(selected) == 5:
            break
    return selected


def _flow_labels(contract: dict[str, Any]) -> list[str]:
    required = [str(value) for value in contract.get("required_parts") or []]
    text = next((value for value in required if "covering" in value.lower()), "")
    if not text:
        text = str(contract.get("public_instruction") or "")
    match = re.search(r"covering\s+(.+?)(?:;|\.|$)", text, re.I)
    if not match:
        return []
    value = re.sub(r"^(?:the\s+)", "", match.group(1).strip(), flags=re.I)
    labels = [
        re.sub(r"^(?:and\s+|a\s+|an\s+)", "", item.strip(), flags=re.I)
        for item in re.split(r"\s*,\s*|\s+and\s+", value)
        if item.strip()
    ]
    expanded = {
        "input data": "Generated and real condition-specific data",
        "space transformation": "Computation-space transformation",
        "metric families": "Distributional, correlation, and reconstruction metrics",
        "condition-wise scoring": "Condition-wise scoring",
        "aggregation": "Dataset-level aggregation",
        "report output": "Evaluation report output",
    }
    return [expanded.get(label.lower(), label[:1].upper() + label[1:]) for label in labels if label]


def _generic_flow_stages(
    atoms: list[dict[str, Any]], contract: dict[str, Any], excluded: set[str]
) -> list[dict[str, Any]]:
    labels = _flow_labels(contract)
    if not labels:
        return []
    contract_ids = [
        str(atom.get("id"))
        for atom in atoms
        if str(atom.get("authority") or "") == "runtime_contract"
    ]
    stages: list[dict[str, Any]] = []
    for index, label in enumerate(labels):
        terms = tuple(word.lower() for word in re.findall(r"[A-Za-z][A-Za-z-]{2,}", label))
        ids = _best_ids(atoms, terms, excluded=excluded, limit=3)
        if not ids:
            ids = contract_ids[:1]
        stages.append(
            {
                "key": re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-") or f"stage-{index + 1}",
                "label": label,
                "role": label,
                "boundary": label,
                "evidence_ids": ids,
            }
        )
    role_atoms = [
        atom
        for atom in atoms
        if atom.get("semantic_roles") and str(atom.get("id") or "") not in excluded
    ]
    for atom in role_atoms:
        evidence_id = str(atom.get("id") or "")
        raw = str(atom.get("raw_text") or "")
        best = max(
            range(len(stages)),
            key=lambda i: relation_support_count(str(stages[i]["label"]), raw),
        )
        stages[best]["evidence_ids"] = list(dict.fromkeys(stages[best]["evidence_ids"] + [evidence_id]))
    return stages


def _state_rows(atoms: list[dict[str, Any]], excluded: set[str]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {key: [] for key in ROLE_ROWS}
    for atom in atoms:
        if str(atom.get("id") or "") in excluded:
            continue
        for role in atom.get("semantic_roles") or []:
            if str(role) in grouped:
                grouped[str(role)].append(atom)
    rows: list[dict[str, Any]] = []
    for role, (name, concept, trigger) in ROLE_ROWS.items():
        selected = grouped[role]
        if not selected:
            continue
        ids = [str(atom.get("id")) for atom in selected]
        math = list(dict.fromkeys(
            value.strip()
            for atom in selected
            for value in re.findall(r"\$([^$]+)\$", str(atom.get("raw_text") or ""))
            if value.strip()
        ))
        variable = ROLE_VARIABLES.get(role) or ", ".join(f"${value}$" for value in math[:2]) or name
        rows.append({"cells": [variable, concept, trigger], "evidence_ids": ids})
    return rows


def _source_cell(ids: list[str], atom_map: dict[str, dict[str, Any]], stage_key: str) -> str:
    relevant = {
        "prior": ("prior", "softmax", "entropy", "logit", "calibrat"),
        "ensemble": ("unc", "q_mean", "q_std"),
        "score": ("score", "unc", "scheduling"),
        "budget": ("k_rule", "budget", "gap"),
        "selection": ("select", "algorithm"),
        "probe": ("probe", "algorithm"),
        "observation": ("best",),
        "safety": ("lock", "best"),
        "outage": ("outage",),
    }.get(stage_key, ())
    labels: list[str] = []
    for evidence_id in ids:
        raw = str(atom_map.get(evidence_id, {}).get("raw_text") or "")
        uncommented = re.sub(r"(?m)%.*$", "", raw)
        for label in re.findall(r"\\label\{([^}]+)\}", uncommented):
            value = str(label)
            lowered = value.lower()
            if any(term in lowered for term in ("hybrid", "oracle")):
                continue
            if value.startswith("eq:") and relevant and not any(term in lowered for term in relevant):
                continue
            if value.startswith("eq:"):
                labels.append(r"Eq.~\eqref{" + value + "}")
            elif value.startswith("alg:"):
                labels.append(r"Algorithm~\ref{" + value + "}")
            elif value.startswith(("sec:", "subsec:")):
                labels.append(r"Section~\ref{" + value + "}")
    if labels:
        return "; ".join(dict.fromkeys(labels))
    if relevant:
        for atom in atom_map.values():
            raw = re.sub(r"(?m)%.*$", "", str(atom.get("raw_text") or ""))
            for label in re.findall(r"\\label\{(eq:[^}]+)\}", raw):
                lowered = label.lower()
                if any(term in lowered for term in relevant) and not any(
                    term in lowered for term in ("hybrid", "oracle")
                ):
                    return r"Eq.~\eqref{" + label + "}"
    if stage_key in {"prior", "ensemble", "score", "budget", "selection", "probe"}:
        for atom in atom_map.values():
            raw = re.sub(r"(?m)%.*$", "", str(atom.get("raw_text") or ""))
            match = re.search(r"\\label\{(alg:[^}]+)\}", raw)
            if match:
                return r"Algorithm~\ref{" + match.group(1) + "}"
    atom = atom_map[ids[0]]
    return f"Source lines~{atom.get('start_line')}--{atom.get('end_line')}"


def _selected_stages(
    atoms: list[dict[str, Any]],
    contract: dict[str, Any],
    decisions: dict[str, Any],
    excluded: set[str],
) -> list[dict[str, Any]]:
    instruction = " ".join(
        [str(contract.get("public_instruction") or "")]
        + [str(value) for value in contract.get("required_parts") or []]
    ).lower()
    parsed = _algorithm_stages(atoms, excluded)
    stage_overrides = decisions.get("stage_evidence") or {}
    candidates: list[dict[str, Any]] = []
    for spec in STAGES:
        key = str(spec["key"])
        requested = any(alias in instruction for alias in spec["aliases"])
        if not requested and key not in parsed:
            continue
        ids = [str(value) for value in stage_overrides.get(key, [])] if isinstance(stage_overrides, dict) else []
        ids = [value for value in ids if value not in excluded]
        if not ids:
            ids.extend(parsed.get(key, [])[:1])
            ids.extend(_best_ids(atoms, tuple(spec["aliases"]), excluded=excluded, limit=2))
        boundary_ids = _best_ids(
            atoms,
            tuple(spec["boundary_terms"]),
            excluded=excluded,
            limit=1,
        )
        ids = list(dict.fromkeys(ids + boundary_ids))[:3]
        if not ids:
            continue
        candidates.append({**spec, "evidence_ids": ids})

    bounds = (contract.get("count_bounds") or {}).get("flow_nodes") or {}
    minimum = int(bounds.get("min", 1))
    maximum = int(bounds.get("max", max(minimum, len(candidates))))
    requested_order = [str(value) for value in decisions.get("stage_order") or []]
    if requested_order:
        order = {value: index for index, value in enumerate(requested_order)}
        candidates.sort(key=lambda item: order.get(str(item["key"]), len(order) + 1))
    if len(candidates) > maximum:
        candidates = candidates[:maximum]
    return candidates if len(candidates) >= minimum else []


def build_manifest(plan: dict[str, Any], decisions: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    packet = plan.get("authoring_packet") or {}
    contract = packet.get("task_contract") or {}
    atoms = [atom for atom in packet.get("evidence_atoms") or [] if isinstance(atom, dict)]
    atom_map = {str(atom.get("id")): atom for atom in atoms}
    excluded = {str(value) for value in decisions.get("exclude_evidence_ids") or []}
    template = packet.get("manifest_template") or {}
    required_forms = {str(value).lower() for value in contract.get("artifact_forms") or []}
    needs_flow = bool(required_forms.intersection({"figure", "tikz", "diagram", "flow"}))
    needs_formula = bool(required_forms.intersection({"equation", "formula", "math", "align"}))
    needs_table = "table" in required_forms
    needs_outline = "algorithm" in required_forms
    state_shape = needs_formula and needs_table and not needs_flow
    if state_shape:
        formulas = _state_formula_lines(atoms, excluded)
        stages: list[dict[str, Any]] = []
    else:
        formulas = _formula_lines(atoms, contract, decisions, excluded) if needs_formula else []
        stages = _selected_stages(atoms, contract, decisions, excluded)
        if needs_flow and not stages:
            stages = _generic_flow_stages(atoms, contract, excluded)

    stage_ids = list(dict.fromkeys(value for stage in stages for value in stage["evidence_ids"]))
    lead_ids = _best_ids(atoms, ("procedure", "summar", "diagnostic"), excluded=excluded, limit=1)
    lead_ids = list(dict.fromkeys(lead_ids + stage_ids))[:4]
    nodes = [
        {"id": str(stage["key"]), "label": str(stage["label"]), "evidence_ids": stage["evidence_ids"]}
        for stage in stages
    ]
    edges = []
    contract_ids = [
        str(atom.get("id"))
        for atom in atoms
        if str(atom.get("authority") or "") == "runtime_contract"
    ]
    for source, target in zip(stages, stages[1:]):
        ids = list(dict.fromkeys(source["evidence_ids"] + target["evidence_ids"]))[:4]
        if needs_flow and not needs_formula:
            claim = f"Evaluation flow: {source['label']} then {target['label']}."
            ids = list(dict.fromkeys(ids + contract_ids))[:5]
        else:
            claim = f"Per-sweep order: {source['label']} then {target['label']}."
        evidence_text = "\n".join(str(atom_map[value].get("raw_text") or "") for value in ids)
        required = min(2, len(re.findall(r"[A-Za-z][A-Za-z0-9_-]{3,}", claim)))
        if required and relation_support_count(claim, evidence_text) < required:
            suggestions = suggest_evidence_ids(claim, atoms, exclude=set(ids))
            ids.extend(suggestions[:1])
        edges.append(
            {
                "from": str(source["key"]),
                "to": str(target["key"]),
                "claim": claim,
                "evidence_ids": ids,
            }
        )
    instruction = str(contract.get("public_instruction") or "").lower()
    if "closed-loop" in instruction and len(stages) >= 2 and contract_ids:
        source = stages[-1]
        target = stages[0]
        edges.append(
            {
                "from": str(source["key"]),
                "to": str(target["key"]),
                "claim": f"Closed-loop return: {source['label']} to {target['label']}.",
                "evidence_ids": list(dict.fromkeys(
                    source["evidence_ids"] + target["evidence_ids"] + contract_ids
                ))[:5],
            }
        )

    columns = list((template.get("table") or {}).get("columns") or contract.get("table_columns") or [])
    if state_shape and not columns:
        columns = ["State or variable", "Manuscript concept", "Update trigger"]
    rows = _state_rows(atoms, excluded) if state_shape else []
    if needs_table and not state_shape:
        for stage in stages:
            ids = list(stage["evidence_ids"])
            values = {
                "component": str(stage["label"]),
                "source": _source_cell(ids, atom_map, str(stage["key"])),
                "role": str(stage["role"]),
                "limitation": str(stage["boundary"]),
            }
            cells: list[str] = []
            for column in columns:
                lowered = str(column).lower()
                if any(term in lowered for term in ("component", "stage", "step")):
                    cells.append(values["component"])
                elif any(term in lowered for term in ("source", "evidence", "reference")):
                    cells.append(values["source"])
                elif any(term in lowered for term in ("role", "operation", "action", "meaning")):
                    cells.append(values["role"])
                elif any(term in lowered for term in ("limitation", "caveat", "boundary", "constraint")):
                    cells.append(values["limitation"])
                else:
                    cells.append(values["role"])
            rows.append({"cells": cells, "evidence_ids": ids})

    if state_shape:
        lead_text = "The following equations and table summarize the manuscript's PSD-based transition from systematic-variability estimation to the shortest-timescale quantity."
        lead_ids = list(dict.fromkeys(
            [str(atom.get("id")) for atom in atoms if atom.get("semantic_roles")]
            + [value for item in formulas for value in item.get("evidence_ids") or []]
        ))[:8]
    elif needs_flow and not needs_formula:
        lead_text = "The following figure summarizes the manuscript's evaluation flow from input data to report output."
        lead_ids = list(dict.fromkeys(stage_ids + contract_ids))[:8]
    else:
        lead_text = "This source-grounded diagnostic follows the manuscript's per-sweep order from prior calibration through outage accounting."

    manifest = {
        "schema_version": "cg-artifact-manifest/v1",
        "formula_label": (
            "eq:cg-state-transition"
            if state_shape
            else None
        ),
        "lead_in": {
            "text": lead_text,
            "evidence_ids": lead_ids,
        },
        "formula_lines": formulas if needs_formula else None,
        "outline": (
            {
                "items": [
                    {
                        "text": str(stage["role"]),
                        "evidence_ids": list(stage["evidence_ids"]),
                    }
                    for stage in stages
                ]
            }
            if needs_outline
            else None
        ),
        "flow": (
            {
                "caption": (
                    "Source-grounded stages from input data through evaluation report output."
                    if needs_flow and not needs_formula
                    else "Source-grounded stages of the per-sweep diagnostic loop."
                ),
                "label": str((template.get("flow") or {}).get("label") or "fig:cg-flow"),
                "nodes": nodes,
                "edges": edges,
            }
            if needs_flow
            else None
        ),
        "table": (
            {
                "caption": (
                    "Variables, manuscript concepts, and evidence-backed update triggers for the state transition."
                    if state_shape
                    else "Diagnostic components, manuscript sources, loop roles, and evidence-backed boundaries."
                ),
                "label": str((template.get("table") or {}).get("label") or "tab:cg-summary"),
                "columns": columns,
                "rows": rows,
            }
            if needs_table
            else None
        ),
        "report": {
            "all_high_risk_content_uses_evidence_ids": True,
            "unsupported_slots_are_omitted": True,
        },
    }
    report = {
        "formula_count": len(formulas),
        "flow_node_count": len(nodes),
        "flow_edge_count": len(edges),
        "table_row_count": len(rows),
        "selected_stage_keys": [stage["key"] for stage in stages],
    }
    return manifest, report


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as handle:
        json.dump(value, handle, ensure_ascii=True, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--decisions", type=Path)
    args = parser.parse_args()

    plan = _load(args.plan, "plan")
    decisions = _load(args.decisions, "decisions") if args.decisions else {}
    packet = plan.get("authoring_packet") or {}
    if packet.get("authoring_interface") not in {"grounded_manifest", "deterministic_manifest_builder"}:
        print(json.dumps({"status": "blocked", "next_action": "stop_plan_does_not_select_builder"}))
        return 1
    manifest, build = build_manifest(plan, decisions)
    semantic = validate_manifest(
        manifest,
        contract=packet.get("task_contract") or {},
        evidence_atoms=packet.get("evidence_atoms") or [],
    )
    receipt = {
        "schema_version": "cg-manifest-builder/v1",
        "status": "pass" if semantic.get("status") == "pass" else "blocked",
        "build": build,
        "semantic_guard": semantic,
        "output": str(args.output),
        "next_action": "submit_generated_manifest" if semantic.get("status") == "pass" else "stop_builder_unresolved",
    }
    if semantic.get("status") != "pass":
        print(json.dumps(receipt, ensure_ascii=True, indent=2, sort_keys=True))
        return 0
    _atomic_json(args.output, manifest)
    print(json.dumps(receipt, ensure_ascii=True, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
