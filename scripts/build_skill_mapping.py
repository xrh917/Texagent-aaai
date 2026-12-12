#!/usr/bin/env python3
"""Generate the task -> solving-skill mapping published with TexAgentBench.

Reads the released task prompts (dataset/test-750.jsonl) and the runtime skill
manifest (skills/runtime/manifest.json) and writes:

  mapping/family_skills.json   primary skill per task family
  mapping/subtype_skills.json  auxiliary-skill defaults per task subtype
  mapping/case_skills.jsonl    one resolved record per case (750 rows)

The primary mapping is deterministic: each task family is solved by exactly one
family skill. Auxiliary skills are the defaults the workflow orchestrator loads
for a subtype; they are hints, not requirements, and the orchestrator may pick a
different one at runtime.

Usage:
    python scripts/build_skill_mapping.py [--repo-root .] [--check]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PRIMARY_BY_FAMILY = {
    "project_understanding": "latex-source-understanding",
    "end_to_end_repository_closure": "latex-submission-review",
    "content_generation": "latex-grounded-authoring",
    "compilation_repair": "latex-build-repair",
    "typesetting_formatting": "latex-layout-template",
    "global_consistency_sync": "latex-consistency-sync",
}

# Auxiliary-skill defaults. "aux" is what the orchestrator loads on top of the
# family skill; "why" records the reason so the table can be audited.
AUX_BY_SUBTYPE = {
    # Project Understanding (read-only)
    "pu_change_impact_planning": {
        "aux": ["latex-consistency-sync"],
        "why": "impact planning needs the carrier-discovery rules, used read-only",
    },
    "pu_reference_consistency_audit": {
        "aux": ["latex-consistency-sync"],
        "why": "reference-chain auditing shares the citation-integrity checklist",
    },
    "pu_submission_readiness_review": {
        "aux": ["latex-submission-review"],
        "why": "submission-review owns the venue-rule and anonymity checkers",
    },
    # End-to-End Repository Closure (read-only)
    "e2e_submission_readiness_review": {
        "aux": ["latex-source-understanding"],
        "why": "reuses the PU atomic checkers over a full repository",
    },
    # Content Generation
    "cg_constraint_dense_latex_generation": {
        "aux": ["latex-build-repair", "latex-layout-template"],
        "why": "generated units must compile and meet formatting constraints",
    },
    "cg_repo_grounded_artifact_insertion": {
        "aux": ["latex-build-repair", "latex-consistency-sync"],
        "why": "insertion has to build and stay notationally consistent",
    },
    "cg_visual_reconstruction": {
        "aux": ["latex-layout-template", "latex-build-repair"],
        "why": "rendered fidelity is judged on the built PDF",
    },
    "cg_others": {
        "aux": ["latex-build-repair"],
        "why": "any generated artifact still has to build",
    },
    # Compilation Repair
    "cr_bibliography_pipeline_drift": {
        "aux": ["latex-consistency-sync"],
        "why": "bibliography routing touches citation consumers",
    },
    "cr_delayed_root_cause_localization": {
        "aux": ["latex-source-understanding"],
        "why": "first failure owner must be located before editing",
    },
    "cr_input_asset_path_drift": {
        "aux": ["latex-source-understanding"],
        "why": "asset ownership has to be resolved from source",
    },
    "cr_macro_package_binding_failure": {
        "aux": ["latex-source-understanding"],
        "why": "macro/package binding is diagnosed from the preamble graph",
    },
    "cr_multi_round_build_convergence": {
        "aux": [],
        "why": "repair-only: iterate the configured build until it converges",
    },
    "cr_pdf_anchor_counter_conflict": {
        "aux": ["latex-layout-template"],
        "why": "the defect is visible only in the rendered page/counter state",
    },
    "cr_reference_namespace_drift": {
        "aux": ["latex-consistency-sync"],
        "why": "label/reference namespaces are a consistency invariant",
    },
    "cr_token_mode_corruption": {
        "aux": ["latex-source-understanding"],
        "why": "corruption is localized by reading raw source spans",
    },
    # Typesetting and Formatting
    "tf_column_mode_switch": {
        "aux": ["latex-build-repair"],
        "why": "column-mode changes commonly break floats and build",
    },
    "tf_docx_to_latex_reconstruction": {
        "aux": ["latex-grounded-authoring", "latex-build-repair"],
        "why": "content is reconstructed then built",
    },
    "tf_template_mode_migration": {
        "aux": ["latex-build-repair", "latex-source-understanding"],
        "why": "wrapper migration must preserve body carriers and compile",
    },
    # Global Consistency and Synchronization
    "gcs_cross_file_object_sync": {
        "aux": ["latex-source-understanding"],
        "why": "carriers are found by read-only discovery first",
    },
    "gcs_numeric_claim_sync": {
        "aux": ["latex-source-understanding"],
        "why": "numeric carriers are located before editing",
    },
    "gcs_reference_chain_sync": {
        "aux": ["latex-source-understanding"],
        "why": "reference chains are enumerated before rewriting",
    },
    "gcs_terminology_macro_sync": {
        "aux": ["latex-source-understanding"],
        "why": "macro/terminology carriers are located before editing",
    },
}


def load_skill_versions(repo_root: Path) -> dict[str, dict]:
    manifest = json.loads((repo_root / "skills/runtime/manifest.json").read_text())
    return {
        s["name"]: {"version": s.get("version", ""), "role": s.get("role", "")}
        for s in manifest["skills"]
    }


def build(repo_root: Path) -> tuple[dict, dict, list]:
    skills = load_skill_versions(repo_root)

    missing = [n for n in PRIMARY_BY_FAMILY.values() if n not in skills]
    if missing:
        raise SystemExit(f"skills referenced by the primary map are missing: {missing}")

    family_map = {
        "schema_version": "texagent-skill-map/v1",
        "description": (
            "Primary solving skill per task family. Each family is solved by one "
            "runtime family skill; the shared entry point selects it from the "
            "public task requirements."
        ),
        "families": {
            family: {
                "primary": name,
                "version": skills[name]["version"],
            }
            for family, name in PRIMARY_BY_FAMILY.items()
        },
    }

    subtype_map = {
        "schema_version": "texagent-skill-map/v1",
        "description": (
            "Default auxiliary skill per task subtype. Auxiliary skills are what "
            "the orchestrator loads on top of the family skill. They are defaults "
            "derived from the task definitions, not a requirements list, and the "
            "orchestrator may choose differently at runtime."
        ),
        "subtypes": {
            subtype: {
                "aux": [{"name": n, "version": skills.get(n, {}).get("version", "")} for n in spec["aux"]],
                "why": spec["why"],
            }
            for subtype, spec in AUX_BY_SUBTYPE.items()
        },
    }

    rows = []
    for line in (repo_root / "dataset/test-750.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        case = json.loads(line)
        family, subtype = case["task_family"], case["task_subtype"]
        if family not in PRIMARY_BY_FAMILY:
            raise SystemExit(f"unknown task_family {family!r} in case {case['case_id']}")
        if subtype not in AUX_BY_SUBTYPE:
            raise SystemExit(f"unknown task_subtype {subtype!r} in case {case['case_id']}")
        primary = PRIMARY_BY_FAMILY[family]
        rows.append(
            {
                "case_id": case["case_id"],
                "task_family": family,
                "task_subtype": subtype,
                "skill": {"name": primary, "version": skills[primary]["version"]},
                "aux": subtype_map["subtypes"][subtype]["aux"],
                "aux_policy": "orchestrator_selected",
            }
        )
    return family_map, subtype_map, rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default=Path(__file__).resolve().parents[1])
    ap.add_argument("--check", action="store_true", help="verify committed files are current")
    args = ap.parse_args()
    root = Path(args.repo_root)

    family_map, subtype_map, rows = build(root)
    outputs = {
        root / "mapping/family_skills.json": json.dumps(family_map, indent=2) + "\n",
        root / "mapping/subtype_skills.json": json.dumps(subtype_map, indent=2) + "\n",
        root / "mapping/case_skills.jsonl": "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
    }

    if args.check:
        stale = [str(p) for p, text in outputs.items() if not p.exists() or p.read_text() != text]
        if stale:
            print("stale mapping files: " + ", ".join(stale))
            return 1
        print(f"mapping is current ({len(rows)} cases)")
        return 0

    for path, text in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        print(f"wrote {path.relative_to(root)}")
    print(f"{len(rows)} cases mapped across {len(family_map['families'])} families")
    return 0


if __name__ == "__main__":
    sys.exit(main())
