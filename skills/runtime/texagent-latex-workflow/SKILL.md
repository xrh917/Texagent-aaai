---
name: texagent-latex-workflow
description: Route repository-level LaTeX tasks to the appropriate TexAgent family skill and coordinate evidence, scope, editing, build, rendering, and final verification. Use for LaTeX repository work spanning project understanding, submission-readiness review, content generation, compilation repair, typesetting/formatting, or global consistency synchronization.
---

# TexAgent LaTeX Workflow

Use this skill as the single entry point for repository-level LaTeX work. Select
one primary family skill from the routing table, load only that skill and its
declared references, and keep the task family explicit in the work record.

## Route the task

| Task shape | Primary skill |
| --- | --- |
| Read, explain, inventory, or plan changes without editing | `latex-source-understanding` |
| Submission, venue, anonymity, checklist, or delivery review | `latex-submission-review` |
| Create new manuscript content or structured LaTeX artifacts | `latex-grounded-authoring` |
| Repair a failing build or final diagnostic state | `latex-build-repair` |
| Fix layout, venue-template, rendering, or formatting constraints | `latex-layout-template` |
| Synchronize facts, labels, citations, numbers, or linked artifacts | `latex-consistency-sync` |

When a task combines families, choose the family that owns the requested
terminal state, then add the smallest supporting skill. For example, route a
venue conversion to `latex-layout-template` and use
`latex-submission-review` for the final delivery contract. Do not load all six
skills by default; route narrowly to preserve context and ownership.

## Establish the contract

1. Identify the repository root, main TeX entry point, build chain, requested
   artifact, allowed files, forbidden files, and preservation requirements.
2. Read the selected family's `SKILL.md` before editing. Load only the
   referenced files needed for the current case.
3. Build a bounded evidence index with `rg` and inspect the actual source,
   build log, rendered artifact, and relevant configuration.
4. Record unknowns instead of inferring hidden requirements.

## Execute and close

1. Keep changes within the authorized scope and preserve unrelated structure.
2. Use the family skill's verification workflow; a successful local compile is
   evidence, not the complete terminal condition.
3. Check source diff, build diagnostics, rendered output, cross-file carriers,
   and delivery requirements that apply to the selected family.
4. Remove generated artifacts from the repository workspace, report remaining
   blockers, and summarize the exact files and checks performed.

## Public package paths

The family skills are sibling directories under `../` from this skill. Shared
release resources are under each family skill's `_common/` directory. Use the
release-relative paths recorded in the selected skill rather than paths from a
development checkout.

Evolution and case-authoring skills are separate package capabilities. Invoke
them only when the user asks to evolve a skill or author/repair benchmark
cases; they are not runtime family routers.
