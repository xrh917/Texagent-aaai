# Task → skill mapping

Three generated files link every benchmark case to the runtime skill that solves
it. Rebuild them with `python scripts/build_skill_mapping.py`; `--check` verifies
the committed copies are current, and `tests/test_skill_mapping.py` enforces the
same invariants.

## `family_skills.json`

The deterministic part. Each task family has exactly one runtime family skill,
taken from `skills/runtime/manifest.json`:

| Task family | Skill |
| --- | --- |
| `project_understanding` | `latex-source-understanding` |
| `end_to_end_repository_closure` | `latex-submission-review` |
| `content_generation` | `latex-grounded-authoring` |
| `compilation_repair` | `latex-build-repair` |
| `typesetting_formatting` | `latex-layout-template` |
| `global_consistency_sync` | `latex-consistency-sync` |

## `subtype_skills.json`

The auxiliary skill (or none) that the orchestrator loads on top of the family
skill for a subtype, with a one-line `why` for each row. These are **defaults**,
not requirements: at run time the orchestrator may load a different auxiliary
skill, or none. Any evaluation that fixes them should say so.

## `case_skills.jsonl`

One line per case — 750 lines — joining the prompt file to the two tables above:

```json
{"case_id": "cr_2504.08150v1_001",
 "task_family": "compilation_repair",
 "task_subtype": "cr_bibliography_pipeline_drift",
 "skill": {"name": "latex-build-repair", "version": "v3.2.11"},
 "aux": [{"name": "latex-consistency-sync", "version": "v3.3.1"}],
 "aux_policy": "orchestrator_selected"}
```

## Why the skill name is not inside the prompt

`dataset/test-750.jsonl` holds only `case_id`, `task_family`, `task_subtype`,
`difficulty`, and `public_instruction`. Naming the skill inside the prompt would
hand the agent the routing decision, which the shared entry point is supposed to
make from the public task requirements. Keeping the mapping separate supports
both protocols: a fixed protocol (`--with-skills`) and a free protocol where the
orchestrator selects.
