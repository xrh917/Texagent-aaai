# Dataset Format

`dataset/test-750.jsonl` holds all 750 task prompts. `dataset/examples/` holds six
complete cases, one per task family, each with its fixture. The selection is recorded in
`dataset/examples/manifest.json`.

## Directory Layout

```text
dataset/
  <task_family>/
    manifest.json
    cases/
      <case_id>.json
    fixtures/
      <case_id>/
        repo/
```

Each case JSON points to its fixture through `repo_snapshot.root_dir`. In the public release this path is repository-relative, for example:

```json
"repo_snapshot": {
  "root_dir": "dataset/content_generation/fixtures/cg_texpert_30/example_case/repo",
  "main_tex": "main.tex",
  "build_entry": "main.tex"
}
```

## Manifest

Each `dataset/<task_family>/manifest.json` is the release index for one family. It records:

- `task_family`: the released family name
- `total_cases`: the family case count (`100` for PU, `50` for E2E, and `150` for each other family)
- `cases`: the canonical case inventory for that family
- `canonical_runtime_jsonl` and `compat_jsonl`: aggregates rebuilt from the canonical cases

## Case Fields

Case files are JSON objects. Public cases commonly include:

- `schema_version`
- `case_id`
- `task_family`
- `task_subtype`
- `difficulty`
- `prompt.public_instruction`
- `repo_snapshot`
- `scope`
- `expected_output_format`
- `success_conditions`
- family-specific payloads and hidden evaluation contracts

Some families also include `reference_diff`, `required_to_fix`, or `required_to_preserve` because the public sample is intended to be inspectable and evaluator-ready.

## Fixtures

Fixtures are complete LaTeX repositories needed by released cases. They are included or referenced through repository-relative paths so evaluators do not depend on private repo pools or absolute local paths.

## Non-Release Families

The anonymous paper release exposes six task families. The private Development-250 pool and internal authoring artifacts are not part of the public `dataset/` release.
