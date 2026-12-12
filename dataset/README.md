# Dataset

## `test-750.jsonl`

750 task prompts, one JSON object per line:

| Field | Meaning |
| --- | --- |
| `case_id` | stable ID, `<family>_<source>_<number>` |
| `task_family` | one of the six families |
| `task_subtype` | subtype within the family |
| `difficulty` | `L1` / `L2` / `L3` by number of coupled requirements |
| `public_instruction` | the instruction the agent receives, verbatim |

The prompts are shipped without fixtures. A case is only runnable together with
its starting repository; see `docs/reproducibility.md`.

## `examples/`

One complete case per task family, each with the LaTeX repository it runs on,
so the benchmark can be exercised without downloading the full fixture set.
Paths inside `examples/cases/*.json` are repository-relative.

## Family counts

| Family | Cases |
| --- | ---: |
| Project Understanding | 100 |
| End-to-End Repository Closure | 50 |
| Content Generation | 150 |
| Compilation Repair | 150 |
| Typesetting and Formatting | 150 |
| Global Consistency and Synchronization | 150 |
