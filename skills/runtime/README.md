# Runtime solving skills

Seven skills: one shared orchestrator and one family skill per task family.

| Skill | Version | Role |
| --- | --- | --- |
| `texagent-latex-workflow` | v1.0.0 | shared entry point; routes the task and loads a family skill |
| `latex-source-understanding` | v3.1.1 | read-only repository analysis, evidence closure |
| `latex-submission-review` | 2.0.2 | review-only submission readiness, anonymity and venue rules |
| `latex-grounded-authoring` | v3.2.7 | bounded generation and reconstruction of LaTeX artifacts |
| `latex-build-repair` | v3.2.11 | smallest evidence-supported repair of a failing build |
| `latex-layout-template` | v3.1.18 | template migration, column mode, floats, rendered layout |
| `latex-consistency-sync` | v3.3.1 | propagate one fact across all carriers, protect decoys |

`manifest.json` records name, version, path, role, and a source-tree hash for each
skill.

## Shared workflow

Every family skill follows the same contract: reconstruct the requirements and
repository constraints, locate the owning files and the artifacts that depend on
them, make one bounded change, then close Run, Synchronization, and Delivery
Closure, and finally inspect the diff against the Preservation constraints.

## Not included

Case-authoring and skill-evolution tooling are development-side and are not part
of this release. `skills/` therefore contains only what an agent needs to solve a
task, not what was used to build the benchmark.
