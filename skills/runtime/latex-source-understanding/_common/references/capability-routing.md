# LaTeX Capability Routing

Use the first matching primary intent. These are reusable LaTeX capabilities, not evaluation-label adapters.

| User intent | Capability skill |
|---|---|
| understand a repository, answer read-only questions, audit labels/citations/macros/build state, plan impact without edits | `latex-source-understanding` |
| generate or rewrite a bounded artifact from repository evidence, such as a table, caption, paragraph, equation, algorithm, or structured summary | `latex-grounded-authoring` |
| diagnose and repair LaTeX build failures, missing refs/cites, duplicate anchors, or post-edit build regressions | `latex-build-repair` |
| convert templates, adjust venue/layout/front matter, fix visible layout problems, or inspect rendered PDF layout | `latex-layout-template` |
| generate evidence-only fact ledgers from a LaTeX paper, source tree, PDF, or extracted PDF text before GCS review | `latex-gcs-audit` |
| synchronize numbers, method names, terms, claims, labels, captions, tables, prose, equations, or formal statements across source carriers | `latex-consistency-sync` |

Shared tools live under `../_common` relative to each capability skill:

- `_common/scripts/build_latex_index.py`
- `_common/scripts/diff_scope_sentinel.py`
- `_common/scripts/summarize_latex_log.py`
- `_common/scripts/discover_compile_artifacts.py`
- `_common/scripts/convert_venue_template.py`

Use one primary capability at a time. Add a build check from `latex-build-repair` only when buildability or final diagnostics matter.
