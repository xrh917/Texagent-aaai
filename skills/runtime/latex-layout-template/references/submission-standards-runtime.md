# Submission Standards Runtime

Use this reference for venue/template migration, layout repair intended for
submission, camera-ready cleanup, arXiv preparation, or publisher-production
tasks.

## Load Rules

The machine-readable source of truth is `config/submission_standards`. Load it
from the TexAgent repo when available:

```python
from latex_bench.config.submission_standards import load_submission_standard_registry

registry = load_submission_standard_registry()
```

If the import is unavailable inside a solver workspace, inspect the YAML files
under `config/submission_standards` or report that submission-standard assets
are unavailable. Do not invent venue rules from memory.

## Select Pack

Select a concrete selected submission standards pack:

- Use explicit venue/year from the task contract when present.
- If only venue is known, use the latest verified pack and report that choice.
- If no pack exists for the venue/year, use global rules only and report the gap.
- Benchmark work must preserve the case-pinned venue/year; do not silently
  upgrade a case to a newer venue pack.

Report the selected submission standards pack as `venue/year`, for example
`neurips/2025`, `iclr/2026`, `icml/2026`, `cvpr/2026`, `arxiv/tex_current`, or
`acm/taps_current`.

## Submission Standards Gate

Before finalizing, check and report these layers with concrete rule ids:

- `venue_compliance`: official template/style, mode, page limit, anonymity,
  front matter, bibliography or checklist placement.
- `visual_layout_quality`: overlap, clipping, large blank regions, column voids,
  tiny or unreadable tables/figures, broken front matter.
- `content_integrity`: no deletion or semantic rewrite of body text, numeric
  results, formulas, figures, tables, captions, labels, citations, bibliography,
  appendix, checklist carriers, or artifact statements.
- `checklist_and_reporting`: required checklist/disclosure/impact/limitations
  material is complete from paper evidence and not a TODO/template placeholder.
- `build_and_package_hygiene`: clean final source package, required inputs
  present, generated logs and agent scratch artifacts excluded.
- `artifact_reproducibility`: code/data/artifact claims match available files.
- `editing_discipline`: local layout control edits are allowed; delete-to-pass,
  template mutation, warning suppression, compatibility shims, and brute global
  formatting hacks are blockers.

Use rule ids from the loaded assets in the report, such as
`visual.no_major_overlap_or_clipping`,
`content.no_delete_to_pass`,
`checklist.required_checklist_complete`, and
`package.no_generated_intermediates_in_final_submission`.

For visual layout quality, carry PaperFit VTO defect ids through the report when
the script or manual page-image inspection identifies them. The preflight report
may expose mapped `submission_rule_ids`; preserve those ids in the final report
and risk ledger. Common mapped examples include
`paperfit_vto.A5_intra_column_vertical_void` for two-column column voids,
`paperfit_vto.B3_float_clustering` for collided or clustered floats, and
`paperfit_vto.D1_overfull_hbox` for severe overfull or visible margin overflow.
Do not replace these concrete ids with only broad phrases like "layout issue".

## Repair Priority

Handle fatal rules first: build/template gate, content integrity, major visual
defects, and source package blockers. Then handle major checklist/reporting and
artifact readiness items. Advisory editing-discipline rules guide repair
choices but should not be used to hide an unresolved fatal rule.
