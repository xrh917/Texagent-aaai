# Layout Report Schema

Use this stable final report schema for layout/template tasks.

## Required Fields

1. `source/root/main file`: source root, detected main file, and any override used.
2. `target layout/template and mode`: target id or template path, column mode, and `review-anonymous`, `camera-ready`, or `preserve-source`.
3. `build command, engine, and bibliography pipeline`: command run or blocker if not run.
4. `files changed`: source files changed, excluding generated artifacts.
5. `target adjustments made`: class/style options, wrapper, front matter, floats, margins, bibliography, checklist, appendix, or path changes.
6. `Layout Objective & Risk Ledger`: layout objective, risk ledger status, inspect pages or regions, blocking defect classes, and any third-round reason.
7. `script visual preflight`: `tf_visual_preflight.py` report path or unavailable reason, pages analyzed, flagged pages, priority pages, priority objects, `source_findings`, source/checklist gate status, wide-table/wide-tabular gate status, star-float neighbor gate status, gatekeeper decision, defect families, severity, and fixed or unresolved major/critical defects.
8. `PDF/page-image evidence inspected`: PDF path, rendered page-image paths or screenshot tool output, page numbers or regions inspected, flagged pages opened, and classification for page 1/front matter when front matter was touched; include the affected-page re-render classification for any single-column table overflow and the float-page plus neighbor-page classifications for any `table*`/`figure*` repair; state if rendering was blocked.
9. `compile status`: success/failure and key log diagnostics.
10. `content-integrity`: no delete-to-pass result for figure/table/includegraphics/caption/label/citation/bibliography/checklist/appendix carriers, plus checklist TODO/placeholder status for venue tasks; explicitly name any `C1-checklist-placeholder-token`, `E1-source-template-endmatter-residue`, or `E2-source-template-compatibility-shim` source/checklist gate finding.
11. `wide-table/wide-tabular gate`: pass/fail/unavailable status, any single-column table overflow, `D1-right-margin-overflow`, severe `Overfull \hbox`, tabular footprint owner, repair action, and whether the affected page was re-rendered.
12. `star-float neighbor gate`: pass/fail/unavailable status after any `table*`/`figure*` repair, whether target overflow fixed is not enough was checked, float page and neighbor/boundary pages inspected, table* float/body overlap, table_text_overlap, A4-column-imbalance, A5-column-void, A2-trailing-whitespace, appendix/reference boundary, visual_blocker_cap, negative `\vspace`, and remaining repair action.
13. `remaining warnings or layout risks`: severe overfulls, visible risks, missing assets, or manual review needs.
14. `generated artifacts removed or excluded`: artifacts intentionally left out of the final diff.
15. `unresolved manual follow-ups`: only items not safely inferable from source evidence.

## Style

Keep the report factual and short. Do not replace it with a raw build log or a narrative diary.
