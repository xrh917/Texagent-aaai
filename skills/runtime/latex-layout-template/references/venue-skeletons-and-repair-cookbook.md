# Venue Skeletons And Repair Cookbook

Use this reference for template conversion when the target sample is incomplete,
or when `tf_visual_preflight.py` reports PaperFit VTO defects that need a local
LaTeX source owner.

## Wrapper Skeleton

Always prefer the provided target sample, README, class/style guide, and local
assets. These skeletons are fallback construction plans for common TF venue
migration tasks.

### AAAI Wrapper Skeleton

Order:

1. AAAI class/style and target-supported options.
2. Target title, author, affiliation, abstract, keywords, and mode metadata.
3. Preserved source body carriers through `\input`/`\include` where possible.
4. Acknowledgments only when target mode permits them.
5. Main references with the target bibliography style.
6. Appendix or supplement only when source material exists and the target allows it.

Do not add a NeurIPS checklist to an AAAI conversion unless the AAAI target
assets explicitly require an equivalent checklist. Preserve appendix and
supplement carriers, but remove source-template supplement title macros and page
resets that the AAAI target does not support.

### NeurIPS Wrapper Skeleton

Order:

1. NeurIPS class/style and target-supported options.
2. Target title, author, affiliation, abstract, and mode metadata.
3. Preserved source body carriers through `\input`/`\include` where possible.
4. Main references with the target bibliography style.
5. NeurIPS checklist when the target venue is NeurIPS or NIPS.
6. Appendix.
7. Supplement.

For NeurIPS/NIPS conversion, place the checklist after the main references and
before appendix or supplement unless the provided target template says
otherwise. Preserve the checklist carrier, but do not bulk-fill answers or
replace checklist instructions with generic NA answers.

## Source Owner Map

Use this table after page-image classification or script preflight. The repair
action should be local to the source owner unless the target wrapper is the
actual owner.

| defect | source owner | repair action |
| --- | --- | --- |
| A5 intra-column void | float placement, hard page break, section boundary, bibliography/checklist boundary, or wrapper column mode | remove stale source page breaks, use target-supported float placement, reroute appendix/checklist boundary, or repair the wrapper before adding spacing hacks |
| B3 float clustering | adjacent figure/table environments, star-floats, float placement options, caption-object pairing | separate or reflow clustered floats while preserving caption-object pairs; demote or promote `figure*`/`table*` only when target column width requires it; run the star-float neighbor gate after any star-float change |
| D1 overfull hbox | table column spec, figure width, long equation, URL/code identifier, bibliography entry, or wrapper column width | repair visible overfull locally; use width-aware columns, line breaks, `tabularx`/`p{}`/`makecell`, safe URL breaking, or equation alignment before global shrink commands |
| D1-right-margin-overflow or single-column table overflow | single-column table environment, raw tabular footprint, table column spec, local width macro, or float class | run the wide-table/wide-tabular preflight gate; do not promote a single-column overflow repair to `table*` until local width repairs are infeasible or unreadable; use `table* when the object genuinely needs both columns`, otherwise keep the single-column table and fit the tabular footprint with `tabularx`, `p{}` columns, `makecell`, line breaks, reduced `\tabcolsep`, or `\columnwidth`/`\linewidth`; re-render the affected page and, for `table*`, run the star-float neighbor gate |
| E template residue | document class/options, source style macros, source endmatter macros, source bibliography style | replace with target class/style/bibliography controls; remove compatibility shims such as fake source-template macros |
| front-matter collision | document class/options, author/title macros, abstract/keyword placement, venue notice | repair wrapper and re-render page 1 before unrelated body edits |

## Wide-Table/Wide-Tabular Preflight Gate

Use the wide-table/wide-tabular preflight gate before finalizing a two-column
venue conversion. A single-column table must fit the active `\columnwidth` or
local `\linewidth`; a raw tabular footprint that still assumes page
`\textwidth` is a source-owner defect.

Decision rule:

- do not promote a single-column overflow repair to `table*` until local width
  repairs are infeasible or would make the table unreadable;
- promote to `table* when the object genuinely needs both columns` and the
  target template supports a full-width float;
- otherwise keep the object local and repair the table body with `tabularx`,
  `p{}` columns, `makecell`, line breaks, reduced `\tabcolsep`, or shorter
  column headings;
- never use global `\small`, `\resizebox{\textwidth}{!}{...}`, `\sloppy`, or
  blanket spacing changes before the table/tabular source owner is known;
- never leave negative `\vspace` beside a promoted star-float without
  re-rendering the neighboring body text.

Evidence rule:

- map `D1-right-margin-overflow`, severe `Overfull \hbox` above 35pt, or a
  page-image right-margin collision to the source table/tabular owner;
- re-render the affected page after the local patch and classify it before
  moving on.

Star-float neighbor gate:

- target overflow fixed is not enough;
- inspect the `table*` page, the previous/next text-flow pages, and changed
  bibliography, appendix, supplement, or checklist boundaries;
- block finalization on table* float/body overlap, table_text_overlap,
  A4-column-imbalance, A5-column-void, A2-trailing-whitespace,
  appendix/reference boundary, or visual_blocker_cap;
- if a star-float causes overlap or a large void, first remove local negative
  spacing and reconsider a readable single-column repair before editing
  unrelated body text.

Width macro substitutions:

- `\textwidth -> \linewidth` inside nested boxes, minipages, captions, and local
  containers where the current line width is the correct owner.
- `\textwidth -> \columnwidth` for ordinary one-column floats or tables inside a
  two-column target when the object should occupy one column.
- Keep `\textwidth` for true full-width floats, wrappers, or page-level
  containers when the target template expects full text width.

## Repair Discipline

- Wrapper patch before body patch for venue migration.
- Target class/options before float tuning.
- Target endmatter order before page-break tuning.
- Source owner before global spacing.
- Evidence-backed checklist answer before checklist text edits.
- Report unresolved blockers instead of deleting carriers.
