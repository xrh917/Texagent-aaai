# Visual Feedback Loop

Use this reference for any task where rendered layout matters. Compile success is evidence of buildability, not evidence of correct layout.

## Required Artifacts

- build log;
- actual produced PDF path discovered from the workspace;
- PaperFit-style full-page script visual preflight report from `_common/scripts/tf_visual_preflight.py` when feasible, including source_findings when source-root/main-tex are supplied;
- rendered page images for the minimal page-image set.

If an artifact cannot be produced, record the blocker and do not claim visual success.

Create one external evidence directory before rendering or running preflight. Keep page images, preflight reports, and temporary notes outside the workspace so they cannot enter the final diff:

```bash
EVIDENCE_DIR="${EVIDENCE_DIR:-$(mktemp -d /tmp/texagent-layout-evidence-XXXXXX)}"
```

Use the shared helper unless an equivalent PDF viewer or screenshot tool is available and recorded:

```bash
python _common/scripts/render_pdf_pages.py \
  --pdf <root>.pdf \
  --out "$EVIDENCE_DIR/pages" \
  --pages 1,2,last
```

For suspicious pages, rerun it with explicit pages such as `--pages 1,4,8-10,last`. Open the produced PNGs before claiming the layout is correct. `pdfinfo`, `pdftotext`, and compile logs are useful side evidence, but they do not replace page-image inspection for layout tasks.

## Script Visual Preflight

After a successful compile, run the shared PaperFit-style full-page script visual preflight before manual visual inspection when feasible:

```bash
python _common/scripts/tf_visual_preflight.py \
  --pdf <root>.pdf \
  --out "$EVIDENCE_DIR/tf_visual_preflight" \
  --log <root>.log \
  --source-root . \
  --main-tex <root>.tex
```

It is the all-page script/CV/source scan for this skill. It renders/analyzes all pages, scans `pdftotext -layout`, the LaTeX log, and reachable source files, and reports flagged pages, priority pages, priority objects, source_findings, defect family, severity, metrics, and a gatekeeper decision. If required local tools are unavailable, record `script visual preflight unavailable: <reason>` and continue with bounded page images; do not invent scanner output.

Use this defect family taxonomy for the preflight and for visual repair notes:

- A: near-empty/large whitespace/column void;
- B: float placement/size/stacking/tiny figures;
- C: consistency/checklist/template asset polish;
- D: overflow/clipping/margin contact;
- E: template/venue migration residue.

Use the defect-to-LaTeX mapping in
`venue-skeletons-and-repair-cookbook.md` before patching: map each flagged page
or priority object to a source owner and repair action, then make a local LaTeX
change. Do not treat the defect table itself as the deliverable.

The all-page script/CV scan is cheap evidence, not permission for unbounded manual inspection. It does not count as an extra visual render/inspection round. Its flagged pages and priority pages must be added to the minimal page-image set, and manually opened priority pages do count as inspected page evidence. Do not finalize while the PaperFit-style script visual preflight has unresolved major/critical findings or a non-`pass` gatekeeper decision unless each one is repaired or reported as an unresolved blocker with page/object and source-owner evidence.

The source/checklist gate is part of the same preflight. It emits `C1-checklist-placeholder-token` for checklist TODO/placeholder answers, `E1-source-template-endmatter-residue` for active old-template supplement/endmatter controls, and `E2-source-template-compatibility-shim` when old template macros are hidden behind shims such as `\providecommand{\maketitlesupplementary}`. These are source blockers: do not finalize with them, and do not treat rendered compile success as a substitute for removing the source owner.

## Wide-Table/Wide-Tabular Preflight Gate

Run the wide-table/wide-tabular preflight gate for two-column targets, venue conversions, and any compile log or preflight finding that points to right-margin overflow. A single-column table in a two-column target must not contain a tabular footprint wider than `\columnwidth` or the local `\linewidth`.

Treat any of these as blockers until fixed or explicitly reported:

- `D1-right-margin-overflow` on a page that contains a table, tabular, figure, equation, URL, or code-like identifier;
- severe `Overfull \hbox` above 35pt whose source line maps to a table or tabular region;
- page-image evidence where a single-column table crosses the right column margin, touches body text, or visually collides with the neighboring column.

Repair from the source owner, not from global spacing:

- use `table* when the object genuinely needs both columns` and the target class supports the placement;
- otherwise keep the object as a single-column table and shrink the tabular footprint with `tabularx`, `p{}` columns, `makecell`, manual line breaks, reduced `\tabcolsep`, or the correct local width macro;
- use the same rule for wide tabulars embedded in custom environments: fit the active `\linewidth`, not the page `\textwidth`, unless the wrapper intentionally creates a full-width float.

After each repair, recompile and re-render the affected page plus any changed float-boundary page. Classify the result before moving on: `Page image classification: page <n-or-region> = pass | blocker | follow-up-risk`.

## Star-Float Neighbor Gate

Run the star-float neighbor gate after any repair that creates or changes
`table*`, `figure*`, star-floats, float placement, or negative `\vspace`.
The rule is: target overflow fixed is not enough. The repair must not trade
`D1-right-margin-overflow` for a neighboring visual blocker.

Before promotion, do not promote a single-column overflow repair to `table*`
until narrower local repairs are infeasible or would make the table unreadable. When `table*` is used,
inspect the float page, the previous/next text-flow pages, and any changed
bibliography, appendix, supplement, or checklist boundary.

Treat these as blockers until fixed or explicitly reported:

- table* float/body overlap;
- table_text_overlap;
- A4-column-imbalance;
- A5-column-void;
- A2-trailing-whitespace;
- appendix/reference boundary;
- visual_blocker_cap;
- negative `\vspace` that masks or causes the float/body relationship.

Repair order:

1. remove or reduce local negative spacing before changing unrelated body text;
2. try a readable single-column repair with `tabularx`, `p{}` columns, `makecell`,
   line breaks, reduced `\tabcolsep`, or shorter headings;
3. if the object truly needs both columns, keep the star-float and adjust only its
   local placement, caption spacing, or adjacent float stack;
4. re-render the float page plus changed neighbor/boundary pages and classify
   each opened page before moving on.

## Layout Objective & Risk Ledger

Before editing, write a short Layout Objective & Risk Ledger so screenshots are checked against a target instead of skimmed. Keep it in working notes, the final report draft, or an external evidence file under `$EVIDENCE_DIR`; do not create `.texagent_layout_risk_ledger.md` in the workspace. Include:

- layout objective: the rendered end state, target template/venue, mode, and deliverable;
- risk ledger: likely layout risks from the task, source wrapper, template assets, and changed regions;
- inspect pages or regions: minimal page-image set and any pages implied by logs or user reports;
- blocking defect classes: defects that would prevent completion for this task.

Keep it brief. Update the risk ledger after every render or repair: mark each risk as `pass`, `blocker`, `follow-up-risk`, or `not applicable`. Do not expand inspection beyond the ledger unless a new evidence source points there.

## Inspection Budget

Do not open every page image manually by default. Do not full-read every body section before evidence points there. Run the full-page script visual preflight when feasible, then start manual inspection with the minimal page-image set that covers the task contract and the Layout Objective & Risk Ledger. Expand manual inspection only when a preflight priority page/object, log line, screenshot, user report, changed float, missing asset, or suspicious boundary requires it.

An all-page script/CV scan is the exception to the manual inspection budget: it is required when feasible because it produces a bounded list of flagged pages, priority pages, and priority objects. It does not count as an extra visual render/inspection round unless the agent manually opens page images from that scan.

Use 2 visual render/inspection rounds by default: initial render plus one repair re-render. A third visual render/inspection round is allowed only when one of these conditions applies:

- page 1/front matter, document class/options, or column mode changed after the first repair;
- checklist, supplement, bibliography, appendix, or reference boundary was inserted or rerouted;
- the verification render revealed a new blocker that was not visible before the repair;
- rendering or page selection failed and the failed attempt is reported.

Record `Third-round reason: ...`, re-render only affected pages plus changed boundary pages, and update the risk ledger. The third-round reason must be specific enough to audit why the extra render was necessary. More than 3 visual render/inspection rounds is over budget unless rendering is unstable and the blocker is reported.

For each opened page image, classify the page as `pass`, `blocker`, or `follow-up-risk`:

- `pass`: no visible defect relevant to the requested layout contract.
- `blocker`: overlap, clipping, broken column mode, stale venue residue, missing required asset, wrong metadata visibility, missing bibliography/appendix/checklist, displaced float/caption, single-column table overflow, or severe diagnosed overfull that affects the page.
- `follow-up-risk`: minor warning or uncertain artifact that does not block the requested layout but should be reported.

Use this exact reportable shape for each inspected page: `Page image classification: page <n-or-region> = pass | blocker | follow-up-risk`.

Do not finalize while any inspected page is classified as `blocker`.

Do not finalize while the script visual preflight reports unresolved major/critical defects, source/checklist gate defects, or a non-`pass` gatekeeper decision. Treat those as blockers until repaired, or report them with the flagged/priority pages, priority objects, source_findings, defect family, source owner when known, and repair attempt.

After any title, author, affiliation, abstract, keyword, thanks, footnote, or venue-notice edit, page 1/front matter must be re-rendered and classified before moving on. The same rule applies after any document-class, package-option, or column-mode edit. Treat any collision among title, author block, footnotes, abstract, keywords, venue notice, or first body text as a front-matter blocker. In venue conversion, title/abstract/body collision is usually a wrapper-level column-mode conflict before it is a body-content problem. If page 1/front matter is a `blocker`, do not continue to unrelated pages until re-rendered page 1 is no longer a `blocker` or the blocker is explicitly reported.

## Pages To Inspect

Inspect the smallest minimal page-image set that covers the task:

- title/front-matter page;
- abstract and keywords;
- changed figures, tables, captions, wide floats, and pages implicated by the wide-table/wide-tabular preflight gate;
- bibliography boundary;
- appendix start;
- supplement and checklist pages;
- user-specified problem pages;
- priority pages from the PaperFit-style full-page script visual preflight;
- pages or source regions implicated by severe overfull/underfull log lines.

For doc-to-LaTeX, inspect every page for short documents. For long documents, inspect all complex pages plus a representative sample of plain text pages.

For venue/template conversion, always include at least the first page, the first body page after front matter, bibliography boundary, appendix/supplement start when present, and checklist pages when required by the target.

## Blocking Layout Defects

- clipping, overlap, unreadable text, or hidden content;
- old venue residue such as headers, footers, notices, or style names from the source template;
- broken single/two-column mode, bad column balance, or column-mode conflict;
- near-empty/large whitespace/column void;
- stranded blank pages;
- missing checklist, supplement, bibliography, appendix, or front-matter assets;
- displaced figure, table, caption, or equation;
- single-column table overflow, including a tabular footprint wider than the active column;
- anonymous/camera-ready metadata mismatch;
- unresolved major/critical script visual preflight defects;
- `Overfull \hbox` above 35pt that was not locally diagnosed and repaired or reported.

## Repair Order

1. Identify the source owner: wrapper, class/style option, front matter, included body file, figure/table environment, caption, equation, bibliography command, or appendix/checklist include.
2. Prefer local semantic fixes: correct width macro, wrapper option, target-supported author separator, path remap, `tabularx`/`p{}`/`makecell`, or proper float class. For wide tables, choose `table* when the object genuinely needs both columns`; otherwise keep a single-column table and fit the tabular footprint to `\columnwidth`/`\linewidth`.
3. Use the closed repair loop for each blocker: page image -> defect classification -> source owner -> local patch -> recompile -> re-render. For script findings, use the same loop with script priority page/object -> defect classification -> source owner -> local patch -> recompile -> rerun `tf_visual_preflight.py` or a targeted page render.
4. re-render the affected pages plus any changed boundary pages. For a front-matter blocker, the affected set always includes re-rendered page 1.
5. Record unresolved defects with source line, page/region, and repair attempt.

Avoid global spacing hacks until the source owner and rendered problem are known.

## Content Integrity Gate

Visual success cannot come from deleting hard content. Before finalizing, run a content-integrity/no delete-to-pass diff check against the starting source. Preserve figure/table/includegraphics/caption/label/citation/bibliography/checklist/appendix carriers unless the task explicitly scopes them out. For venue tasks, checklist TODO/placeholder content is a compliance risk; fill it from available evidence or report why it remains unresolved instead of treating it as harmless filler.
