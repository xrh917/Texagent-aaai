# Anchor, Counter, And Page-Numbering Diagnostics

Use this reference only when logs, source search, or PDF evidence suggest duplicate destinations, broken anchors, suspicious page numbering, or appendix/frontmatter/backmatter transition defects.

## Owner Candidates

Inspect local windows around:

- `\appendix`, `\frontmatter`, `\mainmatter`, `\backmatter`;
- `\pagenumbering`, `\setcounter{page}`, `\addtocounter{page}`;
- `\phantomsection`, `\refstepcounter`, custom theorem/listing/algorithm counters;
- `\renewcommand{\theH...}` and other `hyperref` anchor definitions;
- labels near sectioning, floats, bibliography, appendix, and generated checklist/supplement pages.

## Evidence Pattern

Use these signals to corroborate a source candidate:

- fresh log duplicate-destination or hyperref warning;
- final-state inspector finding;
- repeated or restarted visible page numbers in PDF text/image evidence;
- unresolved refs to labels owned by the suspicious transition;
- task contract naming final-state, anchor, page-numbering, or PDF-visible anomalies.

A transition-adjacent page reset without corroborating evidence remains an open
owner. Lack of a log warning is not evidence of intent and does not permit
successful closure.

## Repair Bias

- Prefer removing unnecessary page/counter resets or fixing the owned `\theH*` definition.
- Preserve template-required page-numbering resets only when template policy,
  task contract, class behavior, or verified PDF requirements corroborate them.
- Treat a source comment as a reason to inspect, never as sufficient
  classification evidence by itself.
- Do not suppress `hyperref` diagnostics as the repair.
- Do not edit labels/cite keys unless evidence identifies the intended existing owner.

## Classification

Classify each suspicious cluster as:

- `closed`: fresh build/PDF/source evidence shows the owner is repaired;
- `out_of_scope`: the owner is forbidden or outside allowed files;
- `unknown`: evidence is insufficient and the next edit would be speculative;
- `diagnostic_only`: the finding is cosmetic or not part of this repair objective.

`unknown` and an uncorroborated `diagnostic_only` classification block successful
closure. The checked-build receipt must report no open owner before completion.
