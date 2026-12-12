# Venue Targets

Use this reference for template or venue conversion. Prefer the user-provided template over remembered venue rules.

For compact wrapper skeletons and defect-to-LaTeX repair actions, also read
`venue-skeletons-and-repair-cookbook.md`.

For submission work, consult [the submission standards registry](submission-standards-runtime.md) for the venue/year and rules in scope. Use [the asset checklist](template-assets-and-checklists.md) when transferring forms or template dependencies.

## Target Discovery

Read, in order:

1. task prompt and target id;
2. provided template sample `.tex`;
3. template README or author guide;
4. `.cls`, `.sty`, `.bst`, and required asset files;
5. source project wrapper only after the target requirements are known.

## Compact Venue Checklist

For each target, determine:

- document class or style package and required options;
- review/camera-ready/preprint mode semantics;
- anonymous front matter requirements;
- bibliography style and BibTeX/Biber pipeline;
- page, margin, column, and float expectations;
- required checklist, ethics, limitations, CCS, keywords, or supplement placement;
- source-venue residue that must disappear in the rendered PDF.

## Target Endmatter Order

For every venue conversion, derive target endmatter order from the target template, README, author guide, or sample source, not the source template. Do not preserve source-template endmatter controls unless the target explicitly supports them.

Default target endmatter order when the target is silent: main content -> acknowledgments/funding if allowed by mode -> main references -> target-required forms or checklist -> appendix/supplement. Treat source supplement title macros, source checklist macros, `\maketitlesupplementary`, page resets near appendix/supplement, and source-driven appendix/supplement ordering as suspicious source-template endmatter controls. Remove or replace them with target-supported wrappers before tuning page breaks.

## NeurIPS/NIPS Checklist Requirement

Apply this NeurIPS/NIPS conversion only rule when the target venue is NeurIPS or NIPS. Do not generalize it to CVPR, ICLR, ACL, AAAI, or other targets unless that target template explicitly requires an equivalent checklist.

- In `review-anonymous` or `camera-ready` NeurIPS/NIPS conversion, discover and include the required checklist.
- If the provided template includes `checklist.tex`, copy it into the target workspace and include it from the compiled entrypoint at the target-supported location.
- If the target is NeurIPS/NIPS and no checklist asset is provided, create a minimal target-compatible checklist placeholder unless the user explicitly forbids adding submission materials.
- Place the checklist after the main references and before appendix or supplement material unless the provided target template gives a different explicit order.
- Render and inspect the checklist pages; source inclusion without rendered checklist pages is not enough.

## Template Conversion Pattern

1. Build a venue-neutral structure summary: title, authors, abstract, keywords, acknowledgments, body, figures, tables, equations, citations, bibliography, appendix, supplement, checklist.
2. Create an isolated target workspace.
3. Copy template assets; never edit upstream official template files in place.
4. Generate a target wrapper that imports or includes preserved body content.
5. Adapt front matter and bibliography to target semantics.
6. Remap image and input paths relative to the target workspace.
7. Compile, render page images, inspect PDF pages, and repair locally.

## Wrapper Skeleton Shortcuts

Use the target template sample first. When the sample is ambiguous, use the
Wrapper Skeleton guidance in `venue-skeletons-and-repair-cookbook.md` as a
fallback for AAAI, NeurIPS, and similar two-column ML venues.

- AAAI Wrapper Skeleton: target class/style and front matter -> abstract/body
  carriers -> acknowledgments if allowed by mode -> main references -> appendix
  or supplement only if the source has them; no NeurIPS checklist unless the
  AAAI target assets explicitly require an equivalent checklist.
- NeurIPS Wrapper Skeleton: target class/style and front matter -> abstract/body
  carriers -> main references -> checklist when target venue is NeurIPS or NIPS
  -> appendix -> supplement.

The wrapper skeleton is a construction plan, not a reason to rewrite body
sections. Preserve body, float, bibliography, checklist, appendix, and
supplement carriers unless the target template requires a local wrapper change.

## Target Wrapper Column Mode

Use the target template sample as the source of truth for `\documentclass` and package options. Do not carry source-template column options into the target wrapper just because they existed in the source.

For NeurIPS/NIPS conversion, remove source `twocolumn` from an `article` wrapper unless the provided target template sample explicitly uses it. NeurIPS/NIPS styles normally own the title/front-matter and column transition; keeping source `twocolumn` can create a column-mode conflict where title, author, abstract, venue notice, and first body text collide on page 1.

After changing class/options for any target, render page 1. If the title/abstract/body collision remains, treat it as a wrapper-level column-mode blocker before touching body content.

## Column and Float Policy

- Use `\columnwidth` or `\linewidth` for ordinary one-column content in two-column targets.
- Use `figure*` or `table*` only for true wide content that benefits from both columns.
- Do not promote pipelines, experiment plots, appendix samples, or ordinary tables to full width just to avoid local repair.
- Prefer readable table structure over extreme scaling.
