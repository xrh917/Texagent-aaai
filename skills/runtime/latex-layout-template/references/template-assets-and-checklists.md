# Template Assets And Checklists

Use this reference when the target template has local assets, submission checklists, supplements, or mode-specific metadata.

## Asset Handling

- Copy required `.cls`, `.sty`, `.bst`, images, logos, bibliography styles, checklist files, and nested template resources into the target workspace.
- Preserve relative paths or rewrite them explicitly.
- Do not modify official template assets directly; patch wrappers or copied target workspace files.
- If an asset is required but missing, stop and report it.

## Checklist And Supplement Handling

- Copying a checklist is not enough; include it from the compiled target entrypoint when the target requires it.
- Derive target endmatter order from target template evidence, not from the source template. Do not preserve source-template endmatter controls such as source supplement title macros, checklist macros, page resets near appendix/supplement, or source-specific appendix/supplement ordering unless the target explicitly supports them.
- Place checklist and supplement material where the target template expects them, commonly after main references or in a separate supplement entrypoint.
- Scan checklist-like files for visible placeholders such as `TODO`, `[TODO]`, `\answerTODO`, or `\justificationTODO`.
- Layout-first checklist policy: preserve the checklist carrier when the target requires it, then make only evidence-backed checklist answer edits that are supported by the paper source.
- Do not bulk-fill checklist answers.
- Do not replace checklist instructions with generic NA answers.
- Fill only evidence-backed entries. For unverified entries, preserve the checklist carrier, use neutral author-follow-up text only when the target form requires a value, and report the follow-up.
- Do not invent ethics, compute, dataset, or limitation claims.
- The source/checklist gate in `tf_visual_preflight.py` must be clean before finalizing: `C1-checklist-placeholder-token` means checklist TODO/placeholder content remains; `E1-source-template-endmatter-residue` means old template supplement/endmatter controls remain; `E2-source-template-compatibility-shim` means an old template macro was hidden behind a shim such as `\providecommand{\maketitlesupplementary}` instead of being migrated. Do not finalize with any of these findings; do not finalize by relying on rendered compile success alone.

For NeurIPS/NIPS conversion only: when the target venue is NeurIPS or NIPS, `checklist.tex` is a target requirement in `review-anonymous` and `camera-ready` modes. If the template provides `checklist.tex`, include that file from the compiled entrypoint after the main references and before appendix or supplement material unless the provided target template gives a different explicit order. If it is not provided, create a minimal target-compatible checklist placeholder unless the user explicitly forbids adding submission materials. Do not generalize this requirement to non-NeurIPS venues.

## Mode Metadata

- `review-anonymous`: neutralize visible authors, affiliations, emails, acknowledgments, funding, contribution notes, and PDF metadata when possible.
- `camera-ready`: preserve authors, acknowledgments, funding, contribution notes, and camera-ready metadata.
- `preserve-source`: keep source metadata unless the task or target explicitly requires mode conversion.

## Final Check

Rendered PDF and page images must not show stale source venue names, source template headers, missing checklist pages, missing bibliography, or the wrong author visibility mode. The source/checklist gate must also report no `C1-checklist-placeholder-token`, `E1-source-template-endmatter-residue`, or `E2-source-template-compatibility-shim`; page images alone are not enough to prove checklist completion or template migration.
