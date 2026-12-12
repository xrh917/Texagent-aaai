---
name: latex-grounded-authoring
description: Create or reconstruct bounded, editable LaTeX artifacts from public instructions, local manuscript evidence, screenshots, PDFs, or supplied text. Use for visual algorithm/table/equation/diagram reconstruction, localization, grounded scientific prose or math, and anchor-bounded insertion when exact content authority, local notation, compilation, and rendered fidelity must be closed with a small deterministic tool budget.
---

# LaTeX Grounded Authoring

## Understand the task

Identify the requested change, target file, and insertion or replacement point. Read the nearby source and any material supplied by the user.

For writing, summaries, and translation, read [Content](references/content.md). For image or PDF reproduction, read [Reconstruction](references/reconstruction.md).

## Make the edit

Save the user instruction verbatim as a task file. Use a temporary directory outside the project for the tool outputs. Substitute real paths for the placeholders.

```bash
python3 "<skill>/scripts/cg_route.py" \
  --root "<project>" --source "<target relative to project>" \
  --task-file "<task file>" --output "<work>/route.json" \
  --evidence-output "<work>/source.txt" --contract-output "<work>/contract.json"
```

Read the source excerpts and run the returned commands in order. When the tool returns separate apply and close commands, run both. Resolve an ambiguous location or look up missing evidence before editing. For new content, write one complete LaTeX fragment and let the tool place it.

## Check the result

After a fresh build, open the rendered pages for the edit and its surroundings. Check completeness, symbols, reading order, float placement, and whether formulas and tables fit. For reproduction, open the candidate crop when supplied and compare it with the reference and enlarge unclear details. A successful automated check still calls for opening the images.

Make any needed local correction within the requested scope and check the new rendering. Use the tool's recheck or replacement instructions if supplied.

## Deliver

Review the diff and clean up scratch files and new build products, preserving existing files and requested outputs. Report what changed, what you verified, and any unresolved issue. If the tool could not produce a view of the edited region, report that gap.
