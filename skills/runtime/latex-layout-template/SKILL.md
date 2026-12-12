---
name: latex-layout-template
description: "Use when the main goal is LaTeX rendered layout or Typesetting & Formatting work: venue/template migration, front-matter formatting, margins, single/two-column conversion, floats, bibliography/checklist placement, doc/PDF/image-to-LaTeX reconstruction, or visible PDF layout repair. Do not use for pure compile repair unless it blocks a layout/template task, semantic consistency propagation, claim/value edits, prose polishing, or source-only analysis with no requested layout modification."
---

# LaTeX Layout and Templates

## Establish the target

Identify the main file, build setup, target template or layout, submission mode, and pages or objects in scope. Run the quick check to identify which parts need closer inspection.

```bash
python3 "<skill>/scripts/tf_layout_quick_gate.py" --workspace "<project>" --main "<main.tex>"
```

Use [Visual layout](references/visual-feedback-loop.md) for page and object checks, [Template conversion](references/venue-targets.md) for venue changes, and [Document conversion](references/doc-to-latex.md) for PDF, image, or document reconstruction.

## Make the change

For a template migration, use the target sample to set the wrapper, front matter, and ordering of references, checklist, appendix, and supplement. Work with copies of official assets. For local layout repairs, trace the affected object to its source and adjust it in place. Preserve scientific content and its labels and references.

## Build and open the pages

```bash
python3 "<skill>/scripts/tf_layout_closure.py" --workspace "<project>" \
  --main "<main.tex>" --target "<target>" --mode "<mode>" --evidence-dir "<work>"
```

Use the build and preflight output to open the affected pages, nearby pages, and flagged objects. Check front matter after a front-matter edit and neighboring pages after moving a float. Compare the rendering with the requested layout. Fix any local defect and verify the changed pages again. Use the project's configured build if it differs from the tool's build, then pass `--skip-compile` to check its fresh outputs.

## Deliver

Check the diff for unintended content or generated files. Report the target and mode, build result, inspected PDF pages, and remaining blockers. For submission work, report the applicable standards checked.
