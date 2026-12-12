---
name: latex-build-repair
description: Use when a LaTeX project has a compile failure, unresolved required log signature, broken reference/citation/bibliography/anchor/page-numbering/PDF-visible final-state anomaly, missing build dependency, or post-edit build regression that requires source-side repair. Do not use for prose-only edits, consistency sync, layout/template redesign, or audit-only explanations unless build repair is explicitly requested.
---

# LaTeX Build Repair

<!-- skill-section:purpose -->
Restore the current build with a local source repair.

## Reproduce the failure

Find the main file, configured build steps, bibliography backend, and allowed edit scope. Reuse the current build receipt if it already captures the failure. Otherwise run the checked build with the project's steps in order, using one `--step` per command.

```bash
python3 "<skill>/scripts/run_checked_build.py" \
  --repo "<project>" --root "<main.tex>" --step '<configured build command>'
```

<!-- skill-section:evidence -->
## Find the cause

Start with the exit code and first fatal error or persistent task-specific diagnostic from that build. Check the reported source and nearby definitions. Use the repair plan to find directly supported targets. Treat inventory-only findings as leads. For diagnosis, consult [Build diagnostics](_common/references/build-diagnostics.md), [Repair cases](references/repair-cases.md), or [Anchors and counters](references/anchor-counter-diagnostics.md).

<!-- skill-section:workflow -->
## Repair and rebuild

Fix the underlying problem with a local change that preserves the paper's content. When a later build exposes a different cause, inspect the new evidence before deciding on another edit. Use the configured build throughout, including its bibliography passes.

<!-- skill-section:closure-gate -->
## Verify the result

Require a fresh successful build and `closure_allowed: true`. Check any requested citation, reference, anchor, page number, or PDF outcome in the final artifacts.

<!-- skill-section:completion -->
Close when the requested failure is resolved in the final build.

<!-- skill-section:guards-report -->
## Deliver

Check the final diff and keep the requested source edits. Report the root, cause, fix, final build result, and any remaining blocker.
