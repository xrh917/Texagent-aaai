# Diagnosing build failures

## Find the responsible source

Use the configured build's exit status and the raw log from the same run. Look for the first fatal error. A generated PDF may survive a failed build. Early-pass reference warnings can clear after the required bibliography and LaTeX passes. Validate persistent warnings in the final log.

`repair_plan.first_batch_edit_targets` identifies directly supported edits. An advisory inventory item calls for inspection if the task, current log, or PDF points to the same source. If several unrelated lines fail the same way, check their shared definition, package load order, or custom environment first. Examples of fatal TeX errors include misplaced alignment commands, runaway arguments, and emergency stops.

## Resources and citations

For a missing input, figure, or bibliography, check the selector and repository path before creating resources. For an unresolved key, compare `existing_key_candidates` with the intended reference first. Inspect the existing entry and nearby uses before correcting its spelling or namespace. Preserve the cited source and recover the correct selector. Check the engine and definition order before changing dependencies.

A page counter reset near an appendix or supplement may be intentional. Check the template and rendered transition, especially when a duplicate destination accompanies the reset. Inspect [anchor and counter diagnostics](anchor-counter-diagnostics.md) for the relevant checks.

## Inspect a build directly

If the checked receipt needs corroboration, use the current log and the actual build exit status:

```bash
python3 "<skill>/scripts/inspect_repair_final_state.py" \
  --repo "<project>" --root "<main.tex>" --log "<fresh log>" \
  --build-exit "<build exit code>" --mode triage
```
