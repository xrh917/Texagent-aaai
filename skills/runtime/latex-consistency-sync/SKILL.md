---
name: latex-consistency-sync
description: Synchronize linked LaTeX titles, objects, terminology, entity or model names, macros, notation, numeric facts, tables, references, citations, and claims with bounded discovery and preservation checks. Use for Global Consistency and Synchronization edits where one requested change may have related carriers or same-looking decoys.
---

# LaTeX Consistency Sync

## Identify the change

Record the target object or fact, its anchor, and the exact requested change. Read [Synchronization](references/sync.md) for identity rules and controller inputs.

| Task | Start with |
| --- | --- |
| Title or labeled object | `scripts/object_sync_controller.py prepare` |
| Value, count, or parameter | `scripts/numeric_sync_controller.py prepare` or the unique-value helper |
| Term, entity, version, or macro | `scripts/fact_graph_controller.py prepare` |
| Citation identity or claim support | [Citation integrity](citation-integrity/SKILL.md) |

## Review and apply

Keep controller files outside the manuscript repository. Review the candidates in the tool output. Update passages that carry the same requested fact and preserve separate objects, conditions, and historical mentions. Resolve ambiguous candidates using the anchor and source context.

Submit decisions through the same controller. Use its default replacement where it matches the request. Give only local replacements when wording must be adapted.

## Check the diff

Confirm the requested changes and preserved occurrences using the controller's result and the source diff. For a source-only synchronization, this is the verification step. Report the changed paths, a relevant preserved occurrence, and any unresolved ambiguity.
