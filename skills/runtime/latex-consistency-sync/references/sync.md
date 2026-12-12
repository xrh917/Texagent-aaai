# Synchronizing LaTeX facts

## Identify the same fact

Start with the exact task anchor and requested old and new forms. A shared label, reference target, macro definition or use, citation key, or enclosing object can establish identity. For numeric facts, match the owner, predicate, dataset, split, horizon, metric, and aggregation as applicable. Textual equality alone identifies a candidate. Preserve sibling objects, compound names, historical values, comments, and unrelated conditions unless the request targets them.

A summary that restates a changed object's purpose or role may need an edit. A reference whose label and surrounding assertion still hold can stay as written. For numeric changes, preserve units and neighboring values. For sweeps, match the variable and conditions before changing a level. Apply the same judgment to separate occurrences of an acronym and its long form.

## Controller inputs

Use one controller per change. The options below belong to the scripts in the skill directory. Use absolute paths for temporary JSON files outside the project. Pass a file restriction only when the task supplies it.

| Controller | Arguments for `prepare` in addition to `--repo-root` and `--receipt` |
| --- | --- |
| `object_sync_controller.py` | `--anchor-file` (relative to the project), `--old-title`, `--new-title`. Copy title text exactly. |
| `numeric_sync_controller.py` | `--plan` with `anchor_file`, optional `anchor_fragment`, `fact` with `owner` and `predicate`, optional `signature_terms`, and `changes` as a list of `{"old":"…","new":"…"}` objects. Use strings for exact numeric literals. |
| `fact_graph_controller.py` | `--plan` with `kind: "term"`, the same `changes` list, `anchor` with `file` and any supplied `fragment` or `line`, and `fact` with `owner`, `predicate`, and relevant `conditions`. Group linked aliases in the same list. |

For a unique numeric value with no linked change, `apply_unique_numeric_change.py` takes `--repo-root`, `--old`, `--new`, `--owner`, `--predicate`, `--anchor` (task anchor description), and `--ledger`.

Use the candidate IDs in the prepare output. The decision file maps each review ID to `"preserve"`, `"update"` when a suitable default is available, or an update with unique local phrase replacements:

```json
{
  "candidate-id": {
    "decision": "update",
    "replacements": [{"old": "old phrase", "new": "new phrase"}]
  }
}
```

Retain qualifiers, numbers, commands, and carrier wording around the replaced phrase. For numeric rows that require explicit replacement text, use an object with `"decision": "update"` and the full `"new_fragment"`, preserving everything outside the local change.

`apply` takes `--repo-root` and the same `--receipt`. Include `--decisions` when the tool asks for candidate decisions. Resolve stale-old or ambiguity errors from the reported evidence. Check `closure_allowed` and the diff after applying.
