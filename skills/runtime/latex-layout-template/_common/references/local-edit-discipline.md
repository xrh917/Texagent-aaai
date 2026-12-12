# Local Edit Discipline

Use bounded edits for all source changes.

Before editing:

- identify target file and public anchor;
- probe marker, phrase, environment, label, macro, section, or caption;
- inspect uniqueness or ambiguity;
- read a local window, normally +/- 40 lines;
- choose one edit mode: replace marker, replace block, insert before/after anchor, or minimal in-place edit;
- set a diff budget: expected files, hunk count, changed-line budget, and must-not-touch regions.

After editing:

```bash
git diff -- <paths> | python _common/scripts/diff_scope_sentinel.py
```

If the workspace is not a git repo, use the available unified diff from the harness or inspect changed files directly.

Reject edits whose hunks cannot be tied to the requested artifact, repair item, or semantic synchronization target. Do not rewrap unrelated paragraphs, normalize whitespace, reorder packages, or create `.bak`, `.orig`, `.rej`, or scratch files.
