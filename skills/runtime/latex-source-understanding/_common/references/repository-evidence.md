# Repository Evidence Discipline

Build a compact map before broad reading:

```bash
python _common/scripts/build_latex_index.py <repo-root>
```

The index is for navigation, not proof. Verify facts by reading local source windows.

Use this evidence object unless the task gives another schema:

```json
{"file": "path/to/file.tex", "start_line": 42, "end_line": 42, "anchor": "label-or-macro"}
```

Rules:

- Search with `rg` before opening large files.
- Read the smallest window that proves each fact, normally 25-40 lines around an anchor.
- Keep one `evidence_spans` inventory and refer back to it.
- Mark unsupported fields as `unknown` with searched anchors or files.
- Do not claim exhaustive counts unless they come from an explicit scoped command.
- Avoid `exact_snippet` for LaTeX with backslashes, braces, math, citations, or labels unless exact escaping is certain.
