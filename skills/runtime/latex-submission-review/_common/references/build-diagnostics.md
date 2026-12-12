# Build Diagnostics

Use the project build chain when known. Otherwise prefer `latexmk` with the detected engine.

After a build, summarize the newest relevant log:

```bash
python _common/scripts/summarize_latex_log.py <log-file>
```

For required signatures:

```bash
python _common/scripts/summarize_latex_log.py <log-file> --priority-pattern "<regex>"
```

Blocking final diagnostics:

- original required signature still present;
- new fatal error;
- undefined references or citations that would render as broken markers;
- duplicate `hyperref` destinations;
- missing bibliography output or build-chain inconsistency.

Diagnostic-only findings usually include overfull/underfull boxes, font substitutions, and rerun hints after convergence. Treat overfull boxes as blocking only for layout/template work or when the task explicitly says so.

Prefer owner-site fixes: macro definitions, package dependencies, include paths, bibliography selectors, label owners, citation keys, counters, and `\theH*` anchor definitions. Do not delete content, citations, figures, or sections just to silence a build message.
