# Final Diff Hygiene

Keep final changes limited to source files that carry the requested capability work.

Generated artifacts are evidence, not deliverables, unless explicitly requested:

- `.aux`, `.bbl`, `.bcf`, `.blg`, `.brf`, `.fdb_latexmk`, `.fls`, `.log`, `.out`, `.pdf`, `.run.xml`, `.synctex.gz`, `.toc`
- `.bak`, `.orig`, `.rej`, copied logs, temporary notes, scratch outputs, and tool caches

Before completion:

- inspect changed files or the available diff;
- remove generated build artifacts from the final patch;
- verify every changed hunk maps to the active source-understanding, authoring, repair, layout/template, or consistency-sync contract;
- report unresolved risks explicitly rather than broadening the patch.
