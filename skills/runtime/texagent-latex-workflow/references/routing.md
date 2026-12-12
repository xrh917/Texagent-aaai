# Routing Reference

## Runtime families

- `latex-source-understanding`: repository comprehension, evidence-grounded
  answers, impact planning, and read-only source analysis.
- `latex-submission-review`: venue requirements, anonymity, checklist, paper
  packaging, and submission-readiness review.
- `latex-grounded-authoring`: new content and structured artifacts grounded in
  repository evidence and local style.
- `latex-build-repair`: compilation errors, delayed diagnostics, bibliography
  convergence, and final build closure.
- `latex-layout-template`: layout, rendering, template conversion, page
  composition, and visual delivery checks.
- `latex-consistency-sync`: linked facts and carriers, terminology, labels,
  citations, numeric synchronization, and cross-artifact consistency.

## Sequencing

Use this sequence when a request spans more than one family:

1. `latex-source-understanding` for repository and dependency discovery.
2. The family that owns the requested edit or analysis.
3. `latex-build-repair` when the edit changes build behavior or diagnostics.
4. `latex-layout-template` when the terminal artifact is visual or venue-bound.
5. `latex-consistency-sync` when a value, label, term, or citation has linked
   carriers.
6. `latex-submission-review` for the final delivery and checklist gate.

Skip stages that do not apply. Keep one owner for each requested terminal
condition and state why an additional skill was loaded.
