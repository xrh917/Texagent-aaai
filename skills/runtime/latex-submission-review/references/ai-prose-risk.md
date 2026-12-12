# AI-Prose Risk Taxonomy

This reference defines the system requirements and checkpoints for function 5 of `latex-submission-review`.

## System Requirements

### SR01 Repository Coverage

Audit the complete LaTeX submission repository, not only abstract, introduction, conclusion, or recent diffs. Required coverage includes:

- main `.tex`;
- `\input` and `\include` files;
- appendix;
- supplement;
- figure captions;
- table captions;
- algorithm captions;
- theorem, lemma, proposition, corollary, and proof environments;
- footnotes;
- acknowledgments;
- declarations;
- checklist and other free-text submission forms;
- generated `.bbl` or references section when submitted;
- readable PDF metadata and other visible non-body text when available.

Record `included_files`, `excluded_files`, `unreadable_files`, and `coverage_gap`. If a file cannot be read or cannot be classified as submitted or excluded, report a `coverage_gap`.

### SR02 Read-Only Integrity

Diagnosis must be read-only. Record `read_only_integrity`, `pre_run_hash_manifest`, `post_run_hash_manifest`, and `changed_files_during_diagnosis`. If any paper source changes during diagnosis, mark the audit invalid.

### SR03 Risk Calibration

This module is not AI-authorship detection and not detector evasion. It must not output AI probability, detector scores, or claims that a passage was written by a model. Allowed output categories are:

- reviewer-facing prose risk;
- policy disclosure risk;
- genericity risk;
- evidence-grounding risk;
- coherence risk;
- provenance risk.

### SR04 Audit/Author-Action Separation

Diagnosis and author-facing suggestions are decoupled through `ai_style_audit.yaml`. The diagnosis pass records findings, evidence, suggested author action, and preservation constraints. The review skill does not edit paper files.

## Checkpoints

| ID | Checkpoint | Risk |
|---|---|---|
| C01 | LLM Marker Vocabulary Density | High density of LLM-associated marker words used as a weak style signal. |
| C02 | Generic Boilerplate and Low-Information Expression | Boilerplate, filler, and sentences lacking concrete objects, methods, metrics, evidence, or scope. |
| C03 | Structural Over-Regularity and Mechanical Transitions | Repeated rhetorical templates and mechanical transition phrases. |
| C04 | Claim Specificity and Evidence Gap | Claims missing method, dataset, metric, figure, table, citation, or scope grounding. |
| C05 | Claim Strength and Promotional Language | Overstated, promotional, universal, or evidence-exceeding claims. |
| C06 | Section-Function Appropriateness | Sections that fail their academic function, such as Results without result evidence. |
| C07 | Reader-Expectation and Information Flow | Weak subjects, vague verbs, poor old/new information order, or empty nominalizations. |
| C08 | AI Inner Monologue / Prompt Residue Leakage | Prompt residue, editing instructions, response-like self-description, hidden TODO text, or provenance leakage. |
| C09 | Neighboring-Sentence Logical Cohesion | Three-sentence windows with topic jumps, missing bridges, padding sentences, or false transitions. |
| C10 | Risk Calibration and Fairness Protection | Final calibration that prevents style risk from becoming authorship attribution. |

## MVP Default

Run C02, C04, C05, C08, C09, and C10 by default. Add C01, C03, C06, and C07 for full-paper prose risk scanning or when early findings suggest marker density, mechanical structure, section-function mismatch, or information-flow problems.

`scan_ai_prose_risk.py` can generate deterministic candidates for all ten checkpoints. C04, C05, C06, C07, and C09 still require agent review because evidence grounding, claim strength, section function, information flow, and neighboring-sentence cohesion are semantic judgments.

## Severity

- `major`: prompt residue in submitted text, disclosure/provenance risk, unsupported overclaim in high-impact text, or cohesion break that damages a core argument.
- `warning`: low-information expression, weak evidence grounding, promotional language, or local cohesion issue that does not block submission by itself.
- `info`: weak marker-density signal, calibration note, non-rendered comment, or advisory prose improvement.

## Basis

Each finding must cite a basis category:

- `writing_guideline`: scientific writing or section-function guidance;
- `style_risk_heuristic`: local phrase, cadence, density, or cohesion heuristic;
- `venue_policy`: selected submission policy or disclosure requirement;
- `provenance_guard`: prompt residue, tool-process leakage, or disclosure preservation;
- `evidence_chain`: repo-local table, figure, citation, metric, result, or limitation evidence.

## Report Requirements

For every candidate, record its checkpoint, severity, source location or PDF page, evidence text, diagnosis, basis, suggested author action, preservation constraints, semantic-review status, and final closure status. Scanner-generated candidates are not final judgments: inspect local context and close each as `confirmed`, `downgraded`, `withheld`, or `needs_human_review`.

The parent report must state source-aware scan status, whether PDF fallback was used, coverage and limitations, read-only integrity, prompt/provenance residue, reviewer-facing style risk, findings by checkpoint, severity counts, and candidate closure. Never report AI probability, detector scores, or authorship attribution.
