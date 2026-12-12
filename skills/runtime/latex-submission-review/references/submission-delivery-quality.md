# Submission Delivery Quality

Use this reference for v1 submission-facing checks other than AI-like prose risk.

## Evidence Sources

Use evidence in this order:

1. user contract: venue, year, track when rules are track-specific, mode, anonymity state, page limit, checklist/supplement requirements;
2. source structure: root file, class/options, packages, front matter, abstract, sections, figures, tables, bibliography, appendix, supplement, checklist;
3. bundled submission-standard registry: `rules/submission_standards`;
4. build evidence: command, engine, bibliography pipeline, log summary, generated artifacts;
5. rendered PDF evidence: `tf_visual_preflight.py`, priority pages, priority objects, manual page/object coverage, page images, PDF text or metadata when available;
6. final source diff and package hygiene.

## Rule Pack Selection

Load rule assets with:

```python
Add the skill's `rules/` directory to the Python import path, import `submission_standards`, and call `load_submission_standard_registry()`.

registry = load_submission_standard_registry()
```

Selection policy:

- use explicit `venue/year` when provided;
- if only venue is known, use `latest_verified(venue)` and report the fallback;
- if no pack exists for the requested venue/year/track, look up the official venue page before applying venue-specific rules; if official rules cannot be verified, use global rules only and report the missing venue evidence;
- never invent venue rules from memory;
- keep benchmark or case-pinned venue/year unchanged.

Report concrete rule ids for checked layers:

- `venue_compliance`
- `visual_layout_quality`
- `content_integrity`
- `checklist_and_reporting`
- `build_and_package_hygiene`
- `artifact_reproducibility`
- `editing_discipline`

## Checks

### Venue And Template

Check document class/options, target style activation, page limit, anonymous or camera-ready front matter, bibliography style, appendix/supplement order, checklist placement, stale venue names, stale template macros, old endmatter controls, and compatibility shims.

Perform an explicit front-matter completeness check for the selected venue/template. For ACM/acmart and KDD-style targets, verify the rendered PDF and source when available for title, author/anonymity state, affiliations/emails when required or allowed, abstract, `CCS Concepts`, `Keywords`, and ACM reference/rights/DOI/ISBN blocks when applicable to the submission stage. Missing required `CCS Concepts` or `Keywords` is a venue/template finding even in PDF-only audits; do not treat incidental body text containing "keyword" as satisfying the front-matter requirement.

Treat these `tf_visual_preflight.py` source findings as blockers unless explicitly out of scope:

- `C1-checklist-placeholder-token`
- `E1-source-template-endmatter-residue`
- `E2-source-template-compatibility-shim`

### Rendered Layout

Run `tf_visual_preflight.py` after a successful compile when feasible. Carry through:

- `gatekeeper_decision`
- `priority_pages`
- `priority_objects`
- `source_findings`
- `submission_rule_ids`
- `rule_hits`
- major or critical findings

Manual inspection is mandatory because visual preflight is a high-recall aid, not a layout proof. Do not close layout by inspecting only `priority_pages`.

For PDF-only audits or short PDFs (default: 15 pages or fewer), inspect every rendered page image. For longer PDFs, inspect at least:

- page 1/front matter and abstract or first body page;
- every page containing figures, tables, algorithms/pseudocode, multi-line equations, wide tables, or dense listings;
- bibliography boundary, appendix or supplement start, checklist pages, user-named pages, and pages flagged by the preflight report.

For algorithms and pseudocode, explicitly check line wrapping, row spacing, over-stretched alignment, protruding comments, clipped math, and unreadable input/output signatures. A row such as an `Output:` signature stretched across a two-column algorithm block is a layout warning even when the page-level detector is silent.

Classify opened page images as:

```text
Page image classification: page <n-or-region> = pass | blocker | follow-up-risk
Structured object coverage: algorithms=<checked/total or unavailable>, figures=<checked/total>, tables=<checked/total>, equations=<checked/total or sampled>
```

Also review `pdf_submission_semantic_preflight.json` when present. Treat bibliography/appendix interleaving as a blocker when an appendix heading or appendix table/caption starts before references finish, including cases where a float such as Table 6 appears between reference entries. Confirm with the PDF page image or extracted PDF text before closing.

### Build And Package Hygiene

Check root/build discovery, log fatal errors, unresolved references/citations, bibliography warnings, rerun warnings, severe overfull boxes, missing inputs/assets/classes/styles/bibliography files, local absolute paths, generated artifacts in the diff, and agent scratch outputs.

Use shared diagnostics when available:

```bash
python scripts/modules/layout/summarize_latex_log.py <log-file>
python scripts/modules/repository/discover_compile_artifacts.py --root <repo-root>
```

### Anonymous Review Risks

For anonymous review, inspect author names, affiliations, emails, acknowledgments, funding notes, contribution footnotes, personal URLs, PDF metadata when accessible, obvious self-identifying self-citation phrasing, and file names or comments that would appear in submitted source packages.

When venue/year is insufficient to determine anonymity, record the policy as `track_ambiguous` and close it as `human_decision` unless the user contract or official rule pack names the track. KDD is track-specific: Research-style targets should be treated as double-blind/anonymous review, while single-blind tracks should not treat author names or public repositories as anonymity blockers solely because they are visible.

Public repository URLs in the submitted PDF are anonymity risks for double-blind or anonymous-review targets. Flag visible GitHub, GitLab, Bitbucket, or similar public code URLs unless the URL is explicitly an approved anonymous artifact. A `pdf_submission_semantic_preflight.json` public repository URLs finding is a mandatory agent-review item, not a final judgment.

Do not remove scientific references or neutral factual citations solely because they are self-citations. Only remove or neutralize identifying wording when the submission mode requires anonymity.

### Required Reporting Assets

Check checklist, limitations, ethics, broader impact, AI-use disclosure, code/data availability, artifact statements, supplement, and appendix only when required by the selected rule pack or the user contract. If required content cannot be completed from available evidence, report a human decision instead of fabricating text.
