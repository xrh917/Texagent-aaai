# GCS Consistency Checks

Use this reference to classify reviewer-visible internal consistency issues before submission. Generate evidence-only fact ledgers first with the bundled GCS scanner; the agent then decides owner/predicate/scope and suggested author action.

Citation integrity is checked as part of the GCS module. Use the bundled citation modules for citation command inventory, `.bib` identity checks, metadata verification, and claim support review.

## Candidate Carriers

Prioritize:

- title, abstract, introduction summaries, contribution lists;
- result prose and limitations;
- figure captions, table captions, table notes, row and column keys;
- appendix and supplement replicas;
- checklist, artifact statements, ethics, limitations, and data/code availability text;
- macros or included table files that generate visible values or terms;
- citation commands, citation keys, bibliography declarations, `.bib` entries, and citation-bearing local prose claims.

## Candidate Types

Start from `observed_fact_ledger.yaml` and `fact_chain_candidates.yaml` when present. Then check for:

- stale or conflicting numbers, percentages, counts, sample sizes, page/section references, or metric values;
- inconsistent dataset, benchmark, metric, method, model, reference configuration, or artifact names;
- stale taxonomy or category cardinality, especially when the current paper defines a set of classes, constructs, domains, groups, levels, or categories and an appendix, exclusion criterion, table caption, or checklist still refers to an old count or old category system;
- caption/prose mismatch around figures and tables;
- caption/prose numeric scope drift, especially aggregate bounded-scope claims that are contradicted by a lower sub-stratum, subgroup, or row in the same figure/table context;
- appendix or supplement copies that preserve old numbers or terminology;
- checklist or artifact statements that conflict with the main text;
- claim-strength drift, such as "outperforms all baselines" when evidence supports only one benchmark, subset, or metric;
- citation integrity issues: missing citation keys, duplicate or unparsable bibliography entries, metadata mismatch, fabricated or not-found references, unsupported citation claims, contradicted citation claims, citation-title claim mismatch, and citation contexts that need human review.

## Citation Integrity Subcheck

Run the bundled citation-integrity checker as a GCS subcheck. Keep citation-specific evidence discipline separate from general fact-chain classification.

Use the citation-integrity workflow to inspect:

- every scoped citation command and citation key;
- the matching `.bib` entry or bibliography source;
- bibliographic identity evidence such as DOI, arXiv ID, title, authors, year, venue, or URL;
- metadata mismatch status;
- local prose claim support status;
- final citation build state when available.

Prefer the existing deterministic tooling when available:

```bash
python scripts/modules/citations/scan_citations.py <repo-root> --main-tex <root>.tex
python scripts/modules/citations/verify_citation_integrity.py <repo-root> --main-tex <root>.tex
```

If repository layout or execution context requires a different relative path, use the same scripts from the active TexAgent skill directory and report the command used.

For PDF-only source-unavailable audits, do not stop after reporting `.tex`/`.bib` as unavailable. Run a PDF-visible citation pass:

1. inventory visible citation numbers and ranges in the body;
2. inventory visible reference entries in the bibliography;
3. compare cited numbers against reference entries and report missing or visibly uncited entries;
4. inspect local citation windows for obvious citation-title or citation-scope mismatches;
5. mark `.tex` citation commands, citation keys, `.bib` metadata, DOI/arXiv/DBLP/Crossref identity checks, claim-support proof, and build-log citation warnings as `unavailable_with_reason`.

Also use `pdf_submission_semantic_preflight.json` as a high-recall queue. It may flag citation-title claim mismatch when local prose explains a cited artifact as belonging to one domain, task, or role while the bibliography title for the same named artifact indicates a different domain, task, or role. Confirm by inspecting the PDF text around the claim and reference title, then report the confirmed case as a citation-integrity or GCS finding with suggested author action.

Carry citation-integrity rows into the GCS report with this shape:

```text
cid | file:line | citation command | citation key | local claim | bib status | identity status | claim support | issue type | action | final status
```

Use issue types from the citation-integrity skill, including `missing_key`, `duplicate_key`, `bib_parse_error`, `metadata_mismatch`, `fabricated_or_not_found`, `ambiguous_identity`, `unsupported_claim`, `contradicted_claim`, `canonical_version_needed`, `build_regression`, and `needs_human_review`.

## Ledger

Create one row per suspected fact chain from the bundled fact-ledger evidence, plus citation-integrity rows for scoped citation checks:

```text
owner | predicate | source fact | surface carriers | preserve boundary | status | evidence
```

Classify every row:

- `update`: same owner and predicate; author should update after checking carriers;
- `preserve`: similar token but different owner, denominator, scope, historical context, reference configuration, or background claim;
- `ambiguous`: two focused searches did not prove the owner/predicate boundary;
- `out_of_scope`: would require scientific judgment, new experiments, citation support review, or unsupported recomputation.

Citation-integrity rows use the citation-integrity statuses directly. Treat `unsupported_claim`, `contradicted_claim`, `fabricated_or_not_found`, missing keys, and build-regressing citation edits as blockers for submission readiness until addressed by the authors or explicitly reported as unresolved human-review items.

## Search Pattern

Use exact and normalized searches:

- old/new numeric forms, percentages, ranges, and LaTeX math forms;
- owner anchors: method, dataset, benchmark, metric, reference configuration, condition, table/figure label;
- predicate anchors: improves, outperforms, reduces, increases, achieves, fails, matches, uses, excludes;
- term variants: hyphenation, capitalization, abbreviations, macro-wrapped names;
- appendix/checklist replicas.
- taxonomy/cardinality anchors: category/categories, class/classes, group/groups, type/types, domain/domains, construct/constructs, level/levels, taxonomy, criteria, adopt/adopted, exclude/excluded, abandon/abandoned, not used, and not adopted, plus spelled or numeric counts. First extract each current taxonomy owner and count from the main text, contribution list, method, and table headers; then sweep appendices, table captions, table notes, and exclusion criteria for stale counts or old taxonomy names. Preserve legitimate different owners when the counted thing differs, and flag only same-owner count/name drift.
- citation keys, cited method/dataset names, local claim verbs, bibliography titles, DOI/arXiv identifiers, and BibTeX keys.
- PDF semantic preflight findings, especially public repository URL, bibliography/appendix interleaving, caption/prose numeric scope drift, and citation-title claim mismatch rows.
- GCS audit ledger rows from `observed_fact_ledger.yaml` and candidates from `fact_chain_candidates.yaml`; these are evidence-only and must not be treated as final findings until owner/predicate/scope are checked.
- PDF-only citation inventory patterns: bracketed ranges such as `[1]-[7]`, comma groups such as `[1], [2], [4]-[7]`, reference labels such as `[12]`, and two-column extraction artifacts that can split reference entries across visual columns.

Inspect local windows rather than raw `rg` hits. For tables, inspect row keys, column keys, grouped headers, notes, captions, and nearby prose.

## Repair Rules

- Report value, term, caption, or claim changes with semantic consequences as author-facing GCS findings.
- Report citation command, citation key, `.bib` identity, bibliography metadata, fabricated/not-found reference, unsupported citation, or citation-claim alignment issues as citation-integrity findings.
- Never use global replacement without owner/predicate classification.
- Never globally replace citation keys without citation-integrity verification of every affected local context.
- Preserve result cells unless the contract gives new values or a visible formula permits recomputation.
- Do not strengthen claims.
- Do not mutate unrelated citations, labels, historical comparisons, baselines, layout dimensions, or bibliography metadata.
- For review-only runs, do not change carriers. Report which stale-neighborhood carriers should be checked by the authors and identify representative preserves.
