# Changelog (LaTeX Citation Integrity)

## v1.6

- Added machine-readable `review_verdict` and `evidence_tier` fields to every checked citation row.
- Distinguished confirmed citation defects from candidate rows and verification-unavailable evidence gaps.
- Preserved full-paper citation audit semantics while preventing authority/cache/evidence misses from being treated as confirmed paper defects.

## v1.5

- Prefer minimal metadata repair of the scoped BibTeX key for metadata mismatch or wrong-reference records.
- Forbid deleting a scoped bad entry or globally migrating citation keys unless the repair ledger explicitly authorizes key migration for every touched occurrence.
- Require allowed repair targets to name the operation type: metadata repair, local key replacement, key migration, or claim/prose repair.

## v1.4

- Offline audit now flags reused DOI/arXiv identifiers across different BibTeX titles as `bad_reference_record` candidates.
- Local claim/title mismatch checks now ignore generic overlap words so named artifacts are not treated as supported by unrelated titles that share broad terms.
- Added regressions for near-neighbor title mismatch and duplicate identifier collision detection.

## v1.3

- Added deterministic scanner, authority resolver, metadata verifier, evidence extractor, repair guard, and offline audit orchestration scripts.
- Added authority-source routing and claim-support label references.
- Updated the workflow to prefer script-backed evidence gathering before LLM claim-support judgment.
- Added version-management artifacts for exact v1.3 snapshots, including manifest and provenance.

## v1.2

- Replaced case-specific near-neighbor guidance with a general Claim-Facet Matrix for comparing sentence claims against source evidence.
- Strengthened repair workflow by requiring a complete audit ledger before editing.
- Added final checklist checks for scoped keys, `.bib` identities, unresolved audit items, and diff-to-target mapping.

## v1.1

- Added claim-facet checks so topic relevance is not treated as citation support.
- Added near-neighbor disambiguation for plausible papers that share topic words but differ in source role, artifact type, or task type.
- Added repair allowlist discipline for citation repair tasks.
- Added final diff hunk audit: every changed hunk must map to a ledger row and allowed repair target.

## v1.0

- Initial citation audit and repair subskill for LaTeX repository reference-chain synchronization.
