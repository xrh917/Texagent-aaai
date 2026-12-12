# Citation Integrity Review

Use the bundled citation modules to inventory every citation context in the paper, resolve bibliography identities, verify metadata, and assess whether available evidence supports the local claim. Search snippets and model memory are discovery aids, not proof.

Run the whole-paper audit when source is available:

```bash
python scripts/modules/citations/verify_citation_integrity.py <repo-root> --main-tex <root>.tex
```

Use these claim-support labels:

- `supports`: evidence directly supports the sentence-required claim facets.
- `partially_supports`: evidence supports only background or some facets.
- `unsupported`: the source is real but does not support the required claim.
- `contradicted`: source evidence contradicts the local claim.
- `not_enough_evidence`: available evidence is insufficient.
- `needs_human_review`: identity, evidence, or context is ambiguous.

Prefer identifier-specific authority: Crossref or DataCite for DOI records, arXiv for arXiv IDs, ACL Anthology for ACL records, OpenReview for forum IDs, PubMed/NCBI for biomedical IDs, and DBLP plus Crossref for computer-science title searches. OpenAlex and Semantic Scholar are discovery or cross-check sources, not sole authority.

Do not turn unavailable verification into a clean result. Preserve `review_verdict` and `evidence_tier`, and report confirmed issues, candidates requiring semantic review, unavailable verification, and coverage limitations separately.
