---
name: latex-submission-review
description: Use when reviewing a LaTeX academic paper or PDF for submission readiness and producing evidence-backed author-facing findings about venue rules, rendered layout, package/build evidence, anonymity, checklist/reporting assets, GCS-style consistency, citation integrity, and AI-prose risk. Do not use to edit, polish, rewrite, repair, or generate paper content.
---

# LaTeX Submission Review

## Establish the review scope

Confirm the venue, year, track, anonymity mode, and available source and PDF. Review the paper read-only. Use the applicable official requirements and identify any rule or evidence you cannot verify. [Submission rules](references/submission-delivery-quality.md)

## Gather evidence

Run the audit when the user's evidence scope permits it, with an output directory outside the paper project. When the user supplies explicit target facts or a public review contract, pass that contract via `--review-contract`. Use `scripts/generate_review_contract.py` if the public instructions or author registry need conversion.

```bash
python3 "<skill>/scripts/run_submission_audit.py" "<project>" \
  --main-tex "<main.tex>" --output-dir "<work>"
```

Open relevant PDF pages, including preflight flags and the front matter and submission boundaries. Follow the audit's review queue and verify candidates against actual source or PDF evidence. Use the PDF-only checks when source is unavailable.

## Review and report

Check the paper's consistency, citation identity and support, and prose risks in context. Keep the default citation scope across the whole paper unless the user requests a narrower audit.

- [Consistency](references/gcs-consistency-checks.md)
- [Citations](references/citation-integrity.md)
- [Prose risks](references/ai-prose-risk.md)

Follow the user's output format. See [Writing the review](references/report-schema.md) for evidence, readiness, and required audit checks.
