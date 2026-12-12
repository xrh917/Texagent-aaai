# Claim Support Labels

Use this reference when judging whether a cited source supports a local prose
claim. The judgment must be based on verified evidence packets, not search
snippets or model memory.

Labels:

- `supports`: evidence directly supports the sentence-required claim facets.
- `partially_supports`: evidence supports background or some facets but not all.
- `unsupported`: the source is real but does not support the required claim.
- `contradicted`: source evidence contradicts the local claim.
- `not_enough_evidence`: evidence packet is insufficient to judge support.
- `needs_human_review`: identity, evidence, or context is ambiguous enough that
  automatic repair would be unsafe.

Required matrix fields:

- local claim facet;
- source evidence passage;
- match status;
- verdict.
