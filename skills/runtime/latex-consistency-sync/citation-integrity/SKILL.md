---
name: latex-citation-integrity
description: Audit or repair a LaTeX manuscript's citation keys, scholarly source identity, bibliography metadata, duplicate records, and citation support for local claims.
---

# LaTeX Citation Integrity

## Locate the citation chain

Read the requested sentence or paragraph and its surrounding context. Find the active bibliography declarations and resolve every scoped key to its entry. In a repository-wide task, follow included files and search all uses of the relevant keys. For example:

```bash
python3 "<skill>/citation-integrity/scripts/scan_citations.py" "<project>" --main-tex "<main.tex>"
rg -n -i -g '*.bib' '<title words|author|method name|dataset name>' "<project>"
```

Here `<skill>` is the parent `latex-consistency-sync` directory. Use the scanner for citation inventory and missing or duplicate keys when the task permits reading the whole project. Read each candidate entry and its citing sentence before editing.

## Identify the intended paper and verify publication records

Use the named method, dataset, author attribution, surrounding claim, and other citing contexts to determine which work the author intended. Search existing bibliography entries by distinctive title words, author surname, acronym and alternative spellings, including abstracts if present. When a wrong key also appears in unrelated sentences, inspect each occurrence individually.

If an existing record seems corrupted, look for the same key in a pre-existing `.bbl` or other supplied copy of the bibliography. A previously compiled record can help recover the intended title and authors. Verify conflicting fields against scholarly sources when available.

- Open `https://doi.org/<DOI>` or the DOI registry record and compare the resolved title and authors with the intended work.
- Open `https://arxiv.org/abs/<ID>` for an arXiv identifier and check the version and publication link.
- If the identifier is missing or points to another paper, search the quoted full intended title plus first author. Verify title, authors and publication year together. For computer science, start with DBLP and the conference or journal's official proceedings. For DOI metadata use Crossref, for research datasets or software use DataCite. For NLP use ACL Anthology, and for OpenReview or biomedical papers use their corresponding primary records. See [authority routing](references/authority-source-routing.md) for additional source types.
- Use the verified publisher or proceedings record for venue, year, volume, pages and DOI. Distinguish a preprint from a published version before updating either. A matching DOI alone cannot settle identity when the title or authors conflict.

Use available authority records or open scholarly sources when permitted. The bundled `resolve_authority.py` and `verify_citation_integrity.py --cache` consume an existing authority cache; they do not retrieve live publication records. Search results locate sources; open the source itself for evidence. If identity remains ambiguous or access is unavailable, report the gap.

## Check what each source supports

Break the citing sentence into the concrete claims that need evidence: named object, method, data source, task, metric, experimental setting, or conclusion. For a group such as `\cite{a,b,c}`, determine what each key contributes. Different papers may support different parts of one sentence.

| Claim | Evidence to inspect |
| --- | --- |
| A paper introduced a method, dataset or benchmark | Abstract, contributions and method/dataset section; verify the exact object and role. |
| A dataset has a particular source, size or annotation method | Data collection, dataset description or statistics; match the units and subset. |
| A method improved performance by a stated amount | Result table and experimental conditions; check metric, baseline, split and aggregation. |
| A theoretical result holds | Theorem statement and assumptions; inspect the proof as needed. |
| A limitation or comparison holds | Relevant experiment or discussion; distinguish the authors' result from background cited by them. |

Read the abstract first, then search the full text for the specific object or claim when the abstract is insufficient. Topic similarity alone does not establish support. A source may support part of a claim; compare the actual evidence with the role assigned to that key. Classify evidence as directly supporting, partially supporting, unsupported, contradicted, or insufficient to decide. Absence of a detail in the abstract is not proof of an incorrect citation.

## Repair the relevant citation or record

- **Missing or wrong key:** find the intended existing entry using the search above. Replace only the incorrect key at its scoped occurrence. Preserve correct keys in the same citation group.
- **Wrong identity or metadata in a scoped entry:** once the intended paper is established, repair the conflicting fields using its verified record. Keep the existing key when metadata correction is the requested operation. Check other uses before changing a shared entry.
- **Duplicate:** distinguish duplicate keys, duplicate records for the same work, and genuinely distinct versions. When consolidation is requested, choose the verified appropriate record and migrate only confirmed uses in scope.
- **Unsupported claim:** search the existing bibliography using the specific missing claim facet, then inspect the candidate paper for direct evidence. Replace the key only if the original is established to be wrong in context and the replacement supports that facet. Add a verified entry only if the task permits new references.
- **Uncertain identity or support:** leave the citation intact and explain what evidence is missing.

For citation repair, edit citation commands and the relevant BibTeX fields. Keep the surrounding prose, named entities, unrelated bibliography entries and formatting intact. If a claim or proper name itself needs correction, report the evidence and proposed wording. Edit the wording only if the user explicitly requests that kind of correction. For a source-wide correction, search remaining occurrences of the wrong key and check the local context before replacing them.

## Verify and deliver

In audit mode, leave source unchanged and give a verdict, location and evidence for each scoped item. In repair mode, inspect the diff and run the configured build including the bibliography passes. Check for unresolved citations and unintended changes.

Use the user's requested output format. In the final reply, include evidence for each citation you flag, repair, or keep after investigating a suspected problem. For a claim, state the specific fact you verified, including any number or condition at issue, and say where it appears in the paper. For a metadata field, give the verified value and link to its publication record. Say what remains unverified.
