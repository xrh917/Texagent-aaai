# Authority Source Routing

Use this reference when checking whether a BibTeX entry points to a real source
and whether its metadata matches authoritative records.

The checker uses fixed routing, not free-form web search:

```yaml
doi:
  primary: [crossref, datacite]
  fallback: [publisher_page, openalex]
  confidence_rule: exact_doi_required
dataset_or_software_doi:
  primary: [datacite]
  fallback: [crossref, publisher_page, openalex]
  confidence_rule: exact_doi_required
arxiv:
  primary: [arxiv]
  fallback: [crossref, openalex, semantic_scholar]
  confidence_rule: exact_arxiv_id_required
pmid_or_pmcid:
  primary: [pubmed_ncbi]
  fallback: [crossref, publisher_page, openalex]
  confidence_rule: exact_pmid_or_pmcid_required
acl_anthology:
  primary: [acl_anthology]
  fallback: [dblp, crossref, openalex]
  confidence_rule: anthology_id_or_exact_title_author_year
openreview:
  primary: [openreview]
  fallback: [semantic_scholar, openalex]
  confidence_rule: forum_id_or_exact_title_author_year
computer_science_title_search:
  primary: [dblp, crossref]
  fallback: [openalex, semantic_scholar, publisher_page]
  confidence_rule: exact_or_near_exact_title_first_author_year
general_title_search:
  primary: [crossref, openalex]
  fallback: [semantic_scholar, publisher_page]
  confidence_rule: exact_or_near_exact_title_first_author_year
```

Primary sources:

- Crossref: publisher-registered publication DOI metadata.
- DataCite: dataset, software, preprint, and research-object DOI metadata.
- arXiv: arXiv identifiers, versions, title, authors, abstract, DOI, journal ref.
- DBLP: computer-science publication, author, venue, and year metadata.
- ACL Anthology: NLP/ACL-family canonical paper records.
- PubMed/NCBI: biomedical publication identity and metadata.
- OpenReview: OpenReview forum and venue submission records.
- Publisher pages: final version of record and DOI landing pages.
- OpenAlex and Semantic Scholar: discovery/cross-checking, not sole authority.
