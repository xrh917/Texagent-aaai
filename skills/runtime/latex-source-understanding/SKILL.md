---
name: latex-source-understanding
description: Use when answering read-only questions about a LaTeX repository, auditing labels/citations/macros/packages/build state, locating source evidence, or planning change impact without editing files.
---

# LaTeX Source Understanding

## Identify the question

Note the requested fields, source scope, and answer format. Work read-only. Use [Repository evidence](_common/references/repository-evidence.md) when tracing relationships across files.

## Find the source

Search by the question's identifiers, headings, or phrases. When several files are involved and the scope allows a repository-wide index, run:

```bash
python3 "<skill>/_common/scripts/build_latex_index.py" "<project>"
```

Open the source around relevant hits. Trace definitions and uses, includes, references, citations, or build settings only as far as the question requires.

## Answer from evidence

Give the requested answer with file and line references. Identify inferences and mark missing facts as unknown, with the places you checked. For impact questions, show the definition, affected uses, risks, and how to verify a future change.
