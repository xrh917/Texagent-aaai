# Limitations

- LLM-judge outputs can vary by backend and model; downstream evaluations should retain their judge evidence.
- Repository fixtures preserve the files needed by each case and can make the release several gigabytes.
- The released E2E slice contains read-only submission-readiness reviews migrated from PU, not repository-repair tasks. It therefore reuses the PU submission-readiness checkers but applies the paper-aligned `e2e_submission_readiness_v1` tree.
- Source repositories originate from public scientific artifacts and may contain their original scientific author metadata; the release audit targets submitter identity, private machine paths, and credentials.
