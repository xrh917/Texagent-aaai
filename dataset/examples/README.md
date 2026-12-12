# Examples

For a complete installation, Skill-loading, solving and scoring walkthrough,
follow [the compilation-repair example](../../docs/worked-example.md).
Its preparation script injects the declared faults and verifies all five
initial source files against the manifest's SHA-256 hashes.

One case per task family, each with the repository it starts from. Paths inside
`cases/*.json` are repository-relative (`repo_snapshot.root_dir` points at
`fixtures/<case_id>/repo`).

| Family | Case |
| --- | --- |
| Project Understanding | `pu150_change_2506_14021v1_001` |
| End-to-End Repository Closure | `pu150_submission_2506_07555v1_NeurIPS_2025_001` |
| Content Generation | `cg_2512.08496v1_bjps_sample_260446_visual_algorithm_fixedcrop_001` |
| Compilation Repair | `cr_2603.24354v1_compound_001` |
| Typesetting and Formatting | `tf_2505.20117v1_column_mode_switch_l3_001` |
| Global Consistency and Synchronization | `gc_2509.13198v1_termexp_2509_13198v1_015_001` |

The E2E example is the migrated submission-readiness case: it keeps
`task_family=end_to_end_repository_closure`, reuses the
`pu_submission_readiness_review` checkers, and is scored with the
`e2e_submission_readiness_v1` Completion tree.

## Licensing

The worked compilation-repair example uses arXiv `2603.24354v1` by Vladimir
Belavin, Juan Ramos Cabezas and Boris Runov. The article is licensed CC BY
4.0. Task preparation changes a citation key and inserts an appendix
page-counter reset. Source attribution, version and hashes are recorded
under `worked_example` in `manifest.json`.
[Paper and license](https://arxiv.org/abs/2603.24354v1),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The fixtures are third-party LaTeX sources taken from arXiv e-prints and keep
their original licenses; the MIT license of this repository covers the prompt,
the code, and the skills, not the fixture content. Check the source paper before
redistributing a fixture elsewhere.
