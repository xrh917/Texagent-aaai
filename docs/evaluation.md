# Evaluation

Public evaluator code lives under `latex_bench/eval/`.

## Released Evaluators

- `latex_bench.eval.build_project_understanding_evaluator`
- `latex_bench.eval.build_end_to_end_repository_closure_evaluator`
- `latex_bench.eval.build_content_generation_evaluator`
- `latex_bench.eval.build_compilation_repair_evaluator`
- `latex_bench.eval.build_typesetting_formatting_evaluator`
- `latex_bench.eval.build_global_consistency_sync_evaluator`

The E2E entry point accepts `task_family=end_to_end_repository_closure`, normalizes the migrated `e2e_submission_readiness_review` subtype to `pu_submission_readiness_review`, and reuses the PU atomic checkers for objective evidence. It then maps the checker evidence to the independent `e2e_submission_readiness_v1` Completion tree, whose branch weights are Run .25, Synchronization .20, Delivery .40, and Preservation .15. It restores the E2E family/subtype labels in the emitted result record.

## Metrics

Families report completion separately from cost and edit-discipline or precision penalties. Do not average these metrics across families unless an experiment explicitly defines an aggregation.

Common outputs include:

- `completion`: family-specific task success in `[0, 1]`
- `interaction_cost`: token/turn cost proxy where available
- `precision_penalty` or edit-discipline metadata where applicable
- invalid-case metadata when a case or prediction cannot be evaluated

## Evidence Model

Evaluation uses terminal repository state where applicable: source files, diffs, build behavior, rendered artifacts, structured answers, scope checks, and LLM-judge evidence bundles.

Build success is evidence, not the full objective. A case can compile and still fail preservation, synchronization, layout, or semantic checks.
