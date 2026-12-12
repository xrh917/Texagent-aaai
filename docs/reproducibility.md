# Reproducibility

Follow the [complete worked example](worked-example.md) to install the
dependencies, load a Skill, solve a compilation-repair case with Codex,
and obtain Completion from the public evaluator.

`scripts/run_example.py prepare` checks the bundled source hashes, applies
the case's fault injections, and checks the resulting initial file hashes.
The expected hashes and version-pinned source attribution are recorded in
`dataset/examples/manifest.json` under `worked_example`.

Each run retains its initial input, final workspace, model ID, event stream,
prediction record, evaluator inputs and detailed results. Use a fresh output
directory for each solver run. Record the Git commit and tool versions when
comparing scores.

The repository also contains the 750 public task prompts, their Skill
mapping, six example configurations, runtime Skills and public evaluators.
