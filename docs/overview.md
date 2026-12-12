# Overview

`TexAgentBench` evaluates agents on repository-level LaTeX scientific-writing tasks. Cases are grounded in complete repositories with source files, included documents, figures, bibliography assets, build targets, and explicit task constraints. Evaluation inspects the terminal answer or workspace state rather than only a local snippet.

The release contains the 750 Test-750 task prompts, one worked example from each of the six task
families: Project Understanding, End-to-End Repository Closure, Content
Generation, Compilation Repair, Typesetting Formatting, and Global Consistency
Sync.

The repository includes canonical cases and fixtures, six evaluator entry points, completion trees, public schemas, six frozen runtime LaTeX skills, and release-validation tooling.
