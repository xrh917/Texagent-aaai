# TexAgentBench

TexAgentBench evaluates coding agents on scientific writing and maintenance in
LaTeX paper repositories. Tasks cover understanding a project, reviewing a
submission, writing content, repairing builds, adjusting layout, and keeping
information consistent across files.

The repository provides **Test-750**, a catalog of 750 task prompts across six
task families, **TexAgent-Skills**, a shared workflow and six task-specific
solving Skills, and the evaluation code that computes **Completion**. Six
example cases include source snapshots and evaluation configurations. A
complete compilation-repair example takes you from installation through a
model run to its evaluated result.

## Quick start

The commands below target Ubuntu 22.04 or newer with Python 3.10 or newer.
Install Node.js 22 or newer before installing the Codex CLI.

```bash
sudo apt-get update
sudo apt-get install -y git python3 python3-venv python3-pip \
  texlive-latex-base texlive-latex-recommended texlive-latex-extra \
  texlive-fonts-recommended poppler-utils

git clone https://github.com/xrh917/Texagent-aaai.git
cd Texagent-aaai
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
npm install -g @openai/codex@0.164.0

codex login
export TEXAGENT_MODEL='YOUR_MODEL_ID'
export TEXAGENT_EXAMPLE_DIR="$PWD/example-run"

python scripts/run_example.py prepare --output "$TEXAGENT_EXAMPLE_DIR"
python scripts/run_example.py solve --output "$TEXAGENT_EXAMPLE_DIR" --model "$TEXAGENT_MODEL"
python scripts/run_example.py score --output "$TEXAGENT_EXAMPLE_DIR"
```

Set `TEXAGENT_MODEL` to a model available through your configured Codex account
or provider. API-key authentication and custom-provider setup are covered in
the [complete example](docs/worked-example.md).

The three commands run the following stages.

1. **Prepare** creates the task repository, applies the declared faults, checks
   its initial file hashes, and loads the `latex-build-repair` Skill.
2. **Solve** runs Codex against the task repository and saves its edits,
   response, event stream, and evaluator prediction record.
3. **Score** rebuilds the resulting repository and evaluates the repair using
   the public compilation-repair evaluator.

The example uses `cr_2603.24354v1_compound_001`. In the verified
**Codex + gpt-6.1-sol** run, the agent repaired the citation key and appendix
page-counter reset, and the evaluator returned the following result.

```text
Completion = 1.0000
Result = /YOUR_CHECKOUT/example-run/evaluation/compilation_repair_eval_results.json
```

Each run saves its model trajectory, final response, source edits, checker
evidence, and scores under `example-run/`. The complete example documents the
expected output of each stage and the files supplied to the solver and evaluator.

## Task families

| Task family | Cases | Task | Primary Skill |
| --- | ---: | --- | --- |
| Project Understanding | 100 | Analyze project structure, evidence, and change impact | `latex-source-understanding` |
| End-to-End Repository Closure | 50 | Review a paper repository for submission readiness | `latex-submission-review` |
| Content Generation | 150 | Write or reconstruct LaTeX content from supplied evidence | `latex-grounded-authoring` |
| Compilation Repair | 150 | Diagnose and repair build failures and persistent diagnostic anomalies | `latex-build-repair` |
| Typesetting and Formatting | 150 | Adjust templates, columns, floats, and rendered layout | `latex-layout-template` |
| Global Consistency and Synchronization | 150 | Update related information across source files and representations | `latex-consistency-sync` |
| **Total** | **750** | | |

Each prompt identifies its task family, subtype, difficulty, and public
instruction. The case-to-Skill mapping connects every prompt to its primary
Skill and applicable auxiliary Skills.

## Skills and evaluation

The shared `texagent-latex-workflow` Skill selects the task workflow. Each
family Skill provides a concise procedure with supporting references and
scripts for its domain. The example runner installs its Skill in the solver's
`.agents/skills/` directory and invokes it explicitly in the Codex prompt.
See the [Skill guide](skills/runtime/README.md).

Each task family has an evaluator and a Completion tree. Evaluation uses the
final source, build diagnostics, rendered pages, or structured answers required
by the task, together with preservation checks. The example's deterministic
evaluator runs directly through the `score` command. Additional evaluator and
judge dependencies are described in the [runtime environment](docs/runtime-environment.md).

## Repository structure

```text
dataset/test-750.jsonl      750 public task prompts
dataset/examples/          six example configurations and source snapshots
skills/runtime/            shared workflow and six solving Skills
mapping/                   family, subtype, and case-to-Skill mappings
latex_bench/               evaluators, Completion trees, and submission standards
schemas/                   case, result, and judge-record schemas
scripts/run_example.py     prepare, solve, and score the complete example
docs/worked-example.md     installation, authentication, commands, and outputs
```

## Development

Install the development dependencies and run the existing checks from the
repository root.

```bash
python -m pip install -e '.[dev]'
python scripts/build_skill_mapping.py --check
python -m pytest -q tests/
```

## Citation and license

Citation metadata is provided in [CITATION.cff](CITATION.cff). Task prompts,
Skills, and evaluator code use the [MIT license](LICENSE). Third-party paper
sources use their respective licenses. The complete example includes source
attribution, its version-specific license, and file hashes in the
[example manifest](dataset/examples/manifest.json).
