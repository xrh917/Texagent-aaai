# Run one case from installation to Completion

This example uses `cr_2603.24354v1_compound_001` and the
`latex-build-repair` Skill. Codex edits a paper repository, then the public
compilation-repair evaluator builds and scores the resulting source. The
example needs one solver model. Its evaluator uses deterministic checks.

## 1. Install

The commands below target Ubuntu 22.04 or newer with Python 3.10 or newer.
Run them in Bash. Install Node.js 22 LTS or newer before installing Codex.

```bash
sudo apt-get update
sudo apt-get install -y git python3 python3-venv python3-pip \
  texlive-latex-base texlive-latex-recommended texlive-latex-extra \
  texlive-fonts-recommended poppler-utils

git clone https://github.com/xrh917/Texagent-aaai.git
cd Texagent-aaai
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
npm install -g @openai/codex@0.164.0

python --version
codex --version
pdflatex --version | head -n 1
bibtex --version | head -n 1
```

`pip install -e .` installs the Python packages used by the evaluators and
Skill PDF tools. The example uses `pdflatex` and `bibtex`. The broader tool
requirements are listed in [Runtime environment](runtime-environment.md).

## 2. Configure the solver

For OpenAI API-key authentication, enter your key without echoing it and
choose a model available to your account.

```bash
read -rsp 'OpenAI API key: ' OPENAI_API_KEY
printf '\n'
export OPENAI_API_KEY
printenv OPENAI_API_KEY | codex login --with-api-key
export TEXAGENT_MODEL='YOUR_MODEL_ID'
```

The validated example used `gpt-6.1-sol` through the experiment's configured
provider. Use that exact model ID when your provider exposes it. The runner
accepts the model through `--model` and uses Codex's existing authentication
and provider configuration. Codex also supports ChatGPT sign-in through
`codex login`. [Codex authentication](https://developers.openai.com/codex/auth)

For a custom Responses-compatible provider, put its configuration in
`~/.codex/config.toml` and export the key variable named by `env_key`.

```toml
model_provider = "experiment"

[model_providers.experiment]
name = "Experiment provider"
base_url = "https://YOUR_PROVIDER/v1"
env_key = "EXPERIMENT_API_KEY"
wire_api = "responses"
```

```bash
read -rsp 'Provider API key: ' EXPERIMENT_API_KEY
printf '\n'
export EXPERIMENT_API_KEY
export TEXAGENT_MODEL='gpt-6.1-sol'
```

`--model-provider experiment` can select this provider for an individual
`solve` command. [Codex configuration reference](https://developers.openai.com/codex/config-reference)

## 3. Prepare the task and load the Skill

Stay in the cloned benchmark directory with the Python environment activated.
Choose a fresh output directory for each run.

```bash
export TEXAGENT_EXAMPLE_DIR="$PWD/example-run"
python scripts/run_example.py prepare --output "$TEXAGENT_EXAMPLE_DIR"
```

Expected output includes the following lines, with your checkout's absolute path.

```text
Prepared cr_2603.24354v1_compound_001
Verified 5 initial source files (SHA-256)
Solver directory = /YOUR_CHECKOUT/example-run/solver
Evaluator input = /YOUR_CHECKOUT/example-run/evaluator/cases.jsonl
```

Preparation copies the original fixture, applies the case's two fault
injections using the evaluator's existing preparation logic, and checks
the SHA-256 of every initial source file against the example manifest. It
also creates the initial Git commit used to measure the solver's edits.

The runner copies `latex-build-repair` and its supporting files into
`solver/.agents/skills/latex-build-repair/`. Its Codex prompt explicitly
invokes `$latex-build-repair`. Repository Skills use the `.agents/skills/`
directory. [Codex Skills](https://developers.openai.com/codex/skills)

## 4. Solve with Codex

```bash
python scripts/run_example.py solve \
  --output "$TEXAGENT_EXAMPLE_DIR" \
  --model "$TEXAGENT_MODEL"
```

The runner invokes `codex exec --sandbox workspace-write`, with `solver/`
as its working directory. The agent reads `TASK.md`, edits `repo/main.tex`,
and runs the build. The default timeout is 1,200 seconds. You can change it
with `--timeout`. [Codex non-interactive mode](https://developers.openai.com/codex/noninteractive)

Expected output has this shape.

```text
Running Codex with model = YOUR_MODEL_ID
Trajectory = /YOUR_CHECKOUT/example-run/trajectory.jsonl
Prediction = /YOUR_CHECKOUT/example-run/predictions.jsonl
Final response = /YOUR_CHECKOUT/example-run/answer.txt
```

The model supplies source edits and its final response. The runner writes
the prediction JSONL, including the final workspace path and model ID.
The complete Codex event stream is saved in `trajectory.jsonl`, and CLI
diagnostics are saved in `codex.stderr.log`.

## 5. Score the resulting repository

```bash
python scripts/run_example.py score --output "$TEXAGENT_EXAMPLE_DIR"
```

This command invokes the public evaluator with the following arguments.
You can also run it directly.

```bash
python -m latex_bench.eval.build_compilation_repair_evaluator \
  --cases "$TEXAGENT_EXAMPLE_DIR/evaluator/cases.jsonl" \
  --predictions "$TEXAGENT_EXAMPLE_DIR/predictions.jsonl" \
  --output-dir "$TEXAGENT_EXAMPLE_DIR/evaluation" \
  --keep-workspace
```

The wrapper also checks that evaluation returned a valid result. A successful
repair produces the following final output from the wrapper.

```text
Completion = 1.0000
Result = /YOUR_CHECKOUT/example-run/evaluation/compilation_repair_eval_results.json
```

Completion depends on the model's actual repair. The evaluator checks the
configured build, elimination of the injected warnings, preservation, and
the allowed edit scope. It saves the individual checker results and
Completion tree in that JSON file. The summary is saved beside it as
`compilation_repair_summary.json`.

In the verified `gpt-6.1-sol` run, the agent restored the existing citation
key and removed the appendix page-counter reset. All repair and preservation
checks passed, giving Completion `1.0000` with TeX Live 2022.

## Files passed to the agent

```text
example-run/
  solver/                       Codex working directory
    TASK.md                     public instruction, build commands and edit scope
    .agents/skills/
      latex-build-repair/       Skill entry, references and scripts
    repo/                       fault-injected paper repository
  evaluator/                    scoring inputs
    source/                     original fixture used by the evaluator
    cases.jsonl                 case configuration and reference repair
    initial-sha256.json          expected initial file hashes
  predictions.jsonl             runner-generated final-workspace record
  trajectory.jsonl              Codex event stream
  answer.txt                    agent's final response
  evaluation/                   scores and checker evidence
```

The solver command passes `solver/` as the working directory and provides
the public task and Skill. The evaluator reads `evaluator/cases.jsonl` and
`predictions.jsonl`. For evaluation on shared infrastructure, mount the
solver directory into the agent container and keep scoring inputs on the
evaluation host.

## Source and license

The bundled source is *Four-point correlation numbers in super Minimal
Liouville Gravity in the Ramond sector* by Vladimir Belavin, Juan Ramos
Cabezas and Boris Runov, arXiv `2603.24354v1`, licensed CC BY 4.0. The
preparation step changes a citation key and adds an appendix page-counter
reset. The source files retain their supplied notices. The manifest records
hashes for both the original fixture and the injected task input.
[Paper and version-specific license](https://arxiv.org/abs/2603.24354v1),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
