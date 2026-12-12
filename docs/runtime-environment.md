# Runtime environment

## Python

Use Python 3.10 or newer in a virtual environment. Run from the cloned checkout.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Core dependencies are `jsonschema`, `PyYAML`, `Pillow`, `PyMuPDF` and `numpy`.
`requirements.txt` also includes `pytest` for the existing mapping checks.
For an API-backed OpenAI-compatible judge, install the `judge` extra.

```bash
python -m pip install -e '.[judge]'
```

The Anthropic judge additionally uses `anthropic`. DOCX reference conversion
uses the LibreOffice CLI. PDF extraction in the supplied code uses Poppler
and PyMuPDF.

## LaTeX and PDF tools

The worked compilation-repair example uses `git`, `pdflatex` and `bibtex`.
Install its Ubuntu packages using [the worked example](worked-example.md).
For the full range of evaluator and Skill operations, install these packages.

```bash
sudo apt-get update
sudo apt-get install -y git patch make \
  texlive-full latexmk biber poppler-utils ghostscript imagemagick \
  libreoffice-writer fonts-liberation fonts-dejavu
```

| Operation | Executables or packages |
| --- | --- |
| LaTeX engines | `pdflatex`, `xelatex`, `lualatex` |
| Build and bibliography | `latexmk`, `make`, `bibtex`, `biber` |
| PDF text, metadata, fonts and page images | `pdftotext`, `pdfinfo`, `pdffonts`, `pdftoppm`, PyMuPDF |
| PDF conversion and image processing | `gs`, ImageMagick, Pillow, numpy |
| DOCX reference conversion | `soffice` from LibreOffice Writer |

Select the engine and build passes specified by the case. TeX Live and font
versions can affect page breaks and visual scores. The worked example was
validated with Python 3.10, Codex CLI 0.164.0 and TeX Live 2022. Ubuntu's
package manager supplies the TeX Live version packaged for that Ubuntu release.

## Solver and judge configuration

The worked example accepts the solver model with `--model` and uses Codex's
configured authentication and provider. Its compilation-repair evaluator
uses deterministic checkers. See the worked example for exact API-key and
custom-provider configuration commands.

PU, E2E, CG and TF evaluators expose `--llm-judge-mode`,
`--llm-judge-backend` and `--llm-judge-model`. For a Codex-backed judge, configure
Codex and pass `--llm-judge-backend codex --llm-judge-model YOUR_MODEL_ID`.
For an API-backed judge, install `.[judge]`, export `OPENAI_API_KEY` and pass
`--llm-judge-backend api --llm-judge-model YOUR_MODEL_ID`. A custom API endpoint
can be passed with `--llm-judge-api-base`. Use each evaluator's `--help` for
its complete argument list.
