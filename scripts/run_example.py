#!/usr/bin/env python3
"""Prepare, solve with Codex, and score the bundled compilation-repair example."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CASE_ID = "cr_2603.24354v1_compound_001"
SKILL = "latex-build-repair"


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def check_tools(names: list[str]) -> None:
    missing = [name for name in names if shutil.which(name) is None]
    if missing:
        raise RuntimeError("Missing executables on PATH: " + ", ".join(missing))


def source_hashes(repo: Path) -> dict[str, str]:
    return {
        path.relative_to(repo).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(repo.rglob("*"))
        if path.is_file()
    }


def prepare(output: Path) -> None:
    from latex_bench.eval.build_compilation_repair_evaluator import _inject_fault_to_workspace
    from latex_bench.utils.latex_workspace_sanitization import sanitize_compilation_repair_workspace
    from latex_bench.utils.runtime_case_contract import assert_runtime_case_v1, inflate_runtime_case_for_evaluator

    check_tools(["git", "pdflatex", "bibtex"])
    if output.exists():
        raise RuntimeError(f"Output already exists. Choose a new --output directory: {output}")
    manifest = json.loads((ROOT / "dataset/examples/manifest.json").read_text(encoding="utf-8"))
    example = manifest["worked_example"]
    entry = next(row for row in manifest["cases"] if row["case_id"] == CASE_ID)
    case = json.loads((ROOT / entry["path"]).read_text(encoding="utf-8"))
    assert_runtime_case_v1(case, expected_task_family="compilation_repair")
    fixture = ROOT / entry["fixture"]
    if source_hashes(fixture) != example["source_sha256"]:
        raise RuntimeError("Bundled source hashes differ from the worked-example manifest")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".texagent-example-", dir=output.parent) as temporary:
        staging = Path(temporary) / "run"
        solver = staging / "solver"
        evaluator = staging / "evaluator"
        evaluator.mkdir(parents=True)
        shutil.copytree(fixture, evaluator / "source")
        shutil.copytree(fixture, solver / "repo")
        runtime_case = inflate_runtime_case_for_evaluator(case)
        _inject_fault_to_workspace(runtime_case, str(solver / "repo"))
        sanitize_compilation_repair_workspace(solver / "repo", case)
        initial_hashes = source_hashes(solver / "repo")
        if initial_hashes != example["initial_sha256"]:
            raise RuntimeError("Prepared initial source hashes differ from the worked-example manifest")
        shutil.copytree(ROOT / "skills/runtime" / SKILL, solver / ".agents/skills" / SKILL)
        task = (
            case["prompt"]["public_instruction"]
            + f"\n\nThe project directory is {output / 'solver/repo'}. Its main file is main.tex.\n"
            + "The configured build runs these commands in repo/, in order.\n"
            + "pdflatex -interaction=nonstopmode -halt-on-error main.tex\n"
            + "bibtex main\n"
            + "pdflatex -interaction=nonstopmode -halt-on-error main.tex\n"
            + "pdflatex -interaction=nonstopmode -halt-on-error main.tex\n"
            + "The allowed source edit is main.tex.\n"
        )
        (solver / "TASK.md").write_text(task, encoding="utf-8")
        evaluation_case = copy.deepcopy(case)
        evaluation_case["repo_snapshot"]["root_dir"] = str(output / "evaluator/source")
        (evaluator / "cases.jsonl").write_text(
            json.dumps(evaluation_case, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        write_json(evaluator / "initial-sha256.json", initial_hashes)
        write_json(staging / "run.json", {"case_id": CASE_ID, "skill": SKILL})
        repo = solver / "repo"
        for command in (
            ["git", "init", "--quiet"],
            ["git", "add", "."],
            ["git", "-c", "user.name=TexAgentBench", "-c", "user.email=example@localhost",
             "-c", "commit.gpgsign=false", "commit", "--quiet", "-m", "Initial task state"],
        ):
            subprocess.run(command, cwd=repo, check=True, capture_output=True, text=True)
        staging.rename(output)
    print(f"Prepared {CASE_ID}")
    print(f"Verified {len(initial_hashes)} initial source files (SHA-256)")
    print(f"Solver directory = {output / 'solver'}")
    print(f"Evaluator input = {output / 'evaluator/cases.jsonl'}")


def read_run(output: Path) -> dict:
    state = json.loads((output / "run.json").read_text(encoding="utf-8"))
    if state.get("case_id") != CASE_ID:
        raise RuntimeError("This runner expects the bundled compilation-repair example")
    return state


def solve(output: Path, args: argparse.Namespace) -> None:
    check_tools([args.codex_bin, "pdflatex", "bibtex"])
    read_run(output)
    if (output / "predictions.jsonl").exists():
        raise RuntimeError("This run already has a prediction. Prepare a new directory for another run")
    command = [
        args.codex_bin, "exec", "--model", args.model, "--sandbox", "workspace-write",
        "--skip-git-repo-check", "--cd", str(output / "solver"), "--json",
        "--output-last-message", str(output / "answer.txt"), "-",
    ]
    if args.model_provider:
        command.extend(["-c", f"model_provider={json.dumps(args.model_provider)}"])
    prompt = f"${SKILL}\nRead TASK.md and complete the task in repo/."
    print(f"Running Codex with model = {args.model}", flush=True)
    print(f"Trajectory = {output / 'trajectory.jsonl'}", flush=True)
    status = "completed"
    with (output / "trajectory.jsonl").open("w", encoding="utf-8") as events, (
        output / "codex.stderr.log"
    ).open("w", encoding="utf-8") as errors:
        process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=events, stderr=errors,
            text=True, start_new_session=True,
        )
        try:
            process.communicate(input=prompt, timeout=args.timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            status = "timeout"
    if process.returncode != 0 and status == "completed":
        status = "failed"
    total_tokens = 0
    for line in (output / "trajectory.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "turn.completed":
            usage = event.get("usage", {})
            total_tokens += int(usage.get("input_tokens", 0)) + int(usage.get("output_tokens", 0))
    prediction = {
        "case_id": CASE_ID,
        "output_type": "workspace_edit",
        "workspace_path": str(output / "solver/repo"),
        "status": status,
        "metadata": {"backend": "codex", "model_name": args.model},
    }
    if total_tokens:
        prediction["metadata"]["total_tokens"] = total_tokens
    (output / "predictions.jsonl").write_text(
        json.dumps(prediction, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if status != "completed" or not (output / "answer.txt").is_file():
        raise RuntimeError(f"Codex run status = {status}. See {output / 'codex.stderr.log'}")
    print(f"Prediction = {output / 'predictions.jsonl'}")
    print(f"Final response = {output / 'answer.txt'}")


def score(output: Path) -> None:
    read_run(output)
    check_tools(["git", "pdflatex", "bibtex"])
    if not (output / "predictions.jsonl").is_file():
        raise RuntimeError("Run the solve command before scoring")
    command = [
        sys.executable, "-m", "latex_bench.eval.build_compilation_repair_evaluator",
        "--cases", str(output / "evaluator/cases.jsonl"),
        "--predictions", str(output / "predictions.jsonl"),
        "--output-dir", str(output / "evaluation"), "--keep-workspace",
    ]
    subprocess.run(command, cwd=ROOT, check=True)
    result_path = output / "evaluation/compilation_repair_eval_results.json"
    results = json.loads(result_path.read_text(encoding="utf-8"))
    if len(results) != 1 or results[0].get("case_id") != CASE_ID:
        raise RuntimeError("Evaluator did not return the expected example result")
    result = results[0]
    if result.get("valid") is not True:
        raise RuntimeError(f"Invalid evaluation: {result.get('invalid_reasons', [])}")
    print(f"Completion = {result['completion']:.4f}")
    print(f"Result = {result_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "solve", "score"):
        subparser = commands.add_parser(name)
        subparser.add_argument("--output", type=Path, required=True)
        if name == "solve":
            subparser.add_argument("--model", required=True)
            subparser.add_argument("--model-provider", default="")
            subparser.add_argument("--codex-bin", default="codex")
            subparser.add_argument("--timeout", type=int, default=1200)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    try:
        if args.command == "prepare":
            prepare(output)
        elif args.command == "solve":
            solve(output, args)
        else:
            score(output)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
