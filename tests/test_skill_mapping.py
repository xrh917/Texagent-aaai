"""The published mapping must cover every case and reference only shipped skills."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = {
    "project_understanding": "latex-source-understanding",
    "end_to_end_repository_closure": "latex-submission-review",
    "content_generation": "latex-grounded-authoring",
    "compilation_repair": "latex-build-repair",
    "typesetting_formatting": "latex-layout-template",
    "global_consistency_sync": "latex-consistency-sync",
}


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_mapping_matches_generator():
    proc = subprocess.run(
        [sys.executable, "scripts/build_skill_mapping.py", "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_every_case_has_one_record():
    cases = load_jsonl(ROOT / "dataset/test-750.jsonl")
    rows = load_jsonl(ROOT / "mapping/case_skills.jsonl")
    assert len(cases) == 750
    assert len(rows) == 750
    assert {c["case_id"] for c in cases} == {r["case_id"] for r in rows}


def test_primary_skill_follows_family():
    for row in load_jsonl(ROOT / "mapping/case_skills.jsonl"):
        assert row["skill"]["name"] == FAMILIES[row["task_family"]]


def test_referenced_skills_are_shipped():
    shipped = {s["name"] for s in json.loads((ROOT / "skills/runtime/manifest.json").read_text())["skills"]}
    assert set(FAMILIES.values()) <= shipped
    for row in load_jsonl(ROOT / "mapping/case_skills.jsonl"):
        for aux in row["aux"]:
            assert aux["name"] in shipped, aux


def test_every_subtype_is_mapped():
    subtypes = {c["task_subtype"] for c in load_jsonl(ROOT / "dataset/test-750.jsonl")}
    mapped = set(json.loads((ROOT / "mapping/subtype_skills.json").read_text())["subtypes"])
    assert subtypes == mapped


def test_prompts_carry_no_skill_label():
    """No runtime skill name may appear in a prompt: routing stays a decision."""
    shipped = {s["name"] for s in json.loads((ROOT / "skills/runtime/manifest.json").read_text())["skills"]}
    for case in load_jsonl(ROOT / "dataset/test-750.jsonl"):
        assert set(case) == {"case_id", "task_family", "task_subtype", "difficulty", "public_instruction"}
        text = case["public_instruction"].lower()
        leaked = [name for name in shipped if name in text]
        assert not leaked, (case["case_id"], leaked)
