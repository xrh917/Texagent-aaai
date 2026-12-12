#!/usr/bin/env python3
"""Emit one deterministic execution plan before a CG edit."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from cg_evidence import (
    build_evidence_atoms,
    load_task_contract,
    manifest_item_schema,
    manifest_template,
    normalize_contract,
)
from cg_route import _find_build_root


DOCUMENTCLASS_RE = re.compile(r"\\documentclass(?:\[([^]]*)\])?\{([^}]+)\}")
PACKAGE_RE = re.compile(r"\\usepackage(?:\[[^]]*\])?\{([^}]+)\}")
CJK_SETUP_RE = re.compile(r"\\(?:setCJKmainfont|setmainjfont)\s*\{")
PARAGRAPH_RE = re.compile(
    r"\\paragraph\{([^{}]+)\}(.*?)(?=\n\s*\\(?:paragraph|subsection|section)\{|\Z)",
    re.S,
)
VISUAL_ASSET_RE = re.compile(r"(?:shown in|from)\s+([A-Za-z0-9_./-]+\.(?:png|jpe?g|webp))", re.I)
FORMULA_PLACEHOLDER_RE = re.compile(r"(?m)^\s*%\s*CG_[A-Z0-9_]*FORMULA[A-Z0-9_]*PLACEHOLDER[^\n]*$")


def _infer_artifact_kind(contract: dict[str, object]) -> tuple[str, str, bool]:
    instruction = str(contract.get("public_instruction") or "").lower()
    public_contract = normalize_contract({"public_instruction": instruction})
    forms = {str(value).lower() for value in public_contract.get("artifact_forms") or []}
    if any(term in instruction for term in ("localize", "translate into chinese")):
        return "localization", "cjk" if "chinese" in instruction else "auto", True
    has_flow = bool(forms.intersection({"figure", "tikz", "diagram", "flow"}))
    has_math = bool(forms.intersection({"equation", "math", "formula", "align"}))
    has_table = "table" in forms
    if sum((has_flow, has_math, has_table)) > 1:
        return "mixed", "auto", has_flow
    if has_flow:
        return "diagram", "auto", True
    if has_table:
        return "table", "auto", True
    if has_math:
        return "math", "auto", any(term in instruction for term in ("screenshot", "shown in", "image"))
    return "prose", "auto", False


def _localization_blocks(text: str, contract: dict[str, object]) -> list[dict[str, object]]:
    instruction = str(contract.get("public_instruction") or "")
    named = re.findall(r"`([^`]+)`", instruction)
    requested = {value.strip().rstrip(".") for value in named if value.strip()}
    blocks: list[dict[str, object]] = []
    for match in PARAGRAPH_RE.finditer(text):
        heading = match.group(1).strip().rstrip(".")
        if requested and heading not in requested:
            continue
        raw = match.group(0).strip()
        required_literals = sorted(set(re.findall(r"\\texttt\{([^{}]+)\}", raw)))
        required_macros = sorted(set(re.findall(r"\\(?:geneval)\{\}", raw)))
        blocks.append(
            {
                "heading": heading,
                "start": match.start(),
                "end": match.end(),
                "sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
                "source_latex": raw,
                "required_texttt_literals": required_literals,
                "required_macros": required_macros,
            }
        )
    return blocks


def _visual_formula_slot(root: Path, text: str, contract: dict[str, object]) -> dict[str, object] | None:
    instruction = str(contract.get("public_instruction") or "")
    asset_match = VISUAL_ASSET_RE.search(instruction)
    placeholders = list(FORMULA_PLACEHOLDER_RE.finditer(text))
    if not asset_match or len(placeholders) != 1:
        return None
    relative = asset_match.group(1)
    asset = (root / relative).resolve()
    if root != asset and root not in asset.parents:
        return None
    match = placeholders[0]
    return {
        "asset": relative,
        "asset_exists": asset.is_file(),
        "placeholder": match.group(0).strip(),
        "placeholder_start": match.start(),
        "placeholder_end": match.end(),
    }


def _explicit_flow_label_count(contract: dict[str, object]) -> int:
    text = " ".join(
        [str(contract.get("public_instruction") or "")]
        + [str(value) for value in contract.get("required_parts") or []]
    )
    match = re.search(r"covering\s+(.+?)(?:;|\.|$)", text, re.I)
    if not match:
        return 0
    return len([value for value in re.split(r"\s*,\s*|\s+and\s+", match.group(1)) if value.strip()])


def _authoring_interface(
    contract: dict[str, object],
    template: dict[str, object],
    lane: str,
    artifact_kind: str,
    evidence_atoms: list[dict[str, object]] | None = None,
) -> str:
    _ = (template, evidence_atoms)
    if not contract:
        return "grounded_artifact"
    instruction = str(contract.get("public_instruction") or "").lower()
    if artifact_kind == "localization":
        return "localization_replacement"
    if artifact_kind == "math" and any(
        term in instruction for term in ("screenshot", "shown in the image", "shown in this image")
    ):
        return "visual_formula_replacement"
    if lane != "deep" or artifact_kind not in {"table", "diagram", "mixed"}:
        return "grounded_artifact"
    # The agent writes LaTeX; the plan owns placement and build details.
    return "grounded_artifact"


def _matches(lines: list[str], text: str | None, pattern: str | None) -> list[int]:
    if text:
        return [index for index, line in enumerate(lines, 1) if text in line]
    if pattern:
        compiled = re.compile(pattern)
        return [index for index, line in enumerate(lines, 1) if compiled.search(line)]
    return []


def _match_spans(text: str, exact: str | None, pattern: str | None) -> list[dict[str, object]]:
    if exact:
        matches = re.finditer(re.escape(exact), text)
    elif pattern:
        matches = re.finditer(pattern, text, re.M)
    else:
        return []
    return [
        {
            "start": match.start(),
            "end": match.end(),
            "text": match.group(0),
            "line": text.count("\n", 0, match.start()) + 1,
        }
        for match in matches
    ]


def _structural_before_boundary(text: str, contract: dict[str, object]) -> dict[str, object] | None:
    """Resolve an explicit before-section/input boundary from the public instruction."""
    instruction = str(contract.get("public_instruction") or "")
    section_names = re.findall(
        r"before\s+(?:the\s+)?`([^`]+)`",
        instruction,
        re.I,
    )
    for name in section_names:
        pattern = re.compile(rf"(?m)^[ \t]*\\(?:sub)*section\*?(?:\[[^\]\n]*\])?\{{{re.escape(name)}\}}")
        matches = list(pattern.finditer(text))
        if len(matches) == 1:
            match = matches[0]
            return {
                "start": match.start(),
                "end": match.end(),
                "text": match.group(0),
                "line": text.count("\n", 0, match.start()) + 1,
                "direction": "before",
                "kind": "named_section",
            }

    input_match = re.search(r"before\s+(?:the\s+)?([A-Za-z][A-Za-z0-9_-]*)\s+input", instruction, re.I)
    if input_match:
        keyword = input_match.group(1)
        pattern = re.compile(rf"(?m)^\s*\\input\{{[^}}]*{re.escape(keyword)}[^}}]*\}}")
        matches = list(pattern.finditer(text))
        if len(matches) == 1:
            match = matches[0]
            return {
                "start": match.start(),
                "end": match.end(),
                "text": match.group(0),
                "line": text.count("\n", 0, match.start()) + 1,
                "direction": "before",
                "kind": "named_input",
            }
    return None


def _excerpt(lines: list[str], start: int, end: int) -> list[dict[str, object]]:
    return [
        {"line": line_number, "text": lines[line_number - 1]}
        for line_number in range(max(1, start), min(len(lines), end) + 1)
    ]


def _compact_excerpt(rows: list[dict[str, object]], center: int, radius: int = 4) -> list[dict[str, object]]:
    return [row for row in rows if abs(int(row["line"]) - center) <= radius]


def _receipt_authoring_packet(packet: dict[str, object]) -> dict[str, object]:
    if packet.get("authoring_interface") not in {
        "grounded_artifact", "grounded_manifest", "deterministic_manifest_builder",
        "localization_replacement", "visual_formula_replacement",
    }:
        return packet
    contract = packet.get("task_contract") if isinstance(packet.get("task_contract"), dict) else {}
    compact_contract = {
        key: contract.get(key)
        for key in (
            "target_file", "artifact_forms", "required_parts",
            "count_bounds", "table_columns", "forbidden_tokens",
        )
    }
    compact = {
        "authoring_interface": packet.get("authoring_interface"),
        "manifest_repair_limit": packet.get("manifest_repair_limit"),
        "task_contract": compact_contract,
        "evidence_atom_count": len(packet.get("evidence_atoms") or []),
        "manifest_template": (
            None
            if packet.get("authoring_interface") == "deterministic_manifest_builder"
            else packet.get("manifest_template")
        ),
        "blocking_facts": packet.get("blocking_facts"),
    }
    if packet.get("authoring_interface") == "grounded_artifact":
        compact.pop("manifest_template", None)
        compact.pop("manifest_repair_limit", None)
    if packet.get("authoring_interface") == "localization_replacement":
        compact["localization_block_count"] = len(packet.get("localization_blocks") or [])
    if packet.get("authoring_interface") == "visual_formula_replacement":
        compact["visual_formula_slot"] = packet.get("visual_formula_slot")
    return compact


def _localization_worksheet(packet: dict[str, object]) -> str:
    rows = [
        "Translate only these blocks. Return one JSON object with a blocks array.",
        "Each item must contain source_heading and latex. Preserve every listed literal and macro.",
    ]
    for block in packet.get("localization_blocks") or []:
        if not isinstance(block, dict):
            continue
        rows.extend(
            [
                f"BEGIN BLOCK: {block.get('heading')}",
                "required_texttt_literals=" + json.dumps(block.get("required_texttt_literals") or []),
                "required_macros=" + json.dumps(block.get("required_macros") or []),
                str(block.get("source_latex") or ""),
                f"END BLOCK: {block.get('heading')}",
            ]
        )
    return "\n".join(rows) + "\n"


def _evidence_worksheet(packet: dict[str, object]) -> str:
    rows = [
        "Write one complete LaTeX fragment grounded in these source excerpts. Do not add unsupported claims. No JSON or evidence-ID annotations are needed.",
        "FORMAT: evidence_id | source_span | roles | allowed_transforms | exact_source_text",
    ]
    for atom in packet.get("evidence_atoms") or []:
        if not isinstance(atom, dict):
            continue
        raw = re.sub(r"\s+", " ", str(atom.get("raw_text") or "")).strip()
        rows.append(
            " | ".join(
                [
                    str(atom.get("id") or ""),
                    f"{atom.get('source_file')}:{atom.get('start_line')}-{atom.get('end_line')}",
                    "roles=" + ",".join(str(value) for value in atom.get("semantic_roles") or []),
                    ",".join(str(value) for value in atom.get("allowed_transformations") or []),
                    raw,
                ]
            )
        )
    return "\n".join(rows) + "\n"


def _execution_lane(args: argparse.Namespace) -> str:
    if args.lane != "auto":
        return args.lane
    if args.visual_required or args.artifact_kind in {"table", "diagram", "mixed"}:
        return "deep"
    return "fast"


def _carrier_contract(*, artifact_kind: str, twocolumn: bool) -> dict[str, object]:
    if artifact_kind == "table":
        preferred = "compact_table_or_definition_list" if twocolumn else "table"
    elif artifact_kind == "mixed":
        preferred = "separate_equations_and_table_star" if twocolumn else "separate_native_blocks"
    elif artifact_kind == "diagram":
        preferred = "figure_star" if twocolumn else "figure"
    else:
        preferred = "native_inline_or_display"
    return {
        "preferred": preferred,
        "twocolumn": twocolumn,
        "single_column_prose_table_max_columns": 2 if twocolumn else 4,
        "wide_prose_table_wrapping_spec": (
            r"p{0.12\textwidth}p{0.13\textwidth}p{0.24\textwidth}p{0.27\textwidth}"
            if twocolumn
            else None
        ),
        "wide_prose_table_wrapping_specs_by_columns": {
            "3": r"p{0.14\textwidth}p{0.30\textwidth}p{0.40\textwidth}",
            "4": r"p{0.12\textwidth}p{0.13\textwidth}p{0.24\textwidth}p{0.27\textwidth}",
            "5": r"p{0.14\textwidth}p{0.14\textwidth}p{0.14\textwidth}p{0.14\textwidth}p{0.14\textwidth}",
        } if twocolumn else {},
        "wide_prose_table_natural_columns_allowed": 0 if twocolumn else 2,
        "wide_float_requires_target_page_validation": bool(twocolumn),
        "scaling_allowed": False,
    }


def _math_contract(
    *,
    root: Path,
    source: Path,
    text: str,
    class_name: str | None,
    packages: list[str],
) -> dict[str, object]:
    class_text = ""
    if class_name:
        for candidate in (source.parent / f"{class_name}.cls", root / f"{class_name}.cls"):
            if candidate.is_file():
                class_text = candidate.read_text(encoding="utf-8", errors="replace")
                break
    align_available = bool(
        {"amsmath", "mathtools"}.intersection(packages)
        or re.search(r"\\begin\s*\{align\*?\}", text)
        or re.search(r"(?:amsmath|newenvironment\s*\{align|def\\align)", class_text)
    )
    return {
        "aligned_environment": "align" if align_available else "equation",
        "align_available": align_available,
        "class_capability_checked": bool(class_text),
        "read_class_source": False,
        "new_high_risk_block_requires_inside_comment": True,
        "required_comment_template": "% cg-evidence: <exact local pointer>; derived|reconstruction|audit abstraction|proposed",
        "reuse_source_notation_only": True,
    }


def _command(name: str) -> str | None:
    return shutil.which(name)


def _external_renderer() -> str | None:
    raw = str(os.environ.get("CG_PDF_RENDER_PYTHON") or "").strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    if not path.is_file():
        return None
    probe = subprocess.run(
        [str(path), "-c", "import fitz; print('ok')"],
        capture_output=True,
        text=True,
        check=False,
    )
    return str(path) if probe.returncode == 0 else None


def _kpsewhich(*names: str) -> dict[str, str | None]:
    executable = shutil.which("kpsewhich")
    if not executable:
        return {name: None for name in names}
    result: dict[str, str | None] = {}
    for name in names:
        probe = subprocess.run([executable, name], capture_output=True, text=True, check=False)
        value = probe.stdout.strip()
        result[name] = value or None
    return result


def _font_available(name: str) -> bool:
    executable = shutil.which("fc-match")
    if not executable:
        return False
    probe = subprocess.run(
        [executable, "-f", "%{family}\n", name],
        capture_output=True,
        text=True,
        check=False,
    )
    return probe.returncode == 0 and name.lower() in probe.stdout.lower()


def _default_build_command(*, source: Path, packages: list[str]) -> str | None:
    latexmk = _command("latexmk")
    needs_unicode_engine = any(package in {"fontspec", "xeCJK", "ctex"} for package in packages)
    if latexmk:
        engine = "-xelatex" if needs_unicode_engine else "-pdf"
        return " ".join(
            [
                shlex.quote(latexmk),
                engine,
                "-interaction=nonstopmode",
                "-halt-on-error",
                shlex.quote(source.name),
            ]
        )
    engine = _command("xelatex" if needs_unicode_engine else "pdflatex")
    if not engine:
        return None
    return " ".join(
        [
            shlex.quote(engine),
            "-interaction=nonstopmode",
            "-halt-on-error",
            shlex.quote(source.name),
        ]
    )


def _localization_recipe(
    *,
    text: str,
    lines: list[str],
    source: Path,
    packages: list[str],
    target_script: str,
) -> dict[str, object]:
    latexmk = _command("latexmk")
    xelatex = _command("xelatex")
    package_paths = _kpsewhich("xeCJK.sty")
    font = "Noto Serif CJK SC"
    route_available = bool(latexmk and xelatex and package_paths["xeCJK.sty"] and _font_available(font))
    package_present = "xeCJK" in packages or "ctex" in packages
    font_present = bool(CJK_SETUP_RE.search(text))
    package_lines = [
        index
        for index, line in enumerate(lines, 1)
        if PACKAGE_RE.search(line)
    ]
    documentclass_lines = [
        index
        for index, line in enumerate(lines, 1)
        if DOCUMENTCLASS_RE.search(line)
    ]
    insert_after = max(package_lines or documentclass_lines or [1])
    setup_lines: list[str] = []
    if not package_present:
        setup_lines.append(r"\usepackage{xeCJK}")
    if not font_present:
        setup_lines.append(r"\setCJKmainfont{Noto Serif CJK SC}")
    build_command = (
        " ".join(
            [
                shlex.quote(str(latexmk)),
                "-xelatex",
                "-interaction=nonstopmode",
                "-halt-on-error",
                shlex.quote(source.name),
            ]
        )
        if latexmk
        else None
    )
    return {
        "target_script": target_script,
        "cjk_detection": "translated text contains Han, Hiragana, Katakana, or Hangul characters",
        "selected": target_script == "cjk",
        "route": "xelatex-xecjk-noto-serif-cjk-sc",
        "available": route_available,
        "build_command": build_command,
        "source_setup": {
            "required": bool(setup_lines),
            "insert_after_line": insert_after,
            "lines": setup_lines,
        },
        "repair_policy": {
            "missing_glyph_or_changed_line_overfull": "apply source_setup once, then use build_command",
            "font_or_engine_search_allowed": False,
            "manual_build_allowed": False,
            "threshold_override_allowed": False,
        },
    }


def _plan(args: argparse.Namespace) -> dict[str, object]:
    root = args.root.resolve()
    source = (root / args.source).resolve()
    if root != source and root not in source.parents:
        raise SystemExit("source escapes --root")
    if not source.is_file():
        raise SystemExit(f"source not found: {source}")
    task_contract = normalize_contract(load_task_contract(os.environ.get("CG_TASK_CONTRACT_PATH")))
    if args.artifact_kind == "auto":
        inferred_kind, inferred_script, inferred_visual = _infer_artifact_kind(task_contract)
        args.artifact_kind = inferred_kind
        if args.target_script == "auto":
            args.target_script = inferred_script
        args.visual_required = bool(args.visual_required or inferred_visual)
    contract_target = str(task_contract.get("target_file") or "").strip()
    requested_source = Path(args.source).as_posix()
    target_matches = not contract_target or Path(contract_target).as_posix() == requested_source
    contract_anchor = str(task_contract.get("insertion_anchor") or "")
    anchor_text = contract_anchor or args.anchor_text
    anchor_regex = None if contract_anchor else args.anchor_regex
    text = source.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    class_match = DOCUMENTCLASS_RE.search(text)
    options = (
        [item.strip() for item in class_match.group(1).split(",") if item.strip()]
        if class_match and class_match.group(1)
        else []
    )
    class_name = class_match.group(2) if class_match else None
    packages = sorted({part.strip() for group in PACKAGE_RE.findall(text) for part in group.split(",") if part.strip()})
    twocolumn = "twocolumn" in options or bool(re.search(r"\\twocolumn\b", text))
    if class_name in {"aa", "aanda", "mnras", "IEEEtran", "ieeetran"} and "onecolumn" not in options:
        twocolumn = True
    anchor_spans = _match_spans(text, anchor_text, anchor_regex)
    structural_boundary = _structural_before_boundary(text, task_contract)
    evidence_spans = _match_spans(text, args.evidence_text, args.evidence_regex)
    anchors = [int(match["line"]) for match in anchor_spans]
    evidence_matches = [int(match["line"]) for match in evidence_spans]
    lane = _execution_lane(args)
    anchor_line = int(structural_boundary["line"]) if structural_boundary else (anchors[0] if anchors else 1)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    evidence_line = (
        min(evidence_matches, key=lambda value: abs(value - anchor_line))
        if evidence_matches
        else None
    )
    anchor_start = max(1, anchor_line - args.window)
    anchor_end = min(len(lines), anchor_line + args.window)
    evidence_start = max(1, (evidence_line or 1) - args.evidence_window)
    evidence_end = min(len(lines), (evidence_line or 1) + args.evidence_window)
    evidence_atoms = build_evidence_atoms(
        source=source,
        text=text,
        contract=task_contract,
        anchor_line=anchor_line,
    ) if task_contract else []
    visual: dict[str, object] = {
        "pdftoppm": _command("pdftoppm"),
        "pdftocairo": _command("pdftocairo"),
        "fitz_python_module": importlib.util.find_spec("fitz") is not None,
        "pillow_python_module": importlib.util.find_spec("PIL") is not None,
        "isolated_visual_python": _external_renderer(),
    }
    visual["pdf_render_available"] = bool(
        visual["pdftoppm"]
        or visual["pdftocairo"]
        or visual["fitz_python_module"]
        or visual["isolated_visual_python"]
    )
    visual["image_crop_available"] = True
    localization_recipe = (
        _localization_recipe(
            text=text,
            lines=lines,
            source=source,
            packages=packages,
            target_script=args.target_script,
        )
        if args.artifact_kind == "localization"
        else None
    )
    build_root = _find_build_root(root, source)
    build_text = build_root.read_text(encoding="utf-8", errors="replace")
    build_packages = sorted({
        part.strip() for group in PACKAGE_RE.findall(build_text)
        for part in group.split(",") if part.strip()
    })
    closure_build_command = _default_build_command(source=build_root, packages=build_packages) or "<existing command>"
    if (
        isinstance(localization_recipe, dict)
        and args.target_script == "cjk"
        and localization_recipe.get("build_command")
    ):
        closure_build_command = str(localization_recipe["build_command"])
    task_manifest_template = manifest_template(task_contract) if task_contract else None
    authoring_interface = _authoring_interface(
        task_contract,
        task_manifest_template or {},
        lane,
        args.artifact_kind,
        evidence_atoms,
    )
    localization_blocks = (
        _localization_blocks(text, task_contract)
        if authoring_interface == "localization_replacement"
        else []
    )
    visual_formula_slot = (
        _visual_formula_slot(root, text, task_contract)
        if authoring_interface == "visual_formula_replacement"
        else None
    )
    if authoring_interface == "deterministic_manifest_builder":
        evidence_atoms.append(
            {
                "id": "C-task-structure",
                "source_file": "<runtime-contract>",
                "start_line": 0,
                "end_line": 0,
                "kind": "contract",
                "raw_text": str(task_contract.get("public_instruction") or ""),
                "labels": [],
                "matched_terms": [],
                "allowed_transformations": ["audit_abstraction"],
                "semantic_roles": [],
                "authority": "runtime_contract",
            }
        )
    authoring_packet: dict[str, object] = {
        "task_contract": task_contract,
        "anchor_excerpt": _compact_excerpt(
            _excerpt(lines, anchor_start, anchor_end),
            anchor_line,
        ),
        "evidence_excerpt": (
            _excerpt(lines, evidence_start, evidence_end)
            if evidence_line is not None
            else []
        ),
        "evidence_atoms": evidence_atoms,
        "manifest_template": task_manifest_template,
        "manifest_item_schema": manifest_item_schema() if task_contract else None,
        "authoring_interface": authoring_interface,
        "manifest_repair_limit": 1,
        "localization_blocks": localization_blocks,
        "visual_formula_slot": visual_formula_slot,
    }
    selector_span = structural_boundary or (anchor_spans[0] if len(anchor_spans) == 1 else None)
    plan: dict[str, object] = {
        "schema_version": "cg-plan/v2",
        "root": str(root),
        "source": str(source),
        "build_root": str(build_root),
        "source_sha256": source_hash,
        "document_class": class_name,
        "document_class_options": options,
        "twocolumn": twocolumn,
        "packages": packages,
        "anchor_matches": anchors,
        "anchor_unique": selector_span is not None,
        "anchor_selector": {
            "line": int(selector_span["line"]) if selector_span else None,
            "exact_line": lines[int(selector_span["line"]) - 1] if selector_span else None,
            "match_start": int(selector_span["start"]) if selector_span else None,
            "match_end": int(selector_span["end"]) if selector_span else None,
            "match_text": str(selector_span["text"]) if selector_span else None,
            "direction": str(selector_span.get("direction") or "after") if selector_span else None,
            "insertion_point": (
                "before_structural_boundary"
                if structural_boundary
                else "after_exact_match"
            ),
        },
        "anchor_context": {
            "start": anchor_start,
            "end": anchor_end,
        },
        "anchor_excerpt": _excerpt(lines, anchor_start, anchor_end),
        "evidence_matches": evidence_matches,
        "evidence_context": (
            {"start": evidence_start, "end": evidence_end}
            if evidence_line is not None
            else None
        ),
        "evidence_excerpt": (
            _excerpt(lines, evidence_start, evidence_end)
            if evidence_line is not None
            else []
        ),
        "artifact_kind": args.artifact_kind,
        "target_script": args.target_script,
        "localization_recipe": localization_recipe,
        "execution_lane": lane,
        "lane": lane,
        "carrier_contract": _carrier_contract(
            artifact_kind=args.artifact_kind,
            twocolumn=twocolumn,
        ),
        "math_contract": _math_contract(
            root=root,
            source=source,
            text=text,
            class_name=class_name,
            packages=packages,
        ),
        "edit_contract": {
            "mode": (
                "replace_localization_blocks"
                if authoring_interface == "localization_replacement"
                else "replace_visual_formula_placeholder"
                if authoring_interface == "visual_formula_replacement"
                else "insert_after_anchor"
            ),
            "insertion_granularity": "exact_match_not_whole_line",
            "preserve_existing_source": True,
            "source_hash_must_match": True,
            "apply_tool": "cg_apply.py",
            "apply_normalizes_prose_table_carrier": True,
            "scientific_table_rows_require_inline_cg_evidence_comments": True,
            "table_level_cg_evidence_comment_allowed_for_one_shared_source_span": True,
        },
        "visual": visual,
        "fonts": _kpsewhich("xeCJK.sty", "ctex.sty", "texgyretermes-regular.otf"),
        "build_commands": {name: _command(name) for name in ("latexmk", "xelatex", "pdflatex", "lualatex")},
        "budgets": {
            "max_additional_source_reads": 0 if lane == "fast" else 1,
            "max_distinct_source_validations": 2,
            "max_compile_runs": 1 if lane == "fast" else 2,
            "max_visual_inspections": 0 if lane == "fast" else 1,
        },
        "closure_contract": {
            "build_command": closure_build_command,
            "command": (
                "python3 <skill-dir>/scripts/cg_validate_once.py "
                f"--root <repo> --source {args.source} --lane {lane} "
                f"--build-command {shlex.quote(closure_build_command)}"
            ),
            "authoritative_field": "closure_allowed",
            "close_value": True,
            "stop_values": ["budget_exhausted", "stop_unresolved"],
            "read_script_source": False,
            "direct_build_allowed": False,
            "repair_target": "current_source",
            "rerun_cg_apply": False,
            "manual_build_allowed": False,
            "read_helper_source": False,
        },
        "build_command": closure_build_command,
        "authoring_packet": authoring_packet,
        "blocking_facts": [],
    }
    blocking = plan["blocking_facts"]
    assert isinstance(blocking, list)
    if contract_target and not target_matches:
        blocking.append("runtime_target_file_mismatch")
    if (
        task_contract
        and str(task_contract.get("insertion_anchor_direction") or "after") != "after"
        and structural_boundary is None
    ):
        blocking.append("unsupported_runtime_anchor_direction")
    if not task_contract and not (anchor_text or anchor_regex):
        blocking.append("anchor_required_without_runtime_contract")
    if task_contract and selector_span is None and authoring_interface not in {
        "localization_replacement", "visual_formula_replacement"
    }:
        blocking.append("public_insertion_location_unresolved")
    if anchor_text or anchor_regex:
        if not anchors and structural_boundary is None:
            blocking.append("anchor_not_found")
        elif len(anchors) != 1 and structural_boundary is None:
            blocking.append("anchor_not_unique")
    if args.visual_required and not visual["pdf_render_available"]:
        blocking.append("pdf_renderer_unavailable")
    if lane == "fast" and args.visual_required:
        blocking.append("fast_lane_cannot_require_visual_validation")
    if (
        args.artifact_kind == "localization"
        and args.target_script == "cjk"
        and isinstance(localization_recipe, dict)
        and not localization_recipe.get("available")
    ):
        blocking.append("cjk_typesetting_route_unavailable")
    if authoring_interface == "localization_replacement" and not localization_blocks:
        blocking.append("localization_blocks_not_found")
    if authoring_interface == "visual_formula_replacement":
        if not isinstance(visual_formula_slot, dict):
            blocking.append("visual_formula_slot_not_found")
        elif not visual_formula_slot.get("asset_exists"):
            blocking.append("visual_formula_asset_not_found")
    authoring_packet.update(
        {
            "carrier_contract": plan["carrier_contract"],
            "math_contract": plan["math_contract"],
            "edit_contract": plan["edit_contract"],
            "closure_contract": plan["closure_contract"],
            "blocking_facts": blocking,
        }
    )
    plan["next_action"] = "stop_unresolved" if blocking else "edit_once"
    return plan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--source", required=True)
    parser.add_argument("--anchor-text")
    parser.add_argument("--anchor-file", type=Path)
    parser.add_argument("--anchor-regex")
    parser.add_argument("--window", type=int, default=24)
    parser.add_argument("--evidence-text")
    parser.add_argument("--evidence-file", type=Path)
    parser.add_argument("--evidence-regex")
    parser.add_argument("--evidence-window", type=int, default=16)
    parser.add_argument(
        "--artifact-kind",
        choices=("auto", "localization", "prose", "math", "table", "diagram", "mixed"),
        default="auto",
    )
    parser.add_argument("--lane", choices=("auto", "fast", "deep"), default="auto")
    parser.add_argument("--target-script", choices=("auto", "latin", "cjk"), default="auto")
    parser.add_argument("--visual-required", action="store_true")
    parser.add_argument("--output", type=Path, help="Write the full plan and print only a compact receipt")
    parser.add_argument("--evidence-output", type=Path, default=Path("/tmp/cg-evidence.txt"))
    args = parser.parse_args()
    if args.anchor_file:
        if args.anchor_text:
            parser.error("use only one of --anchor-text and --anchor-file")
        args.anchor_text = args.anchor_file.read_text(encoding="utf-8").strip()
    if args.evidence_file:
        if args.evidence_text:
            parser.error("use only one of --evidence-text and --evidence-file")
        args.evidence_text = args.evidence_file.read_text(encoding="utf-8").strip()
    plan = _plan(args)
    packet = plan.get("authoring_packet")
    if isinstance(packet, dict):
        interface = packet.get("authoring_interface")
        if interface in {"grounded_artifact", "grounded_manifest", "localization_replacement"}:
            args.evidence_output.parent.mkdir(parents=True, exist_ok=True)
            worksheet = (
                _localization_worksheet(packet)
                if interface == "localization_replacement"
                else _evidence_worksheet(packet)
            )
            args.evidence_output.write_text(worksheet, encoding="utf-8")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(plan, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        receipt_packet = _receipt_authoring_packet(plan["authoring_packet"])
        interface = receipt_packet.get("authoring_interface")
        if interface == "grounded_artifact":
            artifact_path = args.output.resolve().parent / "artifact.tex"
            receipt = {
                "schema_version": "cg-plan-receipt/v3",
                "plan": str(args.output.resolve()),
                "next_action": plan["next_action"],
                "authoring_packet": receipt_packet,
                "evidence_path": str(args.evidence_output),
                "artifact_path": str(artifact_path),
                "instructions": "Write only the requested insertion as one LaTeX fragment in artifact_path. Do not edit the manuscript. No JSON, evidence IDs, or transform fields. The submit command places the fragment and builds the paper.",
                "next_calls": [
                    f"ReadFile {args.evidence_output}",
                    f"WriteFile {artifact_path}",
                    shlex.join([
                        "python3", str(SCRIPT_DIR / "cg_submit.py"), "--root", str(args.root.resolve()),
                        "--plan", str(args.output.resolve()), "--artifact", str(artifact_path),
                    ]),
                ],
            }
        elif interface == "grounded_manifest":
            manifest_path = args.output.resolve().parent / "manifest.json"
            receipt = {
                "schema_version": "cg-plan-receipt/v2",
                "plan": str(args.output.resolve()),
                "next_action": plan["next_action"],
                "lane": plan["lane"],
                "authoring_packet": receipt_packet,
                "evidence_path": str(args.evidence_output),
                "manifest_path": str(manifest_path),
                "next_calls": [
                    f"ReadFile {args.evidence_output}",
                    f"WriteFile {manifest_path}",
                    shlex.join([
                        "python3", str(SCRIPT_DIR / "cg_submit.py"), "--root", str(args.root.resolve()),
                        "--plan", str(args.output.resolve()), "--manifest", str(manifest_path),
                    ]),
                ],
            }
        elif interface == "deterministic_manifest_builder":
            receipt = {
                "schema_version": "cg-plan-receipt/v3",
                "plan": str(args.output.resolve()),
                "next_action": plan["next_action"],
                "lane": plan["lane"],
                "artifact_kind": plan["artifact_kind"],
                "authoring_packet": receipt_packet,
                "next_calls": [
                    "python3 <scripts>/cg_build_manifest.py --plan "
                    f"{args.output} --output /tmp/cg-manifest.json",
                    "python3 <scripts>/cg_submit.py --root . --plan "
                    f"{args.output} --manifest /tmp/cg-manifest.json",
                ],
            }
        elif interface == "localization_replacement":
            translation_path = args.output.resolve().with_name("translation.json")
            receipt = {
                "schema_version": "cg-plan-receipt/v3",
                "plan": str(args.output.resolve()),
                "next_action": plan["next_action"],
                "lane": plan["lane"],
                "artifact_kind": plan["artifact_kind"],
                "authoring_packet": receipt_packet,
                "translation_source": str(args.evidence_output),
                "translation_input": str(translation_path),
                "next_calls": [
                    f"ReadFile {args.evidence_output}",
                    f"WriteFile {translation_path}",
                    shlex.join([
                        "python3", str(SCRIPT_DIR / "cg_localize.py"), "--root", str(args.root.resolve()),
                        "--plan", str(args.output.resolve()), "--translations", str(translation_path),
                    ]),
                ],
            }
        elif interface == "visual_formula_replacement":
            slot = receipt_packet.get("visual_formula_slot") or {}
            artifact_path = args.output.resolve().with_name("formula.tex")
            receipt = {
                "schema_version": "cg-plan-receipt/v3",
                "plan": str(args.output.resolve()),
                "next_action": plan["next_action"],
                "lane": plan["lane"],
                "artifact_kind": plan["artifact_kind"],
                "authoring_packet": receipt_packet,
                "visual_asset": slot.get("asset") if isinstance(slot, dict) else None,
                "formula_input": str(artifact_path),
                "next_calls": [
                    f"ReadMediaFile {slot.get('asset') if isinstance(slot, dict) else '<asset>'}",
                    f"WriteFile {artifact_path}",
                    shlex.join([
                        "python3", str(SCRIPT_DIR / "cg_replace_formula.py"), "--root", str(args.root.resolve()),
                        "--plan", str(args.output.resolve()), "--artifact", str(artifact_path),
                    ]),
                ],
            }
        else:
            receipt = {
                    "schema_version": "cg-plan-receipt/v1",
                    "plan": str(args.output.resolve()),
                    "source": plan["source"],
                    "next_action": plan["next_action"],
                    "execution_lane": plan["execution_lane"],
                    "lane": plan["lane"],
                    "build_command": plan["build_command"],
                    "anchor_line": plan["anchor_selector"]["line"],
                    "carrier": plan["carrier_contract"]["preferred"],
                    "allowed_artifact_kinds": [
                        "localization", "prose", "math", "table", "diagram", "mixed"
                    ],
                    "authoring_packet": receipt_packet,
                    "manifest_path": "/tmp/cg-manifest.json",
                    "submit_command": (
                        "python3 <scripts>/cg_submit.py --root <repo> "
                        f"--plan {args.output} --manifest /tmp/cg-manifest.json"
                    ),
                }
        if plan["blocking_facts"]:
            receipt["next_calls"] = []
        print(json.dumps(receipt, ensure_ascii=True, sort_keys=True))
    else:
        print(json.dumps(plan, ensure_ascii=True, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
