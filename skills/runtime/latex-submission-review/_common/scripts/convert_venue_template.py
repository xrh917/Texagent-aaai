import argparse
import json
import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

REPORT_SECTION_ORDER = [
    "Source paper",
    "Detected main file / engine / bib pipeline",
    "Conversion targets",
    "Compile status",
    "Preserved structures",
    "Template-specific adjustments",
    "Manual follow-up items",
    "Warnings / unresolved issues",
]

IGNORED_COPY_PATTERNS = shutil.ignore_patterns(
    "*.aux",
    "*.log",
    "*.out",
    "*.toc",
    "*.fls",
    "*.fdb_latexmk",
    "*.synctex.gz",
    "*.bcf",
    "*.run.xml",
    "*.blg",
    "*.bbl",
)

SETTINGS_FILTER_PATTERNS = (
    r"\\usepackage(?:\[[^\]]*\])?\{geometry\}",
    r"\\usepackage(?:\[[^\]]*\])?\{fancyhdr\}",
    r"\\pagestyle\{fancy\}",
    r"\\fancyhead\[\]\{\}",
    r"\\renewcommand\{\\headrulewidth\}",
    r"\\usepackage(?:\[[^\]]*\])?\{nopageno\}",
)

TARGET_EXTRA_FILTER_PATTERNS = {
    "aaai": (
        r"\\usepackage(?:\[[^\]]*\])?\{biblatex\}",
        r"\\addbibresource\{[^}]+\}",
        r"\\renewcommand\*?\{\\nameyeardelim\}",
        r"\\setcounter\{biburl(?:num|uc|lc)penalty\}",
        r"\\DeclareCiteCommand",
        r"\\usebibmacro\{",
        r"\\printtext\[bibhyperref\]",
        r"\\multicitedelim",
        r"\\mkbib",
        r"\\usepackage(?:\[[^\]]*\])?\{hyperref\}",
        r"\\usepackage(?:\[[^\]]*\])?\{xcolor\}",
    ),
    "acl-arr": (
        r"\\usepackage(?:\[[^\]]*\])?\{biblatex\}",
        r"\\addbibresource\{[^}]+\}",
        r"\\renewcommand\*?\{\\nameyeardelim\}",
        r"\\setcounter\{biburl(?:num|uc|lc)penalty\}",
        r"\\DeclareCiteCommand",
        r"\\usebibmacro\{",
        r"\\printtext\[bibhyperref\]",
        r"\\multicitedelim",
        r"\\mkbib",
        r"\\usepackage(?:\[[^\]]*\])?\{hyperref\}",
    ),
    "neurips": (
        r"\\usepackage(?:\[[^\]]*\])?\{biblatex\}",
        r"\\addbibresource\{[^}]+\}",
        r"\\renewcommand\*?\{\\nameyeardelim\}",
        r"\\setcounter\{biburl(?:num|uc|lc)penalty\}",
        r"\\DeclareCiteCommand",
        r"\\usebibmacro\{",
        r"\\printtext\[bibhyperref\]",
        r"\\multicitedelim",
        r"\\mkbib",
        r"\\usepackage(?:\[[^\]]*\])?\{hyperref\}",
    ),
    "acm-sigconf": (
        r"\\usepackage(?:\[[^\]]*\])?\{amssymb\}",
        r"\\usepackage(?:\[[^\]]*\])?\{biblatex\}",
        r"\\addbibresource\{[^}]+\}",
        r"\\renewcommand\*?\{\\nameyeardelim\}",
        r"\\setcounter\{biburl(?:num|uc|lc)penalty\}",
        r"\\DeclareCiteCommand",
        r"\\usebibmacro\{",
        r"\\printtext\[bibhyperref\]",
        r"\\multicitedelim",
        r"\\mkbib",
    ),
    "acm-kdd": (
        r"\\usepackage(?:\[[^\]]*\])?\{amssymb\}",
        r"\\usepackage(?:\[[^\]]*\])?\{biblatex\}",
        r"\\addbibresource\{[^}]+\}",
        r"\\renewcommand\*?\{\\nameyeardelim\}",
        r"\\setcounter\{biburl(?:num|uc|lc)penalty\}",
        r"\\DeclareCiteCommand",
        r"\\usebibmacro\{",
        r"\\printtext\[bibhyperref\]",
        r"\\multicitedelim",
        r"\\mkbib",
    ),
    "ieee-conference": (),
    "ieee-icra": (
        r"\\usepackage(?:\[[^\]]*\])?\{biblatex\}",
        r"\\addbibresource\{[^}]+\}",
        r"\\renewcommand\*?\{\\nameyeardelim\}",
        r"\\setcounter\{biburl(?:num|uc|lc)penalty\}",
        r"\\DeclareCiteCommand",
        r"\\usebibmacro\{",
        r"\\printtext\[bibhyperref\]",
        r"\\multicitedelim",
        r"\\mkbib",
        r"\\usepackage(?:\[[^\]]*\])?\{caption\}",
        r"\\captionsetup(?:\[[^\]]*\])?\{[^}]*\}",
        r"\\usepackage(?:\[[^\]]*\])?\{tgpagella\}",
        r"\\usepackage(?:\[[^\]]*\])?\{roboto\}",
        r"\\renewcommand\{\\sfdefault\}\{[^}]*\}",
        r"\\usepackage(?:\[[^\]]*\])?\{enumitem\}",
        r"\\setitemize\{[^}]*\}",
        r"\\renewcommand\{\\bold\}\[1\]\{.*",
    ),
    "iclr": (
        r"\\usepackage(?:\[[^\]]*\])?\{biblatex\}",
        r"\\addbibresource\{[^}]+\}",
        r"\\renewcommand\*?\{\\nameyeardelim\}",
        r"\\setcounter\{biburl(?:num|uc|lc)penalty\}",
        r"\\DeclareCiteCommand",
        r"\\usebibmacro\{",
        r"\\printtext\[bibhyperref\]",
        r"\\multicitedelim",
        r"\\mkbib",
        r"\\usepackage(?:\[[^\]]*\])?\{hyperref\}",
        r"\\usepackage(?:\[[^\]]*\])?\{xcolor\}",
    ),
    "icml": (
        r"\\usepackage(?:\[[^\]]*\])?\{biblatex\}",
        r"\\addbibresource\{[^}]+\}",
        r"\\renewcommand\*?\{\\nameyeardelim\}",
        r"\\setcounter\{biburl(?:num|uc|lc)penalty\}",
        r"\\DeclareCiteCommand",
        r"\\usebibmacro\{",
        r"\\printtext\[bibhyperref\]",
        r"\\multicitedelim",
        r"\\mkbib",
        r"\\usepackage(?:\[[^\]]*\])?\{hyperref\}",
        r"\\usepackage(?:\[[^\]]*\])?\{xcolor\}",
        r"\\usepackage(?:\[[^\]]*\])?\{caption\}",
        r"\\captionsetup(?:\[[^\]]*\])?\{[^}]*\}",
        r"\\usepackage(?:\[[^\]]*\])?\{tgpagella\}",
        r"\\usepackage(?:\[[^\]]*\])?\{roboto\}",
        r"\\renewcommand\{\\sfdefault\}\{[^}]*\}",
        r"\\usepackage(?:\[[^\]]*\])?\{enumitem\}",
        r"\\setitemize\{[^}]*\}",
        r"\\renewcommand\{\\bold\}\[1\]\{.*",
    ),
}

ACM_TARGETS = {"acm-sigconf", "acm-kdd"}
IEEE_TARGETS = {"ieee-conference", "ieee-icra"}
AAAI_TARGETS = {"aaai"}
ACL_TARGETS = {"acl-arr"}
NEURIPS_TARGETS = {"neurips"}
ICML_TARGETS = {"icml"}
ICLR_TARGETS = {"iclr"}
REVIEW_ANONYMOUS_ONLY_TARGETS: set[str] = set()
ARTICLE_STYLE_TARGETS = AAAI_TARGETS | ACL_TARGETS | NEURIPS_TARGETS | ICLR_TARGETS | ICML_TARGETS
TWO_COLUMN_TARGETS = ACM_TARGETS | IEEE_TARGETS | AAAI_TARGETS | ACL_TARGETS | NEURIPS_TARGETS | ICML_TARGETS
SHARED_APPENDIX_LAYOUT_TARGETS = {"acm-kdd", "ieee-icra", "aaai", "acl-arr", "neurips", "iclr", "icml"}
PRESENTATION_AWARE_TARGETS = {"acm-kdd", "ieee-icra", "aaai", "acl-arr", "neurips", "icml"}
SUMMARY_FLOAT_REHOME_TARGETS = PRESENTATION_AWARE_TARGETS | ICLR_TARGETS
FULL_WIDTH_LATEX_MARKERS = (
    "width=\\textwidth",
    "width=\\linewidth",
    "\\resizebox{\\textwidth}{!}",
    "\\resizebox{\\linewidth}{!}",
)

def _env_flag(name: str, default: bool = False) -> bool:
    value = str(os.environ.get(name, "") or "").strip().lower()
    if not value:
        return default
    return value in {"1", "true", "yes", "on"}


def _allow_template_style_patching() -> bool:
    # Template style patching mutates copied template assets. Leave disabled
    # unless a caller explicitly opts in.
    return _env_flag("VENUE_CONVERSION_ALLOW_TEMPLATE_STYLE_PATCH", default=False)


@dataclass
class TargetConfig:
    target_id: str
    class_name: str
    class_options: str
    template_root: Path | None = None
    abstract_before_maketitle: bool = False
    supports_keywords: bool = False
    supports_ccs: bool = False
    supports_teaser_frontmatter: bool = False


@dataclass(frozen=True)
class ModeConfig:
    mode_id: str
    anonymize: bool
    strip_acknowledgments: bool


@dataclass
class SourceAnalysis:
    repo_root: Path
    main_file: str
    engine: str
    bibliography_mode: str
    bibliography_sources: list[str]
    bibliography_style: str
    title: str
    author: str
    raw_author_block: str
    date: str
    template_class: str
    body_text: str
    settings_text: str
    section_inputs: list[str]
    abstract_status: str
    abstract_section_title: str
    appendix_present: bool
    figure_count: int
    table_count: int
    equation_count: int
    citation_count: int
    keywords_present: bool
    ccs_present: bool


@dataclass
class TargetResult:
    target_id: str
    workspace: Path
    success: bool | None
    pdf_path: Path | None
    command: list[str]
    warnings: list[str]
    artifact_manifest_path: Path | None = None
    visual_feedback_path: Path | None = None
    visual_iterations: int = 0
    visual_findings: list[str] = field(default_factory=list)


@dataclass
class ConversionRunResult:
    run_root: Path
    analysis: SourceAnalysis
    targets: list[TargetResult]
    report_payload: dict[str, list[str]]


TARGET_CONFIGS = {
    "aaai": TargetConfig(
        target_id="aaai",
        class_name="article",
        class_options="letterpaper",
        abstract_before_maketitle=False,
    ),
    "acl-arr": TargetConfig(
        target_id="acl-arr",
        class_name="article",
        class_options="11pt",
        abstract_before_maketitle=False,
    ),
    "neurips": TargetConfig(
        target_id="neurips",
        class_name="article",
        class_options="",
        abstract_before_maketitle=False,
    ),
    "acm-sigconf": TargetConfig(
        target_id="acm-sigconf",
        class_name="acmart",
        class_options="sigconf,review",
        abstract_before_maketitle=True,
        supports_keywords=True,
        supports_ccs=True,
        supports_teaser_frontmatter=False,
    ),
    "acm-kdd": TargetConfig(
        target_id="acm-kdd",
        class_name="acmart",
        class_options="sigconf,review",
        abstract_before_maketitle=True,
        supports_keywords=True,
        supports_ccs=True,
        supports_teaser_frontmatter=False,
    ),
    "ieee-conference": TargetConfig(
        target_id="ieee-conference",
        class_name="IEEEtran",
        class_options="conference",
    ),
    "ieee-icra": TargetConfig(
        target_id="ieee-icra",
        class_name="ieeeconf",
        class_options="letterpaper, 10 pt, conference",
        abstract_before_maketitle=False,
    ),
    "iclr": TargetConfig(
        target_id="iclr",
        class_name="article",
        class_options="",
        abstract_before_maketitle=False,
    ),
    "icml": TargetConfig(
        target_id="icml",
        class_name="article",
        class_options="",
        abstract_before_maketitle=False,
    ),
}

MODE_CONFIGS = {
    "review-anonymous": ModeConfig(
        mode_id="review-anonymous",
        anonymize=True,
        strip_acknowledgments=True,
    ),
    "camera-ready": ModeConfig(
        mode_id="camera-ready",
        anonymize=False,
        strip_acknowledgments=False,
    ),
    "preserve-source": ModeConfig(
        mode_id="preserve-source",
        anonymize=False,
        strip_acknowledgments=False,
    ),
}

SUMMARY_SECTION_TITLES = {
    "summary",
    "overview",
    "executive summary",
}


def sample_report_payload() -> dict[str, list[str]]:
    return {
        "Source paper": [
            "Repo: /path/to/source-paper",
            "Title: Example Paper",
        ],
        "Detected main file / engine / bib pipeline": [
            "Main file: main.tex",
            "Engine: pdflatex",
            "Bibliography: biblatex-biber",
        ],
        "Conversion targets": [
            "acm-kdd",
            "ieee-icra",
        ],
        "Compile status": [
            "acm-kdd: pending",
            "ieee-icra: pending",
        ],
        "Preserved structures": [
            "title",
            "authors",
            "abstract",
            "sections",
            "figures",
            "appendix",
        ],
        "Template-specific adjustments": [
            "author block reshaping",
            "wrapper preamble generation",
        ],
        "Manual follow-up items": [
            "fill venue-specific metadata if needed",
        ],
        "Warnings / unresolved issues": [
            "none",
        ],
    }


def render_report_markdown(payload: dict[str, list[str]]) -> str:
    blocks: list[str] = []
    for section_name in REPORT_SECTION_ORDER:
        blocks.append(f"## {section_name}")
        for item in payload.get(section_name, []):
            blocks.append(f"- {item}")
        blocks.append("")
    return "\n".join(blocks).strip() + "\n"


def write_report_markdown(path: Path, payload: dict[str, list[str]]) -> None:
    path.write_text(render_report_markdown(payload), encoding="utf-8")


def write_report_json(path: Path, payload: dict[str, list[str]]) -> None:
    ordered_payload = {section: payload.get(section, []) for section in REPORT_SECTION_ORDER}
    path.write_text(json.dumps(ordered_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _collect_artifact_entries(root: Path, suffixes: tuple[str, ...]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in suffixes:
            continue
        stat = path.stat()
        entries.append(
            {
                "path": str(path),
                "size_bytes": stat.st_size,
                "modified_epoch": stat.st_mtime,
            }
        )
    entries.sort(key=lambda item: (item["modified_epoch"], item["size_bytes"]), reverse=True)
    return entries


def _render_pdf_pages(pdf_path: Path, output_dir: Path, max_pages: int, dpi: int) -> list[str]:
    if shutil.which("pdftoppm") is None:
        raise RuntimeError("pdftoppm is required to render PDF pages.")
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = output_dir / "page"
    command = [
        "pdftoppm",
        "-png",
        "-r",
        str(dpi),
        "-f",
        "1",
        "-l",
        str(max_pages),
        str(pdf_path),
        str(prefix),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)
    return [str(path) for path in sorted(output_dir.glob("page-*.png"))]


def discover_compile_artifacts(
    root: Path,
    limit: int = 10,
    render_pages: int = 0,
    render_dpi: int = 144,
    render_dir: Path | None = None,
) -> dict[str, Any]:
    root = root.resolve()
    manifest: dict[str, Any] = {
        "root": str(root),
        "pdf_candidates": _collect_artifact_entries(root, (".pdf",))[:limit],
        "log_candidates": _collect_artifact_entries(root, (".log", ".blg"))[:limit],
        "tex_candidates": _collect_artifact_entries(root, (".tex",))[:limit],
    }
    if render_pages > 0 and manifest["pdf_candidates"]:
        pdf_path = Path(manifest["pdf_candidates"][0]["path"])
        output_dir = render_dir.resolve() if render_dir is not None else (root / ".compile_artifacts" / "pages")
        manifest["rendered_pages"] = _render_pdf_pages(pdf_path, output_dir, render_pages, render_dpi)
        manifest["rendered_from_pdf"] = str(pdf_path)
    return manifest


def _write_json_file(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def parse_template_root_overrides(entries: list[str] | None) -> dict[str, Path]:
    """Parse TARGET=PATH entries for explicit venue template assets."""
    mapping: dict[str, Path] = {}
    for entry in entries or []:
        if "=" not in entry:
            raise ValueError(f"Template root override must use TARGET=PATH: {entry}")
        target_id, raw_path = entry.split("=", 1)
        target_id = target_id.strip()
        if target_id not in TARGET_CONFIGS:
            raise ValueError(f"Unsupported template root target: {target_id}")
        template_root = Path(raw_path).expanduser().resolve()
        if not template_root.exists():
            raise FileNotFoundError(f"Template root does not exist for {target_id}: {template_root}")
        if not template_root.is_dir():
            raise NotADirectoryError(f"Template root is not a directory for {target_id}: {template_root}")
        mapping[target_id] = template_root
    return mapping


def resolve_template_roots(overrides: dict[str, Path] | None = None) -> dict[str, Path]:
    """Resolve explicit template roots from caller overrides and environment variables."""
    resolved: dict[str, Path] = {}
    env_prefix = "VENUE_CONVERSION_TEMPLATE_ROOT_"
    for target_id in TARGET_CONFIGS:
        env_key = env_prefix + target_id.upper().replace("-", "_")
        raw_value = os.environ.get(env_key)
        if raw_value:
            template_root = Path(raw_value).expanduser().resolve()
            if not template_root.exists():
                raise FileNotFoundError(f"Template root does not exist for {target_id}: {template_root}")
            if not template_root.is_dir():
                raise NotADirectoryError(f"Template root is not a directory for {target_id}: {template_root}")
            resolved[target_id] = template_root
    if overrides:
        resolved.update({target_id: path.expanduser().resolve() for target_id, path in overrides.items()})
    return resolved


def _extract_braced_argument(text: str, command: str) -> str:
    start = text.find(f"\\{command}")
    if start == -1:
        return ""
    brace_start = text.find("{", start)
    if brace_start == -1:
        return ""

    depth = 0
    chars: list[str] = []
    for index in range(brace_start, len(text)):
        current = text[index]
        if current == "{":
            depth += 1
            if depth > 1:
                chars.append(current)
        elif current == "}":
            depth -= 1
            if depth == 0:
                return "".join(chars).strip()
            chars.append(current)
        else:
            if depth >= 1:
                chars.append(current)
    return ""


def _clean_tex_inline(text: str) -> str:
    cleaned = text
    cleaned = re.sub(r"\\(Large|large|normalsize|small|footnotesize)\b", "", cleaned)
    cleaned = re.sub(r"\\textsuperscript\{[^{}]*\}", "", cleaned)
    cleaned = re.sub(r"\\textdaggerdbl\b", "", cleaned)
    cleaned = cleaned.replace("\\quad", " ")
    cleaned = cleaned.replace("\\qquad", " ")
    cleaned = re.sub(r"\\\\\[[^\]]*\]", " ", cleaned)
    cleaned = cleaned.replace("\\\\", " ")
    cleaned = cleaned.replace("~", " ")
    cleaned = cleaned.replace("\\&", "&")
    cleaned = cleaned.replace("{", "")
    cleaned = cleaned.replace("}", "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _clean_tex_signal_text(text: str) -> str:
    cleaned = text
    while True:
        updated = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?\{([^{}]*)\}", r" \1 ", cleaned)
        if updated == cleaned:
            break
        cleaned = updated
    cleaned = re.sub(r"\\[a-zA-Z]+\*?", " ", cleaned)
    cleaned = cleaned.replace("~", " ")
    cleaned = cleaned.replace("{", " ")
    cleaned = cleaned.replace("}", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned.lower()


def _normalize_tex_spacing(text: str, linebreak_placeholder: str = " ") -> str:
    normalized = text
    normalized = re.sub(r"\\(Large|large|normalsize|small|footnotesize)\b", " ", normalized)
    normalized = re.sub(r"\\\\\[[^\]]*\]", linebreak_placeholder, normalized)
    normalized = normalized.replace("\\\\", linebreak_placeholder)
    normalized = normalized.replace("~", " ")
    return re.sub(r"\s+", " ", normalized).strip()


def _latex_escape_minimal(text: str) -> str:
    return re.sub(r"(?<!\\)&", r"\\&", text)


def _sanitize_title(title: str) -> str:
    return _clean_tex_inline(title)


def _sanitize_author_block(author_block: str, target_id: str) -> str:
    lines: list[str] = []
    for raw_line in author_block.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        if "Equal contribution" in stripped or "Equal supervision" in stripped:
            continue
        if re.match(r"\\small\s+\\textsuperscript\{", stripped):
            break
        if re.match(r"\\small\\?\s*~?\\\\", stripped):
            continue
        if stripped.startswith("\\small") and "\\textsuperscript{1}" in stripped:
            break
        if stripped.startswith("\\small") and "Imperial College London" in stripped:
            break
        if stripped.startswith("\\small") and stripped.count("\\textsuperscript{") > 0 and "Equal" not in stripped:
            break
        if stripped.startswith("\\small") and stripped.count("\\textsuperscript{") == 0 and ("MATS" in stripped or "Institute" in stripped):
            break
        lines.append(stripped)

    candidate_text = " ".join(lines)
    candidate_text = _clean_tex_inline(candidate_text)
    if target_id in ACM_TARGETS and "," not in candidate_text and " and " not in candidate_text:
        candidate_text = candidate_text.replace("  ", " ")
    return candidate_text


def _normalize_section_title(title: str) -> str:
    normalized = _clean_tex_inline(title).lower()
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def _extract_first_section_title(body_text: str) -> str:
    match = re.search(r"^\s*\\section\*?\{([^}]+)\}", body_text, re.M)
    if match is None:
        return ""
    return _clean_tex_inline(match.group(1))


def _detect_abstract_status(body_text: str) -> tuple[str, str]:
    if re.search(r"\\begin\{abstract\}", body_text):
        return "explicit", "Abstract"

    first_section_title = _extract_first_section_title(body_text)
    if _normalize_section_title(first_section_title) in SUMMARY_SECTION_TITLES:
        return "summary-section", first_section_title

    return "missing", ""


def _class_options_for_mode(config: TargetConfig, mode: ModeConfig) -> str:
    if config.target_id not in ACM_TARGETS:
        return config.class_options
    options = [part.strip() for part in config.class_options.split(",") if part.strip()]
    if mode.mode_id == "camera-ready":
        options = [option for option in options if option not in {"review", "anonymous"}]
        return ",".join(options)
    if not mode.anonymize:
        return ",".join(options)
    if "anonymous" not in options:
        review_index = options.index("review") if "review" in options else len(options)
        options.insert(review_index, "anonymous")
    return ",".join(options)


def _documentclass_line(config: TargetConfig, mode: ModeConfig) -> str:
    class_options = _class_options_for_mode(config, mode).strip()
    if not class_options:
        return f"\\documentclass{{{config.class_name}}}"
    return f"\\documentclass[{class_options}]{{{config.class_name}}}"


def _neurips_package_options(mode: ModeConfig) -> str:
    options = ["main"]
    if not mode.anonymize:
        options.insert(0, "final")
    return ",".join(options)


def _ensure_target_mode_supported(target_id: str, mode: str) -> None:
    if target_id in REVIEW_ANONYMOUS_ONLY_TARGETS and mode != "review-anonymous":
        raise ValueError(f"Target {target_id} currently supports review-anonymous only.")


def _short_running_title(title: str) -> str:
    candidate = _clean_tex_inline(title).strip()
    if ":" in candidate:
        prefix, suffix = candidate.split(":", 1)
        if len(prefix.strip()) >= 8:
            candidate = f"{prefix.strip()}: {suffix.strip()}"
    if len(candidate) <= 70:
        return candidate
    truncated = candidate[:67].rsplit(" ", 1)[0].strip()
    return (truncated or candidate[:67]).rstrip(",;:") + "..."


def _parse_author_entries(author_block: str) -> tuple[list[dict[str, Any]], dict[str, str]]:
    lines = [line.strip() for line in author_block.splitlines() if line.strip()]
    name_lines: list[str] = []
    affiliation_lines: list[str] = []
    note_lines: list[str] = []
    for line in lines:
        if "Equal contribution" in line or "Equal supervision" in line:
            note_lines.append(line)
        elif line.startswith("\\small") and "\\textsuperscript{" in line:
            affiliation_lines.append(line)
        else:
            name_lines.append(line)

    affiliation_map: dict[str, str] = {}
    joined_affiliations = _normalize_tex_spacing(" ".join(affiliation_lines), linebreak_placeholder=" || ")
    for chunk in re.split(r"\\qquad|\|\|", joined_affiliations):
        chunk = chunk.strip()
        if not chunk:
            continue
        match = re.search(r"\\textsuperscript\{(\d+)\}(.*)", chunk)
        if not match:
            continue
        affiliation_map[match.group(1)] = _clean_tex_inline(match.group(2))

    note_map: dict[str, str] = {}
    joined_notes = _normalize_tex_spacing(" ".join(note_lines), linebreak_placeholder=" || ")
    for chunk in re.split(r"\\qquad|\|\|", joined_notes):
        chunk = chunk.strip()
        if not chunk:
            continue
        match = re.search(r"\\textsuperscript\{([^}]*)\}\s*(.*)", chunk)
        if not match:
            continue
        markers = match.group(1)
        note_text = _clean_tex_inline(match.group(2))
        if "*" in markers:
            note_map["*"] = note_text
        if "textdaggerdbl" in markers:
            note_map["daggerdbl"] = note_text

    joined_names = _normalize_tex_spacing(" ".join(name_lines), linebreak_placeholder=" || ")
    authors: list[dict[str, Any]] = []
    for chunk in re.split(r"\\quad|\|\|", joined_names):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "\\textsuperscript{" not in chunk:
            continue
        match = re.search(r"(.*?)\\textsuperscript\{([^}]*)\}", chunk)
        if not match:
            continue
        name = _clean_tex_inline(match.group(1))
        markers = match.group(2).replace("\\,", "").replace(" ", "")
        affiliation_ids = re.findall(r"\d+", markers)
        note_symbols: list[str] = []
        notes: list[str] = []
        if "*" in markers and "*" in note_map:
            note_symbols.append("*")
            notes.append(note_map["*"])
        if "textdaggerdbl" in markers and "daggerdbl" in note_map:
            note_symbols.append("daggerdbl")
            notes.append(note_map["daggerdbl"])
        affiliations = [affiliation_map[item] for item in affiliation_ids if item in affiliation_map]
        superscript_parts = ["*" if symbol == "*" else "\\textdaggerdbl" for symbol in note_symbols]
        superscript_parts.extend(affiliation_ids)
        authors.append(
            {
                "name": name,
                "affiliation_ids": affiliation_ids,
                "affiliations": affiliations,
                "note_symbols": note_symbols,
                "notes": notes,
                "superscript_text": ",".join(superscript_parts),
            }
        )
    return authors, note_map


def _extract_document_body(text: str) -> str:
    match = re.search(r"\\begin\{document\}(.*)\\end\{document\}", text, re.S)
    if not match:
        return ""
    body = match.group(1).strip()
    body = re.sub(r"^\s*\\maketitle\s*", "", body, count=1)
    return body.strip() + "\n"


def _normalize_bib_token(token: str) -> str:
    value = str(token or "").strip().strip("{}").strip().strip('"').strip("'")
    if not value:
        return ""
    value = value.replace("\\", "/")
    if value.lower().startswith("file:"):
        value = value[5:].lstrip("/")
    if value.lower().endswith(".bib"):
        value = value[:-4]
    return value.strip()


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        key = str(item).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


def _extract_bibliography_sources(text: str) -> list[str]:
    values: list[str] = []
    for match in re.finditer(r"\\bibliography\{([^}]+)\}", text):
        raw = str(match.group(1) or "")
        for token in raw.split(","):
            normalized = _normalize_bib_token(token)
            if normalized:
                values.append(normalized)
    return _dedupe_preserve_order(values)


def _extract_addbibresource_sources(text: str) -> list[str]:
    values: list[str] = []
    for match in re.finditer(r"\\addbibresource(?:\[[^\]]*\])?\{([^}]+)\}", text):
        normalized = _normalize_bib_token(match.group(1))
        if normalized:
            values.append(normalized)
    return _dedupe_preserve_order(values)


def _discover_repo_bibliography_sources(repo_root: Path) -> list[str]:
    values: list[str] = []
    for bib_file in sorted(repo_root.rglob("*.bib")):
        try:
            rel = str(bib_file.relative_to(repo_root))
        except Exception:
            rel = bib_file.name
        normalized = _normalize_bib_token(rel)
        if normalized:
            values.append(normalized)
    return _dedupe_preserve_order(values)


def _find_settings_file(repo_root: Path) -> Path | None:
    settings_path = repo_root / "settings.tex"
    if settings_path.exists():
        return settings_path
    return None


def detect_main_file(repo_root: Path) -> str:
    candidates: list[tuple[int, Path]] = []
    for tex_file in repo_root.rglob("*.tex"):
        try:
            text = tex_file.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if "\\documentclass" not in text:
            continue

        score = 0
        name = tex_file.name.lower()
        if name == "main.tex":
            score += 100
        elif name in {"paper.tex", "template.tex", "arxiv.tex"}:
            score += 80
        score += text.count("\\input{")
        score += text.count("\\include{")
        candidates.append((score, tex_file))

    if not candidates:
        raise FileNotFoundError(f"No LaTeX main file with \\documentclass found under {repo_root}")
    return str(max(candidates, key=lambda item: item[0])[1].relative_to(repo_root))


def detect_engine(repo_root: Path, main_file: str) -> str:
    main_text = (repo_root / main_file).read_text(encoding="utf-8", errors="ignore")
    settings_text = ""
    settings_path = _find_settings_file(repo_root)
    if settings_path is not None:
        settings_text = settings_path.read_text(encoding="utf-8", errors="ignore")
    combined = main_text + "\n" + settings_text

    if any(token in combined for token in ("fontspec", "\\setmainfont", "xeCJK")):
        return "xelatex"
    if any(token in combined for token in ("luatex", "unicode-math")):
        return "lualatex"
    return "pdflatex"


def detect_bibliography_mode(repo_root: Path, main_file: str) -> str:
    text_parts = [(repo_root / main_file).read_text(encoding="utf-8", errors="ignore")]
    settings_path = _find_settings_file(repo_root)
    if settings_path is not None:
        text_parts.append(settings_path.read_text(encoding="utf-8", errors="ignore"))
    combined = "\n".join(text_parts)

    if any(token in combined for token in ("\\usepackage{biblatex}", "\\addbibresource", "\\printbibliography")):
        return "biblatex-biber"
    if "\\bibliography{" in combined:
        return "bibtex"
    if "\\begin{thebibliography}" in combined:
        return "inline"
    return "unknown"


def _detect_keywords_present(text: str) -> bool:
    return bool(re.search(r"\\keywords\{", text) or re.search(r"\\begin\{IEEEkeywords\}", text))


def _detect_ccs_present(text: str) -> bool:
    return bool(re.search(r"\\ccsdesc(?:\[[^\]]*\])?\{", text))


def analyze_source_repo(repo_root: Path) -> SourceAnalysis:
    repo_root = repo_root.resolve()
    main_file = detect_main_file(repo_root)
    main_text = (repo_root / main_file).read_text(encoding="utf-8", errors="ignore")
    settings_path = _find_settings_file(repo_root)
    settings_text = ""
    if settings_path is not None:
        settings_text = settings_path.read_text(encoding="utf-8", errors="ignore")

    template_class = _extract_braced_argument(main_text, "documentclass")
    title = _sanitize_title(_extract_braced_argument(main_text, "title"))
    raw_author_block = _extract_braced_argument(main_text, "author")
    author = _sanitize_author_block(raw_author_block, target_id="acm-kdd")
    date = _extract_braced_argument(main_text, "date")
    body_text = _extract_document_body(main_text)
    abstract_status, abstract_section_title = _detect_abstract_status(body_text)
    combined_text = "\n".join([main_text, settings_text, body_text])
    bibliography_sources = _extract_bibliography_sources(combined_text)
    if not bibliography_sources:
        bibliography_sources = _extract_addbibresource_sources(combined_text)
    if not bibliography_sources:
        bibliography_sources = _discover_repo_bibliography_sources(repo_root)
    bibliography_style = _extract_braced_argument(combined_text, "bibliographystyle")

    return SourceAnalysis(
        repo_root=repo_root,
        main_file=main_file,
        engine=detect_engine(repo_root, main_file),
        bibliography_mode=detect_bibliography_mode(repo_root, main_file),
        bibliography_sources=bibliography_sources,
        bibliography_style=bibliography_style,
        title=title,
        author=author,
        raw_author_block=raw_author_block,
        date=date,
        template_class=template_class,
        body_text=body_text,
        settings_text=settings_text,
        section_inputs=re.findall(r"\\(?:input|include)\{([^}]+)\}", body_text),
        abstract_status=abstract_status,
        abstract_section_title=abstract_section_title,
        appendix_present="\\appendix" in body_text,
        figure_count=body_text.count("\\begin{figure"),
        table_count=body_text.count("\\begin{table"),
        equation_count=body_text.count("\\begin{equation"),
        citation_count=len(re.findall(r"\\(?:cite|citep|citet|parencite|textcite)\b", body_text)),
        keywords_present=_detect_keywords_present(combined_text),
        ccs_present=_detect_ccs_present(combined_text),
    )


def _filter_settings_text(settings_text: str, target_id: str) -> str:
    active_patterns = SETTINGS_FILTER_PATTERNS + TARGET_EXTRA_FILTER_PATTERNS.get(target_id, ())
    kept_lines: list[str] = []
    skip_lines = 0
    skip_multiline_package: str | None = None
    skip_cite_command_block = False
    skip_paragraph_settings_block = False
    skip_section_spacing_block = False
    for line in settings_text.splitlines():
        if skip_paragraph_settings_block:
            if line.strip() == "%%% Section spacing %%%":
                skip_paragraph_settings_block = False
                kept_lines.append(line)
            continue
        if skip_section_spacing_block:
            if line.strip() == "\\makeatother":
                skip_section_spacing_block = False
            continue
        if skip_cite_command_block:
            if not line.strip():
                skip_cite_command_block = False
                continue
            stripped = line.lstrip()
            if stripped.startswith("\\usepackage") or stripped.startswith("%%% "):
                skip_cite_command_block = False
            else:
                continue
        if skip_multiline_package is not None:
            if f"]{{{skip_multiline_package}}}" in line or f"}}{{{skip_multiline_package}}}" in line:
                skip_multiline_package = None
            continue
        if skip_lines > 0:
            skip_lines -= 1
            continue
        if (target_id in ACM_TARGETS or target_id in ARTICLE_STYLE_TARGETS) and line.strip() == "\\usepackage[":
            skip_multiline_package = "hyperref"
            continue
        if (target_id in ACM_TARGETS or target_id == "ieee-icra") and line.lstrip().startswith("\\DeclareCiteCommand"):
            skip_cite_command_block = True
            continue
        if target_id in TWO_COLUMN_TARGETS and (
            "\\let\\origsection\\section" in line or "\\let\\origsubsection\\subsection" in line
        ):
            skip_section_spacing_block = True
            continue
        if (target_id in ACM_TARGETS or target_id in ARTICLE_STYLE_TARGETS) and line.strip() == "%%% Paragraph settings %%%":
            skip_paragraph_settings_block = True
            continue
        if any(re.search(pattern, line) for pattern in active_patterns):
            continue
        kept_lines.append(line)
    filtered = "\n".join(kept_lines).strip() + "\n" if kept_lines else ""
    if target_id in {"acm-sigconf", "acm-kdd", "ieee-icra", "aaai", "acl-arr", "neurips", "iclr", "icml"}:
        filtered = re.sub(
            r"%%% Cite commands \(hyperlinked\) %%%.*?(?=%%% Lists %%%)",
            "%%% Cite commands (hyperlinked) %%%\n\n",
            filtered,
            flags=re.S,
        )
    return filtered


def _has_full_width_marker(block: str) -> bool:
    return any(marker in block for marker in FULL_WIDTH_LATEX_MARKERS)


def _count_non_overlapping_hits(text: str, patterns: tuple[str, ...]) -> int:
    return sum(len(re.findall(pattern, text, flags=re.I)) for pattern in patterns)


def _should_promote_presentation_figure(block: str) -> bool:
    if not _has_full_width_marker(block):
        return False

    caption_text = _clean_tex_signal_text(_extract_braced_argument(block, "caption"))
    label_text = _clean_tex_signal_text(_extract_braced_argument(block, "label"))
    signal_text = " ".join(part for part in (caption_text, label_text) if part).strip()

    panel_hits = _count_non_overlapping_hits(
        signal_text,
        (
            r"\bleft\b\s*:",
            r"\bmiddle\b\s*:",
            r"\bright\b\s*:",
            r"\btop\b\s*:",
            r"\bbottom\b\s*:",
            r"\bpanel\b",
        ),
    )
    negative_hits = _count_non_overlapping_hits(
        signal_text,
        (
            r"\bpipeline\b",
            r"\bworkflow\b",
            r"\bschematic\b",
            r"\billustration\b",
            r"\bdiagram\b",
        ),
    )
    structure_hits = 0
    structure_hits += len(re.findall(r"\\begin\{subfigure\}", block))
    structure_hits += len(re.findall(r"\\includegraphics", block))

    score = 0
    if panel_hits >= 3:
        score += 3
    elif panel_hits >= 2:
        score += 2
    if structure_hits >= 2:
        score += 1
    score -= negative_hits * 3

    return score >= 3


def _promote_full_width_float(text: str, env_name: str) -> str:
    pattern = re.compile(
        rf"\\begin\{{{env_name}\}}(?:\[[^\]]*\])?(.*?)\\end\{{{env_name}\}}",
        re.S,
    )

    def _replace(match: re.Match[str]) -> str:
        block = match.group(0)
        if not _has_full_width_marker(block):
            return block
        promoted = re.sub(
            rf"\\begin\{{{env_name}\}}(?:\[[^\]]*\])?",
            rf"\\begin{{{env_name}*}}[t]",
            block,
            count=1,
        )
        promoted = promoted.replace(f"\\end{{{env_name}}}", f"\\end{{{env_name}*}}", 1)
        promoted = promoted.replace("width=\\textwidth", "width=__VENUE_FULL_WIDTH__")
        promoted = promoted.replace("width=\\linewidth", "width=__VENUE_FULL_WIDTH__")
        promoted = promoted.replace("\\resizebox{\\textwidth}{!}", "\\resizebox{__VENUE_FULL_WIDTH__}{!}")
        promoted = promoted.replace("\\resizebox{\\linewidth}{!}", "\\resizebox{__VENUE_FULL_WIDTH__}{!}")
        return promoted

    return pattern.sub(_replace, text)


def _promote_algorithm_float(text: str) -> str:
    pattern = re.compile(r"\\begin\{algorithm\}(?:\[[^\]]*\])?(.*?)\\end\{algorithm\}", re.S)

    def _replace(match: re.Match[str]) -> str:
        body = match.group(1).strip()
        return "\n".join(
            [
                "\\begin{figure*}[t]",
                "\\captionsetup{type=algorithm}",
                "\\footnotesize",
                body,
                "\\end{figure*}",
            ]
        )

    return pattern.sub(_replace, text)


def _prefer_balanced_float_placement(text: str, env_name: str) -> str:
    pattern = re.compile(rf"\\begin\{{{env_name}\}}(?:\[[^\]]*\])?")
    return pattern.sub(rf"\\begin{{{env_name}}}[tbp]", text)


def _demote_star_float(text: str, env_name: str) -> str:
    demoted = re.sub(
        rf"\\begin\{{{env_name}\*\}}(?:\[[^\]]*\])?",
        rf"\\begin{{{env_name}}}[tbp]",
        text,
    )
    return demoted.replace(f"\\end{{{env_name}*}}", f"\\end{{{env_name}}}")


def _demote_star_float_preserving_placement(text: str, env_name: str) -> str:
    def _replace(match: re.Match[str]) -> str:
        placement = match.group(1) or "[tbp]"
        return f"\\begin{{{env_name}}}{placement}"

    demoted = re.sub(
        rf"\\begin\{{{env_name}\*\}}(\[[^\]]*\])?",
        _replace,
        text,
    )
    return demoted.replace(f"\\end{{{env_name}*}}", f"\\end{{{env_name}}}")


def _ensure_hidelinks_in_wrapper(text: str) -> tuple[str, bool]:
    if "\\usepackage{hyperref}" not in text or "\\hypersetup{hidelinks}" in text:
        return text, False
    if "\\providecommand{\\Description}[1]{}" in text:
        updated = text.replace(
            "\\providecommand{\\Description}[1]{}",
            "\\providecommand{\\Description}[1]{}\n\\hypersetup{hidelinks}",
            1,
        )
        return updated, True
    updated = text.replace("\\usepackage{hyperref}", "\\usepackage{hyperref}\n\\hypersetup{hidelinks}", 1)
    return updated, updated != text


def _ensure_onecolumn_after_appendix(text: str) -> tuple[str, bool]:
    appendix_match = re.search(r"\\appendix", text)
    if appendix_match is None:
        return text, False
    tail = text[appendix_match.end() : appendix_match.end() + 80]
    if "\\onecolumn" in tail:
        return text, False
    updated = text.replace("\\appendix", "\\appendix\n\\onecolumn", 1)
    return updated, updated != text


def apply_learned_visual_patches(workspace: Path, target_id: str, diagnostics: list[str]) -> list[str]:
    findings: list[str] = []
    main_path = workspace / "main.tex"
    appendix_path = workspace / "appendix_content.tex"
    diagnostics_text = "\n".join(diagnostics)

    if main_path.exists():
        main_text = main_path.read_text(encoding="utf-8", errors="ignore")
        main_updated = main_text

        if target_id == "icml":
            main_updated, changed = _ensure_hidelinks_in_wrapper(main_updated)
            if changed:
                findings.append(f"{target_id}: hide hyperlink borders learned from visual review")

        if target_id in {"acm-kdd", "icml"} and (
            "Float too large" in diagnostics_text or "Text page" in diagnostics_text
        ):
            main_updated, changed = _ensure_onecolumn_after_appendix(main_updated)
            if changed:
                findings.append(f"{target_id}: switch appendix to one-column supplement layout")

        if main_updated != main_text:
            main_path.write_text(main_updated, encoding="utf-8")

    if appendix_path.exists() and target_id in {"acm-kdd", "icml"} and (
        "Float too large" in diagnostics_text or "Text page" in diagnostics_text
    ):
        appendix_text = appendix_path.read_text(encoding="utf-8", errors="ignore")
        appendix_updated = appendix_text
        had_figure_star = "\\begin{figure*}" in appendix_text
        had_table_star = "\\begin{table*}" in appendix_text
        appendix_updated = _demote_star_float_preserving_placement(appendix_updated, "figure")
        appendix_updated = _demote_star_float_preserving_placement(appendix_updated, "table")
        if appendix_updated != appendix_text:
            appendix_path.write_text(appendix_updated, encoding="utf-8")
            if had_figure_star:
                findings.append(f"{target_id}: demote appendix figure* floats after visual review")
            if had_table_star:
                findings.append(f"{target_id}: demote appendix table* floats after visual review")

    return findings


def _prepare_promoted_summary_floats(text: str, target_id: str) -> str:
    prepared = text.strip()
    if not prepared:
        return ""
    if target_id in SUMMARY_FLOAT_REHOME_TARGETS:
        prepared = _demote_star_float(prepared, "figure")
        prepared = _demote_star_float(prepared, "table")
        prepared = re.sub(
            r"\\begin\{teaserfigure\}(?:\[[^\]]*\])?",
            "\\begin{figure}[tbp]",
            prepared,
        )
        prepared = prepared.replace("\\end{teaserfigure}", "\\end{figure}")
        prepared = re.sub(r"^\s*\\Description\{[^}]*\}\s*$\n?", "", prepared, flags=re.M)
        prepared = _prefer_balanced_float_placement(prepared, "figure")
        prepared = _prefer_balanced_float_placement(prepared, "table")
    return prepared.strip() + "\n"


def _selectively_promote_presentation_figures(text: str) -> str:
    pattern = re.compile(r"\\begin\{figure\}(?:\[[^\]]*\])?.*?\\end\{figure\}", re.S)

    def _replace(match: re.Match[str]) -> str:
        block = match.group(0)
        if not _should_promote_presentation_figure(block):
            return block
        return _promote_full_width_float(block, "figure")

    return pattern.sub(_replace, text)


def _rehome_promoted_summary_floats(body_text: str, promoted_float_text: str, target_id: str) -> str:
    if not promoted_float_text.strip():
        return body_text
    if target_id not in SUMMARY_FLOAT_REHOME_TARGETS:
        return promoted_float_text + "\n" + body_text.lstrip()

    match = re.search(
        r"(^\s*\\section\*?\{[^}]+\}\s*(?:\n\s*\\label\{[^}]+\}\s*)?)",
        body_text,
        re.M,
    )
    if match is None:
        return promoted_float_text + "\n" + body_text.lstrip()

    prefix = body_text[: match.end()].rstrip()
    suffix = body_text[match.end() :].lstrip()
    pieces = [prefix, "", promoted_float_text.strip()]
    if suffix:
        pieces.extend(["", suffix])
    return "\n".join(pieces).strip() + "\n"


def _insert_section_float_barriers(text: str) -> str:
    matches = list(re.finditer(r"(?m)^\\section\*?\{", text))
    if len(matches) <= 1:
        return text

    rebuilt: list[str] = []
    last_index = 0
    for match in matches[1:]:
        rebuilt.append(text[last_index : match.start()].rstrip())
        rebuilt.append("\n\n\\FloatBarrier\n\n")
        last_index = match.start()
    rebuilt.append(text[last_index:])
    return "".join(rebuilt).strip() + "\n"


def _inject_acm_teaser_description(teaser_text: str) -> str:
    if "\\Description{" in teaser_text:
        return teaser_text
    description_line = "\\Description{Teaser figure adapted from the source paper.}"
    if "\\label{" in teaser_text:
        return teaser_text.replace("\\label{", f"{description_line}\n\\label{{", 1)
    return teaser_text.replace("\\end{teaserfigure}", f"{description_line}\n\\end{{teaserfigure}}", 1)


def _convert_figure_star_to_teaser(block: str) -> str:
    teaser = re.sub(
        r"\\begin\{figure\*\}(?:\[[^\]]*\])?",
        lambda _: "\\begin{teaserfigure}",
        block,
        count=1,
    )
    teaser = teaser.replace("\\end{figure*}", "\\end{teaserfigure}", 1)
    teaser = _inject_acm_teaser_description(teaser)
    teaser = re.sub(r"\n\s*\n+", "\n", teaser).strip()
    return teaser + "\n"


def _extract_acm_teaser_from_workspace(workspace: Path, section_inputs: list[str]) -> str:
    figure_pattern = re.compile(r"\\begin\{figure\*\}(?:\[[^\]]*\])?(.*?)\\end\{figure\*\}", re.S)
    for section_input in section_inputs:
        relative_path = Path(section_input)
        if relative_path.suffix != ".tex":
            relative_path = relative_path.with_suffix(".tex")
        tex_path = workspace / relative_path
        if not tex_path.exists():
            continue
        original = tex_path.read_text(encoding="utf-8", errors="ignore")
        match = figure_pattern.search(original)
        if match is None:
            continue
        block = match.group(0)
        teaser = _convert_figure_star_to_teaser(block)
        updated = original.replace(block, "", 1)
        updated = re.sub(r"\n{3,}", "\n\n", updated).strip() + "\n"
        tex_path.write_text(updated, encoding="utf-8")
        return teaser
    return ""


def _read_workspace_input_fragment(workspace: Path, fragment_text: str, visited: set[Path] | None = None) -> str:
    visited = set() if visited is None else visited

    def _replace(match: re.Match[str]) -> str:
        relative_path = Path(match.group(1))
        if relative_path.suffix != ".tex":
            relative_path = relative_path.with_suffix(".tex")
        resolved_path = (workspace / relative_path).resolve()
        if resolved_path in visited or not resolved_path.exists():
            return match.group(0)
        visited.add(resolved_path)
        nested_text = resolved_path.read_text(encoding="utf-8", errors="ignore")
        return _read_workspace_input_fragment(workspace, nested_text, visited)

    return re.sub(r"\\(?:input|include)\{([^}]+)\}", _replace, fragment_text)


def _strip_disallowed_abstract_blocks(text: str) -> str:
    stripped = text
    for env_name in ("figure", "figure*", "table", "table*", "algorithm", "teaserfigure"):
        stripped = re.sub(
            rf"\\begin\{{{re.escape(env_name)}\}}(?:\[[^\]]*\])?.*?\\end\{{{re.escape(env_name)}\}}\s*",
            "",
            stripped,
            flags=re.S,
        )
    stripped = re.sub(r"^\s*\\captionof\{[^}]+\}\{.*?\}\s*$", "", stripped, flags=re.M)
    stripped = re.sub(r"^\s*\\label\{[^}]+\}\s*$", "", stripped, flags=re.M)
    stripped = re.sub(r"^\s*\\centering\s*$", "", stripped, flags=re.M)
    stripped = re.sub(r"^\s*\\vspace\{[^}]+\}\s*$", "", stripped, flags=re.M)
    stripped = re.sub(r"\n{3,}", "\n\n", stripped)
    return stripped.strip() + ("\n" if stripped.strip() else "")


def _extract_disallowed_abstract_blocks(text: str) -> tuple[str, str]:
    pattern = re.compile(
        r"\\begin\{(figure\*?|table\*?|algorithm|teaserfigure)\}(?:\[[^\]]*\])?.*?\\end\{\1\}\s*",
        re.S,
    )
    blocks = [match.group(0).strip() for match in pattern.finditer(text)]
    remaining = pattern.sub("", text)
    block_text = "\n\n".join(block for block in blocks if block).strip()
    if block_text:
        block_text += "\n"
    remaining = remaining.strip()
    if remaining:
        remaining += "\n"
    return block_text, remaining


def _extract_explicit_abstract_block(body_text: str) -> tuple[str, str]:
    match = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}\s*", body_text, re.S)
    if match is None:
        return "", body_text
    abstract_text = match.group(1).strip()
    body_without = body_text[: match.start()] + body_text[match.end() :]
    return abstract_text, body_without.strip() + ("\n" if body_without.strip() else "")


def _extract_summary_section_block(body_text: str, section_title: str) -> tuple[str, str]:
    escaped_title = re.escape(section_title)
    match = re.search(
        rf"^\s*\\section\*?\{{{escaped_title}\}}\s*(.*?)(?=^\s*\\section\*?\{{|^\s*\\appendix\b|\Z)",
        body_text,
        re.S | re.M,
    )
    if match is None:
        return "", body_text
    summary_text = match.group(1).strip()
    body_without = body_text[: match.start()] + body_text[match.end() :]
    return summary_text, body_without.strip() + ("\n" if body_without.strip() else "")


def _strip_leading_body_spacing(text: str) -> str:
    stripped = re.sub(r"^(?:\s*\\vspace\{[^}]+\}\s*)+", "", text)
    return stripped.lstrip()


def _sanitize_review_blind_artifact_links(text: str) -> str:
    if not text.strip():
        return text

    trigger_re = re.compile(
        r"(?i)\b("
        r"code|evaluation code|source code|implementation|implementations|"
        r"artifact|artifacts|repository|repo|project page|supplementary material"
        r")\b"
    )

    def _sanitize_block(block: str) -> str:
        if not trigger_re.search(block):
            return block
        sanitized = re.sub(r"\\href\{[^}]+\}\{[^}]*\}", "anonymous URL omitted for review", block)
        sanitized = re.sub(r"\\url\{[^}]+\}", "anonymous URL omitted for review", sanitized)
        sanitized = re.sub(r"https?://[^\s}\\]+", "anonymous URL omitted for review", sanitized)
        return sanitized

    pieces = re.split(r"(\n\s*\n)", text)
    return "".join(_sanitize_block(piece) if not re.fullmatch(r"\n\s*\n", piece) else piece for piece in pieces)


def _strip_acknowledgments_from_body(body_text: str) -> str:
    stripped = re.sub(
        r"^\s*\\begin\{acks\}.*?\\end\{acks\}\s*(?=\\(?:AtNextBibliography|bibliographystyle|bibliography|printbibliography|appendix)\b)",
        "",
        body_text,
        flags=re.S | re.M,
    )
    stripped = re.sub(
        r"^\s*\\(?:sub)*section\*?\{Acknowledg(?:e)?ments?\}\s*.*?(?=^\s*\\(?:AtNextBibliography|bibliographystyle|bibliography|printbibliography|appendix)\b)",
        "",
        stripped,
        flags=re.S | re.M,
    )
    return stripped.strip() + ("\n" if stripped.strip() else "")


def _prepare_abstract_and_body(
    analysis: SourceAnalysis,
    workspace: Path,
    target_id: str,
    mode: ModeConfig,
) -> tuple[str, str]:
    body_text = analysis.body_text
    abstract_fragment = ""
    promoted_float_text = ""

    if analysis.abstract_status == "explicit":
        abstract_fragment, body_text = _extract_explicit_abstract_block(body_text)
    elif analysis.abstract_status == "summary-section":
        abstract_fragment, body_text = _extract_summary_section_block(body_text, analysis.abstract_section_title)

    abstract_text = ""
    if abstract_fragment:
        expanded_fragment = _read_workspace_input_fragment(workspace, abstract_fragment)
        if analysis.abstract_status == "summary-section":
            promoted_float_text, _ = _extract_disallowed_abstract_blocks(expanded_fragment)
        abstract_text = _strip_disallowed_abstract_blocks(expanded_fragment)

    if mode.strip_acknowledgments:
        body_text = _strip_acknowledgments_from_body(body_text)

    body_text = _strip_leading_body_spacing(body_text)

    if promoted_float_text:
        promoted_float_text = _prepare_promoted_summary_floats(promoted_float_text, target_id)
        body_text = _rehome_promoted_summary_floats(body_text, promoted_float_text, target_id)

    transformed_body = _transform_body_for_target(
        body_text,
        target_id=target_id,
        analysis=analysis,
    )
    if mode.anonymize:
        abstract_text = _sanitize_review_blind_artifact_links(abstract_text)
        transformed_body = _sanitize_review_blind_artifact_links(transformed_body)
    return abstract_text, transformed_body


def _copy_template_files(template_root: Path, workspace: Path) -> None:
    if not template_root.exists():
        raise FileNotFoundError(f"Template root does not exist: {template_root}")
    for item in template_root.iterdir():
        if item.is_file():
            shutil.copy2(item, workspace / item.name)
        elif item.is_dir():
            destination = workspace / item.name
            if destination.exists():
                shutil.rmtree(destination)
            shutil.copytree(item, destination, ignore=IGNORED_COPY_PATTERNS)


def _patch_workspace_for_target(workspace: Path, target_id: str) -> None:
    if not _allow_template_style_patching():
        return
    if target_id != "icml":
        return
    style_path = workspace / "icml2026.sty"
    if not style_path.exists():
        return
    style_text = style_path.read_text(encoding="utf-8", errors="ignore")
    patched = style_text.replace("\\RequirePackage{algorithmic}\n", "", 1)
    if patched != style_text:
        style_path.write_text(patched, encoding="utf-8")


def _transform_tex_fragment(text: str, target_id: str) -> str:
    transformed = text
    if target_id in TWO_COLUMN_TARGETS:
        transformed = re.sub(r"^\s*\\vspace\{-[^}]+\}\s*$", "", transformed, flags=re.M)
        if target_id not in PRESENTATION_AWARE_TARGETS:
            transformed = _promote_full_width_float(transformed, "figure")
        else:
            transformed = _selectively_promote_presentation_figures(transformed)
        transformed = _promote_full_width_float(transformed, "table")
        transformed = transformed.replace("\\resizebox{\\textwidth}{!}", "\\resizebox{\\linewidth}{!}")
        transformed = transformed.replace("width=\\textwidth", "width=\\linewidth")
        transformed = transformed.replace("__VENUE_FULL_WIDTH__", "\\textwidth")
        if target_id in PRESENTATION_AWARE_TARGETS:
            transformed = _prefer_balanced_float_placement(transformed, "figure")
            transformed = _prefer_balanced_float_placement(transformed, "table")
        transformed = re.sub(r"\\paragraph\{((?:[^{}]|\{[^{}]*\})+)\.\}", r"\\paragraph{\1}", transformed)
        if target_id in ACM_TARGETS or target_id == "ieee-conference":
            transformed = _promote_algorithm_float(transformed)
    return transformed


def _transform_target_specific_fragment(text: str, tex_path: Path, target_id: str) -> str:
    return text


def _render_acm_authors(parsed_authors: list[dict[str, Any]]) -> list[str]:
    author_bits: list[str] = []
    note_index_by_text: dict[str, int] = {}
    next_note_index = 1
    for entry in parsed_authors:
        author_bits.append(f"\\author{{{_latex_escape_minimal(entry['name'])}}}")
        for note in entry["notes"]:
            note_text = _latex_escape_minimal(note)
            if note_text in note_index_by_text:
                author_bits.append(f"\\authornotemark[{note_index_by_text[note_text]}]")
                continue
            note_index_by_text[note_text] = next_note_index
            next_note_index += 1
            author_bits.append(f"\\authornote{{{note_text}}}")
        if entry["affiliations"]:
            joined_affiliations = "; ".join(_latex_escape_minimal(item) for item in entry["affiliations"])
            author_bits.extend(
                [
                    "\\affiliation{%",
                    f"  \\institution{{{joined_affiliations}}}",
                    "  \\city{}",
                    "  \\country{}",
                    "}",
                ]
            )
    return author_bits


def _render_ieee_authors(parsed_authors: list[dict[str, Any]], note_map: dict[str, str]) -> list[str]:
    author_labels = []
    for entry in parsed_authors:
        superscript = entry["superscript_text"]
        if superscript:
            author_labels.append(
                f"{_latex_escape_minimal(entry['name'])}\\textsuperscript{{{superscript}}}"
            )
        else:
            author_labels.append(_latex_escape_minimal(entry["name"]))

    name_rows: list[str] = []
    if len(author_labels) > 4:
        midpoint = (len(author_labels) + 1) // 2
        name_rows.append(", ".join(author_labels[:midpoint]))
        name_rows.append(", ".join(author_labels[midpoint:]))
    else:
        name_rows.append(", ".join(author_labels))

    affiliation_lines: list[str] = []
    ordered_affiliations: dict[str, str] = {}
    for entry in parsed_authors:
        for affiliation_id, affiliation in zip(entry["affiliation_ids"], entry["affiliations"]):
            ordered_affiliations.setdefault(affiliation_id, affiliation)
    for affiliation_id in sorted(ordered_affiliations, key=int):
        affiliation_lines.append(
            f"\\IEEEauthorblockA{{\\textsuperscript{{{affiliation_id}}}{_latex_escape_minimal(ordered_affiliations[affiliation_id])}}}"
        )

    note_line_parts = []
    if "*" in note_map:
        note_line_parts.append(f"\\textsuperscript{{*}}{_latex_escape_minimal(note_map['*'])}")
    if "daggerdbl" in note_map:
        note_line_parts.append(
            f"\\textsuperscript{{\\textdaggerdbl}}{_latex_escape_minimal(note_map['daggerdbl'])}"
        )
    if note_line_parts:
        joined_note_line = " \\quad ".join(note_line_parts)
        affiliation_lines.append(f"\\IEEEauthorblockA{{{joined_note_line}}}")

    joined_name_rows = " \\\\ ".join(name_rows)
    author_block = [f"\\IEEEauthorblockN{{{joined_name_rows}}}"]
    author_block.extend(affiliation_lines)
    return author_block


def _render_ieeeconf_authors(parsed_authors: list[dict[str, Any]], note_map: dict[str, str]) -> list[str]:
    author_labels = []
    for entry in parsed_authors:
        superscript = entry["superscript_text"]
        if superscript:
            author_labels.append(
                f"{_latex_escape_minimal(entry['name'])}\\textsuperscript{{{superscript}}}"
            )
        else:
            author_labels.append(_latex_escape_minimal(entry["name"]))

    name_rows: list[str] = []
    if len(author_labels) > 4:
        midpoint = (len(author_labels) + 1) // 2
        name_rows.append(", ".join(author_labels[:midpoint]))
        name_rows.append(", ".join(author_labels[midpoint:]))
    else:
        name_rows.append(", ".join(author_labels))

    affiliation_lines: list[str] = []
    ordered_affiliations: dict[str, str] = {}
    for entry in parsed_authors:
        for affiliation_id, affiliation in zip(entry["affiliation_ids"], entry["affiliations"]):
            ordered_affiliations.setdefault(affiliation_id, affiliation)
    for affiliation_id in sorted(ordered_affiliations, key=int):
        affiliation_lines.append(
            f"\\textsuperscript{{{affiliation_id}}}{_latex_escape_minimal(ordered_affiliations[affiliation_id])}"
        )

    note_line_parts = []
    if "*" in note_map:
        note_line_parts.append(f"\\textsuperscript{{*}}{_latex_escape_minimal(note_map['*'])}")
    if "daggerdbl" in note_map:
        note_line_parts.append(
            f"\\textsuperscript{{\\textdaggerdbl}}{_latex_escape_minimal(note_map['daggerdbl'])}"
        )
    if note_line_parts:
        affiliation_lines.append(" \\quad ".join(note_line_parts))

    return [" \\\\ ".join(name_rows + affiliation_lines)]


def _render_icml_authors(parsed_authors: list[dict[str, Any]], fallback_author: str) -> list[str]:
    author_lines: list[str] = ["\\begin{icmlauthorlist}"]
    affiliation_lines: list[str] = []
    token_by_affiliation: dict[str, str] = {}

    def _token_for_affiliation(affiliation: str) -> str:
        cleaned = _latex_escape_minimal(str(affiliation or "").strip())
        if not cleaned:
            cleaned = "Affiliation unavailable"
        token = token_by_affiliation.get(cleaned)
        if token is not None:
            return token
        token = f"inst{len(token_by_affiliation) + 1}"
        token_by_affiliation[cleaned] = token
        affiliation_lines.append(f"\\icmlaffiliation{{{token}}}{{{cleaned}}}")
        return token

    rendered_count = 0
    for entry in parsed_authors:
        name = _latex_escape_minimal(str(entry.get("name", "") or "").strip())
        if not name:
            continue
        affiliations = [str(item).strip() for item in (entry.get("affiliations") or []) if str(item).strip()]
        if not affiliations:
            affiliations = ["Affiliation unavailable"]
        tokens = [_token_for_affiliation(affiliation) for affiliation in affiliations]
        author_lines.append(f"\\icmlauthor{{{name}}}{{{','.join(tokens)}}}")
        rendered_count += 1

    if rendered_count == 0:
        fallback_name = _latex_escape_minimal(fallback_author or "Author")
        author_lines.append(f"\\icmlauthor{{{fallback_name}}}{{inst1}}")
        affiliation_lines.append("\\icmlaffiliation{inst1}{Affiliation unavailable}")

    author_lines.append("\\end{icmlauthorlist}")
    return author_lines + [""] + affiliation_lines


def _bibliographystyle_for_target(target_id: str) -> str:
    if target_id in AAAI_TARGETS:
        return "aaai2026"
    if target_id in ACL_TARGETS:
        return "acl_natbib"
    if target_id in NEURIPS_TARGETS:
        return "plainnat"
    if target_id in ICLR_TARGETS:
        return "iclr2026_conference"
    if target_id in ICML_TARGETS:
        return "icml2026"
    if target_id in IEEE_TARGETS:
        return "IEEEtran"
    if target_id in ACM_TARGETS:
        return "ACM-Reference-Format"
    return ""


def _resolve_bibliography_sources(analysis: SourceAnalysis) -> list[str]:
    # Prefer source-declared bibliography entries; fallback to discovered .bib
    # files and keep a final conservative default to avoid empty bibliography.
    if analysis.bibliography_sources:
        return _dedupe_preserve_order(analysis.bibliography_sources)
    discovered = _discover_repo_bibliography_sources(analysis.repo_root)
    if discovered:
        return discovered
    return ["references"]


def _bibliography_replacement_block(target_id: str, bibliography_sources: list[str]) -> str:
    style = _bibliographystyle_for_target(target_id)
    bib_arg = ",".join(_dedupe_preserve_order(bibliography_sources)) or "references"
    lines: list[str] = []
    if style:
        lines.append(f"\\bibliographystyle{{{style}}}")
    lines.append(f"\\bibliography{{{bib_arg}}}")
    return "\n".join(lines)


def _transform_body_for_target(
    body_text: str,
    target_id: str,
    analysis: SourceAnalysis | None = None,
) -> str:
    transformed = _transform_tex_fragment(body_text, target_id=target_id)
    if target_id in PRESENTATION_AWARE_TARGETS:
        transformed = _insert_section_float_barriers(transformed)

    transformed = re.sub(r"\\AtNextBibliography\{[^}]*\}\s*", "", transformed)
    bibliography_sources = _resolve_bibliography_sources(analysis) if analysis is not None else ["references"]
    bib_block = _bibliography_replacement_block(
        target_id=target_id,
        bibliography_sources=bibliography_sources,
    )
    transformed = re.sub(
        r"\\printbibliography(?:\[[^\]]*\])?",
        lambda _match: bib_block,
        transformed,
    )
    transformed = re.sub(r"\\newpage\s*\n(?=\s*\\appendix\b)", "", transformed)
    return transformed


def _rewrite_workspace_fragments(workspace: Path, target_id: str, mode: ModeConfig) -> None:
    for tex_path in workspace.rglob("*.tex"):
        if tex_path.name in {"main.tex", "settings.tex", "source_body.tex", "source_settings_filtered.tex"}:
            continue
        original = tex_path.read_text(encoding="utf-8", errors="ignore")
        transformed = _transform_tex_fragment(original, target_id=target_id)
        transformed = _transform_target_specific_fragment(transformed, tex_path, target_id)
        if mode.anonymize:
            transformed = _sanitize_review_blind_artifact_links(transformed)
        if transformed != original:
            tex_path.write_text(transformed, encoding="utf-8")


def _render_target_wrapper(
    analysis: SourceAnalysis,
    config: TargetConfig,
    mode: ModeConfig,
    include_abstract: bool,
    include_submission_checklist: bool = False,
) -> str:
    title = analysis.title or "Untitled Conversion"
    author = analysis.author or "Unknown Author"
    date = analysis.date
    parsed_authors, note_map = _parse_author_entries(analysis.raw_author_block)
    escaped_title = _latex_escape_minimal(title)

    if config.target_id == "aaai":
        aaai_option = "[submission]" if mode.anonymize else ""
        preamble_bits = [
            _documentclass_line(config, mode),
            "",
            f"\\usepackage{aaai_option}{{aaai2026}}",
            "\\usepackage{times}",
            "\\usepackage{helvet}",
            "\\usepackage{courier}",
            "\\usepackage{natbib}",
            "\\usepackage{graphicx}",
            "\\usepackage[hyphens]{url}",
            "\\urlstyle{rm}",
            "\\def\\UrlFont{\\rm}",
            "\\frenchspacing",
            "",
            "\\input{source_settings_filtered.tex}",
            "\\definecolor{Gray}{gray}{0.5}",
            "",
            f"\\title{{{escaped_title}}}",
        ]
        if mode.anonymize:
            preamble_bits.append("\\author{}")
        else:
            preamble_bits.append(f"\\author{{{_latex_escape_minimal(author)}}}")
        preamble_bits.extend(
            [
                "\\date{}",
                "",
                "\\begin{document}",
                "\\maketitle",
            ]
        )
        if include_abstract:
            preamble_bits.extend(
                [
                    "\\begin{abstract}",
                    "\\input{source_abstract.tex}",
                    "\\end{abstract}",
                ]
            )
        preamble_bits.extend(
            [
                "\\suppressfloats[t]",
                "\\input{source_body.tex}",
                "\\end{document}",
                "",
            ]
        )
        return "\n".join(preamble_bits)

    if config.target_id == "acl-arr":
        acl_package = "\\usepackage[review]{acl}" if mode.anonymize else "\\usepackage{acl}"
        preamble_bits = [
            _documentclass_line(config, mode),
            "",
            acl_package,
            "\\usepackage{times}",
            "\\usepackage{latexsym}",
            "\\usepackage[T1]{fontenc}",
            "\\usepackage[utf8]{inputenc}",
            "\\usepackage{microtype}",
            "\\usepackage{inconsolata}",
            "",
            "\\input{source_settings_filtered.tex}",
            "\\definecolor{Gray}{gray}{0.5}",
            "",
            f"\\title{{{escaped_title}}}",
        ]
        if mode.anonymize:
            preamble_bits.append("\\author{}")
        else:
            preamble_bits.append(f"\\author{{{_latex_escape_minimal(author)}}}")
        preamble_bits.extend(
            [
                "",
                "\\begin{document}",
                "\\maketitle",
            ]
        )
        if include_abstract:
            preamble_bits.extend(
                [
                    "\\begin{abstract}",
                    "\\input{source_abstract.tex}",
                    "\\end{abstract}",
                ]
            )
        preamble_bits.extend(
            [
                "\\suppressfloats[t]",
                "\\input{source_body.tex}",
                "\\end{document}",
                "",
            ]
        )
        return "\n".join(preamble_bits)

    if config.target_id == "neurips":
        neurips_option = f"[{_neurips_package_options(mode)}]"
        preamble_bits = [
            _documentclass_line(config, mode),
            "",
            f"\\usepackage{neurips_option}{{neurips_2026}}",
            "\\usepackage{microtype}",
            "",
            "\\input{source_settings_filtered.tex}",
            "\\definecolor{Gray}{gray}{0.5}",
            "",
            f"\\title{{{escaped_title}}}",
        ]
        if mode.anonymize:
            preamble_bits.append("\\author{}")
        else:
            preamble_bits.append(f"\\author{{{_latex_escape_minimal(author)}}}")
        preamble_bits.extend(
            [
                "",
                "\\begin{document}",
                "\\maketitle",
            ]
        )
        if include_abstract:
            preamble_bits.extend(
                [
                    "\\begin{abstract}",
                    "\\input{source_abstract.tex}",
                    "\\end{abstract}",
                ]
            )
        preamble_bits.extend(
            [
                "\\suppressfloats[t]",
                "\\input{source_body.tex}",
            ]
        )
        if include_submission_checklist:
            preamble_bits.extend(
                [
                    "\\clearpage",
                    "\\input{checklist}",
                ]
            )
        preamble_bits.extend(
            [
                "\\end{document}",
                "",
            ]
        )
        return "\n".join(preamble_bits)

    if config.target_id == "iclr":
        preamble_bits = [
            _documentclass_line(config, mode),
            "",
            "\\usepackage{iclr2026_conference,times}",
            "\\input{math_commands.tex}",
            "\\usepackage{xcolor}",
            "\\usepackage{hyperref}",
            "\\usepackage{url}",
            "",
            "\\input{source_settings_filtered.tex}",
            "\\definecolor{Gray}{gray}{0.5}",
            "",
        ]
        if "\\Cref" in analysis.body_text or "\\cref" in analysis.body_text or "cleveref" in analysis.settings_text:
            preamble_bits.extend(
                [
                    "\\crefname{paragraph}{paragraph}{paragraphs}",
                    "\\Crefname{paragraph}{Paragraph}{Paragraphs}",
                    "",
                ]
            )
        if mode.mode_id == "camera-ready":
            preamble_bits.extend(
                [
                    "\\iclrfinalcopy",
                    "",
                ]
            )
        preamble_bits.extend(
            [
                f"\\title{{{escaped_title}}}",
                "\\author{}" if mode.anonymize else f"\\author{{{_latex_escape_minimal(author)}}}",
                "\\date{}",
                "",
                "\\begin{document}",
                "\\maketitle",
            ]
        )
        if include_abstract:
            preamble_bits.extend(
                [
                    "\\begin{abstract}",
                    "\\input{source_abstract.tex}",
                    "\\end{abstract}",
                ]
            )
        preamble_bits.append("\\suppressfloats[t]")
        preamble_bits.extend(
            [
                "\\input{source_body.tex}",
                "\\end{document}",
                "",
            ]
        )
        return "\n".join(preamble_bits)

    if config.target_id == "icml":
        icml_package_line = (
            "\\usepackage[accepted]{icml2026}"
            if mode.mode_id == "camera-ready"
            else "\\usepackage{icml2026}"
        )
        preamble_bits = [
            _documentclass_line(config, mode),
            "",
            "\\usepackage{microtype}",
            "\\usepackage{xcolor}",
            "\\usepackage{hyperref}",
            "\\hypersetup{hidelinks}",
            icml_package_line,
            "\\usepackage{placeins}",
            "",
            "\\input{source_settings_filtered.tex}",
            "\\definecolor{Gray}{gray}{0.5}",
            "",
        ]
        if "\\Cref" in analysis.body_text or "\\cref" in analysis.body_text or "cleveref" in analysis.settings_text:
            preamble_bits.extend(
                [
                    "\\crefname{paragraph}{paragraph}{paragraphs}",
                    "\\Crefname{paragraph}{Paragraph}{Paragraphs}",
                    "",
                ]
            )
        preamble_bits.extend(
            [
                f"\\icmltitlerunning{{{_latex_escape_minimal(_short_running_title(title))}}}",
                "",
                "\\begin{document}",
                "",
                "\\twocolumn[",
                f"\\icmltitle{{{escaped_title}}}",
                "",
            ]
        )
        if mode.anonymize:
            preamble_bits.extend(
                [
                    "\\begin{icmlauthorlist}",
                    "\\icmlauthor{Placeholder Author}{anon}",
                    "\\end{icmlauthorlist}",
                ]
            )
        else:
            preamble_bits.extend(_render_icml_authors(parsed_authors, author))
        preamble_bits.extend(
            [
                "",
                "\\icmlkeywords{}",
                "",
                "\\vskip 0.3in",
                "]",
                "",
                "\\makeatletter",
                "\\renewcommand{\\printAffiliationsAndNotice}[1]{%",
                "  \\global\\icml@noticeprintedtrue%",
                "  {\\let\\thefootnote\\relax\\footnotetext{\\Notice@String}}%",
                "}",
                "\\makeatother",
                "\\printAffiliationsAndNotice{}",
            ]
        )
        if include_abstract:
            preamble_bits.extend(
                [
                    "\\begin{abstract}",
                    "\\input{source_abstract.tex}",
                    "\\end{abstract}",
                ]
            )
        if config.target_id in PRESENTATION_AWARE_TARGETS:
            preamble_bits.append("\\suppressfloats[t]")
        preamble_bits.extend(
            [
                "\\input{source_body.tex}",
                "\\end{document}",
                "",
            ]
        )
        return "\n".join(preamble_bits)

    preamble_bits = [
    ]
    if config.target_id in ACM_TARGETS | ICLR_TARGETS | ICML_TARGETS:
        preamble_bits.extend(
            [
                "\\PassOptionsToPackage{dvipsnames,table}{xcolor}",
                "",
            ]
        )
    preamble_bits.extend(
        [
            _documentclass_line(config, mode),
            "",
        ]
    )
    if config.target_id == "ieee-icra":
        preamble_bits.extend(
            [
                "\\providecommand{\\citep}[1]{\\cite{#1}}",
                "\\providecommand{\\citet}[1]{\\cite{#1}}",
                "\\IEEEoverridecommandlockouts",
                "\\overrideIEEEmargins",
                "",
            ]
        )
    if config.target_id in ACM_TARGETS:
        preamble_bits.extend(
            [
                "\\settopmatter{printacmref=false,authorsperrow=3}",
                "\\setcopyright{none}",
                "\\acmConference[KDD]{}{}{}",
                "\\acmBooktitle{}",
                "\\acmDOI{}",
                "\\acmISBN{}",
                "\\authorsaddresses{}",
                "\\renewcommand\\footnotetextcopyrightpermission[1]{}",
                "",
            ]
        )
    preamble_bits.extend(
        [
            "\\input{source_settings_filtered.tex}",
            "",
        ]
    )
    if config.target_id in PRESENTATION_AWARE_TARGETS:
        preamble_bits.extend(
            [
                "\\usepackage{placeins}",
                "",
            ]
        )
    if "\\Cref" in analysis.body_text or "\\cref" in analysis.body_text or "cleveref" in analysis.settings_text:
        preamble_bits.extend(
            [
                "\\crefname{paragraph}{paragraph}{paragraphs}",
                "\\Crefname{paragraph}{Paragraph}{Paragraphs}",
                "",
            ]
    )
    preamble_bits.append(f"\\title{{{escaped_title}}}")
    if config.target_id in ACM_TARGETS:
        preamble_bits.append("\\renewcommand{\\shortauthors}{}")
        preamble_bits.append("\\renewcommand{\\shorttitle}{}")
    if not mode.anonymize and config.target_id in ACM_TARGETS and parsed_authors:
        preamble_bits.extend(_render_acm_authors(parsed_authors))
    elif not mode.anonymize and config.target_id == "ieee-icra" and parsed_authors:
        preamble_bits.append("\\author{")
        preamble_bits.extend(_render_ieeeconf_authors(parsed_authors, note_map))
        preamble_bits.append("}")
    elif not mode.anonymize and config.target_id in IEEE_TARGETS and parsed_authors:
        preamble_bits.append("\\author{")
        preamble_bits.extend(_render_ieee_authors(parsed_authors, note_map))
        preamble_bits.append("}")
    elif not mode.anonymize:
        preamble_bits.append(f"\\author{{{_latex_escape_minimal(author)}}}")
    if date:
        preamble_bits.append(f"\\date{{{_latex_escape_minimal(date)}}}")
    else:
        preamble_bits.append("\\date{}")
    preamble_bits.extend(
        [
            "",
            "\\begin{document}",
        ]
    )
    if config.supports_teaser_frontmatter:
        preamble_bits.append("\\input{source_frontmatter.tex}")
    if include_abstract and config.abstract_before_maketitle:
        preamble_bits.extend(
            [
                "\\begin{abstract}",
                "\\input{source_abstract.tex}",
                "\\end{abstract}",
            ]
        )
    preamble_bits.append("\\maketitle")
    if config.target_id in ACM_TARGETS and mode.anonymize:
        preamble_bits.extend(
            [
                "\\makeatletter",
                "\\fancypagestyle{standardpagestyle}{%",
                "  \\fancyhf{}%",
                "  \\renewcommand{\\headrulewidth}{\\z@}%",
                "  \\renewcommand{\\footrulewidth}{\\z@}%",
                "  \\fancyfoot[C]{\\if@ACM@printfolios\\footnotesize\\thepage\\fi}%",
                "  \\fancyhead[LO]{\\ACM@linecountL}%",
                "  \\fancyhead[LE]{\\ACM@linecountL}%",
                "  \\fancyhead[RO]{\\ACM@linecountR}%",
                "  \\fancyhead[RE]{\\ACM@linecountR}%",
                "}",
                "\\makeatother",
            ]
        )
    if config.target_id == "ieee-icra":
        preamble_bits.append("\\thispagestyle{empty}")
        preamble_bits.append("\\pagestyle{plain}")
    if config.target_id in ACM_TARGETS and mode.anonymize:
        preamble_bits.append("\\pagestyle{standardpagestyle}")
    elif config.target_id in ACM_TARGETS:
        preamble_bits.append("\\pagestyle{plain}")
    if include_abstract and not config.abstract_before_maketitle:
        preamble_bits.extend(
            [
                "\\begin{abstract}",
                "\\input{source_abstract.tex}",
                "\\end{abstract}",
            ]
        )
    if config.target_id in PRESENTATION_AWARE_TARGETS:
        preamble_bits.append("\\suppressfloats[t]")
    preamble_bits.extend(
        [
            "\\input{source_body.tex}",
        ]
    )
    if include_submission_checklist:
        preamble_bits.extend(
            [
                "\\clearpage",
                "\\input{checklist}",
            ]
        )
    preamble_bits.extend(
        [
            "\\end{document}",
            "",
        ]
    )
    return "\n".join(preamble_bits)


def materialize_target_workspace(
    analysis: SourceAnalysis,
    run_root: Path,
    target_id: str,
    mode: str,
    template_roots: dict[str, Path] | None = None,
) -> Path:
    _ensure_target_mode_supported(target_id, mode)
    config = TARGET_CONFIGS[target_id]
    mode_config = MODE_CONFIGS[mode]
    resolved_template_roots = resolve_template_roots(template_roots)
    workspace = run_root / target_id
    if workspace.exists():
        shutil.rmtree(workspace)
    shutil.copytree(analysis.repo_root, workspace, ignore=IGNORED_COPY_PATTERNS)
    template_root = resolved_template_roots.get(target_id) or config.template_root
    if template_root is not None:
        _copy_template_files(template_root, workspace)
    _patch_workspace_for_target(workspace, target_id)
    _rewrite_workspace_fragments(workspace, target_id=target_id, mode=mode_config)

    filtered_settings = _filter_settings_text(analysis.settings_text, target_id=target_id)
    (workspace / "source_settings_filtered.tex").write_text(filtered_settings, encoding="utf-8")
    frontmatter_text = ""
    if config.supports_teaser_frontmatter:
        frontmatter_text = _extract_acm_teaser_from_workspace(workspace, analysis.section_inputs)
    (workspace / "source_frontmatter.tex").write_text(frontmatter_text, encoding="utf-8")
    abstract_text, target_body = _prepare_abstract_and_body(
        analysis,
        workspace,
        target_id=target_id,
        mode=mode_config,
    )
    (workspace / "source_abstract.tex").write_text(abstract_text, encoding="utf-8")
    (workspace / "source_body.tex").write_text(target_body, encoding="utf-8")
    (workspace / "main.tex").write_text(
        _render_target_wrapper(
            analysis,
            config,
            mode=mode_config,
            include_abstract=bool(abstract_text),
            include_submission_checklist=target_id == "neurips" and (workspace / "checklist.tex").exists(),
        ),
        encoding="utf-8",
    )
    return workspace


def compile_target_workspace(workspace: Path, engine: str) -> tuple[bool, Path | None, list[str], list[str]]:
    if engine == "xelatex":
        command = ["latexmk", "-xelatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
    elif engine == "lualatex":
        command = ["latexmk", "-lualatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
    else:
        command = ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]

    pdf_path = workspace / "main.pdf"
    if pdf_path.exists():
        pdf_path.unlink()

    result = subprocess.run(
        command,
        cwd=workspace,
        capture_output=True,
        text=True,
        check=False,
    )
    output_lines = result.stdout.splitlines() + result.stderr.splitlines()
    warnings = [
        line
        for line in output_lines
        if "Warning" in line or "Overfull \\hbox" in line or "Underfull \\hbox" in line
    ][-20:]
    errors = [
        line
        for line in output_lines
        if line.lstrip().startswith("!") or "LaTeX Error" in line or "Fatal error" in line
    ]
    if result.returncode != 0 and not errors:
        errors = [f"latexmk exited with status {result.returncode}"]
    diagnostics = (errors[:6] + warnings[:8])[:10]
    return result.returncode == 0 and pdf_path.exists(), pdf_path if pdf_path.exists() else None, command, diagnostics


def _run_visual_feedback_loop(
    workspace: Path,
    target_id: str,
    engine: str,
    diagnostics: list[str],
    max_iterations: int,
    artifact_limit: int,
    render_pages: int,
    render_dpi: int,
) -> tuple[bool | None, Path | None, list[str], list[str], Path, Path, int, list[str]]:
    artifact_manifest_path = workspace / "compile_artifacts.json"
    visual_feedback_path = workspace / "visual_feedback.json"

    all_findings: list[str] = []
    findings_by_iteration: list[dict[str, Any]] = []
    iterations = 0
    success: bool | None = None
    pdf_path: Path | None = None
    command: list[str] = []
    current_diagnostics = list(diagnostics)

    for iteration_index in range(1, max_iterations + 1):
        render_dir = workspace / ".compile_artifacts" / f"iteration_{iteration_index}"
        manifest = discover_compile_artifacts(
            workspace,
            limit=artifact_limit,
            render_pages=render_pages,
            render_dpi=render_dpi,
            render_dir=render_dir,
        )
        _write_json_file(artifact_manifest_path, manifest)

        findings = apply_learned_visual_patches(workspace, target_id, current_diagnostics)
        findings_by_iteration.append(
            {
                "iteration": iteration_index,
                "diagnostics": current_diagnostics,
                "findings": findings,
                "artifact_manifest_path": str(artifact_manifest_path),
            }
        )
        if not findings:
            break

        all_findings.extend(findings)
        iterations += 1
        success, pdf_path, command, current_diagnostics = compile_target_workspace(workspace, engine)

    _write_json_file(
        visual_feedback_path,
        {
            "target_id": target_id,
            "iterations": iterations,
            "final_diagnostics": current_diagnostics,
            "findings": all_findings,
            "iterations_detail": findings_by_iteration,
            "artifact_manifest_path": str(artifact_manifest_path),
        },
    )

    return success, pdf_path, command, current_diagnostics, artifact_manifest_path, visual_feedback_path, iterations, all_findings


def build_report_payload(
    analysis: SourceAnalysis,
    targets: list[TargetResult],
    mode: str,
) -> dict[str, list[str]]:
    payload: dict[str, list[str]] = {
        "Source paper": [
            f"Repo: {analysis.repo_root}",
            f"Title: {analysis.title or 'Unknown'}",
            f"Source template/class: {analysis.template_class or 'unknown'}",
        ],
        "Detected main file / engine / bib pipeline": [
            f"Main file: {analysis.main_file}",
            f"Engine: {analysis.engine}",
            f"Bibliography: {analysis.bibliography_mode}",
        ],
        "Conversion targets": [f"Mode: {mode}"]
        + [f"{target.target_id} -> {target.workspace}" for target in targets],
        "Compile status": [],
        "Preserved structures": [
            f"title: {'yes' if analysis.title else 'missing'}",
            f"authors: {'yes' if analysis.author else 'missing'}",
            f"abstract: {analysis.abstract_status}",
            f"sections: {len(analysis.section_inputs) or 'inline body content detected'}",
            f"figures: {analysis.figure_count}",
            f"tables: {analysis.table_count}",
            f"equations: {analysis.equation_count}",
            f"citations: {analysis.citation_count}",
            f"keywords: {'yes' if analysis.keywords_present else 'missing'}",
            f"CCS: {'yes' if analysis.ccs_present else 'missing'}",
            f"appendix: {'yes' if analysis.appendix_present else 'no'}",
        ],
        "Template-specific adjustments": [
            "generated target-specific wrapper main.tex",
            "copied source repo into isolated target workspace",
            "generated source_body.tex from the detected source document body",
            "generated source_abstract.tex from explicit abstract or lifted summary section when available",
            "generated source_settings_filtered.tex for target-local preamble reuse",
        ],
        "Manual follow-up items": [
            "verify author metadata and venue-specific front matter",
            "review package interactions in the generated wrapper",
            "polish float placement and page-limit-sensitive layout details",
        ],
        "Warnings / unresolved issues": [],
    }

    for target in targets:
        config = TARGET_CONFIGS[target.target_id]
        if target.success is None:
            payload["Compile status"].append(f"{target.target_id}: not run")
        elif target.success:
            payload["Compile status"].append(f"{target.target_id}: success ({target.pdf_path})")
        else:
            payload["Compile status"].append(f"{target.target_id}: failed")
        if target.artifact_manifest_path is not None:
            payload["Compile status"].append(
                f"{target.target_id}: artifact manifest ({target.artifact_manifest_path})"
            )
        if target.visual_feedback_path is not None:
            payload["Compile status"].append(
                f"{target.target_id}: visual feedback ({target.visual_feedback_path})"
            )
        if target.visual_iterations:
            payload["Template-specific adjustments"].append(
                f"{target.target_id}: visual feedback loop applied {target.visual_iterations} iteration(s)"
            )
        payload["Template-specific adjustments"].extend(
            target.visual_findings
        )

        if config.supports_keywords and not analysis.keywords_present:
            payload["Manual follow-up items"].append(
                f"{target.target_id}: source paper does not provide keywords; add venue-specific keywords manually"
            )
        if config.supports_ccs and not analysis.ccs_present:
            payload["Manual follow-up items"].append(
                f"{target.target_id}: source paper does not provide CCS concepts; add venue-specific CCS terms manually"
            )
        if mode == "review-anonymous":
            payload["Template-specific adjustments"].append(
                f"{target.target_id}: review-anonymous mode removes author metadata and acknowledgments"
            )

        payload["Warnings / unresolved issues"].extend(
            [f"{target.target_id}: {warning}" for warning in target.warnings]
        )

    if not payload["Warnings / unresolved issues"]:
        payload["Warnings / unresolved issues"].append("No unresolved issues recorded during this run.")

    return {section: payload.get(section, []) for section in REPORT_SECTION_ORDER}


def run_conversion(
    repo_root: Path,
    run_root: Path,
    targets: list[str],
    mode: str,
    compile_pdfs: bool = False,
    visual_loop: bool = False,
    visual_max_iterations: int = 1,
    artifact_limit: int = 10,
    render_pages: int = 0,
    render_dpi: int = 144,
    template_roots: dict[str, Path] | None = None,
) -> ConversionRunResult:
    if mode not in MODE_CONFIGS:
        raise ValueError(f"Unsupported conversion mode: {mode}")
    if visual_loop and not compile_pdfs:
        raise ValueError("visual_loop requires compile_pdfs=True")
    for target_id in targets:
        _ensure_target_mode_supported(target_id, mode)

    analysis = analyze_source_repo(repo_root)
    run_root.mkdir(parents=True, exist_ok=True)

    target_results: list[TargetResult] = []
    for target_id in targets:
        workspace = materialize_target_workspace(
            analysis,
            run_root,
            target_id,
            mode=mode,
            template_roots=template_roots,
        )
        success: bool | None = None
        pdf_path: Path | None = None
        command: list[str] = []
        warnings: list[str] = []
        if compile_pdfs:
            success, pdf_path, command, warnings = compile_target_workspace(workspace, analysis.engine)
            if visual_loop:
                (
                    loop_success,
                    loop_pdf_path,
                    loop_command,
                    loop_warnings,
                    artifact_manifest_path,
                    visual_feedback_path,
                    visual_iterations,
                    visual_findings,
                ) = _run_visual_feedback_loop(
                    workspace,
                    target_id,
                    analysis.engine,
                    warnings,
                    max_iterations=visual_max_iterations,
                    artifact_limit=artifact_limit,
                    render_pages=render_pages,
                    render_dpi=render_dpi,
                )
                if visual_iterations > 0:
                    success = loop_success
                    pdf_path = loop_pdf_path
                    command = loop_command
                    warnings = loop_warnings
                else:
                    success = success
                artifact_manifest = artifact_manifest_path
                visual_feedback = visual_feedback_path
            else:
                artifact_manifest = None
                visual_feedback = None
                visual_iterations = 0
                visual_findings = []
        else:
            artifact_manifest = None
            visual_feedback = None
            visual_iterations = 0
            visual_findings = []
        target_results.append(
            TargetResult(
                target_id=target_id,
                workspace=workspace,
                success=success,
                pdf_path=pdf_path,
                command=command,
                warnings=warnings,
                artifact_manifest_path=artifact_manifest,
                visual_feedback_path=visual_feedback,
                visual_iterations=visual_iterations,
                visual_findings=visual_findings,
            )
        )

    payload = build_report_payload(analysis, target_results, mode=mode)
    write_report_markdown(run_root / "report.md", payload)
    write_report_json(run_root / "report.json", payload)
    return ConversionRunResult(run_root=run_root, analysis=analysis, targets=target_results, report_payload=payload)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert a LaTeX paper into venue template workspaces.")
    parser.add_argument("--source", required=True, type=Path, help="Path to the source paper repo.")
    parser.add_argument("--output", required=True, type=Path, help="Run output directory.")
    parser.add_argument("--targets", nargs="+", required=True, choices=sorted(TARGET_CONFIGS), help="Venue targets to materialize.")
    parser.add_argument(
        "--mode",
        required=True,
        choices=sorted(MODE_CONFIGS),
        help="Conversion mode controlling anonymization and front matter policy.",
    )
    parser.add_argument("--compile", dest="compile_pdfs", action="store_true", help="Compile generated target workspaces.")
    parser.add_argument("--no-compile", dest="compile_pdfs", action="store_false", help="Skip compilation and only materialize workspaces.")
    parser.add_argument("--visual-loop", action="store_true", help="Run one or more post-compile visual feedback iterations.")
    parser.add_argument("--visual-max-iterations", type=int, default=1, help="Maximum number of post-compile visual feedback iterations.")
    parser.add_argument("--artifact-limit", type=int, default=10, help="Maximum number of discovered artifact candidates per type.")
    parser.add_argument("--render-pages", type=int, default=0, help="Render the first N pages of the newest compiled PDF during visual-loop artifact discovery.")
    parser.add_argument("--render-dpi", type=int, default=144, help="DPI for rendered page previews.")
    parser.add_argument(
        "--template-root",
        action="append",
        default=[],
        metavar="TARGET=PATH",
        help="Explicit target template asset directory. May be repeated.",
    )
    parser.set_defaults(compile_pdfs=False)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    template_roots = parse_template_root_overrides(args.template_root)
    result = run_conversion(
        repo_root=args.source,
        run_root=args.output,
        targets=args.targets,
        mode=args.mode,
        compile_pdfs=args.compile_pdfs,
        visual_loop=args.visual_loop,
        visual_max_iterations=args.visual_max_iterations,
        artifact_limit=args.artifact_limit,
        render_pages=args.render_pages,
        render_dpi=args.render_dpi,
        template_roots=template_roots,
    )
    print(f"Wrote conversion report to {result.run_root / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
