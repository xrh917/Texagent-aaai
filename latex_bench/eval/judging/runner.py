"""Shared LLM judge runner."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Optional

from .contracts import validate_judge_output, validate_rubric
from ..llm_judge.api_client import APIClient


class SharedJudgeRunner:
    _FORMAT_RETRY_LIMIT = 1
    _ALLOWED_VISUAL_BLOCKERS = {
        "table_text_overlap",
        "content_clipping",
        "severe_overflow",
        "frontmatter_overlap",
        "table_body_overlap",
        "longtable_continuation_broken",
        "illegible_small_text",
        "equation_spacing_compressed",
        "appendix_excessive_whitespace",
    }
    _ALLOWED_SEMANTIC_BLOCKERS = {
        "cross_reference_target_mismatch",
        "unsupported_evidence_pointer",
        "missing_required_artifact_component",
    }
    _PROMPT_SOFT_TARGET_RATIO = 0.92
    _CG_SEMANTIC_COMPLETION_IDS = {
        "completion_artifact_structure_fidelity",
        "completion_reference_evidence_integrity",
        "completion_semantic_accuracy",
        "completion_semantic_coverage",
        "completion_semantic_grounding",
    }
    _CG_RELEVANT_SOURCE_PREFIXES = (
        "relevant_source_before",
        "relevant_source_after",
        "relevant_source_reference",
    )

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        timeout: int = 60,
        backend: str = "api",
        codex_bin: str = "codex",
        codex_workdir: Optional[str] = None,
        codex_model_provider: Optional[str] = None,
        kimi_bin: str = "kimi",
        client: Optional[Any] = None,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.api_base = api_base
        self.timeout = timeout
        self.backend = backend
        self.codex_bin = codex_bin
        self.codex_workdir = codex_workdir
        self.codex_model_provider = codex_model_provider
        self.kimi_bin = kimi_bin
        self.client = client or APIClient(
            model=model,
            api_key=api_key,
            api_base=api_base,
            timeout=timeout,
            backend=backend,
            codex_bin=codex_bin,
            codex_workdir=codex_workdir,
            codex_model_provider=codex_model_provider,
            kimi_bin=kimi_bin,
        )

    @staticmethod
    def _truncate_text(value: Any, limit: int) -> Any:
        if not isinstance(value, str):
            return value
        if len(value) <= limit:
            return value
        return value[:limit] + "... [truncated]"

    @staticmethod
    def _truncate_text_keep_ends(value: Any, limit: int) -> Any:
        if not isinstance(value, str):
            return value
        if len(value) <= limit:
            return value
        if limit <= 120:
            return value[:limit] + "... [truncated]"
        # Preserve both start and end so claim-level checks can see late rows/cells.
        marker = "\n... [truncated middle] ...\n"
        budget = max(0, limit - len(marker))
        head = int(budget * 0.6)
        tail = max(0, budget - head)
        return value[:head] + marker + value[-tail:]

    @classmethod
    def _is_relevant_source_excerpt_id(cls, excerpt_id: str) -> bool:
        return any(excerpt_id.startswith(prefix) for prefix in cls._CG_RELEVANT_SOURCE_PREFIXES)

    def _compact_payload_for_prompt(
        self,
        evidence_bundle: Dict[str, Any],
        rubric: Dict[str, Any],
    ) -> tuple[Dict[str, Any], Dict[str, Any]]:
        compact_rubric = json.loads(json.dumps(rubric, ensure_ascii=False))
        compact_evidence = json.loads(json.dumps(evidence_bundle, ensure_ascii=False))

        task_meta = compact_evidence.get("task_metadata", {})
        enable_all_pages = bool(task_meta.get("llm_judge_use_all_rendered_pages", False))
        completion_item_ids = {
            str(item.get("id", ""))
            for item in list((compact_rubric.get("metric_checklists", {}) or {}).get("completion", []) or [])
            if isinstance(item, dict)
        }
        semantic_mode = bool(self._CG_SEMANTIC_COMPLETION_IDS.intersection(completion_item_ids))
        task_family = str(compact_evidence.get("task_family", ""))
        # Preserve complete normalized outputs for semantic/analysis families where
        # truncation turns missing evidence into unfair completion deductions.
        full_diff_mode = (
            (semantic_mode and task_family == "content_generation")
            or task_family == "project_understanding"
        )
        diff_view_limit = None if full_diff_mode else (8000 if semantic_mode else 3000)

        evidence = compact_evidence.get("evidence")
        if isinstance(evidence, dict):
            evidence.pop("reference_facts", None)
            evidence.pop("task_specific", None)
            artifacts = evidence.get("artifacts")
            if isinstance(artifacts, dict):
                artifacts.pop("reference_output", None)
                for key in ("model_output",):
                    artifact = artifacts.get(key)
                    if isinstance(artifact, dict):
                        if diff_view_limit is not None:
                            artifact["content"] = self._truncate_text(artifact.get("content", ""), diff_view_limit)

            excerpts = evidence.get("selected_excerpts")
            if isinstance(excerpts, list):
                for excerpt in excerpts:
                    if isinstance(excerpt, dict):
                        excerpt_id = str(excerpt.get("id", "") or "")
                        if excerpt_id == "inserted_artifact":
                            excerpt_limit = 12000 if semantic_mode else 3000
                        elif excerpt_id in {"anchor_context_after", "anchor_context_before"}:
                            excerpt_limit = 6000 if semantic_mode else 1200
                        else:
                            excerpt_limit = diff_view_limit if excerpt_id in {"model_output", "focused_diff"} else 900
                        if excerpt_limit is not None:
                            excerpt["text"] = self._truncate_text(excerpt.get("text", ""), excerpt_limit)

            context_blocks = evidence.get("context_blocks")
            if isinstance(context_blocks, list):
                compact_blocks = []
                for block in context_blocks[:2]:
                    if isinstance(block, dict):
                        block = dict(block)
                        block["text"] = self._truncate_text(block.get("text", ""), 700)
                        compact_blocks.append(block)
                evidence["context_blocks"] = compact_blocks

            views = evidence.get("views")
            if isinstance(views, dict):
                focused_diff = views.get("focused_diff")
                if isinstance(focused_diff, dict):
                    if diff_view_limit is not None:
                        focused_diff["content"] = self._truncate_text(focused_diff.get("content", ""), diff_view_limit)
                for key, limit in (
                    ("inserted_artifact", 12000 if semantic_mode else 3000),
                    ("anchor_context_after", 6000 if semantic_mode else 1200),
                    ("anchor_context_before", 6000 if semantic_mode else 1200),
                ):
                    view = views.get(key)
                    if isinstance(view, dict):
                        view["content"] = self._truncate_text(str(view.get("content", "") or ""), limit)
                for key in ("relevant_source_before", "relevant_source_after", "referenced_source_context"):
                    rows = views.get(key)
                    if isinstance(rows, list):
                        compact_rows = []
                        for row in rows[:2]:
                            if not isinstance(row, dict):
                                continue
                            compact_row = dict(row)
                            compact_row["text"] = self._truncate_text(
                                compact_row.get("text", ""),
                                6000 if semantic_mode else 1200,
                            )
                            compact_rows.append(compact_row)
                        views[key] = compact_rows
                rendered_artifacts = views.get("rendered_artifacts")
                if isinstance(rendered_artifacts, dict):
                    attachments = rendered_artifacts.get("attachments")
                    if isinstance(attachments, list):
                        if not enable_all_pages:
                            rendered_artifacts["attachments"] = attachments[:4]

        budget_raw = compact_evidence.get("evidence", {}).get("packaging", {}).get("prompt_budget_chars", 0)
        try:
            prompt_budget_chars = int(budget_raw or 0)
        except Exception:
            prompt_budget_chars = 0
        soft_limit = int(prompt_budget_chars * self._PROMPT_SOFT_TARGET_RATIO)
        if soft_limit > 0:
            if full_diff_mode:
                semantic_diff_limit = None
            elif semantic_mode:
                semantic_diff_limit = min(int(diff_view_limit or 8000), max(3000, soft_limit // 4))
            else:
                semantic_diff_limit = min(int(diff_view_limit or 3000), max(900, soft_limit // 8))
            compact_evidence = self._shrink_evidence_to_budget(
                compact_evidence,
                soft_limit,
                semantic_diff_limit=semantic_diff_limit,
            )

        return compact_evidence, compact_rubric

    def _shrink_evidence_to_budget(
        self,
        compact_evidence: Dict[str, Any],
        soft_limit: int,
        semantic_diff_limit: int | None = None,
    ) -> Dict[str, Any]:
        """Best-effort guardrail to avoid oversized judge prompts.

        Priority:
        1) Drop oversized raw model output first.
        2) Further clip normalized diff views if still over budget.
        """
        evidence = compact_evidence.get("evidence")
        if not isinstance(evidence, dict):
            return compact_evidence

        def _estimate_len(payload: Dict[str, Any]) -> int:
            try:
                return len(json.dumps(payload, ensure_ascii=False))
            except Exception:
                return 0

        current_len = _estimate_len(compact_evidence)
        if current_len <= soft_limit:
            return compact_evidence

        # For full-output judging modes we deliberately preserve full diff/model_output.
        # If prompt is oversized, drop non-essential context first and return.
        if semantic_diff_limit is None:
            views = evidence.get("views")
            if isinstance(views, dict):
                for key in ("relevant_source_before", "relevant_source_after", "referenced_source_context"):
                    rows = views.get(key)
                    if not isinstance(rows, list):
                        continue
                    compact_rows = []
                    for row in rows[:1]:
                        if not isinstance(row, dict):
                            continue
                        compact_row = dict(row)
                        compact_row["text"] = self._truncate_text_keep_ends(compact_row.get("text", ""), 6000)
                        compact_rows.append(compact_row)
                    views[key] = compact_rows
            context_blocks = evidence.get("context_blocks")
            if isinstance(context_blocks, list):
                trimmed_blocks: list[Dict[str, Any]] = []
                for block in context_blocks[:1]:
                    if not isinstance(block, dict):
                        continue
                    compact_block = dict(block)
                    compact_block["text"] = self._truncate_text(compact_block.get("text", ""), 300)
                    trimmed_blocks.append(compact_block)
                evidence["context_blocks"] = trimmed_blocks

            excerpts = evidence.get("selected_excerpts")
            if isinstance(excerpts, list):
                keep_ids = {
                    "instruction",
                    "task_contract_view",
                    "model_output",
                    "focused_diff",
                    "inserted_artifact",
                    "anchor_context_after",
                    "anchor_context_before",
                    "build_summary",
                    "render_artifact_summary",
                    "grounding_verifier_summary",
                }
                compact_excerpts: list[Dict[str, Any]] = []
                for excerpt in excerpts:
                    if not isinstance(excerpt, dict):
                        continue
                    excerpt_id = str(excerpt.get("id", "") or "")
                    if excerpt_id not in keep_ids and not self._is_relevant_source_excerpt_id(excerpt_id):
                        continue
                    compact_excerpt = dict(excerpt)
                    if excerpt_id == "build_summary":
                        compact_excerpt["text"] = self._truncate_text(compact_excerpt.get("text", ""), 400)
                    elif self._is_relevant_source_excerpt_id(excerpt_id):
                        compact_excerpt["text"] = self._truncate_text_keep_ends(compact_excerpt.get("text", ""), 6000)
                    compact_excerpts.append(compact_excerpt)
                evidence["selected_excerpts"] = compact_excerpts
            return compact_evidence

        artifacts = evidence.get("artifacts")
        if isinstance(artifacts, dict):
            raw_artifact = artifacts.get("raw_model_output")
            if isinstance(raw_artifact, dict):
                raw_content = str(raw_artifact.get("content", "") or "")
                if len(raw_content) > 800:
                    raw_artifact["content"] = self._truncate_text(raw_content, 800)
                    raw_artifact["truncated"] = True
                    current_len = _estimate_len(compact_evidence)

        # In CG semantic mode, prefer shrinking non-semantic evidence first,
        # so focused_diff/model_output can keep claim-level rows/cells.
        if current_len > soft_limit and semantic_diff_limit:
            context_blocks = evidence.get("context_blocks")
            if isinstance(context_blocks, list):
                trimmed_blocks: list[Dict[str, Any]] = []
                for block in context_blocks[:1]:
                    if not isinstance(block, dict):
                        continue
                    compact_block = dict(block)
                    compact_block["text"] = self._truncate_text(compact_block.get("text", ""), 300)
                    trimmed_blocks.append(compact_block)
                evidence["context_blocks"] = trimmed_blocks
                current_len = _estimate_len(compact_evidence)

        if current_len > soft_limit and semantic_diff_limit:
            views = evidence.get("views")
            if isinstance(views, dict):
                for key in ("relevant_source_before", "relevant_source_after", "referenced_source_context"):
                    rows = views.get(key)
                    if not isinstance(rows, list):
                        continue
                    compact_rows = []
                    for row in rows[:1]:
                        if not isinstance(row, dict):
                            continue
                        compact_row = dict(row)
                        compact_row["text"] = self._truncate_text_keep_ends(compact_row.get("text", ""), 6000)
                        compact_rows.append(compact_row)
                    views[key] = compact_rows
                current_len = _estimate_len(compact_evidence)

        if current_len > soft_limit and semantic_diff_limit:
            excerpts = evidence.get("selected_excerpts")
            if isinstance(excerpts, list):
                keep_ids = {
                    "instruction",
                    "task_contract_view",
                    "model_output",
                    "focused_diff",
                    "inserted_artifact",
                    "anchor_context_after",
                    "anchor_context_before",
                    "build_summary",
                }
                compact_excerpts: list[Dict[str, Any]] = []
                for excerpt in excerpts:
                    if not isinstance(excerpt, dict):
                        continue
                    excerpt_id = str(excerpt.get("id", "") or "")
                    if excerpt_id not in keep_ids and not self._is_relevant_source_excerpt_id(excerpt_id):
                        continue
                    compact_excerpt = dict(excerpt)
                    limit = 400 if excerpt_id == "build_summary" else 900
                    if excerpt_id == "inserted_artifact":
                        limit = min(int(semantic_diff_limit) * 2, 12000)
                        compact_excerpt["text"] = self._truncate_text_keep_ends(compact_excerpt.get("text", ""), limit)
                    elif excerpt_id in {"anchor_context_after", "anchor_context_before"}:
                        limit = min(int(semantic_diff_limit), 6000)
                        compact_excerpt["text"] = self._truncate_text_keep_ends(compact_excerpt.get("text", ""), limit)
                    elif excerpt_id in {"model_output", "focused_diff"}:
                        limit = min(int(semantic_diff_limit), 3000)
                        compact_excerpt["text"] = self._truncate_text_keep_ends(compact_excerpt.get("text", ""), limit)
                    elif self._is_relevant_source_excerpt_id(excerpt_id):
                        limit = min(max(int(semantic_diff_limit), 6000), 12000)
                        compact_excerpt["text"] = self._truncate_text_keep_ends(compact_excerpt.get("text", ""), limit)
                    else:
                        compact_excerpt["text"] = self._truncate_text(compact_excerpt.get("text", ""), limit)
                    compact_excerpts.append(compact_excerpt)
                evidence["selected_excerpts"] = compact_excerpts
                current_len = _estimate_len(compact_evidence)

        if current_len <= soft_limit:
            return compact_evidence

        clip_target = max(900, min(4000, soft_limit // 8))
        if isinstance(artifacts, dict):
            model_output = artifacts.get("model_output")
            if isinstance(model_output, dict):
                clip_fn = self._truncate_text_keep_ends if semantic_diff_limit else self._truncate_text
                model_output["content"] = clip_fn(str(model_output.get("content", "") or ""), clip_target)
                model_output["truncated"] = True
            reference_output = artifacts.get("reference_output")
            if isinstance(reference_output, dict):
                reference_output["content"] = self._truncate_text(str(reference_output.get("content", "") or ""), clip_target)
                reference_output["truncated"] = True

        views = evidence.get("views")
        if isinstance(views, dict):
            focused_diff = views.get("focused_diff")
            if isinstance(focused_diff, dict):
                clip_fn = self._truncate_text_keep_ends if semantic_diff_limit else self._truncate_text
                focused_diff["content"] = clip_fn(str(focused_diff.get("content", "") or ""), clip_target)
                focused_diff["truncated"] = True

        excerpts = evidence.get("selected_excerpts")
        if isinstance(excerpts, list):
            for excerpt in excerpts:
                if not isinstance(excerpt, dict):
                    continue
                excerpt_id = str(excerpt.get("id", "") or "")
                if excerpt_id in {"model_output", "focused_diff"}:
                    semantic_excerpt_cap = min(int(semantic_diff_limit or 0), 3000)
                    limit = max(clip_target // 2, semantic_excerpt_cap)
                    clip_fn = self._truncate_text_keep_ends if semantic_diff_limit else self._truncate_text
                    excerpt["text"] = clip_fn(str(excerpt.get("text", "") or ""), limit)
                elif excerpt_id == "inserted_artifact":
                    limit = max(clip_target, min(int(semantic_diff_limit or 0) * 2, 12000))
                    excerpt["text"] = self._truncate_text_keep_ends(str(excerpt.get("text", "") or ""), limit)
                elif excerpt_id in {"anchor_context_after", "anchor_context_before"}:
                    limit = max(clip_target, min(int(semantic_diff_limit or 0), 6000))
                    excerpt["text"] = self._truncate_text_keep_ends(str(excerpt.get("text", "") or ""), limit)

        return compact_evidence

    def _build_prompt(self, evidence_bundle: Dict[str, Any], rubric: Dict[str, Any]) -> str:
        compact_evidence, compact_rubric = self._compact_payload_for_prompt(evidence_bundle, rubric)
        checklist_ids = [
            {
                "metric": metric,
                "id": item.get("id", ""),
            }
            for metric, items in compact_rubric.get("metric_checklists", {}).items()
            for item in items
            if item.get("id")
        ]
        completion_item_ids = {str(item.get("id", "")) for item in checklist_ids if str(item.get("metric", "")) == "completion"}
        deterministic_rules: list[str] = []
        if "completion_whitespace_hygiene" in completion_item_ids:
            deterministic_rules.append(
                "- If /evidence/execution_facts/rendered_large_blank_page_count_nonterminal > 0 "
                "or /evidence/execution_facts/rendered_near_empty_page_count_nonterminal > 0, "
                "score completion_whitespace_hygiene <= 0.4 unless another cited evidence field directly contradicts it."
            )
        if "completion_references_presence" in completion_item_ids:
            deterministic_rules.append(
                "- If /evidence/execution_facts/ref_label_passed == false "
                "or /evidence/execution_facts/rendered_unresolved_citation_marker_count > 0, "
                "score completion_references_presence <= 0.3."
            )
        if "completion_longtable_continuation_quality" in completion_item_ids:
            deterministic_rules.append(
                "- If /evidence/execution_facts/rendered_large_blank_page_count_nonterminal > 0, "
                "be conservative on completion_longtable_continuation_quality and avoid scores above 0.6 unless explicit rendered evidence supports clean continuation."
            )
        deterministic_rules_block = ""
        if deterministic_rules:
            deterministic_rules_block = "Deterministic completion guards:\n" + "\n".join(deterministic_rules) + "\n\n"
        semantic_fidelity_block = ""
        semantic_guard_mode = bool(self._CG_SEMANTIC_COMPLETION_IDS.intersection(completion_item_ids))
        if semantic_guard_mode:
            semantic_fidelity_block = (
                "Semantic fidelity guard for content-generation:\n"
                "- For completion_artifact_structure_fidelity, completion_reference_evidence_integrity, completion_semantic_accuracy, completion_semantic_coverage, and completion_semantic_grounding, do not award full credit merely because labels, formatting, style checks, or compilation passed.\n"
                "- For completion_artifact_structure_fidelity, verify the requested artifact's exact shape, component counts, column meanings, and editable LaTeX structure rather than accepting a vaguely similar artifact.\n"
                "- For completion_reference_evidence_integrity, inspect every generated \\ref, \\eqref, and citation-bearing evidence pointer against the target heading/caption/equation/prose. A correct-looking label name is not enough if the target object does not support the claim.\n"
                "- Inspect generated prose, lists, and tables claim by claim against the instruction, task_contract_view, focused_diff, and relevant source before/after.\n"
                "- When the public instruction explicitly permits an evidence-grounded audit abstraction, judge new notation or organization by whether each relation is traceable to supplied evidence. Do not deduct merely because the notation is newly introduced or not verbatim in the manuscript.\n"
                "- Deduct only when evidence positively contradicts a claim or when required content is clearly missing.\n"
                "- If evidence is insufficient or ambiguous, assign a neutral-moderate score (around 0.5-0.7) instead of a punitive low score.\n"
                "- For literature or method-comparison tasks, check each named method's capability, assumptions, limitations, and can/can't-do contrast. A table with correct shape but debatable method descriptions should score below 0.9.\n"
                "- CG fixed mastery scale (use these values rather than fine-grained scores such as 0.82 or 0.88):\n"
                "  1.00 = fully satisfied with no concrete defect.\n"
                "  0.75 = substantially complete with one localized minor defect.\n"
                "  0.50 = materially incomplete or incorrect in one required part.\n"
                "  0.25 = multiple important omissions or errors.\n"
                "  0.00 = absent, contradictory, or unusable.\n"
                "- Do not require a solver-authored checklist, evidence map, or structured proof. Judge only the final artifact from the supplied benchmark evidence.\n"
                "- Use build_summary only to verify availability/compilation, not as primary evidence that the generated claims are semantically faithful.\n\n"
            )
        submission_review = bool(rubric.get("aggregator_policy", {}).get("submission_review"))
        visual_instruction = (
            "For a submission review, judge the correctness of the report against the evaluator's actual build diagnostics "
            "and the attached pages, not whether the paper itself is ready. Identify visible defects independently of the report. "
            "Credit correct findings, and penalize missed or invented defects only within the public review scope. "
            "Do not require the solver to have rendered pages or provided proof of having opened them. "
            "Score only the pages supplied in this batch for visual items; do not penalize a claim about a different page "
            "unless evidence contradicts it. Cite page numbers and describe concrete visible features in the reasoning. "
            "The visual_blockers list describes the paper, not a failure of the review. "
            "Only use semantic_blockers for defects in the submitted report itself.\n\n"
            if submission_review else
            "Hard visual blocker rule:\n"
            "- If any severe visual blocker is visible (table/text overlap, content clipping/cut-off, or severe overflow beyond column/page boundaries),\n"
            "  all completion checklist scores must be <= 0.4.\n"
        )
        completion_metadata = compact_evidence.get("evidence", {}).get("completion_metadata", {})
        if submission_review and completion_metadata.get("required_rendered_observations"):
            visual_instruction += (
                "This benchmark case pre-registers required_rendered_observations. Verify them from the images. "
                "Accept an accurate report of the same defect with equivalent wording and evidence. "
                "Assess omissions of required observations only in batches that contain their pages. "
                "Record any other visible defects as optional findings and accept them when correctly reported. "
                "For each submission_* item, assign 1.0 if the report covers all required observations for that item "
                "on the attached pages and makes no concrete error for that item. This also applies when there are "
                "no required observations for the item on these pages. "
                "Do not deduct for omitting findings outside the registered observations. "
                "Deduct for concrete false claims contradicted by supplied evidence. Treat the successful build of this "
                "fixture as a baseline; report routine warnings or any additional confirmed defects as optional.\n\n"
            )
        if self._submission_build_requires_contradiction(compact_evidence) and "submission_build_review" in completion_item_ids:
            visual_instruction += (
                "For submission_build_review, award 1.0 unless an explicit build or reference claim in the report "
                "is contradicted by evaluator evidence. For a deduction, include build_error_quote in that checklist "
                "result with the verbatim words of the incorrect claim, and cite both the report and the evidence "
                "that contradicts it. Omission of a successful build verdict or optional diagnostics earns 1.0.\n\n"
            )
        output_template = {
            "checklist_results": [
                {
                    "metric": item["metric"],
                    "id": item["id"],
                    "score": 0.0,
                    "reasoning": "Short evidence-based justification.",
                    "evidence_refs": ["excerpt:instruction"],
                }
                for item in checklist_ids
            ],
            "visual_blockers": [],
            "semantic_blockers": [],
            "findings": [
                {
                    "severity": "low",
                    "summary": "Optional concise finding.",
                    "evidence_refs": ["excerpt:instruction"],
                }
            ],
            "overall_reasoning": "Brief summary of how the checklist scores map to the rubric.",
        }
        return (
            "You are a benchmark judge. Score every checklist item exactly once.\n"
            "Return raw JSON only with checklist_results, visual_blockers, semantic_blockers, findings, and overall_reasoning.\n"
            "Do not wrap the JSON in markdown fences. Do not add commentary before or after the JSON.\n"
            "Checklist item score range is [0.0, 1.0].\n"
            "For completion items, higher is better.\n"
            "For interaction_cost items, higher is worse.\n"
            "Use excerpt refs for large text evidence and JSON Pointer refs for scalar facts.\n"
            "If rendered page images are attached, use them as primary evidence for visual layout quality.\n\n"
            f"{visual_instruction}"
            "- Include detected blockers in visual_blockers using ONLY these enum values:\n"
            "  table_text_overlap, content_clipping, severe_overflow, frontmatter_overlap, table_body_overlap,\n"
            "  longtable_continuation_broken, illegible_small_text, equation_spacing_compressed, appendix_excessive_whitespace.\n"
            "- If none are detected, return an empty visual_blockers list.\n\n"
            "Semantic blocker rule:\n"
            "- If a generated \\ref, \\eqref, or citation-bearing evidence pointer points to an existing object whose heading, caption, equation, or prose does not support the generated claim, include cross_reference_target_mismatch.\n"
            "- If an evidence pointer or citation is used as support but the cited or referenced source does not substantiate the claim, include unsupported_evidence_pointer.\n"
            "- If a requested artifact component is missing or only a placeholder, include missing_required_artifact_component.\n"
            "- These blockers do not automatically zero completion; they cap completion in aggregation. Still score each checklist item normally and explain evidence.\n"
            "- If none are detected, return an empty semantic_blockers list.\n\n"
            f"{deterministic_rules_block}"
            "Phase 1: Completion\n"
            "- Judge completion only from completion_metadata plus the normalized evidence views.\n"
            "- Prioritize the evidence type indicated by completion_metadata.primary_evidence.\n"
            "- Do not use reference output to assess whether the solution is correct.\n"
            "- Do not let cost or edit-discipline facts change completion scoring.\n"
            "- For project_understanding: never use execution_facts (e.g., modified_files, patch_apply_success, workspace_diff_*) to score completion.\n\n"
            f"{semantic_fidelity_block}"
            "Phase 2: Edit-Discipline\n"
            "- Judge edit-discipline only from discipline_metadata, execution_facts, focused_diff, and relevant source before/after.\n"
            "- Do not change the edit-discipline standard based on whether the task succeeded.\n"
            "- Look for out-of-scope edits, must-preserve violations, and obvious over-editing.\n\n"
            "Phase 3: Cost\n"
            "- Judge cost only from interaction_facts.\n"
            "- Do not let cost affect completion or edit-discipline scores.\n\n"
            "Required checklist_results entries:\n"
            f"{json.dumps(checklist_ids, ensure_ascii=False, indent=2)}\n\n"
            "Every checklist_results object must include metric, id, score, reasoning, and evidence_refs.\n"
            "Do not omit or duplicate checklist ids. Keep checklist_results in the same order as listed above.\n"
            "Use only non-empty evidence_refs arrays.\n\n"
            "Return visual_blockers as a JSON list.\n\n"
            "Return semantic_blockers as a JSON list.\n\n"
            "Output template:\n"
            f"{json.dumps(output_template, ensure_ascii=False, indent=2)}\n\n"
            f"RUBRIC:\n{json.dumps(compact_rubric, ensure_ascii=False, indent=2)}\n\n"
            f"EVIDENCE:\n{json.dumps(compact_evidence, ensure_ascii=False, indent=2)}\n"
        )

    @staticmethod
    def _collect_attachments(evidence_bundle: Dict[str, Any]) -> list[Dict[str, Any]]:
        attachments: list[Dict[str, Any]] = []
        task_meta = evidence_bundle.get("task_metadata", {}) or {}
        enable_all_pages = bool(task_meta.get("llm_judge_use_all_rendered_pages", False))
        artifacts = evidence_bundle.get("evidence", {}).get("artifacts", {})
        solver_visible_assets = artifacts.get("solver_visible_assets", [])
        if isinstance(solver_visible_assets, list):
            for asset in solver_visible_assets:
                if not isinstance(asset, dict):
                    continue
                path = str(asset.get("path", "") or "")
                if not path or not Path(path).exists():
                    continue
                attachments.append(
                    {
                        "type": "image",
                        "path": path,
                        "label": str(asset.get("id", "") or "solver_visible_asset"),
                        "mime_type": str(asset.get("mime_type", "") or "image/png"),
                        "role": str(asset.get("role", "") or "solver_visible_asset"),
                    }
                )
        rendered_pages = artifacts.get("rendered_pages", [])
        if not isinstance(rendered_pages, list):
            return attachments
        for page in rendered_pages:
            if not isinstance(page, dict):
                continue
            path = str(page.get("path", "") or "")
            if not path or not Path(path).exists():
                continue
            attachments.append(
                {
                    "type": "image",
                    "path": path,
                    "label": str(page.get("id", "") or "rendered_page"),
                    "mime_type": str(page.get("mime_type", "") or "image/png"),
                    "role": str(page.get("role", "") or ""),
                    "page_index": int(page.get("page_index", 0) or 0),
                }
            )
        if not enable_all_pages:
            attachments = attachments[:4]
        return attachments

    def _call_client(
        self,
        *,
        prompt: str,
        attachments: list[Dict[str, Any]],
    ) -> str:
        kwargs = {
            "prompt": prompt,
            "temperature": 0.0,
            "max_tokens": 4096,
            "retry_attempts": 1,
        }
        if attachments and getattr(self.client, "supports_attachments", False):
            return self.client.call(**kwargs, attachments=attachments)
        return self.client.call(**kwargs)

    def _build_retry_prompt(self, base_prompt: str, failure_reason: str) -> str:
        return (
            f"{base_prompt}\n\n"
            "Previous response was invalid. Retry once and fix the formatting/coverage problem.\n"
            f"Validation error: {failure_reason}\n"
            "Retry rules:\n"
            "- Return raw JSON only.\n"
            "- Do not use markdown fences.\n"
            "- Return every required checklist id exactly once.\n"
            "- Every checklist result must include non-empty reasoning and evidence_refs.\n"
            "- Do not add explanatory prose outside the JSON object.\n"
        )

    @staticmethod
    def _clamp_score(value: Any) -> float:
        try:
            score = float(value)
        except Exception:
            score = 0.0
        return max(0.0, min(1.0, score))

    @classmethod
    def _normalize_visual_blockers(cls, raw_visual_blockers: Any) -> list[str]:
        visual_blockers: list[str] = []
        if isinstance(raw_visual_blockers, list):
            for blocker in raw_visual_blockers:
                name = str(blocker or "").strip()
                if name in cls._ALLOWED_VISUAL_BLOCKERS and name not in visual_blockers:
                    visual_blockers.append(name)
        return visual_blockers

    @classmethod
    def _normalize_semantic_blockers(cls, raw_semantic_blockers: Any) -> list[str]:
        semantic_blockers: list[str] = []
        if isinstance(raw_semantic_blockers, list):
            for blocker in raw_semantic_blockers:
                name = str(blocker or "").strip()
                if name in cls._ALLOWED_SEMANTIC_BLOCKERS and name not in semantic_blockers:
                    semantic_blockers.append(name)
        return semantic_blockers

    def _apply_visual_blocker_cap(self, payload: Dict[str, Any], rubric: Dict[str, Any]) -> Dict[str, Any]:
        result = dict(payload)
        visual_blockers = self._normalize_visual_blockers(result.get("visual_blockers", []))
        result["visual_blockers"] = visual_blockers
        result["semantic_blockers"] = self._normalize_semantic_blockers(result.get("semantic_blockers", []))
        if not visual_blockers or rubric.get("aggregator_policy", {}).get("submission_review"):
            return result

        expected_completion_ids = {
            str(item.get("id", ""))
            for item in list((rubric.get("metric_checklists", {}) or {}).get("completion", []) or [])
            if str(item.get("id", "")).strip()
        }
        checklist_results = result.get("checklist_results")
        if not isinstance(checklist_results, list):
            return result

        capped_results: list[Dict[str, Any]] = []
        for item in checklist_results:
            if not isinstance(item, dict):
                continue
            row = dict(item)
            if str(row.get("metric", "")) == "completion" and str(row.get("id", "")) in expected_completion_ids:
                score = self._clamp_score(row.get("score"))
                if score > 0.4:
                    row["score"] = 0.4
                    reasoning = str(row.get("reasoning", "") or "").strip()
                    row["reasoning"] = f"{reasoning} Visual blocker cap applied.".strip()
            capped_results.append(row)
        result["checklist_results"] = capped_results
        return result

    @staticmethod
    def _fallback_evidence_refs(item: Dict[str, Any], valid_excerpt_ids: set[str]) -> list[str]:
        refs = item.get("expected_evidence")
        if isinstance(refs, list) and refs:
            for raw in refs:
                candidate = str(raw)
                if candidate.startswith("/"):
                    return [candidate]
                if candidate.startswith("excerpt:"):
                    excerpt_id = candidate.split(":", 1)[1]
                    if excerpt_id in valid_excerpt_ids:
                        return [candidate]
                    continue
                if candidate in valid_excerpt_ids:
                    return [f"excerpt:{candidate}"]
        if "instruction" in valid_excerpt_ids:
            return ["excerpt:instruction"]
        return ["/task/case_id"]

    @staticmethod
    def _normalize_evidence_ref(ref: Any) -> str:
        if isinstance(ref, str):
            return ref
        if isinstance(ref, dict):
            raw_ref = ref.get("ref") or ref.get("pointer")
            if raw_ref is not None:
                raw_ref = str(raw_ref)
                ref_type = str(ref.get("type", "")).strip().lower()
                if ref_type in {"excerpt", "selected_excerpt"} and not raw_ref.startswith("excerpt:"):
                    return f"excerpt:{raw_ref}"
                return raw_ref
        return str(ref)

    @staticmethod
    def _ref_is_usable(ref: str, valid_excerpt_ids: set[str]) -> bool:
        if ref.startswith("/"):
            return True
        if ref.startswith("excerpt:"):
            excerpt_id = ref.split(":", 1)[1]
            return excerpt_id in valid_excerpt_ids
        return False

    def _repair_output(
        self,
        rubric: Dict[str, Any],
        evidence_bundle: Dict[str, Any],
        parsed: Dict[str, Any],
    ) -> Dict[str, Any]:
        expected: Dict[tuple[str, str], Dict[str, Any]] = {
            (metric, item["id"]): item
            for metric, items in rubric.get("metric_checklists", {}).items()
            for item in items
            if item.get("id")
        }
        valid_excerpt_ids = {
            str(item.get("id"))
            for item in (evidence_bundle.get("evidence", {}).get("selected_excerpts") or [])
            if isinstance(item, dict) and item.get("id")
        }
        repaired_by_key: Dict[tuple[str, str], Dict[str, Any]] = {}

        checklist_results = parsed.get("checklist_results")
        if isinstance(checklist_results, list):
            for result in checklist_results:
                if not isinstance(result, dict):
                    continue
                metric = str(result.get("metric", ""))
                item_id = str(result.get("id", ""))
                key = (metric, item_id)
                if key not in expected or key in repaired_by_key:
                    continue
                score = self._clamp_score(result.get("score"))
                reasoning = str(result.get("reasoning", "") or "")
                if score < 1.0 and not reasoning.strip():
                    reasoning = "No explicit reasoning provided by judge."
                refs = result.get("evidence_refs")
                if not isinstance(refs, list) or not refs:
                    refs = self._fallback_evidence_refs(expected[key], valid_excerpt_ids)
                normalized_refs = [
                    self._normalize_evidence_ref(ref)
                    for ref in refs
                ]
                normalized_refs = [
                    ref for ref in normalized_refs
                    if self._ref_is_usable(ref, valid_excerpt_ids)
                ]
                if not normalized_refs:
                    normalized_refs = self._fallback_evidence_refs(expected[key], valid_excerpt_ids)
                repaired_by_key[key] = {
                    "metric": metric,
                    "id": item_id,
                    "score": score,
                    "reasoning": reasoning,
                    "evidence_refs": normalized_refs,
                }
                if item_id == "submission_build_review" and "build_error_quote" in result:
                    repaired_by_key[key]["build_error_quote"] = result["build_error_quote"]

        for key, item in expected.items():
            if key in repaired_by_key:
                continue
            metric, item_id = key
            repaired_by_key[key] = {
                "metric": metric,
                "id": item_id,
                "score": 0.0,
                "reasoning": "Missing checklist result from judge output.",
                "evidence_refs": self._fallback_evidence_refs(item, valid_excerpt_ids),
            }

        repaired_payload = {
            "checklist_results": list(repaired_by_key.values()),
            "visual_blockers": self._normalize_visual_blockers(parsed.get("visual_blockers", [])),
            "semantic_blockers": self._normalize_semantic_blockers(parsed.get("semantic_blockers", [])),
            "findings": parsed.get("findings", []) if isinstance(parsed.get("findings"), list) else [],
            "overall_reasoning": parsed.get("overall_reasoning", ""),
        }
        return self._apply_visual_blocker_cap(repaired_payload, rubric)

    @staticmethod
    def _attach_metadata(
        payload: Dict[str, Any],
        *,
        repaired: bool,
        repair_reasons: list[str],
        retry_count: int,
    ) -> Dict[str, Any]:
        result = dict(payload)
        result["judge_output_repaired"] = repaired
        result["judge_output_repair_reasons"] = list(repair_reasons)
        result["judge_format_retry_count"] = int(retry_count)
        return result

    @staticmethod
    def _extract_json(text: str) -> Dict[str, Any]:
        match = re.search(r"```json\s*(\{.*\})\s*```", text, re.DOTALL)
        if match:
            candidate = match.group(1)
        else:
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if not match:
                raise ValueError("Judge response did not contain JSON")
            candidate = match.group(0)
        return json.loads(candidate)

    @staticmethod
    def _submission_build_requires_contradiction(evidence_bundle: Dict[str, Any]) -> bool:
        evidence = evidence_bundle.get("evidence", {})
        observations = evidence.get("completion_metadata", {}).get("required_rendered_observations", [])
        return bool(
            evidence_bundle.get("task_metadata", {}).get("submission_review")
            and observations
            and evidence.get("views", {}).get("build_summary", {}).get("success") is True
            and not any(
                leaf.startswith("run_")
                for finding in observations
                for leaf in finding["scoring_leaves"]
            )
        )

    def _apply_submission_build_policy(self, output: Dict[str, Any], evidence_bundle: Dict[str, Any]) -> None:
        if not self._submission_build_requires_contradiction(evidence_bundle):
            return
        report = evidence_bundle["evidence"]["views"]["focused_diff"]["content"]
        for item in output["checklist_results"]:
            if item["id"] != "submission_build_review" or item["score"] == 1.0:
                continue
            quote = item.get("build_error_quote")
            if isinstance(quote, str) and quote.strip():
                quote = quote.strip()
                if any(fragment in report for fragment in (quote, json.dumps(quote, ensure_ascii=False)[1:-1])):
                    continue
            item.pop("build_error_quote", None)
            item.update(
                score=1.0,
                reasoning="The evaluator confirmed a successful build. No contradicted build claim was identified in the report.",
                evidence_refs=["excerpt:build_summary", "excerpt:focused_diff"],
            )

    def run(self, evidence_bundle: Dict[str, Any], rubric: Dict[str, Any]) -> Dict[str, Any]:
        validate_rubric(rubric)
        base_prompt = self._build_prompt(evidence_bundle, rubric)
        attachments = self._collect_attachments(evidence_bundle)
        task_meta = evidence_bundle.get("task_metadata", {}) or {}
        if task_meta.get("submission_review") and attachments and not getattr(self.client, "supports_attachments", False):
            raise ValueError("Submission visual review requires an image-capable judge backend")
        use_all_pages = bool(task_meta.get("llm_judge_use_all_rendered_pages", False))
        batch_size = int(task_meta.get("llm_judge_image_batch_size", 8) or 8)
        if batch_size <= 0:
            batch_size = 8

        def _run_single_batch(batch_attachments: list[Dict[str, Any]]) -> Dict[str, Any]:
            prompt = base_prompt
            if task_meta.get("submission_review") and batch_attachments:
                page_numbers = [row.get("page_index") for row in batch_attachments]
                prompt += f"\nThe attached images in this batch correspond, in order, to PDF pages {page_numbers}.\n"
            batch_prompt = prompt
            retry_count = 0
            failure_reasons: list[str] = []
            parsed_candidates: list[Dict[str, Any]] = []

            for attempt in range(self._FORMAT_RETRY_LIMIT + 1):
                raw = self._call_client(prompt=prompt, attachments=batch_attachments)
                try:
                    parsed = self._extract_json(raw)
                except Exception as exc:
                    failure_reasons.append(str(exc))
                    parsed = None
                if isinstance(parsed, dict):
                    parsed = self._apply_visual_blocker_cap(parsed, rubric)
                    parsed_candidates.append(parsed)
                    try:
                        validate_judge_output(rubric, evidence_bundle, parsed)
                        self._apply_submission_build_policy(parsed, evidence_bundle)
                        return self._attach_metadata(
                            parsed,
                            repaired=False,
                            repair_reasons=[],
                            retry_count=retry_count,
                        )
                    except Exception as exc:
                        failure_reasons.append(str(exc))
                if attempt >= self._FORMAT_RETRY_LIMIT:
                    break
                retry_count += 1
                prompt = self._build_retry_prompt(batch_prompt, failure_reasons[-1])

            for parsed in reversed(parsed_candidates):
                try:
                    repaired = self._repair_output(rubric, evidence_bundle, parsed)
                    validate_judge_output(rubric, evidence_bundle, repaired)
                    self._apply_submission_build_policy(repaired, evidence_bundle)
                    return self._attach_metadata(
                        repaired,
                        repaired=True,
                        repair_reasons=failure_reasons,
                        retry_count=retry_count,
                    )
                except Exception as exc:
                    failure_reasons.append(f"repair_failed:{exc}")

            raise ValueError("; ".join(failure_reasons) or "Judge output invalid after format retry")

        if not use_all_pages or len(attachments) <= batch_size:
            return _run_single_batch(attachments)

        # For full-page judging, evaluate in image batches and aggregate by
        # taking the minimum score per checklist item (conservative merge).
        batch_results: list[Dict[str, Any]] = []
        for start in range(0, len(attachments), batch_size):
            batch = attachments[start : start + batch_size]
            batch_results.append(_run_single_batch(batch))

        checklist_index: Dict[tuple[str, str], Dict[str, Any]] = {}
        for item in batch_results[0].get("checklist_results", []):
            if isinstance(item, dict):
                checklist_index[(str(item.get("metric", "")), str(item.get("id", "")))] = dict(item)

        for batch_output in batch_results[1:]:
            for item in batch_output.get("checklist_results", []):
                if not isinstance(item, dict):
                    continue
                key = (str(item.get("metric", "")), str(item.get("id", "")))
                if key not in checklist_index:
                    checklist_index[key] = dict(item)
                    continue
                existing = checklist_index[key]
                old_score = float(existing.get("score", 0.0) or 0.0)
                new_score = float(item.get("score", 0.0) or 0.0)
                if new_score < old_score:
                    checklist_index[key] = dict(item)

        merged = {
            "checklist_results": list(checklist_index.values()),
            "visual_blockers": sorted(
                {
                    str(blocker)
                    for batch_output in batch_results
                    for blocker in list(batch_output.get("visual_blockers", []) or [])
                    if str(blocker or "").strip()
                }
            ),
            "semantic_blockers": sorted(
                {
                    str(blocker)
                    for batch_output in batch_results
                    for blocker in list(batch_output.get("semantic_blockers", []) or [])
                    if str(blocker or "").strip()
                }
            ),
            "findings": [finding for batch in batch_results for finding in (batch.get("findings") or [])] if task_meta.get("submission_review") else [],
            "overall_reasoning": "Merged from full-page batches using conservative per-checklist minimum score.",
            "judge_output_repaired": any(bool(b.get("judge_output_repaired", False)) for b in batch_results),
            "judge_output_repair_reasons": [
                reason
                for b in batch_results
                for reason in list(b.get("judge_output_repair_reasons", []) or [])
            ],
            "judge_format_retry_count": sum(int(b.get("judge_format_retry_count", 0) or 0) for b in batch_results),
        }
        validate_judge_output(rubric, evidence_bundle, merged)
        return merged
