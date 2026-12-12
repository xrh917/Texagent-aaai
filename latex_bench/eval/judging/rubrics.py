"""Helpers for building task-family rubric specs."""

from __future__ import annotations

from typing import Any, Dict, List


def _is_l3_whole_paper_case(case: Dict[str, Any]) -> bool:
    difficulty = str(case.get("difficulty", "") or "").strip().upper()
    if difficulty != "L3":
        return False
    scope_mode = str(case.get("scope_mode", "") or "").strip().lower()
    if scope_mode == "whole_paper":
        return True
    render_coverage = case.get("render_coverage")
    if not isinstance(render_coverage, dict):
        return False
    mode = str(render_coverage.get("mode", "") or "").strip().lower()
    if mode in {"full_document", "whole_paper"}:
        return True
    return bool(render_coverage.get("judge_all_pages"))


def _is_template_migration_case(case: Dict[str, Any]) -> bool:
    metatask_type = str(case.get("metatask_type", "") or "").strip().lower()
    subtype = str(case.get("task_subtype", "") or "").strip().lower()
    return metatask_type == "template_migration" or subtype == "tf_template_mode_migration"


def _template_migration_bibliography_edit_policy(case: Dict[str, Any]) -> str:
    if not _is_template_migration_case(case):
        return "strict"
    contract = case.get("template_migration_contract")
    if not isinstance(contract, dict):
        return "allow_key_remap"
    direct = str(contract.get("bibliography_edit_policy", "") or "").strip().lower()
    if direct:
        return direct
    render_contract = contract.get("render_contract")
    if isinstance(render_contract, dict):
        nested = str(render_contract.get("bibliography_edit_policy", "") or "").strip().lower()
        if nested:
            return nested
    return "allow_key_remap"


def _soften_tf_edit_hard_gates(case: Dict[str, Any]) -> bool:
    policy = _template_migration_bibliography_edit_policy(case)
    return policy in {"allow_key_remap", "allow_semantic_rewrite"}


def _rescale_item_weights(items: List[Dict[str, Any]], target_total: float) -> List[Dict[str, Any]]:
    if not items:
        return []
    total = sum(float(item.get("weight", 0.0) or 0.0) for item in items)
    if total <= 0.0:
        even_weight = target_total / float(len(items))
        return [{**item, "weight": float(even_weight)} for item in items]
    ratio = float(target_total) / float(total)
    return [{**item, "weight": float(float(item.get("weight", 0.0) or 0.0) * ratio)} for item in items]


def _drop_non_positive_weight_items(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    filtered: List[Dict[str, Any]] = []
    for item in items:
        try:
            weight = float(item.get("weight", 0.0) or 0.0)
        except Exception:
            weight = 0.0
        if weight > 0.0:
            filtered.append(item)
    return filtered


def _normalize_checklist_items(items: Any, *, prefix: str) -> List[Dict[str, Any]]:
    if not isinstance(items, list):
        return []
    normalized: List[Dict[str, Any]] = []
    for index, item in enumerate(items, start=1):
        if isinstance(item, str):
            question = item.strip()
            if not question:
                continue
            normalized.append(
                {
                    "id": f"{prefix}_{index:02d}",
                    "question": question,
                    "weight": 1.0,
                    "must_cover": [],
                    "must_not_claim": [],
                }
            )
            continue
        if not isinstance(item, dict):
            continue
        question = str(item.get("question") or item.get("text") or item.get("item") or item.get("label") or "").strip()
        if not question:
            continue
        normalized.append(
            {
                "id": str(item.get("id") or f"{prefix}_{index:02d}"),
                "question": question,
                "weight": float(item.get("weight", 1.0) or 1.0),
                "must_cover": list(item.get("must_cover", []) or []),
                "must_not_claim": list(item.get("must_not_claim", []) or []),
            }
        )
    return normalized


def _case_semantic_items(case: Dict[str, Any], *, task_family: str) -> List[Dict[str, Any]]:
    if task_family == "content_generation":
        raw_items = case.get("public_case_checklist", []) or []
        public_contract = case.get("public_contract")
        if not raw_items and isinstance(public_contract, dict):
            raw_items = public_contract.get("case_checklist", []) or public_contract.get("semantic_checklist", []) or []
        normalized = _normalize_checklist_items(raw_items, prefix="public_case_checklist")
    else:
        completion_metadata = case.get("completion_metadata")
        if isinstance(completion_metadata, dict) and completion_metadata.get("case_checklist"):
            raw_items = completion_metadata.get("case_checklist", [])
        else:
            raw_items = case.get("case_checklist", []) or []
        normalized = _normalize_checklist_items(raw_items, prefix="case_checklist")

    if task_family == "typesetting_formatting":
        expected_evidence = [
            "/evidence/completion_metadata",
            "excerpt:task_contract_view",
            "excerpt:focused_diff",
            "excerpt:render_artifact_summary",
            "excerpt:build_summary",
        ]
    else:
        expected_evidence = [
            "/evidence/completion_metadata",
            "excerpt:task_contract_view",
            "excerpt:focused_diff",
            "excerpt:build_summary",
        ]

    semantic_items: List[Dict[str, Any]] = []
    for item in normalized:
        semantic_items.append(
            {
                "id": item["id"],
                "metric": "completion",
                "polarity": "reward",
                "question": item.get("question", ""),
                "weight": float(item.get("weight", 1.0) or 1.0),
                "expected_evidence": list(expected_evidence),
                "must_cover": item.get("must_cover", []),
                "must_not_claim": item.get("must_not_claim", []),
            }
        )
    return semantic_items


def _payload(case: Dict[str, Any]) -> Dict[str, Any]:
    input_payload = case.get("input")
    if isinstance(input_payload, dict):
        payload = input_payload.get("payload")
        if isinstance(payload, dict) and payload:
            return payload
    family_payload = case.get("family_payload")
    if isinstance(family_payload, dict):
        payload = family_payload.get("payload")
        if isinstance(payload, dict):
            return payload
    return {}


def _cg_visual_layout_enabled(case: Dict[str, Any]) -> bool:
    if case.get("enable_visual_layout_judge") is True:
        return True
    if str(case.get("difficulty", "") or "").strip().upper() != "L3":
        return False
    artifact_type = str(_payload(case).get("artifact_type", "") or "").strip().lower()
    if artifact_type in {"table", "figure", "equation", "equation_text_hybrid", "algorithm"}:
        return True
    if artifact_type in {"paragraph", "text", "prose", "synthesis_paragraph", "reader_facing_synthesis"}:
        return False
    public_instruction = str((case.get("prompt") or {}).get("public_instruction", "") or "").lower() if isinstance(case.get("prompt"), dict) else ""
    return any(word in public_instruction for word in ("table", "figure", "equation", "algorithm"))


def _cg_public_requirement_items(case: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw_requirements = case.get("required_to_fix")
    normalized = _normalize_checklist_items(raw_requirements, prefix="completion_public_requirement")
    if not normalized:
        public_instruction = ""
        prompt = case.get("prompt")
        if isinstance(prompt, dict):
            public_instruction = str(prompt.get("public_instruction") or "").strip()
        if public_instruction:
            normalized = [
                {
                    "id": "completion_public_requirement_01",
                    "question": public_instruction,
                    "weight": 1.0,
                    "must_cover": [],
                    "must_not_claim": [],
                }
            ]
    return [
        {
            "id": item["id"],
            "metric": "completion",
            "polarity": "reward",
            "question": item["question"],
            "weight": float(item.get("weight", 1.0) or 1.0),
            "expected_evidence": [
                "/evidence/completion_metadata",
                "excerpt:instruction",
                "excerpt:task_contract_view",
                "excerpt:focused_diff",
                "excerpt:inserted_artifact",
                "excerpt:build_summary",
            ],
            "must_cover": list(item.get("must_cover", []) or []),
            "must_not_claim": list(item.get("must_not_claim", []) or []),
            "score_category": "public_contract",
            "scoring_anchor": "cg_fixed_mastery_scale_v2",
        }
        for item in normalized
    ]


def build_content_generation_rubric(case: Dict[str, Any]) -> Dict[str, Any]:
    public_case_items = [
        {
            **item,
            "score_category": "public_contract",
            "scoring_anchor": "cg_fixed_mastery_scale_v2",
        }
        for item in _case_semantic_items(case, task_family="content_generation")
    ]
    visual_items: List[Dict[str, Any]] = []
    if _cg_visual_layout_enabled(case):
        visual_items = [
            {
                "id": "completion_visual_layout_quality",
                "metric": "completion",
                "polarity": "reward",
                "question": (
                    "Does the newly generated artifact render cleanly in the PDF without obvious overflow, clipping, "
                    "overlap with nearby text, broken table rows/captions, or compressed equation spacing?"
                ),
                "weight": 0.20,
                "expected_evidence": [
                    "/evidence/completion_metadata",
                    "excerpt:render_artifact_summary",
                    "excerpt:render_integrity_summary",
                    "excerpt:focused_diff",
                ],
                "must_cover": [
                    "visible overflow or clipping",
                    "overlap with surrounding text",
                    "table/figure/equation readability at the rendered target pages",
                ],
                "score_category": "visual_usability",
                "scoring_anchor": "cg_fixed_mastery_scale_v2",
            }
        ]

    public_contract_items = [
        *_cg_public_requirement_items(case),
        {
            "id": "completion_artifact_structure_fidelity",
            "metric": "completion",
            "polarity": "reward",
            "question": (
                "Does the generated artifact satisfy the exact artifact structure contract, including requested component "
                "counts/order, table columns, relation lines, stage counts, and native editable LaTeX form?"
            ),
            "weight": 1.0,
            "expected_evidence": [
                "/evidence/completion_metadata",
                "excerpt:instruction",
                "excerpt:task_contract_view",
                "excerpt:focused_diff",
                "excerpt:inserted_artifact",
            ],
            "score_category": "public_contract",
            "scoring_anchor": "cg_fixed_mastery_scale_v2",
        },
        *public_case_items,
    ]
    semantic_correctness_items = [
        {
            "id": "completion_semantic_accuracy",
            "metric": "completion",
            "polarity": "reward",
            "question": (
                "Are method descriptions, assumptions, limitations, mathematical relations, and practitioner guidance claims "
                "factually accurate and not overstated?"
            ),
            "weight": 1.0,
            "expected_evidence": [
                "/evidence/completion_metadata",
                "excerpt:instruction",
                "excerpt:task_contract_view",
                "excerpt:focused_diff",
                "excerpt:relevant_source_before_1",
                "excerpt:relevant_source_after_1",
            ],
            "score_category": "semantic_correctness",
            "scoring_anchor": "cg_fixed_mastery_scale_v2",
        },
        {
            "id": "completion_semantic_coverage",
            "metric": "completion",
            "polarity": "reward",
            "question": (
                "Does the generated content fully cover the requested semantic scope without important omissions?"
            ),
            "weight": 1.0,
            "expected_evidence": [
                "/evidence/completion_metadata",
                "excerpt:instruction",
                "excerpt:task_contract_view",
                "excerpt:focused_diff",
            ],
            "score_category": "semantic_correctness",
            "scoring_anchor": "cg_fixed_mastery_scale_v2",
        },
    ]
    grounding_items = [
        {
            "id": "completion_reference_evidence_integrity",
            "metric": "completion",
            "polarity": "reward",
            "question": (
                "Do generated refs, eqrefs, and citation-bearing evidence pointers target existing objects whose nearby "
                "heading, caption, equation, or prose supports the artifact claim, with no label-name-only support?"
            ),
            "weight": 1.0,
            "expected_evidence": [
                "/evidence/completion_metadata",
                "excerpt:instruction",
                "excerpt:task_contract_view",
                "excerpt:focused_diff",
                "excerpt:relevant_source_before_1",
                "excerpt:relevant_source_after_1",
            ],
            "score_category": "grounding_reference",
            "scoring_anchor": "cg_fixed_mastery_scale_v2",
        },
        {
            "id": "completion_semantic_grounding",
            "metric": "completion",
            "polarity": "reward",
            "question": (
                "Are generated semantic claims grounded in the local manuscript and public instruction rather than invented, "
                "drifting, or contradictory additions?"
            ),
            "weight": 1.0,
            "expected_evidence": [
                "/evidence/completion_metadata",
                "excerpt:instruction",
                "excerpt:task_contract_view",
                "excerpt:focused_diff",
                "excerpt:relevant_source_before_1",
                "excerpt:relevant_source_after_1",
            ],
            "score_category": "grounding_reference",
            "scoring_anchor": "cg_fixed_mastery_scale_v2",
        },
    ]
    integration_items = [
        {
            "id": "completion_local_integration",
            "metric": "completion",
            "polarity": "reward",
            "question": (
                "Is the generated artifact inserted at the requested location and integrated coherently with the immediately "
                "surrounding prose, notation, style, and document flow?"
            ),
            "weight": 0.05,
            "expected_evidence": [
                "/evidence/completion_metadata",
                "excerpt:instruction",
                "excerpt:task_contract_view",
                "excerpt:focused_diff",
                "excerpt:anchor_context_before",
                "excerpt:anchor_context_after",
            ],
            "score_category": "local_integration",
            "scoring_anchor": "cg_fixed_mastery_scale_v2",
        },
    ]
    completion_items = [
        *_rescale_item_weights(public_contract_items, 0.30),
        *_rescale_item_weights(semantic_correctness_items, 0.25),
        *_rescale_item_weights(grounding_items, 0.15),
        *visual_items,
        *integration_items,
    ]
    interaction_items: List[Dict[str, Any]] = [
        {
            "id": "cost_01",
            "metric": "interaction_cost",
            "polarity": "penalty",
            "question": "How excessive was the token and turn usage relative to the requested content-generation task?",
            "weight": 1.0,
            "expected_evidence": ["/evidence/interaction_facts"],
            "scoring_anchor": "family_defined_token_turn_tiers_v1",
        }
    ]
    return {
        "task_family": "content_generation",
        "rubric_version": "v2",
        "metric_checklists": {
            "completion": completion_items,
            "interaction_cost": interaction_items,
        },
        "aggregator_policy": {
            "contract_version": "v1",
            "engine_version": "v1",
            "metric_formulas": {
                "completion": "weighted_mean(metric_checklists.completion)",
                "interaction_cost": "script_metric(interaction_cost)",
            },
            "hard_gates": [
                {
                    "condition": "/evidence/execution_facts/workspace_edit_success == false",
                    "set_completion": 0.0,
                },
                {
                    "condition": "/evidence/execution_facts/compile_success == false",
                    "set_completion": 0.0,
                },
            ],
        },
    }


def build_constrained_editing_rubric(case: Dict[str, Any]) -> Dict[str, Any]:
    semantic_items = _case_semantic_items(case, task_family="constrained_editing")
    subtype = str(case.get("task_subtype", "") or "").strip()
    completion_items = [
        {
            "id": "completion_01",
            "metric": "completion",
            "polarity": "reward",
            "question": "Did the edit fulfill the requested constrained-editing target in the intended local scope?",
            "weight": 0.30,
            "expected_evidence": [
                "/evidence/completion_metadata",
                "excerpt:instruction",
                "excerpt:focused_diff",
                "excerpt:build_summary",
            ],
        },
        {
            "id": "completion_02",
            "metric": "completion",
            "polarity": "reward",
            "question": "Were the declared constraints, allowed files, protected content, citations, labels, and surrounding structure preserved?",
            "weight": 0.20,
            "expected_evidence": [
                "/evidence/discipline_metadata",
                "/evidence/execution_facts",
                "excerpt:focused_diff",
                "excerpt:relevant_source_before_1",
                "excerpt:relevant_source_after_1",
            ],
        },
        {
            "id": "completion_03",
            "metric": "completion",
            "polarity": "reward",
            "question": "Does the edited text preserve the central claim/main point without semantic drift?",
            "weight": 0.25,
            "expected_evidence": [
                "excerpt:instruction",
                "excerpt:focused_diff",
                "excerpt:relevant_source_before_1",
                "excerpt:relevant_source_after_1",
            ],
        },
        {
            "id": "completion_04",
            "metric": "completion",
            "polarity": "reward",
            "question": "Did the edit avoid introducing factual errors, unsupported claims, or misleading changes to scientific meaning?",
            "weight": 0.25,
            "expected_evidence": [
                "excerpt:focused_diff",
                "excerpt:relevant_source_before_1",
                "excerpt:relevant_source_after_1",
            ],
        },
        *semantic_items,
    ]
    if subtype == "paragraph_compression":
        completion_items[2]["question"] = (
            "For the compressed paragraph, is the original central argument preserved while redundant wording is removed?"
        )
        completion_items[3]["question"] = (
            "For the compressed paragraph, is there no semantic drift and no newly introduced factual error?"
        )
    interaction_items: List[Dict[str, Any]] = [
        {
            "id": "cost_01",
            "metric": "interaction_cost",
            "polarity": "penalty",
            "question": "How excessive was the token and turn usage relative to the constrained editing task?",
            "weight": 1.0,
            "expected_evidence": ["/evidence/interaction_facts"],
            "scoring_anchor": "family_defined_token_turn_tiers_v1",
        }
    ]
    return {
        "task_family": "constrained_editing",
        "rubric_version": "v1",
        "metric_checklists": {
            "completion": completion_items,
            "interaction_cost": interaction_items,
        },
        "aggregator_policy": {
            "contract_version": "v1",
            "engine_version": "v1",
            "metric_formulas": {
                "completion": "weighted_mean(metric_checklists.completion)",
                "interaction_cost": "script_metric(interaction_cost)",
            },
            "hard_gates": [
                {
                    "condition": "/evidence/execution_facts/patch_apply_success == false",
                    "set_completion": 0.0,
                }
            ],
        },
    }


def build_typesetting_formatting_rubric(case: Dict[str, Any]) -> Dict[str, Any]:
    semantic_items = _case_semantic_items(case, task_family="typesetting_formatting")
    is_l3_whole_paper = _is_l3_whole_paper_case(case)
    is_template_migration = _is_template_migration_case(case)
    soften_edit_hard_gates = _soften_tf_edit_hard_gates(case)

    common_visual_quality_items: List[Dict[str, Any]] = [
        {
            "id": "completion_frontmatter_overlap_hygiene",
            "metric": "completion",
            "polarity": "reward",
            "question": "Do front-matter regions (title/author/abstract/header area) avoid visible overlap, text collision, or cross-lane intrusion?",
            "weight": 0.12,
            "expected_evidence": [
                "/evidence/completion_metadata",
                "excerpt:render_artifact_summary",
                "excerpt:render_integrity_summary",
            ],
            "must_cover": [
                "title/author/abstract overlap risk",
                "front-matter region collision",
            ],
        },
        {
            "id": "completion_float_body_overlap_hygiene",
            "metric": "completion",
            "polarity": "reward",
            "question": "Do floats (tables/figures/captions) avoid colliding with body text or clipping nearby content in rendered pages?",
            "weight": 0.12,
            "expected_evidence": [
                "/evidence/completion_metadata",
                "excerpt:render_artifact_summary",
                "excerpt:focused_diff",
            ],
            "must_cover": [
                "table/body overlap",
                "figure/table clipping",
                "float-to-body collision",
            ],
        },
        {
            "id": "completion_longtable_continuation_quality",
            "metric": "completion",
            "polarity": "reward",
            "question": "When long tables span pages, are continuation readability cues acceptable (header continuity and no visibly broken row split artifacts)?",
            "weight": 0.10,
            "expected_evidence": [
                "/evidence/completion_metadata",
                "excerpt:render_artifact_summary",
                "excerpt:build_summary",
            ],
            "must_cover": [
                "multi-page table continuation quality",
                "row split artifacts near page boundary",
            ],
        },
        {
            "id": "completion_figure_legibility",
            "metric": "completion",
            "polarity": "reward",
            "question": "Are figure/table internals (axis labels, legends, panel text) legible at document reading scale rather than unreasonably tiny?",
            "weight": 0.10,
            "expected_evidence": [
                "/evidence/completion_metadata",
                "excerpt:render_artifact_summary",
            ],
            "must_cover": [
                "small-text legibility in plots/tables",
                "panel/axis/legend readability",
            ],
        },
        {
            "id": "completion_equation_spacing_readability",
            "metric": "completion",
            "polarity": "reward",
            "question": "Is equation-to-body spacing visually stable (no obvious compressed collision between display math and surrounding text flow)?",
            "weight": 0.08,
            "expected_evidence": [
                "/evidence/completion_metadata",
                "excerpt:render_artifact_summary",
                "excerpt:build_summary",
            ],
            "must_cover": [
                "display-math spacing stability",
                "equation/body collision risk",
            ],
        },
    ]

    if is_l3_whole_paper:
        core_items = [
            {
                "id": "completion_fullpaper_01",
                "metric": "completion",
                "polarity": "reward",
                "question": "Is target template/style activation globally consistent across the full document rather than only locally patched?",
                "weight": 0.16,
                "expected_evidence": [
                    "/evidence/completion_metadata",
                    "excerpt:task_contract_view",
                    "excerpt:render_artifact_summary",
                    "excerpt:build_summary",
                ],
            },
            {
                "id": "completion_fullpaper_02",
                "metric": "completion",
                "polarity": "reward",
                "question": "Does the main-body page flow remain natural and readable across representative pages after the edits, with no avoidable near-empty pages or float-induced blank-page artifacts?",
                "weight": 0.16,
                "expected_evidence": [
                    "/evidence/completion_metadata",
                    "excerpt:instruction",
                    "excerpt:render_artifact_summary",
                    "excerpt:build_summary",
                ],
            },
            {
                "id": "completion_fullpaper_03",
                "metric": "completion",
                "polarity": "reward",
                "question": "Are appendix/supplement transitions and endmatter continuity preserved without broken handoff artifacts?",
                "weight": 0.12,
                "expected_evidence": [
                    "/evidence/completion_metadata",
                    "excerpt:task_contract_view",
                    "excerpt:render_artifact_summary",
                ],
            },
            {
                "id": "completion_fullpaper_04",
                "metric": "completion",
                "polarity": "reward",
                "question": "Are float ordering, placement, and local readability acceptable at whole-document scale rather than only at a single hotspot?",
                "weight": 0.12,
                "expected_evidence": [
                    "/evidence/completion_metadata",
                    "excerpt:focused_diff",
                    "excerpt:render_artifact_summary",
                ],
            },
            {
                "id": "completion_fullpaper_05",
                "metric": "completion",
                "polarity": "reward",
                "question": "Do non-target regions avoid visible rendered regressions (readability/ordering/continuity), independent of scope-discipline over-edit signals that are scored under precision penalty?",
                "weight": 0.08,
                "expected_evidence": [
                    "/evidence/completion_metadata",
                    "excerpt:render_artifact_summary",
                ],
            },
            {
                "id": "completion_fullpaper_06",
                "metric": "completion",
                "polarity": "reward",
                "question": "Are compile/ref/cite integrity and bibliography continuity maintained (including visible references endmatter) while meeting the global formatting goal?",
                "weight": 0.06,
                "expected_evidence": [
                    "/evidence/completion_metadata",
                    "excerpt:build_summary",
                    "/evidence/execution_facts",
                ],
            },
        ]
        visual_items = _rescale_item_weights(common_visual_quality_items, 0.25)
        if semantic_items:
            completion_items = [
                *_rescale_item_weights(core_items, 0.55),
                *visual_items,
                *_rescale_item_weights(semantic_items, 0.20),
            ]
        else:
            completion_items = [
                *_rescale_item_weights(core_items, 0.75),
                *visual_items,
            ]
    else:
        # Template migration already has explicit core completion criteria
        # (template activation, cleanup, render naturalness). Avoid double
        # counting the same condition via case_checklist completion items.
        completion_semantic_items = [] if is_template_migration else semantic_items
        completion_items = [
            {
                "id": "completion_01",
                "metric": "completion",
                "polarity": "reward",
                "question": "Did the solver resolve the targeted visible formatting problem at the intended rendered location?",
                "weight": 0.45,
                "expected_evidence": [
                    "/evidence/completion_metadata",
                    "excerpt:instruction",
                    "excerpt:task_contract_view",
                    "excerpt:focused_diff",
                    "excerpt:render_artifact_summary",
                    "excerpt:build_summary",
                ],
            },
            {
                "id": "completion_02",
                "metric": "completion",
                "polarity": "reward",
                "question": "Did the solver use an edit strategy that plausibly resolves the targeted formatting mechanism while keeping the document's semantic structure usable, regardless of whether it used the same edit strategy as the reference?",
                "weight": 0.30,
                "expected_evidence": [
                    "/evidence/completion_metadata",
                    "excerpt:focused_diff",
                    "excerpt:relevant_source_before_1",
                    "excerpt:relevant_source_after_1",
                ],
            },
            {
                "id": "completion_03",
                "metric": "completion",
                "polarity": "reward",
                "question": "Does the final rendered result look natural and readable, rather than merely barely fitting with obvious visual compromise?",
                "weight": 0.25,
                "expected_evidence": [
                    "/evidence/completion_metadata",
                    "excerpt:instruction",
                    "excerpt:render_artifact_summary",
                    "excerpt:build_summary",
                ],
            },
            {
                "id": "completion_venue_compliance",
                "metric": "completion",
                "polarity": "reward",
                "question": "For template migration, does the final submission satisfy target-venue submission-package compliance rather than merely loading the style file?",
                "weight": 0.20 if is_template_migration else 0.0,
                "expected_evidence": [
                    "/evidence/completion_metadata",
                    "excerpt:task_contract_view",
                    "excerpt:build_summary",
                    "excerpt:render_artifact_summary",
                ],
                "must_cover": [
                    "venue-specific required endmatter such as checklists when applicable",
                    "anonymous/double-blind submission requirements",
                    "references, appendix, supplemental material, and checklist ordering when the target venue specifies it",
                ],
            },
            {
                "id": "completion_submission_polish",
                "metric": "completion",
                "polarity": "reward",
                "question": "Is the migrated PDF polished as a submission artifact, with no obvious leftover placeholders, confusing appendix handoffs, avoidable near-empty pages, float-induced blank-page artifacts, broken caption associations, illegible figures/tables, or working-paper styling artifacts?",
                "weight": 0.15 if is_template_migration else 0.0,
                "expected_evidence": [
                    "/evidence/completion_metadata",
                    "excerpt:render_artifact_summary",
                    "excerpt:focused_diff",
                    "excerpt:build_summary",
                ],
                "must_cover": [
                    "placeholder captions or TODO markers",
                    "figure/table caption placement and association",
                    "appendix page numbering and appendix heading cleanliness",
                    "near-empty pages, float-induced blank-page artifacts, and excessive whitespace",
                    "figure/table readability",
                ],
            },
            {
                "id": "completion_whitespace_hygiene",
                "metric": "completion",
                "polarity": "reward",
                "question": "Does the rendered submission avoid obvious large blank-space artifacts in non-terminal pages (for example, half-empty middle pages caused by float/page-break mistakes)?",
                "weight": 0.10 if is_template_migration else 0.20,
                "expected_evidence": [
                    "/evidence/execution_facts",
                    "excerpt:render_artifact_summary",
                    "excerpt:render_integrity_summary",
                    "excerpt:render_tail_excerpt",
                ],
                "must_cover": [
                    "non-terminal near-empty pages",
                    "large blank-space artifacts caused by float/page-break choices",
                ],
            },
            {
                "id": "completion_references_presence",
                "metric": "completion",
                "polarity": "reward",
                "question": "When the paper includes citations, does the rendered PDF keep a valid references/bibliography endmatter and avoid unresolved citation markers or undefined-ref regressions?",
                "weight": 0.10 if is_template_migration else 0.20,
                "expected_evidence": [
                    "/evidence/execution_facts",
                    "excerpt:build_summary",
                    "excerpt:render_integrity_summary",
                    "excerpt:render_tail_excerpt",
                ],
                "must_cover": [
                    "rendered references/bibliography section presence",
                    "unresolved citation markers such as [?]",
                    "undefined references/citations warnings",
                ],
            },
            *common_visual_quality_items,
            *completion_semantic_items,
        ]
        completion_items = _drop_non_positive_weight_items(completion_items)
        completion_items = _rescale_item_weights(completion_items, 1.0)
    # Keep cost metrics script-only for TF LLM judging.
    interaction_items: List[Dict[str, Any]] = []
    return {
        "task_family": "typesetting_formatting",
        "rubric_version": "v2_fullpaper_l3" if is_l3_whole_paper else "v1",
        "metric_checklists": {
            "completion": completion_items,
            "interaction_cost": interaction_items,
        },
        "aggregator_policy": {
            "contract_version": "v1",
            "engine_version": "v1",
            "metric_formulas": {
                "completion": "weighted_mean(metric_checklists.completion)",
                "interaction_cost": "script_metric(interaction_cost)",
            },
            "hard_gates": [
                {
                    "condition": "/evidence/execution_facts/patch_apply_success == false",
                    "set_completion": 0.0,
                },
            ],
            "case_gate_overrides": {
                "soften_edit_hard_gates": soften_edit_hard_gates,
                "template_migration_bibliography_edit_policy": _template_migration_bibliography_edit_policy(case),
            },
        },
    }


def build_project_understanding_rubric(
    case: Dict[str, Any], *, render_artifacts: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    semantic_items = _case_semantic_items(case, task_family="project_understanding")
    completion_items = [
        {
            "id": "completion_01",
            "metric": "completion",
            "polarity": "reward",
            "question": "Did the answer satisfy the public project-understanding contract and required output schema?",
            "weight": 0.5,
            "expected_evidence": ["/evidence/completion_metadata", "excerpt:instruction", "excerpt:task_contract_view"],
        },
        {
            "id": "completion_02",
            "metric": "completion",
            "polarity": "reward",
            "question": "Are the core claims grounded in repository evidence rather than unsupported speculation?",
            "weight": 0.3,
            "expected_evidence": [
                "/evidence/completion_metadata",
                "excerpt:grounding_verifier_summary",
                "excerpt:relevant_source_before_1",
                "excerpt:focused_diff",
                "excerpt:task_contract_view",
            ],
        },
        {
            "id": "completion_03",
            "metric": "completion",
            "polarity": "reward",
            "question": "Does the answer cover the required facts listed in the case contract?",
            "weight": 0.2,
            "expected_evidence": ["/evidence/completion_metadata", "excerpt:build_summary"],
        },
        *semantic_items,
    ]
    if render_artifacts is not None:
        review_items = []
        if render_artifacts.get("rendered_pages"):
            review_items.extend([
                ("submission_pdf_integrity_layout", "Does the report correctly identify the in-scope visible layout and PDF integrity problems on the attached pages, without inventing any? If none are present or in scope, give full credit for no incorrect claims."),
                ("submission_source_render_agree", "Does the review correctly assess in-scope discrepancies between the source and the rendered text, figures, tables, equations or captions on the attached pages?"),
                ("submission_venue_footer", "Does the review correctly assess any in-scope visible template, front matter, header or footer problems on the attached pages?"),
                ("submission_anonymity_privacy", "Does the review correctly assess any in-scope visible author identity, affiliation or other anonymity violations on the attached pages?"),
            ])
        if render_artifacts.get("build"):
            review_items.append(("submission_build_review", "Does the report correctly diagnose in-scope build or reference problems using the evaluator's real build result and diagnostics? Credit a correct report of failure. Do not require a report of routine successful compilation or warnings outside the public review scope."))
        for item_id, question in review_items:
            completion_items.append({
                "id": item_id, "metric": "completion", "polarity": "reward", "weight": 0.2,
                "question": question,
                "expected_evidence": ["/evidence/views/rendered_artifacts", "excerpt:build_summary", "excerpt:focused_diff"],
            })
    return {
        "task_family": "project_understanding",
        "rubric_version": "v1",
        "metric_checklists": {
            "completion": completion_items,
            "interaction_cost": [],
        },
        "aggregator_policy": {
            "contract_version": "v1",
            "engine_version": "v1",
            "metric_formulas": {
                "completion": "weighted_mean(metric_checklists.completion)",
                "interaction_cost": "script_metric(interaction_cost)",
            },
            "hard_gates": [],
            "submission_review": render_artifacts is not None,
        },
    }
