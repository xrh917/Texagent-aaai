"""
Answer Quality LLM Judge
=========================

Evaluates answer quality for Project Understanding tasks.
Assesses correctness, completeness, evidence, and clarity.
"""

import json
import re
from typing import Dict, Any, Optional
from .base import WeightedJudge, JudgeResult
from .prompts import ANSWER_QUALITY_PROMPT


class AnswerQualityJudge(WeightedJudge):
    """
    Judge for answer quality in Project Understanding tasks.

    Evaluates:
    - Correctness
    - Completeness
    - Evidence-based support
    - Clarity
    """

    WEIGHTS = {
        "correctness": 0.35,
        "completeness": 0.25,
        "evidence_based": 0.25,
        "clarity": 0.15,
    }

    def __init__(
        self,
        model: str = "gpt-4o-mini-2024-07-18",
        **kwargs
    ):
        """Initialize Answer Quality Judge."""
        super().__init__(model=model, **kwargs)

    def get_required_fields(self) -> list:
        """Return required fields for evaluate()."""
        return [
            "question",
            "answer",
            "project_context",
        ]

    def _build_prompt(self, **kwargs) -> str:
        """Build evaluation prompt for answer quality."""
        question = kwargs["question"]
        answer = kwargs["answer"]
        project_context = kwargs["project_context"]

        prompt = ANSWER_QUALITY_PROMPT.format(
            question=question,
            answer=answer,
            project_context=project_context,
        )

        return prompt

    def _parse_response(self, response: str) -> JudgeResult:
        """Parse LLM response into JudgeResult."""
        # Extract JSON
        json_match = re.search(r"```json\s*(\{.*?\})\s*```", response, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            json_match = re.search(r"\{.*\}", response, re.DOTALL)
            json_str = json_match.group(0) if json_match else response

        # Parse JSON
        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as e:
            return JudgeResult(
                overall_score=0.0,
                dimension_scores={},
                reasoning=f"Failed to parse LLM response: {e}",
                metadata={"parse_error": str(e)},
            )

        # Extract scores
        dimension_scores = {}
        reasoning_parts = []

        for dimension in self.WEIGHTS.keys():
            if dimension in data and isinstance(data[dimension], dict):
                dimension_scores[dimension] = float(data[dimension].get("score", 0.0))
                reasoning = data[dimension].get("reasoning", "")
                if reasoning:
                    reasoning_parts.append(f"{dimension}: {reasoning}")
            else:
                dimension_scores[dimension] = 0.0

        overall_score = self._compute_overall_score(dimension_scores)
        combined_reasoning = "\n".join(reasoning_parts)

        return JudgeResult(
            overall_score=overall_score,
            dimension_scores=dimension_scores,
            reasoning=combined_reasoning,
        )
