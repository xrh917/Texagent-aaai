"""
Semantic Correctness LLM Judge
================================

Evaluates semantic correctness for Constrained Editing tasks.
Assesses whether edits preserve meaning while satisfying constraints.
"""

import json
import re
from typing import Dict, Any, Optional
from .base import WeightedJudge, JudgeResult
from .prompts import SEMANTIC_CORRECTNESS_PROMPT


class SemanticCorrectnessJudge(WeightedJudge):
    """
    Judge for semantic correctness in Constrained Editing tasks.

    Evaluates:
    - Meaning preservation
    - Constraint satisfaction
    - Local coherence
    """

    WEIGHTS = {
        "meaning_preservation": 0.40,
        "constraint_satisfaction": 0.35,
        "local_coherence": 0.25,
    }

    def __init__(
        self,
        model: str = "gpt-4o-mini-2024-07-18",
        **kwargs
    ):
        """Initialize Semantic Correctness Judge."""
        super().__init__(model=model, **kwargs)

    def get_required_fields(self) -> list:
        """Return required fields for evaluate()."""
        return [
            "task_description",
            "original_content",
            "edited_content",
            "constraints",
        ]

    def _build_prompt(self, **kwargs) -> str:
        """Build evaluation prompt for semantic correctness."""
        task_description = kwargs["task_description"]
        original_content = kwargs["original_content"]
        edited_content = kwargs["edited_content"]
        constraints = kwargs["constraints"]

        # Format constraints list
        if isinstance(constraints, list):
            constraints_str = "\n".join(f"- {c}" for c in constraints)
        else:
            constraints_str = str(constraints)

        prompt = SEMANTIC_CORRECTNESS_PROMPT.format(
            task_description=task_description,
            original_content=original_content,
            edited_content=edited_content,
            constraints=constraints_str,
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
