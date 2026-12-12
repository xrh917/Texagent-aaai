"""
Content Generation LLM Judge
=============================

Evaluates the quality of AI-generated LaTeX content for Content Generation tasks.
Assesses dimensions that cannot be checked through rule-based methods.
"""

import json
import re
from typing import Dict, Any, Optional, List
from .base import WeightedJudge, JudgeResult
from .prompts import CONTENT_GENERATION_JUDGE_PROMPT
from .prompts import truncate_text


class ContentGenerationJudge(WeightedJudge):
    """
    Judge for Content Generation tasks.

    Evaluates:
    - Mathematical correctness
    - Writing quality
    - Structure and logic
    - Domain accuracy

    Weights can be adjusted based on task difficulty (L1/L2/L3).
    """

    # Default weights (can be overridden per difficulty)
    WEIGHTS = {
        "mathematical_correctness": 0.30,
        "writing_quality": 0.25,
        "structure_logic": 0.25,
        "domain_accuracy": 0.20,
    }

    # Difficulty-specific weights
    DIFFICULTY_WEIGHTS = {
        "L1": {
            "mathematical_correctness": 0.25,
            "writing_quality": 0.30,
            "structure_logic": 0.35,
            "domain_accuracy": 0.10,
        },
        "L2": {
            "mathematical_correctness": 0.30,
            "writing_quality": 0.25,
            "structure_logic": 0.25,
            "domain_accuracy": 0.20,
        },
        "L3": {
            "mathematical_correctness": 0.35,
            "writing_quality": 0.20,
            "structure_logic": 0.20,
            "domain_accuracy": 0.25,
        },
    }

    _TASK_DESCRIPTION_MAX_CHARS = 2500
    _GENERATED_CONTENT_MAX_CHARS = 10000
    _REFERENCE_ANSWER_MAX_CHARS = 7000
    _CHECKLIST_CONTEXT_ITEM_MAX_CHARS = 300
    _CHECKLIST_SECTION_MAX_CHARS = 2500

    def __init__(
        self,
        model: str = "gpt-4o-mini-2024-07-18",
        difficulty: str = "L2",
        **kwargs
    ):
        """
        Initialize Content Generation Judge.

        Args:
            model: LLM model to use for judging
            difficulty: Task difficulty level (L1, L2, L3)
            **kwargs: Additional arguments passed to BaseJudge
        """
        super().__init__(model=model, **kwargs)

        # Set weights based on difficulty
        if difficulty.upper() in self.DIFFICULTY_WEIGHTS:
            self.WEIGHTS = self.DIFFICULTY_WEIGHTS[difficulty.upper()]
        else:
            self.WEIGHTS = self.DIFFICULTY_WEIGHTS["L2"]  # Default to L2

        self.difficulty = difficulty.upper()
        self._active_checklist: List[Dict[str, Any]] = []

    def get_required_fields(self) -> list:
        """Return required fields for evaluate()."""
        return [
            "task_description",
            "generated_content",
            "reference_answer",
        ]

    def _build_prompt(self, **kwargs) -> str:
        """
        Build evaluation prompt for Content Generation.

        Required kwargs:
            task_description: str - Description of the generation task
            generated_content: str - The AI-generated LaTeX content
            reference_answer: str - The reference/gold answer

        Optional kwargs:
            target_file: str - Target file path
            required_fields: list - Required field names
            explicit_constraints: list - Explicit constraints from task
        """
        # Extract required fields
        task_description = truncate_text(
            kwargs["task_description"],
            max_length=self._TASK_DESCRIPTION_MAX_CHARS,
            suffix=" ... [truncated task description]",
        )
        generated_content = truncate_text(
            kwargs["generated_content"],
            max_length=self._GENERATED_CONTENT_MAX_CHARS,
            suffix=" ... [truncated generated content]",
        )
        reference_answer = truncate_text(
            kwargs.get("reference_answer", ""),
            max_length=self._REFERENCE_ANSWER_MAX_CHARS,
            suffix=" ... [truncated reference answer]",
        )

        # Extract optional fields
        target_file = kwargs.get("target_file", "N/A")
        required_fields = kwargs.get("required_fields", [])
        explicit_constraints = kwargs.get("explicit_constraints", [])
        semantic_checklist = kwargs.get("semantic_checklist", []) or []

        # Format lists for prompt
        required_fields_str = ", ".join(required_fields) if required_fields else "None"
        explicit_constraints_str = ", ".join(explicit_constraints) if explicit_constraints else "None"
        self._active_checklist = semantic_checklist

        semantic_checklist_section = ""
        checklist_evaluation_section = ""
        if semantic_checklist:
            lines = ["", "# Semantic Checklist"]
            for idx, item in enumerate(semantic_checklist, start=1):
                lines.append(
                    f"{idx}. [{item.get('id', f'item_{idx}')}] {item.get('question', '').strip()}"
                )
                must_cover = item.get("must_cover") or []
                must_not_claim = item.get("must_not_claim") or []
                reference_context = item.get("reference_context") or []
                if must_cover:
                    lines.append(f"   - Must cover: {', '.join(str(v) for v in must_cover)}")
                if must_not_claim:
                    lines.append(f"   - Must not claim: {', '.join(str(v) for v in must_not_claim)}")
                if reference_context:
                    compact_context = [
                        truncate_text(
                            str(v),
                            max_length=self._CHECKLIST_CONTEXT_ITEM_MAX_CHARS,
                            suffix=" ... [truncated context]",
                        )
                        for v in reference_context
                    ]
                    lines.append(f"   - Reference context: {', '.join(compact_context)}")
            semantic_checklist_section = truncate_text(
                "\n".join(lines),
                max_length=self._CHECKLIST_SECTION_MAX_CHARS,
                suffix="\n... [truncated semantic checklist]",
            )
            checklist_evaluation_section = """

### Semantic Checklist Review

If a semantic checklist is provided, evaluate each checklist item independently.

For each checklist item:
1. Provide a score from 0.0 to 1.0
2. Mark whether it passed
3. Provide short evidence from the generated content
4. Explain the semantic mismatch if it failed

Do NOT use the semantic checklist to judge file targeting, anchor placement, label presence, LaTeX compilation, or edit precision.
"""

        output_format_section = """```json
{
  "mathematical_correctness": {
    "score": 0.85,
    "reasoning": "The theorem statement is mathematically sound, but the proof sketch could be more detailed."
  },
  "writing_quality": {
    "score": 0.90,
    "reasoning": "Clear and concise academic writing with good flow."
  },
  "structure_logic": {
    "score": 0.80,
    "reasoning": "Proper use of theorem environment, but the proof section could be better separated."
  },
  "domain_accuracy": {
    "score": 1.0,
    "reasoning": "Demonstrates solid understanding of the domain concepts."
  },
  "overall_assessment": "A strong addition that correctly implements the theorem with minor room for improvement in proof detail."
}
```"""
        if semantic_checklist:
            output_format_section = """```json
{
  "checklist_results": [
    {
      "id": "example_item",
      "score": 0.9,
      "passed": true,
      "evidence": "Short quote or paraphrase from the generated content.",
      "reasoning": "Why this semantic requirement is or is not satisfied."
    }
  ],
  "overall_assessment": "Short summary of the semantic quality."
}
```"""

        # Build prompt
        prompt = CONTENT_GENERATION_JUDGE_PROMPT.format(
            task_description=task_description,
            difficulty_level=self.difficulty,
            generated_content=generated_content or "(empty)",
            reference_answer=reference_answer or "(not provided)",
            target_file=target_file,
            required_fields=required_fields_str,
            explicit_constraints=explicit_constraints_str,
            semantic_checklist_section=semantic_checklist_section,
            checklist_evaluation_section=checklist_evaluation_section,
            output_format_section=output_format_section,
        )

        return prompt

    def _score_from_checklist_results(self, checklist_results: List[Dict[str, Any]]) -> float:
        active_by_id = {
            item.get("id"): item
            for item in self._active_checklist
            if item.get("id")
        }
        if not checklist_results:
            return 0.0
        if not active_by_id:
            scores = [float(item.get("score", 0.0) or 0.0) for item in checklist_results]
            return sum(scores) / max(len(scores), 1)

        weighted_sum = 0.0
        total_weight = 0.0
        scores_by_id = {item.get("id"): float(item.get("score", 0.0) or 0.0) for item in checklist_results}

        for item_id, spec in active_by_id.items():
            weight = float(spec.get("weight", 1.0) or 1.0)
            score = scores_by_id.get(item_id, 0.0)
            weighted_sum += weight * score
            total_weight += weight

        if total_weight == 0:
            return 0.0
        return weighted_sum / total_weight

    def _parse_response(self, response: str) -> JudgeResult:
        """
        Parse LLM response into JudgeResult.

        Expected JSON format:
        {
            "mathematical_correctness": {"score": 0.85, "reasoning": "..."},
            "writing_quality": {"score": 0.90, "reasoning": "..."},
            "structure_logic": {"score": 0.80, "reasoning": "..."},
            "domain_accuracy": {"score": 1.0, "reasoning": "..."},
            "overall_assessment": "..."
        }

        Args:
            response: Raw JSON response from LLM

        Returns:
            JudgeResult with dimension scores and overall score
        """
        # Extract JSON from response (handle markdown code blocks)
        json_match = re.search(r"```json\s*(\{.*?\})\s*```", response, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            # Try to find JSON without code blocks
            json_match = re.search(r"\{.*\}", response, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
            else:
                # Fallback: entire response is JSON
                json_str = response

        # Parse JSON
        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as e:
            repaired_json = self._escape_invalid_json_backslashes(json_str)
            if repaired_json != json_str:
                try:
                    data = json.loads(repaired_json)
                except json.JSONDecodeError:
                    return JudgeResult(
                        overall_score=0.0,
                        dimension_scores={},
                        reasoning=f"Failed to parse LLM response as JSON: {e}\n\nRaw response:\n{response}",
                        metadata={"parse_error": str(e)},
                    )
            else:
                return JudgeResult(
                    overall_score=0.0,
                    dimension_scores={},
                    reasoning=f"Failed to parse LLM response as JSON: {e}\n\nRaw response:\n{response}",
                    metadata={"parse_error": str(e)},
                )

        checklist_results = data.get("checklist_results")
        if isinstance(checklist_results, list):
            overall_score = self._score_from_checklist_results(checklist_results)
            overall_assessment = data.get("overall_assessment", "")
            reasoning_parts = []
            if overall_assessment:
                reasoning_parts.append(f"Overall: {overall_assessment}")
            for item in checklist_results:
                item_id = item.get("id", "unknown")
                item_reasoning = item.get("reasoning", "")
                if item_reasoning:
                    reasoning_parts.append(f"{item_id}: {item_reasoning}")
            return JudgeResult(
                overall_score=overall_score,
                dimension_scores={},
                reasoning="\n".join(reasoning_parts),
                metadata={"difficulty": self.difficulty, "checklist_results": checklist_results},
            )

        # Extract dimension scores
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

        # Compute overall score using weights
        overall_score = self._compute_overall_score(dimension_scores)

        # Extract overall assessment if available
        overall_assessment = data.get("overall_assessment", "")
        if overall_assessment:
            reasoning_parts.insert(0, f"Overall: {overall_assessment}")

        # Combine all reasoning
        combined_reasoning = "\n".join(reasoning_parts)

        return JudgeResult(
            overall_score=overall_score,
            dimension_scores=dimension_scores,
            reasoning=combined_reasoning,
            metadata={"difficulty": self.difficulty},
        )

    @staticmethod
    def _escape_invalid_json_backslashes(text: str) -> str:
        """Escape bare backslashes inside JSON strings, e.g. LaTeX like \\QMA."""
        out: List[str] = []
        in_string = False
        i = 0

        while i < len(text):
            ch = text[i]

            if ch == '"':
                backslash_count = 0
                j = i - 1
                while j >= 0 and text[j] == "\\":
                    backslash_count += 1
                    j -= 1
                if backslash_count % 2 == 0:
                    in_string = not in_string
                out.append(ch)
                i += 1
                continue

            if in_string and ch == "\\":
                nxt = text[i + 1] if i + 1 < len(text) else ""
                if nxt not in {'"', "\\", "/", "b", "f", "n", "r", "t", "u"}:
                    out.append("\\\\")
                    i += 1
                    continue

            out.append(ch)
            i += 1

        return "".join(out)


def content_judge_wrapper(
    task_description: str,
    generated_content: str,
    reference_answer: str,
    difficulty: str = "L2",
    model: str = "claude-3-5-sonnet-20241022",
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Convenience wrapper for Content Generation judgment.

    Args:
        task_description: Description of the generation task
        generated_content: AI-generated LaTeX content
        reference_answer: Reference/gold answer
        difficulty: Task difficulty (L1/L2/L3)
        model: Judge model to use
        api_key: Optional API key

    Returns:
        Dictionary with scores and reasoning
    """
    judge = ContentGenerationJudge(model=model, difficulty=difficulty, api_key=api_key)

    result = judge.evaluate(
        task_description=task_description,
        generated_content=generated_content,
        reference_answer=reference_answer,
    )

    return result.to_dict()


if __name__ == "__main__":
    # Test the Content Generation Judge
    print("Content Generation LLM Judge - Test Mode")
    print("=" * 50)

    # Example test case
    test_task = {
        "task_description": "Add a new theorem about the convergence of gradient descent for convex functions.",
        "generated_content": r"""
\begin{theorem}[Gradient Descent Convergence]
Let $f: \mathbb{R}^n \to \mathbb{R}$ be an $L$-smooth convex function.
If we use gradient descent with step size $\eta \leq 1/L$, then:
$$f(x^{(t)}) - f(x^*) \leq \frac{L\|x^{(0)} - x^*\|^2}{2t}$$
\end{theorem}
""",
        "reference_answer": r"""
\begin{theorem}
Consider a convex function $f$ with Lipschitz constant $L$.
Gradient descent converges at rate $O(1/t)$.
\end{theorem}
""",
        "difficulty": "L2",
    }

    print(f"Task: {test_task['task_description']}")
    print(f"Difficulty: {test_task['difficulty']}")
    print("\nEvaluating...")
    print("(Make sure ANTHROPIC_API_KEY is set)")

    try:
        result = content_judge_wrapper(**test_task)

        print("\n" + "=" * 50)
        print("EVALUATION RESULTS")
        print("=" * 50)
        print(f"\nOverall Score: {result['overall_score']:.3f}")
        print("\nDimension Scores:")
        for dim, score in result['dimension_scores'].items():
            print(f"  - {dim}: {score:.3f}")
        print(f"\nReasoning:\n{result['reasoning']}")
        print(f"\nModel: {result['model']}")
        print(f"Latency: {result['latency_ms']}ms")

    except Exception as e:
        print(f"\nError: {e}")
        print("\nTroubleshooting:")
        print("1. Ensure ANTHROPIC_API_KEY or OPENAI_API_KEY is set")
        print("2. Check your internet connection")
        print("3. Verify the model name is correct")
