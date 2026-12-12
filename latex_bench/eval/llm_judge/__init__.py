"""
LLM Judge Module for TexAgent Benchmark
========================================

This module provides LLM-based evaluation for dimensions that cannot be assessed
through rule-based checks, such as:

- Content quality (mathematical correctness, writing quality)
- Semantic correctness in constrained editing
- Answer quality in project understanding tasks

Usage:
    from eval.llm_judge import ContentGenerationJudge, ConstrainedEditingJudge

    judge = ContentGenerationJudge(model="claude-3-5-sonnet-20241022")
    score = judge.evaluate(
        task_description="Add a new theorem...",
        generated_content="\\begin{theorem}...",
        reference_answer="\\begin{theorem}..."
    )
"""

from .base import BaseJudge, JudgeResult
from .content_generation import ContentGenerationJudge
from .semantic_correctness import SemanticCorrectnessJudge
from .answer_quality import AnswerQualityJudge
from .api_client import APIClient

__all__ = [
    "BaseJudge",
    "JudgeResult",
    "ContentGenerationJudge",
    "SemanticCorrectnessJudge",
    "AnswerQualityJudge",
    "APIClient",
]

__version__ = "1.0.0"
