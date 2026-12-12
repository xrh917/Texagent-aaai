"""
Base Judge Class and Interfaces
================================
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from enum import Enum


class JudgeModel(str, Enum):
    """Supported LLM models for judging."""

    # Claude models
    CLAUDE_SONNET = "claude-3-5-sonnet-20241022"
    CLAUDE_OPUS = "claude-3-opus-20240229"

    # OpenAI models
    GPT4O = "gpt-4o-2024-08-06"
    GPT4O_MINI = "gpt-4o-mini-2024-07-18"

    # Local models (for future support)
    LLAMA_3_70B = "llama-3-70b-instruct"


@dataclass
class JudgeResult:
    """
    Result from an LLM judge evaluation.

    Attributes:
        overall_score: Overall quality score [0, 1]
        dimension_scores: Individual dimension scores
        reasoning: Judge's reasoning/explanation
        raw_response: Raw API response
        model: Model used for judging
        latency_ms: Evaluation latency in milliseconds
    """

    overall_score: float
    dimension_scores: Dict[str, float]
    reasoning: str
    raw_response: Optional[str] = None
    model: Optional[str] = None
    latency_ms: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "overall_score": self.overall_score,
            "dimension_scores": self.dimension_scores,
            "reasoning": self.reasoning,
            "raw_response": self.raw_response,
            "model": self.model,
            "latency_ms": self.latency_ms,
            "metadata": self.metadata,
        }


class BaseJudge(ABC):
    """
    Abstract base class for LLM-based judges.

    All judges should inherit from this class and implement the
    _build_prompt and _parse_response methods.
    """

    def __init__(
        self,
        model: str = JudgeModel.GPT4O_MINI,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        timeout: int = 60,
        retry_attempts: int = 3,
    ):
        """
        Initialize the judge.

        Args:
            model: Model identifier (default: Claude Sonnet)
            api_key: API key (if None, reads from environment)
            api_base: Custom API base URL
            temperature: Sampling temperature (0.0 for deterministic)
            max_tokens: Maximum tokens in response
            timeout: Request timeout in seconds
            retry_attempts: Number of retries on failure
        """
        from .api_client import APIClient

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.retry_attempts = retry_attempts

        self.client = APIClient(
            model=model,
            api_key=api_key,
            api_base=api_base,
            timeout=timeout,
        )

    @abstractmethod
    def _build_prompt(self, **kwargs) -> str:
        """
        Build the evaluation prompt.

        Args:
            **kwargs: Task-specific inputs (e.g., generated_content,
                     task_description, reference_answer)

        Returns:
            Formatted prompt string
        """
        pass

    @abstractmethod
    def _parse_response(self, response: str) -> JudgeResult:
        """
        Parse the LLM response into a JudgeResult.

        Args:
            response: Raw response text from LLM

        Returns:
            JudgeResult with scores and reasoning
        """
        pass

    @abstractmethod
    def get_required_fields(self) -> List[str]:
        """
        Return list of required field names for evaluate().

        Example:
            ["task_description", "generated_content", "reference_answer"]
        """
        pass

    def evaluate(self, **kwargs) -> JudgeResult:
        """
        Evaluate a task using LLM judge.

        Args:
            **kwargs: Task-specific inputs (must include all fields from
                     get_required_fields())

        Returns:
            JudgeResult with scores and reasoning

        Raises:
            ValueError: If required fields are missing
        """
        # Validate required fields
        required = self.get_required_fields()
        missing = [field for field in required if field not in kwargs]
        if missing:
            raise ValueError(f"Missing required fields: {missing}")

        # Build prompt and call API
        prompt = self._build_prompt(**kwargs)

        import time

        start_time = time.time()
        response = self.client.call(
            prompt=prompt,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            retry_attempts=self.retry_attempts,
        )
        latency_ms = int((time.time() - start_time) * 1000)

        # Parse response
        result = self._parse_response(response)
        result.model = self.model
        result.latency_ms = latency_ms
        result.raw_response = response

        return result

    def evaluate_batch(
        self, batch: List[Dict[str, Any]], parallel: bool = True
    ) -> List[JudgeResult]:
        """
        Evaluate multiple tasks in batch.

        Args:
            batch: List of dictionaries, each containing the required fields
            parallel: Whether to run evaluations in parallel (requires API support)

        Returns:
            List of JudgeResult objects
        """
        if parallel:
            # Use concurrent.futures for parallel API calls
            from concurrent.futures import ThreadPoolExecutor, as_completed

            results = [None] * len(batch)

            with ThreadPoolExecutor(max_workers=5) as executor:
                future_to_idx = {
                    executor.submit(self.evaluate, **item): idx
                    for idx, item in enumerate(batch)
                }

                for future in as_completed(future_to_idx):
                    idx = future_to_idx[future]
                    try:
                        results[idx] = future.result()
                    except Exception as e:
                        # Create a failure result
                        results[idx] = JudgeResult(
                            overall_score=0.0,
                            dimension_scores={},
                            reasoning=f"Evaluation failed: {str(e)}",
                            metadata={"error": str(e)},
                        )

            return results
        else:
            return [self.evaluate(**item) for item in batch]


class WeightedJudge(BaseJudge):
    """
    A judge that combines multiple dimension scores into an overall score
    using predefined weights.

    Subclasses should define the WEIGHTS class attribute.
    """

    WEIGHTS: Dict[str, float] = {}

    def _compute_overall_score(self, dimension_scores: Dict[str, float]) -> float:
        """
        Compute overall score from dimension scores using weights.

        Args:
            dimension_scores: Dictionary of dimension -> score

        Returns:
            Weighted overall score
        """
        total_weight = sum(self.WEIGHTS.values())
        if total_weight == 0:
            return 0.0

        weighted_sum = sum(
            self.WEIGHTS.get(dim, 0.0) * dimension_scores.get(dim, 0.0)
            for dim in dimension_scores
        )
        return weighted_sum / total_weight
