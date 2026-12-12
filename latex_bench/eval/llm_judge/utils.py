"""
Utility Functions for LLM Judge
================================
"""

import json
import os
from typing import Dict, Any, List, Optional
from pathlib import Path


def save_judge_results(
    results: List[Dict[str, Any]],
    output_path: str,
    format: str = "json"
):
    """
    Save judge results to file.

    Args:
        results: List of judge result dictionaries
        output_path: Path to save results
        format: Output format ('json' or 'jsonl')
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if format == "json":
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
    elif format == "jsonl":
        with open(output_path, "w", encoding="utf-8") as f:
            for result in results:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
    else:
        raise ValueError(f"Unsupported format: {format}")


def load_judge_results(input_path: str) -> List[Dict[str, Any]]:
    """
    Load judge results from file.

    Args:
        input_path: Path to results file (JSON or JSONL)

    Returns:
        List of judge result dictionaries
    """
    input_path = Path(input_path)

    if input_path.suffix == ".jsonl":
        results = []
        with open(input_path, "r", encoding="utf-8") as f:
            for line in f:
                results.append(json.loads(line))
        return results
    else:  # JSON
        with open(input_path, "r", encoding="utf-8") as f:
            return json.load(f)


def compute_aggregate_scores(
    results: List[Dict[str, Any]]
) -> Dict[str, float]:
    """
    Compute aggregate statistics from judge results.

    Args:
        results: List of judge result dictionaries

    Returns:
        Dictionary with aggregate statistics
    """
    if not results:
        return {}

    overall_scores = [r.get("overall_score", 0) for r in results if "overall_score" in r]

    if not overall_scores:
        return {}

    aggregates = {
        "mean": sum(overall_scores) / len(overall_scores),
        "min": min(overall_scores),
        "max": max(overall_scores),
        "count": len(overall_scores),
    }

    # Compute dimension aggregates
    dimension_scores = {}
    for result in results:
        for dim, score in result.get("dimension_scores", {}).items():
            if dim not in dimension_scores:
                dimension_scores[dim] = []
            dimension_scores[dim].append(score)

    for dim, scores in dimension_scores.items():
        aggregates[f"{dim}_mean"] = sum(scores) / len(scores)

    return aggregates


def filter_results_by_case(
    results: List[Dict[str, Any]],
    case_ids: List[str]
) -> List[Dict[str, Any]]:
    """
    Filter results by case IDs.

    Args:
        results: List of judge result dictionaries
        case_ids: List of case IDs to keep

    Returns:
        Filtered list of results
    """
    case_set = set(case_ids)
    return [
        r for r in results
        if r.get("metadata", {}).get("case_id") in case_set
    ]


def format_judge_result_for_table(
    result: Dict[str, Any],
    dimensions: Optional[List[str]] = None
) -> str:
    """
    Format a judge result for table display.

    Args:
        result: Judge result dictionary
        dimensions: List of dimensions to include (default: all)

    Returns:
        Formatted string
    """
    overall = result.get("overall_score", 0.0)
    dims = result.get("dimension_scores", {})

    if dimensions is None:
        dimensions = list(dims.keys())

    dim_strs = [f"{dim}: {dims.get(dim, 0.0):.2f}" for dim in dimensions]

    return f"Overall: {overall:.2f} | " + " | ".join(dim_strs)


class JudgeCache:
    """
    Simple cache for judge results to avoid redundant API calls.
    """

    def __init__(self, cache_dir: str = "/tmp/llm_judge_cache"):
        """
        Initialize cache.

        Args:
            cache_dir: Directory to store cache files
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_cache_key(self, **kwargs) -> str:
        """Generate cache key from inputs."""
        import hashlib
        key_str = json.dumps(kwargs, sort_keys=True)
        return hashlib.md5(key_str.encode()).hexdigest()

    def get(self, **kwargs) -> Optional[Dict[str, Any]]:
        """
        Get cached result if available.

        Args:
            **kwargs: Input parameters

        Returns:
            Cached result or None
        """
        cache_key = self._get_cache_key(**kwargs)
        cache_file = self.cache_dir / f"{cache_key}.json"

        if cache_file.exists():
            with open(cache_file, "r") as f:
                return json.load(f)
        return None

    def set(self, result: Dict[str, Any], **kwargs):
        """
        Cache a result.

        Args:
            result: Result to cache
            **kwargs: Input parameters (used for cache key)
        """
        cache_key = self._get_cache_key(**kwargs)
        cache_file = self.cache_dir / f"{cache_key}.json"

        with open(cache_file, "w") as f:
            json.dump(result, f, indent=2)


def estimate_cost(
    num_cases: int,
    model: str = "claude-3-5-sonnet-20241022",
    avg_input_tokens: int = 1000,
    avg_output_tokens: int = 200,
) -> Dict[str, Any]:
    """
    Estimate cost for LLM judge evaluation.

    Args:
        num_cases: Number of cases to evaluate
        model: Model identifier
        avg_input_tokens: Average input tokens per case
        avg_output_tokens: Average output tokens per case

    Returns:
        Dictionary with cost estimates
    """
    # Pricing (as of 2024)
    PRICING = {
        "claude-3-5-sonnet-20241022": {
            "input_price_per_1m": 3.0,
            "output_price_per_1m": 15.0,
        },
        "claude-3-opus-20240229": {
            "input_price_per_1m": 15.0,
            "output_price_per_1m": 75.0,
        },
        "gpt-4o-2024-08-06": {
            "input_price_per_1m": 2.5,
            "output_price_per_1m": 10.0,
        },
        "gpt-4o-mini-2024-07-18": {
            "input_price_per_1m": 0.15,
            "output_price_per_1m": 0.60,
        },
    }

    if model not in PRICING:
        raise ValueError(f"Unknown model: {model}")

    pricing = PRICING[model]

    total_input_tokens = num_cases * avg_input_tokens
    total_output_tokens = num_cases * avg_output_tokens

    input_cost = (total_input_tokens / 1_000_000) * pricing["input_price_per_1m"]
    output_cost = (total_output_tokens / 1_000_000) * pricing["output_price_per_1m"]
    total_cost = input_cost + output_cost

    return {
        "model": model,
        "num_cases": num_cases,
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
        "input_cost": round(input_cost, 2),
        "output_cost": round(output_cost, 2),
        "total_cost": round(total_cost, 2),
    }
