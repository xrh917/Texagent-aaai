"""
Integration Example: LLM Judge with Content Generation Evaluator
================================================================

This example demonstrates how to integrate the LLM Judge into the existing
Content Generation evaluator.

Usage:
    python integration_example.py \\
        --cases /path/to/all_cases.jsonl \\
        --predictions /path/to/predictions.json \\
        --output /path/to/results.json \\
        [--use-llm-judge] \\
        [--llm-model claude-3-5-sonnet-20241022]
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Any, List
from eval.llm_judge import ContentGenerationJudge
from eval.llm_judge.utils import save_judge_results, estimate_cost

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_cases(cases_path: str) -> List[Dict[str, Any]]:
    """Load cases from JSONL file."""
    cases = []
    with open(cases_path, "r") as f:
        for line in f:
            cases.append(json.loads(line))
    return cases


def load_predictions(predictions_path: str) -> Dict[str, Any]:
    """Load predictions from JSON file."""
    with open(predictions_path, "r") as f:
        return json.load(f)


def extract_evaluation_data(case: Dict[str, Any], prediction: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract relevant data for LLM Judge evaluation from case and prediction.

    Args:
        case: Case specification
        prediction: Model prediction

    Returns:
        Dictionary with fields required by ContentGenerationJudge
    """
    return {
        "task_description": case.get("task_description", ""),
        "generated_content": prediction.get("generated_content", ""),
        "reference_answer": case.get("reference_answer", ""),
        "target_file": case.get("target_file", ""),
        "required_fields": case.get("required_fields", []),
        "explicit_constraints": case.get("explicit_constraints", []),
        "difficulty": case.get("difficulty", "L2"),
    }


def run_llm_judge_evaluation(
    cases: List[Dict[str, Any]],
    predictions: Dict[str, Any],
    model: str = "claude-3-5-sonnet-20241022",
    case_ids: List[str] = None,
) -> List[Dict[str, Any]]:
    """
    Run LLM Judge evaluation on Content Generation cases.

    Args:
        cases: List of case specifications
        predictions: Dictionary mapping case_id -> prediction
        model: LLM model to use for judging
        case_ids: Optional list of case IDs to evaluate (evaluates all if None)

    Returns:
        List of judge results
    """
    # Initialize judge
    judge = ContentGenerationJudge(model=model)
    logger.info(f"Initialized LLM Judge with model: {model}")

    # Filter cases if case_ids specified
    if case_ids:
        cases = [c for c in cases if c.get("case_id") in case_ids]
        logger.info(f"Evaluating {len(cases)} specified cases")
    else:
        logger.info(f"Evaluating all {len(cases)} cases")

    # Estimate cost
    cost_estimate = estimate_cost(
        num_cases=len(cases),
        model=model,
        avg_input_tokens=1000,
        avg_output_tokens=200,
    )
    logger.info(f"Estimated cost: ${cost_estimate['total_cost']:.2f}")

    # Run evaluation
    results = []
    for idx, case in enumerate(cases, 1):
        case_id = case.get("case_id", f"case_{idx}")

        if case_id not in predictions:
            logger.warning(f"No prediction found for {case_id}, skipping")
            continue

        logger.info(f"[{idx}/{len(cases)}] Evaluating {case_id}")

        try:
            # Extract evaluation data
            eval_data = extract_evaluation_data(case, predictions[case_id])

            # Set difficulty from case
            judge.difficulty = eval_data.get("difficulty", "L2")

            # Run judge
            result = judge.evaluate(**eval_data)

            # Add metadata
            result_dict = result.to_dict()
            result_dict["metadata"]["case_id"] = case_id
            result_dict["metadata"]["difficulty"] = eval_data["difficulty"]

            results.append(result_dict)

            logger.info(
                f"  Score: {result.overall_score:.3f} | "
                f"Latency: {result.latency_ms}ms"
            )

        except Exception as e:
            logger.error(f"  Error evaluating {case_id}: {e}")
            results.append({
                "overall_score": 0.0,
                "dimension_scores": {},
                "reasoning": f"Evaluation failed: {str(e)}",
                "metadata": {"case_id": case_id, "error": str(e)},
            })

    return results


def compute_updated_completion_scores(
    rule_based_completion: float,
    llm_judge_score: float,
    difficulty: str = "L2",
) -> float:
    """
    Compute updated completion score combining rule-based and LLM Judge scores.

    Args:
        rule_based_completion: Score from rule-based evaluation
        llm_judge_score: Score from LLM Judge
        difficulty: Task difficulty level

    Returns:
        Combined completion score
    """
    # Weights based on EVAL_METRICS_GUIDE.md
    weights_by_difficulty = {
        "L1": {"rules": 0.80, "llm": 0.20},
        "L2": {"rules": 0.60, "llm": 0.40},
        "L3": {"rules": 0.40, "llm": 0.60},
    }

    w = weights_by_difficulty.get(difficulty.upper(), weights_by_difficulty["L2"])

    return w["rules"] * rule_based_completion + w["llm"] * llm_judge_score


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Content Generation tasks with LLM Judge"
    )
    parser.add_argument("--cases", required=True, help="Path to all_cases.jsonl")
    parser.add_argument("--predictions", required=True, help="Path to predictions.json")
    parser.add_argument("--output", required=True, help="Path to output results.json")
    parser.add_argument(
        "--use-llm-judge",
        action="store_true",
        help="Enable LLM Judge evaluation",
    )
    parser.add_argument(
        "--llm-model",
        default="claude-3-5-sonnet-20241022",
        help="LLM model to use for judging",
    )
    parser.add_argument(
        "--case-ids",
        nargs="+",
        help="Optional list of case IDs to evaluate",
    )

    args = parser.parse_args()

    # Load data
    logger.info(f"Loading cases from {args.cases}")
    cases = load_cases(args.cases)

    logger.info(f"Loading predictions from {args.predictions}")
    predictions = load_predictions(args.predictions)

    # Run LLM Judge if enabled
    if args.use_llm_judge:
        logger.info("Running LLM Judge evaluation...")
        llm_results = run_llm_judge_evaluation(
            cases=cases,
            predictions=predictions,
            model=args.llm_model,
            case_ids=args.case_ids,
        )

        # Save LLM Judge results
        llm_output = args.output.replace(".json", "_llm_judge.json")
        save_judge_results(llm_results, llm_output)
        logger.info(f"LLM Judge results saved to {llm_output}")

        # Create mapping for easy lookup
        llm_scores_by_case = {
            r["metadata"]["case_id"]: r["overall_score"]
            for r in llm_results
            if "case_id" in r.get("metadata", {})
        }

        # Print aggregate statistics
        scores = [r["overall_score"] for r in llm_results]
        logger.info(f"\nLLM Judge Statistics:")
        logger.info(f"  Mean: {sum(scores)/len(scores):.3f}")
        logger.info(f"  Min:  {min(scores):.3f}")
        logger.info(f"  Max:  {max(scores):.3f}")

    else:
        logger.info("LLM Judge disabled (use --use-llm-judge to enable)")
        llm_scores_by_case = {}

    # Note: Integration with existing evaluator would continue here
    # This is a simplified example showing the LLM Judge integration point
    logger.info("\nIntegration example complete!")
    logger.info("Next steps:")
    logger.info("  1. Modify build_content_generation_evaluator.py")
    logger.info("  2. Import and use ContentGenerationJudge in the evaluator")
    logger.info("  3. Combine rule-based and LLM scores using compute_updated_completion_scores()")


if __name__ == "__main__":
    main()
