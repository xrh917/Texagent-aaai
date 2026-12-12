#!/usr/bin/env python3
"""
Test Script for LLM Judge Setup
================================

Quick validation that the LLM Judge module is correctly configured.
"""

import sys
import os


def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")
    try:
        from eval.llm_judge import (
            BaseJudge,
            JudgeResult,
            ContentGenerationJudge,
            SemanticCorrectnessJudge,
            AnswerQualityJudge,
            APIClient,
        )
        print("✓ All imports successful")
        return True
    except ImportError as e:
        print(f"✗ Import failed: {e}")
        return False


def test_api_keys():
    """Test that API keys are configured."""
    print("\nTesting API keys...")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")

    if anthropic_key:
        print(f"✓ ANTHROPIC_API_KEY is set (length: {len(anthropic_key)})")
    else:
        print("✗ ANTHROPIC_API_KEY not set")

    if openai_key:
        print(f"✓ OPENAI_API_KEY is set (length: {len(openai_key)})")
    else:
        print("✗ OPENAI_API_KEY not set")

    return bool(anthropic_key or openai_key)


def test_judge_instantiation():
    """Test that judges can be instantiated."""
    print("\nTesting judge instantiation...")
    try:
        from eval.llm_judge import ContentGenerationJudge

        judge = ContentGenerationJudge(
            model="claude-3-5-sonnet-20241022",
            difficulty="L2",
        )
        print(f"✓ ContentGenerationJudge instantiated")
        print(f"  Model: {judge.model}")
        print(f"  Difficulty: {judge.difficulty}")
        print(f"  Weights: {judge.WEIGHTS}")
        return True
    except Exception as e:
        print(f"✗ Instantiation failed: {e}")
        return False


def test_prompt_building():
    """Test that prompts can be built."""
    print("\nTesting prompt building...")
    try:
        from eval.llm_judge import ContentGenerationJudge

        judge = ContentGenerationJudge()

        prompt = judge._build_prompt(
            task_description="Add a theorem",
            generated_content=r"\begin{theorem}",
            reference_answer=r"\begin{theorem}",
        )

        print(f"✓ Prompt built successfully (length: {len(prompt)} chars)")
        print(f"  First 200 chars: {prompt[:200]}...")
        return True
    except Exception as e:
        print(f"✗ Prompt building failed: {e}")
        return False


def test_response_parsing():
    """Test that responses can be parsed."""
    print("\nTesting response parsing...")
    try:
        from eval.llm_judge import ContentGenerationJudge

        judge = ContentGenerationJudge()

        mock_response = """
```json
{
  "mathematical_correctness": {"score": 0.85, "reasoning": "Good"},
  "writing_quality": {"score": 0.90, "reasoning": "Clear"},
  "structure_logic": {"score": 0.80, "reasoning": "Logical"},
  "domain_accuracy": {"score": 1.0, "reasoning": "Accurate"},
  "overall_assessment": "Strong work"
}
```
"""

        result = judge._parse_response(mock_response)

        print(f"✓ Response parsed successfully")
        print(f"  Overall score: {result.overall_score:.3f}")
        print(f"  Dimension scores: {result.dimension_scores}")
        return True
    except Exception as e:
        print(f"✗ Response parsing failed: {e}")
        return False


def test_cost_estimation():
    """Test cost estimation utility."""
    print("\nTesting cost estimation...")
    try:
        from eval.llm_judge.utils import estimate_cost

        cost = estimate_cost(
            num_cases=100,
            model="claude-3-5-sonnet-20241022",
        )

        print(f"✓ Cost estimation successful")
        print(f"  100 cases with Claude Sonnet: ${cost['total_cost']:.2f}")
        return True
    except Exception as e:
        print(f"✗ Cost estimation failed: {e}")
        return False


def test_api_connection():
    """Test actual API connection (requires API key)."""
    print("\nTesting API connection...")
    try:
        from eval.llm_judge.api_client import test_api_connection

        if test_api_connection():
            print("✓ API connection successful")
            return True
        else:
            print("✗ API connection failed (check API key)")
            return False
    except Exception as e:
        print(f"✗ API connection test failed: {e}")
        return False


def main():
    """Run all tests."""
    print("=" * 60)
    print("LLM Judge Setup Validation")
    print("=" * 60)

    tests = [
        ("Imports", test_imports),
        ("API Keys", test_api_keys),
        ("Judge Instantiation", test_judge_instantiation),
        ("Prompt Building", test_prompt_building),
        ("Response Parsing", test_response_parsing),
        ("Cost Estimation", test_cost_estimation),
        ("API Connection", test_api_connection),
    ]

    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"\n✗ {name} test crashed: {e}")
            results.append((name, False))

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {name}")

    passed = sum(1 for _, r in results if r)
    total = len(results)

    print(f"\nPassed: {passed}/{total}")

    if passed == total:
        print("\n🎉 All tests passed! LLM Judge is ready to use.")
        return 0
    else:
        print("\n⚠️  Some tests failed. Please fix the issues above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
