"""Offline checks: no API keys, no network, no live agent imports."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def test_evaluation_framework_imports():
    import evaluation_framework as ef

    for name in (
        "create_judge_llm",
        "create_embeddings",
        "evaluate_faithfulness",
        "evaluate_relevancy",
        "evaluate_helpfulness",
        "evaluate_rag_response",
        "calculate_aggregate_score",
    ):
        assert hasattr(ef, name), f"evaluation_framework is missing {name}"


def test_rag_agent_test_cases_dataset_schema():
    dataset_path = ROOT / "data" / "evaluation" / "rag_agent_test_cases.json"
    with open(dataset_path, encoding="utf-8") as f:
        test_dataset = json.load(f)

    assert len(test_dataset) == 12

    expected_keys = {"question", "ground_truth", "context_key_words", "category"}
    for entry in test_dataset:
        assert set(entry.keys()) == expected_keys


def test_calculate_aggregate_score_math():
    from evaluation_framework import EvaluationResult, calculate_aggregate_score

    all_fives = {
        "faithfulness": EvaluationResult(score=5.0, explanation="", metric_name="faithfulness"),
        "relevancy": EvaluationResult(score=5.0, explanation="", metric_name="relevancy"),
        "helpfulness": EvaluationResult(score=5.0, explanation="", metric_name="helpfulness"),
    }
    assert calculate_aggregate_score(all_fives) == 1.0

    all_ones = {
        "faithfulness": EvaluationResult(score=1.0, explanation="", metric_name="faithfulness"),
        "relevancy": EvaluationResult(score=1.0, explanation="", metric_name="relevancy"),
        "helpfulness": EvaluationResult(score=1.0, explanation="", metric_name="helpfulness"),
    }
    assert calculate_aggregate_score(all_ones) == 0.2

    assert calculate_aggregate_score({}) == 0.0


def test_evaluate_rag_agent_module_imports_without_running():
    import evaluate_rag_agent as m

    assert callable(m.main)
