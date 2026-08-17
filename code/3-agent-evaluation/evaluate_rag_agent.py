"""
RAG Agent Evaluation

Evaluates the IT Help Desk RAG agent from Module 2 using RAGAS metrics and
LLM-as-a-judge techniques with NVIDIA models. Original conversion of upstream's
evaluate_rag_agent.answers.ipynb into a plain script -- not a verbatim port (see
CLAUDE.md for this module's fidelity model).
"""

import csv
import json
import os
import sys
import types
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
MODULE_DIR = Path(__file__).resolve().parent


def _load_secrets() -> None:
    """Load secrets.env the way `langgraph dev` would, without a new dependency."""
    env_file = ROOT / "secrets.env"
    if not env_file.is_file():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_secrets()

from evaluation_framework import (
    create_embeddings,
    create_judge_llm,
    calculate_aggregate_score,
    evaluate_rag_response,
)

THRESHOLD = 0.6

EVAL_SYSTEM_PROMPT = """You are an IT help desk support agent.

## Your Tools

1. **company_llc_it_knowledge_base** - Search internal IT, software, and company policies and procedures
   - Use for: password resets, errors, request/access issues, technology or software issues (VPN/HPC/VM/email), company policies, etc.
   - Cite with [KB]

## Guidelines

- Search the knowledge base for company-related or IT-related questions or issues
- Ground every answer in what the knowledge base returns; if it does not have the answer, say so plainly
- Always cite your sources with [KB]
- Be concise and helpful
"""

CUSTOM_EVAL_PROMPT_TEMPLATE = """
Evaluate this IT help desk response on actionability (1-5 scale):

Question: {question}
Response: {response}

Actionability criteria:
- Does it provide clear next steps?
- Are instructions specific and easy to follow?
- Does it help the user solve their problem?

Provide your score (1-5) and a brief explanation as JSON:
{{
  "score": <1-5>,
  "explanation": "<your explanation>"
}}
"""


def load_test_dataset() -> list[dict]:
    dataset_path = ROOT / "data" / "evaluation" / "rag_agent_test_cases.json"
    try:
        with open(dataset_path, "r", encoding="utf-8") as f:
            test_dataset = json.load(f)
        print(f"Loaded {len(test_dataset)} test cases")
        print(f"Example question: {test_dataset[0]['question']}")
        print(f"Example category: {test_dataset[0]['category']}")
        return test_dataset
    except FileNotFoundError:
        print(f"Test dataset not found at: {dataset_path}")
        print("  -> Expected the fixed dataset at data/evaluation/rag_agent_test_cases.json")
        raise
    except json.JSONDecodeError as e:
        print(f"Test dataset is not valid JSON")
        print(f"  -> Line {e.lineno}, column {e.colno}: {e.msg}")
        raise
    except KeyError as e:
        print(f"Test dataset is missing required field: {e}")
        print("  -> Expected fields: 'question', 'ground_truth', 'category', 'context_key_words'")
        raise


def build_eval_agent():
    """Build a retrieval-only copy of Module 2's agent.

    Faithfulness and context precision/recall all score the answer against
    *retrieved knowledge-base context*, so an agent that can answer from the
    web instead would make those numbers meaningless. Give the system under
    test exactly the capability being scored, and no more. Nothing in
    Module 2's rag_agent.py is modified.
    """
    sys.path.append(str(ROOT / "code" / "2-agentic-rag"))

    try:
        import rag_agent
    except Exception as e:
        raise RuntimeError(
            "Could not import code/2-agentic-rag/rag_agent.py.\n\n"
            f"  {type(e).__name__}: {e}\n\n"
            "Make sure Module 2 is set up and NVIDIA_API_KEY is valid."
        ) from e

    from langgraph.prebuilt import create_react_agent

    agent = create_react_agent(
        model=rag_agent.llm,
        tools=[rag_agent.RETRIEVER_TOOL],
        prompt=EVAL_SYSTEM_PROMPT,
    )

    print("Retrieval-only evaluation agent built from Module 2 components.")
    print("   Model:", rag_agent.LLM_MODEL)
    print("   Tools: company_llc_it_knowledge_base")

    return agent, rag_agent.RETRIEVER


def run_agent_on_test_cases(agent, retriever, test_dataset: list[dict]) -> list[dict]:
    results = []
    print("\nRunning agent on test cases...")
    print("=" * 80)

    for i, test_case in enumerate(test_dataset):
        print(f"\n[{i + 1}/{len(test_dataset)}] Processing: {test_case['question'][:60]}...")
        try:
            response = agent.invoke(
                {"messages": [{"role": "user", "content": test_case["question"]}]}
            )
            agent_response = response["messages"][-1].content

            retrieved_docs = retriever.invoke(test_case["question"])
            retrieved_contexts = [doc.page_content for doc in retrieved_docs]

            results.append(
                {
                    "question": test_case["question"],
                    "agent_response": agent_response,
                    "ground_truth": test_case["ground_truth"],
                    "retrieved_contexts": retrieved_contexts,
                    "category": test_case["category"],
                }
            )
            print(f"  Response ({len(agent_response)} chars): {agent_response[:80]}...")
            print(f"  Retrieved {len(retrieved_contexts)} context chunks")
        except Exception as e:
            print(f"  Error: {e}")
            results.append(
                {
                    "question": test_case["question"],
                    "agent_response": f"ERROR: {e}",
                    "ground_truth": test_case["ground_truth"],
                    "retrieved_contexts": [],
                    "category": test_case["category"],
                }
            )

    print("\n" + "=" * 80)
    print(f"Completed running agent on {len(results)} test cases!")
    return results


def score_with_judge(results: list[dict], judge_llm) -> None:
    print("\nEvaluating responses with LLM-as-a-judge...")
    print("=" * 80)

    for i, result in enumerate(results):
        print(f"\n[{i + 1}/{len(results)}] Evaluating: {result['question'][:60]}...")
        try:
            context_str = "\n\n".join(result["retrieved_contexts"])
            eval_results = evaluate_rag_response(
                question=result["question"],
                response=result["agent_response"],
                context=context_str,
                judge_llm=judge_llm,
            )

            result["faithfulness_score"] = eval_results["faithfulness"].score / 5.0
            result["faithfulness_explanation"] = eval_results["faithfulness"].explanation
            result["relevancy_score"] = eval_results["relevancy"].score / 5.0
            result["relevancy_explanation"] = eval_results["relevancy"].explanation
            result["helpfulness_score"] = eval_results["helpfulness"].score / 5.0
            result["helpfulness_explanation"] = eval_results["helpfulness"].explanation
            result["aggregate_score"] = calculate_aggregate_score(eval_results)

            print(f"  Faithfulness: {result['faithfulness_score']:.2f}")
            print(f"  Relevancy:    {result['relevancy_score']:.2f}")
            print(f"  Helpfulness:  {result['helpfulness_score']:.2f}")
            print(f"  Overall:      {result['aggregate_score']:.2f}")
        except Exception as e:
            print(f"  Error during evaluation: {e}")
            result["faithfulness_score"] = 0.0
            result["relevancy_score"] = 0.0
            result["helpfulness_score"] = 0.0
            result["aggregate_score"] = 0.0
            result["faithfulness_explanation"] = "Evaluation failed"
            result["relevancy_explanation"] = "Evaluation failed"
            result["helpfulness_explanation"] = "Evaluation failed"

    print("\n" + "=" * 80)
    print("Evaluation complete!")


def run_ragas_metrics(results: list[dict], judge_llm) -> None:
    """Best-effort RAGAS metrics -- degrades gracefully if ragas isn't usable.

    RAGAS <=0.4.x hard-imports langchain_community.chat_models.vertexai, a path
    removed when langchain-community was split into standalone packages (0.4+).
    This project uses NVIDIA models, never VertexAI, so register a lightweight
    stub for that path BEFORE importing ragas. Without it, `import ragas` raises
    ModuleNotFoundError even though ragas IS installed.
    """
    if "langchain_community.chat_models.vertexai" not in sys.modules:
        stub = types.ModuleType("langchain_community.chat_models.vertexai")
        stub.ChatVertexAI = type("ChatVertexAI", (), {})
        sys.modules["langchain_community.chat_models.vertexai"] = stub

    try:
        from ragas import evaluate as ragas_evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
        from datasets import Dataset

        ragas_available = True
    except ImportError as e:
        ragas_available = False
        print(f"RAGAS unavailable: {type(e).__name__}: {e}")
        print("Continuing with LLM-as-judge metrics only...")

    if not ragas_available:
        return

    print("\nRunning RAGAS evaluation...")
    try:
        ragas_dataset = Dataset.from_dict(
            {
                "question": [r["question"] for r in results],
                "answer": [r["agent_response"] for r in results],
                "contexts": [r["retrieved_contexts"] for r in results],
                "ground_truth": [r["ground_truth"] for r in results],
            }
        )
        embeddings = create_embeddings()
        ragas_results = ragas_evaluate(
            dataset=ragas_dataset,
            metrics=[context_precision, context_recall, faithfulness, answer_relevancy],
            llm=judge_llm,
            embeddings=embeddings,
        )
        print("RAGAS Metrics:")
        print(ragas_results)
    except Exception as e:
        error_msg = str(e)
        print(f"RAGAS evaluation failed: {type(e).__name__}")
        if "API" in error_msg or "key" in error_msg.lower():
            print("  -> Issue: API key problem. Check NVIDIA_API_KEY in secrets.env")
        elif "version" in error_msg.lower() or "compatibility" in error_msg.lower():
            print("  -> Issue: Version compatibility. Try: pip install --upgrade ragas langchain-nvidia-ai-endpoints")
        elif "rate" in error_msg.lower() or "limit" in error_msg.lower():
            print("  -> Issue: Rate limiting. Wait a moment or reduce test dataset size")
        else:
            print(f"  -> Error details: {error_msg[:200]}")
        print("Continuing with LLM-as-judge metrics (already computed above)...")


def print_calibration_sample(results: list[dict]) -> None:
    print("\n" + "=" * 80)
    print("JUDGE CALIBRATION: Structured Review")
    print("=" * 80)
    print("\nFor each sample below, evaluate the judge's assessment:")

    sample_size = min(3, len(results))
    for i, result in enumerate(results[:sample_size]):
        print(f"\n{'=' * 80}")
        print(f"SAMPLE {i + 1}/{sample_size}")
        print(f"{'=' * 80}")
        print(f"\nQUESTION: {result['question']}")
        response = result["agent_response"]
        print(f"\nAGENT RESPONSE:\n{response[:750]}{'...' if len(response) > 750 else ''}")
        print("\nJUDGE SCORES:")
        print(f"   Faithfulness: {result['faithfulness_score']:.2f} - {result['faithfulness_explanation']}")
        print(f"   Relevancy:    {result['relevancy_score']:.2f} - {result['relevancy_explanation']}")
        print(f"   Helpfulness:  {result['helpfulness_score']:.2f} - {result['helpfulness_explanation']}")
        print("\nYOUR ASSESSMENT - Consider:")
        print("   1. Are the scores reasonable? (too high / just right / too low)")
        print("   2. Are the explanations helpful and accurate? (yes / somewhat / no)")
        print("   3. Would you rate these significantly differently? (yes / no)")
        print("   4. Do the scores match your intuition about quality? (yes / no)")
        print("-" * 80)

    print("\n" + "=" * 80)
    print("CALIBRATION CHECKLIST")
    print("=" * 80)
    print("""
Review your mental notes on the samples above:

If you agreed with 2-3 samples:
   -> Judge is well-calibrated, you can trust these scores

If you disagreed with 2+ samples:
   -> Consider refining evaluation prompts in evaluation_framework.py
   -> Look for systematic biases (too lenient? too harsh?)

If scores felt consistently misaligned:
   -> Review the evaluation rubrics
   -> Add examples of good/bad responses to prompts
   -> Consider using a different judge model

Key Lesson: Always spot-check automated evaluations before fully trusting them!
   Even with perfect prompts, judges can have biases or blind spots.

Next Steps if calibration fails:
   1. Manually rate 5-10 more samples yourself
   2. Compare your ratings to judge ratings
   3. Identify patterns in disagreements
   4. Adjust FAITHFULNESS_PROMPT, RELEVANCY_PROMPT, or HELPFULNESS_PROMPT
   5. Re-run evaluation and check calibration again
""")


def interpret_score(score: float, metric_name: str) -> str:
    if score >= 0.90:
        return f"Excellent! Your {metric_name} is production-ready."
    elif score >= 0.75:
        return f"Good! Your {metric_name} is solid. Minor improvements possible."
    elif score >= 0.60:
        return f"Fair. Your {metric_name} has room for improvement."
    else:
        return f"Needs work. Focus on improving {metric_name}."


def analyze_results(results: list[dict]) -> dict:
    print("\n" + "=" * 80)
    print("OVERALL EVALUATION RESULTS")
    print("=" * 80)

    faithfulness_mean = mean(r["faithfulness_score"] for r in results)
    relevancy_mean = mean(r["relevancy_score"] for r in results)
    helpfulness_mean = mean(r["helpfulness_score"] for r in results)
    aggregate_mean = mean(r["aggregate_score"] for r in results)

    print("\nMean Scores (0-1 scale):")
    print(f"  Faithfulness:  {faithfulness_mean:.3f}")
    print(f"  Relevancy:     {relevancy_mean:.3f}")
    print(f"  Helpfulness:   {helpfulness_mean:.3f}")
    print(f"\nAggregate Score: {aggregate_mean:.3f}")

    print("\n" + "=" * 80)
    print("SCORE INTERPRETATION")
    print("=" * 80)
    print(f"\n{interpret_score(faithfulness_mean, 'faithfulness')}")
    print(interpret_score(relevancy_mean, "relevancy"))
    print(interpret_score(helpfulness_mean, "helpfulness"))

    print("\nScore Ranges:")
    print("   0.90-1.00: Excellent (Production-ready)")
    print("   0.75-0.89: Good (Acceptable, minor tweaks)")
    print("   0.60-0.74: Fair (Significant room for improvement)")
    print("   Below 0.60: Poor (Urgent attention needed)")

    print("\n" + "=" * 80)
    print("SCORE DISTRIBUTION")
    print("=" * 80)
    for label, key in (
        ("Faithfulness", "faithfulness_score"),
        ("Relevancy", "relevancy_score"),
        ("Helpfulness", "helpfulness_score"),
    ):
        values = [r[key] for r in results]
        print(f"\n{label}: min={min(values):.3f} max={max(values):.3f} mean={mean(values):.3f}")

    print("\n" + "=" * 80)
    print("PERFORMANCE BY CATEGORY")
    print("=" * 80)

    by_category = defaultdict(list)
    for r in results:
        by_category[r["category"]].append(r)

    category_stats = {
        cat: {
            "faithfulness_score": mean(r["faithfulness_score"] for r in rows),
            "relevancy_score": mean(r["relevancy_score"] for r in rows),
            "helpfulness_score": mean(r["helpfulness_score"] for r in rows),
            "aggregate_score": mean(r["aggregate_score"] for r in rows),
        }
        for cat, rows in by_category.items()
    }
    for cat, stats in category_stats.items():
        print(f"\n  {cat}: aggregate={stats['aggregate_score']:.3f}")

    best_category = max(category_stats, key=lambda c: category_stats[c]["aggregate_score"])
    worst_category = min(category_stats, key=lambda c: category_stats[c]["aggregate_score"])
    print(f"\nBest performing category: {best_category} ({category_stats[best_category]['aggregate_score']:.3f})")
    print(f"Worst performing category: {worst_category} ({category_stats[worst_category]['aggregate_score']:.3f})")

    print("\n" + "=" * 80)
    print(f"LOW-SCORING RESPONSES (Score < {THRESHOLD})")
    print("=" * 80)
    low_scores = [
        r
        for r in results
        if r["faithfulness_score"] < THRESHOLD
        or r["relevancy_score"] < THRESHOLD
        or r["helpfulness_score"] < THRESHOLD
    ]
    if low_scores:
        print(f"\nFound {len(low_scores)} responses with low scores:")
        for row in low_scores:
            print(f"\nQuestion: {row['question']}")
            print(f"Category: {row['category']}")
            print(f"  Faithfulness: {row['faithfulness_score']:.2f} - {row['faithfulness_explanation']}")
            print(f"  Relevancy:    {row['relevancy_score']:.2f} - {row['relevancy_explanation']}")
            print(f"  Helpfulness:  {row['helpfulness_score']:.2f} - {row['helpfulness_explanation']}")
            print("-" * 80)
    else:
        print("\nExcellent! All responses scored above threshold.")

    return {
        "faithfulness_mean": faithfulness_mean,
        "relevancy_mean": relevancy_mean,
        "helpfulness_mean": helpfulness_mean,
        "aggregate_mean": aggregate_mean,
        "category_stats": category_stats,
        "best_category": best_category,
        "worst_category": worst_category,
        "low_scores": low_scores,
    }


def has_citation(response: str) -> bool:
    return "[KB]" in response


def check_citation_quality(results: list[dict]) -> float:
    print("\n" + "=" * 80)
    print("CITATION QUALITY ANALYSIS")
    print("=" * 80)

    for r in results:
        r["has_citation"] = has_citation(r["agent_response"])
    citation_rate = mean(1.0 if r["has_citation"] else 0.0 for r in results)

    print(f"\nCitation Rate: {citation_rate:.1%}")
    print(f"Responses with citations: {sum(r['has_citation'] for r in results)}/{len(results)}")

    if citation_rate < 0.8:
        print("\nWarning: Citation rate is below 80%. Consider updating the system prompt.")
        print("\nResponses without citations:")
        for r in results:
            if not r["has_citation"]:
                print(f"  - {r['question'][:60]}...")
    else:
        print("\nGood! Most responses include proper citations.")

    return citation_rate


def run_actionability_eval(results: list[dict], judge_llm) -> None:
    from langchain_core.prompts import ChatPromptTemplate

    print("\nRunning custom actionability evaluation...")

    custom_eval_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are evaluating IT help desk responses for actionability."),
            ("user", CUSTOM_EVAL_PROMPT_TEMPLATE),
        ]
    )
    custom_eval_chain = custom_eval_prompt | judge_llm

    sample_size = min(5, len(results))
    for i, result in enumerate(results[:sample_size]):
        print(f"[{i + 1}/{sample_size}] Evaluating: {result['question'][:50]}...")
        try:
            custom_result = custom_eval_chain.invoke(
                {"question": result["question"], "response": result["agent_response"]}
            )
            try:
                parsed = json.loads(custom_result.content)
                score = parsed.get("score", 0)
                explanation = parsed.get("explanation", "")
            except json.JSONDecodeError:
                import re

                score_match = re.search(r'"score":\s*(\d+)', custom_result.content)
                score = int(score_match.group(1)) if score_match else 0
                explanation = "Could not parse full explanation"
            print(f"  Actionability: {score}/5 - {explanation[:250]}")
        except Exception as e:
            print(f"  Error: {e}")

    print("Custom evaluation complete!")


def save_results(results: list[dict], citation_rate: float, analysis: dict) -> None:
    output_dir = ROOT / "data" / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    results_path = output_dir / "rag_agent_results.csv"
    fieldnames = [
        "question",
        "agent_response",
        "ground_truth",
        "category",
        "retrieved_contexts",
        "faithfulness_score",
        "faithfulness_explanation",
        "relevancy_score",
        "relevancy_explanation",
        "helpfulness_score",
        "helpfulness_explanation",
        "aggregate_score",
        "has_citation",
    ]
    with open(results_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            row = dict(r)
            row["retrieved_contexts"] = json.dumps(row["retrieved_contexts"])
            writer.writerow(row)
    print(f"\nDetailed results saved to: {results_path}")

    summary = {
        "timestamp": datetime.now().isoformat(),
        "total_test_cases": len(results),
        "mean_scores": {
            "faithfulness": analysis["faithfulness_mean"],
            "relevancy": analysis["relevancy_mean"],
            "helpfulness": analysis["helpfulness_mean"],
            "aggregate": analysis["aggregate_mean"],
        },
        "citation_rate": citation_rate,
        "low_scoring_count": len(analysis["low_scores"]),
        "categories": analysis["category_stats"],
    }
    summary_path = output_dir / "rag_agent_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to: {summary_path}")


def print_recommendations(results: list[dict], citation_rate: float, analysis: dict) -> None:
    print("\n" + "=" * 80)
    print("IMPROVEMENT RECOMMENDATIONS")
    print("=" * 80)

    recommendations = []

    if analysis["faithfulness_mean"] < 0.8:
        recommendations.append(
            "Faithfulness: Update system prompt to emphasize grounding responses in "
            "retrieved context. Consider adding explicit instructions to only use "
            "information from the knowledge base."
        )
    if analysis["relevancy_mean"] < 0.8:
        recommendations.append(
            "Relevancy: Improve question understanding or add explicit relevance "
            "checking step. Consider adding few-shot examples of good vs. poor relevance."
        )
    if analysis["helpfulness_mean"] < 0.8:
        recommendations.append(
            "Helpfulness: Add more actionable steps and anticipate follow-up "
            "questions. Update prompts to include step-by-step instructions."
        )
    if citation_rate < 0.8:
        recommendations.append(
            "Citations: Strengthen citation requirements in system prompt. Make "
            "[KB] citations mandatory for all factual claims."
        )
    if len(analysis["low_scores"]) > len(results) * 0.2:
        recommendations.append(
            "Quality: More than 20% of responses scored below threshold. Consider "
            "reviewing retrieval parameters (chunk size, number of docs retrieved)."
        )
    worst_category = analysis["worst_category"]
    if analysis["category_stats"][worst_category]["aggregate_score"] < 0.7:
        recommendations.append(
            f"Category-specific: '{worst_category}' questions perform poorly. "
            "Consider adding more examples or improving knowledge base coverage "
            "for this category."
        )

    if not recommendations:
        print("\nExcellent! Agent is performing well across all metrics.")
        print("\nSuggestions for further improvement:")
        print("  - Test on more diverse or challenging cases")
        print("  - Add edge cases and adversarial examples")
        print("  - Monitor production performance for drift")
    else:
        print("\nBased on evaluation results, here are specific recommendations:\n")
        for i, rec in enumerate(recommendations, 1):
            print(f"{i}. {rec}\n")

    print("=" * 80)


def main() -> None:
    test_dataset = load_test_dataset()
    agent, retriever = build_eval_agent()
    results = run_agent_on_test_cases(agent, retriever, test_dataset)

    judge_llm = create_judge_llm()
    score_with_judge(results, judge_llm)
    run_ragas_metrics(results, judge_llm)
    print_calibration_sample(results)

    analysis = analyze_results(results)
    citation_rate = check_citation_quality(results)
    run_actionability_eval(results, judge_llm)

    save_results(results, citation_rate, analysis)
    print_recommendations(results, citation_rate, analysis)


if __name__ == "__main__":
    main()
