"""
Automated benchmark runner.

Usage:
    python -m evaluation.benchmark
    python -m evaluation.benchmark --dataset evaluation/sample_dataset.json
    python -m evaluation.benchmark --output results.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from evaluation.ragas_eval import EvalSample, RAGASEvaluator
from src.graph.workflow import AgenticRAGEngine
from src.llm import LLMAdapter


def load_dataset(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run_benchmark(
    dataset_path: str = "evaluation/sample_dataset.json",
    output_path: str | None = None,
    sources: list[str] | None = None,
    verbose: bool = True,
) -> dict:
    sources = sources or ["vector", "web"]
    engine = AgenticRAGEngine()
    llm = LLMAdapter()
    evaluator = RAGASEvaluator(llm=llm)

    dataset = load_dataset(dataset_path)
    samples: list[EvalSample] = []

    print(f"\n{'='*60}")
    print(f"  Agentic RAG Benchmark — {len(dataset)} questions")
    print(f"  Sources: {sources}")
    print(f"{'='*60}\n")

    for i, item in enumerate(dataset, 1):
        question = item["question"]
        ground_truth = item.get("ground_truth", "")

        if verbose:
            print(f"[{i}/{len(dataset)}] {question[:70]}...")

        t0 = time.time()
        state = engine.run(question=question, sources=sources, max_iterations=2)
        elapsed = round(time.time() - t0, 2)

        answer = state.get("answer", "")
        contexts = [d.get("content", "") for d in state.get("retrieved_docs", [])[:5]]

        sample = EvalSample(
            question=question,
            answer=answer,
            contexts=contexts,
            ground_truth=ground_truth,
        )
        result = evaluator.evaluate(sample)
        samples.append(sample)

        if verbose:
            print(f"  Latency: {elapsed}s | Overall: {result.overall:.3f} | "
                  f"Faithful: {result.faithfulness:.3f} | "
                  f"Relevancy: {result.answer_relevancy:.3f}")

    batch = evaluator.evaluate_batch(samples)
    batch["latency_info"] = {"total_questions": len(dataset)}

    print(f"\n{'='*60}")
    print("  BENCHMARK RESULTS")
    print(f"{'='*60}")
    print(f"  Faithfulness:      {batch['faithfulness']:.3f}")
    print(f"  Context Precision: {batch['context_precision']:.3f}")
    print(f"  Context Recall:    {batch['context_recall']:.3f}")
    print(f"  Answer Relevancy:  {batch['answer_relevancy']:.3f}")
    print(f"  Overall Score:     {batch['overall']:.3f}")
    print(f"{'='*60}\n")

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(batch, f, indent=2, ensure_ascii=False)
        print(f"Results saved to {output_path}")

    return batch


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RAG benchmark")
    parser.add_argument("--dataset", default="evaluation/sample_dataset.json")
    parser.add_argument("--output", default=None)
    parser.add_argument("--sources", nargs="+", default=["vector", "web"])
    args = parser.parse_args()
    run_benchmark(args.dataset, args.output, args.sources)
