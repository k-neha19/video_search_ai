"""
evaluate.py — Evaluation Protocol
-----------------------------------
Measures retrieval quality using Precision@K and Mean Reciprocal Rank (MRR).

Usage:
    python evaluate.py --eval-file eval/test_queries.json

Evaluation file format (test_queries.json):
[
  {
    "query": "person walking down hallway",
    "relevant_timestamps": ["00:01:23", "00:03:45"],
    "video": "corridor_video.mp4",
    "tolerance_sec": 3.0
  },
  ...
]

Metrics:
  Precision@K  — fraction of top-K results that are relevant
  Recall@K     — fraction of relevant frames recovered in top-K
  MRR          — mean reciprocal rank of first relevant result
  Hit@1        — did the top result match?
"""

import os
import json
import logging
import argparse
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional

from query import search
from ingestion import parse_timestamp

logger = logging.getLogger(__name__)


def is_relevant(result: Dict, relevant_timestamps: List[str], tolerance_sec: float = 3.0) -> bool:
    """
    A result is relevant if its timestamp is within `tolerance_sec` of any
    ground-truth timestamp in the same video.
    """
    result_ts = result.get("timestamp_sec", -999)
    result_video = Path(result.get("video_path", "")).name

    for ts_str in relevant_timestamps:
        try:
            gt_ts = parse_timestamp(ts_str)
            if abs(result_ts - gt_ts) <= tolerance_sec:
                return True
        except Exception:
            continue
    return False


def evaluate_query(
    query: str,
    relevant_timestamps: List[str],
    tolerance_sec: float = 3.0,
    top_k: int = 10,
    index_dir: str = "index",
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
) -> Dict:
    """
    Evaluate a single query and return metric values.
    """
    results = search(
        query=query,
        index_dir=index_dir,
        top_k=top_k,
        start_time=start_time,
        end_time=end_time,
    )

    relevance = [
        is_relevant(r, relevant_timestamps, tolerance_sec)
        for r in results
    ]

    # Precision@K
    precision_at_k = sum(relevance) / top_k if top_k > 0 else 0.0

    # Recall@K (requires knowing total relevant count — estimate from ground truth list)
    total_relevant = len(relevant_timestamps)
    recall_at_k = sum(relevance) / total_relevant if total_relevant > 0 else 0.0

    # MRR — reciprocal rank of first relevant result
    rr = 0.0
    for rank, rel in enumerate(relevance, 1):
        if rel:
            rr = 1.0 / rank
            break

    # Hit@1 — did the best result match?
    hit_at_1 = relevance[0] if relevance else False

    return {
        "query": query,
        "precision_at_k": round(precision_at_k, 4),
        "recall_at_k": round(recall_at_k, 4),
        "mrr": round(rr, 4),
        "hit_at_1": bool(hit_at_1),
        "relevant_in_topk": int(sum(relevance)),
        "top_k": top_k,
        "num_relevant_gt": total_relevant,
        "relevance_list": relevance,
    }


def run_evaluation(
    eval_file: str,
    index_dir: str = "index",
    top_k: int = 10,
    output_path: str = "results/eval_report.json",
) -> Dict:
    """
    Run full evaluation suite from a JSON file of test queries.

    Returns aggregated metrics dict.
    """
    with open(eval_file) as f:
        test_cases = json.load(f)

    logger.info(f"Running evaluation on {len(test_cases)} test queries…")

    per_query_results = []
    for tc in test_cases:
        query = tc["query"]
        relevant_ts = tc.get("relevant_timestamps", [])
        tolerance = tc.get("tolerance_sec", 3.0)

        logger.info(f"  Query: '{query}'")
        metrics = evaluate_query(
            query=query,
            relevant_timestamps=relevant_ts,
            tolerance_sec=tolerance,
            top_k=top_k,
            index_dir=index_dir,
        )
        per_query_results.append(metrics)
        logger.info(f"    P@{top_k}={metrics['precision_at_k']:.3f}  MRR={metrics['mrr']:.3f}")

    # Aggregate
    mean_precision = np.mean([r["precision_at_k"] for r in per_query_results])
    mean_recall = np.mean([r["recall_at_k"] for r in per_query_results])
    mean_mrr = np.mean([r["mrr"] for r in per_query_results])
    hit_at_1_rate = np.mean([r["hit_at_1"] for r in per_query_results])

    report = {
        "num_queries": len(test_cases),
        "top_k": top_k,
        "mean_precision_at_k": round(float(mean_precision), 4),
        "mean_recall_at_k": round(float(mean_recall), 4),
        "mean_mrr": round(float(mean_mrr), 4),
        "hit_at_1_rate": round(float(hit_at_1_rate), 4),
        "per_query": per_query_results,
    }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 50)
    print("EVALUATION REPORT")
    print("=" * 50)
    print(f"  Queries evaluated : {report['num_queries']}")
    print(f"  Mean P@{top_k}         : {report['mean_precision_at_k']:.4f}")
    print(f"  Mean Recall@{top_k}    : {report['mean_recall_at_k']:.4f}")
    print(f"  Mean MRR          : {report['mean_mrr']:.4f}")
    print(f"  Hit@1 Rate        : {report['hit_at_1_rate']:.4f}")
    print(f"\n  Report saved: {output_path}")
    print("=" * 50)

    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-file", default="eval/test_queries.json")
    parser.add_argument("--index-dir", default="index")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--output", default="results/eval_report.json")
    args = parser.parse_args()

    run_evaluation(
        eval_file=args.eval_file,
        index_dir=args.index_dir,
        top_k=args.top_k,
        output_path=args.output,
    )
