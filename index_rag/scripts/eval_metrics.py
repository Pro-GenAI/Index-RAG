from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import mean
from typing import Dict, Iterable, List, Sequence


@dataclass
class QueryMetrics:
    query_id: str
    retrieved_ids: List[str]
    relevant_ids: List[str]
    precision_at_k: float
    precision_at_1: float
    reciprocal_rank: float
    ndcg_at_k: float


def precision_at_k(
    ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int
) -> float:
    relevant = set(relevant_ids)
    if k <= 0:
        raise ValueError("k must be greater than zero")
    top_k = list(ranked_ids[:k])
    if not top_k:
        return 0.0
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return hits / k


def reciprocal_rank(ranked_ids: Sequence[str], relevant_ids: Iterable[str]) -> float:
    relevant = set(relevant_ids)
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be greater than zero")

    relevant = set(relevant_ids)

    dcg = 0.0
    for rank, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(relevant), k)
    if ideal_hits == 0:
        return 0.0

    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg


def summarize_query_metrics(
    metrics: Sequence[QueryMetrics],
    k: int,
    ndcg_k: int = 10,
) -> Dict[str, float]:
    if not metrics:
        return {
            f"precision@{k}": 0.0,
            "precision@1": 0.0,
            "mrr": 0.0,
            f"ndcg@{ndcg_k}": 0.0,
            "evaluated_queries": 0,
        }

    return {
        f"precision@{k}": mean(item.precision_at_k for item in metrics),
        "precision@1": mean(item.precision_at_1 for item in metrics),
        "mrr": mean(item.reciprocal_rank for item in metrics),
        f"ndcg@{ndcg_k}": mean(item.ndcg_at_k for item in metrics),
        "evaluated_queries": len(metrics),
    }
