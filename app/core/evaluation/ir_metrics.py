"""Метрики ретривера: Recall@k, Precision@k, MRR, nDCG@k, Hit Rate.

Все функции работают с уже посчитанными результатами поиска. Для
одного запроса retriever выдаёт упорядоченный список ID документов
(или чанков); мы знаем «истинно релевантные» ID (relevant set).
По N таким запросам считаем агрегированные метрики.

Формулы (для одной выборки запросов размера N):

    Recall@k    = (1/N) * Σ_i  |R_i ∩ T_i^k| / |R_i|
    Precision@k = (1/N) * Σ_i  |R_i ∩ T_i^k| / k
    Hit@k       = (1/N) * Σ_i  𝟙[|R_i ∩ T_i^k| > 0]
    MRR         = (1/N) * Σ_i  1 / rank_i      (rank_i — позиция первого
                                                релевантного, ∞ если нет)
    nDCG@k      = (1/N) * Σ_i  DCG_i@k / IDCG_i@k
        DCG_i@k = Σ_{j=1..k} rel(j) / log2(j+1)
        IDCG    = идеальный DCG (все 1 в начале)

Здесь ``T_i^k`` — топ-k предсказанных ID, ``R_i`` — множество
истинно релевантных. rel(j) ∈ {0, 1} (бинарная релевантность).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass
class IRMetrics:
    """Сводные метрики ретривера на наборе запросов."""

    recall_at_k: float
    precision_at_k: float
    hit_at_k: float
    mrr: float
    ndcg_at_k: float
    k: int
    n_queries: int

    def to_dict(self) -> dict:
        return {
            "k": self.k,
            "n_queries": self.n_queries,
            "recall_at_k": round(self.recall_at_k, 4),
            "precision_at_k": round(self.precision_at_k, 4),
            "hit_at_k": round(self.hit_at_k, 4),
            "mrr": round(self.mrr, 4),
            "ndcg_at_k": round(self.ndcg_at_k, 4),
        }


def _recall_one(predicted: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    top = list(predicted)[:k]
    hits = sum(1 for p in top if p in relevant)
    return hits / len(relevant)


def _precision_one(predicted: Sequence[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top = list(predicted)[:k]
    hits = sum(1 for p in top if p in relevant)
    return hits / k


def _first_relevant_rank(predicted: Sequence[str], relevant: set[str]) -> int:
    """1-based позиция первого релевантного; 0, если нет."""
    for i, p in enumerate(predicted, start=1):
        if p in relevant:
            return i
    return 0


def _dcg_one(predicted: Sequence[str], relevant: set[str], k: int) -> float:
    dcg = 0.0
    for j, p in enumerate(list(predicted)[:k], start=1):
        rel = 1.0 if p in relevant else 0.0
        dcg += rel / math.log2(j + 1)
    return dcg


def _idcg(num_relevant: int, k: int) -> float:
    n = min(num_relevant, k)
    return sum(1.0 / math.log2(j + 1) for j in range(1, n + 1))


def aggregate_ir_metrics(
    examples: Iterable[tuple[Sequence[str], set[str]]],
    *,
    k: int,
) -> IRMetrics:
    """Посчитать сводные метрики по списку (predicted, relevant)."""
    recalls: list[float] = []
    precisions: list[float] = []
    hits: list[float] = []
    rrs: list[float] = []
    ndcgs: list[float] = []

    n = 0
    for predicted, relevant in examples:
        n += 1
        recalls.append(_recall_one(predicted, relevant, k))
        precisions.append(_precision_one(predicted, relevant, k))
        rank = _first_relevant_rank(list(predicted)[:k], relevant)
        hits.append(1.0 if rank > 0 else 0.0)
        rrs.append(1.0 / rank if rank > 0 else 0.0)
        dcg = _dcg_one(predicted, relevant, k)
        idcg = _idcg(len(relevant), k)
        ndcgs.append((dcg / idcg) if idcg > 0 else 0.0)

    def _mean(xs: list[float]) -> float:
        return (sum(xs) / len(xs)) if xs else 0.0

    return IRMetrics(
        recall_at_k=_mean(recalls),
        precision_at_k=_mean(precisions),
        hit_at_k=_mean(hits),
        mrr=_mean(rrs),
        ndcg_at_k=_mean(ndcgs),
        k=k,
        n_queries=n,
    )
