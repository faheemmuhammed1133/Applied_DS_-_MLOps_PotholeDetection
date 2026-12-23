"""Ranking metrics for repair-priority evaluation."""

from __future__ import annotations

import numpy as np


def ndcg_at_k(y_true, y_score, k: int = 5) -> float:
    """NDCG for one ranked list, using priority scores as graded relevance."""
    if k < 1:
        raise ValueError("k must be positive")
    truth = np.asarray(y_true, dtype=float).reshape(-1)
    pred = np.asarray(y_score, dtype=float).reshape(-1)
    if truth.size != pred.size or truth.size == 0:
        return 0.0
    gains = np.maximum(truth, 0.0)
    order = np.argsort(pred)[::-1][:k]
    ideal = np.argsort(gains)[::-1][:k]
    discounts = np.log2(np.arange(2, min(k, len(truth)) + 2))
    dcg = float(np.sum(gains[order] / discounts[:len(order)]))
    idcg = float(np.sum(gains[ideal] / discounts[:len(ideal)]))
    return dcg / idcg if idcg else 0.0
