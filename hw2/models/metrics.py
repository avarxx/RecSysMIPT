"""Метрики качества рекомендаций: NDCG@k, Recall@k, hit rate.

Метрики считаются по группам (в ДЗ это пользователь или пара
«пользователь — опорный объект»). Для NDCG@10 используется бинарная
релевантность: целевые объекты (оценка 1 в отложенной части) — релевантны,
остальные — нет; IDCG нормируется на ``min(k, число целевых)``.
"""
from __future__ import annotations

import numpy as np

DISCOUNT = 1.0 / np.log2(np.arange(2, 64))  # 1/log2(rank+2) для rank=0..62


def rank_topk(group_ids: np.ndarray, scores: np.ndarray, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Индексы top-k и их ранги (0..k-1) внутри каждой группы."""
    assert len(group_ids) == len(scores)
    order = np.lexsort((-scores.astype(np.float64), group_ids))
    g = group_ids[order]
    starts = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]
    counts = np.diff(np.r_[starts, len(g)])
    rank = np.arange(len(g)) - np.repeat(starts, counts)
    keep = rank < k
    return order[keep], rank[keep]


def _idcg_table(n_targets: np.ndarray, k: int) -> np.ndarray:
    """IDCG@k для группы с n_targets релевантными объектами."""
    m = np.minimum(n_targets, k).astype(int)
    table = np.concatenate([[0.0], np.cumsum(DISCOUNT[: max(k, 1)])])
    return table[np.clip(m, 0, len(table) - 1)]


def eval_rankings(
    group_ids: np.ndarray,
    scores: np.ndarray,
    rel: np.ndarray,
    n_targets: np.ndarray,
    k: int = 10,
) -> dict:
    """NDCG@k и Recall@k, усреднённые по группам.

    Параметры
    ---------
    group_ids : id группы для каждой строки-кандидата;
    scores : скор модели (больше — лучше);
    rel : 1, если кандидат — целевой объект (оценка 1 в отложенной части);
    n_targets : общее число целевых объектов группы в отложенной части
        (включая те, которых нет среди кандидатов; нужно для Recall@k).
    """
    group_ids = np.asarray(group_ids)
    scores = np.asarray(scores, dtype=np.float64)
    rel = np.asarray(rel, dtype=np.float64)
    n_targets = np.asarray(n_targets, dtype=np.float64)

    uniq, first_idx = np.unique(group_ids, return_index=True)
    n_t = n_targets[first_idx].astype(np.int64)

    top_idx, top_rank = rank_topk(group_ids, scores, k)
    inv = np.searchsorted(uniq, group_ids[top_idx])
    weights = rel[top_idx] * DISCOUNT[top_rank]
    dcg = np.bincount(inv, weights=weights, minlength=len(uniq))
    hits = np.bincount(inv, weights=rel[top_idx], minlength=len(uniq))
    idcg = _idcg_table(n_t, k)
    has_targets = n_t > 0

    ndcg = np.zeros(len(uniq))
    recall = np.zeros(len(uniq))
    valid = has_targets & (idcg > 0)
    ndcg[valid] = dcg[valid] / idcg[valid]
    recall[has_targets] = hits[has_targets] / n_t[has_targets]

    cond = hits > 0
    return {
        "ndcg@k": float(ndcg[has_targets].mean()) if has_targets.any() else 0.0,
        "recall@k": float(recall[has_targets].mean()) if has_targets.any() else 0.0,
        "ndcg@k_conditional": float(ndcg[cond].mean()) if cond.any() else 0.0,
        "share_nonempty": float(cond.sum() / max(has_targets.sum(), 1)),
        "n_groups": int(has_targets.sum()),
        "n_groups_total": int(len(uniq)),
        "n_rows": int(len(group_ids)),
        "k": int(k),
    }


def average_ndcg_by_group(
    group_ids: np.ndarray,
    scores: np.ndarray,
    rel: np.ndarray,
    k: int = 10,
) -> float:
    """Средний NDCG@k по непустым группам (где есть хотя бы один релевантный)."""
    res = eval_rankings(group_ids, scores, rel, rel, k=k)
    return res["ndcg@k_conditional"]


def hits_at_k(
    group_ids: np.ndarray, scores: np.ndarray, rel: np.ndarray, n_targets: np.ndarray, k: int = 10
) -> int:
    """Суммарное число попаданий целевых объектов в top-k."""
    top_idx, _ = rank_topk(group_ids, scores, k)
    return int(rel[top_idx].sum())
