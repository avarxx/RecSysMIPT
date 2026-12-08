"""Построение i2i-списков: co-visitation (Jaccard/NPMI), SVD, ALS, контент.

Каждый метод возвращает для объекта-источника ``s`` top-M ближайших объектов
``c`` со скором похожести. Списки считаются по истории пользователей
(``trainRatings``, часть ``history``) — тестовые оценки не используются.

Методы (все — из курса «РекСис»):
* ``jaccard`` — Жаккар по множествам пользователей, лайкнувших объекты
  (неделя 1/3);
* ``npmi`` — нормированная точечная взаимная информация (неделя 1/3);
* ``svd`` — косинус латентных факторов SVD матрицы user-item (неделя 1/3);
* ``als`` — косинус айтемных факторов iALS (``implicit``, неделя 3);
* ``text`` — косинус LSA-эмбеддингов текста (контентная модель).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
from implicit.als import AlternatingLeastSquares
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from . import features

CACHE = features.CACHE
ZEN_CACHE = features.ZEN_CACHE
SEED = features.SEED

# top-M для разных методов (длина i2i-списка)
M_LIST = {"jaccard": 40, "npmi": 50, "svd": 30, "als": 30, "text": 30}
MIN_COOC = 1


# ---------------------------------------------------------------------------
# Матрица истории
# ---------------------------------------------------------------------------
def build_history_matrix(catalog: dict) -> tuple[sp.csr_matrix, np.ndarray]:
    """Бинарная матрица (users x items) по позитивам истории.

    Для отобранных (evaluated) пользователей берём только history-часть
    trainRatings, чтобы fit/valid/test-позитивы не участвовали в i2i
    (против утечки). Для остальных пользователей датасета берём все позитивы
    trainRatings: их таргеты не оцениваются, поэтому это легально и даёт
    существенно более богатую co-visitation-статистику.
    """
    splits = pl.read_parquet(ZEN_CACHE / "subsample_splits.parquet")
    hist = splits.filter((pl.col("part") == "history") & (pl.col("label") == 1))
    eval_users = np.sort(splits["userId"].unique().to_numpy()).astype(np.int64)
    n_eval = len(eval_users)

    interactions = pl.read_parquet(ZEN_CACHE / "interactions.parquet")
    catalog_ids = pl.Series(catalog["ids"].tolist())
    others = interactions.filter(
        (pl.col("split") == 0)
        & (pl.col("label") == 1)
        & (pl.col("itemId").is_in(catalog_ids, nulls_equal=False))
        & (~pl.col("userId").is_in(pl.Series(eval_users.tolist()), nulls_equal=False))
    )
    other_users = np.sort(others["userId"].unique().to_numpy()).astype(np.int64)
    users = np.concatenate([eval_users, other_users])

    uid_eval = np.searchsorted(eval_users, hist["userId"].to_numpy())
    iid_eval = features.to_idx(hist["itemId"].to_numpy(), catalog)
    uid_other = n_eval + np.searchsorted(other_users, others["userId"].to_numpy())
    iid_other = features.to_idx(others["itemId"].to_numpy(), catalog)
    rows = np.concatenate([uid_eval, uid_other])
    cols = np.concatenate([iid_eval, iid_other])
    X = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(len(users), len(catalog["ids"])),
    )
    X.sum_duplicates()
    X.data[:] = 1.0
    print(f"history matrix: users={len(users)} (eval {n_eval}), items={len(catalog['ids'])}, "
          f"positives={len(rows)}")
    return X, users


# ---------------------------------------------------------------------------
# Co-visitation: Jaccard / NPMI
# ---------------------------------------------------------------------------
def build_covisitation_lists(
    X: sp.csr_matrix, n_items: int, *, block: int = 1000
) -> dict[str, np.ndarray]:
    """Top-M i2i по co-visitation для всех объектов (блочно, без плотной матрицы)."""
    n = np.asarray(X.sum(axis=0)).ravel().astype(np.float64)
    n_users = X.shape[0]
    out = {}
    for method in ("jaccard", "npmi"):
        M = M_LIST[method]
        out[f"{method}_cand"] = np.full((n_items, M), -1, dtype=np.int32)
        out[f"{method}_score"] = np.zeros((n_items, M), dtype=np.float32)
    out["cooc_cand"] = np.full((n_items, M_LIST["npmi"]), -1, dtype=np.int32)
    out["cooc_count"] = np.zeros((n_items, M_LIST["npmi"]), dtype=np.float32)

    t0 = time.time()
    for lo in range(0, n_items, block):
        hi = min(lo + block, n_items)
        inter = (X[:, lo:hi].T @ X).tocsr()  # (block, n_items)
        for r in range(hi - lo):
            i = lo + r
            s, e = inter.indptr[r], inter.indptr[r + 1]
            if s == e:
                continue
            cols = inter.indices[s:e].astype(np.int64)
            cnt = inter.data[s:e].astype(np.float64)
            mask = (cols != i) & (cnt >= MIN_COOC)
            cols, cnt = cols[mask], cnt[mask]
            if not len(cols):
                continue
            pi = max(n[i], 1.0) / n_users
            pj = np.maximum(n[cols], 1.0) / n_users
            pij = cnt / n_users
            with np.errstate(divide="ignore", invalid="ignore"):
                npmi = np.log(pij / (pi * pj)) / (-np.log(pij))
            npmi = np.nan_to_num(npmi, nan=0.0, posinf=0.0, neginf=0.0)
            jacc = cnt / np.maximum(n[i] + n[cols] - cnt, 1e-9)

            for method, vals in (("npmi", npmi), ("jaccard", jacc)):
                M = M_LIST[method]
                if len(cols) > M:
                    top = np.argpartition(-vals, M)[:M]
                else:
                    top = np.arange(len(cols))
                order = top[np.argsort(-vals[top])]
                k = min(len(order), M)
                out[f"{method}_cand"][i, :k] = cols[order[:k]]
                out[f"{method}_score"][i, :k] = vals[order[:k]].astype(np.float32)
                if method == "npmi":
                    out["cooc_cand"][i, :k] = cols[order[:k]]
                    out["cooc_count"][i, :k] = cnt[order[:k]].astype(np.float32)
    print(f"co-visitation lists: {time.time() - t0:.1f}s")
    return out


# ---------------------------------------------------------------------------
# Списки по эмбеддингам (SVD / ALS / текст)
# ---------------------------------------------------------------------------
def build_embedding_lists(
    emb: np.ndarray, M: int, *, block: int = 512, name: str = ""
) -> dict[str, np.ndarray]:
    """Top-M косинусных соседей для каждого объекта по плотным эмбеддингам."""
    emb = np.ascontiguousarray(emb.astype(np.float32))
    n_items = emb.shape[0]
    cand = np.full((n_items, M), -1, dtype=np.int32)
    score = np.zeros((n_items, M), dtype=np.float32)
    t0 = time.time()
    for lo in range(0, n_items, block):
        hi = min(lo + block, n_items)
        S = emb[lo:hi] @ emb.T  # (b, n_items)
        rows = np.arange(hi - lo)
        S[rows, np.arange(lo, hi)] = -np.inf  # убрать self
        if n_items > M:
            part = np.argpartition(-S, M, axis=1)[:, :M]
        else:
            part = np.tile(np.arange(n_items), (hi - lo, 1))
        vals = np.take_along_axis(S, part, axis=1)
        order = np.argsort(-vals, axis=1)
        cand[lo:hi] = np.take_along_axis(part, order, axis=1)
        score[lo:hi] = np.take_along_axis(vals, order, axis=1)
    print(f"embedding lists [{name}]: {time.time() - t0:.1f}s")
    return {f"{name}_cand": cand, f"{name}_score": score}


def list_stats(arrays: dict, n_items: int, catalog: dict | None = None) -> dict:
    """Статистика i2i-списков: средняя длина, покрытие, самопересечения."""
    stats = {}
    for method in ("jaccard", "npmi", "svd", "als", "text"):
        c = arrays[f"{method}_cand"]
        lens = (c >= 0).sum(axis=1)
        stats[method] = {
            "mean_len": round(float(lens.mean()), 2),
            "median_len": float(np.median(lens)),
            "items_with_list": int((lens > 0).sum()),
            "items_share": round(float((lens > 0).mean()), 4),
        }
    return stats


# ---------------------------------------------------------------------------
# Основная сборка
# ---------------------------------------------------------------------------
def build_all(force: bool = False) -> dict:
    """Считает и кеширует все i2i-списки + эмбеддинги."""
    paths = {
        "lists": CACHE / "i2i_lists.npz",
        "svd_emb": CACHE / "i2i_svd_emb.npy",
        "als_emb": CACHE / "i2i_als_emb.npy",
    }
    meta_path = CACHE / "i2i_meta.json"
    if all(p.exists() for p in paths.values()) and meta_path.exists() and not force:
        return load_all()

    t_all = time.time()
    CACHE.mkdir(parents=True, exist_ok=True)
    catalog = features.load_catalog()
    text = features.load_text_features()
    n_items = len(catalog["ids"])
    X, users = build_history_matrix(catalog)

    arrays = build_covisitation_lists(X, n_items)

    # SVD латентных факторов user-item
    svd = TruncatedSVD(n_components=64, n_iter=7, random_state=SEED)
    svd.fit(X)
    svd_emb = normalize(svd.components_.T.astype(np.float32))
    arrays.update(build_embedding_lists(svd_emb, M_LIST["svd"], name="svd"))

    # iALS
    t0 = time.time()
    als = AlternatingLeastSquares(
        factors=64,
        regularization=0.05,
        alpha=10.0,
        iterations=15,
        random_state=SEED,
        calculate_training_loss=False,
    )
    als.fit(X)
    als_emb = normalize(als.item_factors.astype(np.float32))
    print(f"ALS fit: {time.time() - t0:.1f}s")
    arrays.update(build_embedding_lists(als_emb, M_LIST["als"], name="als"))

    # контентные списки по LSA-эмбеддингам текста
    arrays.update(build_embedding_lists(text["text_emb"], M_LIST["text"], name="text"))

    np.savez_compressed(paths["lists"], **arrays)
    np.save(paths["svd_emb"], svd_emb)
    np.save(paths["als_emb"], als_emb)
    meta = {
        "params": {
            "M_list": M_LIST,
            "min_cooc": MIN_COOC,
            "n_users_history": int(X.shape[0]),
            "n_items": int(n_items),
            "history_positives": int(X.nnz),
            "seed": SEED,
        },
        "list_stats": list_stats(arrays, n_items, catalog),
        "timing_seconds": round(time.time() - t_all, 1),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return load_all()


def load_all() -> dict:
    """Загружает i2i-списки, эмбеддинги и метаданные."""
    out = {
        "list": np.load(CACHE / "i2i_lists.npz"),
        "svd_emb": np.load(CACHE / "i2i_svd_emb.npy"),
        "als_emb": np.load(CACHE / "i2i_als_emb.npy"),
        "meta": json.loads((CACHE / "i2i_meta.json").read_text(encoding="utf-8")),
    }
    return out


def method_candidates(arrays: dict, method: str) -> tuple[np.ndarray, np.ndarray]:
    """Удобный доступ: (cand_idx, score) для метода."""
    return arrays[f"{method}_cand"], arrays[f"{method}_score"]


if __name__ == "__main__":
    build_all(force=True)


# ---------------------------------------------------------------------------
# Lookup: (source, candidate) -> score/rank для произвольных пар
# ---------------------------------------------------------------------------
LOOKUP_METHODS = ("npmi", "jaccard", "text", "als", "svd")


def build_lookup(force: bool = False) -> dict:
    """Кеширует отсортированные ключи пар и скоры по каждому i2i-методу."""
    path = CACHE / "i2i_lookup.npz"
    if path.exists() and not force:
        return load_lookup()
    arrays = load_all()["list"]
    n_items = len(features.load_catalog()["ids"])
    out = {}
    for method in LOOKUP_METHODS:
        cand = arrays[f"{method}_cand"]
        score = arrays[f"{method}_score"]
        M = cand.shape[1]
        mask = (cand >= 0).ravel()
        src = np.repeat(np.arange(n_items, dtype=np.int64), M)[mask]
        cnd = cand.ravel()[mask].astype(np.int64)
        keys = src * n_items + cnd
        order = np.argsort(keys)
        out[f"{method}_keys"] = keys[order]
        out[f"{method}_scores"] = score.ravel()[mask][order].astype(np.float32)
        out[f"{method}_ranks"] = np.tile(np.arange(M, dtype=np.int16), n_items)[mask][order]
    out["n_items"] = np.array([n_items], dtype=np.int64)
    np.savez_compressed(path, **out)
    return out


def load_lookup() -> dict:
    path = CACHE / "i2i_lookup.npz"
    if not path.exists():
        return build_lookup()
    z = np.load(path)
    out = {k: z[k] for k in z.files if k != "n_items"}
    out["n_items"] = int(z["n_items"][0])
    return out


def lookup(lookup: dict, method: str, src: np.ndarray, cand: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Скор и ранг пары (src, cand) в списке метода; 0, если пары нет."""
    keys, scores, ranks = lookup[f"{method}_keys"], lookup[f"{method}_scores"], lookup[f"{method}_ranks"]
    n = lookup["n_items"]
    key = src.astype(np.int64) * n + cand.astype(np.int64)
    pos = np.searchsorted(keys, key)
    pos = np.clip(pos, 0, len(keys) - 1)
    ok = keys[pos] == key
    out_s = np.zeros(len(key), dtype=np.float32)
    out_r = np.full(len(key), -1, dtype=np.int16)
    out_s[ok] = scores[pos[ok]]
    out_r[ok] = ranks[pos[ok]]
    return out_s, out_r
