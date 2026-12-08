"""Модель релевантности пары «объект — кандидат» (relevance).

Идея ДЗ: i2i-списки содержат много «мусорных» соседей (популярные/случайные
объекты). Обучаем модель, которая по паре (source, candidate) предсказывает
связность объектов. Разметка автоматическая: пары из i2i-списков и случайные
пары размечаются по лексико-семантическому сходству текстов
(TF-IDF-косинус содержимого + близость LSA-эмбеддингов). Модель (LightGBM)
учится на уверенных примерах, после чего её выход используется:
* как фильтр i2i-списков (оставляем пары с prob >= tau);
* как признак итогового ранкера.

Все артефакты кладутся в ``artifacts/hw2/``.
"""
from __future__ import annotations

import json
import time

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

from . import features, i2i

CACHE = features.CACHE
SEED = features.SEED
METHODS = ("npmi", "jaccard", "text", "als", "svd")
# методы, которые идут в пул кандидатов (jaccard — для сравнения в анализе)
POOL_METHODS = ("npmi", "text", "als", "svd")


# ---------------------------------------------------------------------------
# Сборка длинной таблицы i2i-пар
# ---------------------------------------------------------------------------
def _long_lists(arrays, n_items: int) -> pl.DataFrame:
    """Все пары (src, cand) из всех i2i-списков в длинном формате."""
    frames = []
    for method in METHODS:
        cand = arrays[f"{method}_cand"]
        score = arrays[f"{method}_score"]
        mask = (cand >= 0).ravel()
        M = cand.shape[1]
        src = np.repeat(np.arange(n_items, dtype=np.int32), M)[mask]
        frames.append(
            pl.DataFrame(
                {
                    "src_idx": src,
                    "cand_idx": cand.ravel()[mask].astype(np.int32),
                    "method": np.full(mask.sum(), method, dtype=object),
                    "score": score.ravel()[mask].astype(np.float32),
                    "rank_norm": (1.0 - np.tile(np.arange(M), n_items)[mask] / M).astype(np.float32),
                }
            )
        )
    return pl.concat(frames)


def build_pair_table(force: bool = False) -> dict:
    """Строит таблицу признаков всех i2i-пар (source, candidate) и разметку."""
    pair_path = CACHE / "pair_table.parquet"
    meta_path = CACHE / "relevance_meta.json"
    if pair_path.exists() and meta_path.exists() and not force:
        return {"pair_table": pl.read_parquet(pair_path), "meta": json.loads(meta_path.read_text())}

    t0 = time.time()
    catalog = features.load_catalog()
    text = features.load_text_features()
    lists = i2i.load_all()
    arr = lists["list"]
    n_items = len(catalog["ids"])
    stats = catalog["stats"]
    sname = catalog["stats_names"]
    stat_idx = {name: i for i, name in enumerate(sname)}

    long = _long_lists(arr, n_items)
    print(f"long pairs: {len(long):,}")
    agg_cols = []
    for method in METHODS:
        agg_cols.append(
            pl.col("score").filter(pl.col("method") == method).max().alias(f"{method}_score")
        )
        agg_cols.append(
            pl.col("rank_norm").filter(pl.col("method") == method).max().alias(f"{method}_rank")
        )
    wide = long.group_by(["src_idx", "cand_idx"]).agg(agg_cols).sort(["src_idx", "cand_idx"])
    print(f"unique pairs: {len(wide):,}")

    # co-occurrence count для пар из NPMI-списка
    cooc_c = arr["cooc_cand"]
    cooc_v = arr["cooc_count"]
    mask = (cooc_c >= 0).ravel()
    cooc = pl.DataFrame(
        {
            "src_idx": np.repeat(np.arange(n_items, dtype=np.int32), cooc_c.shape[1])[mask],
            "cand_idx": cooc_c.ravel()[mask].astype(np.int32),
            "cooc_count": cooc_v.ravel()[mask].astype(np.float32),
        }
    )
    wide = wide.join(cooc, on=["src_idx", "cand_idx"], how="left").with_columns(
        pl.col("cooc_count").fill_null(0.0)
    )

    src = wide["src_idx"].to_numpy()
    cand = wide["cand_idx"].to_numpy()
    # текстовые признаки пары
    tf = features.pair_text_features(text, src, cand)
    # косинусы латентных факторов
    tf["svd_cos"] = features.dense_pair_cos(lists["svd_emb"], src, cand)
    tf["als_cos"] = features.dense_pair_cos(lists["als_emb"], src, cand)
    wide = wide.with_columns([pl.Series(k, v.astype(np.float32)) for k, v in tf.items()])

    # статистики source/candidate
    for prefix, idx in (("src", src), ("cand", cand)):
        for name in ("train_pos", "hist_pos", "pos_rate", "log_pos", "title_len", "content_len"):
            col = stats[:, stat_idx[name]][idx]
            wide = wide.with_columns(pl.Series(f"{prefix}_{name}", col.astype(np.float32)))
    wide = wide.with_columns(
        (pl.col("cand_train_pos") - pl.col("src_train_pos")).alias("pop_diff"),
        (pl.col("cand_pos_rate") - pl.col("src_pos_rate")).alias("pos_rate_diff"),
        (pl.col("content_tfidf_cos") * pl.col("text_emb_cos")).alias("text_sim_prod"),
    )

    # ---- авторазметка релевантности ----
    lex = tf["content_tfidf_cos"]
    sem = tf["text_emb_cos"]
    z = 0.6 * _zscore(lex) + 0.4 * _zscore(sem)
    q_pos, q_neg = np.quantile(z, 0.8), np.quantile(z, 0.3)
    label = np.full(len(z), -1, dtype=np.int8)
    label[z >= q_pos] = 1
    label[z <= q_neg] = 0
    wide = wide.with_columns(pl.Series("rel_strength", z.astype(np.float32)), pl.Series("label", label))

    # разбиение по source-объектам (val-источники не участвуют в обучении)
    val_src = (_hash_src(src) % 5) == 0
    wide = wide.with_columns(pl.Series("is_val", val_src))

    # ---- модель ----
    meta, rel_score = train_relevance_model(wide)
    meta.update(
        {
            "pairs": int(len(wide)),
            "label_pos": int((label == 1).sum()),
            "label_neg": int((label == 0).sum()),
            "label_unlabeled": int((label == -1).sum()),
            "q_pos": float(q_pos),
            "q_neg": float(q_neg),
            "thresholds": {
                "pos_lex_content_cos": float(lex[z >= q_pos].min()),
                "pos_text_emb_cos": float(sem[z >= q_pos].min()),
                "neg_lex_content_cos": float(lex[z <= q_neg].max()),
                "neg_text_emb_cos": float(sem[z <= q_neg].max()),
            },
            "build_seconds": round(time.time() - t0, 1),
        }
    )
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    wide = wide.with_columns(pl.Series("rel_score", rel_score))
    wide.write_parquet(pair_path, compression="zstd")
    return {"pair_table": wide, "meta": meta}


def _zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean()) / (x.std() + 1e-9)


def _hash_src(src: np.ndarray) -> np.ndarray:
    x = src.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    return (x ^ (x >> np.uint64(31))) % np.uint64(5)


FEATURE_COLS = [
    "npmi_score",
    "jaccard_score",
    "text_score",
    "als_score",
    "svd_score",
    "npmi_rank",
    "jaccard_rank",
    "text_rank",
    "als_rank",
    "svd_rank",
    "cooc_count",
    "title_tfidf_cos",
    "content_tfidf_cos",
    "title_jaccard",
    "content_jaccard",
    "text_emb_cos",
    "svd_cos",
    "als_cos",
    "src_train_pos",
    "src_hist_pos",
    "src_pos_rate",
    "src_log_pos",
    "src_title_len",
    "src_content_len",
    "cand_train_pos",
    "cand_hist_pos",
    "cand_pos_rate",
    "cand_log_pos",
    "cand_title_len",
    "cand_content_len",
    "pop_diff",
    "pos_rate_diff",
    "text_sim_prod",
]


def train_relevance_model(wide: pl.DataFrame) -> tuple[dict, np.ndarray]:
    """Обучает регрессию релевантности (цель — ``rel_strength``) и скорит все пары.

    Разметка ``rel_strength`` — стандартизованная лексико-семантическая
    близость пары (TF-IDF-косинус содержимого + косинус LSA-эмбеддингов).
    Модель учится предсказывать эту величину по всем признакам пары, включая
    i2i-скоры и статистики объектов; её выход используется как скор
    релевантности и как фильтр i2i-списков.
    """
    from scipy.stats import spearmanr

    tr = wide.filter(~pl.col("is_val"))
    va = wide.filter(pl.col("is_val"))
    Xtr = tr.select(FEATURE_COLS).to_numpy().astype(np.float32)
    ytr = tr["rel_strength"].to_numpy().astype(np.float32)
    Xva = va.select(FEATURE_COLS).to_numpy().astype(np.float32)
    yva = va["rel_strength"].to_numpy().astype(np.float32)

    model = lgb.LGBMRegressor(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=100,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=SEED,
        n_jobs=8,
        verbosity=-1,
    )
    model.fit(Xtr, ytr)
    pred_va = model.predict(Xva)
    spearman = float(spearmanr(yva, pred_va).statistic)
    mae = float(np.abs(pred_va - yva).mean())
    rmse = float(np.sqrt(((pred_va - yva) ** 2).mean()))

    Xall = wide.select(FEATURE_COLS).to_numpy().astype(np.float32)
    scores_all = model.predict(Xall).astype(np.float32)
    imp = sorted(zip(FEATURE_COLS, model.feature_importances_.tolist()), key=lambda t: -t[1])
    model.booster_.save_model(str(CACHE / "relevance_model.txt"))
    return {
        "model": "lightgbm_regressor",
        "target": "rel_strength (lexico-semantic similarity)",
        "spearman_val": round(spearman, 4),
        "mae_val": round(mae, 4),
        "rmse_val": round(rmse, 4),
        "n_train": int(len(tr)),
        "n_val": int(len(va)),
        "n_estimators": int(model.n_estimators),
        "top_features": [{"feature": f, "importance": int(v)} for f, v in imp[:12]],
    }, scores_all


def retrain_model() -> dict:
    """Переобучает relevance-модель по готовой pair_table и обновляет rel_score."""
    pair_path = CACHE / "pair_table.parquet"
    wide = pl.read_parquet(pair_path)
    wide = wide.drop([c for c in ("rel_prob", "rel_score") if c in wide.columns])
    meta, prob = train_relevance_model(wide)
    wide = wide.with_columns(pl.Series("rel_score", prob))
    wide.write_parquet(pair_path, compression="zstd")
    old = json.loads((CACHE / "relevance_meta.json").read_text(encoding="utf-8"))
    meta.update({k: old[k] for k in ("pairs", "label_pos", "label_neg", "label_unlabeled", "q_pos", "q_neg", "thresholds", "build_seconds")})
    (CACHE / "relevance_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    build_rel_lookup(wide)
    return meta


def build_rel_lookup(pair_table: pl.DataFrame | None = None) -> dict:
    """Компактный lookup (src, cand) -> rel_score для быстрой фильтрации списков."""
    if pair_table is None:
        pair_table = pl.read_parquet(CACHE / "pair_table.parquet")
    n_items = int(max(pair_table["src_idx"].max(), pair_table["cand_idx"].max())) + 1
    keys = (
        pair_table["src_idx"].to_numpy().astype(np.int64) * n_items
        + pair_table["cand_idx"].to_numpy().astype(np.int64)
    )
    order = np.argsort(keys)
    keys = keys[order]
    scores = pair_table["rel_score"].to_numpy().astype(np.float32)[order]
    np.savez_compressed(CACHE / "rel_lookup.npz", keys=keys, scores=scores, n_items=np.int64(n_items))
    return {"keys": keys, "scores": scores, "n_items": n_items}


def load_rel_lookup() -> dict:
    path = CACHE / "rel_lookup.npz"
    if not path.exists():
        return build_rel_lookup()
    z = np.load(path)
    return {"keys": z["keys"], "scores": z["scores"], "n_items": int(z["n_items"])}


def lookup_rel(lookup: dict, src: np.ndarray, cand: np.ndarray) -> np.ndarray:
    """Вероятности релевантности для пар; nan, если пары нет в таблице."""
    key = src.astype(np.int64) * lookup["n_items"] + cand.astype(np.int64)
    pos = np.searchsorted(lookup["keys"], key)
    pos = np.clip(pos, 0, len(lookup["keys"]) - 1)
    ok = lookup["keys"][pos] == key
    out = np.full(len(key), np.nan, dtype=np.float32)
    out[ok] = lookup["scores"][pos[ok]]
    return out


if __name__ == "__main__":
    build_pair_table(force=True)
    build_rel_lookup()


def ensure(force: bool = False) -> dict:
    """Гарантирует наличие pair_table/rel_lookup и возвращает метаданные модели."""
    if force or not (CACHE / "pair_table.parquet").exists():
        build_pair_table(force=force)
    return json.loads((CACHE / "relevance_meta.json").read_text(encoding="utf-8"))
