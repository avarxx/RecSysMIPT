"""Признаки объектов и пользователей, текстовые представления объектов.

Модуль отвечает за:
* каталог объектов подвыборки и их статистики (популярность, доля единиц);
* статистики пользователей (длина истории, активность, доля лайков);
* текстовые представления объектов: TF-IDF по заголовкам и содержимому,
  бинарные мешки слов для Jaccard, плотные LSA-эмбеддинги текста;
* пересчёт признаков пары объектов (косинусы, Jaccard) батчами.

Все артефакты кешируются в ``artifacts/hw2/`` и не коммитятся в репозиторий.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "artifacts" / "hw2"
ZEN_CACHE = ROOT / "artifacts" / "zen_cache"
SEED = 42

RUS_STOPWORDS = """
и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по
только ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли
если уже или ни быть был него до вас нибудь опять уж вам ведь там потом себя
ничего ей может они тут где есть надо ней для мы тебя их чем была сам чтоб без
будто чего раз тоже себе под будет ж тогда кто этот того потому этого какой
совсем ним здесь этом один почти мой тем чтобы нее сейчас были куда зачем всех
никогда можно при наконец два об другой хоть после над больше тот через эти нас
про всего них какая много разве три эту моя впрочем хорошо свою этой перед
иногда лучше чуть том нельзя такой им более всегда конечно всю между
"""
RUS_STOPWORDS = RUS_STOPWORDS.split()


# ---------------------------------------------------------------------------
# Каталог и статистики
# ---------------------------------------------------------------------------
def load_catalog() -> dict:
    """Каталог подвыборки, отсортированный по itemId, + статистики объектов.

    Возвращает dict:
    ``df`` (polars DataFrame в порядке ``ids``), ``ids`` (np.int64),
    ``id2idx`` (np.int32 для каждого ids), ``stats`` (np.float32 матрица
    признаков объектов), ``stats_names``.
    """
    items = pl.read_parquet(ZEN_CACHE / "subsample_items.parquet").select(
        ["itemId", "title", "content", "title_len", "content_len"]
    )
    splits = pl.read_parquet(ZEN_CACHE / "subsample_splits.parquet")
    train = splits.filter(pl.col("split") == 0)
    item_stats = (
        train.group_by("itemId")
        .agg(
            pl.len().alias("n_train"),
            (pl.col("label") == 1).sum().alias("train_pos"),
            ((pl.col("part") == "history") & (pl.col("label") == 1)).sum().alias("hist_pos"),
        )
        .with_columns(
            (pl.col("train_pos") / pl.col("n_train")).alias("pos_rate"),
            (pl.col("train_pos") + 1).log().alias("log_pos"),
        )
    )
    df = items.join(item_stats, on="itemId", how="left").sort("itemId")
    ids = df["itemId"].to_numpy().astype(np.int64)
    stats = (
        df.select(
            [
                pl.col("train_pos").fill_null(0).cast(pl.Float32),
                pl.col("hist_pos").fill_null(0).cast(pl.Float32),
                pl.col("n_train").fill_null(0).cast(pl.Float32),
                pl.col("pos_rate").fill_null(0).cast(pl.Float32),
                pl.col("log_pos").fill_null(0).cast(pl.Float32),
                pl.col("title_len").cast(pl.Float32),
                pl.col("content_len").cast(pl.Float32),
            ]
        )
        .to_numpy()
        .astype(np.float32)
    )
    stats_names = [
        "train_pos",
        "hist_pos",
        "n_train",
        "pos_rate",
        "log_pos",
        "title_len",
        "content_len",
    ]
    return {
        "df": df,
        "ids": ids,
        "id2idx": {int(v): i for i, v in enumerate(ids)},
        "stats": stats,
        "stats_names": stats_names,
    }


def to_idx(ids: np.ndarray, catalog: dict) -> np.ndarray:
    """itemId -> индекс в каталоге (searchsorted по отсортированным ids)."""
    pos = np.searchsorted(catalog["ids"], ids)
    out = np.full(len(ids), -1, dtype=np.int64)
    ok = (pos < len(catalog["ids"])) & (catalog["ids"][np.clip(pos, 0, len(catalog["ids"]) - 1)] == ids)
    out[ok] = pos[ok]
    return out


def load_user_stats() -> dict:
    """Статистики пользователей и их порядок (отсортированные userId)."""
    splits = pl.read_parquet(ZEN_CACHE / "subsample_splits.parquet")
    users = pl.read_parquet(ZEN_CACHE / "subsample_users.parquet")
    per_part = splits.group_by("userId").agg(
        (pl.col("part") == "history").sum().alias("n_history_events"),
        ((pl.col("part") == "history") & (pl.col("label") == 1)).sum().alias("history_len"),
        (pl.col("split") == 0).sum().alias("n_train_ratings"),
        ((pl.col("split") == 0) & (pl.col("label") == 1)).sum().alias("n_train_pos"),
        ((pl.col("part") == "train") & (pl.col("label") == 1)).sum().alias("n_fit_pos"),
        ((pl.col("part") == "valid") & (pl.col("label") == 1)).sum().alias("n_valid_pos"),
        ((pl.col("split") == 1) & (pl.col("label") == 1)).sum().alias("n_test_pos"),
        (pl.col("split") == 1).sum().alias("n_test_ratings"),
    )
    df = users.join(per_part, on="userId", how="left").sort("userId")
    df = df.with_columns(
        (pl.col("n_train_pos") / pl.col("n_train_ratings")).alias("pos_rate"),
        (
            (pl.col("n_train_pos") - pl.col("n_fit_pos") - pl.col("n_valid_pos"))
            / pl.col("n_history_events").clip(1)
        ).alias("hist_pos_rate"),
    )
    users_ids = df["userId"].to_numpy().astype(np.int64)
    stats = (
        df.select(
            [
                pl.col("history_len").fill_null(0).cast(pl.Float32),
                pl.col("n_train_ratings").fill_null(0).cast(pl.Float32),
                pl.col("n_train_pos").fill_null(0).cast(pl.Float32),
                pl.col("pos_rate").fill_null(0).cast(pl.Float32),
                pl.col("n_fit_pos").fill_null(0).cast(pl.Float32),
                pl.col("n_valid_pos").fill_null(0).cast(pl.Float32),
                pl.col("n_test_pos").fill_null(0).cast(pl.Float32),
            ]
        )
        .to_numpy()
        .astype(np.float32)
    )
    stats[:, 0] = np.log1p(stats[:, 0])
    stats[:, 1] = np.log1p(stats[:, 1])
    return {
        "df": df,
        "ids": users_ids,
        "id2idx": {int(v): i for i, v in enumerate(users_ids)},
        "stats": stats,
        "stats_names": [
            "log_history_len",
            "log_n_train_ratings",
            "n_train_pos",
            "pos_rate",
            "n_fit_pos",
            "n_valid_pos",
            "n_test_pos",
        ],
    }


# ---------------------------------------------------------------------------
# Текстовые представления
# ---------------------------------------------------------------------------
def _vectorizers() -> dict:
    common = dict(
        lowercase=True,
        stop_words=RUS_STOPWORDS,
        dtype=np.float32,
        token_pattern=r"(?u)\b\w\w+\b",
    )
    return {
        "title": TfidfVectorizer(min_df=3, max_features=60_000, sublinear_tf=True, **common),
        "content": TfidfVectorizer(min_df=20, max_features=120_000, sublinear_tf=True, **common),
    }


def build_text_features(force: bool = False) -> dict:
    """Строит и кеширует TF-IDF/Jaccard/эмбеддинги текстов объектов."""
    paths = {
        "title_tfidf": CACHE / "tfidf_title.npz",
        "content_tfidf": CACHE / "tfidf_content.npz",
        "text_emb": CACHE / "text_emb.npy",
        "meta": CACHE / "text_meta.json",
    }
    if all(p.exists() for p in paths.values()) and not force:
        return load_text_features()

    CACHE.mkdir(parents=True, exist_ok=True)
    catalog = load_catalog()
    titles = catalog["df"]["title"].fill_null("").to_list()
    contents = catalog["df"]["content"].fill_null("").to_list()
    texts = {"title": titles, "content": [c[:2000] for c in contents]}

    mats = {}
    for name, vec in _vectorizers().items():
        X = vec.fit_transform(texts[name])
        mats[name] = X.astype(np.float32)
    # бинарные мешки слов (для Jaccard) — из тех же словарей
    bin_mats = {}
    for name, X in mats.items():
        B = X.copy().tocsr()
        B.data[:] = 1.0
        B.sort_indices()
        bin_mats[name] = B
        sp.save_npz(CACHE / f"bin_{name}.npz", B)
    sp.save_npz(paths["title_tfidf"], mats["title"])
    sp.save_npz(paths["content_tfidf"], mats["content"])

    # LSA-эмбеддинги: конкатенация заголовка (с весом 2) и начала текста
    X_all = sp.hstack([mats["title"] * 2.0, mats["content"]], format="csr")
    X_all = normalize(X_all)
    svd = TruncatedSVD(n_components=64, n_iter=6, random_state=SEED)
    U = svd.fit_transform(X_all)
    emb = U.astype(np.float32)
    emb = normalize(emb)
    np.save(paths["text_emb"], emb)
    meta = {
        "svd_explained_variance": float(svd.explained_variance_ratio_.sum()),
        "title_vocab": int(mats["title"].shape[1]),
        "content_vocab": int(mats["content"].shape[1]),
        "content_chars": 2000,
        "n_items": int(len(catalog["ids"])),
    }
    paths["meta"].write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return load_text_features()


def load_text_features() -> dict:
    """Загружает текстовые представления из кеша (строит, если кеша нет)."""
    paths = {
        "title_tfidf": CACHE / "tfidf_title.npz",
        "content_tfidf": CACHE / "tfidf_content.npz",
        "text_emb": CACHE / "text_emb.npy",
        "meta": CACHE / "text_meta.json",
    }
    if not all(p.exists() for p in paths.values()):
        return build_text_features()
    title_tfidf = sp.load_npz(paths["title_tfidf"]).tocsr()
    content_tfidf = sp.load_npz(paths["content_tfidf"]).tocsr()
    title_bin = sp.load_npz(CACHE / "bin_title.npz").tocsr()
    content_bin = sp.load_npz(CACHE / "bin_content.npz").tocsr()
    return {
        "title_tfidf": title_tfidf,
        "content_tfidf": content_tfidf,
        "title_bin": title_bin,
        "content_bin": content_bin,
        "title_len": np.diff(title_tfidf.indptr).astype(np.float32),
        "content_len": np.diff(content_tfidf.indptr).astype(np.float32),
        "text_emb": np.load(paths["text_emb"]),
        "meta": json.loads(paths["meta"].read_text(encoding="utf-8")),
    }


# ---------------------------------------------------------------------------
# Признаки пары объектов
# ---------------------------------------------------------------------------
def sparse_pair_dot(X: sp.csr_matrix, src: np.ndarray, cand: np.ndarray, batch: int = 100_000) -> np.ndarray:
    """Поэлементное скалярное произведение строк X[src] и X[cand] батчами."""
    out = np.empty(len(src), dtype=np.float32)
    for lo in range(0, len(src), batch):
        hi = min(lo + batch, len(src))
        A = X[src[lo:hi]]
        B = X[cand[lo:hi]]
        M = A.multiply(B)
        out[lo:hi] = np.asarray(M.sum(axis=1)).ravel().astype(np.float32)
    return out


def sparse_pair_jaccard(
    Xb: sp.csr_matrix, lens: np.ndarray, src: np.ndarray, cand: np.ndarray, batch: int = 100_000
) -> np.ndarray:
    """Jaccard бинарных мешков слов для пар строк Xb[src], Xb[cand]."""
    inter = sparse_pair_dot(Xb, src, cand, batch)
    union = lens[src] + lens[cand] - inter
    return (inter / np.maximum(union, 1e-9)).astype(np.float32)


def dense_pair_cos(emb: np.ndarray, src: np.ndarray, cand: np.ndarray) -> np.ndarray:
    """Косинус плотных (уже L2-нормированных) эмбеддингов для пар."""
    return np.einsum("ij,ij->i", emb[src], emb[cand]).astype(np.float32)


def pair_text_features(text: dict, src: np.ndarray, cand: np.ndarray) -> dict[str, np.ndarray]:
    """Все текстовые признаки пары объектов: косинусы TF-IDF, Jaccard, LSA-косинус."""
    return {
        "title_tfidf_cos": sparse_pair_dot(text["title_tfidf"], src, cand),
        "content_tfidf_cos": sparse_pair_dot(text["content_tfidf"], src, cand, batch=40_000),
        "title_jaccard": sparse_pair_jaccard(text["title_bin"], text["title_len"], src, cand),
        "content_jaccard": sparse_pair_jaccard(text["content_bin"], text["content_len"], src, cand, batch=40_000),
        "text_emb_cos": dense_pair_cos(text["text_emb"], src, cand),
    }


if __name__ == "__main__":
    import time

    t0 = time.time()
    feat = build_text_features(force=True)
    print("text meta:", feat["meta"], "seconds:", round(time.time() - t0, 1))
