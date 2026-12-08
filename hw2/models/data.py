"""Загрузка, парсинг и подготовка данных Дзена для ДЗ2.

Формат исходных файлов
----------------------
``user_ratings.gz`` — CSV с колонками ``userId``, ``trainRatings``, ``testRatings``.
Поле ``*Ratings`` — словарь Python-литерал ``{'<itemId>': 0/1, ...}``.
Оценка 1 — объект понравился пользователю, 0 — не понравился.
``item_meta.gz`` — CSV с колонками ``itemId``, ``title``, ``content`` (метаданные
объектов: заголовок и текст статьи).
``item_counts.csv`` — вспомогательная статистика популярности объектов.

Пайплайн подготовки:
1. ``prepare_raw_cache()`` — тяжёлый однократный парсинг gzip-файлов в parquet-кэш
   (``artifacts/zen_cache/``).
2. ``load_raw()`` — загрузка parquet-кэша.
3. ``make_subsample()`` — воспроизводимая подвыборка пользователей/объектов.
4. ``assign_splits()`` — воспроизводимое разбиение внутри пользователя
   (история / обучение аттрактивности / валидация), testRatings не трогаем.

Данные в репозиторий не коммитятся: ``data/`` и ``artifacts/`` в .gitignore.
"""
from __future__ import annotations

import ast
import csv
import gzip
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Iterator

import numpy as np
import polars as pl

# ---------------------------------------------------------------------------
# Пути: hw2/models/data.py -> root = RecSysMIPT
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "zen_dataset"
CACHE_DIR = ROOT / "artifacts" / "zen_cache"
RAW_USERS = DATA_DIR / "user_ratings.gz"
RAW_META = DATA_DIR / "item_meta.gz"
RAW_COUNTS = DATA_DIR / "item_counts.csv"

SEED = 42
_PAIR_RE = re.compile(rb"'(-?\d{1,19})': ([01])")
_ID_RE = re.compile(rb"'(-?\d{1,19})'")


# ---------------------------------------------------------------------------
# Одноразовый парсинг исходных gzip-файлов в parquet
# ---------------------------------------------------------------------------
def _iter_rating_rows(path: Path) -> Iterator[tuple[int, bytes, bytes]]:
    """Потоково читает user_ratings.gz: (userId, train_str, test_str)."""
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        assert header[1] == "userId", header
        for row in reader:
            yield int(row[1]), row[2].encode(), row[3].encode()


def parse_ratings(
    raw_path: Path = RAW_USERS,
    out_path: Path = CACHE_DIR / "interactions.parquet",
    users_path: Path = CACHE_DIR / "users.parquet",
    chunk_rows: int = 4_000_000,
) -> dict:
    """Парсит ``user_ratings.gz`` в длинную таблицу взаимодействий.

    Возвращает словарь со статистикой: число пользователей, train/test
    взаимодействий, доля положительных оценок.
    """
    t0 = time.time()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    parts: list[Path] = []

    user_ids: list[int] = []
    uid_buf, item_buf, label_buf, split_buf = [], [], [], []
    n_buf = 0
    n_train = n_test = n_pos = 0

    def flush() -> None:
        nonlocal uid_buf, item_buf, label_buf, split_buf, n_buf
        if not n_buf:
            return
        part = out_path.parent / f"_interactions_part_{len(parts):04d}.parquet"
        pl.DataFrame(
            {
                "userId": np.concatenate(uid_buf).astype(np.int64),
                "itemId": np.concatenate(item_buf).astype(np.int64),
                "label": np.concatenate(label_buf).astype(np.int8),
                "split": np.concatenate(split_buf).astype(np.int8),
            }
        ).write_parquet(part, compression="zstd")
        parts.append(part)
        uid_buf, item_buf, label_buf, split_buf = [], [], [], []
        n_buf = 0

    for uid, train_s, test_s in _iter_rating_rows(raw_path):
        user_ids.append(uid)
        for split_id, blob in ((0, train_s), (1, test_s)):
            pairs = _PAIR_RE.findall(blob)
            if not pairs:
                continue
            items = np.fromiter((int(p[0]) for p in pairs), dtype=np.int64, count=len(pairs))
            labels = np.fromiter((1 if p[1] == b"1" else 0 for p in pairs), dtype=np.int8, count=len(pairs))
            uid_buf.append(np.full(len(items), uid, dtype=np.int64))
            item_buf.append(items)
            label_buf.append(labels)
            split_buf.append(np.full(len(items), split_id, dtype=np.int8))
            n_buf += len(items)
            if split_id == 0:
                n_train += len(items)
            else:
                n_test += len(items)
            n_pos += int(labels.sum())
        if n_buf >= chunk_rows:
            flush()
    flush()

    # склеиваем части в один файл
    pl.scan_parquet([str(p) for p in parts]).sink_parquet(out_path, compression="zstd")
    for p in parts:
        p.unlink()

    users = (
        pl.scan_parquet(out_path)
        .group_by("userId")
        .agg(
            pl.len().alias("n_ratings"),
            (pl.col("split") == 0).sum().alias("train_len"),
            (pl.col("split") == 1).sum().alias("test_len"),
            ((pl.col("split") == 0) & (pl.col("label") == 1)).sum().alias("train_pos"),
            ((pl.col("split") == 1) & (pl.col("label") == 1)).sum().alias("test_pos"),
            ((pl.col("split") == 0) & (pl.col("label") == 0)).sum().alias("train_neg"),
            ((pl.col("split") == 1) & (pl.col("label") == 0)).sum().alias("test_neg"),
        )
        .collect()
    )
    users.write_parquet(users_path, compression="zstd")

    stats = {
        "users": len(user_ids),
        "train_interactions": n_train,
        "test_interactions": n_test,
        "interactions": n_train + n_test,
        "positive_share": round(n_pos / (n_train + n_test), 4),
        "parse_seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(stats, ensure_ascii=False))
    return stats


def parse_item_meta(
    raw_path: Path = RAW_META,
    out_path: Path = CACHE_DIR / "items.parquet",
) -> dict:
    """Парсит ``item_meta.gz``: itemId, title, content и длины текстов."""
    t0 = time.time()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    items = (
        pl.read_csv(raw_path, encoding="utf8-lossy")
        .drop("")
        .select(
            pl.col("itemId").cast(pl.Int64),
            pl.col("title").fill_null("").cast(pl.Utf8),
            pl.col("content").fill_null("").cast(pl.Utf8),
        )
        .with_columns(
            pl.col("title").str.strip_chars().alias("title"),
            pl.col("content").str.strip_chars().alias("content"),
        )
        .with_columns(
            pl.col("title").str.len_chars().alias("title_len"),
            pl.col("content").str.len_chars().alias("content_len"),
        )
        .unique(subset=["itemId"], keep="first")
    )
    items.write_parquet(out_path, compression="zstd")
    stats = {
        "items": items.height,
        "with_title": int((items["title_len"] > 0).sum()),
        "with_content": int((items["content_len"] > 0).sum()),
        "content_len_median": float(items["content_len"].median()),
        "parse_seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(stats, ensure_ascii=False))
    return stats


def parse_item_stats(
    interactions_path: Path = CACHE_DIR / "interactions.parquet",
    out_path: Path = CACHE_DIR / "item_stats.parquet",
) -> pl.DataFrame:
    """Популярность объектов по train/test: число оценок и число единиц."""
    stats = (
        pl.scan_parquet(interactions_path)
        .group_by("itemId")
        .agg(
            pl.len().alias("n_ratings"),
            (pl.col("split") == 0).sum().alias("train_len"),
            (pl.col("split") == 1).sum().alias("test_len"),
            ((pl.col("split") == 0) & (pl.col("label") == 1)).sum().alias("train_pos"),
            ((pl.col("split") == 1) & (pl.col("label") == 1)).sum().alias("test_pos"),
        )
        .collect()
    )
    stats.write_parquet(out_path, compression="zstd")
    return stats


def prepare_raw_cache(force: bool = False) -> None:
    """Полный однократный парсинг всех исходных файлов в parquet-кэш."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    need_ratings = force or not (CACHE_DIR / "interactions.parquet").exists()
    need_meta = force or not (CACHE_DIR / "items.parquet").exists()
    if need_ratings:
        parse_ratings()
        parse_item_stats()
    if need_meta:
        parse_item_meta()


# ---------------------------------------------------------------------------
# Загрузка кэша
# ---------------------------------------------------------------------------
def load_raw() -> dict[str, pl.DataFrame]:
    """Возвращает {'interactions', 'users', 'items', 'item_stats'}."""
    files = {
        "interactions": CACHE_DIR / "interactions.parquet",
        "users": CACHE_DIR / "users.parquet",
        "items": CACHE_DIR / "items.parquet",
        "item_stats": CACHE_DIR / "item_stats.parquet",
    }
    missing = [k for k, p in files.items() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Нет кэша {missing}. Запустите: python -m models.data --prepare"
        )
    return {k: pl.read_parquet(p) for k, p in files.items()}


# ---------------------------------------------------------------------------
# Воспроизводимое разбиение внутри пользователя
# ---------------------------------------------------------------------------
def _mix64(x: np.ndarray) -> np.ndarray:
    """Deterministic splitmix64-подобный микс для uint64-массива."""
    x = x.astype(np.uint64, copy=True)
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return x


def _pair_hash(user_ids: np.ndarray, item_ids: np.ndarray, salt: int) -> np.ndarray:
    """Детерминированный 64-битный хэш пары (userId, itemId)."""
    uid = user_ids.astype(np.uint64)
    iid = item_ids.astype(np.uint64)
    return _mix64(uid * np.uint64(0x9E3779B97F4A7C15) ^ iid ^ np.uint64(salt))


def assign_splits(
    interactions: pl.DataFrame,
    *,
    history_share: float = 0.6,
    train_share: float = 0.2,
    seed: int = SEED,
) -> pl.DataFrame:
    """Разбивает trainRatings на history / train / valid.

    Для каждого пользователя его положительные train-оценки упорядочиваются
    по детерминированному хэшу пары (userId, itemId) и делятся в пропорции
    history/train/valid (остаток уходит в valid). Отрицательные train-оценки
    делятся между train и valid по чётности хэша. ``testRatings``
    (split == 1) остаются отдельным сплитом.

    Возвращает long-таблицу с колонкой ``part``:
    ``test`` / ``history`` / ``train`` / ``valid``.
    """
    df = interactions
    uid = df["userId"].to_numpy()
    iid = df["itemId"].to_numpy()
    label = df["label"].to_numpy()
    split = df["split"].to_numpy()
    h = _pair_hash(uid, iid, seed)
    parts = np.empty(len(df), dtype=object)

    train_mask = split == 0
    test_mask = split == 1
    parts[test_mask] = "test"

    # --- positives: history/train/valid по рангу хэша внутри пользователя ---
    pos_mask = train_mask & (label == 1)
    pos_idx = np.flatnonzero(pos_mask)
    puid = uid[pos_idx]
    order = np.lexsort((h[pos_idx], puid))
    pos_idx = pos_idx[order]
    puid = puid[order]

    # границы пользователей в отсортированном массиве
    starts = np.flatnonzero(np.r_[True, puid[1:] != puid[:-1]])
    counts = np.diff(np.r_[starts, len(puid)])
    rank = np.arange(len(puid)) - np.repeat(starts, counts)

    n = np.repeat(counts, counts)
    n_hist = np.maximum(1, np.round(counts * history_share)).astype(np.int64)
    n_train = np.maximum(1, np.round(counts * train_share)).astype(np.int64)
    # не оставляем пользователя совсем без valid, если данных достаточно
    too_many = n_hist + n_train >= counts
    n_hist = np.where(too_many, np.maximum(1, counts - 2), n_hist)
    n_train = np.where(too_many, 1, n_train)
    n_hist_r = np.repeat(n_hist, counts)
    n_train_r = np.repeat(n_train, counts)

    pos_part = np.where(
        rank < n_hist_r, "history", np.where(rank < n_hist_r + n_train_r, "train", "valid")
    )
    parts[pos_idx] = pos_part

    # --- negatives: train/valid по чётности хэша ---
    neg_mask = train_mask & (label == 0)
    parts[neg_mask] = np.where(h[neg_mask] % 2 == 0, "train", "valid")

    out = df.with_columns(pl.Series("part", parts))
    return out


# ---------------------------------------------------------------------------
# Воспроизводимая подвыборка
# ---------------------------------------------------------------------------
def _stable_order(ids: np.ndarray, salt: int) -> np.ndarray:
    """Устойчивый псевдослучайный порядок id, не зависящий от окружения."""
    keys = np.array(
        [hashlib.blake2b(f"{salt}:{int(v)}".encode(), digest_size=8).digest() for v in ids],
        dtype="S8",
    )
    return ids[np.argsort(keys, kind="stable")]


def make_subsample(
    *,
    n_users: int = 15_000,
    min_train_pos: int = 20,
    min_test_pos: int = 1,
    min_item_train_pos: int = 3,
    min_text_len: int = 50,
    seed: int = SEED,
) -> dict:
    """Строит воспроизводимую подвыборку пользователей и каталога объектов.

    Правила:
    * пользователи с ``train_pos >= min_train_pos`` и ``test_pos >= min_test_pos``;
      из них берём ``n_users`` в устойчивом (хэш) порядке;
    * каталог — объекты с непустыми метаданными (title+content) и не менее
      ``min_item_train_pos`` положительными train-оценками внутри подвыборки;
    * взаимодействия фильтруются по выбранным пользователям и каталогу.

    Возвращает словарь с таблицами и статистикой до/после фильтрации.
    """
    raw = load_raw()
    interactions = raw["interactions"]
    users = raw["users"]
    items = raw["items"]

    stats: dict = {}
    stats["before"] = {
        "users": users.height,
        "items": items.height,
        "interactions": interactions.height,
        "train_interactions": int((interactions["split"] == 0).sum()),
        "test_interactions": int((interactions["split"] == 1).sum()),
    }

    eligible = users.filter(
        (pl.col("train_pos") >= min_train_pos) & (pl.col("test_pos") >= min_test_pos)
    )["userId"].to_numpy()
    chosen = np.sort(_stable_order(eligible, seed))[:n_users]
    stats["users_eligible"] = int(len(eligible))
    stats["users_selected"] = int(len(chosen))

    # каталог: объекты с метаданными и достаточной популярностью в train-части
    item_meta = items.filter(
        (pl.col("title_len") + pl.col("content_len") >= min_text_len)
    ).select(["itemId", "title", "content", "title_len", "content_len"])
    pos_in_subset = (
        interactions.filter(
            (pl.col("split") == 0)
            & (pl.col("label") == 1)
            & pl.col("userId").is_in(chosen)
        )
        .group_by("itemId")
        .agg(pl.len().alias("train_pos_in_subset"))
    )
    catalog = (
        item_meta.join(pos_in_subset, on="itemId", how="inner")
        .filter(pl.col("train_pos_in_subset") >= min_item_train_pos)
        .sort("itemId")
    )
    stats["items_with_meta"] = item_meta.height
    stats["items_in_catalog"] = catalog.height
    catalog_ids = catalog["itemId"].to_numpy()

    sub = interactions.filter(
        pl.col("userId").is_in(chosen) & pl.col("itemId").is_in(catalog_ids)
    )
    stats["after"] = {
        "users": int(sub["userId"].n_unique()),
        "items": int(sub["itemId"].n_unique()),
        "interactions": sub.height,
        "train_interactions": int((sub["split"] == 0).sum()),
        "test_interactions": int((sub["split"] == 1).sum()),
    }

    # итоговая статистика пользователей после фильтрации каталога
    users_sub = (
        sub.group_by("userId")
        .agg(
            pl.len().alias("n_ratings"),
            ((pl.col("split") == 0) & (pl.col("label") == 1)).sum().alias("train_pos"),
            ((pl.col("split") == 1) & (pl.col("label") == 1)).sum().alias("test_pos"),
            ((pl.col("split") == 0) & (pl.col("label") == 0)).sum().alias("train_neg"),
            ((pl.col("split") == 1) & (pl.col("label") == 0)).sum().alias("test_neg"),
    )
        .sort("userId")
    )
    stats["users_with_test_targets"] = int((users_sub["test_pos"] > 0).sum())
    stats["test_targets"] = int(sub.filter((pl.col("split") == 1) & (pl.col("label") == 1)).height)
    stats["catalog_share_of_test_items"] = round(
        float(
            sub.filter(pl.col("split") == 1)["itemId"].n_unique()
            / max(interactions.filter(pl.col("split") == 1)["itemId"].n_unique(), 1)
        ),
        4,
    )
    stats["params"] = {
        "n_users": n_users,
        "min_train_pos": min_train_pos,
        "min_test_pos": min_test_pos,
        "min_item_train_pos": min_item_train_pos,
        "min_text_len": min_text_len,
        "seed": seed,
    }

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    sub.write_parquet(CACHE_DIR / "subsample_interactions.parquet", compression="zstd")
    users_sub.write_parquet(CACHE_DIR / "subsample_users.parquet", compression="zstd")
    catalog.write_parquet(CACHE_DIR / "subsample_items.parquet", compression="zstd")
    (CACHE_DIR / "subsample_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


def load_subsample() -> dict[str, pl.DataFrame]:
    """Возвращает {'interactions', 'users', 'items', 'stats'} подвыборки."""
    files = {
        "interactions": CACHE_DIR / "subsample_interactions.parquet",
        "users": CACHE_DIR / "subsample_users.parquet",
        "items": CACHE_DIR / "subsample_items.parquet",
    }
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Нет подвыборки {missing}. Запустите: python -m models.data --subsample"
        )
    out = {k: pl.read_parquet(p) for k, p in files.items()}
    stats_path = CACHE_DIR / "subsample_stats.json"
    out["stats"] = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    return out


def load_splits() -> pl.DataFrame:
    """Подвыборка с разбиением на history/train/valid/test (кешируется)."""
    path = CACHE_DIR / "subsample_splits.parquet"
    if not path.exists():
        sub = load_subsample()
        splitted = assign_splits(sub["interactions"])
        splitted.write_parquet(path, compression="zstd")
    return pl.read_parquet(path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Подготовка данных Дзена")
    parser.add_argument("--prepare", action="store_true", help="распарсить исходные gzip")
    parser.add_argument("--subsample", action="store_true", help="построить подвыборку")
    parser.add_argument("--splits", action="store_true", help="разбить train на части")
    args = parser.parse_args()
    if args.prepare:
        prepare_raw_cache()
    if args.subsample:
        make_subsample()
    if args.splits:
        load_splits()
        print("splits ready")
