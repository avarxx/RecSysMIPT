"""Модель аттрактивности: насколько кандидат интересен пользователю,
которому понравился исходный объект.

Обучение: пары (user, source, candidate), где ``source`` — позитив истории
пользователя, кандидат — объект из отложенной части ``trainRatings`` с известной
оценкой 1/0. Метка — оценка пользователя (1 — понравился, 0 — нет).
Модель (LightGBM) предсказывает P(rating(u,c)=1 | u, liked source s).

Для финального ранкера используются out-of-fold предсказания (5 фолдов по
пользователям), чтобы признак «аттрактивность» не утекал в обучение ранкера.
"""
from __future__ import annotations

import json
import time

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from . import features, i2i, metrics, relevance

CACHE = features.CACHE
ZEN_CACHE = features.ZEN_CACHE
SEED = features.SEED
N_FOLDS = 5


# ---------------------------------------------------------------------------
# Детерминированные хэши и выборки
# ---------------------------------------------------------------------------
def _mix64(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint64, copy=True)
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return x


def pair_hash(u: np.ndarray, i: np.ndarray, salt: int) -> np.ndarray:
    return _mix64(u.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15) ^ i.astype(np.uint64) ^ np.uint64(salt))


def user_fold(user_idx: np.ndarray) -> np.ndarray:
    return (pair_hash(user_idx, np.zeros_like(user_idx), 777) % np.uint64(N_FOLDS)).astype(np.int8)


# ---------------------------------------------------------------------------
# Индексы разбиения
# ---------------------------------------------------------------------------
class UserItems:
    """Компактное хранение (user, item) пар с быстрым доступом по пользователю."""

    def __init__(self, user_idx: np.ndarray, item_idx: np.ndarray, n_users: int):
        order = np.lexsort((item_idx, user_idx))
        self.u = user_idx[order].astype(np.int64)
        self.i = item_idx[order].astype(np.int64)
        self.indptr = np.searchsorted(self.u, np.arange(n_users + 1))

    def get(self, u: int) -> np.ndarray:
        return self.i[self.indptr[u] : self.indptr[u + 1]]

    def items_by_user(self) -> list[np.ndarray]:
        return [self.i[self.indptr[u] : self.indptr[u + 1]] for u in range(len(self.indptr) - 1)]

    def contains(self, u: np.ndarray, i: np.ndarray) -> np.ndarray:
        """Проверка вхождения пар (u, i) в множество (numpy-массивы, bool)."""
        if len(self.i) == 0:
            return np.zeros(len(u), dtype=bool)
        n_i = int(self.i.max()) + 1
        key = u.astype(np.int64) * n_i + i.astype(np.int64)
        keys = np.sort(self.u * n_i + self.i)
        pos = np.clip(np.searchsorted(keys, key), 0, len(keys) - 1)
        return keys[pos] == key


_SPLIT: dict | None = None


def load_split_index() -> dict:
    """Индексы всех частей разбиения в виде отсортированных по user массивов."""
    global _SPLIT
    if _SPLIT is not None:
        return _SPLIT
    users = features.load_user_stats()["ids"]
    catalog = features.load_catalog()
    n_users = len(users)
    splits = pl.read_parquet(ZEN_CACHE / "subsample_splits.parquet")
    uid = np.searchsorted(users, splits["userId"].to_numpy()).astype(np.int64)
    iid = features.to_idx(splits["itemId"].to_numpy(), catalog)
    label = splits["label"].to_numpy().astype(np.int8)
    split = splits["split"].to_numpy().astype(np.int8)
    part = splits["part"].to_numpy()

    def make(mask):
        return UserItems(uid[mask], iid[mask], n_users)

    out = {
        "n_users": n_users,
        "n_items": len(catalog["ids"]),
        "history_pos": make((split == 0) & (label == 1) & (part == "history")),
        "fit_pos": make((split == 0) & (label == 1) & (part == "train")),
        "fit_neg": make((split == 0) & (label == 0) & (part == "train")),
        "valid_pos": make((split == 0) & (label == 1) & (part == "valid")),
        "valid_neg": make((split == 0) & (label == 0) & (part == "valid")),
        "test_pos": make((split == 1) & (label == 1)),
        "test_neg": make((split == 1) & (label == 0)),
        "train_all": make(split == 0),
        "known_fit": make((split == 0) & ((part == "history") | (part == "train"))),
    }
    _SPLIT = out
    return out


# ---------------------------------------------------------------------------
# Детерминированная выборка источников и кандидатов
# ---------------------------------------------------------------------------
def take_per_user(
    user_idx: np.ndarray, item_idx: np.ndarray, n_take: int, salt: int, n_users: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Берёт до ``n_take`` объектов каждого пользователя в порядке хэша."""
    if len(user_idx) == 0:
        return (
            np.empty(0, np.int64),
            np.empty(0, np.int64),
            np.empty(0, np.int64),
        )
    h = pair_hash(user_idx, item_idx, salt)
    order = np.lexsort((h, user_idx))
    u = user_idx[order]
    i = item_idx[order]
    starts = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1]
    counts = np.diff(np.r_[starts, len(u)])
    rank = np.arange(len(u)) - np.repeat(starts, counts)
    keep = rank < n_take
    return u[keep], i[keep], rank[keep]


# ---------------------------------------------------------------------------
# Признаки тройки (user, source, candidate)
# ---------------------------------------------------------------------------
FEATURE_COLS = [
    "rel_score",
    "npmi_score",
    "npmi_rank",
    "jaccard_score",
    "text_score",
    "als_score",
    "svd_score",
    "svd_cos",
    "als_cos",
    "text_emb_cos",
    "log_history_len",
    "log_n_train_ratings",
    "user_n_train_pos",
    "user_pos_rate",
    "user_n_fit_pos",
    "user_n_valid_pos",
    "user_n_test_pos",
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
    "source_rank",
    "pop_diff",
    "pos_rate_diff",
]


class FeatureContext:
    """Общий контекст признаков: каталог, эмбеддинги, i2i- и relevance-lookup."""

    _instance = None

    def __init__(self):
        self.catalog = features.load_catalog()
        self.user = features.load_user_stats()
        lists = i2i.load_all()
        self.i2i = i2i.load_lookup()
        self.rel = relevance.load_rel_lookup()
        self.svd_emb = lists["svd_emb"]
        self.als_emb = lists["als_emb"]
        self.text_emb = features.load_text_features()["text_emb"]
        self.item_stats = self.catalog["stats"]
        self.user_stats = self.user["stats"]

    @classmethod
    def get(cls) -> "FeatureContext":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def triple_features(
        self, u: np.ndarray, s: np.ndarray, c: np.ndarray, source_rank: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Все признаки тройки (u, s, c)."""
        u = u.astype(np.int64)
        s = s.astype(np.int64)
        c = c.astype(np.int64)
        rel = relevance.lookup_rel(self.rel, s, c)
        rel = np.nan_to_num(rel, nan=0.0).astype(np.float32)
        npmi_s, npmi_r = i2i.lookup(self.i2i, "npmi", s, c)
        jac_s, _ = i2i.lookup(self.i2i, "jaccard", s, c)
        text_s, _ = i2i.lookup(self.i2i, "text", s, c)
        als_s, _ = i2i.lookup(self.i2i, "als", s, c)
        svd_s, _ = i2i.lookup(self.i2i, "svd", s, c)
        feats = {
            "rel_score": rel,
            "npmi_score": npmi_s,
            "npmi_rank": npmi_r.astype(np.float32),
            "jaccard_score": jac_s,
            "text_score": text_s,
            "als_score": als_s,
            "svd_score": svd_s,
            "svd_cos": features.dense_pair_cos(self.svd_emb, s, c),
            "als_cos": features.dense_pair_cos(self.als_emb, s, c),
            "text_emb_cos": features.dense_pair_cos(self.text_emb, s, c),
        }
        us = self.user_stats[u]
        ss = self.item_stats[s]
        cs = self.item_stats[c]
        feats.update(
            {
                "log_history_len": us[:, 0],
                "log_n_train_ratings": us[:, 1],
                "user_n_train_pos": us[:, 2],
                "user_pos_rate": us[:, 3],
                "user_n_fit_pos": us[:, 4],
                "user_n_valid_pos": us[:, 5],
                "user_n_test_pos": us[:, 6],
                "src_train_pos": ss[:, 0],
                "src_hist_pos": ss[:, 1],
                "src_pos_rate": ss[:, 3],
                "src_log_pos": ss[:, 4],
                "src_title_len": ss[:, 5],
                "src_content_len": ss[:, 6],
                "cand_train_pos": cs[:, 0],
                "cand_hist_pos": cs[:, 1],
                "cand_pos_rate": cs[:, 3],
                "cand_log_pos": cs[:, 4],
                "cand_title_len": cs[:, 5],
                "cand_content_len": cs[:, 6],
                "source_rank": source_rank.astype(np.float32),
                "pop_diff": cs[:, 0] - ss[:, 0],
                "pos_rate_diff": cs[:, 3] - ss[:, 3],
            }
        )
        return feats

    def feature_matrix(self, feats: dict[str, np.ndarray]) -> np.ndarray:
        return np.column_stack([feats[k] for k in FEATURE_COLS]).astype(np.float32)


def filtered_lists(tau: float | None, max_len: int = 20) -> dict[str, np.ndarray]:
    """i2i-списки, отфильтрованные моделью релевантности (rel_score >= tau).

    ``tau=None`` — без фильтра (для сравнения «до/после»).
    Возвращает {method: (cand_idx[n_items, max_len], score[n_items, max_len])}.
    """
    tag = "all" if tau is None else f"tau{tau:.2f}"
    path = CACHE / "relevance" / f"filtered_{tag}_m{max_len}.npz"
    if path.exists():
        z = np.load(path)
        return {m: (z[f"{m}_cand"], z[f"{m}_score"]) for m in relevance.POOL_METHODS}
    ctx = FeatureContext.get()
    arrays = i2i.load_all()["list"]
    n_items = ctx.catalog["ids"].shape[0]
    out = {}
    for method in relevance.POOL_METHODS:
        cand = arrays[f"{method}_cand"]
        score = arrays[f"{method}_score"]
        src = np.repeat(np.arange(n_items, dtype=np.int64), cand.shape[1])
        flat_cand = cand.ravel().astype(np.int64)
        ok = flat_cand >= 0
        rel = np.full(len(flat_cand), -1.0, dtype=np.float32)
        rel[ok] = np.nan_to_num(
            relevance.lookup_rel(ctx.rel, src[ok], flat_cand[ok]), nan=0.0
        )
        keep = ok if tau is None else (ok & (rel >= tau))
        # сжимаем отфильтрованные списки, сохраняя порядок
        out_c = np.full((n_items, max_len), -1, dtype=np.int32)
        out_s = np.zeros((n_items, max_len), dtype=np.float32)
        for i in range(n_items):
            row_ok = keep[i * cand.shape[1] : (i + 1) * cand.shape[1]]
            if not row_ok.any():
                continue
            c = cand[i][row_ok][:max_len]
            sc = score[i][row_ok][:max_len]
            out_c[i, : len(c)] = c
            out_s[i, : len(sc)] = sc
        out[method] = (out_c, out_s)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{f"{m}_cand": v[0] for m, v in out.items()}, **{f"{m}_score": v[1] for m, v in out.items()})
    return out


# ---------------------------------------------------------------------------
# Обучающие пары и обучение
# ---------------------------------------------------------------------------
def build_train_pairs(
    n_sources: int = 3, max_pos: int = 8, max_neg: int = 12
) -> pl.DataFrame:
    """Сэмплирует тройки (u, s, c) с метками из fit-части trainRatings."""
    ctx = FeatureContext.get()
    idx = load_split_index()
    n_users = idx["n_users"]
    src_u, src_s, src_rank = take_per_user(
        idx["history_pos"].u, idx["history_pos"].i, n_sources, salt=11, n_users=n_users
    )
    pos_u, pos_c, _ = take_per_user(idx["fit_pos"].u, idx["fit_pos"].i, max_pos, salt=12, n_users=n_users)
    neg_u, neg_c, _ = take_per_user(idx["fit_neg"].u, idx["fit_neg"].i, max_neg, salt=13, n_users=n_users)
    return _assemble_triples(ctx, src_u, src_s, src_rank, pos_u, pos_c, neg_u, neg_c)


def _assemble_triples(ctx, src_u, src_s, src_rank, pos_u, pos_c, neg_u, neg_c) -> pl.DataFrame:
    pos_by_user: dict[int, np.ndarray] = {}
    neg_by_user: dict[int, np.ndarray] = {}
    for u, c in zip(pos_u, pos_c):
        pos_by_user.setdefault(int(u), []).append(int(c))
    for u, c in zip(neg_u, neg_c):
        neg_by_user.setdefault(int(u), []).append(int(c))
    src_by_user: dict[int, list[tuple[int, int]]] = {}
    for u, s, r in zip(src_u, src_s, src_rank):
        src_by_user.setdefault(int(u), []).append((int(s), int(r)))

    U, S, Cc, R, Y = [], [], [], [], []
    for u, srcs in src_by_user.items():
        pos = np.array(pos_by_user.get(u, []), dtype=np.int64)
        neg = np.array(neg_by_user.get(u, []), dtype=np.int64)
        if not len(pos):
            continue
        cand = np.concatenate([pos, neg])
        labels = np.concatenate([np.ones(len(pos), np.int8), np.zeros(len(neg), np.int8)])
        for s, r in srcs:
            U.append(np.full(len(cand), u, dtype=np.int64))
            S.append(np.full(len(cand), s, dtype=np.int64))
            Cc.append(cand)
            R.append(np.full(len(cand), r, dtype=np.float32))
            Y.append(labels)
    if not U:
        raise RuntimeError("Не удалось собрать пары аттрактивности")
    u = np.concatenate(U)
    s = np.concatenate(S)
    c = np.concatenate(Cc)
    r = np.concatenate(R)
    y = np.concatenate(Y)
    feats = ctx.triple_features(u, s, c, r)
    feats["user_idx"] = u
    feats["source_idx"] = s
    feats["cand_idx"] = c
    feats["label"] = y
    feats["fold"] = user_fold(u)
    return pl.DataFrame(feats)


def train(force: bool = False) -> dict:
    """Обучает 5 fold-моделей (для OOF) и полную модель аттрактивности."""
    meta_path = CACHE / "attractiveness_meta.json"
    data_path = CACHE / "attr_train.parquet"
    if meta_path.exists() and not force and (CACHE / "attr_model.txt").exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.time()
    if data_path.exists() and not force:
        df = pl.read_parquet(data_path)
    else:
        df = build_train_pairs()
        df.write_parquet(data_path, compression="zstd")
    X = df.select(FEATURE_COLS).to_numpy().astype(np.float32)
    y = df["label"].to_numpy().astype(np.int8)
    fold = df["fold"].to_numpy()

    params = dict(
        n_estimators=350,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=40,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=SEED,
        n_jobs=8,
        verbosity=-1,
    )
    aucs, iters, oof = [], [], np.zeros(len(y), dtype=np.float32)
    for f in range(N_FOLDS):
        tr = fold != f
        va = fold == f
        model = lgb.LGBMClassifier(**params)
        model.fit(
            X[tr],
            y[tr],
            eval_set=[(X[va], y[va])],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        oof[va] = model.predict_proba(X[va])[:, 1].astype(np.float32)
        aucs.append(float(roc_auc_score(y[va], oof[va])))
        iters.append(int(model.best_iteration_ or model.n_estimators))
        model.booster_.save_model(str(CACHE / f"attr_model_fold{f}.txt"))
    full = lgb.LGBMClassifier(**params)
    full.fit(X, y)
    full.booster_.save_model(str(CACHE / "attr_model.txt"))

    df = df.with_columns(pl.Series("oof_score", oof))
    df.write_parquet(data_path, compression="zstd")
    imp = sorted(zip(FEATURE_COLS, full.feature_importances_.tolist()), key=lambda t: -t[1])
    meta = {
        "n_pairs": int(len(y)),
        "positive_rate": round(float(y.mean()), 4),
        "oof_auc": round(float(np.mean(aucs)), 4),
        "oof_auc_folds": [round(a, 4) for a in aucs],
        "best_iters": iters,
        "top_features": [{"feature": f, "importance": int(v)} for f, v in imp[:12]],
        "train_seconds": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def load_models() -> dict:
    """Загружает полную и fold-модели аттрактивности."""
    full = lgb.Booster(model_file=str(CACHE / "attr_model.txt"))
    folds = [lgb.Booster(model_file=str(CACHE / f"attr_model_fold{f}.txt")) for f in range(N_FOLDS)]
    return {"full": full, "folds": folds}


def predict(
    feats: dict[str, np.ndarray],
    models: dict,
    *,
    fold: np.ndarray | None = None,
    ctx: FeatureContext | None = None,
) -> np.ndarray:
    """Предсказание аттрактивности; при ``fold`` используются fold-модели (OOF)."""
    ctx = ctx or FeatureContext.get()
    X = ctx.feature_matrix(feats)
    out = np.zeros(len(X), dtype=np.float32)
    if fold is None:
        return models["full"].predict(X, num_iteration=models["full"].best_iteration)
    for f in range(N_FOLDS):
        mask = fold == f
        if mask.any():
            out[mask] = models["folds"][f].predict(X[mask])
    return out


# ---------------------------------------------------------------------------
# Оценка: порядок по релевантности vs по аттрактивности в группах (u, s)
# ---------------------------------------------------------------------------
def eval_ordering(tau: float = 0.2, n_sources: int = 3, max_len: int = 20, force: bool = False) -> dict:
    """NDCG@10 в группах «пользователь — опорный объект» на отложенной части.

    Кандидаты группы — top-M отфильтрованного i2i-списка источника, у которых
    пользователь имеет отложенную оценку (valid-часть trainRatings).
    Сравниваются порядок по релевантности (rel_prob) и по аттрактивности (модель).
    """
    cache_path = CACHE / f"attr_ordering_tau{tau:.2f}.json"
    if cache_path.exists() and not force:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    ctx = FeatureContext.get()
    idx = load_split_index()
    n_users = idx["n_users"]
    lists = filtered_lists(tau, max_len=max_len)
    methods = list(lists)
    src_u, src_s, src_rank = take_per_user(
        idx["history_pos"].u, idx["history_pos"].i, n_sources, salt=21, n_users=n_users
    )
    pos_by_user = {u: set() for u in range(n_users)}
    neg_by_user = {u: set() for u in range(n_users)}
    for u, c in zip(idx["valid_pos"].u, idx["valid_pos"].i):
        pos_by_user[int(u)].add(int(c))
    for u, c in zip(idx["valid_neg"].u, idx["valid_neg"].i):
        neg_by_user[int(u)].add(int(c))

    U, S, Cc, R, Y, G = [], [], [], [], [], []
    for u, s, r in zip(src_u, src_s, src_rank):
        u, s = int(u), int(s)
        cand = set()
        for m in methods:
            c_arr = lists[m][0][s]
            cand.update(int(x) for x in c_arr[c_arr >= 0][:max_len])
        cand &= pos_by_user[u] | neg_by_user[u]
        if not cand:
            continue
        cand = np.array(sorted(cand), dtype=np.int64)
        labels = np.array([1 if int(x) in pos_by_user[u] else 0 for x in cand], dtype=np.int8)
        U.append(np.full(len(cand), u, dtype=np.int64))
        S.append(np.full(len(cand), s, dtype=np.int64))
        Cc.append(cand)
        R.append(np.full(len(cand), r, dtype=np.float32))
        Y.append(labels)
        G.append(np.full(len(cand), u * 100000 + r, dtype=np.int64))  # группа = (u, источник)
    if not U:
        return {"error": "нет групп"}
    u = np.concatenate(U)
    s = np.concatenate(S)
    c = np.concatenate(Cc)
    r = np.concatenate(R)
    y = np.concatenate(Y)
    g = np.concatenate(G)
    feats = ctx.triple_features(u, s, c, r)
    models = load_models()
    attr = predict(feats, models, ctx=ctx)
    rel_scores = feats["rel_score"]
    n_targets = np.zeros(len(uniq := np.unique(g)), dtype=np.int64)
    # число отложенных позитивов в группе (среди кандидатов)
    uniq_g, inv = np.unique(g, return_inverse=True)
    n_targets = np.bincount(inv, weights=y, minlength=len(uniq_g)).astype(np.int64)
    n_targets_per_row = n_targets[inv]
    res_rel = metrics.eval_rankings(g, rel_scores, y, n_targets_per_row)
    res_attr = metrics.eval_rankings(g, attr, y, n_targets_per_row)
    res_pop = metrics.eval_rankings(g, np.zeros(len(g)), y, n_targets_per_row)
    out = {
        "tau": tau,
        "n_groups": res_rel["n_groups"],
        "n_rows": res_rel["n_rows"],
        "relevance_order": res_rel,
        "attractiveness_order": res_attr,
        "no_score_order": res_pop,
    }
    cache_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(train(force=True), ensure_ascii=False, indent=2))
    print(json.dumps(eval_ordering(), ensure_ascii=False, indent=2))


def ensure(force: bool = False) -> dict:
    """Гарантирует наличие обученной модели аттрактивности, возвращает метаданные."""
    if force or not (CACHE / "attractiveness_meta.json").exists():
        train(force=force)
    return json.loads((CACHE / "attractiveness_meta.json").read_text(encoding="utf-8"))
