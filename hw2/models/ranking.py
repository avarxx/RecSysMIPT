"""Пул кандидатов, признаки пары (user, candidate), финальные ранкеры
(LightGBM и DCNv2), baselines и итоговые эксперименты.

Схема пайплайна (как в ДЗ):
1. i2i-списки (``models.i2i``) → фильтр релевантности (``models.relevance``);
2. пул кандидатов пользователя = объединение отфильтрованных i2i-списков
   объектов истории;
3. признаки пары и скор аттрактивности (``models.attractiveness``);
4. финальное ранжирование LightGBM/DCN (второй этап воронки);
5. оценка NDCG@10 / Recall@10 на отложенной и тестовой частях.
"""
from __future__ import annotations

import json
import time

import lightgbm as lgb
import numpy as np
import polars as pl

from . import attractiveness, dcn, features, i2i, metrics, relevance
from .attractiveness import (
    FEATURE_COLS as TRIPLE_FEATURES,
    FeatureContext,
    filtered_lists,
    load_models as load_attr_models,
    load_split_index,
    predict as attr_predict,
    take_per_user,
    user_fold,
)

CACHE = features.CACHE
SEED = features.SEED
TAU_DEFAULT = 0.2
POOL_METHODS = relevance.POOL_METHODS
K_PER_METHOD = {"npmi": 20, "text": 15, "als": 15, "svd": 15}
N_SOURCES = {"fit": 16, "valid": 16, "test": 20}
POOL_CAP = 400
POOL_EXTRA = [
    "n_sources",
    "max_rel",
    "mean_rel",
    "max_npmi",
    "max_text",
    "max_als",
    "max_svd",
    "pool_size",
    "rank_rel",
    "rank_attr",
    "attr_score",
]
RANK_FEATURES = TRIPLE_FEATURES + POOL_EXTRA


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------
def _filter_mask(df: pl.DataFrame, mask: np.ndarray) -> pl.DataFrame:
    return df.with_columns(pl.Series("_keep", np.asarray(mask, dtype=bool))).filter(pl.col("_keep")).drop("_keep")


def _sources_by_user(kind: str, n_sources: int) -> list[list[tuple[int, int]]]:
    idx = load_split_index()
    n_users = idx["n_users"]
    if kind in ("fit", "valid"):
        u, i, r = take_per_user(
            idx["history_pos"].u, idx["history_pos"].i, n_sources, salt=31, n_users=n_users
        )
    else:
        all_u = np.concatenate([idx["history_pos"].u, idx["fit_pos"].u, idx["valid_pos"].u])
        all_i = np.concatenate([idx["history_pos"].i, idx["fit_pos"].i, idx["valid_pos"].i])
        u, i, r = take_per_user(all_u, all_i, n_sources, salt=32, n_users=n_users)
    out: list[list[tuple[int, int]]] = [[] for _ in range(n_users)]
    for uu, ii, rr in zip(u, i, r):
        out[int(uu)].append((int(ii), int(rr)))
    return out


def _exclusion_items(kind: str) -> list[np.ndarray]:
    idx = load_split_index()
    if kind == "fit":
        return idx["history_pos"].items_by_user()
    if kind == "valid":
        return idx["known_fit"].items_by_user()
    return idx["train_all"].items_by_user()


def _target_items(kind: str) -> list[np.ndarray]:
    idx = load_split_index()
    key = {"fit": "fit_pos", "valid": "valid_pos", "test": "test_pos"}[kind]
    return idx[key].items_by_user()


def _target_counts(kind: str, n_users: int) -> np.ndarray:
    idx = load_split_index()
    key = {"fit": "fit_pos", "valid": "valid_pos", "test": "test_pos"}[kind]
    return np.bincount(idx[key].u, minlength=n_users).astype(np.int64)


# ---------------------------------------------------------------------------
# Пул кандидатов
# ---------------------------------------------------------------------------
def build_pool(
    kind: str,
    tau: float | None = TAU_DEFAULT,
    cap: int = POOL_CAP,
    force: bool = False,
    limit_users: int | None = None,
) -> dict:
    """Строит пул кандидатов и признаки (user, candidate) для ``kind``.

    ``fit``   — источники из истории, метки из fit-части trainRatings;
    ``valid`` — источники из истории, метки из valid-части;
    ``test``  — источники из всей известной на тесте истории (trainRatings),
                метки из testRatings, известные объекты исключаются.
    """
    tag = "all" if tau is None else f"tau{tau:.2f}"
    path = CACHE / "pools" / f"{kind}_{tag}.parquet"
    meta_path = path.with_suffix(".json")
    if path.exists() and meta_path.exists() and not force:
        return {"pool": pl.read_parquet(path), "meta": json.loads(meta_path.read_text(encoding="utf-8"))}

    t0 = time.time()
    ctx = FeatureContext.get()
    idx = load_split_index()
    n_users = idx["n_users"]
    if limit_users is not None:
        n_users = min(n_users, limit_users)
    lists = filtered_lists(tau, max_len=20)
    methods = list(POOL_METHODS)
    method_pos = {m: i for i, m in enumerate(methods)}
    srcs = _sources_by_user(kind, N_SOURCES[kind])
    excluded = _exclusion_items(kind)
    targets = _target_items(kind)
    attr_models = load_attr_models()

    frames = []
    chunk_users = 2000
    total_rows = 0
    for lo in range(0, n_users, chunk_users):
        hi = min(lo + chunk_users, n_users)
        trip_u, trip_s, trip_c, trip_rank = [], [], [], []
        agg_list = []
        for u in range(lo, hi):
            src_list = srcs[u]
            if not src_list:
                continue
            cands, mets, scs, sps, sarr = [], [], [], [], []
            for sp, (s, _) in enumerate(src_list):
                for m in methods:
                    arr = lists[m][0][s]
                    c = arr[arr >= 0][: K_PER_METHOD[m]]
                    if not len(c):
                        continue
                    sc = lists[m][1][s][: len(c)]
                    cands.append(c)
                    mets.append(np.full(len(c), method_pos[m], dtype=np.int8))
                    scs.append(sc.astype(np.float32))
                    sps.append(np.full(len(c), sp, dtype=np.int16))
                    sarr.append(np.full(len(c), s, dtype=np.int32))
            if not cands:
                continue
            cand = np.concatenate(cands)
            met = np.concatenate(mets)
            sc = np.concatenate(scs)
            sp = np.concatenate(sps)
            s_of = np.concatenate(sarr)
            known_u = excluded[u]
            keep = ~np.isin(cand, known_u) if len(known_u) else np.ones(len(cand), dtype=bool)
            if not keep.any():
                continue
            cand, met, sc, sp, s_of = cand[keep], met[keep], sc[keep], sp[keep], s_of[keep]
            rel = np.nan_to_num(relevance.lookup_rel(ctx.rel, s_of, cand), nan=0.0).astype(np.float32)
            keep = np.ones(len(rel), dtype=bool) if tau is None else (rel >= tau)
            if not keep.any():
                continue
            cand, met, sc, sp, s_of, rel = cand[keep], met[keep], sc[keep], sp[keep], s_of[keep], rel[keep]

            uniq, inv = np.unique(cand, return_inverse=True)
            n = len(uniq)
            n_m = len(methods)
            maxs = np.full((n, n_m), -np.inf, dtype=np.float32)
            np.maximum.at(maxs, (inv.astype(np.int64), met.astype(np.int64)), sc)
            S = len(src_list)
            key = inv.astype(np.int64) * S + sp
            uniq_key = np.unique(key)
            n_src = np.bincount(uniq_key // S, minlength=n).astype(np.float32)
            max_rel = np.full(n, -1.0, dtype=np.float32)
            np.maximum.at(max_rel, inv, rel)
            cnt = np.bincount(inv, minlength=n).astype(np.float32)
            mean_rel = (np.bincount(inv, weights=rel, minlength=n) / np.maximum(cnt, 1)).astype(np.float32)
            order = np.lexsort((-rel, inv))
            first = np.r_[True, inv[order][1:] != inv[order][:-1]]
            best = order[first]
            best_src = np.zeros(n, dtype=np.int64)
            best_sp = np.zeros(n, dtype=np.float32)
            best_src[inv[best]] = s_of[best]
            best_sp[inv[best]] = sp[best]

            if n > cap:
                sel = np.argpartition(-max_rel, cap)[:cap]
            else:
                sel = np.arange(n)
            sel = sel[np.argsort(-max_rel[sel])]
            agg = {
                "cand": uniq[sel],
                "best_src": best_src[sel],
                "best_sp": best_sp[sel],
                "n_sources": n_src[sel],
                "max_rel": max_rel[sel],
                "mean_rel": mean_rel[sel],
                "max_npmi": maxs[sel, method_pos["npmi"]],
                "max_text": maxs[sel, method_pos["text"]],
                "max_als": maxs[sel, method_pos["als"]],
                "max_svd": maxs[sel, method_pos["svd"]],
            }
            agg_list.append((u, agg))
            trip_u.append(np.full(len(sel), u, dtype=np.int64))
            trip_s.append(agg["best_src"])
            trip_c.append(agg["cand"])
            trip_rank.append(agg["best_sp"])
        if not agg_list:
            continue
        tu = np.concatenate(trip_u)
        ts = np.concatenate(trip_s)
        tc = np.concatenate(trip_c)
        tr = np.concatenate(trip_rank)
        feats = ctx.triple_features(tu, ts, tc, tr)
        folds = user_fold(tu) if kind == "fit" else None
        attr = attr_predict(feats, attr_models, fold=folds, ctx=ctx)
        off = 0
        chunk_rows = []
        for u, agg in agg_list:
            n = len(agg["cand"])
            sl = slice(off, off + n)
            off += n
            d = {k: feats[k][sl] for k in TRIPLE_FEATURES}
            d.update(
                {
                    "n_sources": agg["n_sources"],
                    "max_rel": agg["max_rel"],
                    "mean_rel": agg["mean_rel"],
                    "max_npmi": agg["max_npmi"],
                    "max_text": agg["max_text"],
                    "max_als": agg["max_als"],
                    "max_svd": agg["max_svd"],
                    "pool_size": np.full(n, n, dtype=np.float32),
                    "rank_rel": _rank_desc(agg["max_rel"]),
                    "rank_attr": _rank_desc(attr[sl]),
                    "attr_score": attr[sl],
                    "user_idx": np.full(n, u, dtype=np.int64),
                    "cand_idx": agg["cand"].astype(np.int64),
                    "label": np.isin(agg["cand"], targets[u]).astype(np.int8),
                }
            )
            chunk_rows.append(d)
            total_rows += n
        if chunk_rows:
            frames.append(pl.DataFrame({k: np.concatenate([r[k] for r in chunk_rows]) for k in chunk_rows[0]}))
        print(f"  pool {kind}: users {lo}-{hi}, rows {total_rows}, {round(time.time() - t0, 1)}s", flush=True)
    pool = pl.concat(frames, rechunk=True).sort(["user_idx", "cand_idx"])
    if limit_users is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        pool.write_parquet(path, compression="zstd")

    # диагностика пула
    tgt = _target_counts(kind, idx["n_users"])[:n_users]
    per_user = pool.group_by("user_idx").agg(
        pl.len().alias("pool_size"),
        (pl.col("label") == 1).sum().alias("hits"),
    )
    hits = np.zeros(n_users)
    hits[per_user["user_idx"].to_numpy()] = per_user["hits"].to_numpy()
    eval_users = tgt > 0
    recall = float((hits[eval_users] / tgt[eval_users]).mean()) if eval_users.any() else 0.0
    meta = {
        "kind": kind,
        "tau": tau,
        "cap": cap,
        "n_rows": int(len(pool)),
        "n_users": int(pool["user_idx"].n_unique()),
        "avg_pool_size": round(float(len(pool) / max(pool["user_idx"].n_unique(), 1)), 2),
        "pool_recall_targets": round(recall, 4),
        "n_eval_users": int(eval_users.sum()),
        "mean_targets": round(float(tgt[eval_users].mean()), 2) if eval_users.any() else 0.0,
        "build_seconds": round(time.time() - t0, 1),
    }
    if limit_users is None:
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"pool": pool, "meta": meta}


def _rank_desc(x: np.ndarray) -> np.ndarray:
    rank = np.empty(len(x), dtype=np.float32)
    rank[np.argsort(-x, kind="stable")] = np.arange(len(x), dtype=np.float32)
    return rank / max(len(x), 1)


# ---------------------------------------------------------------------------
# Обучение финального ранкера LightGBM
# ---------------------------------------------------------------------------
def _sample_pool(df: pl.DataFrame, max_neg_per_user: int = 60) -> np.ndarray:
    labels = df["label"].to_numpy()
    users = df["user_idx"].to_numpy()
    keep = np.zeros(len(df), dtype=bool)
    keep[labels == 1] = True
    rng = np.random.default_rng(SEED)
    neg = np.flatnonzero(labels == 0)
    order = np.argsort(users[neg], kind="stable")
    neg = neg[order]
    nusers = users[neg]
    starts = np.r_[0, np.flatnonzero(nusers[1:] != nusers[:-1]) + 1] if len(neg) else np.array([0])
    counts = np.diff(np.r_[starts, len(neg)]) if len(neg) else np.array([0])
    for st, cnt in zip(starts, counts):
        take = min(cnt, max_neg_per_user)
        keep[rng.choice(neg[st : st + cnt], size=take, replace=False)] = True
    return keep


def _group_sizes(users: np.ndarray) -> np.ndarray:
    starts = np.r_[0, np.flatnonzero(users[1:] != users[:-1]) + 1]
    return np.diff(np.r_[starts, len(users)])


def _lgb_dataset(df: pl.DataFrame, sample_neg: int | None = 60) -> lgb.Dataset:
    if sample_neg is not None:
        keep = _sample_pool(df, sample_neg)
        df = _filter_mask(df, keep)
    X = df.select(RANK_FEATURES).to_numpy().astype(np.float32)
    y = df["label"].to_numpy().astype(np.int32)
    groups = _group_sizes(df["user_idx"].to_numpy())
    return lgb.Dataset(X, label=y, group=groups, free_raw_data=False)


def train_ranker(force: bool = False) -> dict:
    """Обучает LightGBM lambdarank на fit-пуле, валидация — valid-пул."""
    meta_path = CACHE / "ranker_meta.json"
    if meta_path.exists() and (CACHE / "ranker.txt").exists() and not force:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    t0 = time.time()
    fit = build_pool("fit")["pool"]
    valid = build_pool("valid")["pool"]
    dtr = _lgb_dataset(fit, sample_neg=60)
    dva = _lgb_dataset(valid, sample_neg=60)
    params = dict(
        objective="lambdarank",
        metric="ndcg",
        ndcg_eval_at=[10],
        lambdarank_truncation_level=10,
        learning_rate=0.05,
        num_leaves=63,
        min_data_in_leaf=50,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        max_bin=255,
        seed=SEED,
        num_threads=8,
        verbosity=-1,
    )
    booster = lgb.train(
        params,
        dtr,
        num_boost_round=500,
        valid_sets=[dva],
        valid_names=["valid"],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)],
    )
    booster.save_model(str(CACHE / "ranker.txt"))
    scores = booster.predict(valid.select(RANK_FEATURES).to_numpy().astype(np.float32))
    res = _eval_pool_scores(valid, scores, "valid")
    meta = {
        "best_iteration": int(booster.best_iteration),
        "feature_importance_top": [
            {"feature": f, "gain": float(g)}
            for f, g in sorted(
                zip(RANK_FEATURES, booster.feature_importance(importance_type="gain")),
                key=lambda t: -t[1],
            )[:12]
        ],
        "valid_metrics": res,
        "train_seconds": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def load_ranker() -> lgb.Booster:
    return lgb.Booster(model_file=str(CACHE / "ranker.txt"))


# ---------------------------------------------------------------------------
# Метрики на пуле
# ---------------------------------------------------------------------------
def _eval_pool_scores(pool: pl.DataFrame, scores: np.ndarray, kind: str, k: int = 10) -> dict:
    idx = load_split_index()
    users = pool["user_idx"].to_numpy()
    labels = pool["label"].to_numpy().astype(np.float64)
    n_targets = _target_counts(kind, idx["n_users"])[users]
    return metrics.eval_rankings(users, scores, labels, n_targets, k=k)


def eval_top_pop(kind: str, k: int = 10) -> dict:
    """Non-personal baseline: самые популярные объекты истории."""
    ctx = FeatureContext.get()
    idx = load_split_index()
    n_users = idx["n_users"]
    pop = ctx.item_stats[:, 1]  # hist_pos
    order = np.argsort(-pop)
    tgt_counts = _target_counts(kind, n_users)
    excluded = _exclusion_items(kind)
    targets = _target_items(kind)
    groups, rel, n_tg = [], [], []
    for u in range(n_users):
        if tgt_counts[u] == 0:
            continue
        known = set(excluded[u].tolist()) if len(excluded[u]) else set()
        tgt = set(targets[u].tolist()) if len(targets[u]) else set()
        taken = 0
        for item in order:
            if int(item) in known:
                continue
            groups.append(u)
            rel.append(1.0 if int(item) in tgt else 0.0)
            n_tg.append(tgt_counts[u])
            taken += 1
            if taken >= k:
                break
    return metrics.eval_rankings(
        np.asarray(groups), -np.arange(len(groups), dtype=np.float64), np.asarray(rel), np.asarray(n_tg), k=k
    )


# ---------------------------------------------------------------------------
# Эксперименты
# ---------------------------------------------------------------------------
def _pool_recall_lists(tau: float | None, kind: str = "valid", max_len: int = 20, M: int = 100) -> dict:
    """Лёгкий расчёт пула кандидатов (без признаков) и Recall@M по целевым объектам."""
    ctx = FeatureContext.get()
    idx = load_split_index()
    n_users = idx["n_users"]
    lists = filtered_lists(tau, max_len=max_len)
    methods = list(POOL_METHODS)
    srcs = _sources_by_user(kind, N_SOURCES[kind])
    excluded = _exclusion_items(kind)
    targets = _target_items(kind)
    tgt_counts = _target_counts(kind, n_users)
    sizes, recalls = [], []
    hits_total = 0
    targets_total = 0
    for u in range(n_users):
        if tgt_counts[u] == 0:
            continue
        src_list = srcs[u]
        if not src_list:
            continue
        cands, mets, scs, s_of = [], [], [], []
        for s, _ in src_list:
            for mi, m in enumerate(methods):
                c = lists[m][0][s]
                c = c[c >= 0][: K_PER_METHOD[m]]
                if not len(c):
                    continue
                cands.append(c)
                mets.append(np.full(len(c), mi, dtype=np.int8))
                scs.append(lists[m][1][s][: len(c)])
                s_of.append(np.full(len(c), s, dtype=np.int32))
        if not cands:
            continue
        cand = np.concatenate(cands)
        met = np.concatenate(mets)
        known = excluded[u]
        keep = ~np.isin(cand, known) if len(known) else np.ones(len(cand), bool)
        if not keep.any():
            continue
        cand, met, s_of = cand[keep], met[keep], np.concatenate(s_of)[keep]
        rel = np.nan_to_num(relevance.lookup_rel(ctx.rel, s_of, cand), nan=0.0).astype(np.float32)
        uniq, inv = np.unique(cand, return_inverse=True)
        max_rel = np.full(len(uniq), -1.0, dtype=np.float32)
        np.maximum.at(max_rel, inv, rel)
        pool_size = len(uniq)
        sizes.append(pool_size)
        take = np.argsort(-max_rel)[: min(pool_size, M)]
        top = uniq[take]
        tgt = targets[u]
        hits_total += int(np.isin(top, tgt).sum())
        targets_total += len(tgt)
        recalls.append(float(np.isin(top, tgt).sum() / max(len(tgt), 1)))
    return {
        "avg_pool_size": round(float(np.mean(sizes)) if sizes else 0.0, 2),
        f"recall@{M}": round(hits_total / max(targets_total, 1), 4),
        "mean_user_recall": round(float(np.mean(recalls)) if recalls else 0.0, 4),
        "n_users": len(sizes),
    }


def relevance_experiments(tau: float = TAU_DEFAULT, force: bool = False) -> dict:
    """Секция 3: как relevance-фильтр меняет списки и пул кандидатов."""
    cache_path = CACHE / "relevance_exp.json"
    if cache_path.exists() and not force:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if abs(cached.get("tau", -99) - tau) < 1e-9:
            return cached
    t0 = time.time()
    pair_cols = ["src_idx", "cand_idx", "rel_score", "label", "title_jaccard", "title_tfidf_cos"]
    for m in relevance.METHODS:
        pair_cols += [f"{m}_score"]
    pair = pl.read_parquet(CACHE / "pair_table.parquet", columns=pair_cols)
    annotated = ((pair["title_jaccard"] >= 0.34) | (pair["title_tfidf_cos"] >= 0.5)).to_numpy()
    rel_score = pair["rel_score"].to_numpy()
    n_items = len(FeatureContext.get().catalog["ids"])

    per_method = []
    for m in relevance.METHODS:
        present = pair[f"{m}_score"].is_not_null().to_numpy()
        after = present & (rel_score >= tau)
        per_method.append(
            {
                "method": m,
                "pairs_before": int(present.sum()),
                "pairs_after": int(after.sum()),
                "avg_list_len_before": round(float(present.sum() / n_items), 2),
                "avg_list_len_after": round(float(after.sum() / n_items), 2),
                "share_related_before": round(float(annotated[present].mean()), 4) if present.any() else 0.0,
                "share_related_after": round(float(annotated[after].mean()), 4) if after.any() else 0.0,
                "keep_share": round(float(after.sum() / max(present.sum(), 1)), 4),
            }
        )

    # пул кандидатов и recall до/после фильтра (лёгкий расчёт по спискам)
    pool_metrics = {}
    for tau_v in (None, tau):
        pool_metrics["unfiltered" if tau_v is None else f"tau={tau_v}"] = _pool_recall_lists(tau_v)
    out = {
        "per_method": per_method,
        "pool_before_after": pool_metrics,
        "annotation_rule": "title_jaccard >= 0.34 or title_tfidf_cos >= 0.5",
        "tau": tau,
        "seconds": round(time.time() - t0, 1),
    }
    (CACHE / "relevance_exp.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def run_all_tables(force: bool = False) -> dict:
    """Собирает все таблицы результатов: relevance / attractiveness / итог."""
    t0 = time.time()
    results: dict = {}
    results["subsample_stats"] = json.loads((features.ZEN_CACHE / "subsample_stats.json").read_text())
    results["relevance"] = json.loads((CACHE / "relevance_meta.json").read_text())
    results["attractiveness"] = json.loads((CACHE / "attractiveness_meta.json").read_text())
    results["relevance_exp"] = relevance_experiments()
    results["attractiveness_ordering"] = attractiveness.eval_ordering()

    # модели
    ranker_meta = train_ranker()
    results["ranker"] = ranker_meta

    # пулы valid/test
    fit = build_pool("fit")["pool"]
    valid = build_pool("valid")["pool"]
    test = build_pool("test")["pool"]
    results["pool_stats"] = {
        "fit": build_pool("fit")["meta"],
        "valid": build_pool("valid")["meta"],
        "test": build_pool("test")["meta"],
    }

    # DCN (кешируем обучение)
    dcn_meta_path = CACHE / "dcn_meta.json"
    if dcn_meta_path.exists() and (CACHE / "dcn.pt").exists() and not force:
        dcn_meta = json.loads(dcn_meta_path.read_text(encoding="utf-8"))
    else:
        dcn_meta = dcn.train_dcn(
            fit,
            valid,
            RANK_FEATURES,
            n_users=load_split_index()["n_users"],
            n_items=load_split_index()["n_items"],
            epochs=2,
        )
        dcn_meta_path.write_text(
            json.dumps({k: v for k, v in dcn_meta.items() if k != "dense_stats"}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    results["dcn"] = {k: v for k, v in dcn_meta.items() if k != "dense_stats"}
    model, stats = dcn.load_dcn(RANK_FEATURES)

    # предсказания
    ranker = load_ranker()
    preds = {}
    for name, pool_df in (("valid", valid), ("test", test)):
        X = pool_df.select(RANK_FEATURES).to_numpy().astype(np.float32)
        preds[(name, "ranker")] = ranker.predict(X)
        preds[(name, "dcn")] = dcn.predict_dcn(model, pool_df, RANK_FEATURES, stats)

    tables = {"valid": [], "test": []}
    for name, pool_df in (("valid", valid), ("test", test)):
        tables[name].append({"method": "TopPop (популярность)", **eval_top_pop(name)})
        tables[name].append({"method": "i2i: порядок по релевантности", **_eval_pool_scores(pool_df, pool_df["max_rel"].to_numpy(), name)})
        tables[name].append({"method": "i2i: порядок по аттрактивности", **_eval_pool_scores(pool_df, pool_df["attr_score"].to_numpy(), name)})
        tables[name].append({"method": "LightGBM lambdarank", **_eval_pool_scores(pool_df, preds[(name, "ranker")], name)})
        tables[name].append({"method": "DCNv2", **_eval_pool_scores(pool_df, preds[(name, "dcn")], name)})
    results["final_tables"] = tables
    results["seconds"] = round(time.time() - t0, 1)
    (CACHE / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


def ensure_results(force: bool = False) -> dict:
    """Возвращает кеш результатов экспериментов (считает, если его нет)."""
    path = CACHE / "results.json"
    if path.exists() and not force:
        return json.loads(path.read_text(encoding="utf-8"))
    return run_all_tables(force=force)


if __name__ == "__main__":
    run_all_tables()
