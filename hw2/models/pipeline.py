"""Единая точка входа для подготовки данных и артефактов пайплайна ДЗ2.

Стадии (в порядке выполнения)::

    python -m models.pipeline --data        # распарсить gzip -> parquet кеш
    python -m models.pipeline --features    # текстовые TF-IDF/Jaccard/LSA
    python -m models.pipeline --i2i         # i2i-списки (co-visitation/SVD/ALS/text)
    python -m models.pipeline --relevance   # pair-table + модель релевантности
    python -m models.pipeline --attract     # модель аттрактивности
    python -m models.pipeline --rankers     # пулы, LightGBM, DCN, финальные таблицы
    python -m models.pipeline --all         # всё сразу

Данные и кеши не коммитятся: см. ``hw2/DATA.md``.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import attractiveness, data, dcn, features, i2i, ranking, relevance

CACHE = features.CACHE
TIMES_PATH = CACHE / "stage_times.json"


def _stamp(times: dict, stage: str, t0: float) -> None:
    times[stage] = round(time.time() - t0, 1)
    CACHE.mkdir(parents=True, exist_ok=True)
    TIMES_PATH.write_text(json.dumps(times, ensure_ascii=False, indent=2), encoding="utf-8")


def run_data(force: bool = False) -> dict:
    t0 = time.time()
    times = _load_times()
    data.prepare_raw_cache(force=force)
    data.make_subsample()
    data.load_splits()
    _stamp(times, "data", t0)
    return times


def run_features(force: bool = False) -> dict:
    t0 = time.time()
    times = _load_times()
    features.build_text_features(force=force)
    _stamp(times, "features", t0)
    return times


def run_i2i(force: bool = False) -> dict:
    t0 = time.time()
    times = _load_times()
    i2i.build_all(force=force)
    i2i.build_lookup(force=force)
    _stamp(times, "i2i", t0)
    return times


def run_relevance(force: bool = False) -> dict:
    t0 = time.time()
    times = _load_times()
    if force or not (CACHE / "pair_table.parquet").exists():
        relevance.build_pair_table(force=force)
    relevance.build_rel_lookup()
    _stamp(times, "relevance", t0)
    return times


def run_attractiveness(force: bool = False) -> dict:
    t0 = time.time()
    times = _load_times()
    attractiveness.train(force=force)
    _stamp(times, "attractiveness", t0)
    return times


def run_rankers(force: bool = False) -> dict:
    t0 = time.time()
    times = _load_times()
    results = ranking.run_all_tables(force=force)
    _stamp(times, "rankers", t0)
    return results


def run_all(force: bool = False) -> None:
    """Полный пайплайн с нуля (data/features/relevance — только если кеша нет)."""
    run_data(force=force)
    run_features(force=force)
    run_i2i(force=force)
    run_relevance(force=force)
    run_attractiveness(force=force)
    run_rankers(force=force)


def _load_times() -> dict:
    if TIMES_PATH.exists():
        return json.loads(TIMES_PATH.read_text(encoding="utf-8"))
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Пайплайн ДЗ2 (Дзен RecSys)")
    parser.add_argument("--data", action="store_true", help="парсинг исходных данных")
    parser.add_argument("--features", action="store_true", help="текстовые признаки")
    parser.add_argument("--i2i", action="store_true", help="i2i-списки")
    parser.add_argument("--relevance", action="store_true", help="модель релевантности")
    parser.add_argument("--attract", action="store_true", help="модель аттрактивности")
    parser.add_argument("--rankers", action="store_true", help="финальные ранкеры и таблицы")
    parser.add_argument("--all", action="store_true", help="все стадии")
    parser.add_argument("--force", action="store_true", help="пересчитать кеши стадии")
    args = parser.parse_args()

    if args.all:
        run_all(force=args.force)
        return
    times = _load_times()
    if args.data:
        times = run_data(force=args.force)
    if args.features:
        times = run_features(force=args.force)
    if args.i2i:
        times = run_i2i(force=args.force)
    if args.relevance:
        times = run_relevance(force=args.force)
    if args.attract:
        times = run_attractiveness(force=args.force)
    if args.rankers:
        run_rankers(force=args.force)
    print(json.dumps(times, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
