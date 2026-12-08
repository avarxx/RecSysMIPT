"""Код ДЗ2 по рекомендательным системам (датасет Дзена).

Модули:
    data         — парсинг/кеширование данных, подвыборка, разбиение;
    features     — каталог/статистики, TF-IDF/Jaccard/LSA-признаки текстов;
    i2i          — i2i-списки (Jaccard, NPMI, SVD, ALS, текст);
    relevance    — модель и фильтр релевантности i2i-пар;
    attractiveness — модель аттрактивности пары (user, source, candidate);
    ranking      — пул кандидатов, финальные LightGBM/DCN ранкеры, таблицы;
    dcn          — DCNv2 (PyTorch);
    metrics      — NDCG@k / Recall@k по группам;
    pipeline     — оркестрация стадий.
"""
