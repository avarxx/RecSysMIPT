"""DCNv2 (Deep & Cross Network v2) для финального ранжирования.

Алгоритм из второй части курса «РекСис» (неделя 5, семинар 5): кросс-слой
``x_{l+1} = x0 ⊙ (W x_l + b) + x_l`` учит явные взаимодействия признаков,
deep-часть — неявные; в отличие от MLP, cross-слой хорошо моделирует
произведения/пересечения признаков.

Вход: числовые признаки пары (user, candidate) + эмбеддинги id пользователя и
объекта (категориальные признаки). Лосс — BCE, метрика валидации — NDCG@10 по
группам пользователей.
"""
from __future__ import annotations

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from . import metrics
from .features import CACHE

SEED = 42
# macOS: torch+OpenMP может конфликтовать с другими библиотеками (lightgbm/implicit)
# при многопоточном исполнении — используем один поток (данные небольшие, CPU достаточно).
torch.set_num_threads(1)


class CrossLayer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.linear = nn.Linear(dim, dim)

    def forward(self, x0: torch.Tensor, xl: torch.Tensor) -> torch.Tensor:
        return x0 * self.linear(xl) + xl


class CrossNetwork(nn.Module):
    def __init__(self, dim: int, n_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([CrossLayer(dim) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xl = x
        for layer in self.layers:
            xl = layer(x, xl)
        return xl


class DeepNetwork(nn.Module):
    def __init__(self, in_dim: int, hidden: list[int], dropout: float = 0.1):
        super().__init__()
        layers = []
        d = in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DCNv2(nn.Module):
    """DCNv2: cross-сеть по конкатенации dense-признаков и эмбеддингов + deep."""

    def __init__(
        self,
        n_dense: int,
        n_users: int,
        n_items: int,
        emb_dim: int = 16,
        cross_layers: int = 2,
        deep: tuple[int, ...] = (256, 256),
        dropout: float = 0.1,
    ):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, emb_dim)
        self.item_emb = nn.Embedding(n_items, emb_dim)
        input_dim = n_dense + 2 * emb_dim
        self.cross = CrossNetwork(input_dim, cross_layers)
        self.deep = DeepNetwork(input_dim, list(deep), dropout)
        self.head = nn.Linear(deep[-1], 1)

    def forward(self, xd: torch.Tensor, user: torch.Tensor, item: torch.Tensor) -> torch.Tensor:
        x0 = torch.cat([xd, self.user_emb(user), self.item_emb(item)], dim=1)
        h = self.deep(self.cross(x0))
        return self.head(h).squeeze(1)


def _prepare(df, feature_cols: list[str], dense_stats: tuple | None = None):
    X = df.select(feature_cols).to_numpy().astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    if dense_stats is None:
        mean = X.mean(axis=0)
        std = X.std(axis=0) + 1e-6
        dense_stats = (mean, std)
    mean, std = dense_stats
    X = np.clip((X - mean) / std, -8, 8)
    user = df["user_idx"].to_numpy().astype(np.int64)
    item = df["cand_idx"].to_numpy().astype(np.int64)
    return X, user, item, dense_stats


def _sample_training(df, max_neg_per_user: int = 40):
    """Оставляет всех позитивов + не более max_neg_per_user негативов на юзера."""
    users = df["user_idx"].to_numpy()
    labels = df["label"].to_numpy().astype(np.int8)
    rng = np.random.default_rng(SEED)
    keep = np.zeros(len(df), dtype=bool)
    keep[labels == 1] = True
    neg_idx = np.flatnonzero(labels == 0)
    neg_users = users[neg_idx]
    order = np.argsort(neg_users, kind="stable")
    neg_idx = neg_idx[order]
    neg_users = neg_users[order]
    starts = np.r_[0, np.flatnonzero(neg_users[1:] != neg_users[:-1]) + 1]
    counts = np.diff(np.r_[starts, len(neg_idx)])
    for st, cnt in zip(starts, counts):
        take = min(cnt, max_neg_per_user)
        chosen = rng.choice(neg_idx[st : st + cnt], size=take, replace=False)
        keep[chosen] = True
    return keep


def _predict(model: DCNv2, X, user, item, batch: int = 16384) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for lo in range(0, len(X), batch):
            xb = torch.from_numpy(X[lo : lo + batch])
            ub = torch.from_numpy(user[lo : lo + batch])
            ib = torch.from_numpy(item[lo : lo + batch])
            out.append(model(xb, ub, ib).numpy())
    return np.concatenate(out)


def _eval_ndcg(model: DCNv2, df, X, user, item, k: int = 10, max_rows_per_user: int | None = None) -> float:
    if max_rows_per_user is not None:
        sub = _sample_training(df, max_neg_per_user=max_rows_per_user)
        X, user, item = X[sub], user[sub], item[sub]
        df = df.filter(pl.Series("_k", sub))
    scores = _predict(model, X, user, item)
    groups = df["user_idx"].to_numpy()
    rel = df["label"].to_numpy().astype(np.float64)
    n_targets = np.zeros(len(df), dtype=np.float64)
    uniq, inv = np.unique(groups, return_inverse=True)
    pos_per_user = np.bincount(inv, weights=rel, minlength=len(uniq))
    n_targets = pos_per_user[inv]
    res = metrics.eval_rankings(groups, scores, rel, n_targets, k=k)
    return res["ndcg@k"], res


def train_dcn(
    fit_df,
    valid_df,
    feature_cols: list[str],
    n_users: int,
    n_items: int,
    epochs: int = 2,
    batch_size: int = 16384,
    lr: float = 1e-3,
    deep: tuple[int, ...] = (128, 128),
    seed: int = SEED,
) -> dict:
    """Обучение DCNv2 на пуле fit с early stopping по NDCG@10 на valid."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    keep = _sample_training(fit_df, max_neg_per_user=25)
    fit = fit_df.filter(__import__("polars").Series("_k", keep))
    X, user, item, stats = _prepare(fit, feature_cols)
    y = fit["label"].to_numpy().astype(np.float32)
    Xv, uv, iv, _ = _prepare(valid_df, feature_cols, stats)

    dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(user), torch.from_numpy(item), torch.from_numpy(y))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    model = DCNv2(len(feature_cols), n_users, n_items, deep=deep)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    pos_weight = torch.tensor([max((len(y) - y.sum()) / max(y.sum(), 1), 1.0) * 0.1])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best = (-1.0, None, -1)
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for xb, ub, ib, yb in loader:
            opt.zero_grad()
            logits = model(xb, ub, ib)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(yb)
        ndcg_val, _ = _eval_ndcg(model, valid_df, Xv, uv, iv, max_rows_per_user=25)
        history.append({"epoch": epoch + 1, "train_loss": round(total / max(len(y), 1), 4), "val_ndcg@10": round(float(ndcg_val), 4)})
        print(history[-1])
        if ndcg_val > best[0]:
            best = (float(ndcg_val), {k: v.clone() for k, v in model.state_dict().items()}, epoch + 1)
    model.load_state_dict(best[1])
    torch.save(
        {"state_dict": best[1], "n_dense": len(feature_cols), "n_users": n_users, "n_items": n_items, "stats": stats},
        str(CACHE / "dcn.pt"),
    )
    return {
        "best_val_ndcg@10": round(best[0], 4),
        "best_epoch": best[2],
        "history": history,
        "n_train_rows": int(keep.sum()),
        "dense_stats": {"mean": stats[0].tolist(), "std": stats[1].tolist()},
    }


def load_dcn(feature_cols: list[str]) -> tuple[DCNv2, tuple]:
    ckpt = torch.load(str(CACHE / "dcn.pt"), weights_only=False)
    sd = ckpt["state_dict"]
    hidden = [int(sd[k].shape[0]) for k in sorted(sd) if k.startswith("deep.net.") and k.endswith(".weight")]
    n_deep_layers = len([k for k in sd if k.startswith("deep.net.") and k.endswith(".weight")])
    deep = tuple(hidden[:n_deep_layers]) if hidden else (256, 256)
    model = DCNv2(len(feature_cols), ckpt["n_users"], ckpt["n_items"], deep=deep)
    model.load_state_dict(sd)
    model.eval()
    return model, tuple(ckpt["stats"])


def predict_dcn(model: DCNv2, df, feature_cols: list[str], stats: tuple, batch: int = 16384) -> np.ndarray:
    X, user, item, _ = _prepare(df, feature_cols, stats)
    return _predict(model, X, user, item, batch=batch)
