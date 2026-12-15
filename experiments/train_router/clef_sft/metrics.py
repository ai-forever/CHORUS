"""Метрики бинарного «решит / не решит» (только numpy, без sklearn).

Положительный класс — «малая модель решит» (label True, p = P(true)). Доля решённых в данных ~0.55, поэтому
F1 положительного класса сам по себе мало что говорит (константа «всегда решит» даёт ~0.71): смотреть вместе с
F1 отрицательного класса, macro-F1 и AUC.

Входы функций: y — [n] bool (метки), s / p — [n] float (P(true)), benches — [n] str.

Главная метрика выбора — auc_macro_bench: AUC внутри каждого бенчмарка, усреднённый по бенчмаркам. Общий AUC
по смеси бенчмарков завышен: модель может просто узнать бенчмарк по стилю задачи и выдать его долю решённых
(эту «априорную» планку показывает bench_prior_auc).
"""
from typing import Dict, Iterable, List, Optional

import numpy as np

MIN_BENCH_N = 20  # бенчмарк входит в макро-усреднение, если записей >= MIN_BENCH_N и есть оба класса


def auc(y: np.ndarray, s: np.ndarray) -> float:
    """ROC AUC через ранги (Манн — Уитни): вероятность, что случайная решённая задача получит P(true) выше
    случайной нерешённой; ничьи — средним рангом. NaN, если в выборке один класс."""
    y = np.asarray(y, bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), float)
    s_sorted = np.asarray(s)[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1   # одинаковым score — средний ранг группы
        i = j + 1
    # сумма рангов положительных минус минимально возможная = число пар (pos, neg), где pos выше
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    """Average precision (площадь под кривой precision-recall): среднее precision в позициях положительных
    при сортировке по убыванию score. Для «не решит» зовётся как average_precision(~y, 1 - p)."""
    y = np.asarray(y, bool)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-np.asarray(s), kind="mergesort")
    hits = y[order]
    prec = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float((prec * hits).sum() / hits.sum())


def at_threshold(y: np.ndarray, p: np.ndarray, t: float) -> Dict[str, float]:
    """Решение «решит», если p >= t. Precision / recall / F1 для обоих классов, macro-F1, accuracy, balanced
    accuracy, доля «решит» и матрица ошибок (tp, fp, fn, tn; положительный класс — «решит»)."""
    y = np.asarray(y, bool)
    pred = np.asarray(p) >= t
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    fn, tn = int((~pred & y).sum()), int((~pred & ~y).sum())

    def prf(tp_, fp_, fn_):   # precision, recall, F1 класса по его tp / fp / fn
        pr = tp_ / (tp_ + fp_) if tp_ + fp_ else 0.0
        rc = tp_ / (tp_ + fn_) if tp_ + fn_ else 0.0
        return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)

    p_pos, r_pos, f_pos = prf(tp, fp, fn)
    p_neg, r_neg, f_neg = prf(tn, fn, fp)   # класс «не решит»: его tp = наш tn и т.д.
    n = len(y)
    return {"precision_pos": p_pos, "recall_pos": r_pos, "f1_pos": f_pos,
            "precision_neg": p_neg, "recall_neg": r_neg, "f1_neg": f_neg,
            "f1_macro": (f_pos + f_neg) / 2, "accuracy": (tp + tn) / n if n else float("nan"),
            "balanced_accuracy": (r_pos + r_neg) / 2, "pred_pos_rate": float(pred.mean()) if n else float("nan"),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def best_threshold(y: np.ndarray, p: np.ndarray, key: str = "f1_macro") -> float:
    """Порог, максимизирующий key (по умолчанию macro-F1) — выбирать ТОЛЬКО на val."""
    grid = np.unique(np.round(np.asarray(p), 4))   # кандидаты — сами значения p
    if len(grid) > 400:                             # не больше 401 кандидата: квантили p
        grid = np.quantile(p, np.linspace(0, 1, 401))
    best_t, best_v = 0.5, -1.0
    for t in grid:
        v = at_threshold(y, p, float(t))[key]
        if v > best_v:
            best_t, best_v = float(t), v
    return best_t


def calibration(y: np.ndarray, p: np.ndarray, bins: int = 10) -> Dict[str, float]:
    """Калибровка: Brier (средний (p − y)²), ECE (по 10 корзинам p: |средняя p − доля решённых|, взвешенно по
    размеру корзины), logloss (средний −log вероятности верного ответа)."""
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p < b) if b < 1 else (p >= a)
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return {"brier": float(((p - y) ** 2).mean()), "ece": float(ece),
            "logloss": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())}


def compute(y: Iterable[bool], p: Iterable[float], benches: Iterable[str], threshold: float = 0.5,
            bench_prior: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Полный набор метрик сплита. bench_prior — доля решённых по бенчмаркам на train (априорная планка)."""
    y, p, benches = np.asarray(list(y), bool), np.asarray(list(p), float), np.asarray(list(benches))
    out: Dict[str, float] = {"n": len(y), "pos_rate": float(y.mean()), "threshold": threshold,
                             "auc": auc(y, p), "ap_pos": average_precision(y, p),
                             "ap_neg": average_precision(~y, 1 - p)}
    out.update(at_threshold(y, p, threshold))
    out.update(calibration(y, p))
    out["f1_pos_always_yes"] = 2 * out["pos_rate"] / (1 + out["pos_rate"])   # F1 «решит» у константы «всегда да»
    per_bench: List[float] = []
    for b in sorted(set(benches.tolist())):
        m = benches == b
        a = auc(y[m], p[m])
        out[f"bench/{b}/n"] = int(m.sum())
        out[f"bench/{b}/pos_rate"] = float(y[m].mean())
        out[f"bench/{b}/auc"] = a
        out[f"bench/{b}/f1_macro"] = at_threshold(y[m], p[m], threshold)["f1_macro"]
        if m.sum() >= MIN_BENCH_N and not np.isnan(a):
            per_bench.append(a)
    out["auc_macro_bench"] = float(np.mean(per_bench)) if per_bench else float("nan")
    if bench_prior is not None:
        # score задачи = доля решённых её бенчмарка на train: AUC модели, которая только узнаёт бенчмарк
        prior = np.array([bench_prior.get(b, float(np.mean(list(bench_prior.values())))) for b in benches])
        out["bench_prior_auc"] = auc(y, prior)
    return out
