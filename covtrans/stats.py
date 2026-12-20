"""Group comparison helpers: Hedges g, Mann-Whitney p, rank AUC with a bootstrap CI, cross-validated logistic AUC and a
paired bootstrap of the difference between two scores' AUCs.  One row per unit (patient)."""
from __future__ import annotations

import numpy as np
from scipy.stats import mannwhitneyu


def hedges_g(x1: np.ndarray, x0: np.ndarray) -> float:
    n1, n0 = len(x1), len(x0)
    if n1 < 2 or n0 < 2:
        return np.nan
    sp = np.sqrt(((n1 - 1) * np.var(x1, ddof=1) + (n0 - 1) * np.var(x0, ddof=1)) / (n1 + n0 - 2))
    j = 1 - 3 / (4 * (n1 + n0) - 9)
    return float(j * (np.mean(x1) - np.mean(x0)) / sp) if sp > 0 else np.nan


def auc(y: np.ndarray, x: np.ndarray) -> float:
    """Rank AUC = P(x of a positive > x of a negative), ties count one half."""
    from scipy.stats import rankdata
    y, x = np.asarray(y), np.asarray(x, float)
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(x)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _strat_boot(y, rng):
    i1, i0 = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    return np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))]


def compare(y: np.ndarray, x: np.ndarray, n_boot: int = 2000, seed: int = 1) -> dict:
    y, x = np.asarray(y), np.asarray(x, float)
    ok = np.isfinite(x)
    y, x = y[ok], x[ok]
    if min((y == 1).sum(), (y == 0).sum()) < 3:
        return {"n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum()), "note": "too few finite values"}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        k = _strat_boot(y, rng)
        boots.append(auc(y[k], x[k]))
    p = mannwhitneyu(x[y == 1], x[y == 0]).pvalue if min((y == 1).sum(), (y == 0).sum()) > 0 else np.nan
    return {"n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum()), "mean_pos": float(x[y == 1].mean()),
            "mean_neg": float(x[y == 0].mean()), "hedges_g": hedges_g(x[y == 1], x[y == 0]),
            "mannwhitney_p": float(p), "auc": auc(y, x), "auc_ci_low": float(np.nanpercentile(boots, 2.5)),
            "auc_ci_high": float(np.nanpercentile(boots, 97.5))}


def paired_auc_difference(y, x_new, x_old, n_boot: int = 2000, seed: int = 2) -> dict:
    """AUC(new) - AUC(old) on the same units, with a stratified bootstrap 95% CI and two-sided bootstrap p."""
    y, a, b = np.asarray(y), np.asarray(x_new, float), np.asarray(x_old, float)
    ok = np.isfinite(a) & np.isfinite(b)
    y, a, b = y[ok], a[ok], b[ok]
    if min((y == 1).sum(), (y == 0).sum()) < 3:
        return {"n": int(len(y)), "note": "too few finite values"}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        k = _strat_boot(y, rng)
        diffs.append(auc(y[k], a[k]) - auc(y[k], b[k]))
    diffs = np.array(diffs)
    obs = auc(y, a) - auc(y, b)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"n": int(len(y)), "auc_new": auc(y, a), "auc_old": auc(y, b), "auc_difference": float(obs),
            "ci_low": float(np.percentile(diffs, 2.5)), "ci_high": float(np.percentile(diffs, 97.5)),
            "bootstrap_p": float(min(1.0, p))}


def _folds(y, rng, k=5):
    folds = np.empty(len(y), int)
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        folds[idx] = np.arange(len(idx)) % k
    return folds


def _cv_pred(X, y, folds, C=1.0):
    from sklearn.linear_model import LogisticRegression
    pred = np.full(len(y), np.nan)
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        mu, sd = X[tr].mean(0), X[tr].std(0, ddof=1)
        sd = np.where(sd > 0, sd, 1.0)
        model = LogisticRegression(C=C).fit((X[tr] - mu) / sd, y[tr])
        pred[te] = model.decision_function((X[te] - mu) / sd)
    return pred


def cv_logistic(y, X, repeats: int = 100, seed: int = 20261220) -> dict:
    """L2 logistic (C = 1), scaling inside each training fold: leave-one-subject-out AUC and the mean (5th-95th
    percentile) AUC of ``repeats`` x stratified 5-fold."""
    y = np.asarray(y)
    X = np.asarray(X, float).reshape(len(y), -1)
    ok = np.isfinite(X).all(axis=1)
    y, X = y[ok], X[ok]
    rng = np.random.default_rng(seed)
    loso = auc(y, _cv_pred(X, y, np.arange(len(y))))
    k5 = [auc(y, _cv_pred(X, y, _folds(y, rng))) for _ in range(repeats)]
    return {"auc_loso": loso, "auc_5fold_mean": float(np.mean(k5)), "auc_5fold_p5": float(np.percentile(k5, 5)),
            "auc_5fold_p95": float(np.percentile(k5, 95))}
