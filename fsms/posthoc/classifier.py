"""Does correcting for sleep/wake state change FS-vs-ES classification?

Participant level (FS-only vs ES-only); each participant is one row, so leave-one-out is leave-one-subject-out.
Every standardisation and residualisation constant is re-estimated inside each training fold.  Also reports the
registered A4 leave-one-out AUC on the same dataset, and repeated stratified 5-fold AUCs (100 repeats).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261218
OUTCOMES = ("JS", "kappa", "CSI", "CPI")
STATE = ("sleep_final", "sleep_change")
MODELS = [
    ("registered JS + a", ("JS", "a"), ()),
    ("state only (sleep in final minute and its change)", STATE, ()),
    ("JS + a + state", ("JS", "a", *STATE), ()),
    ("JS + a, residualised on state", ("JS", "a"), STATE),
    ("all four changes (JS, kappa, CSI, CPI)", OUTCOMES, ()),
    ("all four changes, residualised on state", OUTCOMES, STATE),
    ("final minute vs interictal: JS + CPI", ("JS_ii", "CPI_ii"), ()),
    ("final minute vs interictal: JS + CPI, residualised on state", ("JS_ii", "CPI_ii"), STATE),
    ("final minute vs interictal: all four", tuple(o + "_ii" for o in OUTCOMES), ()),
]


def participant_table(rep, windows: pd.DataFrame) -> pd.DataFrame:
    ev = rep.events[rep.events.group.isin(["FS", "ES"])]
    wide = ev.pivot_table(index=["recording_id", "participant_id", "group"], columns="outcome",
                          values="change").reset_index().dropna(subset=list(OUTCOMES))
    vs_ii = ev.pivot_table(index="recording_id", columns="outcome", values="change_vs_interictal")
    for o in OUTCOMES:
        wide[o + "_ii"] = wide.recording_id.map(vs_ii[o])
    pre = windows[windows.period == "preictal"]
    final = pre[pre.window_end_min == 0].groupby("recording_id").p_sleep.mean()
    base = pre[pre.window_end_min.between(10, 19)].groupby("recording_id").p_sleep.mean()
    wide["sleep_final"] = wide.recording_id.map(final)
    wide["sleep_change"] = wide.sleep_final - wide.recording_id.map(base)
    cols = [*OUTCOMES, *(o + "_ii" for o in OUTCOMES), *STATE]
    t = wide.groupby(["participant_id", "group"])[cols].mean().reset_index().dropna()
    t["a"] = (t.CSI - t.CPI) / 2
    t["y"] = (t.group == "FS").astype(float)
    return t


def design(train, apply, feats, resid_on=()):
    """Standardise (and optionally residualise on state) with constants from ``train`` only."""
    X_tr, X_ap = train[list(feats)].to_numpy(float), apply[list(feats)].to_numpy(float)
    if resid_on:
        S_tr = np.column_stack([np.ones(len(train)), train[list(resid_on)].to_numpy(float)])
        S_ap = np.column_stack([np.ones(len(apply)), apply[list(resid_on)].to_numpy(float)])
        B = np.linalg.lstsq(S_tr, X_tr, rcond=None)[0]
        X_tr, X_ap = X_tr - S_tr @ B, X_ap - S_ap @ B
    m, s = X_tr.mean(0), X_tr.std(0, ddof=1)
    return np.column_stack([np.ones(len(X_tr)), (X_tr - m) / s]), np.column_stack([np.ones(len(X_ap)), (X_ap - m) / s])


def loso(t, feats, resid_on, rng):
    from ..stats import logistic
    pred = np.full(len(t), np.nan)
    for i in range(len(t)):
        train = t.drop(index=t.index[i])
        X_tr, X_ap = design(train, t.iloc[[i]], feats, resid_on)
        pred[i] = (X_ap @ logistic.fit_logit(X_tr, train.y.to_numpy()).beta)[0]
    y = t.y.to_numpy()
    boots = []
    for _ in range(2000):
        k = rng.integers(0, len(y), len(y))
        if y[k].min() != y[k].max():
            boots.append(logistic.auc(pred[k], y[k]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    yhat = pred > 0
    balanced = 0.5 * (yhat[y == 1].mean() + (~yhat[y == 0]).mean())
    return logistic.auc(pred, y), lo, hi, balanced


def kfold(t, feats, resid_on, rng, k=5, reps=100):
    from ..stats import logistic
    y = t.y.to_numpy()
    aucs = []
    for _ in range(reps):
        pred = np.full(len(t), np.nan)
        fold = np.empty(len(t), int)
        for cls in (0, 1):
            idx = np.flatnonzero(y == cls)
            rng.shuffle(idx)
            fold[idx] = np.arange(len(idx)) % k
        for f in range(k):
            train, test = t[fold != f], t[fold == f]
            X_tr, X_te = design(train, test, feats, resid_on)
            pred[fold == f] = X_te @ logistic.fit_logit(X_tr, train.y.to_numpy()).beta
        aucs.append(logistic.auc(pred, y))
    return float(np.mean(aucs)), *np.percentile(aucs, [5, 95])


def run(datasets: dict[str, Path], out_csv: Path) -> pd.DataFrame:
    from ..stats.classification import run_classification
    from ..stats.release import prepare_representation
    from .state_data import load_dataset
    rng = np.random.default_rng(SEED)
    rows = []
    for name, path in datasets.items():
        d = load_dataset(path)
        for representation in ("tensor", "matrix"):
            rep = prepare_representation(d["data"], representation)
            registered = run_classification(rep, n_boot=200).primary.models.set_index("model")
            t = participant_table(rep, d["windows"])
            for model, feats, resid in MODELS:
                if resid and t[list(resid)].std().min() < 1e-6:
                    continue
                auc, lo, hi, balanced = loso(t, feats, resid, rng)
                kf, klo, khi = kfold(t, feats, resid, rng)
                rows.append({"dataset": name, "representation": representation, "model": model,
                             "n_fs": int(t.y.sum()), "n_es": int((1 - t.y).sum()), "auc_loso": auc, "ci_low": lo,
                             "ci_high": hi, "balanced_accuracy": balanced, "auc_5fold_x100": kf,
                             "auc_5fold_p5": klo, "auc_5fold_p95": khi,
                             "pipeline_M_JS+a_auc_loo": registered.loc["M_JS+a", "auc_loo"]})
            print(f"  classifier: {name} {representation} done", flush=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(out_csv, index=False)
    return table
