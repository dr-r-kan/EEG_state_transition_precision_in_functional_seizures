"""Exploratory prediction-error biomarker for FS vs ES, from the same inputs as the registered analysis.

``window_features``: each patient's own interictal windows (waking only in ``wake`` mode) define a Dirichlet
model of microstate transitions (4 x 4 matrix without self-transitions).  Preictal windows are scored against it
(features fixed before any testing):

  S   surprise: cross-entropy of the window's transitions under the interictal model (nats per transition)
  KL  prediction error: S minus the window's own conditional entropy (divergence from the model)
  H   entropy of the window's own transitions (low = stereotyped dynamics)
  V   volatility: JS divergence between consecutive one-minute windows
  a   arousal: (CSI - CPI) / 2, already z-scored to interictal
  U   prediction error not explained by arousal: S residual after the patient's interictal regression of S on a
  dS  accumulation of prediction error: slope of S over the last 10 minutes

All window features except a are robustly z-scored to the patient's interictal windows (interictal windows scored
with a leave-window-out model; the scale has a floor at the median patient scale).  Seizure value = mean over the
final 3 minutes; participant value = mean over the seizures eligible in the matching state-restricted dataset.
Classifier: L2 logistic (C = 1) standardised inside each fold; leave-one-out and 100 x stratified 5-fold AUC, with
a 500-permutation p value for multi-feature models.

``unified``: one divergence of the joint brain-body transition model P(u, s' | s) (u = autonomic action quadrant
of the registered tensor) from the waking interictal model, split exactly by the chain rule two ways:
  D_joint = KL[P(s'|s)] + E_s' KL[P(u|s,s')]   (cortical prediction error + brain-body coupling error)
          = KL[P(u|s)]  + E_u  KL[P(s'|s,u)]   (autonomic policy error + action-conditioned transition error)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

K = 4
OFF = ~np.eye(K, dtype=bool)
SEED = 20261218
FEATURES = ["S", "KL", "H", "V", "a", "U", "dS"]
REGISTERED = ["JS", "kappa", "CSI", "CPI"]
MIN_INTERICTAL_WINDOWS = 5
AWAKE_BELOW = 0.2


def _probs(R, alpha=1.0):
    P = (R + alpha) * OFF
    return P / P.sum(1, keepdims=True)


def _cross_entropy(c, P):
    n = c.sum()
    return -(c[OFF] * np.log(P[OFF])).sum() / n if n else np.nan


def _own_entropy(c):
    P = _probs(c, 0.5)
    occupancy = c.sum(1) / max(c.sum(), 1)
    return -(occupancy[:, None] * P * np.log(np.where(OFF, P, 1))).sum()


def _js(c1, c2):
    p, q = _probs(c1, 0.5)[OFF], _probs(c2, 0.5)[OFF]
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2
    return 0.5 * (p * np.log(p / m)).sum() + 0.5 * (q * np.log(q / m)).sum()


def _iqr_scale(values) -> float:
    return (np.percentile(values, 75) - np.percentile(values, 25)) / 1.349


def _raw_features(w: pd.DataFrame, C: np.ndarray, mode: str):
    """Per participant: raw S, KL, H, V for every window, the interictal reference rows and the S~a regression."""
    out = []
    for pid, g in w.groupby("participant_id"):
        gi = g.index.to_numpy()
        ii = gi[(g.role == "interictal").to_numpy() & (g.awake.to_numpy() if mode == "wake" else True)]
        if len(ii) < MIN_INTERICTAL_WINDOWS:
            continue
        R = C[ii].sum(0)
        ii_set = set(ii)
        S = {k: _cross_entropy(C[k], _probs(R - C[k] if k in ii_set else R)) for k in gi}
        H = {k: _own_entropy(C[k]) for k in gi}
        V = {}
        for _, r in g.sort_values("start_s").groupby("recording_id"):
            idx = r.index.to_numpy()
            for first, second in zip(idx[:-1], idx[1:]):
                if r.loc[second, "start_s"] - r.loc[first, "start_s"] == 60 and C[first].sum() and C[second].sum():
                    V[second] = _js(C[first], C[second])
        KL = {k: S[k] - H[k] for k in gi}
        out.append((pid, g, gi, ii, {"S": S, "KL": KL, "H": H, "V": V}))
    return out


def window_features(windows_pkl: Path, mode: str) -> pd.DataFrame:
    w = pd.read_pickle(windows_pkl)
    C = w[[f"c{i}{j}" for i in range(K) for j in range(K)]].to_numpy(float).reshape(-1, K, K)
    w["awake"] = w.p_sleep < AWAKE_BELOW
    w["a"] = (w.csi - w.cpi) / 2
    raw = _raw_features(w, C, mode)
    scales: dict[str, list] = {}
    for _, _, _, ii, values in raw:                      # scale floors from interictal windows only
        for name, vals in values.items():
            ref = np.array([vals[k] for k in ii if k in vals], float)
            ref = ref[np.isfinite(ref)]
            scales.setdefault(name, []).append(_iqr_scale(ref) if len(ref) > 3 else np.nan)
    floor = {name: float(np.nanmedian(v)) for name, v in scales.items()}
    rows = []
    for pid, g, gi, ii, values in raw:
        S = values["S"]
        s_ii, a_ii = np.array([S[k] for k in ii]), w.loc[ii, "a"].to_numpy()
        ok = np.isfinite(s_ii) & np.isfinite(a_ii)
        beta = np.polyfit(a_ii[ok], s_ii[ok], 1) if ok.sum() >= 5 else np.array([0.0, np.nanmean(s_ii)])
        resid_sd = np.std(s_ii[ok] - np.polyval(beta, a_ii[ok]), ddof=1)

        def z(vals, name):
            ref = np.array([vals[k] for k in ii if k in vals], float)
            ref = ref[np.isfinite(ref)]
            mu, sd = np.median(ref), max(_iqr_scale(ref), floor[name])
            return {k: np.arcsinh((v - mu) / sd) for k, v in vals.items()}

        U = {k: np.arcsinh((S[k] - np.polyval(beta, w.loc[k, "a"])) / max(resid_sd, floor["S"])) for k in gi}
        Z = {name: z(vals, name) for name, vals in values.items()}
        for k in gi:
            if g.loc[k, "role"] == "interictal":
                continue
            rows.append({"participant_id": pid, "recording_id": g.loc[k, "recording_id"],
                         "end_min": g.loc[k, "end_min"], "awake": g.loc[k, "awake"], "p_sleep": g.loc[k, "p_sleep"],
                         "S": Z["S"][k], "KL": Z["KL"][k], "H": Z["H"][k], "V": Z["V"].get(k, np.nan),
                         "a": w.loc[k, "a"], "U": U[k]})
    F = pd.DataFrame(rows)
    return F[F.awake] if mode == "wake" else F


def _folds(y, rng, k=5):
    folds = np.empty(len(y), int)
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        folds[idx] = np.arange(len(idx)) % k
    return folds


def _cv_pred(X, y, folds):
    from sklearn.linear_model import LogisticRegression
    pred = np.full(len(y), np.nan)
    for f in np.unique(folds):
        train, test = folds != f, folds == f
        mu, sd = np.nanmean(X[train], 0), np.nanstd(X[train], 0, ddof=1)
        X_tr, X_te = np.nan_to_num((X[train] - mu) / sd), np.nan_to_num((X[test] - mu) / sd)
        pred[test] = LogisticRegression(C=1.0).fit(X_tr, y[train]).decision_function(X_te)
    return pred


def classify(windows_pkl: Path, dataset_pkl: Path, mode: str, out_dir: Path) -> pd.DataFrame:
    from sklearn.metrics import roc_auc_score
    from ..stats.release import prepare_representation
    from .state_data import load_dataset
    rng = np.random.default_rng(SEED)
    F = window_features(windows_pkl, mode)
    rep = prepare_representation(load_dataset(dataset_pkl)["data"], "matrix")
    ev = rep.events[rep.events.group.isin(["FS", "ES"])]
    wide = ev.pivot_table(index=["recording_id", "participant_id", "group"], columns="outcome",
                          values="change_vs_interictal").reset_index().dropna()
    F = F[F.recording_id.isin(wide.recording_id)]
    last3 = F[F.end_min <= 2]
    final = last3.groupby("recording_id")[["S", "KL", "H", "V", "a", "U", "p_sleep"]].mean()
    final["n_final"] = last3.groupby("recording_id").size()
    trend = F[F.end_min <= 9].dropna(subset=["S"])
    final["dS"] = trend.groupby("recording_id").apply(
        lambda r: -np.polyfit(r.end_min, r.S, 1)[0] if len(r) >= 6 else np.nan)
    final = final[final.n_final >= 2]
    events = wide.merge(final.reset_index(), on="recording_id")
    pt = events.groupby(["participant_id", "group"])[FEATURES + REGISTERED + ["p_sleep"]].mean().reset_index()
    pt["y"] = (pt.group == "FS").astype(int)
    out_dir.mkdir(parents=True, exist_ok=True)
    pt.to_csv(out_dir / f"ai_{mode}_participant_features.csv", index=False)

    def evaluate(cols):
        X, y = pt[cols].to_numpy(float), pt.y.to_numpy()
        loo = roc_auc_score(y, _cv_pred(X, y, np.arange(len(y))))
        k5 = [roc_auc_score(y, _cv_pred(X, y, _folds(y, rng))) for _ in range(100)]
        return loo, float(np.mean(k5)), *np.percentile(k5, [5, 95])

    def permutation_p(cols, observed, n=500):
        X, y = pt[cols].to_numpy(float), pt.y.to_numpy()
        null = []
        for _ in range(n):
            yp = rng.permutation(y)
            null.append(roc_auc_score(yp, _cv_pred(X, yp, _folds(yp, rng))))
        return (1 + np.sum(np.array(null) >= observed)) / (n + 1)

    models = [(f, [f]) for f in FEATURES] + [("active-inference set (all 7)", FEATURES),
                                             ("comparator: four registered measures vs interictal", REGISTERED),
                                             ("active-inference set + four registered measures",
                                              FEATURES + REGISTERED)]
    if mode == "all":
        models.append(("sleep only", ["p_sleep"]))
    rows = []
    for name, cols in models:
        loo, k5, lo, hi = evaluate(cols)
        p = permutation_p(cols, k5) if len(cols) > 1 else np.nan
        rows.append({"mode": mode, "model": name, "n_fs": int(pt.y.sum()), "n_es": int((1 - pt.y).sum()),
                     "auc_loso": loo, "auc_5fold_x100": k5, "auc_5fold_p5": lo, "auc_5fold_p95": hi, "perm_p": p})
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / f"ai_{mode}_auc.csv", index=False)
    print(f"  biomarker ({mode}): {int(pt.y.sum())} FS / {int((1 - pt.y).sum())} ES", flush=True)
    return table


# --------------------------------------------------------------------------- unified divergence
U_ACTIONS = 4
NAMES = ["D_joint", "cortical_PE", "coupling_PE", "policy_PE", "B_tensor_PE"]


def _joint(counts, alpha):
    P = counts + alpha * OFF[:, None, :]
    return P / P.sum(axis=(1, 2), keepdims=True)          # P(u, s' | s)


def _kl(p, q, axis):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nansum(np.where(p > 0, p * np.log(p / q), 0), axis=axis)


def _terms(c, R):
    n_s = c.sum(axis=(1, 2))
    if n_s.sum() < 10:
        return None
    occupancy = n_s / n_s.sum()
    P, Q = _joint(c, 0.05), _joint(R, 0.5)
    total = _kl(P, Q, (1, 2))
    cortical = _kl(P.sum(1), Q.sum(1), 1)                  # P(s'|s)
    policy = _kl(P.sum(2), Q.sum(2), 1)                    # P(u|s)
    f = lambda x: float((occupancy * x).sum())
    return {"D_joint": f(total), "cortical_PE": f(cortical), "coupling_PE": f(total - cortical),
            "policy_PE": f(policy), "B_tensor_PE": f(total - policy)}


def unified(windows_pkl: Path, dataset_pkl: Path, out_dir: Path) -> pd.DataFrame:
    from sklearn.metrics import roc_auc_score
    from ..stats.release import prepare_representation
    from .state_data import load_dataset
    w = pd.read_pickle(windows_pkl)
    T = w[[f"t{u}{i}{j}" for u in range(U_ACTIONS) for i in range(K) for j in range(K)]].to_numpy(float) \
        .reshape(-1, U_ACTIONS, K, K)
    T = T.transpose(0, 2, 1, 3) * OFF[None, :, None, :]   # -> [window, s, u, s'], no self-transitions
    w["awake"] = w.p_sleep < AWAKE_BELOW
    raw = []
    for pid, g in w.groupby("participant_id"):
        gi = g.index.to_numpy()
        ii = gi[((g.role == "interictal") & g.awake).to_numpy()]
        if len(ii) < MIN_INTERICTAL_WINDOWS:
            continue
        R, ii_set = T[ii].sum(0), set(ii)
        for k in gi:
            r = _terms(T[k], R - T[k] if k in ii_set else R)
            if r:
                raw.append({"k": k, "participant_id": pid, "ii": k in ii_set, **r})
    raw = pd.DataFrame(raw).set_index("k")
    interictal = raw[raw.ii]
    scale = interictal.groupby("participant_id")[NAMES].agg(lambda x: (x.quantile(.75) - x.quantile(.25)) / 1.349)
    floor, median = scale.median(), interictal.groupby("participant_id")[NAMES].median()
    Z = raw.copy()
    for n in NAMES:
        Z[n] = np.arcsinh((raw[n] - raw.participant_id.map(median[n]))
                          / np.maximum(raw.participant_id.map(scale[n]), floor[n]))
    Z = Z.join(w[["recording_id", "role", "end_min", "awake"]])
    Z = Z[(Z.role != "interictal") & Z.awake & (Z.end_min <= 2)]
    rep = prepare_representation(load_dataset(dataset_pkl)["data"], "matrix")
    ev = rep.events[rep.events.group.isin(["FS", "ES"])][["recording_id", "group"]].drop_duplicates()
    per_event = Z.groupby("recording_id")[NAMES].mean()[Z.groupby("recording_id").size() >= 2]
    events = ev.merge(per_event.reset_index(), on="recording_id")
    pt = events.join(w.drop_duplicates("recording_id").set_index("recording_id").participant_id, on="recording_id") \
        .groupby(["participant_id", "group"])[NAMES].mean().reset_index()
    pt["y"] = (pt.group == "FS").astype(int)
    out_dir.mkdir(parents=True, exist_ok=True)
    pt.to_csv(out_dir / "unified_participant_features.csv", index=False)
    rng = np.random.default_rng(3)
    rows = []
    for n in NAMES:
        y, x = pt.y.values, pt[n].values
        boots = [roc_auc_score(y[k], x[k]) for k in (rng.integers(0, len(y), len(y)) for _ in range(2000))
                 if y[k].min() != y[k].max()]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({"term": n, "auc_FS_higher": roc_auc_score(y, x), "ci_low": lo, "ci_high": hi,
                     "mean_FS": x[y == 1].mean(), "mean_ES": x[y == 0].mean()})
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "unified_auc.csv", index=False)
    pt[NAMES].corr(method="spearman").round(4).to_csv(out_dir / "unified_term_correlations.csv")
    return table
