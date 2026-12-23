"""EXPLORATORY: can FS vs ES be predicted from interictal data alone?  Not preregistered.

Specification (FS microstates reference doc, section 6 step 3, written before this was run):

* features per participant from interictal windows only:
  - microstate block: coverage and mean duration of A, B, C, F;
  - transition block: the 12 off-diagonal transition probabilities, the entropy rate and predictability (median log
    kappa of each one-minute window against a diagnosis-blind cohort reference matrix, registered ``fit_kappa``);
  - coupling block: brain-heart coupling, the conditional mutual information I(u; s' | s) between the registered
    tensor's soft autonomic-direction weights u and the next state s' given the current state s;
  - cardiac block: resting heart rate, ln RMSSD, CSI and CPI (raw, not interictal-referenced, levels);
* models: each block alone, then all together; L2 logistic regression (C = 1), standardisation inside folds,
  leave-one-subject-out (LOSO) with a 2000-draw bootstrap CI, 100 x stratified 5-fold, and a 500-draw permutation test;
* amount of interictal data controlled by subsampling every participant to the same number of one-minute windows
  (20 random draws, features averaged over draws); the amount itself is also tested as a predictor;
* sleep: waking windows only (primary); sensitivity with all interictal windows plus sleep proportion as covariate.

FS-only vs ES-only participants; AUC > 0.5 means the model ranks FS higher.

Usage: python -m fsms.posthoc.interictal_classifier <transitions dir> <native autonomic csv.gz> <pseudonym key>
<out dir>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .. import metrics as M

K = 4
STATES = ["A", "B", "C", "F"]
SEED = 20261221
N_EQUAL = 5          # one-minute waking windows per participant in the equal-length analysis
N_DRAWS = 20
OFF = [(i, j) for i in range(K) for j in range(K) if i != j]

MICRO = [f"cov_{s}" for s in STATES] + [f"dur_{s}" for s in STATES]
TRANS = [f"T_{STATES[i]}{STATES[j]}" for i, j in OFF] + ["entropy_rate", "log_kappa"]
COUP = ["coupling_mi"]
CARD = ["hr", "ln_rmssd", "csi", "cpi"]


# --------------------------------------------------------------------------- data
def load_participant(path: Path) -> tuple[pd.DataFrame, dict]:
    z = np.load(path, allow_pickle=False)
    cols = ["rec", "preictal", "state", "win_start", "source", "dest", "dwell", "hr_l0", "rm_l0",
            "w1", "w2", "w3", "w4"]
    f = pd.DataFrame({c: z[c] for c in cols})
    f = f[f.preictal == 0].drop(columns="preictal")
    f["recording_id"] = np.array(z["recording_ids"])[f.rec.to_numpy()]
    return f, {"participant_id": path.stem, "group": str(z["group"])}


def native_levels(native_csv: Path, key_csv: Path) -> pd.DataFrame:
    """Raw CSI / CPI per interictal autonomic window, keyed by recording pseudonym and segment time."""
    from ..windows import normalise_path
    key = pd.read_csv(key_csv)
    rec = key[key.kind == "recording"]
    rmap = dict(zip(normalise_path(rec.source), rec.pseudonym))
    n = pd.read_csv(native_csv, usecols=["file_path", "condition", "event_time_s", "csi", "cpi"])
    n = n[n.condition.str.lower() == "ii"].copy()
    n["recording_id"] = normalise_path(n.file_path).map(rmap)
    return n.dropna(subset=["recording_id"])[["recording_id", "event_time_s", "csi", "cpi"]]


def window_table(f: pd.DataFrame, nat: pd.DataFrame) -> pd.DataFrame:
    """One row per one-minute interictal window with its vigilance state and mean CSI/CPI."""
    w = f.groupby(["recording_id", "win_start"]).agg(state=("state", "first")).reset_index()
    rows = []
    for rid, sub in nat[nat.recording_id.isin(w.recording_id.unique())].groupby("recording_id"):
        ws = w[w.recording_id == rid]
        starts = np.sort(ws.win_start.to_numpy())
        idx = np.searchsorted(starts, sub.event_time_s.to_numpy(), side="right") - 1
        ok = (idx >= 0) & (sub.event_time_s.to_numpy() < starts[np.clip(idx, 0, None)] + 60)
        tmp = pd.DataFrame({"recording_id": rid, "win_start": starts[idx[ok]],
                            "csi": sub.csi.to_numpy()[ok], "cpi": sub.cpi.to_numpy()[ok]})
        rows.append(tmp.groupby(["recording_id", "win_start"]).mean().reset_index())
    if rows:
        w = w.merge(pd.concat(rows), on=["recording_id", "win_start"], how="left")
    else:
        w["csi"] = w["cpi"] = np.nan
    return w


# --------------------------------------------------------------------------- features
def coupling_mi(t: pd.DataFrame) -> float:
    W = t[["w1", "w2", "w3", "w4"]].to_numpy(float)
    ok = np.isfinite(W).all(1)
    if ok.sum() < 30:
        return np.nan
    W, s, d = W[ok], t.source.to_numpy()[ok], t.dest.to_numpy()[ok]
    N = np.zeros((K, K, 4))
    for u in range(4):
        np.add.at(N[:, :, u], (s, d), W[:, u])
    total, mi = N.sum(), 0.0
    for i in range(K):
        Ni = N[i]
        n = Ni.sum()
        if n <= 0:
            continue
        p = Ni / n
        pd_, pu = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
        nz = p > 0
        mi += (n / total) * float(np.sum(p[nz] * np.log(p[nz] / (pd_ @ pu)[nz])))
    return mi


def features(t: pd.DataFrame, w: pd.DataFrame, ref: np.ndarray) -> dict:
    out = {}
    dw = t.dwell.to_numpy(float)
    ok = np.isfinite(dw) & (dw < 2.0)
    src = t.source.to_numpy()
    total = dw[ok].sum()
    for k, s in enumerate(STATES):
        m = ok & (src == k)
        out[f"cov_{s}"] = dw[m].sum() / total if total > 0 else np.nan
        out[f"dur_{s}"] = 1000 * dw[m].mean() if m.any() else np.nan
    C = M.transition_counts(src, t.dest.to_numpy(), K)
    P = M.row_probabilities(C)
    for i, j in OFF:
        out[f"T_{STATES[i]}{STATES[j]}"] = P[i, j]
    pi = C.sum(1) / C.sum()
    out["entropy_rate"] = float(-np.sum(pi[:, None] * P * np.log(np.where(P > 0, P, 1.0))))
    kap = []
    for _, g in t.groupby(["recording_id", "win_start"]):
        kv = M.fit_kappa(M.transition_counts(g.source.to_numpy(), g.dest.to_numpy(), K), ref)
        if np.isfinite(kv):
            kap.append(np.log(kv))
    out["log_kappa"] = float(np.median(kap)) if kap else np.nan
    out["coupling_mi"] = coupling_mi(t)
    per_win = t.groupby(["recording_id", "win_start"])[["hr_l0", "rm_l0"]].mean()
    out["hr"], out["ln_rmssd"] = per_win.hr_l0.mean(), per_win.rm_l0.mean()
    out["csi"], out["cpi"] = w.csi.mean(), w.cpi.mean()
    out["n_windows"] = len(w)
    out["p_sleep_windows"] = float((w.state == 2).mean())
    return out


def build(trans_dir: Path, native_csv: Path, key_csv: Path) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(SEED)
    nat = native_levels(native_csv, key_csv)
    parts = []
    for p in sorted(trans_dir.glob("*.npz")):
        f, meta = load_participant(p)
        if f.empty:
            continue
        parts.append((f, meta, window_table(f, nat)))
    # diagnosis-blind cohort reference (all participants incl. dual diagnosis, waking interictal)
    allw = pd.concat([f[f.state == 0][["source", "dest"]] for f, _, _ in parts])
    ref = M.row_probabilities(M.transition_counts(allw.source.to_numpy(), allw.dest.to_numpy(), K))
    tables = {"wake_all": [], "wake_equal": [], "any_state_all": []}
    for f, meta, w in parts:
        if meta["group"] not in ("FS", "ES"):
            continue
        base = {**meta, "y": int(meta["group"] == "FS")}
        ww = w[w.state == 0]
        if len(ww) >= 1:
            t = f.merge(ww[["recording_id", "win_start"]], on=["recording_id", "win_start"])
            tables["wake_all"].append({**base, **features(t, ww, ref)})
        if len(ww) >= N_EQUAL:
            draws = []
            for _ in range(N_DRAWS):
                pick = ww.iloc[rng.choice(len(ww), N_EQUAL, replace=False)]
                t = f.merge(pick[["recording_id", "win_start"]], on=["recording_id", "win_start"])
                draws.append(features(t, pick, ref))
            avg = pd.DataFrame(draws).mean().to_dict()
            avg["n_windows"] = len(ww)
            tables["wake_equal"].append({**base, **avg})
        tables["any_state_all"].append({**base, **features(f, w, ref)})
    return {k: pd.DataFrame(v) for k, v in tables.items()}


# --------------------------------------------------------------------------- models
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
        tr, te = folds != f, folds == f
        mu, sd = np.nanmean(X[tr], 0), np.nanstd(X[tr], 0, ddof=1)
        sd[~(sd > 0)] = 1
        X_tr = np.nan_to_num((X[tr] - mu) / sd)
        X_te = np.nan_to_num((X[te] - mu) / sd)
        pred[te] = LogisticRegression(C=1.0, max_iter=2000).fit(X_tr, y[tr]).decision_function(X_te)
    return pred


def evaluate(t: pd.DataFrame, cols: list[str], rng, n_perm=500) -> dict:
    from sklearn.metrics import roc_auc_score
    X, y = t[cols].to_numpy(float), t.y.to_numpy()
    loo_pred = _cv_pred(X, y, np.arange(len(y)))
    loo = roc_auc_score(y, loo_pred)
    boots = []
    for _ in range(2000):
        k = rng.integers(0, len(y), len(y))
        if y[k].min() != y[k].max():
            boots.append(roc_auc_score(y[k], loo_pred[k]))
    k5 = [roc_auc_score(y, _cv_pred(X, y, _folds(y, rng))) for _ in range(100)]
    obs = float(np.mean(k5))
    null = []
    for _ in range(n_perm):
        yp = rng.permutation(y)
        null.append(roc_auc_score(yp, _cv_pred(X, yp, _folds(yp, rng))))
    return {"n_fs": int(y.sum()), "n_es": int((1 - y).sum()), "auc_loso": loo,
            "loso_ci_lo": float(np.percentile(boots, 2.5)), "loso_ci_hi": float(np.percentile(boots, 97.5)),
            "auc_5fold_x100": obs, "auc_5fold_p5": float(np.percentile(k5, 5)),
            "auc_5fold_p95": float(np.percentile(k5, 95)),
            "perm_p": float((1 + np.sum(np.array(null) >= obs)) / (n_perm + 1))}


def univariate(t: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    from scipy.stats import mannwhitneyu
    rows = []
    for c in cols:
        a, b = t.loc[t.y == 1, c].dropna(), t.loc[t.y == 0, c].dropna()
        u, p = mannwhitneyu(a, b, alternative="two-sided")
        rows.append({"feature": c, "median_fs": a.median(), "median_es": b.median(),
                     "auc_fs_higher": u / (len(a) * len(b)), "mw_p": p})
    return pd.DataFrame(rows)


def run(trans_dir: Path, native_csv: Path, key_csv: Path, out_dir: Path) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = out_dir / "feature_tables.pkl"
    if cache.exists():
        tables = pd.read_pickle(cache)
    else:
        tables = build(trans_dir, native_csv, key_csv)
        pd.to_pickle(tables, cache)
    for name, t in tables.items():
        miss = t[MICRO + TRANS + COUP + CARD].isna().sum()
        print(f"  {name}: {len(t)} participants; missing {miss[miss > 0].to_dict()}", flush=True)
    blocks = {"microstate (coverage, duration)": MICRO, "transition (matrix, entropy, kappa)": TRANS,
              "brain-heart coupling I(u; s'|s)": COUP, "cardiac (HR, RMSSD, CSI, CPI)": CARD,
              "all four blocks": MICRO + TRANS + COUP + CARD}
    rows, rng = [], np.random.default_rng(SEED)
    for name, t in tables.items():
        t = t.dropna(subset=MICRO + TRANS + COUP + CARD).reset_index(drop=True)
        t.to_csv(out_dir / f"interictal_features_{name}.csv", index=False)
        univariate(t, MICRO + TRANS + COUP + CARD + ["n_windows", "p_sleep_windows"]).to_csv(
            out_dir / f"interictal_univariate_{name}.csv", index=False)
        t["log_n_windows"] = np.log(t.n_windows)
        models = dict(blocks)
        models["amount of interictal data (log minutes)"] = ["log_n_windows"]
        if name == "any_state_all":
            models = {f"{k} + sleep proportion": v + ["p_sleep_windows"] for k, v in blocks.items()}
            models["sleep proportion alone"] = ["p_sleep_windows"]
        for model, cols in models.items():
            r = evaluate(t, cols, rng)
            rows.append({"analysis": name, "model": model, "n_features": len(cols), **r})
            print(f"  {name:14s} {model:45s} LOSO {r['auc_loso']:.2f} 5f {r['auc_5fold_x100']:.2f} "
                  f"p {r['perm_p']:.3f} ({r['n_fs']}/{r['n_es']})", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "interictal_classifier_auc.csv", index=False)
    return table


if __name__ == "__main__":
    run(*(Path(a) for a in sys.argv[1:5]))
