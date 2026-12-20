"""EXPLORATORY, label-free model choice for the covariate transition model (``covtrans``).  Not preregistered.

No diagnosis, seizure or preictal data are used here.  On each participant's *waking interictal* transitions only,
blocked cross-validation (3-minute blocks of consecutive minutes, assigned in turn to 5 folds) scores the held-out
log-likelihood per transition of

  M0  plain transition matrix (intercepts only, partially pooled)
  M1  the registered soft-quadrant tensor (CPI/CSI gradient quadrants), as a predictive mixture (reference)
  M2  heart-rate level
  M3  heart-rate level + vagal level (ln RMSSD)
  M4  M3 + both rates of change

each with and without cardiac phase (sin/cos) as a nuisance, covariates taken 0, 5 or 15 s before the transition,
on a grid of prior precisions.  The cohort prior of every fold is the diagnosis-blind mean of all participants'
weakly penalised training-fold fits.  Every candidate is scored on the same rows (complete cases for all covariates
at all lags and the tensor weights).

Choice rule (fixed before running): for every covariate set take its best prior precisions; among the lag-0 sets
take the best, then the simplest set (fewest covariates, no phase) whose mean is within one standard error (paired,
across participants) of the best; for that set compare lags 0, 5, 15 s and keep lag 0 unless another lag is better
by more than one standard error.
"""
from __future__ import annotations

import json
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):      # one thread per worker process
    os.environ.setdefault(_var, "1")
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from covtrans import model as CM
from covtrans import tensor as CT

from .covtrans_data import LAGS, load

K = 4
N_FOLDS = 5
BLOCK_MIN = 3
MIN_REF_MINUTES = 5
MAX_CV_MINUTES = 30            # at most the first 30 waking interictal minutes of a participant enter the CV (speed;
                               # two participants have > 300 minutes)
LAM_A = (1.0, 10.0, 100.0)
LAM_B = (10.0, 100.0, 1000.0, 10000.0)
TENSOR_S = (1.0, 10.0, 100.0)
PASS1_LAM = 1.0
BASE_SETS = {"M0": [], "M2": ["hr"], "M3": ["hr", "rm"], "M4": ["hr", "rm", "dhr", "drm"]}
LEVELS = ("hr", "rm", "dhr", "drm")
SEED = 20261220


def covariate_columns(base: list[str], phase: bool, lag: int, sleep: bool = False) -> list[str]:
    cols = [f"z_{c}_l{lag}" for c in base]
    if phase:
        cols += ["phase_sin", "phase_cos"]
    if sleep:
        cols += ["p_sleep"]
    return cols


def candidate_sets() -> list[dict]:
    out = []
    for name, base in BASE_SETS.items():
        for phase in (False, True):
            for lag in (LAGS if base else (0,)):
                out.append({"set": name, "base": base, "phase": phase, "lag": lag,
                            "label": f"{name}{'+phase' if phase else ''}{f' lag{lag}s' if base else ''}",
                            "columns": covariate_columns(base, phase, lag)})
    return out


def prepare(path: Path, mode: str = "wake") -> tuple[pd.DataFrame, dict]:
    """Participant table with z-scored covariates.  Reference for z-scoring: waking interictal rows (``wake``) or all
    interictal rows (``all``)."""
    frame, meta = load(path)
    ref = frame.preictal.eq(0) & (frame.state.eq(0) if mode == "wake" else True)
    for c in LEVELS:
        for lag in LAGS:
            x = frame[f"{c}_l{lag}"].to_numpy(float)
            r = x[ref.to_numpy() & np.isfinite(x)]
            if len(r) >= 30 and r.std(ddof=1) > 0:
                frame[f"z_{c}_l{lag}"] = (x - r.mean()) / r.std(ddof=1)
            else:
                frame[f"z_{c}_l{lag}"] = np.nan
    frame["ref"] = ref
    return frame, meta


def all_columns() -> list[str]:
    return sorted({c for s in candidate_sets() for c in s["columns"]})


def _cv_rows(path: Path):
    frame, meta = prepare(path, "wake")
    ref = frame[frame.ref]
    complete = ref[all_columns() + ["w1", "w2", "w3", "w4"]].notna().all(axis=1)
    ref = ref[complete]
    order = ref.rec.astype(np.int64) * 10000 + ref.minute.astype(np.int64)
    minutes = np.sort(order.unique())
    if len(minutes) < MIN_REF_MINUTES:
        return None
    ref = ref[order.isin(minutes[:MAX_CV_MINUTES])]
    blocks = ref.rec.astype(np.int64) * 10000 + ref.minute.astype(np.int64) // BLOCK_MIN
    order = {b: i for i, b in enumerate(np.unique(blocks))}
    fold = np.array([order[b] % N_FOLDS for b in blocks])
    return ref.reset_index(drop=True), fold, meta


def _data(rows: pd.DataFrame, columns: list[str]) -> CM.TransitionData:
    X = rows[columns].to_numpy(float) if columns else np.zeros((len(rows), 0))
    return CM.TransitionData(rows.source.to_numpy(), rows.dest.to_numpy(), X, K)


def _pass1(path: str) -> dict:
    """Weakly penalised fits of every covariate set on every training fold (for the cohort priors)."""
    got = _cv_rows(Path(path))
    if got is None:
        return {}
    rows, fold, _ = got
    out = {}
    for cand in candidate_sets():
        for f in range(N_FOLDS):
            train = rows[fold != f]
            out[(cand["label"], f)] = CM.fit_patient(_data(train, cand["columns"]), None, PASS1_LAM, PASS1_LAM)
    return out


def _score(args) -> list[dict]:
    path, priors = args
    got = _cv_rows(Path(path))
    if got is None:
        return []
    rows, fold, meta = got
    results = []
    for cand in candidate_sets():
        for f in range(N_FOLDS):
            train, test = rows[fold != f], rows[fold == f]
            if len(test) == 0:
                continue
            d_train, d_test = _data(train, cand["columns"]), _data(test, cand["columns"])
            prior = priors[(cand["label"], f)]
            for la in LAM_A:
                for lb in (LAM_B if cand["columns"] else (np.nan,)):
                    fit = CM.fit_patient(d_train, prior, la, 1.0 if np.isnan(lb) else lb)
                    results.append({"participant_id": meta["participant_id"], "fold": f, "model": cand["label"],
                                    "set": cand["set"], "phase": cand["phase"], "lag": cand["lag"],
                                    "n_cov": len(cand["columns"]), "lam_a": la, "lam_b": lb,
                                    "ll_sum": float(CM.log_prob(fit, d_test).sum()), "n": d_test.n})
        # references: registered tensor and Jeffreys matrix (no pooling), same rows
    for f in range(N_FOLDS):
        train, test = rows[fold != f], rows[fold == f]
        if len(test) == 0:
            continue
        w_train, w_test = _data(train, ["w1", "w2", "w3", "w4"]), _data(test, ["w1", "w2", "w3", "w4"])
        for s in TENSOR_S:
            P = CT.fit(w_train, s)
            results.append({"participant_id": meta["participant_id"], "fold": f, "model": "M1 tensor (registered)",
                            "set": "M1", "phase": False, "lag": 0, "n_cov": 4, "lam_a": np.nan, "lam_b": s,
                            "ll_sum": float(CT.log_prob(P, w_test).sum()), "n": w_test.n})
        results.append({"participant_id": meta["participant_id"], "fold": f, "model": "matrix (registered, unpooled)",
                        "set": "Mreg", "phase": False, "lag": 0, "n_cov": 0, "lam_a": np.nan, "lam_b": np.nan,
                        "ll_sum": float(CT.matrix_log_prob(w_train.counts(), w_test).sum()), "n": w_test.n})
    return results


def cv_settings(transitions_dir: Path) -> dict:
    summary = transitions_dir.parent / "transitions_summary.json"
    return {"lam_a": LAM_A, "lam_b": LAM_B, "tensor_s": TENSOR_S, "sets": BASE_SETS, "lags": LAGS,
            "folds": N_FOLDS, "block_min": BLOCK_MIN, "pass1": PASS1_LAM, "min_ref": MIN_REF_MINUTES,
            "max_cv_minutes": MAX_CV_MINUTES,
            "data": json.loads(summary.read_text()) if summary.is_file() else None}


def run_cv(transitions_dir: Path, out_dir: Path, workers: int | None = None, log=print) -> pd.DataFrame:
    """Cross-validated held-out log-likelihoods (cached: reused if the CV settings and data summary are unchanged)."""
    cache, stamp = out_dir / "model_choice_folds.csv.gz", out_dir / "model_choice_folds.settings.json"
    settings = json.loads(json.dumps(cv_settings(transitions_dir)))
    if cache.is_file() and stamp.is_file() and json.loads(stamp.read_text()) == settings:
        log("  covtrans select: reusing cached cross-validation table", flush=True)
        return pd.read_csv(cache)
    paths = sorted(str(p) for p in transitions_dir.glob("*.npz"))
    workers = workers or max(1, min(8, (os.cpu_count() or 2) - 1))
    with ProcessPoolExecutor(workers) as pool:
        pass1 = [r for r in pool.map(_pass1, paths, chunksize=2) if r]
        log(f"  covtrans select: pass 1 done ({len(pass1)} participants)", flush=True)
        priors = {}
        for key in pass1[0]:
            fits = [r[key] for r in pass1]
            priors[key] = CM.Params(np.mean([p.a for p in fits], 0), np.mean([p.b for p in fits], 0))
        rows = [x for r in pool.map(_score, [(p, priors) for p in paths], chunksize=2) for x in r]
    table = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(cache, index=False, compression="gzip")
    stamp.write_text(json.dumps(settings, indent=2))
    return table


def summarise(table: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Per configuration: mean held-out LL per transition across participants; choice by the fixed rule."""
    t = table.copy()
    if t.ll_sum.isna().any():
        raise ValueError(f"{int(t.ll_sum.isna().sum())} cross-validation scores are not finite")
    t["lam_b"] = t.lam_b.fillna(-1)
    t["lam_a"] = t.lam_a.fillna(-1)
    keys = ["model", "set", "phase", "lag", "n_cov", "lam_a", "lam_b"]
    per = t.groupby(keys + ["participant_id"])[["ll_sum", "n"]].sum()
    per["ll"] = per.ll_sum / per.n
    per = per.reset_index()
    wide = per.pivot_table(index="participant_id", columns=keys, values="ll")
    wide = wide.dropna(axis=0)                                      # participants scored under every configuration
    mean = wide.mean()
    best_cfg = mean.idxmax()

    def se_vs(cfg, ref):
        d = wide[cfg] - wide[ref]
        return float(d.std(ddof=1) / np.sqrt(len(d)))

    summary = pd.DataFrame({"mean_ll_per_transition": mean,
                            "se_diff_vs_best": [se_vs(c, best_cfg) for c in mean.index]}).reset_index()
    summary["diff_vs_best"] = summary.mean_ll_per_transition - mean[best_cfg]
    m0 = summary[(summary.set == "M0") & (~summary.phase)].mean_ll_per_transition.max()
    summary["gain_vs_M0_per_1000"] = 1000 * (summary.mean_ll_per_transition - m0)
    summary = summary.replace({"lam_a": {-1: np.nan}, "lam_b": {-1: np.nan}})
    # best prior precisions of every covariate set
    best_of = summary.sort_values("mean_ll_per_transition", ascending=False).drop_duplicates("model")
    lag0 = best_of[(best_of.lag == 0) & best_of.set.isin(BASE_SETS)]
    top = lag0.iloc[0]
    top_key = tuple(top[k] if not (isinstance(top[k], float) and np.isnan(top[k])) else -1 for k in keys)

    def key_of(r):
        return tuple(r[k] if not (isinstance(r[k], float) and np.isnan(r[k])) else -1 for k in keys)

    def within(r, ref_key):
        d = wide[key_of(r)] - wide[ref_key]
        return d.mean() >= -d.std(ddof=1) / np.sqrt(len(d))

    simple = lag0.assign(order=lag0.n_cov * 10 + lag0.phase.astype(int)).sort_values(["order"])
    chosen = next(r for _, r in simple.iterrows() if within(r, top_key))
    if chosen.set != "M0":
        lags = best_of[(best_of.set == chosen.set) & (best_of.phase == chosen.phase)]
        base_key = key_of(chosen)
        for _, r in lags[lags.lag != 0].iterrows():
            d = wide[key_of(r)] - wide[base_key]
            if d.mean() > d.std(ddof=1) / np.sqrt(len(d)) and r.mean_ll_per_transition > chosen.mean_ll_per_transition:
                chosen = r
    choice = {"model": chosen.model, "set": chosen.set, "base_covariates": BASE_SETS[chosen.set],
              "phase": bool(chosen.phase), "lag_s": int(chosen.lag),
              "lam_a": float(chosen.lam_a), "lam_b": None if pd.isna(chosen.lam_b) else float(chosen.lam_b),
              "mean_ll_per_transition": float(chosen.mean_ll_per_transition),
              "best_overall": {"model": top.model, "lam_a": float(top.lam_a),
                               "lam_b": None if pd.isna(top.lam_b) else float(top.lam_b),
                               "mean_ll_per_transition": float(top.mean_ll_per_transition)},
              "n_participants": int(len(wide))}
    cov_models = best_of[best_of.set.isin(["M2", "M3", "M4"])]
    choice["lam_b_added_covariates"] = float(cov_models.iloc[0].lam_b)
    m3 = best_of[(best_of.set == "M3") & (~best_of.phase) & (best_of.lag == 0)].iloc[0]
    choice["descriptive_coupling_model"] = {"model": m3.model, "base_covariates": BASE_SETS["M3"], "phase": False,
                                            "lag_s": 0, "lam_a": float(m3.lam_a), "lam_b": float(m3.lam_b),
                                            "mean_ll_per_transition": float(m3.mean_ll_per_transition)}
    return summary.sort_values("mean_ll_per_transition", ascending=False), choice


SCORES = {
    "deviation_kl_excess": "PRIMARY. Mean KL between the preictal-shifted and the interictal model over the observed "
                           "preictal transitions (per minute, averaged), minus its mean over held-out interictal minutes",
    "deviation_kl": "the same, uncalibrated",
    "deviation_norm": "||d||, size of the preictal intercept shifts",
    "coupling_gain": "log-likelihood gain per transition from also letting the slopes change preictally",
    "coupling_gain_excess": "the same minus its mean over held-out interictal minutes",
    "surprise_z": "standardised surprise: preictal log loss minus held-out interictal minute log loss, / their SD",
}


def write_prespec(choice: dict, summary_csv: Path, path: Path) -> dict:
    spec = {
        "status": "EXPLORATORY - not preregistered; written before any group comparison of these scores",
        "written_unix_time": int(datetime.now(timezone.utc).timestamp()),
        "model_choice_table": summary_csv.name,
        "model": choice,
        "covariates": {"hr": "heart rate, 15-s trailing window of ectopic-cleaned beats, z-scored to the patient's "
                             "waking interictal transitions",
                       "rm": "ln RMSSD (vagal index), same window and z-scoring",
                       "dhr/drm": "change per second over the preceding 15 s, z-scored",
                       "phase": "sin/cos of the cardiac phase (nuisance)",
                       "p_sleep": "added for the all-patient analysis only (EEG sleep probability of the minute)"},
        "cohort_prior": "diagnosis-blind mean of every analysed participant's weakly penalised (lam 1) interictal "
                        "fit; patient models are penalised towards it with the chosen lam_a, lam_b",
        "test_segment": "final 3 preictal minutes (end_min 0-2); waking analyses use waking minutes only and need >= 2 "
                        "(biomarker set) or >= 1 (strict waking set) of them; seizure scores are averaged per patient",
        "calibration": "each of the final preictal minutes is scored separately and the scores averaged; the "
                       "within-patient null is every reference minute (at most 30) scored by a model refitted without "
                       "it (leave-one-minute-out); excess = preictal mean minus null mean, surprise_z = (preictal mean "
                       "log loss minus null mean) / null SD.  Chosen instead of 3-minute held-out blocks because the "
                       "median waking interictal reference is only about 6 minutes, which leaves 0-2 such blocks",
        "scores": SCORES,
        "added_covariates": "covariates that the chosen model does not contain but an analysis adds (sleep "
                            "probability in the all-patient analysis; cardiac phase in the artefact check) get the "
                            "slope precision lam_b_added_covariates (best lam_b of the covariate models in the CV)",
        "descriptive_coupling": "brain-heart coupling slopes (FS vs ES) and their preictal change are described with "
                                "descriptive_coupling_model (HR + vagal level, lag 0) whatever model is chosen; "
                                "coupling_gain scores from it are secondary",
        "primary_score": "deviation_kl_excess (higher = more deviant; FS expected higher from the matrix result)",
        "group_tests": ["waking biomarker set (as active-inference biomarker, about 60 FS / 18 ES)",
                        "strict waking rerun set (60 FS / 20 ES)",
                        "all patients (about 76 FS / 53 ES) with sleep probability as a covariate, and within "
                        "vigilance strata of the final minutes (wake / uncertain / sleep, majority of the 3 minutes)"],
        "statistics": "FS vs ES: Hedges g, Mann-Whitney p, rank AUC with stratified patient bootstrap 95% CI (2000), "
                      "LOSO and 100 x stratified 5-fold L2 logistic (scaling inside folds); paired bootstrap AUC "
                      "difference vs the registered matrix JS change and the prediction-error marker (KL); FS-only "
                      "vs ES-only participants, dual diagnosis excluded",
        "robustness": ["reference-length stress test on waking interictal halves (5, 7, 10, 15 min)",
                       "equal 10-minute references for everyone",
                       "cardiac artefact: phase nuisance added and transitions within 100 ms of an R peak removed; "
                       "slopes involving map A"],
    }
    path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    return spec
