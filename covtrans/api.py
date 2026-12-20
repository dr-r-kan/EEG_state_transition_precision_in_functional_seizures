"""Dataset-agnostic entry points (for another cohort, e.g. the Aybek FND data).  EXPLORATORY.

Typical use, per subject::

    runs = design.collapse_runs(labels, times=t_s, unlabelled=-1)        # or your own runs table
    tr = build_design(runs, n_states=4)                                    # one row per transition
    tr = add_cardiac_covariates(tr, rpeaks_s)                              # hr_l0, rm_l0, dhr_l0, drm_l0, phase...
    tr["ref"] = <boolean: rows of the reference segment (e.g. rest / control blocks)>
    tr["minute"] = (tr.time_s // 60).astype(int)                           # unit for calibration
    tr = zscore(tr, ["hr_l0", "rm_l0"], tr.ref)                            # adds z_hr_l0, z_rm_l0

then for the cohort::

    prior, models = fit_reference(designs, ["z_hr_l0", "z_rm_l0"], lam_a, lam_b)
    slopes = coupling_summary(models, ["z_hr_l0", "z_rm_l0"], state_names)
    scores = score_segment(models[s], prior, designs[s], designs[s].cond == "task", cols, lam_a, lam_b)

Column names: runs table ``state`` (int 0..K-1), ``onset_s``, ``duration_s``, ``valid``; transition table
``source``, ``dest``, ``time_s``, ``dwell_s`` plus covariate columns; ``ref`` (bool) and ``minute`` (int) for scoring.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import cardiac
from .design import transition_table, zscore_to_reference
from .model import Params, TransitionData, cohort_prior, fit_patient, log_prob
from .scores import calibrate, coupling_change, deviation

MIN_NULL = 3


def build_design(runs: pd.DataFrame, n_states: int, covariates: pd.DataFrame | None = None,
                 columns: list[str] | None = None, max_gap_s: float = 5.0) -> pd.DataFrame:
    """Transitions of a runs table, with optional covariates interpolated at each transition time from a table with
    a time column ``t`` (s) and the given ``columns``."""
    tr = transition_table(runs)
    if not tr[["source", "dest"]].isin(range(n_states)).all().all():
        raise ValueError("states must be 0..n_states-1")
    if covariates is not None:
        for c in columns or [c for c in covariates.columns if c != "t"]:
            tr[c] = cardiac.sample(tr.time_s.to_numpy(), covariates.t.to_numpy(), covariates[c].to_numpy(float),
                                   max_gap_s)
    return tr


def add_cardiac_covariates(tr: pd.DataFrame, rpeaks_s: np.ndarray, recovered: np.ndarray | None = None,
                           lags: tuple[int, ...] = (0,), window_s: float = 15.0) -> pd.DataFrame:
    """Heart rate, ln RMSSD (15-s trailing window, ectopic-cleaned), their 15-s rates of change at each lag, cardiac
    phase (sin/cos) and distance to the nearest R peak.  R-peak times must share the transitions' time axis."""
    tr = tr.copy()
    series = cardiac.beat_series(rpeaks_s, recovered, window_s)
    t = tr.time_s.to_numpy(float)
    for lag in lags:
        tr[f"hr_l{lag}"] = cardiac.sample(t - lag, series.t, series.hr)
        tr[f"rm_l{lag}"] = cardiac.sample(t - lag, series.t, series.ln_rmssd)
        tr[f"dhr_l{lag}"] = cardiac.rate(t - lag, series.t, series.hr, window_s)
        tr[f"drm_l{lag}"] = cardiac.rate(t - lag, series.t, series.ln_rmssd, window_s)
    ph = cardiac.phase(t, rpeaks_s)
    tr["phase_sin"], tr["phase_cos"], tr["dist_r"] = ph.phase_sin.values, ph.phase_cos.values, ph.dist_to_r_s.values
    return tr


def zscore(tr: pd.DataFrame, columns: list[str], reference_mask) -> pd.DataFrame:
    """Adds ``z_<column>``: z-scored to the reference rows."""
    tr = tr.copy()
    for c in columns:
        tr[f"z_{c}"] = zscore_to_reference(tr[c].to_numpy(float), np.asarray(reference_mask, bool))
    return tr


def to_data(rows: pd.DataFrame, columns: list[str], n_states: int) -> TransitionData:
    X = rows[columns].to_numpy(float) if columns else np.zeros((len(rows), 0))
    return TransitionData(rows.source.to_numpy(), rows.dest.to_numpy(), X, n_states)


def _complete(tr: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return tr[tr[columns].notna().all(axis=1)] if columns else tr


def fit_reference(designs: dict[str, pd.DataFrame], columns: list[str], lam_a: float, lam_b: float,
                  n_states: int = 4, prior_lam: float = 1.0) -> tuple[Params, dict[str, Params]]:
    """Diagnosis-blind cohort prior (mean of weak per-subject fits on the ``ref`` rows) and every subject's pooled
    reference model."""
    data = {s: to_data(_complete(d[d.ref], columns), columns, n_states) for s, d in designs.items()}
    data = {s: d for s, d in data.items() if d.n > 0}
    prior = cohort_prior(list(data.values()), prior_lam)
    return prior, {s: fit_patient(d, prior, lam_a, lam_b) for s, d in data.items()}


def coupling_summary(models: dict[str, Params], columns: list[str], state_names: list[str]) -> pd.DataFrame:
    """Long table of every subject's slopes b: subject, transition (i->j), covariate, b."""
    rows = []
    for s, m in models.items():
        for i in range(m.n_states):
            for j in range(m.n_states):
                if i != j:
                    for c, name in enumerate(columns):
                        rows.append({"subject": s, "transition": f"{state_names[i]}->{state_names[j]}",
                                     "covariate": name, "b": float(m.b[i, j, c])})
    return pd.DataFrame(rows)


def _segment_scores(model, d, lam_a, lam_b):
    dev = deviation(model, d, lam_a)
    out = {"deviation_kl": dev["deviation_kl"], "deviation_norm": dev["deviation_norm"],
           "log_loss": float(-log_prob(model, d).mean())}
    if model.p:
        out["coupling_gain"] = coupling_change(model, d, lam_a, lam_b)["coupling_gain"]
    return out


def score_segment(model: Params, prior: Params, tr: pd.DataFrame, test_mask, columns: list[str], lam_a: float,
                  lam_b: float, n_states: int = 4, max_null: int = 30, seed: int = 0) -> dict:
    """Scores of the test rows against the subject's reference model, per ``minute`` and averaged, calibrated by
    leave-one-minute-out reference minutes (refitted towards ``prior``): deviation_kl(_excess), deviation_norm,
    coupling_gain(_excess) if the model has covariates, surprise_z."""
    tr = tr.assign(_test=np.asarray(test_mask, bool))           # test_mask: one value per row of ``tr``
    tr = _complete(tr, columns)
    test = tr[tr._test]
    ref = tr[tr.ref]
    per = [_segment_scores(model, to_data(g, columns, n_states), lam_a, lam_b) for _, g in test.groupby("minute")]
    if not per:
        return {"n_test_minutes": 0}
    res = {k: float(np.nanmean([p[k] for p in per])) for k in per[0]}
    minutes = np.sort(ref.minute.unique())
    if len(minutes) > max_null:
        minutes = np.sort(np.random.default_rng(seed).choice(minutes, max_null, replace=False))
    null = []
    for m in minutes:
        held = ref.minute.to_numpy() == m
        refit = fit_patient(to_data(ref[~held], columns, n_states), prior, lam_a, lam_b)
        null.append(_segment_scores(refit, to_data(ref[held], columns, n_states), lam_a, lam_b))
    null = pd.DataFrame(null)
    res["n_test_minutes"], res["n_null_minutes"] = len(per), len(null)
    if len(null) >= MIN_NULL:
        res["deviation_kl_excess"] = calibrate(res["deviation_kl"], null.deviation_kl.to_numpy())[0]
        res["surprise_z"] = calibrate(res["log_loss"], null.log_loss.to_numpy())[1]
        if "coupling_gain" in res:
            res["coupling_gain_excess"] = calibrate(res["coupling_gain"], null.coupling_gain.to_numpy())[0]
    return res
