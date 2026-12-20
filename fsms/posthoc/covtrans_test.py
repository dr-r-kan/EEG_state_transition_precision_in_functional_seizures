"""EXPLORATORY group tests of the covariate transition model (``covtrans``), frozen by ``covtrans_prespec.json``.

Not preregistered.  Reads the model specification written (and committed) by the label-free model choice, scores
every eligible seizure, and compares FS-only with ES-only participants (dual diagnosis excluded) in

* ``wake_biomarker``  waking EEG, the participants of the active-inference biomarker work (>= 2 waking final minutes)
* ``wake_strict``     the strict waking rerun set (registered eligibility on waking windows only, >= 1 waking minute)
* ``all``             every eligible participant, all vigilance states, EEG sleep probability as an extra covariate,
                      and within vigilance strata of the final three minutes

plus the robustness checks (reference-length stress test, equal 10-minute references, cardiac artefact).
"""
from __future__ import annotations

import json
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):      # one thread per worker process
    os.environ.setdefault(_var, "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from covtrans import model as CM
from covtrans import scores as CS
from covtrans import stats as ST

from . import common as C
from .covtrans_select import K, MIN_REF_MINUTES, PASS1_LAM, covariate_columns, prepare

STATE_NAMES = {0: "wake", 1: "uncertain", 2: "sleep"}
STRESS_LENGTHS = (5, 7, 10, 15)
SCORE_COLS = ["deviation_kl_excess", "deviation_kl", "deviation_norm", "coupling_gain", "coupling_gain_excess",
              "surprise_z"]
HEADER = "EXPLORATORY (not preregistered). Covariate transition model; FS-only vs ES-only participants."


# ------------------------------------------------------------------------------------------- per participant
def _setup(path: Path, opts: dict):
    frame, meta = prepare(path, opts["ref_mode"])
    cols = covariate_columns(opts["base"], opts["phase"], opts["lag"], opts["sleep"])
    valid = frame[cols].notna().all(axis=1) if cols else pd.Series(True, index=frame.index)
    if opts.get("exclude_r_s"):
        valid &= frame.dist_r >= opts["exclude_r_s"]
    frame = frame[valid].copy()
    frame["order"] = frame.rec.astype(np.int64) * 10000 + frame.minute.astype(np.int64)
    ref = frame[frame.ref]
    minutes = np.sort(ref.order.unique())
    if opts.get("ref_minutes"):
        if len(minutes) < opts["ref_minutes"]:
            return None
        minutes = minutes[: opts["ref_minutes"]]
        ref = ref[ref.order.isin(minutes)]
    if len(minutes) < MIN_REF_MINUTES:
        return None
    return frame, ref, cols, meta


def _data(rows, cols):
    X = rows[cols].to_numpy(float) if cols else np.zeros((len(rows), 0))
    return CM.TransitionData(rows.source.to_numpy(), rows.dest.to_numpy(), X, K)


def pass1(args) -> tuple[str, CM.Params] | None:
    path, opts = args
    got = _setup(Path(path), opts)
    if got is None:
        return None
    _, ref, cols, meta = got
    return meta["participant_id"], CM.fit_patient(_data(ref, cols), None, PASS1_LAM, PASS1_LAM)


def _scores(model, test, la, lb):
    dev = CS.deviation(model, test, la)
    cpl = CS.coupling_change(model, test, la, lb)
    return {"deviation_kl": dev["deviation_kl"], "deviation_norm": dev["deviation_norm"],
            "coupling_gain": cpl["coupling_gain"], "coupling_norm": cpl["coupling_norm"],
            "log_loss": float(-CM.log_prob(model, test).mean()), "_d_b": cpl.get("_d_b")}


MAX_NULL_MINUTES = 30


def _per_minute(model, rows, cols, la, lb) -> dict:
    """Scores of every minute of ``rows`` separately, averaged over the minutes."""
    out = []
    for _, g in rows.groupby("order"):
        s = _scores(model, _data(g, cols), la, lb)
        out.append(s)
    keys = ["deviation_kl", "deviation_norm", "coupling_gain", "coupling_norm", "log_loss"]
    res = {k: float(np.nanmean([o[k] for o in out])) for k in keys}
    d_b = [o["_d_b"] for o in out if o["_d_b"] is not None]
    res["_d_b"] = np.mean(d_b, axis=0) if d_b else None
    return res


def leave_one_minute_out(ref, cols, refit, la, lb, seed: int = 0) -> pd.DataFrame:
    """Every reference minute (at most ``MAX_NULL_MINUTES``, chosen at random) scored by a model refitted on the
    other reference minutes: the within-patient null distribution of a one-minute score."""
    minutes = np.sort(ref.order.unique())
    if len(minutes) > MAX_NULL_MINUTES:
        minutes = np.sort(np.random.default_rng(seed).choice(minutes, MAX_NULL_MINUTES, replace=False))
    rows = []
    for m in minutes:
        held = ref.order.to_numpy() == m
        model = refit(_data(ref[~held], cols))
        s = _scores(model, _data(ref[held], cols), la, lb)
        rows.append({k: v for k, v in s.items() if not k.startswith("_")})
    return pd.DataFrame(rows)


def _calibrated(s: dict, null: pd.DataFrame) -> dict:
    if len(null) < 3:
        return {"deviation_kl_excess": np.nan, "coupling_gain_excess": np.nan, "surprise_z": np.nan}
    return {"deviation_kl_excess": CS.calibrate(s["deviation_kl"], null.deviation_kl.to_numpy())[0],
            "coupling_gain_excess": CS.calibrate(s["coupling_gain"], null.coupling_gain.to_numpy())[0],
            "surprise_z": CS.calibrate(s["log_loss"], null.log_loss.to_numpy())[1]}


def score_participant(args) -> dict | None:
    path, opts, prior, events = args
    got = _setup(Path(path), opts)
    if got is None:
        return None
    frame, ref, cols, meta = got
    la, lb = opts["lam_a"], opts["lam_b"]
    refit = lambda d: CM.fit_patient(d, prior, la, lb)
    model = refit(_data(ref, cols))
    null = leave_one_minute_out(ref, cols, refit, la, lb)
    rows, slopes = [], []
    rec_index = {r: i for i, r in enumerate(meta["recording_ids"])}
    for rid in events:
        if rid not in rec_index:
            continue
        pre_all = frame[(frame.rec == rec_index[rid]) & (frame.preictal == 1) & (frame.minute <= 2)]
        test_rows = pre_all[pre_all.state == 0] if opts["ref_mode"] == "wake" else pre_all
        n_min = test_rows.minute.nunique()
        if n_min == 0:
            continue
        states = pre_all.groupby("minute").state.first()
        stratum = STATE_NAMES.get(int(states.mode().iloc[0]), "unknown") if len(states) else "unknown"
        s = _per_minute(model, test_rows, cols, la, lb)
        row = {"participant_id": meta["participant_id"], "recording_id": rid, "group": meta["group"],
               "n_final_minutes": int(n_min), "n_transitions": len(test_rows), "stratum": stratum,
               "p_sleep_final": float(pre_all.p_sleep.mean()),
               **{k: v for k, v in s.items() if not k.startswith("_")}, **_calibrated(s, null)}
        rows.append(row)
        if s["_d_b"] is not None:
            for i in range(K):
                for j in range(K):
                    if i != j:
                        for c, name in enumerate(cols):
                            slopes.append({"participant_id": meta["participant_id"], "recording_id": rid,
                                           "from": i, "to": j, "covariate": name, "delta_b": s["_d_b"][i, j, c]})
    base_slopes = [{"participant_id": meta["participant_id"], "group": meta["group"], "from": i, "to": j,
                    "covariate": name, "b": model.b[i, j, c]}
                   for i in range(K) for j in range(K) if i != j for c, name in enumerate(cols)]
    return {"seizures": rows, "delta_slopes": slopes, "slopes": base_slopes,
            "ref_minutes": int(ref.order.nunique()), "n_null_minutes": len(null)}


def run_scoring(paths: list[str], opts: dict, events: dict[str, list[str]], workers: int) -> dict:
    """Cohort prior (diagnosis-blind, every participant with a reference) then every participant's scores."""
    with ProcessPoolExecutor(workers) as pool:
        fits = [r for r in pool.map(pass1, [(p, opts) for p in paths], chunksize=2) if r]
        prior = CM.Params(np.mean([f.a for _, f in fits], 0), np.mean([f.b for _, f in fits], 0))
        args = [(p, opts, prior, events.get(Path(p).stem, [])) for p in paths]
        results = [r for r in pool.map(score_participant, args, chunksize=2) if r]
    return {"prior": prior, "n_prior_units": len(fits),
            "seizures": pd.DataFrame([s for r in results for s in r["seizures"]]),
            "slopes": pd.DataFrame([s for r in results for s in r["slopes"]]),
            "delta_slopes": pd.DataFrame([s for r in results for s in r["delta_slopes"]]),
            "ref_minutes": [r["ref_minutes"] for r in results]}


# ------------------------------------------------------------------------------------------- eligibility
def eligible(dataset_pkl: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Eligible FS-only / ES-only seizures of a state-restricted dataset (registered rules) and the registered
    matrix JS change of each (comparator)."""
    from ..stats.release import prepare_representation
    from .state_data import load_dataset
    rep = prepare_representation(load_dataset(dataset_pkl)["data"], "matrix")
    ev = rep.events[rep.events.group.isin(C.GROUPS)]
    js = ev[ev.outcome == "JS"][["recording_id", "participant_id", "group", "change_vs_interictal"]] \
        .rename(columns={"change_vs_interictal": "JS"}).drop_duplicates("recording_id")
    return js, rep.participants


def participant_table(seizures: pd.DataFrame, js: pd.DataFrame, min_final: int, keep: set | None = None) -> pd.DataFrame:
    s = seizures[seizures.n_final_minutes >= min_final].merge(js[["recording_id", "JS"]], on="recording_id")
    if keep is not None:
        s = s[s.participant_id.isin(keep)]
    pt = s.groupby(["participant_id", "group"])[SCORE_COLS + ["JS", "p_sleep_final"]].mean().reset_index()
    pt["n_seizures"] = s.groupby("participant_id").size().reindex(pt.participant_id).to_numpy()
    pt["y"] = (pt.group == "FS").astype(int)
    return pt


def group_tests(pt: pd.DataFrame, analysis: str, comparators: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, paired = [], []
    for score in SCORE_COLS:
        x = pt[score].to_numpy(float)
        res = {"analysis": analysis, "score": score, **ST.compare(pt.y.to_numpy(), x)}
        ok = np.isfinite(x)
        if ok.sum() > 10 and min(pt.y[ok].sum(), (1 - pt.y[ok]).sum()) >= 3:
            res.update(ST.cv_logistic(pt.y.to_numpy()[ok], x[ok]))
        rows.append(res)
        for comp in ("JS", "KL"):
            if comparators is not None and comp == "KL":
                merged = pt.merge(comparators[["participant_id", "KL"]], on="participant_id", how="inner")
            elif comp == "JS":
                merged = pt
            else:
                continue
            paired.append({"analysis": analysis, "score": score, "comparator": comp,
                           **ST.paired_auc_difference(merged.y.to_numpy(), merged[score].to_numpy(),
                                                      merged[comp].to_numpy())})
    for comp in ("JS",):
        rows.append({"analysis": analysis, "score": f"comparator: registered matrix {comp} change",
                     **ST.compare(pt.y.to_numpy(), pt[comp].to_numpy())})
    if comparators is not None:
        merged = pt.merge(comparators[["participant_id", "KL"]], on="participant_id")
        rows.append({"analysis": analysis, "score": "comparator: prediction-error marker KL",
                     **ST.compare(merged.y.to_numpy(), merged.KL.to_numpy())})
    return pd.DataFrame(rows), pd.DataFrame(paired)


def slope_tables(run: dict, keep: set, cols: list[str], names: list[str]) -> pd.DataFrame:
    from scipy.stats import mannwhitneyu, wilcoxon
    sl = run["slopes"][run["slopes"].participant_id.isin(keep) & run["slopes"].group.isin(C.GROUPS)]
    ds = run["delta_slopes"]
    ds = ds[ds.participant_id.isin(keep)].groupby(["participant_id", "from", "to", "covariate"]).delta_b.mean() \
        .reset_index().merge(sl[["participant_id", "group"]].drop_duplicates(), on="participant_id")
    out = []
    for (i, j, c), g in sl.groupby(["from", "to", "covariate"]):
        fs, es = g[g.group == "FS"].b, g[g.group == "ES"].b
        d = ds[(ds["from"] == i) & (ds["to"] == j) & (ds.covariate == c)]
        dfs, des = d[d.group == "FS"].delta_b, d[d.group == "ES"].delta_b
        out.append({"transition": f"{names[i]}->{names[j]}", "covariate": c, "mean_b_FS": fs.mean(),
                    "mean_b_ES": es.mean(), "p_b_FS_vs_ES": mannwhitneyu(fs, es).pvalue,
                    "mean_delta_b_FS": dfs.mean(), "p_delta_FS": wilcoxon(dfs).pvalue if len(dfs) > 5 else np.nan,
                    "mean_delta_b_ES": des.mean(), "p_delta_ES": wilcoxon(des).pvalue if len(des) > 5 else np.nan,
                    "n_FS": len(fs), "n_ES": len(es)})
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------- stress test
def stress_participant(args) -> list[dict]:
    """True deviation 0: reference = first L waking interictal minutes of the first half, test = first 3 minutes of
    the second half.  Old excess JSD (registered metric) vs the new scores."""
    from .. import metrics as M
    path, opts, prior, null_draws = args
    got = _setup(Path(path), {**opts, "ref_minutes": None})
    if got is None:
        return []
    _, ref, cols, meta = got
    minutes = np.sort(ref.order.unique())
    half = len(minutes) // 2
    first, second = minutes[:half], minutes[half:]
    test_minutes = second[:3]
    if len(test_minutes) < 3:
        return []
    la, lb = opts["lam_a"], opts["lam_b"]
    refit = lambda d: CM.fit_patient(d, prior, la, lb)
    test = ref[ref.order.isin(test_minutes)]
    out = []
    for L in STRESS_LENGTHS:
        if len(first) < L:
            continue
        r = ref[ref.order.isin(first[:L])]
        model = refit(_data(r, cols))
        s = _per_minute(model, test, cols, la, lb)
        null = leave_one_minute_out(r, cols, refit, la, lb)
        cal = _calibrated(s, null)
        counts_ref = _data(r, cols).counts()
        ordinary = M.row_probabilities(counts_ref)
        js_ex = []
        for m in test_minutes:
            w = test[test.order == m]
            c = M.transition_counts(w.source.to_numpy(), w.dest.to_numpy(), K)
            js = M.weighted_js(c, ordinary)
            nul = M.expected_js_under_reference(w.source.to_numpy(), np.ones((len(w), 1)), ordinary[None],
                                                f"{meta['participant_id']}|{L}|{m}", null_draws)
            js_ex.append(js - nul)
        out.append({"participant_id": meta["participant_id"], "group": meta["group"], "ref_minutes": L,
                    "old_excess_jsd": float(np.mean(js_ex)), "deviation_kl": s["deviation_kl"],
                    "deviation_kl_excess": cal["deviation_kl_excess"], "surprise_z": cal["surprise_z"],
                    "n_null_minutes": len(null)})
    return out
