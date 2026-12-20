"""Study layer of the exploratory hidden (semi-)Markov model.  NOT part of the registered analysis.

``bins``    every interictal, preictal and (after ``postictal-backfit``) postictal recording in 15-s bins: microstate
            transition counts, the participant's interictal reference grammar (an interictal bin is left out of its
            own reference), the log switching rate relative to the participant's interictal rate, CSI and CPI.
``select``  participant-wise 5-fold cross-validated held-out log likelihood.  Number of regimes (2-7): the elbow
            of the curve (the rule the registered pipeline uses for the number of microstates).  Dwell model
            (1-3 phases): the smallest within one standard error of the best.
``fit``     final model on all recordings (best of several starts) and the regime posterior of every bin; a
            grammar-only model (no switching-rate feature) is fitted as a check.
``link``    regimes against clinical state (interictal, preictal, postictal), diagnosis, seizure type, semiology
            and the cardiac indices; tables, figures and a report.

CSI and CPI are never part of the model: they are external correlates.  Working files (keyed by source identifiers)
are written to ``<root>/work``; ``<root>/results`` holds only pseudonymised or aggregated outputs and is audited.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .. import labels as L
from .. import pipeline, release
from .. import windows as W
from ..config import Config
from ..stats import inference as I
from . import hmm

BIN_S = 15.0
REGIME_CANDIDATES = (2, 3, 4, 5, 6, 7)
PHASE_CANDIDATES = (1, 2, 3)
N_FOLDS = 5
SEED = 20261118
CV_STARTS, CV_ITER = 3, 100
FINAL_STARTS, FINAL_ITER = 12, 300
PERIODS = ("interictal", "preictal", "postictal")
PERIOD_OF = {"ii": "interictal", "preict": "preictal", "postict": "postictal"}
HEADER = "Exploratory analysis. Not preregistered; p-values are unadjusted unless a Holm column is given, and none is used for inference."


class StudyError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------- bins
def bin_record(cache: dict, to_canonical: np.ndarray, condition: str, native: pd.DataFrame, max_gap_s: float,
               bin_s: float = BIN_S) -> dict | None:
    """Transition counts and cardiac indices of one recording in consecutive bins.

    Preictal recordings end at seizure onset, so their bins are aligned to the end and ``rel_time_s`` (bin centre) is
    negative; other recordings are aligned to the start (for a postictal recording, the end of the seizure).
    """
    n_states = len(to_canonical)
    W.validate_cache(cache, n_states)
    times = (cache["sample"] - 1) / cache["sfreq"]
    duration = cache["n_samples"] / cache["sfreq"]
    n_bins = int(np.floor(duration / bin_s + 1e-9))
    if n_bins < 1:
        return None
    offset = duration - n_bins * bin_s if condition == "preict" else 0.0
    index = np.floor((times - offset) / bin_s).astype(int)
    keep = (index >= 0) & (index < n_bins)
    counts = np.zeros((n_bins, n_states, n_states))
    np.add.at(counts, (index[keep], to_canonical[cache["from"][keep] - 1], to_canonical[cache["to"][keep] - 1]), 1)
    centres = offset + bin_s * (np.arange(n_bins) + 0.5)
    csi, cpi, _, _ = W.interpolate_autonomic(native, centres, max_gap_s)
    return {"counts": counts, "csi_z": csi, "cpi_z": cpi, "duration_s": duration,
            "rel_time_s": centres - duration if condition == "preict" else centres}


def log_reference(reference: np.ndarray, own: np.ndarray | None = None) -> np.ndarray:
    """Log destination probabilities of a reference grammar (Jeffreys term 0.5), optionally leaving ``own`` out.

    ``reference`` is (K, K); ``own`` is (n, K, K) and gives one result per bin.  The diagonal is returned as 0.
    """
    k = reference.shape[-1]
    diagonal = np.eye(k, dtype=bool)
    counts = np.clip(reference - (0.0 if own is None else own), 0, None)
    alpha = np.where(diagonal, 0.0, counts + 0.5)
    probability = alpha / alpha.sum(axis=-1, keepdims=True)
    return np.where(diagonal, 0.0, np.log(np.where(diagonal, 1.0, probability)))


def _all_records(config: Config, root: Path) -> tuple[pd.DataFrame, np.ndarray, list[str], dict]:
    hierarchy = pipeline.hierarchy_dir(config)
    backfits = hierarchy / "timestamped_backfits"
    names, to_canonical = W.canonical_states(json.loads((backfits / "recovery_audit.json").read_text("utf-8"))["fit_labels"])
    sources = [(backfits / "transition_index.csv", config.manifest_mat)]
    post = root / "postictal"
    if (post / "backfit" / "transition_index.csv").is_file():
        audit = json.loads((post / "backfit" / "backfit_audit.json").read_text("utf-8"))
        if W.canonical_states(audit["fit_labels"])[0] != names:
            raise StudyError("The postictal backfit used different state labels")
        sources.append((post / "backfit" / "transition_index.csv", post / "backfit_manifest.csv"))
    frames, manifests = [], []
    for index_csv, manifest_csv in sources:
        manifest = pd.read_csv(manifest_csv)
        manifest["file_key"] = W.normalise_path(manifest.file_path)
        frames.append(W.load_index(index_csv, manifest_csv).merge(manifest[["file_key", *L.KEY]], on="file_key",
                                                                 validate="one_to_one"))
        manifests.append(manifest)
    records = pd.concat(frames, ignore_index=True)
    manifest_all = pd.concat(manifests, ignore_index=True)
    semiology = release.semiology_by_recording(manifest_all, pd.read_csv(config.labels_csv, dtype=str))
    records["period"] = records.condition.map(PERIOD_OF)
    if records.period.isna().any():
        raise StudyError(f"Unexpected conditions: {sorted(records.condition[records.period.isna()].unique())}")
    ictal = records.period != "interictal"
    records["semiology"] = np.where(ictal, records.file_key.map(semiology).fillna(""), "")
    records["event_key"] = np.where(ictal, records[["participant", *L.KEY]].astype(str).agg("|".join, axis=1), "")
    records.loc[~ictal, "event_type"] = ""
    native = W.load_native_by_recording(config.autonomic_native, set(records.file_key))
    if (post / "autonomic_postictal.csv.gz").is_file():
        extra = pd.read_csv(post / "autonomic_postictal.csv.gz", usecols=["file_path", "event_time_s", "csi_z", "cpi_z"])
        extra["file_key"] = W.normalise_path(extra.file_path)
        native.update({key: value for key, value in extra.groupby("file_key", sort=False)})
    return records, to_canonical, names, {"native": native, "manifest": manifest_all}


def bins(config: Config, root: Path, workers: int = 1, log=print) -> dict:
    records, to_canonical, names, extra = _all_records(config, root)
    analysis = config.analysis()
    k = len(names)
    kept_records, tables, counts_all, ref_all, feature_all = [], [], [], [], []
    excluded = {"no_interictal_reference": 0, "no_complete_bin": 0}
    for participant, part in records.groupby("participant", sort=True):
        binned = []
        for row in part.itertuples(index=False):
            result = bin_record(W.load_transition_cache(Path(row.cache_file)), to_canonical, row.condition,
                                extra["native"].get(row.file_key, pd.DataFrame()), analysis["max_autonomic_gap_s"])
            if result is None:
                excluded["no_complete_bin"] += 1
                continue
            binned.append((row, result))
        interictal = [r for row, r in binned if row.period == "interictal"]
        reference = sum((r["counts"].sum(axis=0) for r in interictal), np.zeros((k, k)))
        if reference.sum() < analysis["min_reference_transitions"]:
            excluded["no_interictal_reference"] += 1
            continue
        rate = reference.sum() / (BIN_S * sum(len(r["counts"]) for r in interictal))
        for row, result in binned:
            n = result["counts"].sum(axis=(1, 2))
            own = result["counts"] if row.period == "interictal" else None
            ref = log_reference(reference, own) if own is not None else np.broadcast_to(log_reference(reference),
                                                                                       result["counts"].shape)
            tempo = np.where(n > 0, np.log((n + 0.5) / BIN_S) - np.log(rate), np.nan)
            sequence = len(kept_records)
            kept_records.append({"seq": sequence, "participant": participant, "group": row.group, "period": row.period,
                                 "event_type": row.event_type, "semiology": row.semiology, "event_key": row.event_key,
                                 "file_key": row.file_key, "duration_s": result["duration_s"], "n_bins": len(n)})
            tables.append(pd.DataFrame({"seq": sequence, "bin": np.arange(len(n)), "rel_time_s": result["rel_time_s"],
                                        "n_transitions": n.astype(int), "tempo": tempo,
                                        "csi_z": result["csi_z"], "cpi_z": result["cpi_z"]}))
            counts_all.append(result["counts"])
            ref_all.append(np.array(ref))
            feature_all.append(tempo[:, None])
    if not kept_records:
        raise StudyError("No recording could be binned")
    work = root / "work"
    work.mkdir(parents=True, exist_ok=True)
    record_table = pd.DataFrame(kept_records)
    np.savez_compressed(work / "bins.npz", counts=np.concatenate(counts_all), log_ref=np.concatenate(ref_all),
                        features=np.concatenate(feature_all), starts=np.r_[0, np.cumsum(record_table.n_bins)])
    pd.concat(tables, ignore_index=True).to_csv(work / "bin_table.csv.gz", index=False, compression="gzip")
    record_table.to_csv(work / "records.csv", index=False)
    summary = {"registered": False, "bin_s": BIN_S, "states": names, "n_participants": int(record_table.participant.nunique()),
               "n_recordings": {p: int((record_table.period == p).sum()) for p in PERIODS},
               "n_bins": int(record_table.n_bins.sum()), "participants_excluded": excluded["no_interictal_reference"],
               "recordings_without_a_complete_bin": excluded["no_complete_bin"],
               "postictal_included": bool((record_table.period == "postictal").any())}
    (work / "bins_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    log(json.dumps(summary))
    return summary


def load_bins(work: Path, with_features: bool = True) -> hmm.Sequences:
    stored = np.load(work / "bins.npz")
    features = stored["features"] if with_features else np.zeros((len(stored["counts"]), 0))
    return hmm.Sequences(stored["counts"], stored["log_ref"], features, stored["starts"])


# ---------------------------------------------------------------------------------------------- selection
def participant_folds(participants: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Fold of every recording; all recordings of a participant share a fold."""
    unique = np.unique(participants)
    order = np.random.default_rng(seed).permutation(len(unique))
    fold_of = dict(zip(unique[order], np.arange(len(unique)) % n_folds))
    return np.array([fold_of[p] for p in participants])


def one_se_choice(table: pd.DataFrame, by: str) -> int:
    """Smallest value of ``by`` whose mean held-out score is within one standard error of the best.

    ``table`` has ``by``, ``fold`` and ``score`` (higher is better).  The standard error is that of the fold-wise
    difference from the best candidate.
    """
    wide = table.pivot(index="fold", columns=by, values="score")
    best = wide.mean().idxmax()
    for candidate in sorted(wide.columns):
        difference = wide[candidate] - wide[best]
        if candidate == best or difference.mean() >= -difference.std(ddof=1) / np.sqrt(len(difference)):
            return int(candidate)
    return int(best)


def elbow_choice(table: pd.DataFrame, by: str) -> int:
    """Elbow of the mean held-out score: largest distance above the chord joining the first and last candidate.

    Both axes are min-max scaled; the end points score 0 and ties go to the smaller candidate.  With fewer than
    three candidates, or no point above the chord, the candidate with the best mean score is returned.
    """
    mean = table.groupby(by).score.mean().sort_index()
    x, y = mean.index.to_numpy(float), mean.to_numpy(float)
    if len(mean) < 3 or np.ptp(y) <= 0:
        return int(mean.idxmax())
    x, y = (x - x.min()) / np.ptp(x), (y - y.min()) / np.ptp(y)
    slope = (y[-1] - y[0]) / (x[-1] - x[0])
    distance = np.maximum((y - (y[0] + slope * (x - x[0]))) / np.sqrt(1 + slope ** 2), 0.0)
    distance[[0, -1]] = 0.0
    return int(mean.index[int(np.argmax(distance))]) if distance.max() > 1e-12 else int(mean.idxmax())


def _cv_task(task: tuple) -> dict:
    work, n_regimes, phases, fold, folds, seed = task
    data = load_bins(Path(work))
    train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
    result = hmm.fit(data.subset(train), n_regimes, phases, CV_STARTS, seed, CV_ITER)
    held = data.subset(test)
    return {"n_regimes": n_regimes, "phases": phases, "fold": fold, "n_test_bins": held.n_bins,
            "score": hmm.log_likelihood(held, result.params) / held.n_bins, "train_loglik": result.loglik,
            "converged": result.converged}


def _pool(workers: int) -> ProcessPoolExecutor:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"                       # inherited by the workers: one BLAS thread each
    return ProcessPoolExecutor(max_workers=max(1, workers))


def select(config: Config, root: Path, workers: int = 8, log=print) -> dict:
    work = root / "work"
    records = pd.read_csv(work / "records.csv")
    folds = participant_folds(records.participant.to_numpy(), N_FOLDS, SEED)
    rows = []
    with _pool(workers) as pool:
        tasks = [(str(work), s, 1, fold, folds, SEED) for s in REGIME_CANDIDATES for fold in range(N_FOLDS)]
        rows += list(pool.map(_cv_task, tasks))
        table = pd.DataFrame(rows)
        n_regimes = elbow_choice(table[table.phases == 1], "n_regimes")
        log(f"regimes: {table[table.phases == 1].groupby('n_regimes').score.mean().round(4).to_dict()} -> {n_regimes}")
        tasks = [(str(work), n_regimes, r, fold, folds, SEED) for r in PHASE_CANDIDATES if r != 1 for fold in range(N_FOLDS)]
        rows += list(pool.map(_cv_task, tasks))
    table = pd.DataFrame(rows)
    at_choice = table[table.n_regimes == n_regimes]
    phases = one_se_choice(at_choice.rename(columns={"phases": "value"}), "value")
    log(f"phases: {at_choice.groupby('phases').score.mean().round(4).to_dict()} -> {phases}")
    table.to_csv(work / "selection.csv", index=False)
    choice = {"n_regimes": n_regimes, "phases": phases, "rule": "regimes: elbow of the held-out log likelihood; dwell phases: smallest within one standard error of the best",
              "folds": N_FOLDS, "seed": SEED, "starts": CV_STARTS}
    (work / "selection.json").write_text(json.dumps(choice, indent=2) + "\n", encoding="utf-8")
    return choice


# ---------------------------------------------------------------------------------------------- final fit
def _fit_task(task: tuple) -> tuple[float, dict, int, bool]:
    work, n_regimes, phases, seed, with_features = task
    result = hmm.fit(load_bins(Path(work), with_features), n_regimes, phases, 1, seed, FINAL_ITER)
    return result.loglik, params_to_dict(result.params), result.n_iter, result.converged


def params_to_dict(params: hmm.Params) -> dict:
    return {"theta": params.theta.tolist(), "mu": params.mu.tolist(), "var": params.var.tolist(),
            "pi0": params.pi0.tolist(), "stay": params.stay.tolist(), "switch": params.switch.tolist(),
            "phases": params.phases}


def params_from_dict(value: dict) -> hmm.Params:
    s = len(value["pi0"])
    return hmm.Params(np.array(value["theta"]), np.array(value["mu"]).reshape(s, -1), np.array(value["var"]).reshape(s, -1),
                      np.array(value["pi0"]), np.array(value["stay"]), np.array(value["switch"]), int(value["phases"]))


def fit(config: Config, root: Path, workers: int = 8, log=print) -> dict:
    work = root / "work"
    choice = json.loads((work / "selection.json").read_text("utf-8"))
    records = pd.read_csv(work / "records.csv")
    interictal = np.repeat((records.period == "interictal").to_numpy(), records.n_bins.to_numpy())
    summary = {}
    with _pool(workers) as pool:
        for name, with_features in (("model", True), ("model_grammar_only", False)):
            tasks = [(str(work), choice["n_regimes"], choice["phases"], SEED + k, with_features) for k in range(FINAL_STARTS)]
            results = list(pool.map(_fit_task, tasks))
            best = max(range(len(results)), key=lambda i: (results[i][0], -i))
            data = load_bins(work, with_features)
            params = params_from_dict(results[best][1])
            params, _ = hmm.order_regimes(params, hmm.regime_posterior(data, params)[interictal].mean(axis=0))
            posterior = hmm.regime_posterior(data, params)
            np.save(work / f"{name}_posterior.npy", posterior)
            stored = {"registered": False, **choice, "loglik": results[best][0], "n_iter": results[best][2],
                      "converged": results[best][3], "start_logliks": [r[0] for r in results],
                      "bin_s": BIN_S, "params": params_to_dict(params)}
            (work / f"{name}.json").write_text(json.dumps(stored, indent=2) + "\n", encoding="utf-8")
            summary[name] = {"loglik": stored["loglik"], "converged": stored["converged"],
                             "start_logliks": [round(v, 1) for v in stored["start_logliks"]]}
            log(f"{name}: loglik {stored['loglik']:.1f}, converged {stored['converged']}")
    return summary


# ---------------------------------------------------------------------------------------------- clinical links
def _participant_means(frame: pd.DataFrame, columns: list[str], by: list[str]) -> pd.DataFrame:
    """Mean per recording, then unweighted mean over a participant's recordings."""
    per_record = frame.groupby(["participant", "group", "seq", *by], sort=False)[columns].mean().reset_index()
    out = per_record.groupby(["participant", "group", *by], sort=False)[columns].mean()
    out["n_recordings"] = per_record.groupby(["participant", "group", *by], sort=False).size()
    return out.reset_index()


def _between(first: pd.Series, second: pd.Series) -> dict:
    return {**I.welch_test(first, second), "p_mannwhitney": I.mann_whitney(first, second)["p"]}


def _within(differences: pd.Series) -> dict:
    return {**I.one_sample_test(differences), "p_wilcoxon": I.wilcoxon_signed_rank(differences)["p"]}


def _slopes(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Per recording, the least-squares slope of each column against time in minutes."""
    rows = []
    for (participant, group, seq, period, event_type), part in frame.groupby(
            ["participant", "group", "seq", "period", "event_type"], sort=False):
        minutes = part.rel_time_s.to_numpy() / 60.0
        if len(part) < 8 or np.ptp(minutes) < 5:
            continue
        centred = minutes - minutes.mean()
        rows.append({"participant": participant, "group": group, "seq": seq, "period": period, "event_type": event_type,
                     **{c: float(centred @ (part[c].to_numpy() - part[c].mean()) / (centred @ centred)) for c in columns}})
    return pd.DataFrame(rows)


def link_tables(bin_table: pd.DataFrame, records: pd.DataFrame, posterior: np.ndarray) -> dict[str, pd.DataFrame]:
    """All clinical-link tables from the bin table, the recording table and the regime posteriors (source ids)."""
    s_n = posterior.shape[1]
    regimes = [f"R{i + 1}" for i in range(s_n)]
    frame = bin_table.merge(records[["seq", "participant", "group", "period", "event_type", "semiology", "event_key"]],
                            on="seq", validate="many_to_one")
    frame[regimes] = posterior
    frame["hard"] = posterior.argmax(axis=1)
    out: dict[str, pd.DataFrame] = {}

    # occupancy by participant and period (peri-ictal periods also by the seizure type of the event)
    occupancy = _participant_means(frame, regimes, ["period", "event_type"])
    out["occupancy_by_participant"] = occupancy
    pure = occupancy[occupancy.group.isin(["FS", "ES"])]
    wide = pure.pivot(index=["participant", "group"], columns="period", values=regimes)
    contrasts = {"interictal": None, "preictal": None, "postictal": None, "preictal - interictal": ("preictal", "interictal"),
                 "postictal - interictal": ("postictal", "interictal"), "postictal - preictal": ("postictal", "preictal")}

    def measure(regime: str, name: str) -> pd.Series:
        if regime not in wide.columns.get_level_values(0):
            return pd.Series(dtype=float)
        block = wide[regime]
        pair = contrasts[name]
        if pair is None:
            return block[name] if name in block else pd.Series(np.nan, index=block.index)
        if pair[0] not in block or pair[1] not in block:
            return pd.Series(np.nan, index=block.index)
        return block[pair[0]] - block[pair[1]]

    rows = []
    for name in contrasts:
        for regime in regimes:
            values = measure(regime, name)
            group = values.index.get_level_values("group")
            rows.append({"measure": name, "regime": regime, **_between(values[group == "FS"], values[group == "ES"])})
    table = pd.DataFrame(rows).rename(columns={"n_1": "n_fs", "n_2": "n_es", "mean_1": "mean_fs", "mean_2": "mean_es",
                                               "sd_1": "sd_fs", "sd_2": "sd_es"})
    table["p_holm"] = I.holm(table.p)
    out["group_tests"] = table
    rows = []
    for group_name in ("FS", "ES"):
        for name, pair in contrasts.items():
            if pair is None:
                continue
            for regime in regimes:
                values = measure(regime, name)
                rows.append({"group": group_name, "contrast": name, "regime": regime,
                             **_within(values[values.index.get_level_values("group") == group_name])})
    table = pd.DataFrame(rows)
    table["p_holm"] = I.holm(table.p)
    out["period_tests"] = table

    # participants with both seizure types: their functional versus their epileptic seizures
    dd = occupancy[(occupancy.group == "DD") & occupancy.period.isin(["preictal", "postictal"])]
    rows = []
    for period in ("preictal", "postictal"):
        both = dd[dd.period == period].pivot(index="participant", columns="event_type", values=regimes)
        for regime in regimes:
            if regime in both.columns.get_level_values(0) and {"FS", "ES"} <= set(both[regime].columns):
                rows.append({"period": period, "regime": regime, **_within(both[regime]["FS"] - both[regime]["ES"])})
    out["dd_paired_tests"] = pd.DataFrame(rows)

    # semiology: participants whose seizures of one type are all hypomotor versus all hypermotor
    ictal = frame[frame.period.isin(["preictal", "postictal"]) & frame.semiology.isin(["hypo", "hyper"])]
    rows, parts = [], []
    for event_type in ("FS", "ES"):
        subset = ictal[ictal.event_type == event_type]
        kinds = subset.groupby("participant").semiology.agg(lambda v: v.iloc[0] if v.nunique() == 1 else "mixed")
        means = _participant_means(subset, regimes, ["period"])
        means["semiology"] = means.participant.map(kinds)
        means["event_type"] = event_type
        parts.append(means)
        for period in ("preictal", "postictal"):
            block = means[means.period == period]
            for regime in regimes:
                rows.append({"event_type": event_type, "period": period, "regime": regime,
                             "n_mixed_excluded": int((block.semiology == "mixed").sum()),
                             **_between(block[regime][block.semiology == "hypo"], block[regime][block.semiology == "hyper"])})
    out["semiology_by_participant"] = pd.concat(parts, ignore_index=True)
    out["semiology_tests"] = pd.DataFrame(rows).rename(columns={
        "n_1": "n_hypo", "n_2": "n_hyper", "mean_1": "mean_hypo", "mean_2": "mean_hyper", "sd_1": "sd_hypo", "sd_2": "sd_hyper"})

    # time course around the seizure, one-minute steps, by seizure type (participant means)
    peri = frame[frame.period.isin(["preictal", "postictal"])].copy()
    peri["minute"] = np.floor(peri.rel_time_s / 60.0).astype(int) + (peri.period == "postictal")
    minute_means = _participant_means(peri, regimes, ["period", "event_type", "minute"])
    minute_means["cohort"] = np.where(minute_means.group == "DD", "DD " + minute_means.event_type, minute_means.group + " only")
    rows = []
    for (cohort, period, minute), part in minute_means.groupby(["cohort", "period", "minute"]):
        for regime in regimes:
            rows.append({"cohort": cohort, "period": period, "minute": minute, "regime": regime, "n": len(part),
                         "mean": part[regime].mean(), "se": part[regime].std(ddof=1) / np.sqrt(len(part)) if len(part) > 1 else np.nan})
    out["timecourse"] = pd.DataFrame(rows)

    # trends within the 20 minutes before and after the seizure
    slopes = _slopes(peri, regimes)
    rows = []
    if not slopes.empty:
        per_participant = slopes.groupby(["participant", "group", "period"])[regimes].mean().reset_index()
        for period in ("preictal", "postictal"):
            block = per_participant[per_participant.period == period]
            for regime in regimes:
                for group_name in ("FS", "ES"):
                    rows.append({"period": period, "regime": regime, "test": f"slope in {group_name} vs 0",
                                 **{k: v for k, v in _within(block[regime][block.group == group_name]).items()
                                    if k in ("n", "mean", "ci_low", "ci_high", "p", "p_wilcoxon", "hedges_g")}})
                test = _between(block[regime][block.group == "FS"], block[regime][block.group == "ES"])
                rows.append({"period": period, "regime": regime, "test": "slope FS vs ES", "n": test["n_1"] + test["n_2"],
                             "mean": test["estimate"], "ci_low": test["ci_low"], "ci_high": test["ci_high"], "p": test["p"],
                             "p_wilcoxon": test["p_mannwhitney"], "hedges_g": test["hedges_g"]})
    out["trend_tests"] = pd.DataFrame(rows)

    # cardiac indices by regime (external correlate): posterior-weighted participant means, per period
    rows = []
    for period in ("all", *PERIODS):
        subset = frame if period == "all" else frame[frame.period == period]
        for index in ("csi_z", "cpi_z"):
            valid = subset[np.isfinite(subset[index])]
            weight = valid.groupby("participant")[regimes].sum()
            total = valid[regimes].mul(valid[index], axis=0).groupby(valid.participant).sum()
            mean = (total / weight).where(weight >= 4)                       # at least one minute in the regime
            for regime in regimes[1:]:
                difference = (mean[regime] - mean[regimes[0]]).dropna()
                rows.append({"period": period, "index": index, "regime": regime, "reference": regimes[0],
                             "mean_in_regime": mean[regime].mean(), "mean_in_reference": mean[regimes[0]].mean(),
                             **_within(difference)})
    out["autonomic_tests"] = pd.DataFrame(rows)

    # regime switches per minute (hard assignment)
    changes = frame.assign(switch=frame.groupby("seq").hard.diff().fillna(0).ne(0).astype(float) * 60.0 / BIN_S)
    switching = _participant_means(changes, ["switch"], ["period"]).rename(columns={"switch": "switches_per_min"})
    out["switching_by_participant"] = switching
    rows = []
    for period in PERIODS:
        block = switching[switching.period == period]
        rows.append({"period": period, **_between(block.switches_per_min[block.group == "FS"],
                                                  block.switches_per_min[block.group == "ES"])})
    out["switching_tests"] = pd.DataFrame(rows).rename(columns={"n_1": "n_fs", "n_2": "n_es", "mean_1": "mean_fs", "mean_2": "mean_es"})

    # overall occupancy (share of bins) by period and cohort
    frame["cohort"] = np.where(frame.period == "interictal", frame.group,
                               np.where(frame.group == "DD", "DD " + frame.event_type, frame.group))
    out["occupancy_overall"] = (_participant_means(frame, regimes, ["period", "cohort"])
                                .groupby(["period", "cohort"])[regimes].agg(["mean", "count"]).reset_index())
    out["occupancy_overall"].columns = [" ".join(c).strip() for c in out["occupancy_overall"].columns]
    return out


# ---------------------------------------------------------------------------------------------- reference checks
def reference_checks(counts: np.ndarray, starts: np.ndarray, records: pd.DataFrame, params: hmm.Params,
                     posterior: np.ndarray, min_reference: float) -> dict[str, pd.DataFrame]:
    """Two checks on how far the regime shares depend on the interictal reference (``records.seq`` indexes ``starts``).

    1. Other-recording reference.  In participants with at least two interictal recordings that can each serve as a
       reference, every recording of any period is decoded with the fitted model against each *other* single
       interictal recording and the results are averaged.  Interictal and peri-ictal recordings are then treated
       alike, so what remains of a difference between them is not recording-to-recording variation.
    2. Amount of reference data.  The FS-only versus ES-only differences are re-estimated with the log number of
       interictal reference transitions as a covariate.
    """
    import statsmodels.formula.api as smf
    regimes = [f"R{i + 1}" for i in range(posterior.shape[1])]
    records = records.reset_index(drop=True)
    spans = [(int(starts[s]), int(starts[s + 1])) for s in records.seq]
    main = pd.DataFrame(np.array([posterior[a:b].mean(axis=0) for a, b in spans]), columns=regimes)
    main = pd.concat([records[["participant", "group", "period"]], main], axis=1)
    main["n_transitions"] = [float(counts[a:b].sum()) for a, b in spans]
    main_by_participant = main.groupby(["participant", "group", "period"], sort=False)[regimes].mean().reset_index()
    contrasts = {"preictal - interictal": ("preictal", "interictal"), "postictal - interictal": ("postictal", "interictal")}
    keep = ("n", "mean", "ci_low", "ci_high", "p", "hedges_g", "p_wilcoxon")
    out: dict[str, pd.DataFrame] = {}

    # 1. other-recording reference
    rows, blocks, references, features, lengths = [], [], [], [], []
    for participant, part in records.groupby("participant", sort=False):
        usable = {}
        for position in part.index[part.period == "interictal"]:
            block = counts[slice(*spans[position])]
            if block.sum() >= min_reference:
                usable[position] = (block.sum(axis=0), block.sum() / (BIN_S * len(block)))
        if len(usable) < 2:
            continue
        for position in part.index:
            block = counts[slice(*spans[position])]
            n = block.sum(axis=(1, 2))
            for other, (reference, rate) in usable.items():
                if other == position:
                    continue
                blocks.append(block)
                references.append(np.broadcast_to(log_reference(reference), block.shape))
                tempo = np.where(n > 0, np.log((n + 0.5) / BIN_S) - np.log(rate), np.nan)
                features.append(tempo[:, None] if params.mu.size else np.zeros((len(n), 0)))
                lengths.append(len(block))
                rows.append({"participant": participant, "group": records.group[position],
                             "period": records.period[position], "position": position})
    by_participant, tests = pd.DataFrame(columns=["participant", "group", "period", *regimes]), []
    if rows:
        data = hmm.Sequences(np.concatenate(blocks), np.concatenate(references), np.concatenate(features),
                             np.r_[0, np.cumsum(lengths)])
        decoded = hmm.regime_posterior(data, params)
        table = pd.DataFrame(rows)
        table[regimes] = np.array([decoded[a:b].mean(axis=0) for a, b in zip(data.starts[:-1], data.starts[1:])])
        per_record = table.groupby(["participant", "group", "period", "position"], sort=False)[regimes].mean().reset_index()
        by_participant = per_record.groupby(["participant", "group", "period"], sort=False)[regimes].mean().reset_index()
        control = by_participant.pivot(index=["participant", "group"], columns="period", values=regimes)
        same = main_by_participant[main_by_participant.participant.isin(by_participant.participant)]
        original = same.pivot(index=["participant", "group"], columns="period", values=regimes).reindex(control.index)
        for cohort in ("all", "FS", "ES", "DD"):
            chosen = np.ones(len(control), bool) if cohort == "all" else control.index.get_level_values("group") == cohort
            for name, (first, second) in contrasts.items():
                for regime in regimes:
                    if first not in control[regime] or second not in control[regime]:
                        continue
                    difference = (control[regime][first] - control[regime][second])[chosen].dropna()
                    if len(difference) < 3:
                        continue
                    before = (original[regime][first] - original[regime][second]).reindex(difference.index)
                    test = _within(difference)
                    tests.append({"cohort": cohort, "contrast": name, "regime": regime,
                                  "mean_main_analysis": float(before.mean()), **{k: test[k] for k in keep}})
    out["control_other_recording_by_participant"] = by_participant
    out["control_other_recording_tests"] = pd.DataFrame(tests)

    # 2. amount of reference data
    interictal = main[main.period == "interictal"]
    size = interictal.groupby(["participant", "group"], sort=False).agg(
        reference_transitions=("n_transitions", "sum"), interictal_recordings=("n_transitions", "size")).reset_index()
    minutes = records[records.period == "interictal"].groupby("participant").duration_s.sum() / 60.0
    size["interictal_minutes"] = size.participant.map(minutes)
    out["reference_size_by_group"] = size.groupby("group").agg(
        n=("participant", "size"), median_reference_transitions=("reference_transitions", "median"),
        median_interictal_minutes=("interictal_minutes", "median"),
        mean_interictal_recordings=("interictal_recordings", "mean")).reset_index()
    wide = main_by_participant.pivot(index="participant", columns="period", values=regimes)
    frame = size[size.group.isin(["FS", "ES"])].set_index("participant")
    frame = frame.assign(log_reference=np.log(frame.reference_transitions), fs=(frame.group == "FS").astype(float))
    rows = []
    for name, pair in {"preictal": None, "postictal": None, **contrasts}.items():
        for regime in regimes:
            block = wide[regime]
            if any(period not in block for period in (pair or (name,))):
                continue
            values = block[name] if pair is None else block[pair[0]] - block[pair[1]]
            sample = frame.assign(y=values.reindex(frame.index)).dropna(subset=["y"])
            if sample.fs.nunique() < 2 or len(sample) < 6:
                continue
            plain = smf.ols("y ~ fs", sample).fit()
            adjusted = smf.ols("y ~ fs + log_reference", sample).fit()
            low, high = adjusted.conf_int().loc["fs"]
            rows.append({"measure": name, "regime": regime, "n": len(sample),
                         "fs_minus_es": plain.params["fs"], "p": plain.pvalues["fs"],
                         "fs_minus_es_adjusted": adjusted.params["fs"], "ci_low_adjusted": low, "ci_high_adjusted": high,
                         "p_adjusted": adjusted.pvalues["fs"], "slope_log_reference": adjusted.params["log_reference"],
                         "p_slope": adjusted.pvalues["log_reference"]})
    out["reference_size_tests"] = pd.DataFrame(rows)
    return out


def regime_agreement(first: np.ndarray, second: np.ndarray) -> float:
    """Share of bins with the same hard regime after the best one-to-one relabelling of ``second``."""
    from itertools import permutations
    a, b = first.argmax(axis=1), second.argmax(axis=1)
    return max(float(np.mean(np.asarray(order)[b] == a)) for order in permutations(range(first.shape[1])))


def _pseudonymise(table: pd.DataFrame, key: dict[str, str]) -> pd.DataFrame:
    if "participant" not in table:
        return table
    missing = sorted(set(table.participant) - set(key))
    if missing:
        raise StudyError(f"{len(missing)} participant(s) have no pseudonym in the private key")
    out = table.drop(columns=[c for c in ("seq",) if c in table]).copy()
    out.insert(0, "participant_id", out.pop("participant").map(key))
    return out.sort_values(["participant_id", *[c for c in ("period", "event_type") if c in out]]).reset_index(drop=True)


def link(config: Config, root: Path, workers: int = 1, log=print) -> dict:
    from . import hmm_report
    work, results = root / "work", root / "results"
    records = pd.read_csv(work / "records.csv", keep_default_na=False)
    bin_table = pd.read_csv(work / "bin_table.csv.gz")
    model = json.loads((work / "model.json").read_text("utf-8"))
    posterior = np.load(work / "model_posterior.npy")
    key_table = pd.read_csv(config.private_dir / "pseudonym_key.csv", dtype=str)
    key = dict(zip(key_table.source[key_table.kind == "participant"], key_table.pseudonym[key_table.kind == "participant"]))
    known = records.participant.isin(key)
    dropped = int(records.participant[~known].nunique())
    stored = np.load(work / "bins.npz")
    checks = reference_checks(stored["counts"], stored["starts"], records[known], params_from_dict(model["params"]),
                              posterior, config.analysis()["min_reference_transitions"])
    if dropped:                                   # participants outside the release bundle have no pseudonym
        keep_bins = np.repeat(known.to_numpy(), records.n_bins.to_numpy())
        seq_map = {old: new for new, old in enumerate(records.seq[known])}
        records = records[known].assign(seq=lambda d: d.seq.map(seq_map))
        bin_table = bin_table[keep_bins].assign(seq=lambda d: d.seq.map(seq_map))
        posterior = posterior[keep_bins]
    tables = {**link_tables(bin_table, records, posterior), **checks}
    results.mkdir(parents=True, exist_ok=True)
    (results / "tables").mkdir(exist_ok=True)
    for name, table in tables.items():
        _pseudonymise(table, key).to_csv(results / "tables" / f"{name}.csv", index=False)
    selection = pd.read_csv(work / "selection.csv")
    selection.to_csv(results / "tables" / "model_selection.csv", index=False)
    grammar_only = np.load(work / "model_grammar_only_posterior.npy")
    context = {"model": model, "states": json.loads((work / "bins_summary.json").read_text("utf-8"))["states"],
               "bins_summary": json.loads((work / "bins_summary.json").read_text("utf-8")),
               "agreement_grammar_only": regime_agreement(np.load(work / "model_posterior.npy"), grammar_only),
               "participants_without_pseudonym": dropped,
               "sample": {period: {"participants": int(records.participant[records.period == period].nunique()),
                                   "recordings": int((records.period == period).sum())} for period in PERIODS},
               "postictal_prepare": (json.loads((root / "postictal" / "prepare_summary.json").read_text("utf-8"))
                                     if (root / "postictal" / "prepare_summary.json").is_file() else None)}
    hmm_report.write(results, tables, selection, context)
    audit = release.audit_directory(results, pipeline.audit_tokens(config, pd.read_csv(config.manifest_mat)), set(key.values()))
    (work / "results_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    log(f"results written to {results}; audit findings: {audit.get('findings')}")
    return context
