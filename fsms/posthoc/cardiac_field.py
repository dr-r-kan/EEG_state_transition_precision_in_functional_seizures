"""Is any microstate time-locked to the heartbeat (residual cardiac-field artefact)?  Aggregates only.

For a fixed random sample of recordings (seed 1, at most 220), every GFP peak is placed in the cardiac cycle
(fraction of the RR interval, and absolute lag after the R peak).  Flat state shares across the cycle mean no
heartbeat locking.  Also: occupancy by group and condition, and its within-participant correlation with heart rate.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

from . import common as C

N_SAMPLE = 220
SEED = 1


def run(inputs: C.Inputs, results: Path) -> None:
    index = pd.read_csv(inputs.transition_index)
    manifest = pd.read_csv(inputs.manifest_full)[["file_path", "source_raw_fif", "crop_start_seconds"]]
    index = index.merge(manifest, on="file_path")
    index = index.sample(n=min(N_SAMPLE, len(index)), random_state=SEED)
    phase_bins = np.arange(0, 1.0001, 0.05)
    lag_bins = np.arange(0, 0.6001, 0.04)
    phase_counts, lag_counts, occupancy = {}, {}, []
    for r in index.itertuples(index=False):
        sidecar = C.rr_sidecar(r.source_raw_fif)
        if not sidecar.exists():
            continue
        peaks = pd.to_numeric(pd.read_csv(sidecar).rpeak_time_s, errors="coerce").dropna().sort_values().to_numpy()
        t = sio.loadmat(r.cache_file, squeeze_me=True, struct_as_record=False)["transition"]
        labels = [str(x) for x in np.atleast_1d(t.fit_labels)]
        times = np.asarray(t.peak_sample, float) / float(t.sfreq) + r.crop_start_seconds
        assignment = np.asarray(t.peak_assignment, int)
        k = np.searchsorted(peaks, times) - 1
        ok = (k >= 0) & (k < len(peaks) - 1)
        times, assignment, k = times[ok], assignment[ok], k[ok]
        rr = peaks[k + 1] - peaks[k]
        good = (rr > 60 / 140) & (rr < 60 / 35)
        lag = times - peaks[k]
        for state, label in enumerate(labels, start=1):
            mask = good & (assignment == state)
            phase_counts.setdefault(label, np.zeros(len(phase_bins) - 1))
            phase_counts[label] += np.histogram(lag[mask] / rr[mask], phase_bins)[0]
            lag_counts.setdefault(label, np.zeros(len(lag_bins) - 1))
            lag_counts[label] += np.histogram(lag[mask], lag_bins)[0]
        occupancy.append(dict(participant=r.participant, condition=r.condition, group=r.group,
                              hr=60 / np.median(rr[good]) if good.any() else np.nan,
                              **{label: np.mean(assignment[good] == i) for i, label in enumerate(labels, start=1)}))
    out = results / "tables"
    out.mkdir(parents=True, exist_ok=True)
    phase = pd.DataFrame(phase_counts, index=[f"{b:.2f}" for b in phase_bins[:-1]])
    phase.div(phase.sum(axis=1), axis=0).round(4).rename_axis("cardiac_phase").to_csv(out / "cardiac_phase_state_share.csv")
    lag = pd.DataFrame(lag_counts, index=[f"{int(b * 1000)}ms" for b in lag_bins[:-1]])
    lag.div(lag.sum(axis=1), axis=0).round(4).rename_axis("lag_after_r").to_csv(out / "cardiac_lag_state_share.csv")
    occ = pd.DataFrame(occupancy)
    states = sorted(set(phase_counts))
    summary = occ.groupby(["group", "condition"])[states].mean()
    summary["n_recordings"] = occ.groupby(["group", "condition"]).size()
    summary.round(4).to_csv(out / "microstate_occupancy_by_group.csv")
    centred = occ.copy()
    for c in ["hr", *states]:
        centred[c] = centred[c] - centred.groupby("participant")[c].transform("mean")
    pd.Series({c: centred[["hr", c]].corr().iloc[0, 1] for c in states}, name="r_within_participant_hr") \
        .round(4).rename_axis("state").to_csv(out / "occupancy_heart_rate_correlation.csv")
