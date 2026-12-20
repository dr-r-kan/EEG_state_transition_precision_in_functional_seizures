"""EEG-scored vigilance (wake / sleep) of every 60-s analysis window.

Features: relative band power (1-45 Hz; delta, theta, alpha, sigma, beta, gamma) over central, posterior,
frontal and temporal channels of the preprocessed EEG, on the same window grid as the registered metrics.
Scoring: a two-component Gaussian mixture on three standardised log ratios (central slow/fast power, central
spindle-band/fast power, posterior alpha/slow power).  The component with the larger slow/fast mean is sleep;
``p_sleep`` < 0.2 is wake, > 0.8 sleep, otherwise uncertain.  The scoring is checked against clock time and heart
rate, which it never sees.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import common as C

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 12), "sigma": (12, 15), "beta": (15, 30), "gamma": (30, 45)}
REGIONS = {"central": ["C3", "C4", "Cz"], "posterior": ["O1", "O2", "P3", "P4", "Pz"],
           "frontal": ["Fp1", "Fp2", "F3", "F4", "Fz"], "temporal": ["T3", "T4", "T5", "T6", "F7", "F8"]}
EPS = 1e-6


def features(inputs: C.Inputs, out_csv: Path) -> None:
    import mne
    from scipy.signal import welch
    from ..windows import window_specs
    index = pd.read_csv(inputs.transition_index)
    manifest = pd.read_csv(inputs.manifest_full)[["file_path", "source_raw_fif", "crop_start_seconds",
                                                  "crop_end_seconds"]]
    index = index.merge(manifest, on="file_path")
    index["condition"] = index.condition.str.lower()
    rows, cache = [], {}
    for number, rec in enumerate(index.sort_values("source_raw_fif").itertuples(index=False), 1):
        if rec.source_raw_fif not in cache:
            cache.clear()
            cache[rec.source_raw_fif] = mne.io.read_raw_fif(rec.source_raw_fif, preload=False, verbose="error")
        raw = cache[rec.source_raw_fif]
        sfreq = raw.info["sfreq"]
        picks = {region: [c for c in chans if c in raw.ch_names] for region, chans in REGIONS.items()}
        for role, end_min, start in window_specs(rec.condition, float(rec.n_samples) / float(rec.sfreq)):
            first = int(round((rec.crop_start_seconds + start) * sfreq))
            last = first + int(60 * sfreq)
            if last > raw.n_times:
                continue
            row = dict(file_path=rec.file_path, participant=rec.participant, condition=rec.condition,
                       window_role=role, window_end_min=end_min, window_start_s=float(start))
            for region, channels in picks.items():
                if not channels:
                    continue
                data = raw.get_data(picks=channels, start=first, stop=last) * 1e6
                freq, power = welch(data, fs=sfreq, nperseg=int(4 * sfreq), axis=-1)
                power = power.mean(axis=0)
                total = power[(freq >= 1) & (freq < 45)].sum()
                for band, (lo, hi) in BANDS.items():
                    row[f"{region}_{band}"] = power[(freq >= lo) & (freq < hi)].sum() / total
                row[f"{region}_logtotal"] = np.log10(total)
            rows.append(row)
        if number % 50 == 0:
            print(f"  vigilance features: {number} of {len(index)} recordings", flush=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)


def score(inputs: C.Inputs, features_csv: Path, scored_csv: Path, labels_csv: Path, results: Path) -> None:
    from sklearn.mixture import GaussianMixture
    v = pd.read_csv(features_csv)
    v["slow_fast"] = np.log10((v.central_delta + v.central_theta + EPS) / (v.central_beta + v.central_gamma + EPS))
    v["spindle"] = np.log10((v.central_sigma + EPS) / (v.central_beta + v.central_gamma + EPS))
    v["post_alpha"] = np.log10((v.posterior_alpha + EPS) / (v.posterior_delta + v.posterior_theta + EPS))
    X = v[["slow_fast", "spindle", "post_alpha"]].to_numpy()
    ok = np.isfinite(X).all(axis=1)
    Z = (X[ok] - X[ok].mean(0)) / X[ok].std(0)
    mixture = GaussianMixture(2, covariance_type="full", random_state=0, n_init=5).fit(Z)
    sleep_component = int(np.argmax(mixture.means_[:, 0]))
    p = np.full(len(v), np.nan)
    p[ok] = mixture.predict_proba(Z)[:, sleep_component]
    v["p_sleep"] = p
    v["state"] = np.select([v.p_sleep < C.SLEEP_THRESHOLD, v.p_sleep > 1 - C.SLEEP_THRESHOLD], ["wake", "sleep"],
                           "uncertain")
    v.loc[~ok, "state"] = "unscored"

    # clock time of each window: preictal clips end at onset, interictal clips start at their reference time
    hours = C.onset_clock_hours(inputs.config.database_csv)
    keys = ["source", "source_sheet", "source_row", "event_number"]
    manifest = pd.read_csv(inputs.manifest_full).merge(hours, on=keys, how="left")
    v = v.merge(manifest[["file_path", "clock_hour", "crop_start_seconds", "crop_end_seconds"]], on="file_path",
                how="left")
    duration = v.crop_end_seconds - v.crop_start_seconds
    v["hour"] = np.where(v.condition.eq("preict"), v.clock_hour - (duration - v.window_start_s) / 3600,
                         v.clock_hour + v.window_start_s / 3600) % 24
    v["hour_bin"] = (v.hour // 3 * 3).astype("Int64")

    minute = C.native_minute_means(inputs.config.autonomic_native, ["mean_hr_bpm", "rmssd_s", "csi_z", "cpi_z"])
    v["window_key"] = v.window_start_s.round(0)
    v = v.merge(minute, on=["file_path", "window_key"], how="left")
    v["hr_vs_own_mean"] = v.mean_hr_bpm - v.groupby("participant").mean_hr_bpm.transform("mean")
    recordings = pd.read_csv(inputs.recordings_csv)[["file_path", "group", "event_type"]]
    v = v.merge(recordings, on="file_path", how="left")
    scored_csv.parent.mkdir(parents=True, exist_ok=True)
    v.to_csv(scored_csv, index=False)
    v[["file_path", "window_start_s", "state", "p_sleep"]].to_csv(labels_csv, index=False)

    # aggregate checks (no identifiers)
    out = results / "vigilance"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"component": range(2), "is_sleep": [i == sleep_component for i in range(2)],
                  **{f"mean_z_{n}": mixture.means_[:, i] for i, n in enumerate(["slow_fast", "spindle",
                                                                                 "post_alpha"])}}) \
        .to_csv(out / "mixture_components.csv", index=False)
    by_hour = v.groupby("hour_bin").state.value_counts(normalize=True).unstack(fill_value=0)
    by_hour.round(4).to_csv(out / "state_share_by_clock_hour.csv")
    v.groupby("state").hr_vs_own_mean.agg(["mean", "count"]).round(3).to_csv(out / "heart_rate_by_state.csv")
    final = C.single_diagnosis(v[v.condition.eq("preict") & v.window_end_min.eq(0)])
    pd.crosstab(final.group, final.state, normalize="index").round(4).to_csv(out / "final_minute_state_by_group.csv")
    interictal = v[v.condition.eq("ii") & v.group.isin(C.GROUPS)]
    pd.crosstab(interictal.group, interictal.state, normalize="index").round(4) \
        .to_csv(out / "interictal_state_by_group.csv")
    final = final.assign(night=C.is_night(final.hour))
    final.groupby(["group", "night"]).state.apply(lambda s: (s == "sleep").mean()).round(4) \
        .rename("share_asleep").to_csv(out / "final_minute_asleep_by_night.csv")
    print("  vigilance: state shares", v.state.value_counts(normalize=True).round(3).to_dict(), flush=True)
