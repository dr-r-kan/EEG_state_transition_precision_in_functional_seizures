"""Why do CSI rise and CPI fall less (or reverse) before epileptic seizures?  Aggregate checks only.

* ``by_sleep_state``  final-minute heart rate, CSI and CPI against each patient's interictal level, split by the
  EEG-scored state of that minute, with all-interictal and waking-interictal references;
* ``by_clock_time``   the same split by clock time of onset (night 22:00-07:00 vs day);
* ``components``      CSI/CPI split into their heart-rate and heart-rate-variability parts, raw heart rate by
  role, heart rate in the last minutes at 15-s resolution;
* ``beat_to_beat``    robust beat-to-beat measures (RMSSD with and without ectopic beats, median absolute successive
  difference, ectopic fraction) from the corrected R-peak tables, final minute vs interictal.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import common as C

RED, RED_LIGHT, BLUE, BLUE_LIGHT = "#c8553d", "#e6a493", "#3b6fb6", "#9db8de"


def _bars(ax, summary_rows, value, cats, colours, labels, title):
    for i, (row, colour) in enumerate(zip(summary_rows, colours)):
        ax.bar(i, row[f"{value}_mean"], yerr=1.96 * row[f"{value}_sem"], color=colour, capsize=3)
        ax.text(i, 0, f"n={int(row['n'])}", ha="center", va="bottom" if row[f"{value}_mean"] < 0 else "top",
                fontsize=7)
    ax.axhline(0, color="k", lw=.8)
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_title(title, fontsize=9)


def by_sleep_state(scored_csv: Path, results: Path) -> pd.DataFrame:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    v = pd.read_csv(scored_csv)
    measures = ["mean_hr_bpm", "csi_z", "cpi_z"]
    ii = v[v.condition.eq("ii")]
    references = {"all interictal": ii.groupby("participant")[measures].mean(),
                  "waking interictal only": ii[ii.state.eq("wake")].groupby("participant")[measures].mean()}
    final = C.single_diagnosis(v[v.condition.eq("preict") & v.window_end_min.eq(0)])
    final = final[final.state.isin(["wake", "sleep"])].copy()
    rows = []
    for name, ref in references.items():
        for c in measures:
            final[c + "_d"] = final[c] - final.participant.map(ref[c])
        means = final.groupby(["group", "state", "participant"])[[c + "_d" for c in measures]].mean()
        for (group, state), d in means.groupby(level=[0, 1]):
            row = {"reference": name, "group": group, "final_minute_state": state, "n_patients": len(d)}
            for c in measures:
                x = d[c + "_d"].dropna()
                row.update({f"{c}_mean": x.mean(), f"{c}_sem": x.sem(),
                            f"{c}_p": stats.ttest_1samp(x, 0).pvalue if len(x) > 2 else np.nan})
            rows.append(row)
    table = pd.DataFrame(rows)
    (results / "tables").mkdir(parents=True, exist_ok=True)
    (results / "figures").mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(results / "tables" / "autonomic_by_eeg_sleep_state.csv", index=False)
    waking = table[table.reference == "waking interictal only"]
    cats = [("FS", "wake"), ("ES", "wake"), ("ES", "sleep")]
    picked = [waking[(waking.group == g) & (waking.final_minute_state == s)].iloc[0].rename({"n_patients": "n"})
              for g, s in cats]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, (c, title) in zip(axes, [("mean_hr_bpm", "Heart rate vs waking interictal (bpm)"),
                                     ("csi_z", "Sympathetic index CSI (z)"),
                                     ("cpi_z", "Parasympathetic index CPI (z)")]):
        _bars(ax, picked, c, cats, [RED, BLUE, BLUE_LIGHT], ["FS\nawake", "ES\nawake", "ES\nasleep"], title)
    fig.suptitle("Final minute before onset, split by EEG-scored state of that minute, against each patient's "
                 "WAKING interictal level\n(patient means, 95% CI; post hoc)", fontsize=9)
    fig.tight_layout()
    fig.savefig(results / "figures" / "autonomic_by_eeg_sleep_state.png", dpi=200)
    plt.close(fig)
    return table


def _recording_frame(inputs: C.Inputs) -> pd.DataFrame:
    manifest = pd.read_csv(inputs.manifest_full)
    manifest["condition"] = manifest.condition.str.lower()
    recordings = pd.read_csv(inputs.recordings_csv)[["participant", "file_path", "group", "event_type"]]
    return manifest.drop(columns=["group", "event_type"]).merge(recordings, on=["participant", "file_path"])


def by_clock_time(inputs: C.Inputs, results: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = ["source", "source_sheet", "source_row", "event_number"]
    m = _recording_frame(inputs).merge(C.onset_clock_hours(inputs.config.database_csv), on=keys, how="left")
    m["night"] = C.is_night(m.clock_hour)
    sel = C.single_diagnosis(m)
    sel.groupby(["group", "condition"]).night.agg(["mean", "count"]).round(4) \
        .to_csv(results / "tables" / "night_share_of_clips.csv")
    native = pd.read_csv(inputs.config.autonomic_native,
                         usecols=["participant", "file_path", "condition", "event_time_s", "record_duration_s",
                                  "cpi_z", "csi_z", "mean_hr_bpm", "rmssd_s"])
    native["to_onset_s"] = native.record_duration_s - native.event_time_s
    interictal = native[native.condition == "ii"].groupby("participant")[["mean_hr_bpm", "rmssd_s"]].mean()
    f = native[(native.condition == "preict") & (native.to_onset_s <= 60)] \
        .groupby(["participant", "file_path"])[["cpi_z", "csi_z", "mean_hr_bpm", "rmssd_s"]].mean().reset_index()
    f = f.merge(sel[["file_path", "group", "night"]], on="file_path")
    f["dhr"] = f.mean_hr_bpm - f.participant.map(interictal.mean_hr_bpm)
    f["drmssd_ms"] = 1000 * (f.rmssd_s - f.participant.map(interictal.rmssd_s))
    f.groupby(["group", "night"])[["cpi_z", "csi_z", "dhr", "drmssd_ms"]].agg(["mean", "median", "count"]).round(4) \
        .to_csv(results / "tables" / "final_minute_by_night_seizure_level.csv")
    tests = []
    for group in C.GROUPS:
        s = f[f.group == group]
        for c in ("cpi_z", "csi_z", "dhr"):
            a, b = s[s.night == 1][c].dropna(), s[s.night == 0][c].dropna()
            tests.append({"group": group, "measure": c, "n_night": len(a), "n_day": len(b),
                          "p_mannwhitney": stats.mannwhitneyu(a, b).pvalue if len(a) and len(b) else np.nan})
    pd.DataFrame(tests).to_csv(results / "tables" / "night_vs_day_tests.csv", index=False)
    f["when"] = np.where(f.night == 1, "night (22:00-07:00)", "day")
    pm = f.groupby(["group", "when", "participant"])[["dhr", "csi_z", "cpi_z"]].mean().reset_index()
    summary = pm.drop(columns="participant").groupby(["group", "when"]).agg(["mean", "sem", "count"])
    summary.round(4).to_csv(results / "tables" / "autonomic_final_minute_by_time_of_day.csv")
    cats = [("FS", "day"), ("FS", "night (22:00-07:00)"), ("ES", "day"), ("ES", "night (22:00-07:00)")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, (c, title) in zip(axes, [("dhr", "Heart rate, final minute minus\nown interictal mean (bpm)"),
                                     ("csi_z", "Sympathetic index CSI (z)"),
                                     ("cpi_z", "Parasympathetic index CPI (z)")]):
        picked = [{f"{c}_mean": summary.loc[k, (c, "mean")], f"{c}_sem": summary.loc[k, (c, "sem")],
                   "n": summary.loc[k, (c, "count")]} for k in cats]
        _bars(ax, picked, c, cats, [RED, RED_LIGHT, BLUE, BLUE_LIGHT], ["FS\nday", "FS\nnight", "ES\nday",
                                                                         "ES\nnight"], title)
    fig.suptitle("Final minute before onset vs each patient's interictal level, split by clock time of onset "
                 "(patient means, 95% CI; post hoc)", fontsize=9)
    fig.tight_layout()
    fig.savefig(results / "figures" / "autonomic_day_vs_night.png", dpi=200)
    plt.close(fig)


def components(inputs: C.Inputs, results: Path) -> None:
    n = pd.read_csv(inputs.config.autonomic_native)
    rec = pd.read_csv(inputs.recordings_csv)[["participant", "file_path", "group", "event_type"]]
    n = n.merge(rec, on=["participant", "file_path"], how="left")
    n["to_onset_s"] = n.record_duration_s - n.event_time_s
    ii = n[n.condition.eq("ii")]
    for index in ("cpi", "csi"):
        for part in ("hr", "hrv"):
            column = f"{index}_{part}_component"
            n[f"{column}_zpart"] = (n[column] - n.participant.map(ii.groupby("participant")[column].mean())) \
                / n[f"{index}_ii_sd"]
    ii = n[n.condition.eq("ii")]
    pre = n[n.condition.eq("preict")].copy()
    pre["role"] = np.select([pre.to_onset_s <= 60, (pre.to_onset_s > 600) & (pre.to_onset_s <= 1200),
                             pre.to_onset_s <= 600], ["final", "baseline", "minute"], "early")
    correlations = {"cpi_z~mean_rr_s_z": ii[["cpi_z", "mean_rr_s_z"]].corr().iloc[0, 1],
                    "csi_z~mean_hr_bpm_z": ii[["csi_z", "mean_hr_bpm_z"]].corr().iloc[0, 1],
                    "cpi_z~rmssd_s_z": ii[["cpi_z", "rmssd_s_z"]].corr().iloc[0, 1],
                    "csi_z~cpi_z": ii[["csi_z", "cpi_z"]].corr().iloc[0, 1]}
    pd.Series(correlations, name="r_interictal").round(4).to_csv(results / "tables" / "index_correlations.csv")
    cols = ["mean_hr_bpm", "mean_hr_bpm_z", "rmssd_s", "rmssd_s_z", "sd1", "sd2", "cpi_z", "csi_z",
            "cpi_hr_component_zpart", "cpi_hrv_component_zpart", "csi_hr_component_zpart", "csi_hrv_component_zpart"]
    ii_means = ii.groupby(["participant", "group"])[cols].mean().assign(role="interictal").reset_index()
    own = pre[pre.group.isin(C.GROUPS) & (pre.event_type == pre.group)]
    pre_means = own.groupby(["participant", "group", "role"])[cols].mean().reset_index()
    allm = pd.concat([ii_means[ii_means.group.isin(C.GROUPS)], pre_means])
    summary = allm.groupby(["group", "role"])[cols].mean()
    # short column names can collide with short source identifiers in the leakage audit, so these are spelled out
    summary = summary.rename(columns={"sd1": "poincare_short_term_sd", "sd2": "poincare_long_term_sd"})
    summary["n_participants"] = allm.groupby(["group", "role"]).participant.nunique()
    summary.round(4).to_csv(results / "tables" / "autonomic_components_by_role.csv")
    wide = allm.pivot_table(index=["participant", "group"], columns="role", values="mean_hr_bpm").reset_index()
    rows = []
    for group in C.GROUPS:
        s = wide[wide.group == group]
        for label, column in (("baseline", "baseline"), ("final", "final")):
            x = (s[column] - s.interictal).dropna()
            rows.append({"group": group, "contrast": f"{label} minus interictal", "mean_bpm": x.mean(),
                         "median_bpm": x.median(), "n": len(x), "p_one_sample": stats.ttest_1samp(x, 0).pvalue})
    pd.DataFrame(rows).round(4).to_csv(results / "tables" / "raw_heart_rate_change.csv", index=False)
    own = own.copy()
    base = own[own.role.eq("baseline")].groupby("file_path").mean_hr_bpm.mean()
    own["hr_vs_baseline"] = own.mean_hr_bpm - own.file_path.map(base)
    own["to_onset_bin"] = pd.cut(own.to_onset_s, [0, 15, 30, 60, 120, 300, 600], include_lowest=True)
    own.groupby(["group", "to_onset_bin", "participant"], observed=True).hr_vs_baseline.mean() \
        .groupby(["group", "to_onset_bin"], observed=True).agg(["mean", "count"]).round(4) \
        .to_csv(results / "tables" / "heart_rate_last_minutes.csv")


def _rr_features(rr: np.ndarray) -> dict | None:
    if len(rr) < 20:
        return None
    d = np.diff(rr)
    ectopic = np.abs(d) / rr[:-1] > 0.2
    return dict(hr=60 / np.median(rr), rmssd=np.sqrt(np.mean(d ** 2)) * 1000, madsd=np.median(np.abs(d)) * 1000,
                ectopic_frac=np.mean(ectopic), rmssd_clean=np.sqrt(np.mean(d[~ectopic] ** 2)) * 1000)


def beat_to_beat(inputs: C.Inputs, results: Path) -> None:
    m = _recording_frame(inputs)
    m = m[m.condition.isin(["ii", "preict"])]
    rows, cache = [], {}
    for r in m.itertuples(index=False):
        sidecar = C.rr_sidecar(r.source_raw_fif)
        if sidecar not in cache:
            cache[sidecar] = (pd.to_numeric(pd.read_csv(sidecar).rpeak_time_s, errors="coerce").dropna()
                              .sort_values().to_numpy() if sidecar.exists() else None)
        peaks = cache[sidecar]
        if peaks is None:
            continue
        a, b = r.crop_start_seconds, r.crop_end_seconds
        t = peaks[(peaks >= a) & (peaks <= b)]
        rr, tr = np.diff(t), t[1:]
        ok = (rr > 60 / 140) & (rr < 60 / 35)
        segments = {"final": (b - 60, b), "baseline": (b - 1200, b - 600)} if r.condition == "preict" \
            else {"interictal": (a, b)}
        for role, (lo, hi) in segments.items():
            chunks = []
            for c0 in np.arange(lo, hi - 59, 60):          # 60-s chunks, so II and preictal share a time scale
                f = _rr_features(rr[ok & (tr > lo) & (tr <= hi) & (tr > c0) & (tr <= c0 + 60)])
                if f:
                    chunks.append(f)
            if chunks:
                rows.append(dict(participant=r.participant, group=r.group, event_type=r.event_type, role=role,
                                 **pd.DataFrame(chunks).mean().to_dict()))
    df = pd.DataFrame(rows)
    df = df[df.group.isin(C.GROUPS) & ((df.role == "interictal") | (df.event_type == df.group))]
    pm = df.groupby(["participant", "group", "role"]).mean(numeric_only=True).reset_index()
    pm.groupby(["group", "role"]).median(numeric_only=True).round(4) \
        .to_csv(results / "tables" / "beat_to_beat_medians.csv")
    wide = pm.pivot_table(index=["participant", "group"], columns="role").reset_index()
    out = []
    for group in ("ES", "FS"):
        s = wide[wide.group == group]
        for v in ("hr", "rmssd", "rmssd_clean", "madsd", "ectopic_frac"):
            x = (s[(v, "final")] - s[(v, "interictal")]).dropna()
            out.append({"group": group, "measure": v, "median_final_minus_ii": x.median(),
                        "mean_final_minus_ii": x.mean(), "n": len(x), "p_wilcoxon": stats.wilcoxon(x).pvalue})
    pd.DataFrame(out).round(4).to_csv(results / "tables" / "beat_to_beat_final_vs_interictal.csv", index=False)
