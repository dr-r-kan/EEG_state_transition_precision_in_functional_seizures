"""Figures for talks and the paper that are not made by the registered statistics.

* ``microstate_maps``      the four global microstate maps with their template labels and |r|;
* ``semiology``            hypomotor vs hypermotor functional seizures: trajectories over the 20 minutes, a mixed
                           model of level and slope, and the sample size a confirmatory comparison would need,
                           from the registered E1 effect sizes.
Both read only the de-identified release bundle and the registered results.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUTCOMES = {"js_excess_tensor": "Deviation (excess JS)", "log_kappa_tensor": "Precision (log kappa)",
            "csi_z": "Sympathetic index (CSI, z)", "cpi_z": "Parasympathetic index (CPI, z)"}
E1_NAMES = {"JS": "Deviation (excess JS)", "kappa": "Precision (log kappa)", "CSI": "Sympathetic index (CSI)",
            "CPI": "Parasympathetic index (CPI)"}


def microstate_maps(release_dir: Path, out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mne
    solution = release_dir / "microstate_solution"
    centres = pd.read_csv(solution / "global_centres.csv").pivot(index="channel", columns="state_label",
                                                                   values="value")
    labels = pd.read_csv(solution / "state_labels.csv").set_index("label").sort_index()
    info = mne.create_info(list(centres.index), 256, "eeg")
    info.set_montage("standard_1020", on_missing="ignore")
    fig, axes = plt.subplots(1, len(labels), figsize=(2.5 * len(labels), 3))
    for ax, (label, row) in zip(np.atleast_1d(axes), labels.iterrows()):
        mne.viz.plot_topomap(centres[label].values, info, axes=ax, show=False, contours=0, cmap="RdBu_r")
        ax.set_title(f"{label}  (|r| = {row.abs_r:.2f})", fontsize=9)
    fig.suptitle("Global microstate maps and their template labels (colour polarity is arbitrary)", fontsize=10)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def semiology(release_dir: Path, e1_table: Path, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import statsmodels.formula.api as smf
    from statsmodels.stats.power import TTestIndPower
    out_dir.mkdir(parents=True, exist_ok=True)
    w = pd.read_csv(release_dir / "windows.csv.gz")
    ev = pd.read_csv(release_dir / "events.csv")
    fs = ev[(ev.event_type == "FS") & ev.eligible_tensor.astype(bool) & ev.semiology.isin(["hypo", "hyper"])]
    pre = w[w.period.eq("preictal")].merge(fs[["recording_id", "semiology"]], on="recording_id")
    ii = w[w.period.eq("interictal")]
    ii_means = ii.groupby("participant_id")[list(OUTCOMES)].mean()
    for c in OUTCOMES:                                    # change from the participant's own interictal mean
        pre[c + "_d"] = pre[c] - pre.participant_id.map(ii_means[c])
    pre["t"] = -pre.window_end_min

    pm = pre.groupby(["participant_id", "semiology", "window_end_min"])[[c + "_d" for c in OUTCOMES]].mean() \
        .reset_index()
    traj = pm.drop(columns="participant_id").groupby(["semiology", "window_end_min"]).agg(["mean", "sem"])
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for ax, (c, name) in zip(axes.flat, OUTCOMES.items()):
        for sem, colour in (("hypo", "#3b6fb6"), ("hyper", "#c8553d")):
            d = traj.loc[sem][c + "_d"]
            x = -d.index.to_numpy()
            ax.plot(x, d["mean"], color=colour, label=f"{sem}motor")
            ax.fill_between(x, d["mean"] - 1.96 * d["sem"], d["mean"] + 1.96 * d["sem"], color=colour, alpha=.15)
        ax.axhline(0, color="grey", lw=.8)
        ax.axvline(-9.5, color="grey", lw=.6, ls=":")
        ax.set_title(name, fontsize=10)
    axes[0, 0].legend(frameon=False, fontsize=9)
    for ax in axes[1]:
        ax.set_xlabel("minutes before onset (0 = final minute)")
    fig.suptitle("Functional seizures: hypomotor vs hypermotor, change from each patient's interictal level\n"
                 "(mean of patient means, 95% CI; exploratory)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "hypo_vs_hyper_trajectories.png", dpi=200)
    plt.close(fig)

    rows = []
    for c in OUTCOMES:
        d = pre.dropna(subset=[c + "_d"]).copy()
        d["hyper"] = (d.semiology == "hyper").astype(int)
        model = smf.mixedlm(f"{c}_d ~ hyper * t", d, groups=d.participant_id, re_formula="1",
                            vc_formula={"rec": "0 + C(recording_id)"}).fit(method="lbfgs", reml=True)
        ci = model.conf_int()
        for term, label in (("hyper", "hyper minus hypo, level at final minute"),
                            ("hyper:t", "hyper minus hypo, slope per minute")):
            rows.append(dict(outcome=OUTCOMES[c], term=label, estimate=model.params[term], ci_low=ci.loc[term, 0],
                             ci_high=ci.loc[term, 1], p=model.pvalues[term]))
    pd.DataFrame(rows).to_csv(out_dir / "hypo_vs_hyper_mixed_model.csv", index=False)

    e1 = pd.read_csv(e1_table).set_index("outcome")
    power = TTestIndPower()
    rows = []
    for outcome, name in E1_NAMES.items():
        g = abs(float(e1.loc[outcome, "hedges_g"]))
        n_hypo, n_hyper = int(e1.loc[outcome, "n_hypo"]), int(e1.loc[outcome, "n_hyper"])
        for label, d in (("observed", g), ("shrunk by 1/3 (winner's curse)", g * 2 / 3)):
            for alpha, alpha_label in ((0.05, "0.05"), (0.0125, "0.0125 (4 outcomes, Bonferroni)")):
                rows.append(dict(outcome=name, effect_assumed=label, d=round(d, 3), alpha=alpha_label,
                                 n_per_group_80=int(np.ceil(power.solve_power(effect_size=d, alpha=alpha, power=0.8))),
                                 n_per_group_90=int(np.ceil(power.solve_power(effect_size=d, alpha=alpha, power=0.9))),
                                 current_n_hypo=n_hypo, current_n_hyper=n_hyper,
                                 current_power_observed=power.power(g, nobs1=n_hypo, ratio=n_hyper / n_hypo,
                                                                    alpha=0.05)))
    pd.DataFrame(rows).to_csv(out_dir / "hypo_vs_hyper_power.csv", index=False)
