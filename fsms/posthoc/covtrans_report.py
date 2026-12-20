"""EXPLORATORY: runs the frozen covariate-transition group tests and robustness checks, writes tables and figures.

Everything here follows ``docs/covtrans_prespec.json``; see :mod:`fsms.posthoc.covtrans_test` for the pieces.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import common as C  # noqa: E402
from . import covtrans_test as T  # noqa: E402
from .covtrans_select import covariate_columns  # noqa: E402

NAMES = ["A", "B", "C", "F"]
COLOURS = {"FS": "#D55E00", "ES": "#0072B2"}
NOTE = "Exploratory; not preregistered"


def _events(js: pd.DataFrame) -> dict[str, list[str]]:
    return js.groupby("participant_id").recording_id.apply(list).to_dict()


def _merge_events(*tables) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for t in tables:
        for k, v in _events(t).items():
            out[k] = sorted(set(out.get(k, [])) | set(v))
    return out


def run(inputs: C.Inputs, spec: dict, transitions: Path, out: Path, workers: int) -> None:
    m = spec["model"]
    lam_b = m["lam_b"] if m["lam_b"] is not None else m["lam_b_added_covariates"]
    base = {"base": m["base_covariates"], "phase": m["phase"], "lag": m["lag_s"], "lam_a": m["lam_a"],
            "lam_b": lam_b}
    paths = sorted(str(p) for p in transitions.glob("*.npz"))
    tables = out / "tables"
    figs = out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    js_wake, _ = T.eligible(inputs.work / "state_data" / "wake.pkl")
    js_all, _ = T.eligible(inputs.work / "state_data" / "all.pkl")
    bio = inputs.results / "biomarker"
    kl_wake = pd.read_csv(bio / "ai_wake_participant_features.csv")
    kl_all = pd.read_csv(bio / "ai_all_participant_features.csv")
    results, paired_all, counts = [], [], {}

    def tests(pt, name, comparators=None):
        r, p = T.group_tests(pt, name, comparators)
        results.append(r)
        paired_all.append(p)
        counts[name] = {"FS": int(pt.y.sum()), "ES": int((1 - pt.y).sum())}
        pt.to_csv(tables / f"participants_{name}.csv", index=False)

    # ---- waking analyses
    wake_opts = {**base, "ref_mode": "wake", "sleep": False}
    wake = T.run_scoring(paths, wake_opts, _merge_events(js_wake), workers)
    wake["seizures"].to_csv(tables / "seizures_wake.csv", index=False)
    set_a = set(kl_wake.participant_id)
    tests(T.participant_table(wake["seizures"], js_wake, 2, set_a), "wake_biomarker", kl_wake)
    tests(T.participant_table(wake["seizures"], js_wake, 1), "wake_strict")
    cols = covariate_columns(m["base_covariates"], m["phase"], m["lag_s"])
    if cols:
        T.slope_tables(wake, set_a, cols, NAMES).to_csv(tables / "coupling_slopes_wake_biomarker.csv", index=False)
    # descriptive brain-heart coupling model (HR + vagal level), secondary
    dm = m["descriptive_coupling_model"]
    desc_opts = {"base": dm["base_covariates"], "phase": False, "lag": 0, "lam_a": dm["lam_a"], "lam_b": dm["lam_b"],
                 "ref_mode": "wake", "sleep": False}
    desc = T.run_scoring(paths, desc_opts, _merge_events(js_wake), workers)
    desc["seizures"].to_csv(tables / "seizures_wake_descriptive_coupling_model.csv", index=False)
    desc_cols = covariate_columns(dm["base_covariates"], False, 0)
    T.slope_tables(desc, set_a, desc_cols, NAMES).to_csv(tables / "coupling_slopes_descriptive_wake_biomarker.csv",
                                                         index=False)
    tests(T.participant_table(desc["seizures"], js_wake, 2, set_a), "wake_biomarker_descriptive_coupling_model",
          kl_wake)

    # ---- all patients, sleep probability as a covariate
    all_opts = {**base, "ref_mode": "all", "sleep": True}
    every = T.run_scoring(paths, all_opts, _merge_events(js_all), workers)
    every["seizures"].to_csv(tables / "seizures_all.csv", index=False)
    tests(T.participant_table(every["seizures"], js_all, 2), "all_sleep_covariate", kl_all)
    for stratum in ("wake", "uncertain", "sleep"):
        sz = every["seizures"][every["seizures"].stratum == stratum]
        pt = T.participant_table(sz, js_all, 2)
        if min(pt.y.sum(), (1 - pt.y).sum()) >= 5:
            tests(pt, f"all_stratum_{stratum}")
        else:
            counts[f"all_stratum_{stratum}"] = {"FS": int(pt.y.sum()), "ES": int((1 - pt.y).sum()),
                                                "note": "too few for a test"}

    # ---- robustness (ii) equal 10-minute references, (iii) cardiac artefact
    eq = T.run_scoring(paths, {**wake_opts, "ref_minutes": 10}, _merge_events(js_wake), workers)
    tests(T.participant_table(eq["seizures"], js_wake, 2, set_a), "wake_biomarker_equal_10min_reference", kl_wake)
    art_opts = {**wake_opts, "phase": True, "exclude_r_s": 0.1, "lam_b": m["lam_b_added_covariates"]
                if not cols else lam_b}
    art = T.run_scoring(paths, art_opts, _merge_events(js_wake), workers)
    tests(T.participant_table(art["seizures"], js_wake, 2, set_a), "wake_biomarker_cardiac_artefact_check", kl_wake)
    art_cols = covariate_columns(m["base_covariates"], True, m["lag_s"])
    parts = [T.slope_tables(art, set_a, art_cols, NAMES).assign(run="chosen model + phase, no transitions within "
                                                                     "100 ms of an R peak")]
    if cols:
        parts.append(T.slope_tables(wake, set_a, cols, NAMES).assign(run="chosen model"))
    art_desc = T.run_scoring(paths, {**desc_opts, "phase": True, "exclude_r_s": 0.1}, _merge_events(js_wake), workers)
    parts.append(T.slope_tables(desc, set_a, desc_cols, NAMES).assign(run="descriptive HR + vagal model"))
    parts.append(T.slope_tables(art_desc, set_a, covariate_columns(dm["base_covariates"], True, 0), NAMES)
                 .assign(run="descriptive HR + vagal model + phase, no transitions within 100 ms of an R peak"))
    both = pd.concat(parts)
    both[both.transition.str.contains("A")].to_csv(tables / "artefact_check_slopes_involving_A.csv", index=False)

    # ---- robustness (i) reference-length stress test (label-free; all participants with waking interictal data)
    null_draws = int(inputs.config.analysis()["null_draws"])
    with ProcessPoolExecutor(workers) as pool:
        stress = pd.DataFrame([r for rows in pool.map(T.stress_participant,
                                                      [(p, wake_opts, wake["prior"], null_draws) for p in paths],
                                                      chunksize=2) for r in rows])
    stress.to_csv(tables / "stress_test_by_participant.csv", index=False)
    stress_summary(stress).to_csv(tables / "stress_test_summary.csv", index=False)

    res = pd.concat(results, ignore_index=True)
    res.to_csv(tables / "group_tests.csv", index=False)
    pd.concat(paired_all, ignore_index=True).to_csv(tables / "paired_auc_differences.csv", index=False)
    (tables / "sample_sizes.json").write_text(json.dumps({**counts, "prior_units_wake": wake["n_prior_units"],
                                                          "prior_units_all": every["n_prior_units"],
                                                          "wake_reference_minutes_median":
                                                              float(np.median(wake["ref_minutes"]))}, indent=2))
    figures(out, stress, tables)


def stress_summary(stress: pd.DataFrame) -> pd.DataFrame:
    cols = ["old_excess_jsd", "deviation_kl", "deviation_kl_excess", "surprise_z"]
    full = stress.groupby("participant_id").ref_minutes.nunique()
    complete = stress[stress.participant_id.isin(full[full == len(T.STRESS_LENGTHS)].index)]
    rows = []
    for name, frame in (("all available", stress), ("participants with every length", complete)):
        for L, g in frame.groupby("ref_minutes"):
            row = {"sample": name, "ref_minutes": L, "n": len(g)}
            for c in cols:
                row[f"{c}_mean"] = g[c].mean()
                row[f"{c}_sd"] = g[c].std()
            rows.append(row)
    out = pd.DataFrame(rows)
    # ratio of the 5-minute to the 15-minute mean within the complete sample, in SD units of the 15-minute values
    return out


def figures(out: Path, stress: pd.DataFrame, tables: Path) -> None:
    figs = out / "figures"
    # deviation vs reference length
    full = stress.groupby("participant_id").ref_minutes.nunique()
    s = stress[stress.participant_id.isin(full[full == len(T.STRESS_LENGTHS)].index)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, (col, title) in zip(axes, [("old_excess_jsd", "Registered excess JSD"),
                                       ("deviation_kl", "New deviation (raw)"),
                                       ("deviation_kl_excess", "New deviation (calibrated)")]):
        g = s.groupby("ref_minutes")[col]
        mean, se = g.mean(), g.std() / np.sqrt(g.count())
        ax.errorbar(mean.index, mean.values, yerr=1.96 * se.values, marker="o", color="k")
        ax.axhline(0, color="grey", lw=0.8, ls="--")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("reference length (waking minutes)")
    axes[0].set_ylabel("score on held-out interictal\n(true deviation = 0)")
    fig.suptitle(f"{NOTE}. n = {s.participant_id.nunique()} participants", fontsize=7, x=0.99, ha="right")
    fig.tight_layout()
    fig.savefig(figs / "deviation_vs_reference_length.png", dpi=200)
    plt.close(fig)
    # FS vs ES distributions (waking biomarker set)
    pt = pd.read_csv(tables / "participants_wake_biomarker.csv")
    show = ["deviation_kl_excess", "surprise_z", "coupling_gain", "JS"]
    fig, axes = plt.subplots(1, len(show), figsize=(11, 3.2))
    rng = np.random.default_rng(0)
    for ax, col in zip(axes, show):
        for k, g in enumerate(("FS", "ES")):
            v = pt.loc[pt.group == g, col].dropna()
            ax.boxplot(v, positions=[k], widths=0.5, showfliers=False)
            ax.scatter(k + rng.uniform(-0.15, 0.15, len(v)), v, s=8, color=COLOURS[g], alpha=0.7)
        ax.set_xticks([0, 1], ["FS", "ES"])
        ax.set_title(col if col != "JS" else "registered matrix JS change", fontsize=8)
    fig.suptitle(f"{NOTE}. Waking biomarker set, one point per participant", fontsize=7, x=0.99, ha="right")
    fig.tight_layout()
    fig.savefig(figs / "fs_vs_es_wake_biomarker.png", dpi=200)
    plt.close(fig)


def model_choice_figure(summary_csv: Path, out_png: Path) -> None:
    t = pd.read_csv(summary_csv).sort_values("mean_ll_per_transition", ascending=False) \
        .drop_duplicates("model").sort_values("mean_ll_per_transition")
    m0 = t[t.model == "M0"].mean_ll_per_transition.max()
    fig, ax = plt.subplots(figsize=(7, 0.25 * len(t) + 1))
    gain = 1000 * (t.mean_ll_per_transition - m0)
    ax.barh(t.model, gain, xerr=1000 * t.se_diff_vs_best, color=["#999999" if s in ("M1", "Mreg") else "#0072B2"
                                                                 for s in t.set])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("held-out log-likelihood per 1000 transitions\nrelative to M0 (pooled matrix); bars = 1 SE vs best")
    ax.tick_params(axis="y", labelsize=7)
    fig.suptitle(f"{NOTE}. Waking interictal, blocked CV, best prior per model", fontsize=7, x=0.99, ha="right")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
