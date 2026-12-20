"""Figures and the written summary of the exploratory hidden Markov model.  NOT part of the registered analysis."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLOURS = {"FS": "#D55E00", "ES": "#0072B2", "FS only": "#D55E00", "ES only": "#0072B2", "hypo": "#009E73", "hyper": "#CC79A7"}
PERIODS = ("interictal", "preictal", "postictal")
NOTE = "Exploratory; not preregistered"


def _save(fig, path: Path) -> None:
    fig.suptitle(NOTE, x=0.995, ha="right", fontsize=6, color="#555555")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _regimes(model: dict) -> list[str]:
    return [f"R{i + 1}" for i in range(len(model["params"]["pi0"]))]


def describe_regimes(model: dict, states: list[str]) -> pd.DataFrame:
    params, bin_s = model["params"], model["bin_s"]
    theta = np.array(params["theta"])
    mu = np.array(params["mu"]).reshape(len(params["pi0"]), -1)
    rows = []
    for s, name in enumerate(_regimes(model)):
        off = theta[s][~np.eye(len(states), dtype=bool)]
        i, j = np.unravel_index(np.argmax(np.abs(np.where(np.eye(len(states), dtype=bool), 0, theta[s]))), theta[s].shape)
        rows.append({"regime": name, "switching_rate_ratio": float(np.exp(mu[s, 0])) if mu.shape[1] else np.nan,
                     "expected_dwell_s": params["phases"] / (1 - params["stay"][s]) * bin_s,
                     "tilt_rms": float(np.sqrt(np.mean(off ** 2))),
                     "largest_tilt": f"{states[i]}->{states[j]} {theta[s][i, j]:+.2f}"})
    return pd.DataFrame(rows)


def figure_selection(selection: pd.DataFrame, model: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
    for axis, column, subset, label in (
            (axes[0], "n_regimes", selection[selection.phases == 1], "number of regimes (ordinary HMM)"),
            (axes[1], "phases", selection[selection.n_regimes == model["n_regimes"]], f"dwell phases at {model['n_regimes']} regimes")):
        stats = subset.groupby(column).score.agg(["mean", "sem"])
        axis.errorbar(stats.index, stats["mean"], yerr=stats["sem"], marker="o", color="#333333", capsize=3)
        axis.axvline(model[column], color="#999999", ls=":", lw=1)
        axis.set_xlabel(label)
        axis.set_xticks(list(stats.index))
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("held-out log likelihood per bin")
    _save(fig, path)


def figure_regimes(model: dict, states: list[str], description: pd.DataFrame, path: Path) -> None:
    theta = np.array(model["params"]["theta"])
    names = _regimes(model)
    limit = max(0.05, float(np.abs(theta).max()))
    fig, axes = plt.subplots(1, len(names), figsize=(2.6 * len(names) + 0.6, 3.1), layout="constrained", squeeze=False)
    for s, axis in enumerate(axes[0]):
        shown = np.where(np.eye(len(states), dtype=bool), np.nan, theta[s])
        image = axis.imshow(shown, cmap="RdBu_r", vmin=-limit, vmax=limit)
        axis.set_xticks(range(len(states)), states)
        axis.set_yticks(range(len(states)), states)
        row = description.iloc[s]
        axis.set_title(f"{names[s]}: rate x{row.switching_rate_ratio:.2f}, dwell {row.expected_dwell_s / 60:.1f} min", fontsize=8)
        axis.set_xlabel("to")
        if s == 0:
            axis.set_ylabel("from")
    fig.colorbar(image, ax=axes[0].tolist(), shrink=0.8, label="tilt of the interictal grammar (log odds)")
    _save(fig, path)


def _mean_ci(values: pd.Series) -> tuple[float, float]:
    values = values.dropna()
    if len(values) < 2:
        return (float(values.mean()) if len(values) else np.nan, np.nan)
    from scipy import stats
    return float(values.mean()), float(stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))


def figure_occupancy(occupancy: pd.DataFrame, names: list[str], path: Path) -> None:
    fig, axes = plt.subplots(1, len(names), figsize=(2.6 * len(names) + 0.4, 3.1), layout="constrained", squeeze=False, sharey=True)
    for axis, regime in zip(axes[0], names):
        for offset, group in ((-0.08, "FS"), (0.08, "ES")):
            block = occupancy[occupancy.group == group]
            stats = [_mean_ci(block[regime][block.period == period]) for period in PERIODS]
            axis.errorbar(np.arange(3) + offset, [m for m, _ in stats], yerr=[h for _, h in stats], marker="o", capsize=3,
                          color=COLOURS[group], label=f"{group} only")
        axis.set_xticks(range(3), PERIODS, fontsize=8)
        axis.set_title(regime, fontsize=9)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("share of time (participant mean, 95% CI)")
    axes[0][0].legend(frameon=False, fontsize=8)
    _save(fig, path)


def figure_timecourse(timecourse: pd.DataFrame, occupancy: pd.DataFrame, names: list[str], path: Path) -> None:
    fig, axes = plt.subplots(len(names), 1, figsize=(8, 1.9 * len(names) + 0.6), layout="constrained", squeeze=False, sharex=True)
    for axis, regime in zip(axes[:, 0], names):
        for cohort in ("FS only", "ES only"):
            block = timecourse[(timecourse.cohort == cohort) & (timecourse.regime == regime)]
            for period in ("preictal", "postictal"):
                part = block[block.period == period].sort_values("minute")
                x = part.minute + (0.5 if period == "preictal" else -0.5)
                axis.plot(x, part["mean"], color=COLOURS[cohort], lw=1.8, label=cohort if period == "preictal" else None)
                axis.fill_between(x, part["mean"] - part.se, part["mean"] + part.se, color=COLOURS[cohort], alpha=0.2, lw=0)
            level = occupancy[(occupancy.group == cohort.split()[0]) & (occupancy.period == "interictal")][regime].mean()
            axis.axhline(level, color=COLOURS[cohort], ls="--", lw=0.8)
        axis.axvspan(-0.25, 0.25, color="#BBBBBB")
        axis.set_ylabel(f"{regime} share", fontsize=8)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8, ncols=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    axes[-1, 0].set_xlabel("minutes before seizure onset (negative) and after seizure end (positive); dashed = interictal level")
    _save(fig, path)


def figure_semiology(by_participant: pd.DataFrame, names: list[str], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.1), layout="constrained", sharey=True)
    for axis, event_type in zip(axes, ("FS", "ES")):
        block = by_participant[by_participant.event_type == event_type]
        ticks, labels = [], []
        for r, regime in enumerate(names):
            for p, period in enumerate(("preictal", "postictal")):
                x = r * 2.6 + p
                ticks.append(x)
                labels.append(f"{regime}\n{period[:4]}")
                for offset, kind in ((-0.15, "hypo"), (0.15, "hyper")):
                    mean, half = _mean_ci(block[regime][(block.period == period) & (block.semiology == kind)])
                    axis.errorbar(x + offset, mean, yerr=half, marker="o", capsize=2, color=COLOURS[kind],
                                  label=kind if (r, p) == (0, 0) else None)
        axis.set_xticks(ticks, labels, fontsize=7)
        axis.set_title(f"{event_type} seizures: hypomotor vs hypermotor", fontsize=9)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("share of time (participant mean, 95% CI)")
    axes[0].legend(frameon=False, fontsize=8)
    _save(fig, path)


def _fmt(value) -> str:
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return ""
        return f"{value:.3g}" if abs(value) < 1e-3 or abs(value) >= 1e4 else f"{value:.3f}".rstrip("0").rstrip(".")
    return str(value)


def markdown_table(table: pd.DataFrame, columns: list[str] | None = None) -> str:
    table = table if columns is None else table[[c for c in columns if c in table]]
    lines = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    lines += ["| " + " | ".join(_fmt(v) for v in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join(lines)


def write(results: Path, tables: dict[str, pd.DataFrame], selection: pd.DataFrame, context: dict) -> None:
    model, states = context["model"], context["states"]
    names = _regimes(model)
    figures = results / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    description = describe_regimes(model, states)
    description.to_csv(results / "tables" / "regime_description.csv", index=False)
    theta = np.array(model["params"]["theta"])
    pd.DataFrame([{"regime": names[s], "from_state": states[i], "to_state": states[j], "tilt": theta[s, i, j]}
                  for s in range(len(names)) for i in range(len(states)) for j in range(len(states)) if i != j]
                 ).to_csv(results / "tables" / "regime_tilts.csv", index=False)
    (results / "model.json").write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    occupancy = tables["occupancy_by_participant"]
    figure_selection(selection, model, figures / "model_selection.png")
    figure_regimes(model, states, description, figures / "regimes.png")
    figure_occupancy(occupancy, names, figures / "occupancy_by_period.png")
    figure_timecourse(tables["timecourse"], occupancy, names, figures / "timecourse.png")
    figure_semiology(tables["semiology_by_participant"], names, figures / "semiology.png")

    test_columns = ["estimate", "ci_low", "ci_high", "t", "df", "p", "p_holm", "hedges_g", "p_mannwhitney", "p_wilcoxon"]
    cv = selection.groupby(["n_regimes", "phases"]).score.agg(["mean", "sem"]).reset_index()
    sample = context["sample"]
    lines = [
        "# Hidden Markov model of microstate transition regimes", "", HEADER_TEXT, "",
        "## Model", "",
        f"* Bins of {model['bin_s']:.0f} s. Each bin: counts of microstate changes between the {len(states)} states "
        f"({', '.join(states)}) and the log switching rate relative to the participant's interictal rate.",
        "* A regime tilts the participant's own interictal grammar (multinomial logit offset); a tilt of 0 is the "
        "interictal pattern. An interictal bin is left out of its own reference.",
        "* CSI and CPI are not in the model; they are compared with the regimes afterwards.",
        f"* Chosen by participant-wise {context['model']['folds']}-fold cross-validation: {model['n_regimes']} regimes, "
        f"{model['phases']} dwell phase(s) ({'ordinary HMM' if model['phases'] == 1 else 'hidden semi-Markov model'}). "
        "Number of regimes: elbow of the held-out log likelihood (the rule the registered pipeline uses for the number "
        "of microstates). Dwell model: smallest within one standard error of the best.",
        "* The plan was a one-standard-error rule for the number of regimes as well. On a dry run without the postictal "
        "data the held-out likelihood rose with every added regime and that rule returned the largest candidate, so it "
        "was replaced by the elbow rule before any clinical link was examined.",
        f"* Final fit: best of {len(model['start_logliks'])} random starts; converged = {model['converged']}. "
        f"A grammar-only model (no switching-rate feature) assigns the same regime to "
        f"{100 * context['agreement_grammar_only']:.0f}% of bins.",
        "", "## Sample", "",
        markdown_table(pd.DataFrame([{"period": p, **sample[p]} for p in PERIODS])), "",
    ]
    if context.get("postictal_prepare"):
        post = context["postictal_prepare"]
        lines += [f"Postictal segments: {post['postictal_segments']} in the keyfile, {post['usable']} usable after the "
                  f"registered segment quality rule (limit {post['interpolation_limit']}); exclusions {post['exclusions']}.", ""]
    lines += [
        "## Model selection (held-out log likelihood per bin)", "", markdown_table(cv), "",
        "![model selection](figures/model_selection.png)", "",
        "## Regimes", "", markdown_table(description), "", "![regimes](figures/regimes.png)", "",
        "## Share of time by clinical state", "", "![occupancy](figures/occupancy_by_period.png)", "",
        "FS-only versus ES-only participants (Welch; Holm across all rows):", "",
        markdown_table(tables["group_tests"], ["measure", "regime", "n_fs", "n_es", "mean_fs", "mean_es", *test_columns]), "",
        "Within-participant contrasts between periods (one-sample t; Holm across all rows):", "",
        markdown_table(tables["period_tests"], ["group", "contrast", "regime", "n", "mean", "ci_low", "ci_high", "p", "p_holm",
                                                "hedges_g", "p_wilcoxon"]), "",
        *_reference_checks(tables),
        "## Time course around the seizure", "", "![time course](figures/timecourse.png)", "",
        "Slopes of the regime shares within the 20 minutes before onset and after the end (per minute):", "",
        markdown_table(tables["trend_tests"]), "",
        "## Semiology", "", "![semiology](figures/semiology.png)", "",
        "Participants whose seizures of the given type are all hypomotor versus all hypermotor (Welch):", "",
        markdown_table(tables["semiology_tests"], ["event_type", "period", "regime", "n_hypo", "n_hyper", "n_mixed_excluded",
                                                   "mean_hypo", "mean_hyper", "estimate", "ci_low", "ci_high", "p", "hedges_g",
                                                   "p_mannwhitney"]), "",
        "## Participants with both seizure types (functional minus epileptic seizures)", "",
        markdown_table(tables["dd_paired_tests"], ["period", "regime", "n", "mean", "ci_low", "ci_high", "p", "hedges_g", "p_wilcoxon"]), "",
        "## Cardiac indices by regime (not part of the model)", "",
        f"Difference from {names[0]} in the participant's posterior-weighted mean (z relative to interictal):", "",
        markdown_table(tables["autonomic_tests"], ["period", "index", "regime", "mean_in_regime", "mean_in_reference", "n", "mean",
                                                   "ci_low", "ci_high", "p", "hedges_g", "p_wilcoxon"]), "",
        "## Regime switches per minute", "",
        markdown_table(tables["switching_tests"], ["period", "n_fs", "n_es", "mean_fs", "mean_es", "estimate", "ci_low", "ci_high",
                                                   "p", "hedges_g", "p_mannwhitney"]), "",
        "## Limits", "",
        "* Exploratory and unregistered; many tests, read the pattern rather than single p-values.",
        "* The reference grammar comes from the interictal recordings, so interictal bins are close to it by "
        "construction; preictal and postictal data come from other recordings, and much of their distance from the "
        "reference is recording-to-recording variation rather than seizure-related change (see the checks on the "
        "interictal reference). The interictal versus peri-ictal contrasts in the main tables overstate the change.",
        "* FS-only participants have less interictal data than ES-only participants, and the control with another "
        "recording as reference is possible in very few FS-only participants.",
        "* Postictal EEG is the least clean data in the study (movement, slowing after epileptic seizures); the same "
        "interpolation rule was applied, but no rule was registered for these segments.",
        "* Regime shares sum to one, so the tests for different regimes are not independent.", "",
    ]
    (results / "hmm_report.md").write_text("\n".join(lines), encoding="utf-8")


def _reference_checks(tables: dict[str, pd.DataFrame]) -> list[str]:
    if "control_other_recording_tests" not in tables:
        return []
    return [
        "## Checks on the interictal reference", "",
        "**Other-recording reference.** In participants with at least two usable interictal recordings, every recording "
        "(interictal, preictal or postictal) was decoded with the fitted model against each other single interictal "
        "recording. Interictal and peri-ictal recordings are then treated alike. `mean` is the change in share under this "
        "control; `mean_main_analysis` is the change for the same participants in the main analysis above.", "",
        markdown_table(tables["control_other_recording_tests"]), "",
        "**Amount of reference data.** Interictal data per participant:", "",
        markdown_table(tables["reference_size_by_group"]), "",
        "FS-only minus ES-only, without and with the log number of reference transitions as a covariate:", "",
        markdown_table(tables["reference_size_tests"]), "",
    ]


HEADER_TEXT = ("**Exploratory analysis. Not preregistered.** p-values are unadjusted unless a Holm column is given, and "
               "none is used for inference.")
