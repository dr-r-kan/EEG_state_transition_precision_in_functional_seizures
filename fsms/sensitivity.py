"""Sensitivity analysis: do the statistics hold without seizures that had much interpolated EEG?

NOT part of the preregistered analysis.  The registered statistics are untouched; this module reads the finished
release bundle and the preprocessing QC records, builds a *separate* copy of the bundle in which every seizure whose
recording exceeded an interpolation limit is ineligible, and runs the unchanged statistics on that copy.  Its outputs
live under ``<run_root>/sensitivity/<name>/`` and are compared, test by test, with the registered results.

Interpolation of a seizure
    The preictal recording (20 minutes before onset) overlaps one or more PyPREP chunks; each chunk records the
    fraction of its EEG channels that was interpolated.  With ``statistic = "max"`` (default, the same quantity the
    registered segment rule uses) a seizure's value is the largest fraction over the overlapping chunks;
    ``"mean"`` is the overlap-weighted mean.  A seizure with an overlapping chunk whose fraction is unknown is
    excluded too (it cannot be shown to be at or below the limit).  Interictal recordings, and therefore every
    participant's reference grammar, are unchanged; participants left without an eligible seizure drop out.

Idempotent: the analysis is a ledger entry keyed by the inputs (release bundle, manifest, QC records, code,
limit, statistic) and is skipped while they are unchanged.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from . import checkpoint as cp
from .atomic import atomic_write_json, fingerprint, sha256_file
from .eligibility import REPRESENTATIONS
from .ledger import Ledger
from .windows import normalise_path

REASON = "interpolation_above_limit"
HEADLINE_FAMILIES = ("A1 interaction", "A1 group at final minute", "A2 change test", "A3 time x group", "A4 logistic (LR)")


class SensitivityError(RuntimeError):
    pass


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return min(a1, b1) - max(a0, b0)


def event_interpolation(manifest: pd.DataFrame, qc_dir: Path, statistic: str = "max") -> pd.DataFrame:
    """One row per preictal manifest row: ``file_path``, ``fraction`` (NaN if unknown), ``n_chunks``, ``unknown``."""
    if statistic not in ("max", "mean"):
        raise SensitivityError(f"statistic must be 'max' or 'mean', not {statistic!r}")
    rows = []
    cache: dict[str, list[dict]] = {}
    for row in manifest[manifest.condition == "preict"].itertuples(index=False):
        base = f"{row.participant}_snips"
        if base not in cache:
            path = Path(qc_dir) / f"{base}.json"
            if not path.is_file():
                raise SensitivityError(f"No preprocessing QC record for {base}")
            record = json.loads(path.read_text(encoding="utf-8"))
            cache[base] = ((record.get("qc") or record).get("pyprep") or {}).get("chunks") or []
        start, end = float(row.crop_start_seconds), float(row.crop_end_seconds)
        fractions, weights, unknown, n = [], [], False, 0
        for chunk in cache[base]:
            c0, c1 = chunk.get("start_s"), chunk.get("end_s")
            if c0 is not None and c1 is not None:
                weight = _overlap(start, end, float(c0), float(c1))
                if weight <= 1e-6:
                    continue
            else:
                weight = end - start                        # bounds unknown: the chunk is taken to cover the segment
            n += 1
            value = chunk.get("interpolated_fraction")
            if value is None:
                unknown = True
            else:
                fractions.append(float(value))
                weights.append(weight)
        if n == 0:
            unknown = True
        if not fractions:
            fraction = np.nan
        elif statistic == "max":
            fraction = max(fractions)
        else:
            fraction = float(np.average(fractions, weights=weights))
        rows.append({"file_path": row.file_path, "participant": row.participant, "fraction": fraction,
                     "n_chunks": n, "unknown": unknown})
    return pd.DataFrame(rows, columns=["file_path", "participant", "fraction", "n_chunks", "unknown"])


def recordings_to_drop(interpolation: pd.DataFrame, private_dir: Path, limit: float) -> set[str]:
    """Pseudonymised recording ids of seizures above ``limit`` (or with an unknown fraction)."""
    key = pd.read_csv(Path(private_dir) / "pseudonym_key.csv", dtype=str)
    key = key[key.kind == "recording"]
    pseudonym_of = dict(zip(normalise_path(key.source), key.pseudonym))
    bad = interpolation[(interpolation.fraction > limit) | interpolation.unknown]
    # a seizure absent from the key was not in the release bundle at all (excluded earlier by QC): nothing to drop
    return {pseudonym_of[p] for p in normalise_path(bad.file_path) if p in pseudonym_of}


def filtered_bundle(release_dir: Path, target_dir: Path, drop: set[str]) -> dict:
    """Copy the release bundle with the ``drop`` seizures made ineligible; return counts of what was removed."""
    release_dir, target_dir = Path(release_dir), Path(target_dir)
    shutil.rmtree(target_dir, ignore_errors=True)
    target_dir.mkdir(parents=True)
    for source in release_dir.iterdir():
        if source.name in {"MANIFEST.json", cp.CHECKPOINT_NAME}:
            continue
        if source.is_dir():
            shutil.copytree(source, target_dir / source.name)
        else:
            shutil.copy2(source, target_dir / source.name)
    events = pd.read_csv(release_dir / "events.csv", keep_default_na=False)
    participants = pd.read_csv(release_dir / "participants.csv", keep_default_na=False)
    removed = {}
    for name in REPRESENTATIONS:
        flag, reason = f"eligible_{name}", f"exclusion_reason_{name}"
        eligible = events[flag].astype(str).str.lower().eq("true")
        hit = eligible & events.recording_id.isin(drop)
        events.loc[hit, flag] = False
        events.loc[hit, reason] = REASON
        events[flag] = events[flag].astype(str).str.lower().eq("true")
        removed[name] = {"seizures": {t: int((hit & (events.event_type == t)).sum()) for t in ("FS", "ES")},
                         "seizures_by_group": {g: int((hit & (events.group == g)).sum()) for g in ("FS", "ES", "DD")}}
        count = events.groupby("participant_id")[flag].sum()
        was = participants[flag].astype(str).str.lower().eq("true")
        participants[f"n_eligible_events_{name}"] = participants.participant_id.map(count).fillna(0).astype(int)
        lost = was & (participants[f"n_eligible_events_{name}"] == 0)
        participants.loc[lost, flag] = False
        participants.loc[lost, reason] = "no_eligible_seizure"
        participants[flag] = participants[flag].astype(str).str.lower().eq("true")
        removed[name]["participants_lost_by_group"] = {g: int((lost & (participants.group == g)).sum())
                                                       for g in ("FS", "ES", "DD")}
    events.to_csv(target_dir / "events.csv", index=False, float_format="%.8g")
    participants.to_csv(target_dir / "participants.csv", index=False)
    return removed


# ------------------------------------------------------------------------------ comparison
def _first(frame: pd.DataFrame, **where) -> pd.Series | None:
    mask = pd.Series(True, index=frame.index)
    for column, value in where.items():
        if column not in frame:
            return None
        mask &= frame[column] == value
    return frame[mask].iloc[0] if mask.any() else None


def compare(primary: Path, sensitivity: Path, alpha: float = 0.05) -> pd.DataFrame:
    """Headline tests of the registered run next to the same tests on the filtered bundle."""
    rows = []
    for rep in REPRESENTATIONS:
        def load(root: Path, table: str) -> pd.DataFrame:
            return pd.read_csv(Path(root) / rep / "tables" / f"{table}.csv")

        def add(family, label, a, b, estimate, p_adj, n):
            if a is None or b is None:
                return
            rows.append({"representation": rep, "family": family, "test": label,
                         "n_primary": n(a), "n_sensitivity": n(b),
                         "estimate_primary": a[estimate], "estimate_sensitivity": b[estimate],
                         "p_holm_primary": a[p_adj], "p_holm_sensitivity": b[p_adj]})

        n_groups = lambda r: int(r["n_fs"] + r["n_es"])
        for outcome in ("JS", "kappa", "CSI", "CPI"):
            add("A1 interaction", outcome,
                _first(load(primary, "a1_omnibus"), outcome=outcome, effect="interaction"),
                _first(load(sensitivity, "a1_omnibus"), outcome=outcome, effect="interaction"), "estimate", "p_holm", n_groups)
            add("A1 group at final minute", outcome,
                _first(load(primary, "a1_posthoc"), outcome=outcome, effect="group_at_final_minute"),
                _first(load(sensitivity, "a1_posthoc"), outcome=outcome, effect="group_at_final_minute"), "estimate",
                "p_holm_all", n_groups)
            add("A2 change test", outcome,
                _first(load(primary, "a2_between_groups"), outcome=outcome),
                _first(load(sensitivity, "a2_between_groups"), outcome=outcome), "estimate", "p_holm", n_groups)
        for outcome in ("JS", "kappa"):
            add("A3 time x group", outcome,
                _first(load(primary, "a3_fixed_effects"), outcome=outcome, term="t:group_FS"),
                _first(load(sensitivity, "a3_fixed_effects"), outcome=outcome, term="t:group_FS"), "estimate",
                "p_holm_outcomes", lambda r: np.nan)
        for model in ("M_JS", "M_a", "M_L"):
            a4 = lambda root: _first(load(root, "a4_models"), analysis="primary", change_reference="baseline_block",
                                     model=model)
            add("A4 logistic (LR)", model, a4(primary), a4(sensitivity), "lr_chi2", "p_holm_lr",
                lambda r: int(r["n"]))
    table = pd.DataFrame(rows)
    table["significant_primary"] = table.p_holm_primary < alpha
    table["significant_sensitivity"] = table.p_holm_sensitivity < alpha
    table["same_conclusion"] = table.significant_primary == table.significant_sensitivity
    return table


def render(table: pd.DataFrame, report: dict, limit: float, statistic: str) -> str:
    lines = [f"# Sensitivity analysis: seizures with more than {limit:.0%} interpolated EEG excluded",
             "", "Not preregistered; unadjusted for the choice of limit; not used for inference. "
             f"Interpolation of a seizure = {statistic} over the overlapping PyPREP chunks.", ""]
    for name, info in report["removed"].items():
        lines.append(f"* {name}: {info['seizures']['FS']} FS-type and {info['seizures']['ES']} ES-type seizures removed "
                     f"(by group {info['seizures_by_group']}); participants lost {info['participants_lost_by_group']}.")
    lines += ["", "| representation | test | outcome | n (primary) | n (sensitivity) | estimate primary | "
              "estimate sensitivity | p_holm primary | p_holm sensitivity | same conclusion |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in table.itertuples(index=False):
        n1 = "" if pd.isna(r.n_primary) else int(r.n_primary)
        n2 = "" if pd.isna(r.n_sensitivity) else int(r.n_sensitivity)
        lines.append(f"| {r.representation} | {r.family} | {r.test} | {n1} | {n2} | {r.estimate_primary:.4g} | "
                     f"{r.estimate_sensitivity:.4g} | {r.p_holm_primary:.3g} | {r.p_holm_sensitivity:.3g} | "
                     f"{'yes' if r.same_conclusion else 'NO'} |")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------ run
def name_for(limit: float, statistic: str) -> str:
    return f"interp_{statistic}_gt_{int(round(limit * 100))}pct"


def run(config, prereg_id: str, limit: float = 0.10, statistic: str = "max", n_bootstrap: int | None = None,
        log=print) -> dict:
    """Build the filtered bundle, run the statistics on it and compare.  Skips when nothing changed."""
    from . import pipeline, release
    from .stats import run_statistics

    prereg_id = cp.parse_prereg_id(prereg_id)
    cp.require(config.release_dir, prereg_id)                    # the registered checkpoint must exist and be current
    primary_results = config.results_dir / "results.json"
    if not primary_results.is_file():
        raise SensitivityError("Run the registered statistics (--through stats) before the sensitivity analysis")
    name = name_for(limit, statistic)
    root = config.run_root / "sensitivity" / name
    qc_dir = config.heppy_out / "heppy_qc"
    manifest = pd.read_csv(config.manifest_mat)

    current = fingerprint({
        "code": pipeline.code_hash(config, "fsms/sensitivity.py", "fsms/stats/*.py", "fsms/eligibility.py"),
        "limit": limit, "statistic": statistic, "prereg_id": prereg_id, "n_bootstrap": n_bootstrap,
        "release": sha256_file(config.release_dir / "MANIFEST.json"), "manifest": sha256_file(config.manifest_mat),
        "qc": {p.name: sha256_file(p) for p in sorted(qc_dir.glob("*.json"))},
        "primary": sha256_file(primary_results)})
    ledger = Ledger(config.state_dir)
    outputs = [root / "comparison.csv", root / "sensitivity_report.md", root / "report.json",
               root / "results" / "results.json"]
    ok, reason = ledger.verify(f"sensitivity_{name}", current)
    if ok:
        log(f"[SKIP] sensitivity {name} (current)")
        return json.loads((root / "report.json").read_text(encoding="utf-8"))
    log(f"[RUN ] sensitivity {name}  ({reason})")

    interpolation = event_interpolation(manifest, qc_dir, statistic)
    drop = recordings_to_drop(interpolation, config.private_dir, limit)
    root.mkdir(parents=True, exist_ok=True)
    removed = filtered_bundle(config.release_dir, root / "release", drop)
    rules = config.analysis()
    release.write_manifest(root / "release")
    cp.write(root / "release", rules, prereg_id)                 # bound to the manifest just written
    kwargs = {} if n_bootstrap is None else {"n_bootstrap": n_bootstrap}
    shutil.rmtree(root / "results", ignore_errors=True)
    run_statistics(root / "release", root / "results", prereg_id, **kwargs)
    table = compare(config.results_dir, root / "results")
    table.to_csv(root / "comparison.csv", index=False)
    summary = {"limit": limit, "statistic": statistic, "prereg_id": prereg_id,
               "seizures_with_unknown_fraction": int(interpolation.unknown.sum()),
               "preictal_recordings_scored": int(len(interpolation)),
               "recordings_above_limit_or_unknown": int(len(drop)), "removed": removed,
               "conclusions_changed": int((~table.same_conclusion).sum()), "tests_compared": int(len(table))}
    (root / "sensitivity_report.md").write_text(render(table, summary, limit, statistic), encoding="utf-8")
    atomic_write_json(root / "report.json", summary)
    release.audit_directory(root, pipeline.audit_tokens(config, manifest),
                            set(pd.read_csv(config.release_dir / "participants.csv").participant_id))
    ledger.mark_done(f"sensitivity_{name}", current, outputs)
    return summary
