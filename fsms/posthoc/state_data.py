"""Window tables restricted by EEG-scored vigilance, and the registered A1/A2 analyses rerun on them.

For a set of allowed states, windows in other states are dropped *before* anything else: the participant's
interictal reference grammar, the interictal means and the CSI/CPI centring are rebuilt from the allowed interictal
windows, and the registered eligibility rules are then applied unchanged.  ``all`` keeps every window, keeps the
registered CSI/CPI standardisation, and reproduces the registered A1/A2 results (a check that the rebuild is
faithful).  The window-level metrics are computed by the registered code (``fsms.windows``).
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as C

#: datasets built from the vigilance labels: name -> allowed states (None = every window)
DATASETS = {"all": None, "wake": ("wake",), "wake_uncertain": ("wake", "uncertain")}


def _setup(inputs: C.Inputs):
    from .. import windows as W
    settings = W.Settings.from_mapping(inputs.config.analysis())
    names, to_canonical = W.canonical_states(inputs.fit_labels())
    index = W.load_index(inputs.transition_index, inputs.manifest_full)
    native = W.load_native_by_recording(inputs.config.autonomic_native, set(index.file_key))
    return W, settings, names, to_canonical, index, native


def _sleep_lookup(labels_csv: Path):
    from ..windows import normalise_path
    labels = pd.read_csv(labels_csv)
    labels["file_key"] = normalise_path(labels.file_path)
    keys = list(zip(labels.file_key, labels.window_start_s.round(3)))
    return labels, dict(zip(keys, labels.p_sleep))


def build_dataset(inputs: C.Inputs, labels_csv: Path, allowed: tuple[str, ...] | None, out_pkl: Path) -> dict:
    from .. import eligibility as E
    from ..stats.release import ReleaseData
    W, settings, _, to_canonical, index, native = _setup(inputs)
    labels, p_sleep = _sleep_lookup(labels_csv)
    keep = None if allowed is None else set(
        zip(labels.loc[labels.state.isin(allowed), "file_key"],
            labels.loc[labels.state.isin(allowed), "window_start_s"].round(3)))
    analysis = inputs.config.analysis()
    n_states = len(to_canonical)
    frames, recordings, reference_ok = [], [], {}
    for participant, records in index.groupby("participant", sort=True):
        windows, record_rows = W._participant_windows(records, native, to_canonical, settings)
        meta = records.reset_index(drop=True)
        if keep is not None:
            windows = [w for w in windows if (meta.iloc[w.record].file_key, round(w.start_s, 3)) in keep]
        interictal = [w for w in windows if w.role == W.ROLE_INTERICTAL]
        reference = sum((w.counts for w in interictal), np.zeros((n_states, n_states)))
        tensor_reference = sum((w.tensor for w in interictal), np.zeros((4, n_states, n_states)))
        reference_ok[participant] = reference.sum() >= analysis["min_reference_transitions"]
        rows = []
        for w in windows:
            record = meta.iloc[w.record]
            own = w.role == W.ROLE_INTERICTAL
            metrics = W._evaluate(w, record.file_key, reference - w.counts if own else reference,
                                  tensor_reference - w.tensor if own else tensor_reference, settings)
            if metrics is None:
                continue
            rows.append({"participant": participant, "file_path": record.file_path, "group": record.group,
                         "event_type": record.event_type if record.condition == "preict" else "",
                         "period": "preictal" if record.condition == "preict" else "interictal",
                         "window_role": w.role, "window_end_min": w.end_min, "n_transitions": int(w.counts.sum()),
                         **metrics, "csi_z": w.csi, "cpi_z": w.cpi,
                         "p_sleep": p_sleep.get((record.file_key, round(w.start_s, 3)), np.nan)})
        part = pd.DataFrame(rows)
        if len(part) and keep is not None:     # re-centre CSI/CPI on the allowed interictal windows
            ii = part.period.eq("interictal")
            for column in ("csi_z", "cpi_z"):
                part[column] = part[column] - (part.loc[ii, column].mean() if ii.any() else np.nan)
        frames.append(part)
        recordings += record_rows
    windows = pd.concat(frames, ignore_index=True)
    recordings = pd.DataFrame(recordings)
    pid, rid = C.pseudonym_maps(inputs)
    for frame in (windows, recordings):
        frame["participant_id"] = frame.participant.map(pid)
        frame["recording_id"] = W.normalise_path(frame.file_path).map(rid)
    if windows.recording_id.isna().any() or windows.participant_id.isna().any():
        raise C.PosthocError("Some windows have no pseudonym; the pseudonym key does not match the run")
    reference_ok = {pid[p]: ok for p, ok in reference_ok.items()}
    events = E.classify_events(windows, recordings, reference_ok, analysis["min_baseline_windows"])
    participants = E.classify_participants(windows, recordings, events, reference_ok,
                                           analysis["min_interictal_windows"])
    events = E.apply_participant_gate(events, participants)
    semiology = pd.read_csv(inputs.config.release_dir / "events.csv")[["recording_id", "semiology"]]
    events = events.merge(semiology, on="recording_id", how="left")
    windows = windows.drop(columns=["participant", "file_path"])
    data = ReleaseData.from_frames(windows, events, participants)
    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_pkl, "wb") as handle:
        pickle.dump({"windows": windows, "data": data}, handle)
    return {"windows": len(windows)}


def load_dataset(path: Path) -> dict:
    with open(path, "rb") as handle:
        return pickle.load(handle)


def rerun_registered(dataset_pkl: Path, out_dir: Path, name: str) -> dict:
    """Registered A1 (mixed ANOVA) and A2 (change test) on a state-restricted dataset."""
    from ..stats.change_test import run_change_test
    from ..stats.mixed_anova import run_mixed_anova
    from ..stats.release import prepare_representation
    data = load_dataset(dataset_pkl)["data"]
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {"dataset": name, "allowed_states": DATASETS[name] or "all"}
    for representation in ("tensor", "matrix"):
        rep = prepare_representation(data, representation)
        a1, a2 = run_mixed_anova(rep), run_change_test(rep)
        a1.omnibus.to_csv(out_dir / f"{representation}_a1_omnibus.csv", index=False)
        a1.posthoc.to_csv(out_dir / f"{representation}_a1_posthoc.csv", index=False)
        a1.cell_means.to_csv(out_dir / f"{representation}_a1_cell_means.csv", index=False)
        a2.between.to_csv(out_dir / f"{representation}_a2_between.csv", index=False)
        events = rep.events.drop_duplicates("recording_id")
        summary[representation] = {"participants": rep.participants.group.value_counts().to_dict(),
                                   "seizures": events.event_type.value_counts().to_dict()}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def dump_window_counts(inputs: C.Inputs, labels_csv: Path, out_pkl: Path) -> None:
    """Every window (no eligibility filter): role, CSI/CPI, EEG sleep probability, matrix counts ``cIJ`` and
    tensor counts ``tUIJ`` (action quadrant U), with pseudonymous identifiers."""
    W, settings, _, to_canonical, index, native = _setup(inputs)
    _, p_sleep = _sleep_lookup(labels_csv)
    K = len(to_canonical)
    rows = []
    for participant, records in index.groupby("participant", sort=True):
        windows, _ = W._participant_windows(records, native, to_canonical, settings)
        meta = records.reset_index(drop=True)
        for w in windows:
            r = meta.iloc[w.record]
            rows.append({"participant": participant, "file_path": r.file_path, "group": r.group,
                         "event_type": r.event_type if r.condition == "preict" else "", "role": w.role,
                         "end_min": w.end_min, "start_s": w.start_s, "csi": w.csi, "cpi": w.cpi,
                         "p_sleep": p_sleep.get((r.file_key, round(w.start_s, 3)), np.nan),
                         **{f"c{i}{j}": w.counts[i, j] for i in range(K) for j in range(K)},
                         **{f"t{u}{i}{j}": w.tensor[u, i, j] for u in range(4) for i in range(K) for j in range(K)}})
    frame = pd.DataFrame(rows)
    pid, rid = C.pseudonym_maps(inputs)
    frame["participant_id"] = frame.participant.map(pid)
    frame["recording_id"] = W.normalise_path(frame.file_path).map(rid)
    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    frame.drop(columns=["participant", "file_path"]).to_pickle(out_pkl)
