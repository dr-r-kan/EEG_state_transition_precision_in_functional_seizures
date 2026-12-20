"""From label sequences to a per-transition design table.

``collapse_runs`` turns a sample-by-sample (or peak-by-peak) microstate label sequence into runs: the state, onset
time and duration of each run.  Transitions are the boundaries between runs, so self-transitions do not exist.
``transition_table`` lists every transition with its source, destination, time (onset of the new run) and the dwell
time of the run it leaves.  Covariates are added by the caller (see :mod:`covtrans.cardiac`) and z-scored with
``zscore_to_reference``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .model import TransitionData


def collapse_runs(labels: np.ndarray, times: np.ndarray | None = None, sfreq: float | None = None,
                  unlabelled: int | None = None) -> pd.DataFrame:
    """Runs of identical labels.  ``times`` (s) of each label, or ``sfreq`` for consecutive samples.  Labels equal to
    ``unlabelled`` (e.g. -1 or 0 for unassigned samples) break a run without starting a state."""
    labels = np.asarray(labels)
    if times is None:
        if sfreq is None:
            raise ValueError("give times or sfreq")
        times = np.arange(len(labels)) / sfreq
    times = np.asarray(times, float)
    change = np.r_[True, labels[1:] != labels[:-1]]
    starts = np.flatnonzero(change)
    ends = np.r_[starts[1:], len(labels)]
    end_time = np.r_[times[ends[:-1]], times[-1] + (np.median(np.diff(times)) if len(times) > 1 else 0.0)]
    runs = pd.DataFrame({"state": labels[starts], "onset_s": times[starts], "duration_s": end_time - times[starts]})
    if unlabelled is not None:
        runs["valid"] = runs.state != unlabelled
    else:
        runs["valid"] = True
    return runs


def transition_table(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per pair of adjacent valid runs: ``source``, ``dest``, ``time_s`` (onset of the new run) and
    ``dwell_s`` (duration of the run being left)."""
    a, b = runs.iloc[:-1].reset_index(drop=True), runs.iloc[1:].reset_index(drop=True)
    ok = a.valid.to_numpy() & b.valid.to_numpy() & (a.state.to_numpy() != b.state.to_numpy())
    return pd.DataFrame({"source": a.state[ok].to_numpy(), "dest": b.state[ok].to_numpy(),
                         "time_s": b.onset_s[ok].to_numpy(), "dwell_s": a.duration_s[ok].to_numpy()})


def zscore_to_reference(values: np.ndarray, reference_mask: np.ndarray, min_n: int = 30) -> np.ndarray:
    """z-score to the mean and SD of the reference rows (e.g. the patient's waking interictal transitions)."""
    values = np.asarray(values, float)
    ref = values[np.asarray(reference_mask, bool) & np.isfinite(values)]
    if len(ref) < min_n:
        return np.full(len(values), np.nan)
    sd = ref.std(ddof=1)
    return (values - ref.mean()) / sd if sd > 0 else np.full(len(values), np.nan)


def to_data(frame: pd.DataFrame, columns: list[str], n_states: int, source: str = "source", dest: str = "dest"
            ) -> TransitionData:
    """TransitionData from a table; rows with any missing covariate must be removed beforehand."""
    X = frame[columns].to_numpy(float) if columns else np.zeros((len(frame), 0))
    return TransitionData(frame[source].to_numpy(), frame[dest].to_numpy(), X, n_states)
