"""Shared inputs of the post hoc analyses: where the registered outputs are, and small helpers.

Two output folders::

    <run_root>/posthoc/work/      intermediate tables keyed by source file paths (private: never publish)
    <run_root>/posthoc/results/   tables and figures with pseudonymous identifiers only (audited for leakage)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..ledger import Ledger

#: windows with an EEG sleep probability below this are "wake", above 1 - this "sleep", in between "uncertain"
SLEEP_THRESHOLD = 0.2
#: clock hours counted as night (onset at or after 22:00 or before 07:00)
NIGHT = (22.0, 7.0)
#: the single-diagnosis groups compared in every post hoc analysis
GROUPS = ("FS", "ES")


class PosthocError(RuntimeError):
    pass


@dataclass
class Inputs:
    """Paths of the registered outputs the post hoc analyses read (all must exist and be recorded as done)."""

    config: Config

    @property
    def root(self) -> Path:
        return self.config.run_root / "posthoc"

    @property
    def work(self) -> Path:
        return self.root / "work"

    @property
    def results(self) -> Path:
        return self.root / "results"

    def record(self, stage: str) -> dict:
        record = Ledger(self.config.state_dir).read(stage)
        if record is None:
            raise PosthocError(f"The registered stage {stage!r} has not run; run the pipeline through stats first")
        return record

    def stage_fingerprints(self, *stages: str) -> dict[str, str]:
        return {stage: self.record(stage)["fingerprint"] for stage in stages}

    @cached_property
    def hierarchy(self) -> Path:
        """``vg_microstates/hierarchy_<hash>`` of the registered microstate stage (read from its ledger record)."""
        for item in self.record("microstates")["outputs"]:
            path = Path(item["path"])
            if path.name == "transition_index.csv":
                return path.parents[1]
        raise PosthocError("The microstate ledger record lists no transition_index.csv")

    @property
    def transition_index(self) -> Path:
        return self.hierarchy / "timestamped_backfits" / "transition_index.csv"

    @property
    def recovery_audit(self) -> Path:
        return self.hierarchy / "timestamped_backfits" / "recovery_audit.json"

    @property
    def manifest_full(self) -> Path:
        return self.hierarchy / "manifest_full.csv"

    @property
    def recordings_csv(self) -> Path:
        return self.config.analysis_dir / "recordings.csv"

    @property
    def pseudonym_key(self) -> Path:
        return self.config.private_dir / "pseudonym_key.csv"

    def fit_labels(self) -> list[str]:
        return json.loads(self.recovery_audit.read_text(encoding="utf-8"))["fit_labels"]


def pseudonym_maps(inputs: Inputs) -> tuple[dict, dict]:
    """``participant -> participant_id`` and normalised ``file_path -> recording_id``."""
    from ..windows import normalise_path
    key = pd.read_csv(inputs.pseudonym_key)
    participants = key[key.kind == "participant"]
    recordings = key[key.kind == "recording"]
    return (dict(zip(participants.source, participants.pseudonym)),
            dict(zip(normalise_path(recordings.source), recordings.pseudonym)))


def onset_clock_hours(database_csv: Path) -> pd.DataFrame:
    """Clock hour (0-24) of each database row's clip reference time: the seizure onset for preictal clips, the
    clip start for interictal clips.  Keyed by ``source, source_sheet, source_row, event_number``."""
    db = pd.read_csv(database_csv, low_memory=False)

    def clock(row):
        if row.time_basis == "edf_header_clock":
            return pd.to_datetime(row.raw_start, format="%H:%M:%S", errors="coerce")
        start = pd.to_datetime(row.edf_start, errors="coerce")
        offset = pd.to_timedelta(row.start, errors="coerce")
        return start + offset if pd.notna(start) and pd.notna(offset) else pd.NaT

    stamp = db.apply(clock, axis=1)
    db["clock_hour"] = stamp.dt.hour + stamp.dt.minute / 60 + stamp.dt.second / 3600
    keys = ["source", "source_sheet", "source_row", "event_number"]
    return db[keys + ["clock_hour"]].drop_duplicates(keys)


def is_night(hour: pd.Series) -> pd.Series:
    night = (hour >= NIGHT[0]) | (hour < NIGHT[1])
    return night.astype(float).where(hour.notna())


def native_minute_means(native_csv: Path, columns: list[str]) -> pd.DataFrame:
    """Mean of native-table columns per 60-s analysis window, keyed by ``file_path`` and ``window_key`` (the
    window start in whole seconds, on the same grid as ``fsms.windows.window_specs``)."""
    native = pd.read_csv(native_csv, usecols=["file_path", "condition", "event_time_s", "record_duration_s", *columns])
    start = (native.event_time_s // 60) * 60                                     # interictal grid from the clip start
    preictal = native.condition.eq("preict")
    minutes_before = np.floor((native.record_duration_s - native.event_time_s) / 60)   # 0 = final minute
    start[preictal] = native.record_duration_s[preictal] - 60 * (minutes_before[preictal] + 1)
    native["window_key"] = start.round(0)
    return native.groupby(["file_path", "window_key"])[columns].mean().reset_index()


def rr_sidecar(source_fif: str) -> Path:
    """Corrected R-peak table HEPPy writes next to a preprocessed FIF."""
    base = Path(source_fif).name
    for suffix in ("_pp_raw_keepcfa.fif", "_pp_raw.fif", ".fif"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    return Path(source_fif).parent.parent / "ecg_qc" / f"{base}_rpeaks_corrected.csv"


def single_diagnosis(frame: pd.DataFrame) -> pd.DataFrame:
    """FS-only and ES-only participants; preictal rows only for seizures of the participant's own type."""
    keep = frame.group.isin(GROUPS)
    if "event_type" in frame and "condition" in frame:
        keep &= frame.condition.eq("ii") | frame.event_type.eq(frame.group)
    return frame[keep]
