"""EXPLORATORY: per-transition table for the covariate transition model (``covtrans``).  Not preregistered.

For every interictal recording and the final ten minutes of every preictal recording, each genuine microstate change
(from the registered timestamped back-fits, so repeats are already collapsed and self-transitions do not exist) gets

* its 60-s window on the registered grid (role, ``end_min``, window start), the window's EEG sleep probability and
  vigilance state (from the ``vigilance_scoring`` post hoc step),
* heart rate and ln RMSSD over a trailing 15-s window of ectopic-cleaned beats (the CSI/CPI window), sampled at the
  transition time and 5 and 15 s before it, and their rates of change over the preceding 15 s,
* the cardiac phase (sin/cos of the position in the RR interval) and the distance to the nearest R peak,
* the soft CPI/CSI-gradient quadrant weights of the registered tensor (computed by the registered code) and the
  CSI/CPI levels.

Windows with fewer than the registered minimum of transitions are dropped, as in the registered analysis.  One
compressed file per participant in ``<run_root>/posthoc/work/covtrans/transitions`` (private: pseudonymous ids only,
but kept under ``work`` with the other per-window tables).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from covtrans import cardiac

from . import common as C

LAGS = (0, 5, 15)
STATE_CODE = {"wake": 0, "uncertain": 1, "sleep": 2}


def _columns() -> list[str]:
    cols = []
    for lag in LAGS:
        cols += [f"hr_l{lag}", f"rm_l{lag}", f"dhr_l{lag}", f"drm_l{lag}"]
    return cols + ["phase_sin", "phase_cos", "dist_r", "w1", "w2", "w3", "w4", "csi_z", "cpi_z", "p_sleep"]


FLOAT_COLUMNS = _columns()


def build(inputs: C.Inputs, labels_csv: Path, out_dir: Path, log=print, limit: int | None = None) -> dict:
    from .. import metrics as M
    from .. import windows as W
    settings = W.Settings.from_mapping(inputs.config.analysis())
    names, to_canonical = W.canonical_states(inputs.fit_labels())
    index = W.load_index(inputs.transition_index, inputs.manifest_full)
    manifest = pd.read_csv(inputs.manifest_full, usecols=["file_path", "source_raw_fif", "crop_start_seconds"])
    manifest["file_key"] = W.normalise_path(manifest.file_path)
    index = index.merge(manifest[["file_key", "source_raw_fif", "crop_start_seconds"]], on="file_key",
                        validate="one_to_one")
    native = W.load_native_by_recording(inputs.config.autonomic_native, set(index.file_key))
    labels = pd.read_csv(labels_csv)
    labels["file_key"] = W.normalise_path(labels.file_path)
    lab = {(k, round(s, 3)): (p, STATE_CODE.get(st, -1))
           for k, s, p, st in zip(labels.file_key, labels.window_start_s, labels.p_sleep, labels.state)}
    pid, rid = C.pseudonym_maps(inputs)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"states": names, "participants": 0, "transitions": 0, "no_rpeaks": 0}
    for number, (participant, records) in enumerate(index.groupby("participant", sort=True), 1):
        sidecar = C.rr_sidecar(records.source_raw_fif.iloc[0])
        if not sidecar.exists():
            summary["no_rpeaks"] += 1
            continue
        peaks_table = pd.read_csv(sidecar)
        peaks = pd.to_numeric(peaks_table.rpeak_time_s, errors="coerce").to_numpy()
        rec_flag = peaks_table.get("is_gap_recovered", pd.Series(0, index=peaks_table.index)).fillna(0).astype(bool)
        ok = np.isfinite(peaks)
        peaks, rec_flag = peaks[ok], rec_flag.to_numpy()[ok]
        series = cardiac.beat_series(peaks, rec_flag)
        clean_peaks = np.sort(peaks)
        parts, rec_ids = [], []
        for row in records.itertuples(index=False):
            cache = W.load_transition_cache(Path(row.cache_file))
            W.validate_cache(cache, len(names))
            t_seg = (cache["sample"] - 1) / cache["sfreq"]
            duration = cache["n_samples"] / cache["sfreq"]
            source = to_canonical[cache["from"] - 1]
            dest = to_canonical[cache["to"] - 1]
            csi, cpi, csi_g, cpi_g = W.interpolate_autonomic(native.get(row.file_key, pd.DataFrame()), t_seg,
                                                             settings.max_autonomic_gap_s)
            weights = M.gradient_weights(cpi_g, csi_g)
            dwell = np.r_[np.nan, np.diff(t_seg)]
            t_raw = t_seg + float(row.crop_start_seconds)
            keep_rows, meta = [], []
            for role, end_min, start in W.window_specs(row.condition, duration):
                if role == W.ROLE_BASELINE:
                    continue
                left, right = np.searchsorted(t_seg, (start, start + W.WINDOW_S), side="left")
                if right - left < settings.min_window_transitions:
                    continue
                p_sleep, state = lab.get((row.file_key, round(float(start), 3)), (np.nan, -1))
                minute = int(end_min) if role == W.ROLE_MINUTE else int(round(start / W.WINDOW_S))
                keep_rows.append(np.arange(left, right))
                meta.append(np.tile([1 if role == W.ROLE_MINUTE else 0, minute, state, start, p_sleep],
                                    (right - left, 1)))
            if not keep_rows:
                continue
            k = np.concatenate(keep_rows)
            meta = np.concatenate(meta)
            t = t_raw[k]
            cols = {}
            for lag in LAGS:
                cols[f"hr_l{lag}"] = cardiac.sample(t - lag, series.t, series.hr)
                cols[f"rm_l{lag}"] = cardiac.sample(t - lag, series.t, series.ln_rmssd)
                cols[f"dhr_l{lag}"] = cardiac.rate(t - lag, series.t, series.hr)
                cols[f"drm_l{lag}"] = cardiac.rate(t - lag, series.t, series.ln_rmssd)
            ph = cardiac.phase(t, clean_peaks)
            cols.update(phase_sin=ph.phase_sin.to_numpy(), phase_cos=ph.phase_cos.to_numpy(),
                        dist_r=ph.dist_to_r_s.to_numpy(), w1=weights[k, 0], w2=weights[k, 1], w3=weights[k, 2],
                        w4=weights[k, 3], csi_z=csi[k], cpi_z=cpi[k], p_sleep=meta[:, 4])
            rec_ids.append(rid[W.normalise_path(row.file_path)])
            parts.append({"rec": np.full(len(k), len(rec_ids) - 1, np.int16), "preictal": meta[:, 0].astype(np.int8),
                          "minute": meta[:, 1].astype(np.int16), "state": meta[:, 2].astype(np.int8),
                          "win_start": meta[:, 3].astype(np.float32), "t_seg": t_seg[k].astype(np.float32),
                          "source": source[k].astype(np.int8), "dest": dest[k].astype(np.int8),
                          "dwell": dwell[k].astype(np.float32),
                          **{c: np.asarray(cols[c], np.float32) for c in FLOAT_COLUMNS}})
        if not parts:
            continue
        arrays = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
        group = records.group.iloc[0]
        event = {rid[W.normalise_path(r.file_path)]: r.event_type for r in records.itertuples(index=False)}
        np.savez_compressed(out_dir / f"{pid[participant]}.npz", recording_ids=np.array(rec_ids),
                            event_types=np.array([event[r] for r in rec_ids]), group=np.array(group), **arrays)
        summary["participants"] += 1
        summary["transitions"] += int(len(arrays["source"]))
        if number % 20 == 0:
            log(f"  covtrans data: {number} participants")
        if limit and number >= limit:
            break
    (out_dir.parent / "transitions_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load(path: Path) -> tuple[pd.DataFrame, dict]:
    """One participant's transition table and metadata (recording ids, event types, group)."""
    z = np.load(path, allow_pickle=False)
    meta = {"recording_ids": z["recording_ids"].tolist(), "event_types": z["event_types"].tolist(),
            "group": str(z["group"]), "participant_id": path.stem}
    frame = pd.DataFrame({k: z[k] for k in z.files if k not in ("recording_ids", "event_types", "group")})
    frame["recording_id"] = np.array(meta["recording_ids"])[frame.rec.to_numpy()]
    return frame, meta
