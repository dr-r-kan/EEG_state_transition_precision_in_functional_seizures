"""Postictal recordings for the exploratory hidden Markov model.  NOT part of the registered analysis.

The registered pipeline analyses interictal and preictal segments only.  This module adds the postictal segment
of every seizure without touching any registered output:

1. a separate manifest of postictal segments (same converter, its own folder);
2. the same segment quality rule the registered preprocessing applies to interictal and preictal segments
   (a segment is excluded if any overlapping PyPREP chunk failed or interpolated more than the registered limit);
3. a MATLAB backfit of each participant's *existing* microstate maps to the postictal recordings (no refit);
4. CSI and CPI of the postictal segments, standardised with the participant's registered interictal mean and SD.

Everything is written under ``<run_root>/exploratory/hmm/postictal``.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .. import autonomic, pipeline
from ..config import Config
from ..manifest import build_vg_manifest
from ..windows import normalise_path

CONDITION = "postict"


class PostictalError(RuntimeError):
    pass


def segment_quality(manifest: pd.DataFrame, qc_dir: Path, limit: float, exclude_statuses: set[str]) -> pd.DataFrame:
    """The registered segment rule, applied to every manifest row.

    Returns ``file_path``, ``max_interpolated_fraction``, ``n_chunks``, ``excluded`` and ``reason``
    (``chunk_status``, ``interpolation_above_limit``, ``interpolation_unknown`` or empty).
    """
    rows, cache = [], {}
    for row in manifest.itertuples(index=False):
        base = f"{row.participant}_snips"
        if base not in cache:
            path = Path(qc_dir) / f"{base}.json"
            if not path.is_file():
                raise PostictalError(f"No preprocessing QC record for {base}")
            record = json.loads(path.read_text(encoding="utf-8"))
            cache[base] = ((record.get("qc") or record).get("pyprep") or {}).get("chunks") or []
        start, end = float(row.crop_start_seconds), float(row.crop_end_seconds)
        fractions, bad_status, unknown, n = [], False, False, 0
        for chunk in cache[base]:
            c0, c1 = chunk.get("start_s"), chunk.get("end_s")
            if c0 is not None and c1 is not None and min(end, float(c1)) - max(start, float(c0)) <= 1e-6:
                continue
            n += 1
            bad_status |= str(chunk.get("status")) in exclude_statuses
            if chunk.get("interpolated_fraction") is None:
                unknown = True
            else:
                fractions.append(float(chunk["interpolated_fraction"]))
        worst = max(fractions) if fractions else np.nan
        reason = ("chunk_status" if bad_status else "interpolation_above_limit" if worst > limit
                  else "interpolation_unknown" if unknown or n == 0 else "")
        rows.append({"file_path": row.file_path, "max_interpolated_fraction": worst, "n_chunks": n,
                     "excluded": bool(reason), "reason": reason})
    return pd.DataFrame(rows, columns=["file_path", "max_interpolated_fraction", "n_chunks", "excluded", "reason"])


def standardised_autonomic(manifest: pd.DataFrame, registered_native: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """CSI/CPI of the manifest segments, z-scored with each participant's registered interictal mean and SD."""
    try:                                   # the registered builder only accepts its own conditions
        native, qc = autonomic.build_native(manifest.assign(condition="transictal"))
    except ValueError as error:
        raise PostictalError(str(error)) from error
    native["condition"] = CONDITION
    qc["condition"] = CONDITION
    columns = ["participant", "csi_ii_mean", "csi_ii_sd", "cpi_ii_mean", "cpi_ii_sd"]
    baseline = pd.read_csv(registered_native, usecols=columns).drop_duplicates()
    if baseline.participant.duplicated().any():
        raise PostictalError("The registered autonomic table has more than one interictal baseline per participant")
    native = native.merge(baseline, on="participant", how="left", validate="many_to_one")
    for index in ("csi", "cpi"):
        sd = native[f"{index}_ii_sd"]
        native[f"{index}_z"] = (native[index] - native[f"{index}_ii_mean"]) / sd.where(sd > 0)
    keep = ["participant", "file_path", "condition", "event_time_s", "csi", "cpi", "csi_z", "cpi_z"]
    return native[keep], qc


def prepare(config: Config, root: Path, log=print) -> dict:
    """Steps 1, 2 and 4 (no MATLAB).  Returns paths and counts; ``backfit_manifest.csv`` lists the usable records."""
    root.mkdir(parents=True, exist_ok=True)
    manifest_dir = root / "manifest"
    build_vg_manifest.run(config.snip_keyfile, config.heppy_out, config.database_csv, manifest_dir,
                          fmt=config.get("manifest.format", "mat"), montage=config.get("manifest.montage", "standard_1020"),
                          min_duration_s=float(config.get("manifest.min_duration_s", 10)), conditions=(CONDITION,), log=log)
    manifest = pd.read_csv(manifest_dir / "vg_microstate_manifest_mat.csv")
    rule = json.loads(config.repo_file(config.get("heppy.options", "config/heppy_options.json")).read_text(
        encoding="utf-8"))["qc_rule"]["segment"]
    quality = segment_quality(manifest, config.heppy_out / "heppy_qc", float(rule["max_interpolated_fraction"]),
                              set(rule["pyprep_exclude_statuses"]))
    fitted = set(pd.read_csv(config.manifest_mat, usecols=["participant"]).participant)
    quality["no_fitted_maps"] = ~manifest.participant.isin(fitted).to_numpy()
    quality.loc[quality.no_fitted_maps & ~quality.excluded, "reason"] = "participant_without_fitted_maps"
    quality["excluded"] |= quality.no_fitted_maps
    quality.insert(0, "participant", manifest.participant.to_numpy())
    quality.to_csv(root / "segment_quality.csv", index=False)
    usable = manifest[~quality.excluded.to_numpy()].reset_index(drop=True)
    if usable.empty:
        raise PostictalError("No postictal segment passed the quality rule")
    usable.to_csv(root / "backfit_manifest.csv", index=False)
    native, qc = standardised_autonomic(usable, config.autonomic_native)
    native.to_csv(root / "autonomic_postictal.csv.gz", index=False, compression="gzip")
    qc.to_csv(root / "autonomic_postictal_qc.csv", index=False)
    summary = {"registered": False, "postictal_segments": int(len(manifest)), "usable": int(len(usable)),
               "exclusions": quality.loc[quality.excluded, "reason"].value_counts().to_dict(),
               "autonomic_valid": int(qc.autonomic_valid.sum()),
               "interpolation_limit": float(rule["max_interpolated_fraction"])}
    (root / "prepare_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    log(json.dumps(summary))
    return summary


def backfit(config: Config, root: Path) -> Path:
    """Step 3: MATLAB backfit of the frozen participant maps.  Returns the transition index."""
    matlab = shutil.which("matlab")
    if not matlab:
        raise PostictalError("matlab executable not found on PATH")
    quote = lambda value: str(value).replace("'", "''")
    hierarchy = pipeline.hierarchy_dir(config) / "hierarchy"
    out = root / "backfit"
    command = (f"addpath('{quote(config.repo)}'); addpath(genpath(fullfile('{quote(config.repo)}','fsms','matlab'))); "
               f"addpath(fullfile('{quote(config.repo)}','fsms','exploratory','matlab')); "
               f"backfit_frozen_maps('{quote(root / 'backfit_manifest.csv')}','{quote(hierarchy)}','{quote(out)}');")
    if pipeline.run_logged([matlab, "-batch", command], root / "backfit.log", config.repo) != 0:
        raise PostictalError(f"Postictal backfit failed; see {root / 'backfit.log'}")
    return out / "transition_index.csv"


def recording_keys(frame: pd.DataFrame) -> pd.Series:
    return normalise_path(frame.file_path)
