"""Cardiac covariates from R-peak times: heart rate, a vagal index (ln RMSSD) and cardiac phase.

``beat_series`` slides a trailing window (default 15 s, the window of the registered CSI/CPI indices) over the beat
series and returns, at every beat, the mean heart rate and ln RMSSD of the clean inter-beat intervals (IBIs) in the
window.  An IBI is clean if it is physiological (35-140 bpm), does not touch a gap-recovered R peak, and differs by
at most 20 % from the median of the five IBIs centred on it (ectopic/missed-beat rule).  RMSSD uses only successive
differences of two clean IBIs.  A window is valid with at least 7 clean IBIs covering at least 80 % of it.

``sample`` interpolates a beat series at arbitrary times (e.g. microstate transitions), never across a gap longer
than ``max_gap_s``; ``rate`` is the change per second over the preceding ``window_s``; ``phase`` places times in the
cardiac cycle (fraction of the current RR interval as sin/cos) and gives the distance to the nearest R peak.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_BPM, MAX_BPM = 35.0, 140.0


def clean_ibis(rpeaks: np.ndarray, recovered: np.ndarray | None = None, ectopic: float = 0.2,
               bpm=(MIN_BPM, MAX_BPM)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """IBI end times, IBIs (s) and the clean mask."""
    r = np.asarray(rpeaks, float)
    order = np.argsort(r)
    r = r[order]
    ibi = np.diff(r)
    t = r[1:]
    ok = (ibi > 60 / bpm[1]) & (ibi < 60 / bpm[0])
    if recovered is not None:
        rec = np.asarray(recovered, bool)[order]
        ok &= ~(rec[1:] | rec[:-1])
    local = pd.Series(np.where(ok, ibi, np.nan)).rolling(5, center=True, min_periods=3).median().to_numpy()
    ok &= np.isfinite(local) & (np.abs(ibi - local) <= ectopic * local)
    return t, ibi, ok


def beat_series(rpeaks: np.ndarray, recovered: np.ndarray | None = None, window_s: float = 15.0, min_ibis: int = 7,
                min_coverage: float = 0.8) -> pd.DataFrame:
    """Per beat: ``t`` (s), ``hr`` (bpm) and ``ln_rmssd`` (ln ms) over the trailing window; NaN where invalid."""
    t, ibi, ok = clean_ibis(rpeaks, recovered)
    if len(t) == 0:
        return pd.DataFrame({"t": [], "hr": [], "ln_rmssd": []})
    c_n = np.r_[0, np.cumsum(ok)]
    c_s = np.r_[0, np.cumsum(np.where(ok, ibi, 0.0))]
    sd_ok = np.r_[False, ok[1:] & ok[:-1]]
    sq = np.where(sd_ok, np.r_[0.0, np.diff(ibi)] ** 2, 0.0)
    c_dn, c_dq = np.r_[0, np.cumsum(sd_ok)], np.r_[0, np.cumsum(sq)]
    left = np.searchsorted(t, t - window_s, side="right")
    right = np.arange(1, len(t) + 1)
    n = c_n[right] - c_n[left]
    total = c_s[right] - c_s[left]
    # successive differences need both IBIs inside the window
    dn = c_dn[right] - c_dn[np.minimum(left + 1, right)]
    dq = c_dq[right] - c_dq[np.minimum(left + 1, right)]
    valid = (n >= min_ibis) & (total >= min_coverage * window_s) & (dn >= min_ibis - 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        hr = np.where(valid, 60.0 * n / total, np.nan)
        rmssd_ms = 1000.0 * np.sqrt(dq / dn)
        ln_rmssd = np.where(valid & (rmssd_ms > 0), np.log(rmssd_ms), np.nan)
    return pd.DataFrame({"t": t, "hr": hr, "ln_rmssd": ln_rmssd})


def sample(times: np.ndarray, series_t: np.ndarray, values: np.ndarray, max_gap_s: float = 5.0) -> np.ndarray:
    """Linear interpolation of a beat series at ``times``; NaN outside it or across gaps longer than ``max_gap_s``."""
    good = np.isfinite(values)
    x, y = np.asarray(series_t)[good], np.asarray(values)[good]
    times = np.asarray(times, float)
    out = np.full(len(times), np.nan)
    if len(x) < 2:
        return out
    k = np.searchsorted(x, times, side="right")
    inside = (k > 0) & (k < len(x))
    kk = k[inside]
    gap = x[kk] - x[kk - 1]
    res = np.interp(times[inside], x, y)
    res[gap > max_gap_s] = np.nan
    out[inside] = res
    exact = (k == len(x)) & np.isclose(times, x[-1]) if len(x) else np.zeros(len(times), bool)
    out[exact] = y[-1]
    return out


def rate(times: np.ndarray, series_t: np.ndarray, values: np.ndarray, window_s: float = 15.0,
         max_gap_s: float = 5.0) -> np.ndarray:
    """Change per second of a beat series over the preceding ``window_s``."""
    return (sample(times, series_t, values, max_gap_s) - sample(np.asarray(times) - window_s, series_t, values,
                                                                max_gap_s)) / window_s


def phase(times: np.ndarray, rpeaks: np.ndarray, bpm=(MIN_BPM, MAX_BPM)) -> pd.DataFrame:
    """Cardiac phase of each time: sin/cos of 2 pi (t - R_k) / (R_k+1 - R_k) and the distance to the nearest R peak.
    NaN where the surrounding RR interval is not physiological."""
    r = np.sort(np.asarray(rpeaks, float))
    times = np.asarray(times, float)
    k = np.searchsorted(r, times, side="right") - 1
    ok = (k >= 0) & (k < len(r) - 1)
    kk = np.clip(k, 0, max(len(r) - 2, 0))
    rr = r[kk + 1] - r[kk] if len(r) > 1 else np.full(len(times), np.nan)
    ok &= (rr > 60 / bpm[1]) & (rr < 60 / bpm[0])
    frac = np.where(ok, (times - r[kk]) / np.where(ok, rr, 1.0), np.nan)
    dist = np.where(ok, np.minimum(times - r[kk], r[kk + 1] - times), np.nan) if len(r) > 1 else frac
    return pd.DataFrame({"phase_sin": np.sin(2 * np.pi * frac), "phase_cos": np.cos(2 * np.pi * frac),
                         "dist_to_r_s": dist})
