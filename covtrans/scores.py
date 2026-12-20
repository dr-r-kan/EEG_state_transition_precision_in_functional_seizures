"""Scores of a test segment (e.g. the final preictal minutes) against a unit's reference model.

All three use the reference model ``(a, b)`` fitted to the unit's reference (interictal) data and held fixed.

deviation        Intercept shifts ``d`` fitted on the test segment (penalised towards 0 with the same prior
                 precision ``lam_a`` as the intercepts), i.e. "how differently is the brain switching, at the same
                 cardiac state".  Reported as the mean KL divergence  KL[P(.|i,x; a+d, b) || P(.|i,x; a, b)]  over the
                 observed test transitions (i, x), and as ||d||.  Because ``d`` is shrunk towards 0, a segment drawn
                 from the reference model gives a value near 0 whatever the reference length; the shrinkage, not a
                 permutation null, removes the small-sample bias that inflates a raw divergence of two count tables.
coupling_change  Additional slope shifts ``db`` (penalised with ``lam_b``): the log-likelihood gain per transition of
                 also letting the brain-heart coupling change, and ||db||.
surprise         Mean log loss of the test transitions under the reference model, minus the mean log loss of
                 held-out reference blocks of the same duration (each scored by a model refitted without it), divided
                 by the SD of those held-out values: a z-score of "how unexpected" the test segment is, calibrated
                 within the unit.

Calibration.  A reference model estimated from a short reference is itself noisy, and a test segment taken from a
part of the covariate range the reference did not visit looks deviant even when nothing has changed.  To take this
out, every score is also computed for held-out blocks of the reference (``sliding_blocks``: every run of 3
consecutive minutes) under a model refitted without the block (``held_out_scores``), and reported as an excess over
the mean of these held-out values (``calibrate``).
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from .model import Params, TransitionData, fit_shift, log_prob, probabilities, shift


def _kl_rows(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(P > 0, P * (np.log(P) - np.log(Q)), 0.0).sum(axis=1)


def _offdiag_norm(d: np.ndarray) -> float:
    k = d.shape[0]
    mask = ~np.eye(k, dtype=bool)
    return float(np.sqrt(np.sum(d[mask] ** 2)))


def deviation(params: Params, test: TransitionData, lam_a: float) -> dict:
    if test.n == 0:
        return {"deviation_kl": np.nan, "deviation_norm": np.nan, "n_test": 0}
    d_a, _ = fit_shift(params, test, lam_a)
    P1, P0 = probabilities(shift(params, d_a), test), probabilities(params, test)
    return {"deviation_kl": float(_kl_rows(P1, P0).mean()), "deviation_norm": _offdiag_norm(d_a), "n_test": test.n,
            "_d_a": d_a}


def coupling_change(params: Params, test: TransitionData, lam_a: float, lam_b: float) -> dict:
    if test.n == 0 or params.p == 0:
        return {"coupling_gain": np.nan, "coupling_norm": np.nan}
    d_a0, _ = fit_shift(params, test, lam_a)
    d_a, d_b = fit_shift(params, test, lam_a, lam_b)
    base = log_prob(shift(params, d_a0), test).sum()
    full = log_prob(shift(params, d_a, d_b), test).sum()
    norm = float(np.sqrt(sum(np.sum(d_b[i, j] ** 2) for i in range(params.n_states)
                             for j in range(params.n_states) if i != j)))
    return {"coupling_gain": float((full - base) / test.n), "coupling_norm": norm, "_d_b": d_b}


def sliding_blocks(minute: np.ndarray, width: int = 3, group: np.ndarray | None = None) -> list[np.ndarray]:
    """Masks of every run of ``width`` consecutive minutes (stride 1) within each group (e.g. recording).

    ``minute`` is the integer minute index of every reference row; a block needs all ``width`` minutes present."""
    minute = np.asarray(minute)
    group = np.zeros(len(minute), int) if group is None else np.asarray(group)
    masks = []
    for g in np.unique(group):
        in_g = group == g
        present = set(np.unique(minute[in_g]).tolist())
        for m0 in sorted(present):
            span = list(range(m0, m0 + width))
            if all(m in present for m in span):
                masks.append(in_g & np.isin(minute, span))
    return masks


def held_out_scores(reference: TransitionData, masks: list[np.ndarray], refit: Callable[[TransitionData], Params],
                    score: Callable[[Params, TransitionData], dict]) -> list[dict]:
    """``score`` of every held-out block under a model refitted on the rest of the reference (cross-fitting)."""
    out = []
    for mask in masks:
        if mask.sum() == 0 or (~mask).sum() == 0:
            continue
        out.append(score(refit(reference.subset(~mask)), reference.subset(mask)))
    return out


def calibrate(value: float, null: np.ndarray, min_blocks: int = 3) -> tuple[float, float]:
    """(value - mean(null), (value - mean(null)) / sd(null)); NaN with fewer than ``min_blocks`` null values."""
    null = np.asarray(null, float)
    null = null[np.isfinite(null)]
    if len(null) < min_blocks or not np.isfinite(value):
        return np.nan, np.nan
    sd = null.std(ddof=1)
    return float(value - null.mean()), float((value - null.mean()) / sd) if sd > 0 else np.nan


def held_out_block_losses(reference: TransitionData, blocks: np.ndarray, refit: Callable[[TransitionData], Params]
                          ) -> np.ndarray:
    """Mean log loss of every reference block under a model refitted without that block."""
    out = []
    for block in np.unique(blocks):
        test = blocks == block
        if test.sum() == 0 or (~test).sum() == 0:
            continue
        model = refit(reference.subset(~test))
        out.append(-log_prob(model, reference.subset(test)).mean())
    return np.array(out)


def standardised_surprise(params: Params, test: TransitionData, null_losses: np.ndarray, min_blocks: int = 3) -> dict:
    loss = float(-log_prob(params, test).mean()) if test.n else np.nan
    null_losses = null_losses[np.isfinite(null_losses)]
    if len(null_losses) < min_blocks or test.n == 0:
        return {"log_loss": loss, "surprise_z": np.nan, "n_null_blocks": len(null_losses)}
    sd = null_losses.std(ddof=1)
    return {"log_loss": loss, "surprise_z": float((loss - null_losses.mean()) / sd) if sd > 0 else np.nan,
            "null_mean": float(null_losses.mean()), "null_sd": float(sd), "n_null_blocks": len(null_losses)}
