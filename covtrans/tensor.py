"""The registered soft-quadrant "autonomic tensor" written as a predictive model (reference for model comparison).

Each transition carries four soft weights ``w_u`` (rising/falling CPI gradient x rising/falling CSI gradient, summing
to one).  The registered analysis accumulated weighted counts ``T[u, i, j]`` and normalised each quadrant towards the
ordinary matrix with ``s`` pseudo-counts.  As a predictive model this is the mixture

    P(j | i, w) = sum_u w_u P_u(j | i),   P_u(j | i) = (T[u, i, j] + s P0(j | i)) / (sum_j T[u, i, j] + s),

with ``P0`` the ordinary matrix (Jeffreys 0.5 pseudo-count).  ``X`` of the :class:`TransitionData` holds the four
weights.
"""
from __future__ import annotations

import numpy as np

from .model import TransitionData


def _matrix(counts: np.ndarray) -> np.ndarray:
    k = counts.shape[-1]
    off = ~np.eye(k, dtype=bool)
    c = np.where(off, counts + 0.5, 0.0)
    return c / c.sum(axis=-1, keepdims=True)


def fit(data: TransitionData, prior_strength: float = 10.0) -> np.ndarray:
    """(4, K, K) quadrant matrices."""
    k = data.n_states
    T = np.zeros((4, k, k))
    for u in range(4):
        np.add.at(T[u], (data.source, data.dest), data.X[:, u])
    P0 = _matrix(data.counts())
    P = (T + prior_strength * P0[None]) / (T.sum(axis=2, keepdims=True) + prior_strength)
    return P


def log_prob(P: np.ndarray, data: TransitionData) -> np.ndarray:
    probs = np.einsum("nu,un->n", data.X, P[:, data.source, data.dest])
    return np.log(probs)


def matrix_log_prob(counts: np.ndarray, data: TransitionData) -> np.ndarray:
    """Log probability under the plain Jeffreys-smoothed matrix (the registered reference grammar)."""
    return np.log(_matrix(counts)[data.source, data.dest])
