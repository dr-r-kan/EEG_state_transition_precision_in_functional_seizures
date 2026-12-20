"""Penalised multinomial-logit transition model with a Gaussian prior (partial pooling).

For every source state ``i`` the destination ``j`` (one of the K - 1 *other* states; self-transitions do not exist
after run-length collapse) follows

    log P(j | i, x)  =  a_ij + b_ij . x  -  log sum_k exp(a_ik + b_ik . x)

A patient's parameters maximise

    sum_rows w log P(j | i, x)  -  lam_a / 2 ||a - a_prior||^2  -  lam_b / 2 ||b - b_prior||^2,

i.e. the posterior mode under independent Gaussian priors centred on the cohort mean with precisions ``lam_a``
(intercepts) and ``lam_b`` (slopes).  ``lam -> 0`` gives each patient's own maximum-likelihood fit; ``lam -> inf``
gives the cohort model.  With no covariates (``p = 0``) and ``lam_a -> 0`` the fitted probabilities equal the row
frequencies of the plain transition matrix exactly.

The softmax over K - 1 destinations is parameterised with all K - 1 intercepts; the penalty makes the solution
unique.  Parameters are stored as K x K (diagonal unused, kept at 0) and K x K x p arrays.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


# ----------------------------------------------------------------------------------------------- containers
@dataclass(frozen=True)
class TransitionData:
    """Transitions of one unit (patient, segment): source and destination state (0-based, never equal), covariates
    ``X`` (n x p, finite) and optional non-negative row weights."""
    source: np.ndarray
    dest: np.ndarray
    X: np.ndarray
    n_states: int
    weight: np.ndarray | None = None

    def __post_init__(self):
        n = len(self.source)
        X = np.asarray(self.X, float).reshape(n, -1)
        object.__setattr__(self, "X", X)
        object.__setattr__(self, "source", np.asarray(self.source, np.int64))
        object.__setattr__(self, "dest", np.asarray(self.dest, np.int64))
        if len(self.dest) != n:
            raise ValueError("source and dest differ in length")
        if n and (np.any(self.source == self.dest) or self.source.min() < 0 or self.dest.max() >= self.n_states):
            raise ValueError("states must be 0..K-1 and self-transitions are not allowed")
        if not np.isfinite(X).all():
            raise ValueError("covariates must be finite (drop or impute missing rows first)")

    @property
    def n(self) -> int:
        return len(self.source)

    @property
    def p(self) -> int:
        return self.X.shape[1]

    def subset(self, mask) -> "TransitionData":
        mask = np.asarray(mask)
        return TransitionData(self.source[mask], self.dest[mask], self.X[mask], self.n_states,
                              None if self.weight is None else self.weight[mask])

    def columns(self, index) -> "TransitionData":
        return TransitionData(self.source, self.dest, self.X[:, list(index)], self.n_states, self.weight)

    def counts(self) -> np.ndarray:
        c = np.zeros((self.n_states, self.n_states))
        np.add.at(c, (self.source, self.dest), 1.0 if self.weight is None else self.weight)
        return c

    @staticmethod
    def concat(items: list["TransitionData"]) -> "TransitionData":
        k = items[0].n_states
        weights = None if all(i.weight is None for i in items) else np.concatenate(
            [np.ones(i.n) if i.weight is None else i.weight for i in items])
        return TransitionData(np.concatenate([i.source for i in items]), np.concatenate([i.dest for i in items]),
                              np.concatenate([i.X for i in items]), k, weights)


@dataclass
class Params:
    a: np.ndarray                     # (K, K) intercepts, diagonal unused (0)
    b: np.ndarray                     # (K, K, p) slopes, diagonal unused (0)
    meta: dict = field(default_factory=dict)

    @classmethod
    def zeros(cls, n_states: int, p: int) -> "Params":
        return cls(np.zeros((n_states, n_states)), np.zeros((n_states, n_states, p)))

    @property
    def n_states(self) -> int:
        return self.a.shape[0]

    @property
    def p(self) -> int:
        return self.b.shape[2]

    def copy(self) -> "Params":
        return Params(self.a.copy(), self.b.copy(), dict(self.meta))

    def matrix(self) -> np.ndarray:
        """Transition matrix at x = 0 (the patient's reference level)."""
        k = self.n_states
        out = np.zeros((k, k))
        for i in range(k):
            others = _others(k, i)
            z = self.a[i, others]
            out[i, others] = np.exp(z - logsumexp(z))
        return out


def _others(k: int, i: int) -> np.ndarray:
    return np.array([j for j in range(k) if j != i])


# ----------------------------------------------------------------------------------------------- core solver
def _fit_softmax(Z, y, m, offset, prior, lam, weight, init=None, gtol=1e-7, maxiter=1000):
    """Maximise sum w log softmax(offset + Z Theta^T)[y] - 1/2 sum lam_q (Theta[:, q] - prior[:, q])^2.

    Z (n, q), y (n,) in 0..m-1, offset (n, m) or None, prior (m, q), lam (q,).  Returns Theta (m, q)."""
    n, q = Z.shape
    w = np.ones(n) if weight is None else weight
    rows = np.arange(n)
    lam_full = np.broadcast_to(lam, (m, q))

    scale = np.sqrt(np.maximum(lam_full, 1.0))          # precondition: optimise u = Theta * scale

    def f(u):
        T = u.reshape(m, q) / scale
        L = Z @ T.T
        if offset is not None:
            L = L + offset
        lse = logsumexp(L, axis=1)
        nll = np.sum(w * (lse - L[rows, y]))
        G = np.exp(L - lse[:, None])
        G[rows, y] -= 1.0
        G *= w[:, None]
        D = T - prior
        return nll + 0.5 * np.sum(lam_full * D * D), ((G.T @ Z + lam_full * D) / scale).ravel()

    if n == 0:
        return prior.copy()
    x0 = ((prior if init is None else init) * scale).ravel().astype(float)
    with np.errstate(over="ignore", invalid="ignore"):
        res = minimize(f, x0, jac=True, method="L-BFGS-B", options={"gtol": gtol, "maxiter": maxiter})
        if not np.isfinite(res.x).all() or not np.isfinite(res.fun):          # rare line-search failure: retry
            res = minimize(f, np.zeros_like(x0), jac=True, method="BFGS", options={"gtol": 1e-5, "maxiter": maxiter})
    if not np.isfinite(res.x).all():
        raise FloatingPointError("penalised softmax fit did not converge to finite values")
    return res.x.reshape(m, q) / scale


def _row_design(data: TransitionData, i: int):
    rows = np.flatnonzero(data.source == i)
    others = _others(data.n_states, i)
    pos = np.full(data.n_states, -1)
    pos[others] = np.arange(len(others))
    y = pos[data.dest[rows]]
    w = None if data.weight is None else data.weight[rows]
    return rows, others, y, w


def fit_patient(data: TransitionData, prior: Params | None, lam_a: float, lam_b: float,
                init: Params | None = None) -> Params:
    """Posterior-mode parameters of one unit under Gaussian priors centred on ``prior`` (zeros if None)."""
    k, p = data.n_states, data.p
    prior = Params.zeros(k, p) if prior is None else prior
    if prior.p != p:
        raise ValueError("prior and data have different numbers of covariates")
    out = Params.zeros(k, p)
    lam = np.r_[lam_a, np.full(p, lam_b)]
    for i in range(k):
        rows, others, y, w = _row_design(data, i)
        Z = np.column_stack([np.ones(len(rows)), data.X[rows]])
        P = np.column_stack([prior.a[i, others], prior.b[i, others]])
        I = None if init is None else np.column_stack([init.a[i, others], init.b[i, others]])
        T = _fit_softmax(Z, y, len(others), None, P, lam, w, I)
        out.a[i, others] = T[:, 0]
        out.b[i, others] = T[:, 1:]
    out.meta = {"lam_a": lam_a, "lam_b": lam_b, "n": data.n}
    return out


def cohort_prior(units: list[TransitionData], lam: float = 1.0) -> Params:
    """Diagnosis-blind cohort mean: the average of every unit's weakly penalised fit (penalty ``lam`` towards 0).

    Each unit counts once, whatever its number of transitions (the prior describes a typical patient)."""
    fits = [fit_patient(u, None, lam, lam) for u in units if u.n > 0]
    if not fits:
        raise ValueError("no data for the cohort prior")
    mean = Params(np.mean([f.a for f in fits], axis=0), np.mean([f.b for f in fits], axis=0))
    mean.meta = {"n_units": len(fits), "lam": lam}
    return mean


# ----------------------------------------------------------------------------------------------- prediction
def logits(params: Params, data: TransitionData) -> tuple[np.ndarray, np.ndarray]:
    """(n, K) logits over destinations (source column = -inf) and the (n,) row index helper."""
    L = params.a[data.source].copy()
    if data.p:                       # (an einsum over an empty axis can return uninitialised memory)
        L += np.einsum("njp,np->nj", params.b[data.source], data.X)
    L[np.arange(data.n), data.source] = -np.inf
    return L


def probabilities(params: Params, data: TransitionData) -> np.ndarray:
    """(n, K) predicted destination distribution for every row (0 at the source state)."""
    L = logits(params, data)
    return np.exp(L - logsumexp(L, axis=1, keepdims=True))


def log_prob(params: Params, data: TransitionData) -> np.ndarray:
    """(n,) log probability of each observed destination."""
    if data.n == 0:
        return np.zeros(0)
    L = logits(params, data)
    return L[np.arange(data.n), data.dest] - logsumexp(L, axis=1)


def shift(params: Params, d_a: np.ndarray | None = None, d_b: np.ndarray | None = None) -> Params:
    out = params.copy()
    if d_a is not None:
        out.a = out.a + d_a
    if d_b is not None:
        out.b = out.b + d_b
    return out


def fit_shift(params: Params, data: TransitionData, lam_a: float, lam_b: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Penalised shifts of a fitted model on new data: intercept shifts ``d_a`` (penalty ``lam_a`` towards 0) and,
    if ``lam_b`` is given, slope shifts ``d_b`` (penalty ``lam_b``).  Base parameters stay fixed."""
    k, p = params.n_states, params.p
    d_a, d_b = np.zeros((k, k)), np.zeros((k, k, p))
    with_b = lam_b is not None and p > 0
    lam = np.r_[lam_a, np.full(p, lam_b)] if with_b else np.array([lam_a])
    for i in range(k):
        rows, others, y, w = _row_design(data, i)
        if len(rows) == 0:
            continue
        X = data.X[rows]
        offset = params.a[i, others][None, :] + X @ params.b[i, others].T
        Z = np.column_stack([np.ones(len(rows)), X]) if with_b else np.ones((len(rows), 1))
        T = _fit_softmax(Z, y, len(others), offset, np.zeros((len(others), Z.shape[1])), lam, w)
        d_a[i, others] = T[:, 0]
        if with_b:
            d_b[i, others] = T[:, 1:]
    return d_a, d_b
