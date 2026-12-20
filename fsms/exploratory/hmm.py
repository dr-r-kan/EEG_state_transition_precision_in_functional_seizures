"""Hidden (semi-)Markov model of microstate transition regimes.  Exploratory; NOT part of the registered analysis.

Each recording is cut into short consecutive bins.  A bin is described by

* the K x K counts of genuine microstate changes (source -> destination, no self transitions), and
* optional continuous features (for example the log switching rate relative to the participant's interictal rate).

A hidden *regime* tilts the participant's own interictal reference grammar: in regime ``s`` the destination
probabilities of participant ``p`` from source ``i`` are

    P(j | i, s, p)  =  softmax_j( log reference_p[i, j] + theta_s[i, j] ),

so ``theta_s = 0`` reproduces the reference and every regime is expressed relative to the person's own normal
pattern (a participant's idiosyncratic grammar cannot become a regime).  Continuous features are independent
Gaussians given the regime; missing values are skipped.

Dwell times.  With ``phases = 1`` the model is an ordinary HMM (geometric dwell).  With ``phases = R > 1`` every
regime is a chain of R sub-states that share its emissions, so the dwell time is negative binomial with shape R: a
hidden semi-Markov model fitted with the same forward-backward recursions.

Estimation is EM with several random starts; the grammar tilts are updated by damped Newton steps with a small
ridge penalty (which also fixes the additive constant of each row of ``theta``).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np
from scipy.special import logsumexp

_NEG = -1e30
_VAR_FLOOR = 1e-3
_PSEUDO = 1e-3


# ---------------------------------------------------------------------------------------------- data
@dataclass(frozen=True)
class Sequences:
    """Bins of all recordings, concatenated; recording ``q`` owns bins ``starts[q]:starts[q + 1]``."""
    counts: np.ndarray        # (N, K, K), zero diagonal
    log_ref: np.ndarray       # (N, K, K), log reference probabilities; the diagonal is ignored
    features: np.ndarray      # (N, F), NaN = missing; F may be 0
    starts: np.ndarray        # (Q + 1,), increasing, starts[0] = 0, starts[-1] = N

    def __post_init__(self):
        n, k = self.counts.shape[0], self.counts.shape[1]
        if self.counts.shape != (n, k, k) or self.log_ref.shape != (n, k, k) or self.features.shape[0] != n:
            raise ValueError("counts, log_ref and features must describe the same bins")
        starts = np.asarray(self.starts)
        if starts[0] != 0 or starts[-1] != n or np.any(np.diff(starts) <= 0):
            raise ValueError("starts must partition the bins into non-empty recordings")
        if np.any(self.counts[:, np.arange(k), np.arange(k)] != 0):
            raise ValueError("self transitions are not allowed")
        if not np.isfinite(self.log_ref[:, ~np.eye(k, dtype=bool)]).all():
            raise ValueError("log_ref must be finite off the diagonal")

    @property
    def n_bins(self) -> int:
        return self.counts.shape[0]

    @property
    def n_microstates(self) -> int:
        return self.counts.shape[1]

    @property
    def lengths(self) -> np.ndarray:
        return np.diff(self.starts)

    @cached_property
    def reference_groups(self) -> tuple[np.ndarray, np.ndarray]:
        """Distinct reference grammars (U, K, K) and the group of every bin (N,).

        Bins of one participant share a reference (except interictal bins, which leave themselves out), so the
        grammar likelihood and its derivatives only need one evaluation per group.
        """
        unique, inverse = np.unique(self.log_ref.reshape(self.n_bins, -1), axis=0, return_inverse=True)
        return unique.reshape(-1, self.n_microstates, self.n_microstates), np.asarray(inverse).ravel()

    def subset(self, recordings: np.ndarray) -> "Sequences":
        recordings = np.asarray(recordings, int)
        index = np.concatenate([np.arange(self.starts[q], self.starts[q + 1]) for q in recordings])
        return Sequences(self.counts[index], self.log_ref[index], self.features[index],
                         np.r_[0, np.cumsum(self.lengths[recordings])])


@dataclass(frozen=True)
class Params:
    theta: np.ndarray         # (S, K, K) grammar tilts, zero diagonal
    mu: np.ndarray            # (S, F)
    var: np.ndarray           # (S, F)
    pi0: np.ndarray           # (S,) regime at the first bin of a recording
    stay: np.ndarray          # (S,) probability of staying in the current phase
    switch: np.ndarray        # (S, S) next regime on leaving, zero diagonal, rows sum to one
    phases: int = 1

    @property
    def n_regimes(self) -> int:
        return len(self.pi0)

    def expected_dwell_bins(self) -> np.ndarray:
        return self.phases / (1.0 - self.stay)


@dataclass(frozen=True)
class Fit:
    params: Params
    loglik: float
    n_iter: int
    converged: bool
    start_logliks: tuple[float, ...]


# ---------------------------------------------------------------------------------------------- model pieces
def expanded_chain(params: Params) -> tuple[np.ndarray, np.ndarray]:
    """Initial distribution (H,) and transition matrix (H, H) over the S x phases sub-states."""
    s_n, r_n = params.n_regimes, params.phases
    h_n = s_n * r_n
    a = np.zeros((h_n, h_n))
    for s in range(s_n):
        for r in range(r_n):
            h = s * r_n + r
            a[h, h] = params.stay[s]
            if r < r_n - 1:
                a[h, h + 1] = 1.0 - params.stay[s]
            else:
                a[h, np.arange(s_n) * r_n] += (1.0 - params.stay[s]) * params.switch[s]
    return np.repeat(params.pi0 / r_n, r_n), a


def emission_loglik(data: Sequences, params: Params) -> np.ndarray:
    """Log likelihood of every bin under every regime, shape (N, S)."""
    k = data.n_microstates
    diagonal = np.eye(k, dtype=bool)
    out = np.zeros((data.n_bins, params.n_regimes))
    observed = np.isfinite(data.features)
    x = np.where(observed, data.features, 0.0)
    reference, group = data.reference_groups
    for s in range(params.n_regimes):
        logits = np.where(diagonal, _NEG, reference + params.theta[s])
        logp = np.where(diagonal, 0.0, logits - logsumexp(logits, axis=2, keepdims=True))
        out[:, s] = np.einsum("nij,nij->n", data.counts, logp[group])
        if data.features.shape[1]:
            z = -0.5 * (np.log(2 * np.pi * params.var[s]) + (x - params.mu[s]) ** 2 / params.var[s])
            out[:, s] += np.sum(np.where(observed, z, 0.0), axis=1)
    return out


def _forward_backward(log_b: np.ndarray, starts: np.ndarray, init: np.ndarray, a: np.ndarray, batch: int = 256):
    """Scaled forward-backward over all recordings.

    ``log_b`` is (N, H).  Returns the sub-state posteriors (N, H), the summed expected transitions (H, H) and the
    log likelihood.  Recordings are processed in batches of similar length.
    """
    n, h_n = log_b.shape
    shift = log_b.max(axis=1)
    b = np.exp(log_b - shift[:, None])
    lengths = np.diff(starts)
    gamma = np.empty((n, h_n))
    xi = np.zeros((h_n, h_n))
    loglik = float(shift.sum())
    order = np.argsort(lengths, kind="stable")
    for first in range(0, len(order), batch):
        rec = order[first:first + batch]
        length = lengths[rec]
        t_max = int(length.max())
        base = starts[rec]
        alpha = np.zeros((len(rec), t_max, h_n))
        beta = np.ones((len(rec), t_max, h_n))
        scale = np.ones((len(rec), t_max))
        current = init[None, :] * b[base]
        scale[:, 0] = current.sum(axis=1)
        alpha[:, 0] = current / scale[:, [0]]
        for t in range(1, t_max):
            live = np.flatnonzero(length > t)
            current = (alpha[live, t - 1] @ a) * b[base[live] + t]
            scale[live, t] = current.sum(axis=1)
            alpha[live, t] = current / scale[live, t][:, None]
        loglik += float(np.log(scale).sum())
        for t in range(t_max - 2, -1, -1):
            live = np.flatnonzero(length > t + 1)
            weight = b[base[live] + t + 1] * beta[live, t + 1] / scale[live, t + 1][:, None]
            beta[live, t] = weight @ a.T
            xi += a * (alpha[live, t].T @ weight)
        posterior = alpha * beta
        for row, (start, size) in enumerate(zip(base, length)):
            gamma[start:start + size] = posterior[row, :size]
    gamma /= gamma.sum(axis=1, keepdims=True)
    return gamma, xi, loglik


def _regime_posterior(gamma: np.ndarray, phases: int) -> np.ndarray:
    return gamma.reshape(len(gamma), -1, phases).sum(axis=2)


# ---------------------------------------------------------------------------------------------- M step
def _update_theta(theta: np.ndarray, data: Sequences, weight: np.ndarray, ridge: float, newton_steps: int = 4):
    """Damped Newton ascent on the weighted multinomial-logit likelihood of each (regime, source) row.

    The weighted counts are first summed within reference groups, so each step costs one pass over the groups.
    """
    theta = theta.copy()
    k = data.n_microstates
    reference, group = data.reference_groups
    n_groups = len(reference)
    for i in range(k):
        columns = np.array([j for j in range(k) if j != i])
        c_all = data.counts[:, i, columns]
        offset = reference[:, i, columns]
        for s in range(theta.shape[0]):
            w = weight[:, s]
            c_group = np.column_stack([np.bincount(group, weights=c_all[:, j] * w, minlength=n_groups)
                                       for j in range(len(columns))])
            n_group = c_group.sum(axis=1)
            used = n_group > 0
            if n_group.sum() <= 1e-9:
                continue
            cw, nw, off = c_group[used].sum(axis=0), n_group[used], offset[used]
            phi = theta[s, i, columns]

            def objective(value):
                return float(cw @ value - nw @ logsumexp(off + value, axis=1) - 0.5 * ridge * value @ value)

            best = objective(phi)
            for _ in range(newton_steps):
                logits = off + phi
                p = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
                pw = p * nw[:, None]
                gradient = cw - pw.sum(axis=0) - ridge * phi
                hessian = -(np.diag(pw.sum(axis=0)) - pw.T @ p) - ridge * np.eye(len(columns))
                step = -np.linalg.solve(hessian, gradient)
                for _ in range(20):
                    value = objective(phi + step)
                    if value >= best - 1e-10:
                        phi, best = phi + step, max(value, best)
                        break
                    step = step / 2
                if np.abs(gradient).max() < 1e-8 * max(1.0, nw.sum()):
                    break
            theta[s, i, columns] = phi
    return theta


def _update_gaussians(data: Sequences, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s_n, f_n = weight.shape[1], data.features.shape[1]
    mu, var = np.zeros((s_n, f_n)), np.ones((s_n, f_n))
    if not f_n:
        return mu, var
    observed = np.isfinite(data.features)
    x = np.where(observed, data.features, 0.0)
    pooled = np.array([np.nanvar(data.features[:, f]) if observed[:, f].any() else 1.0 for f in range(f_n)])
    for s in range(s_n):
        w = weight[:, [s]] * observed
        total = w.sum(axis=0)
        ok = total > 1e-9
        mu[s, ok] = (w * x).sum(axis=0)[ok] / total[ok]
        var[s, ok] = (w * (x - mu[s]) ** 2).sum(axis=0)[ok] / total[ok]
        var[s] = np.maximum(np.where(ok, var[s], pooled), _VAR_FLOOR * np.maximum(pooled, 1e-12))
    return mu, var


def _m_step(data: Sequences, params: Params, gamma: np.ndarray, xi: np.ndarray, ridge: float) -> Params:
    s_n, r_n = params.n_regimes, params.phases
    weight = _regime_posterior(gamma, r_n)
    pi0 = weight[data.starts[:-1]].sum(axis=0) + _PSEUDO
    stay, switch = np.empty(s_n), np.zeros((s_n, s_n))
    for s in range(s_n):
        block = slice(s * r_n, (s + 1) * r_n)
        kept = np.trace(xi[block, block])
        stay[s] = (kept + _PSEUDO) / (xi[block].sum() + 2 * _PSEUDO)
        leaving = xi[s * r_n + r_n - 1, np.arange(s_n) * r_n].copy() + _PSEUDO
        leaving[s] = 0.0
        switch[s] = leaving / leaving.sum()
    mu, var = _update_gaussians(data, weight)
    return Params(_update_theta(params.theta, data, weight, ridge), mu, var, pi0 / pi0.sum(),
                  np.clip(stay, 1e-6, 1 - 1e-6), switch, r_n)


# ---------------------------------------------------------------------------------------------- fitting
def _initial_params(data: Sequences, n_regimes: int, phases: int, rng: np.random.Generator, ridge: float) -> Params:
    """Random contiguous blocks of bins are assigned to regimes, then one M step gives the starting values."""
    weight = np.full((data.n_bins, n_regimes), 0.1 / max(n_regimes - 1, 1))
    for start, stop in zip(data.starts[:-1], data.starts[1:]):
        position = start
        while position < stop:
            size = int(rng.geometric(1 / 20))
            weight[position:min(position + size, stop), rng.integers(n_regimes)] = 0.9
            position += size
    weight /= weight.sum(axis=1, keepdims=True)
    k, f_n = data.n_microstates, data.features.shape[1]
    switch = (1 - np.eye(n_regimes)) / max(n_regimes - 1, 1)
    params = Params(np.zeros((n_regimes, k, k)), np.zeros((n_regimes, f_n)), np.ones((n_regimes, f_n)),
                    np.full(n_regimes, 1 / n_regimes), np.full(n_regimes, 0.9 ** (1 / phases)), switch, phases)
    mu, var = _update_gaussians(data, weight)
    return replace(params, theta=_update_theta(params.theta, data, weight, ridge), mu=mu, var=var)


def log_likelihood(data: Sequences, params: Params) -> float:
    init, a = expanded_chain(params)
    return _forward_backward(np.repeat(emission_loglik(data, params), params.phases, axis=1), data.starts, init, a)[2]


def regime_posterior(data: Sequences, params: Params) -> np.ndarray:
    """Posterior probability of each regime in each bin, shape (N, S)."""
    init, a = expanded_chain(params)
    gamma = _forward_backward(np.repeat(emission_loglik(data, params), params.phases, axis=1), data.starts, init, a)[0]
    return _regime_posterior(gamma, params.phases)


def _em(data: Sequences, params: Params, max_iter: int, tol: float, ridge: float) -> tuple[Params, float, int, bool]:
    previous = -np.inf
    for iteration in range(1, max_iter + 1):
        init, a = expanded_chain(params)
        gamma, xi, loglik = _forward_backward(np.repeat(emission_loglik(data, params), params.phases, axis=1),
                                              data.starts, init, a)
        if loglik - previous < tol * abs(loglik):
            return params, loglik, iteration, True
        previous = loglik
        params = _m_step(data, params, gamma, xi, ridge)
    return params, log_likelihood(data, params), max_iter, False


def fit(data: Sequences, n_regimes: int, phases: int = 1, n_starts: int = 8, seed: int = 0, max_iter: int = 200,
        tol: float = 1e-7, ridge: float = 1.0) -> Fit:
    """Best of ``n_starts`` EM runs (start ``k`` uses seed ``seed + k``; ties go to the first start)."""
    if n_regimes < 2:
        raise ValueError("n_regimes must be at least 2")
    best, logliks = None, []
    for k in range(n_starts):
        rng = np.random.default_rng(seed + k)
        result = _em(data, _initial_params(data, n_regimes, phases, rng, ridge), max_iter, tol, ridge)
        logliks.append(result[1])
        if best is None or result[1] > best[1]:
            best = result
    return Fit(best[0], best[1], best[2], best[3], tuple(logliks))


def n_free_parameters(n_regimes: int, n_microstates: int, n_features: int, phases: int = 1) -> int:
    grammar = n_regimes * n_microstates * (n_microstates - 2)
    chain = (n_regimes - 1) + n_regimes + n_regimes * (n_regimes - 2)
    return grammar + 2 * n_regimes * n_features + chain


def order_regimes(params: Params, occupancy: np.ndarray) -> tuple[Params, np.ndarray]:
    """Relabel regimes by decreasing ``occupancy`` (for example their share of interictal time)."""
    order = np.argsort(-np.asarray(occupancy), kind="stable")
    return Params(params.theta[order], params.mu[order], params.var[order], params.pi0[order], params.stay[order],
                  params.switch[np.ix_(order, order)], params.phases), order


# ---------------------------------------------------------------------------------------------- simulation
def simulate(params: Params, log_ref: np.ndarray, lengths: np.ndarray, transitions_per_bin: int,
             rng: np.random.Generator) -> tuple[Sequences, np.ndarray]:
    """Draw recordings from the model.  ``log_ref`` is (Q, K, K), one reference per recording.

    Returns the bins and the true regime of every bin.
    """
    init, a = expanded_chain(params)
    k = log_ref.shape[1]
    diagonal = np.eye(k, dtype=bool)
    counts, refs, features, regimes = [], [], [], []
    for q, length in enumerate(lengths):
        h = rng.choice(len(init), p=init)
        for _ in range(length):
            s = h // params.phases
            logits = np.where(diagonal, _NEG, log_ref[q] + params.theta[s])
            p = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
            source = rng.multinomial(transitions_per_bin, np.full(k, 1 / k))
            counts.append(np.stack([rng.multinomial(source[i], p[i]) for i in range(k)]).astype(float))
            refs.append(log_ref[q])
            features.append(rng.normal(params.mu[s], np.sqrt(params.var[s])))
            regimes.append(s)
            h = rng.choice(len(init), p=a[h])
    features = np.asarray(features, float).reshape(len(counts), -1)
    return Sequences(np.asarray(counts), np.asarray(refs), features, np.r_[0, np.cumsum(lengths)]), np.asarray(regimes)
