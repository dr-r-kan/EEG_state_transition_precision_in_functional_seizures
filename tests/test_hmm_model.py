"""Exploratory hidden (semi-)Markov model: likelihood, EM and recovery on simulated recordings."""
import sys
import unittest
from itertools import permutations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fsms.exploratory import hmm  # noqa: E402


def reference(rng: np.random.Generator, n_recordings: int, k: int = 4) -> np.ndarray:
    """A different reference grammar for every recording (as for different participants)."""
    out = np.zeros((n_recordings, k, k))
    for q in range(n_recordings):
        p = rng.dirichlet(np.full(k - 1, 8.0), size=k)
        for i in range(k):
            out[q, i, np.arange(k) != i] = np.log(p[i])
    return out


def true_params(phases: int = 1) -> hmm.Params:
    k = 4
    theta = np.zeros((2, k, k))
    theta[1, 0, 1], theta[1, 0, 2], theta[1, 2, 3], theta[1, 3, 0] = 0.9, -0.6, 0.8, -0.7
    return hmm.Params(theta, np.array([[0.0], [0.8]]), np.array([[0.2], [0.2]]), np.array([0.7, 0.3]),
                      np.array([0.95, 0.9]) ** (1 / phases), np.array([[0.0, 1.0], [1.0, 0.0]]), phases)


def accuracy(posterior: np.ndarray, truth: np.ndarray) -> float:
    guess = posterior.argmax(axis=1)
    return max(np.mean(np.asarray(order)[guess] == truth) for order in permutations(range(posterior.shape[1])))


class LikelihoodTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)
        self.params = true_params()
        self.data, self.truth = hmm.simulate(self.params, reference(self.rng, 6), np.array([5, 3, 4, 6, 2, 1]), 40, self.rng)

    def test_forward_likelihood_matches_enumeration(self):
        log_b = hmm.emission_loglik(self.data, self.params)
        init, a = hmm.expanded_chain(self.params)
        total = 0.0
        for start, stop in zip(self.data.starts[:-1], self.data.starts[1:]):
            length = stop - start
            paths = np.array(np.meshgrid(*[[0, 1]] * length, indexing="ij")).reshape(length, -1).T
            values = []
            for path in paths:
                value = np.log(init[path[0]]) + log_b[start, path[0]]
                for t in range(1, length):
                    value += np.log(a[path[t - 1], path[t]]) + log_b[start + t, path[t]]
                values.append(value)
            total += np.logaddexp.reduce(values)
        self.assertAlmostEqual(hmm.log_likelihood(self.data, self.params), total, places=6)

    def test_zero_tilt_reproduces_the_reference(self):
        params = hmm.Params(np.zeros((2, 4, 4)), np.zeros((2, 0)), np.ones((2, 0)), np.array([0.5, 0.5]),
                            np.array([0.9, 0.9]), np.array([[0.0, 1.0], [1.0, 0.0]]))
        data = hmm.Sequences(self.data.counts, self.data.log_ref, np.zeros((self.data.n_bins, 0)), self.data.starts)
        expected = np.sum(data.counts * np.where(np.eye(4, dtype=bool), 0.0, data.log_ref), axis=(1, 2))
        np.testing.assert_allclose(hmm.emission_loglik(data, params)[:, 0], expected, rtol=1e-10)

    def test_missing_features_are_skipped(self):
        features = self.data.features.copy()
        features[::2] = np.nan
        data = hmm.Sequences(self.data.counts, self.data.log_ref, features, self.data.starts)
        grammar_only = hmm.Sequences(self.data.counts, self.data.log_ref, np.zeros((self.data.n_bins, 0)), self.data.starts)
        np.testing.assert_allclose(hmm.emission_loglik(data, self.params)[::2],
                                   hmm.emission_loglik(grammar_only, hmm.Params(
                                       self.params.theta, np.zeros((2, 0)), np.ones((2, 0)), self.params.pi0,
                                       self.params.stay, self.params.switch))[::2])

    def test_semi_markov_chain_is_a_valid_chain_with_negative_binomial_dwell(self):
        params = true_params(phases=3)
        init, a = hmm.expanded_chain(params)
        np.testing.assert_allclose(a.sum(axis=1), 1.0)
        self.assertAlmostEqual(init.sum(), 1.0)
        np.testing.assert_allclose(params.expected_dwell_bins(), 3 / (1 - params.stay))


class RecoveryTests(unittest.TestCase):
    def test_em_increases_the_likelihood_and_recovers_the_regimes(self):
        rng = np.random.default_rng(7)
        truth_params = true_params()
        data, truth = hmm.simulate(truth_params, reference(rng, 40), np.full(40, 60), 80, rng)
        params = hmm._initial_params(data, 2, 1, np.random.default_rng(3), 1.0)
        values = []
        for _ in range(15):
            init, a = hmm.expanded_chain(params)
            gamma, xi, loglik = hmm._forward_backward(hmm.emission_loglik(data, params), data.starts, init, a)
            values.append(loglik)
            params = hmm._m_step(data, params, gamma, xi, 1.0)
        self.assertTrue(np.all(np.diff(values) > -1e-6 * abs(values[-1])))
        result = hmm.fit(data, 2, n_starts=3, seed=11, max_iter=100)
        self.assertGreater(accuracy(hmm.regime_posterior(data, result.params), truth), 0.93)
        self.assertGreaterEqual(result.loglik, hmm.log_likelihood(data, truth_params) - 1.0)
        tilted = int(np.argmax(np.abs(result.params.theta).sum(axis=(1, 2))))
        self.assertAlmostEqual(result.params.theta[tilted, 0, 1] - result.params.theta[tilted, 0, 2], 1.5, delta=0.25)

    def test_same_seed_gives_the_same_fit_and_subset_keeps_recordings(self):
        rng = np.random.default_rng(5)
        data, _ = hmm.simulate(true_params(), reference(rng, 12), np.full(12, 30), 60, rng)
        first, second = hmm.fit(data, 2, n_starts=2, seed=4, max_iter=30), hmm.fit(data, 2, n_starts=2, seed=4, max_iter=30)
        self.assertEqual(first.loglik, second.loglik)
        part = data.subset(np.array([3, 7]))
        self.assertEqual(part.n_bins, 60)
        np.testing.assert_array_equal(part.counts[:30], data.counts[90:120])

    def test_semi_markov_fit_runs_and_scores_held_out_recordings(self):
        rng = np.random.default_rng(9)
        data, truth = hmm.simulate(true_params(phases=2), reference(rng, 30), np.full(30, 50), 80, rng)
        result = hmm.fit(data.subset(np.arange(20)), 2, phases=2, n_starts=2, seed=2, max_iter=60)
        self.assertEqual(result.params.phases, 2)
        self.assertTrue(np.isfinite(hmm.log_likelihood(data.subset(np.arange(20, 30)), result.params)))
        self.assertGreater(accuracy(hmm.regime_posterior(data, result.params), truth), 0.9)


if __name__ == "__main__":
    unittest.main()
