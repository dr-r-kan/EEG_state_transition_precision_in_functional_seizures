"""Unit tests of the exploratory covariate transition model (covtrans) on simulated chains."""
from __future__ import annotations

import unittest

import numpy as np

from covtrans import api, cardiac, design, model as M, scores as S, tensor as T

K = 4


def simulate(params: M.Params, n: int, rng, x=None, rho=0.999):
    """A Markov chain of n transitions (no self-transitions) with slowly varying covariates."""
    p = params.p
    if x is None:
        x = np.zeros((n, p))
        for t in range(1, n):
            x[t] = rho * x[t - 1] + np.sqrt(1 - rho ** 2) * rng.standard_normal(p)
    src = np.empty(n, int)
    dst = np.empty(n, int)
    s = 0
    for t in range(n):
        z = params.a[s] + params.b[s] @ x[t]
        z[s] = -np.inf
        pr = np.exp(z - z.max())
        pr /= pr.sum()
        d = rng.choice(K, p=pr)
        src[t], dst[t] = s, d
        s = d
    return M.TransitionData(src, dst, x, K)


def true_params(rng, p=2, slope=0.6):
    a = rng.normal(0, 0.7, (K, K))
    b = rng.normal(0, slope, (K, K, p))
    for i in range(K):
        a[i, i] = 0
        b[i, i] = 0
        others = [j for j in range(K) if j != i]
        a[i, others] -= a[i, others].mean()
        b[i, others] -= b[i, others].mean(axis=0)
    return M.Params(a, b)


def centred(params):
    a, b = params.a.copy(), params.b.copy()
    for i in range(K):
        others = [j for j in range(K) if j != i]
        a[i, others] -= a[i, others].mean()
        b[i, others] -= b[i, others].mean(axis=0)
    return a, b


class CovtransTests(unittest.TestCase):
    def test_recovers_intercepts_and_slopes(self):
        rng = np.random.default_rng(0)
        truth = true_params(rng)
        data = simulate(truth, 60000, rng, rho=0.95)
        fit = M.fit_patient(data, None, 1e-3, 1e-3)
        a, b = centred(fit)
        off = ~np.eye(K, dtype=bool)
        assert np.max(np.abs(a[off] - truth.a[off])) < 0.08
        assert np.max(np.abs(b[off] - truth.b[off])) < 0.08


    def test_no_covariates_equals_plain_matrix(self):
        rng = np.random.default_rng(1)
        truth = true_params(rng, p=0)
        data = simulate(truth, 5000, rng)
        fit = M.fit_patient(data, None, 1e-8, 1.0)
        counts = data.counts()
        freq = counts / counts.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(fit.matrix(), freq, atol=1e-5)
        # zero slopes with covariates present also give the matrix
        x = rng.standard_normal((data.n, 2))
        with_x = M.TransitionData(data.source, data.dest, x, K)
        fit_x = M.fit_patient(with_x, None, 1e-8, 1e12)
        np.testing.assert_allclose(fit_x.matrix(), freq, atol=1e-4)
        assert np.abs(fit_x.b).max() < 1e-6


    def test_prior_pulls_towards_cohort(self):
        rng = np.random.default_rng(2)
        truth = true_params(rng)
        data = simulate(truth, 500, rng)
        prior = M.Params.zeros(K, 2)
        prior.b[:] = 0.0
        weak = M.fit_patient(data, prior, 1e-3, 1e-3)
        strong = M.fit_patient(data, prior, 1e6, 1e6)
        assert np.abs(strong.b).max() < 1e-3 < np.abs(weak.b).max()


    def test_deviation_recovers_shift_and_is_near_zero_without_one(self):
        rng = np.random.default_rng(3)
        truth = true_params(rng)
        ref = simulate(truth, 20000, rng)
        fit = M.fit_patient(ref, None, 1.0, 10.0)
        same = simulate(truth, 2000, rng)
        shifted = truth.copy()
        d = np.zeros((K, K))
        d[0, 1], d[0, 2] = 0.8, -0.8
        d[2, 3], d[2, 0] = 0.6, -0.6
        shifted.a = truth.a + d
        other = simulate(shifted, 2000, rng)
        null = S.deviation(fit, same, 1.0)
        alt = S.deviation(fit, other, 1.0)
        assert alt["deviation_kl"] > 10 * null["deviation_kl"]
        est = alt["_d_a"]
        self.assertAlmostEqual(est[0, 1] - est[0, 2], 1.6, delta=0.35)


    def test_calibrated_deviation_not_inflated_by_short_reference(self):
        """Test segment drawn from the reference model (700 transitions per minute, 3-minute test segment, slowly
        drifting covariates): the raw deviation grows as the reference shortens, the calibrated excess stays near 0."""
        la, lb = 10.0, 300.0
        refit = lambda d: M.fit_patient(d, None, la, lb)
        score = lambda m, d: S.deviation(m, d, la)["deviation_kl"]
        raw_means = {}
        for minutes in (5, 7, 10, 15, 25):
            rng = np.random.default_rng(minutes)
            truth = true_params(rng, slope=0.3)
            raw, excess = [], []
            for _ in range(6):
                ref = simulate(truth, 700 * minutes, rng)
                value = score(refit(ref), simulate(truth, 2100, rng))
                masks = S.sliding_blocks(np.arange(ref.n) // 700, 3)
                null = [score(refit(ref.subset(~m)), ref.subset(m)) for m in masks]
                raw.append(value)
                excess.append(S.calibrate(value, np.array(null), min_blocks=1)[0])
            raw_means[minutes] = np.mean(raw)
            self.assertLess(abs(np.mean(excess)), 0.006, minutes)
        self.assertGreater(raw_means[5], 3 * raw_means[25])

    def test_coupling_change_detects_slope_change(self):
        rng = np.random.default_rng(4)
        truth = true_params(rng, slope=0.2)
        ref = simulate(truth, 20000, rng, rho=0.9)
        fit = M.fit_patient(ref, None, 1.0, 10.0)
        same = simulate(truth, 3000, rng, rho=0.9)
        changed = truth.copy()
        changed.b = truth.b * -2
        diff = simulate(changed, 3000, rng, rho=0.9)
        assert S.coupling_change(fit, diff, 1.0, 10.0)["coupling_gain"] > \
            5 * S.coupling_change(fit, same, 1.0, 10.0)["coupling_gain"]


    def test_standardised_surprise_centred_under_null(self):
        rng = np.random.default_rng(5)
        truth = true_params(rng)
        ref = simulate(truth, 14000, rng)
        blocks = np.arange(ref.n) // 2000
        refit = lambda d: M.fit_patient(d, None, 1.0, 10.0)
        null = S.held_out_block_losses(ref, blocks, refit)
        fit = refit(ref)
        zs = [S.standardised_surprise(fit, simulate(truth, 2000, rng), null)["surprise_z"] for _ in range(10)]
        assert abs(np.mean(zs)) < 1.5


    def test_cohort_prior_averages_units(self):
        rng = np.random.default_rng(6)
        truth = true_params(rng)
        units = [simulate(truth, 4000, rng) for _ in range(4)]
        prior = M.cohort_prior(units, lam=1.0)
        a, b = centred(prior)
        off = ~np.eye(K, dtype=bool)
        assert np.max(np.abs(b[off] - truth.b[off])) < 0.25


    def test_tensor_reference_is_a_distribution(self):
        rng = np.random.default_rng(7)
        truth = true_params(rng, p=0)
        data = simulate(truth, 3000, rng)
        w = rng.dirichlet(np.ones(4), data.n)
        td = M.TransitionData(data.source, data.dest, w, K)
        P = T.fit(td, 10.0)
        np.testing.assert_allclose(P.sum(axis=2), 1.0)
        assert np.isfinite(T.log_prob(P, td)).all()


    def test_collapse_runs_and_transitions(self):
        labels = np.array([0, 0, 1, 1, 1, 0, 2, 2, -1, 2, 3])
        runs = design.collapse_runs(labels, sfreq=10.0, unlabelled=-1)
        table = design.transition_table(runs)
        assert table.source.tolist() == [0, 1, 0, 2]
        assert table.dest.tolist() == [1, 0, 2, 3]
        self.assertAlmostEqual(table.dwell_s.iloc[0], 0.2)


    def test_cardiac_series_regular_beats(self):
        r = np.cumsum(np.full(200, 1.0))
        r[1::2] += 0.02                              # alternating 0.98 / 1.02 s IBIs
        series = cardiac.beat_series(r)
        hr = series.hr.dropna()
        assert hr.between(59, 61).all()
        assert np.exp(series.ln_rmssd.dropna()).between(39, 41).all()
        ph = cardiac.phase(np.array([50.5]), r)
        self.assertAlmostEqual(ph.dist_to_r_s.iloc[0], 0.48, delta=0.03)

    def test_api_end_to_end(self):
        rng = np.random.default_rng(8)
        truth = true_params(rng, p=0)
        designs = {}
        for s in range(4):
            sim = simulate(truth, 4800, rng)
            labels = np.r_[sim.source, sim.dest[-1]]
            t = np.cumsum(rng.uniform(0.03, 0.15, len(labels)))
            runs = design.collapse_runs(labels, times=t)
            tr = api.build_design(runs, 4)
            r = np.arange(0.5, t[-1] + 1, 0.85)
            tr = api.add_cardiac_covariates(tr, r)
            tr["minute"] = (tr.time_s // 60).astype(int)
            tr["ref"] = tr.minute < tr.minute.max() * 0.7
            designs[s] = api.zscore(tr, ["hr_l0", "rm_l0"], tr.ref)
        cols = []
        prior, models = api.fit_reference(designs, cols, 10.0, 100.0)
        res = api.score_segment(models[0], prior, designs[0], ~designs[0].ref, cols, 10.0, 100.0)
        self.assertGreater(res["n_null_minutes"], 3)
        self.assertTrue(np.isfinite(res["deviation_kl_excess"]))
        self.assertEqual(len(api.coupling_summary(models, cols, list("ABCD"))), 0)


if __name__ == "__main__":
    unittest.main()
