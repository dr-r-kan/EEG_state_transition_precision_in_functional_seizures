"""Exploratory HMM study layer: binning, reference grammar, model choice, quality rule and clinical-link tables."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fsms.exploratory import hmm, hmm_report, hmm_study, postictal  # noqa: E402


def cache(duration_s: float, times: list[float], states: list[int], sfreq: float = 100.0) -> dict:
    """A transition cache whose state sequence is ``states`` (1-based), changing at ``times``."""
    return {"sfreq": sfreq, "n_samples": int(duration_s * sfreq),
            "sample": (np.asarray(times) * sfreq).astype(np.int64) + 1,
            "from": np.asarray(states[:-1], dtype=np.int16), "to": np.asarray(states[1:], dtype=np.int16)}


class BinTests(unittest.TestCase):
    identity = np.arange(4)

    def test_preictal_bins_are_aligned_to_the_end(self):
        result = hmm_study.bin_record(cache(40.0, [2.0, 12.0, 39.0], [1, 2, 3, 4]), self.identity, "preict", pd.DataFrame(), 5.0)
        self.assertEqual(result["counts"].shape, (2, 4, 4))            # 40 s -> two 15-s bins, the first 10 s are dropped
        np.testing.assert_allclose(result["rel_time_s"], [-22.5, -7.5])
        self.assertEqual(result["counts"][0].sum(), 1)                  # the change at 12 s
        self.assertEqual(result["counts"][0][1, 2], 1)
        self.assertEqual(result["counts"][1][2, 3], 1)                  # the change at 39 s

    def test_other_recordings_are_aligned_to_the_start(self):
        result = hmm_study.bin_record(cache(40.0, [2.0, 12.0, 39.0], [1, 2, 3, 4]), self.identity, "postict", pd.DataFrame(), 5.0)
        np.testing.assert_allclose(result["rel_time_s"], [7.5, 22.5])
        self.assertEqual(result["counts"][0].sum(), 2)                  # 39 s lies in the dropped remainder
        self.assertEqual(result["counts"][1].sum(), 0)
        self.assertTrue(np.isnan(result["csi_z"]).all())

    def test_labels_are_mapped_to_canonical_order_and_short_recordings_are_skipped(self):
        swapped = np.array([1, 0, 2, 3])
        result = hmm_study.bin_record(cache(15.0, [3.0], [1, 2]), swapped, "ii", pd.DataFrame(), 5.0)
        self.assertEqual(result["counts"][0][1, 0], 1)
        self.assertIsNone(hmm_study.bin_record(cache(10.0, [3.0], [1, 2]), swapped, "ii", pd.DataFrame(), 5.0))

    def test_cardiac_indices_are_interpolated_at_bin_centres(self):
        native = pd.DataFrame({"event_time_s": np.arange(0, 31.0), "csi_z": np.arange(0, 31.0), "cpi_z": 1.0})
        result = hmm_study.bin_record(cache(30.0, [3.0], [1, 2]), self.identity, "ii", native, 5.0)
        np.testing.assert_allclose(result["csi_z"], [7.5, 22.5])
        np.testing.assert_allclose(result["cpi_z"], [1.0, 1.0])

    def test_reference_leaves_the_own_bin_out(self):
        reference = np.array([[0, 30, 10.0], [5, 0, 5], [8, 2, 0]])
        own = np.zeros((2, 3, 3))
        own[1, 0, 1] = 30
        logs = hmm_study.log_reference(reference, own)
        np.testing.assert_allclose(np.exp(logs[0, 0, 1:]), [30.5 / 41, 10.5 / 41])
        np.testing.assert_allclose(np.exp(logs[1, 0, 1:]), [0.5 / 11, 10.5 / 11])
        np.testing.assert_allclose(np.exp(hmm_study.log_reference(reference))[1], [5.5 / 11, 1.0, 5.5 / 11])


class SelectionTests(unittest.TestCase):
    def test_participants_stay_in_one_fold(self):
        participants = np.repeat([f"p{i}" for i in range(23)], 3)
        folds = hmm_study.participant_folds(participants, 5, 1)
        self.assertEqual(len(set(folds)), 5)
        self.assertTrue(all(len(set(folds[participants == p])) == 1 for p in set(participants)))
        np.testing.assert_array_equal(folds, hmm_study.participant_folds(participants, 5, 1))

    def test_one_standard_error_rule_prefers_the_smaller_model(self):
        rows = []
        for fold, noise in enumerate([0.02, -0.03, 0.01, -0.02, 0.02]):
            rows += [{"value": 2, "fold": fold, "score": -1.50 + noise}, {"value": 3, "fold": fold, "score": -1.20 - noise},
                     {"value": 4, "fold": fold, "score": -1.199 + noise}]
        self.assertEqual(hmm_study.one_se_choice(pd.DataFrame(rows), "value"), 3)
        clear = pd.DataFrame([{"value": v, "fold": f, "score": s + 0.001 * f} for f in range(5) for v, s in ((2, -2.0), (3, -1.5), (4, -1.0))])
        self.assertEqual(hmm_study.one_se_choice(clear, "value"), 4)


    def test_elbow_rule_matches_the_microstate_rule(self):
        curve = {2: -213.58, 3: -213.20, 4: -212.68, 5: -212.48, 6: -212.33}
        table = pd.DataFrame([{"n_regimes": k, "fold": f, "score": v + 0.01 * f} for k, v in curve.items() for f in range(5)])
        self.assertEqual(hmm_study.elbow_choice(table, "n_regimes"), 4)
        falling = pd.DataFrame([{"n_regimes": k, "fold": 0, "score": -float(k) ** 2} for k in (2, 3, 4, 5)])
        self.assertEqual(hmm_study.elbow_choice(falling, "n_regimes"), 4)        # concave: a bend above the chord
        convex = pd.DataFrame([{"n_regimes": k, "fold": 0, "score": float(k) ** 2} for k in (2, 3, 4, 5)])
        self.assertEqual(hmm_study.elbow_choice(convex, "n_regimes"), 5)         # nothing above the chord: best score
        self.assertEqual(hmm_study.elbow_choice(convex[convex.n_regimes < 4], "n_regimes"), 3)


class QualityRuleTests(unittest.TestCase):
    def test_segment_rule_matches_the_registered_rule(self):
        with tempfile.TemporaryDirectory() as t:
            chunks = [{"start_s": 0, "end_s": 300, "status": "ok", "interpolated_fraction": 0.2},
                      {"start_s": 300, "end_s": 600, "status": "ok", "interpolated_fraction": 0.6},
                      {"start_s": 600, "end_s": 900, "status": "failed", "interpolated_fraction": None},
                      {"start_s": 900, "end_s": 1200, "status": "ransac_fallback", "interpolated_fraction": 0.5}]
            (Path(t) / "P1_snips.json").write_text(json.dumps({"qc": {"pyprep": {"chunks": chunks}}}), encoding="utf-8")
            manifest = pd.DataFrame({"participant": "P1", "file_path": ["a", "b", "c", "d", "e"],
                                     "crop_start_seconds": [0, 250, 650, 900, 2000], "crop_end_seconds": [300, 350, 700, 1200, 2100]})
            quality = postictal.segment_quality(manifest, Path(t), 0.5, {"failed", "skipped_toomanybad"})
        self.assertEqual(list(quality.excluded), [False, True, True, False, True])
        self.assertEqual(list(quality.reason), ["", "interpolation_above_limit", "chunk_status", "", "interpolation_unknown"])
        self.assertEqual(list(quality.n_chunks), [1, 2, 1, 1, 0])


def synthetic_study(seed: int = 0):
    """Bins of 24 participants: regime 2 is common before and after FS seizures only."""
    rng = np.random.default_rng(seed)
    records, bins, posterior = [], [], []
    for p in range(24):
        group = ("FS", "ES", "DD")[p % 3]
        events = {"FS": ["FS", "FS"], "ES": ["ES"], "DD": ["FS", "ES"]}[group]
        plan = [("interictal", "", "", "")]
        for e, event_type in enumerate(events):
            semiology = ("hypo" if p % 2 else "hyper") if event_type == "FS" else "hyper"
            plan += [("preictal", event_type, semiology, f"p{p}|e{e}"), ("postictal", event_type, semiology, f"p{p}|e{e}")]
        for period, event_type, semiology, key in plan:
            seq, n = len(records), 40
            records.append({"seq": seq, "participant": f"p{p}", "group": group, "period": period, "event_type": event_type,
                            "semiology": semiology, "event_key": key, "n_bins": n})
            share = 0.1 if period == "interictal" else (0.7 if event_type == "FS" else 0.2)
            second = np.clip(share + rng.normal(0, 0.05, n), 0.01, 0.99)
            posterior.append(np.column_stack([1 - second, second]))
            relative = hmm_study.BIN_S * (np.arange(n) + 0.5) - (n * hmm_study.BIN_S if period == "preictal" else 0)
            bins.append(pd.DataFrame({"seq": seq, "bin": np.arange(n), "rel_time_s": relative, "n_transitions": 100,
                                      "tempo": 0.0, "csi_z": second * 2 + rng.normal(0, 0.1, n), "cpi_z": rng.normal(0, 1, n)}))
    return pd.concat(bins, ignore_index=True), pd.DataFrame(records), np.concatenate(posterior)


class LinkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bins, cls.records, cls.posterior = synthetic_study()
        cls.tables = hmm_study.link_tables(cls.bins, cls.records, cls.posterior)

    def test_occupancy_is_averaged_per_recording_then_per_participant(self):
        occupancy = self.tables["occupancy_by_participant"]
        row = occupancy[(occupancy.participant == "p0") & (occupancy.period == "preictal")].iloc[0]
        self.assertEqual(row.n_recordings, 2)
        sequences = self.records[(self.records.participant == "p0") & (self.records.period == "preictal")].seq
        expected = np.mean([self.posterior[(self.bins.seq == s).to_numpy(), 1].mean() for s in sequences])
        self.assertAlmostEqual(row.R2, expected, places=12)
        np.testing.assert_allclose(occupancy.R1 + occupancy.R2, 1.0)

    def test_group_and_period_tests_find_the_built_in_effect(self):
        group = self.tables["group_tests"].set_index(["measure", "regime"])
        self.assertLess(group.loc[("preictal", "R2"), "p"], 1e-6)
        self.assertGreater(group.loc[("preictal", "R2"), "estimate"], 0.4)
        self.assertGreater(group.loc[("interictal", "R2"), "p"], 0.01)
        self.assertEqual(group.loc[("preictal", "R2"), "n_fs"], 8)
        period = self.tables["period_tests"].set_index(["group", "contrast", "regime"])
        self.assertAlmostEqual(period.loc[("FS", "preictal - interictal", "R2"), "mean"], 0.6, delta=0.03)
        self.assertGreater(period.loc[("FS", "postictal - preictal", "R2"), "p"], 0.01)

    def test_paired_semiology_timecourse_and_autonomic_tables(self):
        paired = self.tables["dd_paired_tests"].set_index(["period", "regime"])
        self.assertEqual(paired.loc[("preictal", "R2"), "n"], 8)
        self.assertAlmostEqual(paired.loc[("preictal", "R2"), "mean"], 0.5, delta=0.03)
        semiology = self.tables["semiology_tests"]
        fs = semiology[(semiology.event_type == "FS") & (semiology.period == "preictal") & (semiology.regime == "R2")].iloc[0]
        self.assertEqual(fs.n_hypo + fs.n_hyper, 16)
        timecourse = self.tables["timecourse"]
        self.assertEqual(sorted(timecourse.minute[timecourse.period == "preictal"].unique()), list(range(-10, 0)))
        self.assertEqual(sorted(timecourse.minute[timecourse.period == "postictal"].unique()), list(range(1, 11)))
        self.assertEqual(set(timecourse.cohort), {"FS only", "ES only", "DD FS", "DD ES"})
        autonomic = self.tables["autonomic_tests"]
        csi = autonomic[(autonomic.period == "all") & (autonomic["index"] == "csi_z")].iloc[0]
        self.assertGreater(csi["mean"], 0.2)                             # CSI was built to rise with regime 2
        self.assertLess(csi.p, 1e-4)

    def test_report_and_figures_are_written_without_source_identifiers(self):
        model = {"bin_s": 15.0, "n_regimes": 2, "phases": 1, "folds": 5, "converged": True, "start_logliks": [-1.0, -2.0],
                 "params": {"theta": np.zeros((2, 4, 4)).tolist(), "mu": [[0.0], [0.1]], "var": [[1.0], [1.0]],
                            "pi0": [0.5, 0.5], "stay": [0.9, 0.8], "switch": [[0, 1], [1, 0]], "phases": 1}}
        selection = pd.DataFrame([{"n_regimes": s, "phases": 1, "fold": f, "score": -1.0 - 0.1 / s} for s in (2, 3) for f in range(5)])
        context = {"model": model, "states": ["A", "B", "C", "F"], "agreement_grammar_only": 0.9,
                   "sample": {p: {"participants": 24, "recordings": 24} for p in hmm_report.PERIODS}, "postictal_prepare": None}
        key = {f"p{i}": f"P{i + 1:03d}" for i in range(24)}
        with tempfile.TemporaryDirectory() as t:
            results = Path(t)
            (results / "tables").mkdir()
            for name, table in self.tables.items():
                hmm_study._pseudonymise(table, key).to_csv(results / "tables" / f"{name}.csv", index=False)
            hmm_report.write(results, self.tables, selection, context)
            report = (results / "hmm_report.md").read_text(encoding="utf-8")
            self.assertIn("Not preregistered", report)
            self.assertNotIn("Checks on the interictal reference", report)
            checks = ReferenceCheckTests()
            checks.setUpClass()
            hmm_report.write(results, {**self.tables, **checks.tables}, selection, context)
            self.assertIn("Checks on the interictal reference", (results / "hmm_report.md").read_text(encoding="utf-8"))
            self.assertTrue((results / "figures" / "timecourse.png").stat().st_size > 1000)
            published = pd.read_csv(results / "tables" / "occupancy_by_participant.csv")
            self.assertTrue(published.participant_id.str.fullmatch(r"P\d{3}").all())
            self.assertNotIn("participant", published.columns)

    def test_agreement_is_invariant_to_relabelling(self):
        self.assertEqual(hmm_study.regime_agreement(self.posterior, self.posterior[:, ::-1]), 1.0)


class ReferenceCheckTests(unittest.TestCase):
    """Peri-ictal recordings carry a real tilt; interictal recordings do not."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(5)
        k = 3
        theta = np.zeros((2, k, k))
        theta[1] = np.array([[0, 1.5, -1.5], [-1.5, 0, 1.5], [1.5, -1.5, 0]])

        def chain(tilts):
            return hmm.Params(tilts, np.zeros((2, 0)), np.ones((2, 0)), np.array([0.5, 0.5]), np.array([0.9, 0.9]),
                              np.array([[0, 1.0], [1.0, 0]]), 1)

        cls.params = chain(theta)
        rest, tilted = chain(np.zeros_like(theta)), chain(np.stack([theta[1], theta[1]]))
        records, blocks = [], []
        for p in range(9):
            reference = hmm_study.log_reference(rng.dirichlet(np.full(k, 5.0), size=k) * 1000)
            periods = ["interictal"] * (1 if p == 8 else 2) + ["preictal", "postictal"]
            for period in periods:
                data, _ = hmm.simulate(rest if period == "interictal" else tilted, reference[None], np.array([30]), 60, rng)
                blocks.append(data.counts)
                records.append({"seq": len(records), "participant": f"p{p}", "group": ("FS", "ES", "DD")[p % 3],
                                "period": period, "duration_s": 450.0, "n_bins": 30})
        cls.records = pd.DataFrame(records)
        cls.counts = np.concatenate(blocks)
        cls.starts = np.r_[0, np.cumsum(cls.records.n_bins)]
        log_ref = []
        for participant, part in cls.records.groupby("participant", sort=False):
            total = sum(cls.counts[cls.starts[s]:cls.starts[s + 1]].sum(axis=0) for s in part.seq[part.period == "interictal"])
            for row in part.itertuples():
                own = cls.counts[cls.starts[row.seq]:cls.starts[row.seq + 1]]
                log_ref.append(hmm_study.log_reference(total, own) if row.period == "interictal"
                               else np.broadcast_to(hmm_study.log_reference(total), own.shape))
        data = hmm.Sequences(cls.counts, np.concatenate(log_ref), np.zeros((len(cls.counts), 0)), cls.starts)
        cls.posterior = hmm.regime_posterior(data, cls.params)
        cls.tables = hmm_study.reference_checks(cls.counts, cls.starts, cls.records, cls.params, cls.posterior, 300)

    def test_control_uses_only_participants_with_two_interictal_recordings(self):
        by_participant = self.tables["control_other_recording_by_participant"]
        self.assertEqual(by_participant.participant.nunique(), 8)
        self.assertNotIn("p8", set(by_participant.participant))
        self.assertEqual(set(by_participant.period), {"interictal", "preictal", "postictal"})
        np.testing.assert_allclose(by_participant.R1 + by_participant.R2, 1.0)

    def test_a_real_change_survives_the_control(self):
        tests = self.tables["control_other_recording_tests"].set_index(["cohort", "contrast", "regime"])
        row = tests.loc[("all", "preictal - interictal", "R2")]
        self.assertEqual(row.n, 8)
        self.assertGreater(row["mean"], 0.8)
        self.assertGreater(row.mean_main_analysis, 0.8)
        self.assertLess(row.p, 1e-6)
        self.assertEqual(tests.loc[("FS", "postictal - interictal", "R2"), "n"], 3)

    def test_reference_size_tables(self):
        size = self.tables["reference_size_by_group"].set_index("group")
        self.assertEqual(size.n.to_dict(), {"FS": 3, "ES": 3, "DD": 3})
        self.assertAlmostEqual(size.loc["FS", "mean_interictal_recordings"], 2.0)
        self.assertAlmostEqual(size.loc["FS", "median_interictal_minutes"], 15.0)
        tests = self.tables["reference_size_tests"]
        self.assertEqual(set(tests.measure), {"preictal", "postictal", "preictal - interictal", "postictal - interictal"})
        self.assertTrue((tests.n == 6).all())
        self.assertTrue(np.isfinite(tests.fs_minus_es_adjusted).all())


if __name__ == "__main__":
    unittest.main()
