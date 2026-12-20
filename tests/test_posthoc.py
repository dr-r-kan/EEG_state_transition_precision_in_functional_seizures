"""Post hoc analyses: the divergence decomposition, the vigilance helpers and the step runner (synthetic data only)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from fsms.config import Config
from fsms.ledger import Ledger
from fsms.posthoc import biomarker, common, runner
from fsms.release import LeakageError


class DecompositionTests(unittest.TestCase):
    def test_chain_rule_splits_are_exact(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            counts = rng.integers(0, 6, (4, 4, 4)).astype(float) * biomarker.OFF[:, None, :]
            reference = rng.integers(5, 40, (4, 4, 4)).astype(float) * biomarker.OFF[:, None, :]
            terms = biomarker._terms(counts, reference)
            if terms is None:
                continue
            self.assertAlmostEqual(terms["D_joint"], terms["cortical_PE"] + terms["coupling_PE"], places=10)
            self.assertAlmostEqual(terms["D_joint"], terms["policy_PE"] + terms["B_tensor_PE"], places=10)
            self.assertGreaterEqual(terms["D_joint"], -1e-12)

    def test_identical_window_has_low_surprise(self):
        reference = np.full((4, 4), 50.0) * biomarker.OFF
        same = reference / 10
        skewed = np.zeros((4, 4))
        skewed[0, 1] = skewed[1, 0] = 20
        P = biomarker._probs(reference)
        self.assertLess(biomarker._cross_entropy(same, P) - biomarker._own_entropy(same),
                        biomarker._cross_entropy(skewed, P) - biomarker._own_entropy(skewed))


class HelperTests(unittest.TestCase):
    def test_night(self):
        hours = pd.Series([21.9, 22.0, 3.5, 6.99, 7.0, np.nan])
        self.assertEqual(common.is_night(hours).tolist()[:5], [0.0, 1.0, 1.0, 1.0, 0.0])
        self.assertTrue(np.isnan(common.is_night(hours).iloc[5]))

    def test_rr_sidecar(self):
        path = common.rr_sidecar("X:/run/heppy_output/eeg/ABC_pp_raw.fif")
        self.assertEqual(path.as_posix(), "X:/run/heppy_output/ecg_qc/ABC_rpeaks_corrected.csv")

    def test_onset_clock_hours(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "db.csv"
            pd.DataFrame({"source": ["a", "a"], "source_sheet": ["s", "s"], "source_row": [1, 2],
                          "event_number": [1, 1], "time_basis": ["edf_header_clock", "offset"],
                          "raw_start": ["23:30:00", ""], "edf_start": ["", "2020-01-01 08:00:00"],
                          "start": ["", "01:15:00"]}).to_csv(db, index=False)
            hours = common.onset_clock_hours(db).set_index("source_row").clock_hour
            self.assertAlmostEqual(hours[1], 23.5)
            self.assertAlmostEqual(hours[2], 9.25)


class RunnerTests(unittest.TestCase):
    """The runner skips current steps, reruns forced steps and everything downstream, and audits its results."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        data, run = root / "data", root / "run"
        data.mkdir()
        (data / "analysis_database.csv").write_text("source\nx\n", encoding="utf-8")
        cfg = root / "study.json"
        cfg.write_text(json.dumps({"schema": "fsms-config/1", "name": "t",
                                   "paths": {"data_root": str(data), "run_root": str(run)}}), encoding="utf-8")
        self.config = Config.load(cfg)
        ledger = Ledger(self.config.state_dir)
        dummy = run / "dummy.txt"
        dummy.parent.mkdir(parents=True, exist_ok=True)
        dummy.write_text("x", encoding="utf-8")
        for stage in ("stats", "release"):
            ledger.mark_done(stage, f"fp-{stage}", [dummy])
        self.config.vg_dir.mkdir(parents=True)
        pd.DataFrame({"participant": ["SRCPATIENT01"], "file_path": ["X:/clips/SRCPATIENT01_seizure.fif"]}) \
            .to_csv(self.config.manifest_mat, index=False)
        self.config.release_dir.mkdir(parents=True)
        pd.DataFrame({"participant_id": ["P001"]}).to_csv(self.config.release_dir / "participants.csv", index=False)
        self.calls: list[str] = []

        def make(name, text):
            def run_step(inputs):
                self.calls.append(name)
                out = inputs.results / name
                out.mkdir(parents=True, exist_ok=True)
                (out / "table.csv").write_text(text, encoding="utf-8")
            return run_step

        self.steps = {
            "a": runner.Step("a", ("fsms/posthoc/common.py",), ("release",), (), make("a", "participant_id\nP001\n"),
                             lambda i: [i.results / "a" / "table.csv"]),
            "b": runner.Step("b", ("fsms/posthoc/common.py",), (), ("a",), make("b", "v\n1\n"),
                             lambda i: [i.results / "b" / "table.csv"]),
        }

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, **kwargs):
        with mock.patch.object(runner, "STEPS", self.steps), mock.patch.object(runner, "STEP_ORDER", ("a", "b")):
            return runner.run(self.config, **kwargs)

    def test_idempotent_force_and_downstream(self):
        self.assertEqual(self._run(), {"a": "ran", "b": "ran"})
        self.assertEqual(self._run(), {"a": "skipped", "b": "skipped"})
        self.assertEqual(self._run(force="a"), {"a": "ran", "b": "ran"})
        self.assertEqual(self._run(only="a"), {"a": "skipped"})
        manifest = json.loads((self.config.run_root / "posthoc" / "results_manifest.json").read_text())
        self.assertEqual(sorted(manifest["files"]), ["a/table.csv", "b/table.csv"])

    def test_changed_registered_stage_reruns(self):
        self._run()
        dummy = self.config.run_root / "dummy.txt"
        Ledger(self.config.state_dir).mark_done("release", "fp-release-changed", [dummy])
        self.assertEqual(self._run(), {"a": "ran", "b": "ran"})

    def test_requires_registered_stats(self):
        (self.config.state_dir / "stats.done.json").unlink()
        with self.assertRaises(common.PosthocError):
            self._run()

    def test_leak_fails_audit(self):
        self.steps["b"] = runner.Step("b", ("fsms/posthoc/common.py",), (), ("a",),
                                      lambda i: ((i.results / "b").mkdir(parents=True, exist_ok=True),
                                                 (i.results / "b" / "table.csv").write_text("SRCPATIENT01\n")),
                                      lambda i: [i.results / "b" / "table.csv"])
        with self.assertRaises(LeakageError):
            self._run()


if __name__ == "__main__":
    unittest.main()
