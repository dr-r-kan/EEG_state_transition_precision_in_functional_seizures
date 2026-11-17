"""Sensitivity analysis: interpolation per seizure, the filtered bundle, and the comparison with the registered run."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synthetic_release import SyntheticSpec, write_release  # noqa: E402

from fsms import checkpoint as cp  # noqa: E402
from fsms import release as R  # noqa: E402
from fsms import sensitivity as S  # noqa: E402
from fsms.stats import run_statistics  # noqa: E402


def chunk(index, start, end, fraction):
    return {"index": index, "start_s": start, "end_s": end, "interpolated_fraction": fraction, "status": "ok"}


def manifest_row(participant, start, end, path):
    return {"participant": participant, "condition": "preict", "file_path": path, "crop_start_seconds": start,
            "crop_end_seconds": end}


class InterpolationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.qc = Path(self.tmp.name)
        chunks = [chunk(0, 0, 480, 0.05), chunk(1, 480, 960, 0.20), chunk(2, 960, 1440, 0.02), chunk(3, 1440, 1920, 0.5)]
        (self.qc / "Pa_snips.json").write_text(json.dumps({"pyprep": {"chunks": chunks}}), encoding="utf-8")
        unknown = [chunk(0, 0, 480, 0.05), {**chunk(1, 480, 960, None), "status": "skipped_toomanybad"}]
        (self.qc / "Pb_snips.json").write_text(json.dumps({"pyprep": {"chunks": unknown}}), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def table(self, statistic="max"):
        manifest = pd.DataFrame([
            manifest_row("Pa", 0, 1200, "X:\\a1.mat"),           # chunks 0, 1, 2 overlap -> max 0.20
            manifest_row("Pa", 100, 400, "X:\\a2.mat"),          # chunk 0 only -> 0.05
            manifest_row("Pa", 1500, 1900, "X:\\a3.mat"),        # chunk 3 only -> 0.5
            manifest_row("Pb", 0, 900, "X:\\b1.mat"),            # an overlapping chunk has no fraction -> unknown
            {**manifest_row("Pa", 0, 10, "X:\\ii.mat"), "condition": "II"}])
        return S.event_interpolation(manifest, self.qc, statistic).set_index("file_path")

    def test_max_over_overlapping_chunks_and_unknowns(self):
        t = self.table()
        self.assertEqual(len(t), 4)                                 # interictal rows are not scored
        self.assertAlmostEqual(t.loc["X:\\a1.mat", "fraction"], 0.20)
        self.assertAlmostEqual(t.loc["X:\\a2.mat", "fraction"], 0.05)
        self.assertAlmostEqual(t.loc["X:\\a3.mat", "fraction"], 0.5)
        self.assertTrue(t.loc["X:\\b1.mat", "unknown"])
        self.assertFalse(t.loc["X:\\a1.mat", "unknown"])

    def test_mean_is_overlap_weighted(self):
        t = self.table("mean")
        expected = (0.05 * 480 + 0.20 * 480 + 0.02 * 240) / 1200
        self.assertAlmostEqual(t.loc["X:\\a1.mat", "fraction"], expected)

    def test_recordings_to_drop_uses_the_pseudonym_key(self):
        private = self.qc / "private"
        private.mkdir()
        pd.DataFrame({"kind": ["recording"] * 4 + ["participant"], "source": ["x:/a1.mat", "X:\\a2.mat", "X:\\a3.mat",
                                                                               "X:\\b1.mat", "Pa"],
                      "pseudonym": ["P001_R01", "P001_R02", "P001_R03", "P002_R01", "P001"]}).to_csv(
            private / "pseudonym_key.csv", index=False)
        drop = S.recordings_to_drop(self.table().reset_index(), private, 0.10)
        self.assertEqual(drop, {"P001_R01", "P001_R03", "P002_R01"})                 # 0.20, 0.5 and unknown
        self.assertEqual(S.recordings_to_drop(self.table().reset_index(), private, 0.30), {"P001_R03", "P002_R01"})


class FilteredBundleTests(unittest.TestCase):
    def test_dropped_seizures_become_ineligible_and_participants_are_recomputed(self):
        with tempfile.TemporaryDirectory() as t:
            release = write_release(Path(t) / "release", SyntheticSpec(n_fs=10, n_es=8, n_dd=3, seed=5), prereg_id="abc12")
            events = pd.read_csv(release / "events.csv", keep_default_na=False)
            participants = pd.read_csv(release / "participants.csv", keep_default_na=False)
            per = events[events.eligible_matrix.astype(str) == "True"].groupby("participant_id").recording_id.apply(list)
            only_one = next(p for p, r in per.items() if len(r) == 1)
            drop = {per[only_one][0], per[next(p for p, r in per.items() if len(r) > 1 and p != only_one)][0]}
            removed = S.filtered_bundle(release, Path(t) / "filtered", drop)
            e2 = pd.read_csv(Path(t) / "filtered" / "events.csv", keep_default_na=False)
            p2 = pd.read_csv(Path(t) / "filtered" / "participants.csv", keep_default_na=False)
            hit = e2[e2.recording_id.isin(drop)]
            self.assertFalse(hit.eligible_matrix.any())
            self.assertTrue((hit.exclusion_reason_matrix == S.REASON).all())
            self.assertEqual(int(e2.eligible_matrix.sum()), int(events.eligible_matrix.astype(str).eq("True").sum()) - 2)
            lost = p2[(p2.participant_id == only_one)].iloc[0]
            self.assertFalse(lost.eligible_matrix)
            self.assertEqual(lost.exclusion_reason_matrix, "no_eligible_seizure")
            self.assertEqual(sum(removed["matrix"]["participants_lost_by_group"].values()), 1)
            self.assertEqual(int(p2.eligible_matrix.sum()), int(participants.eligible_matrix.astype(str).eq("True").sum()) - 1)
            self.assertFalse((Path(t) / "filtered" / cp.CHECKPOINT_NAME).exists())
            self.assertTrue((Path(t) / "filtered" / "windows.csv.gz").exists())

    def test_nothing_dropped_reproduces_the_registered_statistics(self):
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            release = write_release(tmp / "release", SyntheticSpec(n_fs=12, n_es=9, n_dd=3, seed=8), prereg_id="abc12")
            S.filtered_bundle(release, tmp / "filtered", set())
            R.write_manifest(tmp / "filtered")
            cp.write(tmp / "filtered", {"min_reference_transitions": 300}, "abc12")
            run_statistics(release, tmp / "a", "abc12", n_bootstrap=20)
            run_statistics(tmp / "filtered", tmp / "b", "abc12", n_bootstrap=20)
            table = S.compare(tmp / "a", tmp / "b")
            self.assertEqual(set(table.representation), {"matrix", "tensor"})
            self.assertEqual(set(table.family), {"A1 interaction", "A1 group at final minute", "A2 change test",
                                                 "A3 time x group", "A4 logistic (LR)"})
            self.assertEqual(len(table), 2 * (4 * 3 + 2 + 3))
            self.assertTrue(table.same_conclusion.all())
            self.assertTrue(((table.p_holm_primary - table.p_holm_sensitivity).abs() < 1e-9).all())
            text = S.render(table, {"removed": {"matrix": {"seizures": {"FS": 0, "ES": 0}, "seizures_by_group": {},
                                                           "participants_lost_by_group": {}}}}, 0.1, "max")
            self.assertIn("Not preregistered", text)


if __name__ == "__main__":
    unittest.main()
