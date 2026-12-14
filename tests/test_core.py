"""Tests of metric boundaries, invariants, data separation, and reproducibility."""

from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uncertainty_lab import core


class MetricsTests(unittest.TestCase):
    def test_perfect_predictions(self):
        values = core.metrics([0.0, 1.0], [0, 1])
        self.assertEqual(values["accuracy"], 1.0)
        self.assertEqual(values["brier"], 0.0)
        self.assertEqual(values["ece"], 0.0)
        self.assertLess(values["nll"], 1e-12)

    def test_fully_wrong_predictions(self):
        values = core.metrics([1.0, 0.0], [0, 1])
        self.assertEqual(values["accuracy"], 0.0)
        self.assertEqual(values["brier"], 1.0)
        self.assertEqual(values["ece"], 1.0)
        self.assertGreater(values["nll"], 30.0)

    def test_confidence_bin_edges_and_empty_bins(self):
        rows = core.calibration_bins([0.5, 0.6, 1.0], [1, 1, 1])
        self.assertEqual(sum(row["count"] for row in rows), 3)
        self.assertEqual(rows[5]["count"], 1)
        self.assertEqual(rows[6]["count"], 1)
        self.assertEqual(rows[9]["count"], 1)
        self.assertIsNone(rows[0]["accuracy"])

    def test_invalid_inputs(self):
        for probability, labels in (([], []), ([0.2], []), ([float("nan")], [0]), ([1.1], [0]), ([0.5], [2])):
            with self.assertRaises(ValueError):
                core.metrics(probability, labels)

    def test_full_coverage_matches_error_rate(self):
        probability, labels = [0.2, 0.6, 0.9, 0.1], [0, 0, 1, 1]
        risk = core.selective_risk(probability, labels, 1.0)
        self.assertAlmostEqual(risk["risk"], 1 - core.metrics(probability, labels)["accuracy"])

    def test_no_accepted_examples_has_undefined_risk(self):
        result = core.threshold_risk([0.5, 0.6], [0, 1], 0.9)
        self.assertEqual(result["coverage"], 0.0)
        self.assertIsNone(result["risk"])

    def test_stable_logistic_at_extremes(self):
        self.assertEqual(core.sigmoid(-1000), 0.0)
        self.assertEqual(core.sigmoid(1000), 1.0)


class ExperimentTests(unittest.TestCase):
    def test_split_reproducibility_and_independent_streams(self):
        left = core.make_split(11, "calibration", 10)
        self.assertEqual(left, core.make_split(11, "calibration", 10))
        right = core.make_split(11, "id_test", 10)
        self.assertNotEqual([row.logit for row in left], [row.logit for row in right])
        self.assertTrue({row.row_id for row in left}.isdisjoint(row.row_id for row in right))

    def test_temperature_fit_receives_only_calibration(self):
        with patch.object(core, "fit_temperature", wraps=core.fit_temperature) as fit:
            core.run_seed(11, 50, 80)
        fit.assert_called_once()
        rows = fit.call_args.args[0]
        self.assertEqual(len(rows), 50)
        self.assertTrue(all(":calibration:" in row.row_id for row in rows))

    def test_heldout_perturbation_does_not_change_fitted_temperature(self):
        original = core.run_seed(23, 50, 80)
        generator = core.make_split

        def altered(seed, split, size):
            rows = generator(seed, split, size)
            return rows if split == "calibration" else [replace(row, label=1-row.label) for row in rows]

        with patch.object(core, "make_split", side_effect=altered):
            changed = core.run_seed(23, 50, 80)
        self.assertEqual(original["temperature"], changed["temperature"])
        self.assertNotEqual(original["metrics"][0]["accuracy"], changed["metrics"][0]["accuracy"])

    def test_scaling_preserves_classes_and_fixed_coverage_risk(self):
        rows = core.make_split(37, "id_test", 300)
        labels = [row.label for row in rows]
        raw, stretched = core.probabilities(rows), core.probabilities(rows, 2.5)
        self.assertEqual([value >= 0.5 for value in raw], [value >= 0.5 for value in stretched])
        for coverage in (0.1, 0.25, 0.5, 1.0):
            self.assertEqual(core.selective_risk(raw, labels, coverage), core.selective_risk(stretched, labels, coverage))


if __name__ == "__main__":
    unittest.main()
