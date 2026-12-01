"""
tests/test_step6_comprehensive.py
==================================
Comprehensive Step 6 verification tests:
  - Phase 2: Independent Fuzzy Oracle validation (LOW, MEDIUM, HIGH, URGENT, overlap, boundary)
  - Phase 3: End-to-end ANN-to-Fuzzy parity against Step 4 CSV + Fuzzy Oracle
  - Phase 6: Corrupted model / invalid norm config & recovery
  - Phase 7: All 11 fuzzy rules fire (no dead rules) & grid coverage (no zero-activation gaps)
"""

import csv
import os
import sys
import tempfile
import unittest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.fuzzy import FuzzyMaintenance
from src.prediction import PredictiveMaintenancePipeline
from tests.reference_fuzzy_oracle import oracle_evaluate


class TestIndependentFuzzyOracle(unittest.TestCase):
    """Phase 2: Verify production FuzzyMaintenance against independent pure-Python oracle."""

    @classmethod
    def setUpClass(cls):
        cls.fuzzy = FuzzyMaintenance()

    def test_oracle_parity_across_risk_spectrum(self):
        cases = [
            ("low_risk", 0.0216, 20.0, 40.0, "LOW"),
            ("medium_risk", 0.50, 140.0, 42.0, "MEDIUM"),
            ("high_risk", 0.65, 210.0, 55.0, "HIGH"),
            ("urgent_risk", 0.9999, 260.0, 80.0, "URGENT"),
            ("overlap_case", 0.35, 110.0, 45.0, "MEDIUM"),
            ("lower_boundary", 0.0, 0.0, 0.0, "LOW"),
        ]
        for name, fp, tw, tq, expected_priority in cases:
            with self.subTest(case=name):
                prod = self.fuzzy.evaluate(fault_prob=fp, tool_wear_min=tw, torque_Nm=tq)
                ref = oracle_evaluate(fault_prob=fp, tool_wear_min=tw, torque_Nm=tq)
                self.assertAlmostEqual(prod["severity_index"], ref["severity_index"], delta=0.01)
                self.assertEqual(prod["priority"], ref["priority"])
                self.assertEqual(prod["priority"], expected_priority)


class TestANNToFuzzyParity(unittest.TestCase):
    """Phase 3: Verify end-to-end pipeline against Step 4 CSV (ANN) and Fuzzy Oracle."""

    @classmethod
    def setUpClass(cls):
        cls.pipeline = PredictiveMaintenancePipeline()

    def test_end_to_end_parity_multiple_step4_rows(self):
        csv_path = os.path.join(PROJECT_ROOT, "data", "reports", "step4_test_paired_predictions.csv")
        target_ids = {1, 10, 500, 1091}
        rows = {}
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                idx = int(float(row["split_row_idx"]))
                if idx in target_ids:
                    rows[idx] = row

        self.assertEqual(set(rows.keys()), target_ids)

        for idx in sorted(target_ids):
            r = rows[idx]
            ptype = "M" if float(r["Type_M"]) == 1.0 else ("H" if float(r["Type_H"]) == 1.0 else "L")
            tw = float(r["Tool wear [min]"])
            tq = float(r["Torque [Nm]"])
            with self.subTest(split_row_idx=idx):
                res = self.pipeline.predict(
                    product_type=ptype,
                    air_temp_K=float(r["Air temperature [K]"]),
                    process_temp_K=float(r["Process temperature [K]"]),
                    rotational_speed_rpm=float(r["Rotational speed [rpm]"]),
                    torque_Nm=tq,
                    tool_wear_min=tw,
                )
                self.assertAlmostEqual(res["fault_probability"], float(r["ann_probability"]), delta=1e-4)
                self.assertEqual(int(res["fault_probability"] >= 0.50), int(float(r["ann_prediction"])))

                # Compare fuzzy severity & priority against independent oracle using unrounded/displayed prob
                oracle_res = oracle_evaluate(res["fault_probability"], tw, tq)
                self.assertAlmostEqual(res["severity_index"], oracle_res["severity_index"], delta=0.05)
                self.assertEqual(res["priority"], oracle_res["priority"])


class TestCorruptedFilesAndRecovery(unittest.TestCase):
    """Phase 6: Corrupted model / invalid JSON config and recovery."""

    def test_corrupted_weights_and_invalid_norm_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_npz = os.path.join(tmpdir, "bad_weights.npz")
            with open(bad_npz, "wb") as f:
                f.write(b"not a valid npz archive")
            with self.assertRaises(Exception):
                PredictiveMaintenancePipeline(weights_path=bad_npz)

            bad_json = os.path.join(tmpdir, "bad_norm.json")
            with open(bad_json, "w", encoding="utf-8") as f:
                f.write("{invalid json")
            with self.assertRaises(Exception):
                PredictiveMaintenancePipeline(norm_params_path=bad_json)

        # Recovery with real assets
        recovered = PredictiveMaintenancePipeline()
        res = recovered.predict("L", 300.0, 310.0, 1500.0, 40.0, 20.0)
        self.assertEqual(res["priority"], "LOW")


class TestFuzzyRuleCoverageAndRobustness(unittest.TestCase):
    """Phase 7: Verify all 11 rules fire (no dead rules) and grid has zero uncovered regions."""

    @classmethod
    def setUpClass(cls):
        cls.fuzzy = FuzzyMaintenance()

    def test_all_11_rules_can_fire_and_no_uncovered_grid_points(self):
        fired_rule_ids = set()
        for fp in (0.0, 0.25, 0.50, 0.75, 1.0):
            for tw in (0.0, 80.0, 140.0, 200.0, 260.0):
                for tq in (0.0, 35.0, 62.0, 80.0):
                    res = self.fuzzy.evaluate(fault_prob=fp, tool_wear_min=tw, torque_Nm=tq)
                    self.assertGreater(len(res["fired_rules"]), 0, msg=f"Zero rules fired at ({fp}, {tw}, {tq})")
                    for r in res["fired_rules"]:
                        fired_rule_ids.add(r["rule"])

        self.assertEqual(fired_rule_ids, set(range(1, 12)), "Not all 11 fuzzy rules fired across grid")


if __name__ == "__main__":
    unittest.main()
