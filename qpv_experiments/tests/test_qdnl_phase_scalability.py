"""Structural tests for the random-deployment experiments."""
from pathlib import Path
import sys
import unittest


from enreditto_timing.qdnl_phase_scalability import (
    LiteratureTimingParameters, experiment_b, experiment_c,
)


class PhaseAndScalingTests(unittest.TestCase):
    def test_phase_baseline_and_ranges(self):
        result = experiment_b(LiteratureTimingParameters(), deployments=4, states=16,
                              candidates=6, probes=16, seed=17)
        baseline = next(r for r in result["metrics"]
                        if r["extra_slack_ns"] == 0 and r["stress_multiplier"] == 0)
        self.assertEqual(baseline["danger_area_median"], 0)
        self.assertEqual(baseline["danger_emergence_probability"], 0)
        for row in result["metrics"]:
            for key in ("vvs_retention_median", "danger_area_median",
                        "danger_emergence_probability"):
                self.assertGreaterEqual(row[key], 0)
                self.assertLessEqual(row[key], 1)

    def test_scalability_covers_both_algorithm_families(self):
        result = experiment_c(seed=19, quick=True)
        methods = {row["method"] for row in result["metrics"]}
        self.assertEqual(methods, {"geometric VVS", "TC-VVS",
                                   "nominal MPLI", "TC-MPLI"})
        self.assertEqual([r["network_nodes"] for r in result["verifier_combinations"]],
                         [100, 1000, 10000])


if __name__ == "__main__":
    unittest.main()
