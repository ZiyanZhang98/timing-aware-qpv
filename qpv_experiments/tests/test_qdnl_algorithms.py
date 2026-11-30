"""Checks for the QDNL timing algorithms and their geometric meaning."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest


from enreditto_timing.timing_model import TimingNoise, schedule, xor_config
from enreditto_timing.certificate import certify
from enreditto_timing.distributed import Deployment
from enreditto_timing.qdnl_algorithms import (
    QDNL_PROVER, QDNL_VERIFIERS, candidate_config, geometric_vvs,
    inside_verifier_triangle, schematic_qdnl_positions,
    time_constrained_mpli, time_constrained_vvs,
)


class QdnlAlgorithmsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.positions = schematic_qdnl_positions()
        cls.base = xor_config(rounds=4, first_arrival_ns=1_000_000.,
                              interval_ns=2_000_000., pre_ns=0., post_ns=200.,
                              processing_budget_ns=200., sync_window_ns=0.)

    def test_geometric_baseline_and_boundary(self):
        self.assertEqual(set(geometric_vvs(self.positions, QDNL_VERIFIERS)),
                         {"Aalsmeer", "Delft", "High-tech Campus", "Eindhoven"})
        triangle = [(0, 0), (10, 0), (0, 10)]
        self.assertTrue(inside_verifier_triangle((2, 2), triangle))
        self.assertFalse(inside_verifier_triangle((0, 5), triangle))
        self.assertFalse(inside_verifier_triangle((6, 6), triangle))
        # The printed reverse triangle inequality is impossible here.
        self.assertGreaterEqual(2**.5 + 2**.5, 2)

    def test_deadline_slack_only_expands_mpli_feasibility(self):
        first = candidate_config(self.base, self.positions, QDNL_VERIFIERS, QDNL_PROVER)
        later = replace(first, deadline_slack_ns=500.)
        a = time_constrained_mpli(self.positions, QDNL_VERIFIERS, QDNL_PROVER,
                                  first, schedule(first), processing_ns=200.)
        b = time_constrained_mpli(self.positions, QDNL_VERIFIERS, QDNL_PROVER,
                                  later, schedule(later), processing_ns=200.)
        before = {r["node"]: r["feasibility_frequency"] for r in a["nodes"]}
        after = {r["node"]: r["feasibility_frequency"] for r in b["nodes"]}
        self.assertTrue(all(before[name] <= after[name] for name in before))
        self.assertEqual(set(before), set(self.positions)-set(QDNL_VERIFIERS)-{QDNL_PROVER})
        extra = dict(self.positions)
        x, y = extra[QDNL_PROVER]
        extra["inside protected region"] = (x+1., y)
        protected = time_constrained_mpli(extra, QDNL_VERIFIERS, QDNL_PROVER,
                                          first, schedule(first), processing_ns=200.)
        self.assertNotIn("inside protected region", {r["node"] for r in protected["nodes"]})

    def test_joint_alignment_and_timeliness_are_separate(self):
        ideal = time_constrained_vvs(self.positions, QDNL_VERIFIERS, self.base,
                                     (31, 32), backend="reference")
        self.assertEqual(set(ideal["selected"]), set(ideal["geometric_baseline"]))
        delayed = replace(self.base, noise=TimingNoise(input_delays_ns={"Q": 300.}),
                          deadline_slack_ns=300.)
        result = time_constrained_vvs(self.positions, QDNL_VERIFIERS, delayed,
                                      (31, 32), backend="reference")
        self.assertFalse(result["selected"])
        self.assertTrue(all(r["timely_correct"] == r["rounds"] for r in result["candidates"]))
        self.assertTrue(all(r["aligned_and_timely_correct"] == 0 for r in result["candidates"]))

    def test_same_map_has_positive_and_no_gap_closed_policy_cases(self):
        base = replace(self.base, rounds=1, sync_window_ns=200.,
                       deadline_slack_ns=100.,
                       noise=TimingNoise(mode="iid_discrete",
                                         discrete_half_range_ns=100.))
        deployment = Deployment((.26,)*3)
        positive = candidate_config(base, self.positions,
                                    ("Amsterdam", "Den Haag", "Utrecht"), "Delft")
        original = candidate_config(base, self.positions, QDNL_VERIFIERS, QDNL_PROVER)
        good = certify(positive, deployment)
        no_gap = certify(original, deployment)
        self.assertEqual((good["honest_correct_exact"], good["adversary_correct_upper_exact"]),
                         ("1", "3/4"))
        self.assertEqual(good["design"]["rounds"], 275)
        self.assertEqual((no_gap["honest_correct_exact"], no_gap["adversary_correct_upper_exact"]),
                         ("1", "1"))
        self.assertIsNone(no_gap["design"])

    def test_weighted_timing_states_change_honest_probability(self):
        noise = TimingNoise(mode="iid_discrete",
                            discrete_values_ns=(-100., -50., 0., 50., 100.),
                            discrete_weights=(2, 3, 90, 3, 2))
        base = replace(self.base, rounds=1, sync_window_ns=200.,
                       deadline_slack_ns=50., noise=noise)
        config = candidate_config(base, self.positions,
                                  ("Amsterdam", "Den Haag", "Utrecht"), "Delft")
        result = certify(config, Deployment((.356,)*3))
        self.assertEqual(result["state_count"], 625)
        self.assertEqual(result["honest_correct_exact"], "5764801/6250000")
        self.assertEqual(result["adversary_correct_upper_exact"], "3/4")
        self.assertEqual(result["design"]["rounds"], 579)


if __name__ == "__main__":
    unittest.main()
