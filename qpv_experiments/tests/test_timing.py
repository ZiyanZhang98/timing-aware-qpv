"""Analytic checks, native causal replay, geometry, and calibration contracts."""
from dataclasses import replace
import importlib.util
import json
import math
from pathlib import Path
import sys
import unittest

from enreditto_timing import Clock, TimingNoise, TimingConfig, run
from enreditto_timing.geometry import Threat, analyze, margin_ns
from enreditto_timing.timing_model import INPUTS, VERIFIERS, schedule
from enreditto_timing.security import ConditionalEnvelope, design, finite_round_bounds, uncertified_score_upper
from enreditto_timing.timing_study import calibrate_slack


class TimingContract:
    backend = "reference"

    def test_ideal_and_explicit_channels(self):
        config = TimingConfig(rounds=50)
        result = run(config, self.backend)
        self.assertEqual(result["statistics"]["acceptance_rate"], 1)
        self.assertEqual(result["statistics"]["unsync_rate"], 0)
        self.assertIsNone(result["security"]["soundness_bound"])
        for row in result["rounds"]:
            self.assertAlmostEqual(row["measurement_ns"], config.target(row["round_id"])+20)
            self.assertAlmostEqual(row["response_ready_ns"], row["measurement_ns"]+10)
        sends = {e["packet_id"]: e for e in result["trace"] if e["event"] == "send"}
        arrivals = [e for e in result["trace"] if e["event"] == "arrival"]
        self.assertEqual(len(sends), 350)
        self.assertEqual(len(arrivals), 350)
        for event in arrivals:
            elapsed = event["time_ns"]-sends[event["packet_id"]]["time_ns"]
            self.assertGreater(elapsed, 0)
            self.assertAlmostEqual(elapsed, config.links()[event["link"]].delay_ns)

    def test_pre_and_post_are_distinct_readiness_events(self):
        # Q arriving late can overlap classical processing; pre latency is not
        # blindly added after the final Q arrival.
        config = TimingConfig(rounds=3, noise=TimingNoise(input_delays_ns={"Q": 50}))
        result = run(config, self.backend)
        for row in result["rounds"]:
            target = config.target(row["round_id"])
            self.assertEqual(row["classical_ready_ns"], target+20)
            self.assertEqual(row["measurement_ns"], target+50)
            self.assertEqual(row["response_ready_ns"], target+60)
            self.assertEqual(row["required_extra_slack_ns"], 30)
        other = run(replace(config, pre_ns=0, post_ns=30), self.backend)
        self.assertEqual(other["rounds"][0]["response_ready_ns"], 20080)

    def test_local_clock_inverse_and_frozen_deadlines(self):
        clock = Clock(offset_ns=12, drift_ppm=100)
        config = TimingConfig(rounds=4, clocks={"V1": clock})
        result = run(config, self.backend)
        for row in result["rounds"]:
            r = row["round_id"]
            expected = clock.physical(config.target(r)-config.links()["X1"].calibration_ns)
            self.assertAlmostEqual(row["sends_ns"]["X1"], expected)
            expected_deadline = clock.physical(config.target(r)+30+config.links()["R1"].calibration_ns)
            self.assertAlmostEqual(row["deadlines_ns"]["V1"], expected_deadline)
        corrected = run(replace(config, clock_estimates={"V1": clock}), self.backend)
        self.assertEqual(corrected["statistics"]["acceptance_rate"], 1)
        self.assertEqual(corrected["statistics"]["unsync_rate"], 0)

    def test_common_mode_can_be_synchronized_and_late(self):
        config = TimingConfig(rounds=3, noise=TimingNoise(common_delay_ns=40))
        result = run(config, self.backend)
        self.assertEqual(result["statistics"]["unsync_rate"], 0)
        self.assertEqual(result["statistics"]["late"], 1)
        self.assertEqual(result["rounds"][0]["required_extra_slack_ns"], 40)

    def test_prescribed_offsets_are_removed_only_from_sync_statistic(self):
        config = TimingConfig(rounds=3, input_offsets_ns={"Q": 20})
        result = run(config, self.backend)
        self.assertEqual(result["statistics"]["unsync_rate"], 0)
        self.assertEqual(result["statistics"]["acceptance_rate"], 1)
        self.assertEqual(result["rounds"][0]["arrivals_ns"]["Q"], 20020)
        self.assertEqual(result["rounds"][0]["measurement_ns"], 20020)

    def test_memory_expiry_cannot_be_repaired_by_reply_slack(self):
        config = TimingConfig(rounds=3, memory_ns=19, deadline_slack_ns=1000)
        result = run(config, self.backend)
        self.assertEqual(result["statistics"]["missing"], 1)
        self.assertEqual(result["statistics"]["sync_coverage"], 1)
        self.assertEqual(result["statistics"]["unsync_rate"], 0)
        self.assertTrue(all("memory_expired_ns" in r for r in result["rounds"]))
        self.assertEqual(calibrate_slack([result], .99)["status"], "unattainable_by_slack")
        boundary = run(replace(config, memory_ns=20), self.backend)
        self.assertEqual(boundary["statistics"]["acceptance_rate"], 1)

    def test_geometry_predicts_executed_single_fusion_attack(self):
        config = TimingConfig(rounds=4, noise=TimingNoise(mode="iid", sigma_ns=20))
        honest = run(config, self.backend)
        threat = Threat(processing_ns=5)
        # Includes both clearly feasible and impossible locations.
        for position in ((0., 500.), (200., 500.), (0., 1800.)):
            attack = run(config, self.backend, replay=honest["plans"], attack_position=position,
                         attack_processing_ns=threat.processing_ns)
            for row, attempted in zip(honest["rounds"], attack["rounds"]):
                self.assertEqual(margin_ns(position, row, config, threat) >= -1e-7, attempted["accepted"])
                inputs = [attempted["arrivals_ns"][m] for m in INPUTS]
                self.assertAlmostEqual(attempted["response_ready_ns"], max(inputs)+5)

    def test_overlapping_rounds_device_jitter_and_timestamps(self):
        config = TimingConfig(rounds=30, interval_ns=5,
                           noise=TimingNoise(mode="ar1", sigma_ns=30, timestamp_sigma_ns=3,
                                             pre_jitter_ns=5, post_jitter_ns=2))
        result = run(config, self.backend)
        self.assertEqual(result["statistics"]["wrong"], 0)
        for row, plan in zip(result["rounds"], result["plans"]):
            expected = max(row["arrivals_ns"]["Q"], max(row["arrivals_ns"][m] for m in INPUTS[1:])+plan["pre_ns"])
            self.assertAlmostEqual(row["measurement_ns"], expected)
            self.assertAlmostEqual(row["response_ready_ns"], expected+plan["post_ns"])
            for v in VERIFIERS:
                self.assertEqual(row["responses"][v]["on_time"],
                                 row["responses"][v]["arrival_ns"] <= row["deadlines_ns"][v]+1e-7)
        json.dumps(result, allow_nan=False)


class ReferenceTimingTests(TimingContract, unittest.TestCase):
    pass


@unittest.skipUnless(importlib.util.find_spec("netsquid"), "native NetSquid requires myX86")
class NativeTimingTests(TimingContract, unittest.TestCase):
    backend = "netsquid"

    def test_native_reference_parity(self):
        config = TimingConfig(rounds=20, noise=TimingNoise(mode="iid", sigma_ns=10, timestamp_sigma_ns=2))
        native, reference = run(config, "netsquid"), run(config, "reference")
        self.assertEqual(native["statistics"], reference["statistics"])
        self.assertEqual(native["rounds"], reference["rounds"])


class GeometryAndDesignTests(unittest.TestCase):
    def test_missing_input_is_unevaluable_and_not_a_safe_sync_round(self):
        from qpv.runtime import ReferenceRuntime
        from enreditto_timing.simulation import _run

        class MissingInputRuntime(ReferenceRuntime):
            def _transmit(self, packet):
                if packet.link != "X2":
                    super()._transmit(packet)

        config = TimingConfig(rounds=2)
        plans = schedule(config)
        result = _run(config, config, MissingInputRuntime(config.links(), config.seed), plans, plans, None)
        self.assertIsNone(result["statistics"]["unsync_rate"])
        self.assertEqual(result["statistics"]["sync_coverage"], 0)
        self.assertEqual(result["statistics"]["outcomes"]["a"], 2)

    def test_replay_rejects_inconsistent_deadlines_and_t3_falls_back(self):
        config = TimingConfig(rounds=1)
        plans = schedule(config)
        plans[0]["deadlines_ns"]["V0"] += 1
        with self.assertRaises(ValueError):
            run(config, "reference", replay=plans)
        self.assertEqual(uncertified_score_upper((1, -2, -.5, 0)), 1)
        with self.assertRaises(ValueError):
            ConditionalEnvelope(uncertified_score_upper((1, -2, -.5, 0)), .99, -2, 1, "no valid cut")

    def test_same_unsync_different_severity(self):
        results = [run(TimingConfig(rounds=100, noise=TimingNoise(mode="fault", fault_amplitude_ns=a)), "reference")
                   for a in (20, 80)]
        self.assertEqual([r["arrival_unsync"] for r in results[0]["rounds"]],
                         [r["arrival_unsync"] for r in results[1]["rounds"]])
        self.assertGreater(max(r["residual_spread_ns"] for r in results[1]["rounds"]),
                           max(r["residual_spread_ns"] for r in results[0]["rounds"]))

    def test_geometry_slack_nesting_and_speed_distinction(self):
        config = TimingConfig(rounds=2)
        result = run(config, "reference")
        bigger = run(replace(config, deadline_slack_ns=100), "reference")
        a, b = analyze(result, config), analyze(bigger, config)
        self.assertGreaterEqual(b["mean_area_m2"], a["mean_area_m2"])
        import numpy as np
        self.assertTrue(np.all(np.array(b["grid"]["feasibility_frequency"]) >= a["grid"]["feasibility_frequency"]))
        faster = margin_ns((0, 500), result["rounds"][0], config, Threat())
        slower = margin_ns((0, 500), result["rounds"][0], config, Threat(speed_m_s=config.honest_speed_m_s))
        self.assertGreater(faster, slower)
        self.assertAlmostEqual(slower, config.processing_budget_ns)

    def test_calibration_quantile_freezes_without_evaluation_leak(self):
        config = TimingConfig(rounds=10, seed=100007, noise=TimingNoise(mode="iid", sigma_ns=10))
        cal = run(config, "reference")
        frozen = calibrate_slack([cal], .9)["extra_slack_ns"]
        evaluation = replace(config, seed=7)
        a = run(evaluation, "reference")
        b = run(replace(evaluation, deadline_slack_ns=frozen), "reference")
        self.assertNotEqual(cal["plans"][0]["sends_ns"], a["plans"][0]["sends_ns"])
        for ra, rb in zip(a["rounds"], b["rounds"]):
            self.assertEqual(ra["sends_ns"], rb["sends_ns"])
            self.assertEqual(ra["arrival_unsync"], rb["arrival_unsync"])
            self.assertGreaterEqual(rb["accepted"], ra["accepted"])
        self.assertEqual(frozen, calibrate_slack([cal], .9)["extra_slack_ns"])

    def test_t4_t5_budget_arithmetic_and_signed_score_scaling(self):
        envelope = ConditionalEnvelope(.6, .9, -1, 1, "analytic unit-test fixture, not an experimental certificate")
        solution = design(envelope, .01, 1e-6, delta_cal=1e-8, abort_upper=.001)
        self.assertLessEqual(solution["bounds"]["forge_upper"], 1e-6)
        self.assertLessEqual(solution["bounds"]["reject_upper"], .01)
        rescaled = ConditionalEnvelope(6, 9, -10, 10, envelope.certificate_reference)
        self.assertEqual(solution["rounds"], design(rescaled, .01, 1e-6, 1e-8, .001)["rounds"])
        with self.assertRaises(ValueError):
            design(envelope, .01, 1e-6, delta_cal=1e-5)
        with self.assertRaises(ValueError):
            finite_round_bounds(envelope, 0, .7)
        with self.assertRaises(ValueError):
            ConditionalEnvelope(.9, .6, 0, 1, "invalid gap")

    def test_serialization_validation_and_negative_offsets(self):
        config = TimingConfig(clocks={"V2": Clock(-25, -3)}, noise=TimingNoise(common_delay_ns=-1))
        self.assertEqual(config.to_dict(), TimingConfig.from_dict(json.loads(json.dumps(config.to_dict()))).to_dict())
        self.assertGreater(schedule(config)[0]["sends_ns"]["X2"], 15000)
        for kwargs in (dict(pre_ns=-1), dict(function_table=(0, 1)), dict(memory_ns=-1),
                       dict(link_overrides={"Q": {"length_m": 1}})):
            with self.assertRaises(ValueError):
                TimingConfig(**kwargs)
        with self.assertRaises(ValueError):
            schedule(TimingConfig(noise=TimingNoise(common_delay_ns=-1e9)))


if __name__ == "__main__":
    unittest.main()
