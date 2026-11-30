"""Checks for the full-theta TC-VVS/TC-MPLI performance benchmark."""
from pathlib import Path
import sys
import unittest

import numpy as np


from enreditto_timing.qdnl_algorithms import QDNL_PROVER, QDNL_VERIFIERS, schematic_qdnl_positions
from enreditto_timing.qdnl_full_theta_benchmark import (
    BenchmarkParameters, INPUT_SOURCE_INDEX, THETA_COMPONENTS,
    _convex_radial_limit, _event_oracle_probability, _predicted_probability,
    _schedule_states,
    sample_honest_block,
)


class FullThetaBenchmarkTests(unittest.TestCase):
    def test_convex_radial_limit_stays_on_verifier_triangle(self):
        positions = schematic_qdnl_positions()
        origin = np.array(positions[QDNL_PROVER], float)
        triangle = np.array([positions[name] for name in QDNL_VERIFIERS], float)
        angles = np.linspace(0, 2*np.pi, 360, endpoint=False)
        limits = _convex_radial_limit(origin, triangle, angles)
        points = origin+limits[:, None]*np.column_stack((np.cos(angles), np.sin(angles)))
        a, b, c = triangle
        total = abs(np.cross(b-a, c-a))
        parts = (abs(np.cross(a-points, b-points))
                 + abs(np.cross(b-points, c-points))
                 + abs(np.cross(c-points, a-points)))
        self.assertTrue(np.allclose(parts, total, rtol=0, atol=1e-4))

    def test_state_covers_declared_theta_and_is_reproducible(self):
        positions = schematic_qdnl_positions()
        first = sample_honest_block(positions, QDNL_PROVER, (50., 100., 150.),
                                    1., 16, 1234, return_state=True)
        second = sample_honest_block(positions, QDNL_PROVER, (50., 100., 150.),
                                     1., 16, 1234, return_state=True)
        self.assertEqual(set(first["theta"]), set(THETA_COMPONENTS))
        self.assertTrue(np.array_equal(first["success"], second["success"]))
        for name in THETA_COMPONENTS:
            self.assertTrue(np.array_equal(first["theta"][name], second["theta"][name]))

    def test_event_oracle_matches_causal_equation_at_zero_stress(self):
        positions = schematic_qdnl_positions()
        params = BenchmarkParameters()
        sends, deadlines = _schedule_states(positions, QDNL_PROVER,
                                             (50., 100., 150.), 0., 2, 8,
                                             9000, params)
        verifiers = np.array([positions[name] for name in QDNL_VERIFIERS], float)
        sources = verifiers[INPUT_SOURCE_INDEX]
        points = np.array([positions[QDNL_PROVER], positions["Delft"],
                           positions["Aalsmeer"], positions["Automotive"]], float)
        incoming = np.stack([np.linalg.norm(points-source, axis=1) for source in sources])
        outgoing = np.stack([np.linalg.norm(points-v, axis=1) for v in verifiers])
        equation = _predicted_probability(sends, deadlines, incoming, outgoing,
                                          params.attack_nominal_processing_ns,
                                          params.attack_speed_m_s)
        event = _event_oracle_probability(sends, deadlines, incoming, outgoing,
                                          0., 17, params)
        self.assertTrue(np.array_equal(equation, event))


if __name__ == "__main__":
    unittest.main()
