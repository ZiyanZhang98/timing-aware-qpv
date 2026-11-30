"""Cross-check the radial geometry against the existing event calculation."""
import unittest
import numpy as np

from enreditto_timing.figure5_refinement import ellipse_radii, danger_radii
from enreditto_timing.qdnl_phase_scalability import (
    LiteratureTimingParameters, _random_deployment, _draw_residuals,
    _calibrate, _danger_masks,
)


class RefinedGeometryTests(unittest.TestCase):
    def test_circle_and_off_center_ellipse(self):
        angle = np.arange(180) * 2*np.pi/180
        directions = np.column_stack([np.cos(angle), np.sin(angle)])
        origin = np.array([10., 20.])
        f1, f2 = np.array([-70., 0.]), np.array([70., 0.])
        radius = ellipse_radii(origin, directions, f1, f2, np.array([220.]))[0]
        boundary = origin + radius[:, None]*directions
        np.testing.assert_allclose(np.linalg.norm(boundary-f1, axis=1)
                                   + np.linalg.norm(boundary-f2, axis=1), 220.)
        radius = ellipse_radii(np.zeros(2), directions, np.zeros(2), np.zeros(2),
                               np.array([200.]))
        np.testing.assert_allclose(radius, 100.)

    def test_boundary_agrees_with_direct_event_feasibility(self):
        params = LiteratureTimingParameters()
        rng = np.random.default_rng(11)
        dep = _random_deployment(rng, 16, 512)
        angle = np.arange(128)*2*np.pi/128
        directions = np.column_stack([np.cos(angle), np.sin(angle)])
        for stress in [0., 1., 4.]:
            release, obs = _draw_residuals(rng, 64, stress, params)
            _, allowance = _calibrate(stress, params, 10)
            for slack in [0., 2., 250.]:
                radius = danger_radii(dep, release, obs, np.array([slack]),
                                      allowance, params, directions)[0]
                for shift, expected in [(-.01, True), (.01, False)]:
                    dep['probes'] = dep['prover'] + (radius+shift)[:, None]*directions
                    masks, domain = _danger_masks(dep, release, obs, [slack],
                                                  allowance, params, 10., .05)
                    self.assertTrue(np.all(masks[0][domain] == expected))

    def test_excluded_origin_is_not_silently_integrated(self):
        with self.assertRaises(ValueError):
            ellipse_radii(np.array([300., 0.]), np.array([[1., 0.]]),
                          np.zeros(2), np.zeros(2), np.array([200.]))


if __name__ == '__main__':
    unittest.main()
