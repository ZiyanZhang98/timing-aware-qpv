"""Independent geometry checks for the paper's numerical area audit."""
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import numpy as np

from enreditto_timing.timing_model import C, EPS, TimingNoise, xor_config, schedule
from enreditto_timing.geometry import Threat, analyze
from enreditto_timing.paper_study import area_catalog_cached, radial_boundary


class PaperGeometryTests(unittest.TestCase):
    def test_radial_area_matches_exact_circle(self):
        config=SimpleNamespace(positions_m={n:(0.,0.) for n in ('P','V0','V1','V2')})
        radius=radial_boundary((0.,)*4+(1000.,)*3,config,np.arange(2048)*2*np.pi/2048)
        expected=(1000.+EPS)*C/1e9/2
        np.testing.assert_allclose(radius,expected,rtol=1e-13)
        self.assertAlmostEqual(np.pi*np.mean(radius**2-100.),np.pi*(expected**2-100.),places=8)

    def test_radial_audit_rejects_origin_outside_region(self):
        config=SimpleNamespace(positions_m={n:(1000.,0.) for n in ('V0','V1','V2')})
        config.positions_m['P']=(0.,0.)
        with self.assertRaises(ValueError):
            radial_boundary((0.,)*4+(1000.,)*3,config,np.arange(32)*2*np.pi/32)

    def test_state_cache_preserves_per_round_geometry(self):
        config=xor_config(rounds=37,interval_ns=20000,noise=TimingNoise(mode='iid_discrete',discrete_half_range_ns=40))
        for cfg in (config,replace(config,seed=8,deadline_slack_ns=40)):
            plans=[dict(round_id=i,**p) for i,p in enumerate(schedule(cfg))]
            direct=analyze(dict(rounds=plans),cfg,Threat(pitch_m=25))
            states,catalog=area_catalog_cached(cfg,25,{},'test')
            self.assertEqual([catalog[s] for s in states],[r['area_m2'] for r in direct['rounds']])
