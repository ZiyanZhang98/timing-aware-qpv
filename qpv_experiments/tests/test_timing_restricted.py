"""Closed-family certificates tested against exhaustive causal NetSquid runs."""
from dataclasses import replace
from fractions import Fraction
from itertools import product
import importlib.util
import math
from pathlib import Path
import sys
import unittest

from enreditto_timing.timing_model import INPUTS, TimingNoise, schedule, xor_config
from enreditto_timing.distributed import Deployment, run_attack
from enreditto_timing.certificate import certify, outcome_laws
from enreditto_timing.simulation import run


class ClosedContract:
    backend='reference'

    def config(self, **kwargs):
        return xor_config(interval_ns=20000, **kwargs)

    def test_all_support_states_match_analytic_timeliness(self):
        cfg=self.config(rounds=81,deadline_slack_ns=10,
                        noise=TimingNoise(mode='iid_discrete',discrete_half_range_ns=10))
        # Deterministic enumeration bypasses sampling, retaining actual channels.
        plans=schedule(replace(cfg,noise=TimingNoise()))
        for plan, signs in zip(plans,product((-1,0,1),repeat=4)):
            for m,sign in zip(INPUTS,signs):
                plan['sends_ns'][m]+=10*sign
        for fraction in (.2,.26,.9):
            deployment=Deployment((fraction,)*3)
            h,laws=outcome_laws(cfg,deployment)
            honest=run(cfg,self.backend,replay=plans)
            self.assertEqual(h,Fraction(honest['statistics']['outcomes']['c'],81))
            for law in laws:
                attack=run_attack(cfg,deployment,law['policy'],law['hub'],self.backend,plans)
                timely=sum(not r['late'] and not r['missing'] for r in attack['rounds'])
                self.assertEqual(law['timely'],Fraction(timely,81))
                if law['policy']=='W':
                    self.assertEqual(attack['statistics']['wrong'],0)
                self.assertIsNone(attack['statistics']['unsync_rate'])
                self.assertEqual(len(attack['rounds']),81)

    def test_quantum_forwarding_preserves_real_ownership_and_delay(self):
        cfg=self.config(rounds=5)
        result=run_attack(cfg,Deployment((.9,)*3),'W',1,self.backend)
        self.assertEqual(result['statistics']['acceptance_rate'],1)
        sends={e['packet_id']:e for e in result['trace'] if e['event']=='send'}
        for e in result['trace']:
            if e['event']=='arrival':
                src=sends[e['packet_id']]
                self.assertGreater(e['time_ns'],src['time_ns'])
        q_forwards=[e for e in result['trace'] if e['event']=='send' and e['link']=='FQ']
        self.assertEqual(len(q_forwards),5)
        self.assertTrue(all(e['node']=='A0' and e['destination']=='A1' for e in q_forwards))
        self.assertTrue(all(e['node']=='A1' for e in result['trace'] if e['event']=='measurement'))

    def test_early_measurement_has_born_errors_not_expected_answer_access(self):
        n=2048
        result=run_attack(self.config(rounds=n),Deployment((.9,)*3),'E',0,self.backend)
        self.assertEqual(result['statistics']['late'],0)
        self.assertLess(abs(result['statistics']['acceptance_rate']-.75),5*math.sqrt(.75*.25/n))
        self.assertGreater(result['statistics']['wrong'],0)
        self.assertFalse(any(e['event']=='send' and e['link'].startswith('FX') for e in result['trace']))


class ReferenceClosedTests(ClosedContract,unittest.TestCase):
    pass


@unittest.skipUnless(importlib.util.find_spec('netsquid'),'native NetSquid requires myX86')
class NativeClosedTests(ClosedContract,unittest.TestCase):
    backend='netsquid'


class CertificateTests(unittest.TestCase):
    def config(self,**kwargs):
        return xor_config(interval_ns=20000,**kwargs)

    def test_positive_gap_and_dangerous_deployment_both_retained(self):
        cfg=self.config(deadline_slack_ns=10,noise=TimingNoise(mode='iid_discrete',discrete_half_range_ns=10))
        safe=certify(cfg,Deployment((.26,)*3))
        self.assertEqual(safe['adversary_correct_upper_exact'],'3/4')
        self.assertEqual(safe['honest_correct_exact'],'1')
        self.assertEqual(safe['design']['rounds'],275)
        self.assertLessEqual(safe['design']['bounds']['forge_upper'],1e-6)
        unsafe=certify(cfg,Deployment((.9,)*3))
        self.assertEqual(unsafe['adversary_correct_upper_exact'],'1')
        self.assertIsNone(unsafe['design'])
        self.assertFalse(safe['general_qpv_soundness'])

    def test_deadline_extension_can_destroy_gap(self):
        cfg=self.config(deadline_slack_ns=10,noise=TimingNoise(mode='iid_discrete',discrete_half_range_ns=10))
        first=certify(cfg,Deployment((.26,)*3))
        second=certify(replace(cfg,deadline_slack_ns=30),Deployment((.26,)*3))
        self.assertIsNotNone(first['design'])
        self.assertEqual(second['status'],'no_positive_gap')
        self.assertEqual(second['adversary_correct_upper_exact'],'1')

    def test_hub_choice_is_covered_not_cherry_picked(self):
        cfg=self.config(deadline_slack_ns=0)
        cert=certify(cfg,Deployment((.5,)*3))
        self.assertEqual(cert['adversary_correct_upper_exact'],'1')
        self.assertEqual(len(cert['policies']),6)
        probs={(p['policy'],p['hub']):Fraction(p['probabilities_exact'][0]) for p in cert['policies']}
        self.assertEqual(probs['W',0],0)
        self.assertEqual(probs['W',2],1)

    def test_unsupported_assumptions_fail_closed(self):
        cfg=self.config()
        for invalid in (replace(cfg,interval_ns=1),replace(cfg,noise=TimingNoise(mode='ar1',sigma_ns=10)),
                        replace(cfg,memory_ns=20),replace(cfg,noise=TimingNoise(timestamp_sigma_ns=1))):
            with self.assertRaises(ValueError):
                certify(invalid)
        with self.assertRaises(ValueError):
            run_attack(cfg,policy='adaptive')
        with self.assertRaises(ValueError):
            run_attack(cfg,Deployment((.999,)*3))

    def test_fresh_xor_and_exact_outcome_normalization(self):
        cfg=self.config(deadline_slack_ns=5,noise=TimingNoise(mode='iid_discrete',discrete_half_range_ns=10))
        for x,y,z in product((0,1),repeat=3):
            self.assertEqual(cfg.basis((x,y,z)),('Z','X')[x^y^z])
        h,laws=outcome_laws(cfg)
        self.assertEqual(h,Fraction(8,27))
        for law in laws:
            self.assertEqual(sum(law['probabilities']),1)
            self.assertTrue(all(0 <= p <= 1 for p in law['probabilities']))


if __name__=='__main__':
    unittest.main()
