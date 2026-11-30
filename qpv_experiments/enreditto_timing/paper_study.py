"""Paired geometric resolution audit and a small, uncertified timing control.

Historical native schedules are reconstructed only after checking their source
hashes and their per-round 25 m areas. Continuous controls run in isolated native
processes so protocol objects do not accumulate over the entire campaign.
"""
import argparse
from dataclasses import replace
import csv
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np

from .geometry import Threat, analyze
from .timing_model import C, EPS, INPUTS, SOURCE, TimingNoise, TimingConfig, VERIFIERS, schedule, xor_config
from .simulation import run
from .timing_study import calibrate_slack, write_json
from .provenance import verify_source_hashes


EVAL_SEEDS = tuple(range(700007, 700011))
CAL_SEEDS = tuple(range(800007, 800011))


def refine(historical, output):
    summary = json.loads((historical/'summary.json').read_text())
    verify_source_hashes(summary['manifest']['source_sha256'])
    old = {}
    with (historical/'rounds.csv').open() as stream:
        for row in csv.DictReader(stream):
            if row['role'] == 'honest' and float(row['J_ns']) in (10., 40.):
                key = (row['experiment'], float(row['J_ns']), int(row['seed']), int(row['round_id']))
                old[key] = float(row['area_m2'])
    base = TimingConfig.from_dict(summary['manifest']['base_config'])
    slacks = {(g['experiment'], g['strength_ns']): g['slack_ns'] for g in summary['groups']}
    records = []
    # Full 4x256 paired evaluation sample at every resolution; no resampling.
    for amplitude in (10., 40.):
        for pitch in (25., 12.5, 6.25, 3.125, 1.5625):
            catalogs = {}
            for exp in ('A_fixed', 'B_frozen_slack'):
                for seed in summary['manifest']['evaluation_seeds']:
                    cfg = replace(base, seed=seed, deadline_slack_ns=slacks[exp, amplitude],
                                  noise=TimingNoise(mode='iid_discrete', discrete_half_range_ns=amplitude))
                    # Identical law and grid for all blocks: use the union of
                    # states in a single synthetic schedule, cached across blocks.
                    states, catalog = area_catalog_cached(cfg, pitch, catalogs, exp)
                    areas = [catalog[key] for key in states]
                    if pitch == 25.:
                        assert all(area == old[exp, amplitude, seed, r] for r, area in enumerate(areas))
                    records.append(dict(J_ns=amplitude, pitch_m=pitch, experiment=exp, seed=seed,
                                        mean_area_m2=statistics.mean(areas)))
            print('refinement J={} pitch={}'.format(amplitude, pitch), flush=True)
    pairs = []
    for amplitude in (10., 40.):
        for pitch in (25., 12.5, 6.25, 3.125, 1.5625):
            a = [r['mean_area_m2'] for r in records if r['J_ns']==amplitude and r['pitch_m']==pitch and r['experiment']=='A_fixed']
            b = [r['mean_area_m2'] for r in records if r['J_ns']==amplitude and r['pitch_m']==pitch and r['experiment']=='B_frozen_slack']
            delta = [y-x for x,y in zip(a,b)]
            assert all(d >= 0 for d in delta)
            pairs.append(dict(J_ns=amplitude, pitch_m=pitch, A_m2=statistics.mean(a), B_m2=statistics.mean(b),
                              delta_m2=statistics.mean(delta), delta_se_m2=statistics.stdev(delta)/2,
                              relative_gain=statistics.mean(delta)/statistics.mean(a)))
    write_json(output/'refinement.json', dict(records=records, pairs=pairs,
               historical_25m_rounds_matched=len(old),
               limitation='Empirical mesh convergence of paired differences, not a rigorous continuum error bound.'))


def area_catalog_cached(config, pitch, cache, experiment):
    """All 81 release states are possible; cache only states actually evaluated."""
    plans = schedule(config)
    states = [tuple(round(p['sends_ns'][m]-config.target(r), 8) for m in INPUTS)
              + tuple(round(p['deadlines_ns'][v]-config.target(r), 8) for v in VERIFIERS)
              for r,p in enumerate(plans)]
    catalog = cache.setdefault(experiment, {})
    missing = list(dict.fromkeys(key for key in states if key not in catalog))
    if missing:
        rows = [dict(round_id=i, sends_ns=dict(zip(INPUTS, key[:4])),
                     deadlines_ns=dict(zip(VERIFIERS, key[4:]))) for i,key in enumerate(missing)]
        result = analyze(dict(rounds=rows), config, Threat(pitch_m=pitch))
        assert not result['boundary_touched']
        catalog.update(zip(missing, (r['area_m2'] for r in result['rounds'])))
    return states, catalog


def radial_boundary(state, config, angles):
    """Ray intersection with every input/output ellipse; P must be inside.

    This implements the same constant-speed constraints as margin_ns. It is
    deliberately restricted to the present convex region containing P; it must
    not silently integrate a general disconnected or offset danger region.
    """
    origin = np.asarray(config.positions_m['P'], dtype=float)
    direction = np.column_stack((np.cos(angles), np.sin(angles)))
    radius = np.full(len(angles), np.inf)
    for i, m in enumerate(INPUTS):
        f1 = np.asarray(config.positions_m[SOURCE[m]], dtype=float)
        for j, v in enumerate(VERIFIERS):
            f2 = np.asarray(config.positions_m[v], dtype=float)
            major = (state[4+j]-state[i]+EPS)*C/1e9/2
            focus = np.linalg.norm(f2-f1)/2
            if major <= focus:
                raise ValueError('degenerate ellipse unsupported by radial audit')
            axis = (f2-f1)/(2*focus) if focus else np.array([1.,0.])
            normal = np.array([-axis[1],axis[0]])
            offset = origin-(f1+f2)/2
            minor_sq = major**2-focus**2
            u0, v0 = offset@axis, offset@normal
            du, dv = direction@axis, direction@normal
            aa = du**2/major**2+dv**2/minor_sq
            bb = 2*(u0*du/major**2+v0*dv/minor_sq)
            cc = u0**2/major**2+v0**2/minor_sq-1
            if cc > 0:
                raise ValueError('P must lie in every ellipse for this audit')
            root = (-bb+np.sqrt(bb**2-4*aa*cc))/(2*aa)
            radius = np.minimum(radius,root)
    if np.min(radius) <= 10.:
        raise ValueError('protected disk must be contained for this audit')
    boundary = origin+radius[:,None]*direction
    if not (np.all(boundary[:,0] > -1500) and np.all(boundary[:,0] < 1500)
            and np.all(boundary[:,1] > -500) and np.all(boundary[:,1] < 2000)):
        raise ValueError('radial region exceeds historical grid domain')
    return radius


def polar_refine(historical, output):
    summary = json.loads((historical/'summary.json').read_text())
    base = TimingConfig.from_dict(summary['manifest']['base_config'])
    slacks = {(g['experiment'],g['strength_ns']):g['slack_ns'] for g in summary['groups']}
    records = []
    for amplitude in (10.,40.):
        for samples in (2048,8192,32768):
            angles = np.arange(samples)*2*np.pi/samples
            cache = {}
            for seed in summary['manifest']['evaluation_seeds']:
                pair = []
                for exp in ('A_fixed','B_frozen_slack'):
                    cfg = replace(base,seed=seed,deadline_slack_ns=slacks[exp,amplitude],
                                  noise=TimingNoise(mode='iid_discrete',discrete_half_range_ns=amplitude))
                    plans = schedule(cfg)
                    states = [tuple(round(p['sends_ns'][m]-cfg.target(r),8) for m in INPUTS)
                              +tuple(round(p['deadlines_ns'][v]-cfg.target(r),8) for v in VERIFIERS)
                              for r,p in enumerate(plans)]
                    for state in set(states):
                        if state not in cache:
                            radii = radial_boundary(state,cfg,angles)
                            cache[state] = float(np.pi*np.mean(radii**2-10.**2))
                            # Independent ray witness against the original max/min
                            # predicate, on 16 angles and 1 mm offsets.
                            from .geometry import margin_ns
                            row=dict(sends_ns=dict(zip(INPUTS,state[:4])),deadlines_ns=dict(zip(VERIFIERS,state[4:])))
                            for k in range(0,samples,samples//16):
                                d=np.array([np.cos(angles[k]),np.sin(angles[k])])
                                p=np.array(cfg.positions_m['P'])
                                assert margin_ns(p+(radii[k]-.001)*d,row,cfg)>0
                                assert margin_ns(p+(radii[k]+.001)*d,row,cfg)<0
                    pair.append(statistics.mean(cache[state] for state in states))
                records.append(dict(J_ns=amplitude,angles=samples,seed=seed,A_m2=pair[0],B_m2=pair[1],delta_m2=pair[1]-pair[0]))
            print('polar J={} angles={}'.format(amplitude,samples),flush=True)
    groups=[]
    for amplitude in (10.,40.):
        for samples in (2048,8192,32768):
            block=[r for r in records if r['J_ns']==amplitude and r['angles']==samples]
            groups.append(dict(J_ns=amplitude,angles=samples,
                **{k:statistics.mean(r[k] for r in block) for k in ('A_m2','B_m2','delta_m2')},
                delta_se_m2=statistics.stdev(r['delta_m2'] for r in block)/2))
    write_json(output/'polar.json',dict(groups=groups,records=records,
        method='Exact ellipse-ray roots, periodic angular quadrature; protect disk exactly; empirical angular convergence.'))


def robust_case(output, amplitude, device):
    """One paired native case; called in a fresh process."""
    import netsquid
    noise = TimingNoise(mode='iid', sigma_ns=math.sqrt(2/3)*amplitude,
                        pre_jitter_ns=5. if device else 0., post_jitter_ns=3. if device else 0.)
    base = xor_config(rounds=256, interval_ns=20000., deadline_slack_ns=5., noise=noise)
    calibration = calibrate_slack([run(replace(base, seed=s), 'netsquid') for s in CAL_SEEDS], .99)
    assert calibration['extra_slack_ns'] is not None
    blocks, rows = [], []
    for seed in EVAL_SEEDS:
        pair = []
        for exp, extra in (('A_fixed', 0.), ('B_frozen_slack', calibration['extra_slack_ns'])):
            config = replace(base, seed=seed, deadline_slack_ns=5.+extra)
            result = run(config, 'netsquid')
            geo = analyze(result, config)
            assert not geo['boundary_touched']
            sends = {e['packet_id']:e for e in result['trace'] if e['event']=='send'}
            for event in result['trace']:
                if event['event']=='arrival':
                    assert event['time_ns'] > sends[event['packet_id']]['time_ns']
            # Independent analytic timeline check with the actual sampled device
            # durations; no expected quantum outcomes are fed to the prover.
            for plan, row in zip(result['plans'], result['rounds']):
                arrivals = {m:plan['sends_ns'][m]+config.links()[m].delay_ns for m in INPUTS}
                ready = max(arrivals['Q'], max(arrivals[m] for m in INPUTS if m!='Q')+plan['pre_ns'])+plan['post_ns']
                timely = all(ready+config.links()['R'+v[-1]].delay_ns <= plan['deadlines_ns'][v]+1e-7 for v in VERIFIERS)
                assert (row['outcome']=='c') == timely
            block = dict(experiment=exp, seed=seed, slack_ns=config.deadline_slack_ns,
                         unsync_rate=result['statistics']['unsync_rate'], acceptance_rate=result['statistics']['acceptance_rate'],
                         mean_area_m2=geo['mean_area_m2'])
            blocks.append(block)
            for row,g,plan in zip(result['rounds'], geo['rounds'],result['plans']):
                rows.append(dict(experiment=exp, seed=seed, **row, area_m2=g['area_m2'],
                                 pre_ns=plan['pre_ns'], post_ns=plan['post_ns']))
            pair.append((result,geo))
        for a,b in zip(pair[0][0]['rounds'], pair[1][0]['rounds']):
            assert a['sends_ns']==b['sends_ns'] and a['arrival_unsync']==b['arrival_unsync']
        assert all(b['area_m2']>=a['area_m2'] for a,b in zip(pair[0][1]['rounds'],pair[1][1]['rounds']))
    write_json(output, dict(config=base.to_dict(), J_equivalent_ns=amplitude, device_jitter=device,
               netsquid_version=netsquid.__version__, calibration=calibration, blocks=blocks, rounds=rows,
               evaluation_seeds=EVAL_SEEDS, calibration_seeds=CAL_SEEDS, status='observation_only_no_certificate'))


def robustness(output):
    cases = []
    for amplitude in (10.,40.):
        for device in (False,True):
            path = output/('gaussian_J{}_device{}.json'.format(int(amplitude), int(device)))
            subprocess.run([sys.executable, '-m', 'enreditto_timing.paper_study', '--worker', str(path),
                            '--amplitude', str(amplitude)] + (['--device'] if device else []), check=True)
            case = json.loads(path.read_text())
            cases.append({k:v for k,v in case.items() if k!='rounds'})
            print('robustness J={} device={}'.format(amplitude,device),flush=True)
    write_json(output/'robustness.json', dict(cases=cases, native_rounds=12288,
               status='observation_only_no_certificate'))


def continuous_area_audit(output):
    """Reintegrate saved continuous-case events without another quantum run."""
    records=[]
    for path in sorted(output.glob('gaussian_J*_device*.json')):
        case=json.loads(path.read_text())
        config=TimingConfig.from_dict(case['config'])
        for samples in (1024,4096):
            angles=np.arange(samples)*2*np.pi/samples
            blocks={}
            for row in case['rounds']:
                target=config.target(row['round_id'])
                state=tuple(row['sends_ns'][m]-target for m in INPUTS)+tuple(row['deadlines_ns'][v]-target for v in VERIFIERS)
                r=radial_boundary(state,config,angles)
                blocks.setdefault((row['experiment'],row['seed']),[]).append(float(np.pi*np.mean(r**2-100.)))
            for seed in EVAL_SEEDS:
                a=statistics.mean(blocks['A_fixed',seed]);b=statistics.mean(blocks['B_frozen_slack',seed])
                records.append(dict(J_ns=case['J_equivalent_ns'],device=case['device_jitter'],angles=samples,seed=seed,
                                    A_m2=a,B_m2=b,delta_m2=b-a))
        print('continuous area '+path.name,flush=True)
    write_json(output/'continuous_area.json',dict(records=records,
        method='Same ellipse-ray integration; 1024/4096 angles on all saved native evaluation rounds.'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--historical',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--phase',choices=('refinement','polar','robustness','continuous_area'), default='refinement')
    parser.add_argument('--worker',type=Path)
    parser.add_argument('--amplitude',type=float)
    parser.add_argument('--device',action='store_true')
    args=parser.parse_args()
    if args.worker:
        robust_case(args.worker,args.amplitude,args.device)
        return
    if args.output is None:
        parser.error('--output is required')
    args.output.mkdir(parents=True,exist_ok=True)
    sentinel=args.output/(args.phase+'.json')
    if sentinel.exists():
        raise ValueError('preserve existing results: '+str(sentinel))
    if args.phase in ('refinement','polar'):
        if args.historical is None:
            parser.error('--historical is required for refinement')
        operation = refine if args.phase=='refinement' else polar_refine
        operation(args.historical,args.output)
    elif args.phase=='continuous_area':
        continuous_area_audit(args.output)
    else:
        robustness(args.output)


if __name__=='__main__':
    main()
