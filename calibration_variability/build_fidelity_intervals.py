"""Recover Fig. 3 trials and repeat Fig. 4 calibration with fixed reference regions.

Run with the original benchmark dependencies (numpy/scipy):
  PYTHONPATH=../../enreditto_timing:/path/to/Enreditto python3 build_fidelity_intervals.py
The original archived CSVs are never overwritten. Output includes every trial.
"""
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from enreditto_timing import qdnl_full_theta_benchmark as bm

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'journal_data'
ARCHIVE = ROOT.parent / 'results' / 'qdnl_full_theta_triangle_v2'
PARAMS = bm.BenchmarkParameters()
TRIALS = 200
VVS_KEYS = ('false_inclusion_rate', 'false_exclusion_rate', 'selection_jaccard')
MPLI_KEYS = ('false_safe_ratio', 'false_unsafe_ratio', 'hausdorff_km',
             'false_safe_area_km2', 'false_unsafe_area_km2',
             'truth_area_km2', 'predicted_area_km2', 'iou')


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    path = DATA / name
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, group_keys, metrics):
    groups = {}
    for row in rows:
        group = tuple(row[k] for k in group_keys)
        groups.setdefault(group, []).append(row)
    result = []
    for group, items in groups.items():
        out = dict(zip(group_keys, group))
        out['trials'] = len(items)
        for metric in metrics:
            values = np.array([r[metric] for r in items])
            out[metric] = float(values.mean())
            out[metric + '_p05'] = float(np.quantile(values, .05))
            out[metric + '_p95'] = float(np.quantile(values, .95))
        result.append(out)
    return result


def vvs_pool(job):
    index, row = job
    si, wi, pi = index // 36, (index % 36) // 4, index % 4
    seed = 20_000_000 + si * 1_000_000 + wi * 10_000 + pi * 1_000
    return bm.block_rates(bm.schematic_qdnl_positions(), row['node'],
                          tuple(map(float, row['slack_vector_ns'].split('/'))),
                          float(row['stress']), 512, 128, seed, PARAMS)


def vvs():
    cases = read(ARCHIVE / 'experiment2_cases.csv')
    cache = DATA / 'vvs_calibration_pools.npz'
    if cache.exists():
        pools = np.load(cache)['pools']
    else:
        with ProcessPoolExecutor(max_workers=4) as executor:
            pools = []
            for i, pool in enumerate(executor.map(vvs_pool, enumerate(cases))):
                pools.append(pool)
                if (i + 1) % 12 == 0:
                    print('VVS pools: %d/108' % (i + 1), flush=True)
        pools = np.asarray(pools)
        np.savez_compressed(cache, pools=pools)
    actual = np.array([r['truth_status'] == 'eligible' for r in cases])
    assert all(r['truth_status'] != 'ambiguous' for r in cases)
    rng = np.random.default_rng(31_415_926)
    rows = []
    for budget in (2, 4, 8, 16, 32, 64):
        for trial in range(TRIALS):
            estimates = np.array([pool[rng.choice(len(pool), budget, replace=False)].mean()
                                  for pool in pools])
            for method, selected in [('geometric VVS', np.ones(len(cases), dtype=bool)),
                                     ('mean TC-VVS', estimates >= .95)]:
                rows.append(dict(method=method, calibration_blocks=budget, trial=trial,
                    false_inclusion_rate=float(np.sum(selected & ~actual) / np.sum(~actual)),
                    false_exclusion_rate=float(np.sum(~selected & actual) / np.sum(actual)),
                    selection_jaccard=float(np.sum(selected & actual) / np.sum(selected | actual))))
    summary = summarize(rows, ('method', 'calibration_blocks'), VVS_KEYS)
    old = {(r['method'], int(r['calibration_blocks'])): r for r in read(DATA / 'vvs_metrics.csv')}
    for r in summary:
        for k in VVS_KEYS:
            np.testing.assert_allclose(r[k], float(old[r['method'], r['calibration_blocks']][k]),
                                       rtol=0, atol=1e-12)
    write('vvs_trials.csv', rows)
    write('vvs_intervals.csv', summary)
    print('VVS: all original plotted means reproduced to 1e-12.', flush=True)


def geometry():
    positions = bm.schematic_qdnl_positions()
    verifiers = np.array([positions[n] for n in bm.QDNL_VERIFIERS])
    origin = np.array(positions[bm.QDNL_PROVER])
    angles = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    limit = bm._convex_radial_limit(origin, verifiers, angles)
    return positions, verifiers, origin, angles, limit


def distances(points, verifiers):
    return (np.stack([np.linalg.norm(points - v, axis=1) for v in verifiers[bm.INPUT_SOURCE_INDEX]]),
            np.stack([np.linalg.norm(points - v, axis=1) for v in verifiers]))


def calibration_boundary(stress, seed, blocks=16, rounds=64):
    positions, verifiers, origin, angles, limit = geometry()
    sends, deadlines = bm._schedule_states(positions, bm.QDNL_PROVER, (50., 100., 150.),
                                           stress, blocks, rounds, seed, PARAMS)
    def probability(points):
        din, dout = distances(points, verifiers)
        return bm._predicted_probability(sends, deadlines, din, dout,
                                         PARAMS.attack_nominal_processing_ns,
                                         PARAMS.attack_speed_m_s)
    return np.minimum(bm._radial_boundary(probability, origin, angles, .05,
                                         PARAMS.protected_radius_m), limit)


def reference_boundary(si, stress):
    positions, verifiers, origin, angles, limit = geometry()
    sends, deadlines = bm._schedule_states(positions, bm.QDNL_PROVER, (50., 100., 150.),
        stress, 32, 64, 50_000_000 + si * 100_000, PARAMS)
    def probability(points):
        din, dout = distances(points, verifiers)
        return bm._event_oracle_probability(sends, deadlines, din, dout, stress,
                                            60_000_000 + si * 100_000, PARAMS)
    return np.minimum(bm._radial_boundary(probability, origin, angles, .05,
                                         PARAMS.protected_radius_m), limit)


def mpli_trial(job):
    si, stress, trial, truth = job
    # Repetition zero reproduces the published run. New seed ranges are disjoint.
    seed = (40_000_000 + si * 100_000 if trial == 0
            else 70_000_000 + si * 1_000_000 + trial * 100)
    predicted = calibration_boundary(stress, seed)
    angles = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    row = bm._radial_metrics(predicted, truth, angles, PARAMS.protected_radius_m)
    row.update(method='TC-MPLI', stress=stress, trial=trial, calibration_seed=seed)
    return row, predicted


def mpli():
    stresses = (0., .5, 1., 1.5, 2.)
    angles = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    nominal = calibration_boundary(0., 30_000_000, blocks=1, rounds=1)
    truths = np.array([reference_boundary(i, s) for i, s in enumerate(stresses)])
    old = {(r['method'], float(r['stress'])): r for r in read(DATA / 'mpli_metrics.csv')}
    rows, boundaries = [], []
    with ProcessPoolExecutor(max_workers=4) as executor:
        for si, stress in enumerate(stresses):
            base = bm._radial_metrics(nominal, truths[si], angles, PARAMS.protected_radius_m)
            for k in MPLI_KEYS:
                np.testing.assert_allclose(base[k], float(old['conference MPLI', stress][k]),
                                           rtol=0, atol=1e-10)
            jobs = [(si, stress, trial, truths[si]) for trial in range(TRIALS)]
            predicted = []
            for trial, (row, boundary) in enumerate(executor.map(mpli_trial, jobs)):
                if trial == 0:
                    for k in MPLI_KEYS:
                        np.testing.assert_allclose(row[k], float(old['TC-MPLI', stress][k]),
                                                   rtol=0, atol=1e-10)
                rows.append(row)
                rows.append(dict(base, method='conference MPLI', stress=stress,
                                 trial=trial, calibration_seed=''))
                predicted.append(boundary)
                if (trial + 1) % 50 == 0:
                    print('MPLI stress %s: %d/200' % (stress, trial + 1), flush=True)
            boundaries.append(predicted)
    write('mpli_trials.csv', rows)
    write('mpli_intervals.csv', summarize(rows, ('method', 'stress'), MPLI_KEYS))
    np.savez_compressed(DATA / 'mpli_repeated_boundaries.npz', stresses=stresses,
                        angles=angles, reference=truths, nominal=nominal,
                        predicted=np.array(boundaries))
    print('MPLI: original reference and trial zero reproduced; 200 calibration runs saved.', flush=True)


if __name__ == '__main__':
    archived = json.loads((ARCHIVE / 'summary.json').read_text())
    assert bm.asdict(PARAMS) == archived['parameters']
    vvs()
    mpli()
    metadata = dict(trials=TRIALS, percentile_range=[5, 95],
        vvs='Original seeds, original fixed reference labels; independent subset draws from each 512-block pool.',
        mpli='200 independent 16-block calibration datasets per stress; 64 rounds/block; original 32-block empirical ground truth fixed.',
        mpli_trial_zero='Original archived calibration seeds, checked against original metrics.',
        mpli_new_seeds='70000000 + stress_index * 1000000 + trial * 100, trials 1..199; 16 consecutive seeds per run.',
        interval_interpretation='Empirical 5th--95th percentile range of repeated decisions, not a confidence interval for the mean.',
        benchmark_sha256=hashlib.sha256(Path(bm.__file__).read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (DATA / 'fidelity_intervals_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
