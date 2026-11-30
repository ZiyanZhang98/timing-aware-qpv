"""Pointwise confidence diagnostics for the existing TC-VVS experiment.

Replay the saved calibration seeds. Independent block means are the sampling
units; correlated rounds are never pooled as independent Bernoulli trials.
No selection rule or archived experiment is changed.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import xlogy
from scipy.stats import t

from .qdnl_full_theta_benchmark import (
    BenchmarkParameters, block_rates, schematic_qdnl_positions,
)


def kl_interval(mean, blocks, alpha=.05, two_sided=True):
    """Invert fixed-sample Chernoff bounds for independent [0,1] block means."""
    mean = np.asarray(mean, dtype=float)
    cutoff = math.log((2 if two_sided else 1)/alpha)/blocks

    def divergence(q):
        with np.errstate(divide='ignore', invalid='ignore'):
            return (xlogy(mean, mean)-xlogy(mean, q)
                    + xlogy(1-mean, 1-mean)-xlogy(1-mean, 1-q))

    lo = np.zeros_like(mean)
    hi = mean.copy()
    for _ in range(55):
        mid = (lo+hi)/2
        outside = divergence(mid) > cutoff
        lo = np.where(outside, mid, lo)
        hi = np.where(outside, hi, mid)
    lower = np.where(mean == 0, 0., (lo+hi)/2)
    lo = mean.copy()
    hi = np.ones_like(mean)
    for _ in range(55):
        mid = (lo+hi)/2
        outside = divergence(mid) > cutoff
        hi = np.where(outside, mid, hi)
        lo = np.where(outside, lo, mid)
    upper = np.where(mean == 1, 1., (lo+hi)/2)
    return lower, upper


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(archive, output):
    output.mkdir(parents=True, exist_ok=True)
    saved = json.loads((archive/'summary.json').read_text())
    experiment = saved['experiment_2']
    cases = experiment['cases']
    params = BenchmarkParameters(**saved['parameters'])
    cache = output/'calibration_block_rates.npz'
    if cache.exists():
        pools = np.load(cache)['pools']
    else:
        positions = schematic_qdnl_positions()
        pools = []
        for i, case in enumerate(cases):
            si = experiment['stress_levels'].index(case['stress'])
            slack = tuple(float(x) for x in case['slack_vector_ns'].split('/'))
            wi = [tuple(x) for x in experiment['slack_profiles_ns']].index(slack)
            pi = experiment['candidates'].index(case['node'])
            seed = 20_000_000+si*1_000_000+wi*10_000+pi*1_000
            pools.append(block_rates(positions, case['node'], slack, case['stress'],
                                     512, 128, seed, params))
            if (i+1) % 12 == 0:
                print(f'Replayed {i+1}/{len(cases)} calibration cases', flush=True)
        pools = np.asarray(pools)
        np.savez_compressed(cache, pools=pools)
    assert pools.shape == (108, 512)
    rows = []
    for budget in [2, 4, 8, 16, 32, 64, 512]:
        sample = pools[:, :budget]
        means = sample.mean(axis=1)
        sem = sample.std(axis=1, ddof=1)/math.sqrt(budget)
        t_low = np.maximum(0., means-t.ppf(.975, budget-1)*sem)
        t_high = np.minimum(1., means+t.ppf(.975, budget-1)*sem)
        low, high = kl_interval(means, budget)
        lcb, _ = kl_interval(means, budget, two_sided=False)
        for i, case in enumerate(cases):
            rows.append(dict(case_index=i, node=case['node'], stress=case['stress'],
                             slack_vector_ns=case['slack_vector_ns'], blocks=budget,
                             mean=float(means[i]), approximate_t95_lower=float(t_low[i]),
                             approximate_t95_upper=float(t_high[i]),
                             bounded95_lower=float(low[i]), bounded95_upper=float(high[i]),
                             bounded95_one_sided_lower=float(lcb[i]),
                             empirical_pass=bool(means[i] >= .95),
                             two_sided_supports_target=bool(low[i] >= .95),
                             one_sided_supports_target=bool(lcb[i] >= .95),
                             reference_mean=case['true_probability'],
                             reference_label=case['truth_status']))
    write_csv(output/'case_confidence_intervals.csv', rows)

    # Reproduce the original resampling stream exactly, then add diagnostics.
    rng = np.random.default_rng(31_415_926)
    labels = np.array([c['truth_status'] == 'eligible' for c in cases])
    resampled = []
    totals = []
    for budget in [2, 4, 8, 16, 32, 64]:
        all_means, all_sems = [], []
        for trial in range(200):
            sample = np.asarray([pool[rng.choice(len(pool), budget, replace=False)]
                                 for pool in pools])
            all_means.append(sample.mean(axis=1))
            all_sems.append(sample.std(axis=1, ddof=1)/math.sqrt(budget))
        means, sems = np.asarray(all_means), np.asarray(all_sems)
        t_lower = np.maximum(0., means-t.ppf(.95, budget-1)*sems)
        lower, upper = kl_interval(means, budget)
        lcb, _ = kl_interval(means, budget, two_sided=False)
        decisions = {'empirical_mean': means >= .95,
                     'approximate_t_lcb95': t_lower >= .95,
                     'bounded_lcb95_diagnostic': lcb >= .95}
        for method, prediction in decisions.items():
            resampled.append(dict(blocks=budget, method=method,
                                  false_inclusion=float(prediction[:, ~labels].mean()),
                                  false_exclusion=float((~prediction[:, labels]).mean())))
        selected = decisions['empirical_mean']
        totals.append(dict(blocks=budget, trials=200, cases=108,
                           empirical_selected_count=int(selected.sum()),
                           selected_with_two_sided_support=int((selected & (lower >= .95)).sum()),
                           selected_with_one_sided_support=int((selected & (lcb >= .95)).sum()),
                           median_interval_width=float(np.median(upper-lower)),
                           selected_t_zero_variance_count=int((selected & (sems == 0)).sum())))
        np.savez_compressed(output/f'resampling_{budget}_blocks.npz', means=means,
                            sems=sems, ci_lower=lower, ci_upper=upper, one_sided_lower=lcb)
    write_csv(output/'resampling_diagnostics.csv', resampled)
    write_csv(output/'confidence_summary.csv', totals)
    # Regression check: this is the same experiment, with only additional statistics.
    for row in experiment['metrics']:
        method = {'mean TC-VVS':'empirical_mean', 'LCB TC-VVS':'approximate_t_lcb95'}.get(row['method'])
        if method:
            actual = next(r for r in resampled if r['blocks'] == row['calibration_blocks'] and r['method'] == method)
            assert abs(actual['false_inclusion']-row['false_inclusion_rate']) < 1e-12
            assert abs(actual['false_exclusion']-row['false_exclusion_rate']) < 1e-12
    report = dict(confidence=.95, independent_sampling_unit='128-round block mean',
                  method='Fixed-sample Chernoff-KL inversion for independent [0,1] block means',
                  scope='Pointwise, fixed setting and budget; not simultaneous or valid after adaptive selection',
                  t_intervals='Approximate normal-block diagnostics; not finite-sample guarantees, particularly for small budgets or zero sample variance',
                  reference='Original 512-block 99% t-based labels retained as empirical comparators, not known ground truth',
                  selection_rule_changed=False, legacy_metrics_reproduced=True,
                  budgets=totals, selection_diagnostics=resampled)
    (output/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.archive, args.output)
