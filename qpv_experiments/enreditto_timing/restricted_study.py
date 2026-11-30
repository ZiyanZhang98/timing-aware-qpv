"""A/B geometry study and exact restricted-policy T3--T5 instance."""
import argparse
import csv
from dataclasses import asdict, replace
from fractions import Fraction
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform

from .certificate import certify
from .distributed import Deployment, run_attack
from .geometry import Threat, analyze
from .timing_model import TimingNoise, xor_config
from .simulation import run
from .timing_study import calibrate_slack, plot, summarize, write_json
from .provenance import source_hashes


def closed_block_validation(config, deployment, certificate, backend, blocks=8):
    """Exercise the fixed-N rule, not an estimate of a 10^-6 tail."""
    from scipy.stats import binom
    d = certificate['design']
    if d is None:
        return dict(status='no_positive_gap')
    n, threshold = d['rounds'], d['threshold']
    k = math.ceil(n*threshold)
    observations = []
    for block in range(blocks):
        cfg = replace(config, rounds=n, seed=500007+block)
        honest = run(cfg, backend)
        observations.append(dict(block=block, role='honest', correct=honest['statistics']['outcomes']['c'],
                                 accepted=honest['statistics']['outcomes']['c'] >= k))
        for policy in ('W', 'E'):
            for hub in range(3):
                attack = run_attack(cfg, deployment, policy, hub, backend, honest['plans'])
                score = attack['statistics']['outcomes']['c']
                observations.append(dict(block=block, role=policy, hub=hub, correct=score, accepted=score >= k))
    # A pre-block mixture of fixed policies has a mixture of these binomial tails.
    tails = [float(binom.sf(k-1, n, float(Fraction(p['probabilities_exact'][0]))))
             for p in certificate['policies']]
    return dict(status='restricted_design_exercised', rounds=n, threshold=threshold, integer_threshold=k,
                observations=observations, binomial_worst_policy_tail=max(tails),
                binomial_honest_reject=float(binom.cdf(k-1, n, certificate['honest_lower'])),
                limitation='Eight blocks exercise classification; analytic bounds, not these counts, address rare tails.')


def execute(output, backend='netsquid', rounds=256, blocks=4):
    if type(rounds) is not int or rounds < 1 or type(blocks) is not int or not 2 <= blocks <= 100000:
        raise ValueError('positive rounds and 2..100000 blocks required')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('output must be empty; historical results are preserved')
    base = xor_config(rounds=rounds, interval_ns=20000., deadline_slack_ns=5.)
    strengths = (0., 2., 5., 10., 20., 40.)
    deployments = [Deployment((x,)*3) for x in (.2, .26, .9)]
    threat = Threat()
    seeds = [7+i for i in range(blocks)]
    cal_seeds = [100007+i for i in range(blocks)]
    metadata = dict(model='closed-WE-v1', backend=backend, base_config=base.to_dict(),
                    package_versions={name: version(name) for name in ('numpy', 'scipy', 'matplotlib')},
                    python=platform.python_version(), machine=platform.machine(),
                    assumptions_document='docs/TIMING_RESTRICTED_ASSUMPTIONS.md',
                    proof_document='docs/TIMING_RESTRICTED_PROOF.md',
                    evaluation_seeds=seeds, calibration_seeds=cal_seeds, block_validation_seeds=list(range(500007,500015)),
                    strengths_ns=strengths, strength_meaning='half-range of equiprobable {-J,0,J}; not standard deviation',
                    deployments=[asdict(d) for d in deployments], threat=asdict(threat), target=.99,
                    source_sha256=source_hashes(),
                    data_origin='synthetic known law; no hardware traces', general_qpv_soundness=False)
    if backend == 'netsquid':
        import netsquid
        metadata['netsquid_version'] = netsquid.__version__
    write_json(output/'manifest.json', metadata)
    groups, block_rows, attacks, certificates, calibrations = [], [], [], [], []
    fields = ['experiment','J_ns','seed','round_id','role','deployment','hub','outcome','arrival_unsync','area_m2']
    selected_instance = None
    with (output/'rounds.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for amplitude in strengths:
            cfg = replace(base, noise=TimingNoise(mode='iid_discrete', discrete_half_range_ns=amplitude))
            calibration = calibrate_slack([run(replace(cfg, seed=s), backend) for s in cal_seeds], .99)
            calibrations.append(dict(J_ns=amplitude, **calibration))
            if calibration['extra_slack_ns'] is None:
                raise RuntimeError('finite, lossless default law must admit a slack calibration')
            for experiment, extra in (('A_fixed',0.), ('B_frozen_slack',calibration['extra_slack_ns'])):
                design_cfg = replace(cfg, deadline_slack_ns=base.deadline_slack_ns+extra)
                for i, deployment in enumerate(deployments):
                    cert = certify(design_cfg, deployment)
                    certificates.append(dict(experiment=experiment,J_ns=amplitude,deployment=i,certificate=cert))
                    if experiment == 'B_frozen_slack' and amplitude == 10 and i == 1:
                        selected_instance = (design_cfg, deployment, cert)
                points = []
                for block, seed in enumerate(seeds):
                    current = replace(design_cfg, seed=seed)
                    honest = run(current, backend)
                    geometry = analyze(honest, current, threat)
                    spread = sorted(r['residual_spread_ns'] for r in honest['rounds'])
                    item = dict(experiment=experiment,J_ns=amplitude,block=block,seed=seed,
                                unsync_rate=honest['statistics']['unsync_rate'],
                                acceptance_rate=honest['statistics']['acceptance_rate'],
                                mean_area_m2=geometry['mean_area_m2'],
                                spread_p95_ns=spread[math.ceil(.95*len(spread))-1])
                    points.append(item)
                    block_rows.append(item)
                    for r, g in zip(honest['rounds'], geometry['rounds']):
                        writer.writerow(dict(experiment=experiment,J_ns=amplitude,seed=seed,round_id=r['round_id'],
                                             role='honest',outcome=r['outcome'],arrival_unsync=r['arrival_unsync'],area_m2=g['area_m2']))
                    for i, deployment in enumerate(deployments):
                        for policy in ('W','E'):
                            for hub in range(3):
                                attack = run_attack(current,deployment,policy,hub,backend,honest['plans'])
                                attacks.append(dict(experiment=experiment,J_ns=amplitude,seed=seed,deployment=i,
                                                    policy=policy,hub=hub,statistics=attack['statistics']))
                                for r in attack['rounds']:
                                    writer.writerow(dict(experiment=experiment,J_ns=amplitude,seed=seed,round_id=r['round_id'],
                                                         role=policy,deployment=i,hub=hub,outcome=r['outcome']))
                                if block == 0 and amplitude == 10 and i == 1 and hub in (0,2) and experiment=='B_frozen_slack':
                                    write_json(output/('attack_'+policy+'_hub'+str(hub)+'.json'),attack)
                    if block == 0 and amplitude == strengths[-1]:
                        write_json(output/('representative_'+experiment+'.json'),honest)
                        write_json(output/('geometry_'+experiment+'.json'),geometry)
                group = dict(experiment=experiment,scenario='iid_discrete',strength_ns=amplitude,
                             slack_ns=design_cfg.deadline_slack_ns,statistics=summarize(points))
                groups.append(group)
                print('{} J={} slack={} honest={:.3f} area={:.0f}'.format(experiment,amplitude,design_cfg.deadline_slack_ns,
                      group['statistics']['acceptance_rate']['mean'],group['statistics']['mean_area_m2']['mean']),flush=True)
    summary = dict(manifest=metadata,groups=groups,blocks=block_rows,attacks=attacks,
                   calibration=calibrations,certificates=certificates)
    # Analytic slack sensitivity on an unchanged deployment/law. No new simulation campaign.
    sensitivity = []
    config, deployment, cert = selected_instance
    for slack in (5.,10.,15.,20.,30.):
        sensitivity.append(dict(slack_ns=slack,certificate=certify(replace(config,deadline_slack_ns=slack),deployment)))
    summary['slack_sensitivity'] = sensitivity
    write_json(output/'summary.json',summary)
    write_json(output/'block_validation.json',closed_block_validation(config,deployment,cert,backend))
    plot(summary,output,scenario='iid_discrete',xlabel='Trigger jitter half-range J (ns)')
    from .validation import validate
    write_json(output/'geometry_validation.json',validate(backend, replace(base,rounds=1)))
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--backend',choices=('netsquid','reference'),default='netsquid')
    parser.add_argument('--rounds',type=int,default=256)
    parser.add_argument('--blocks',type=int,default=4)
    args=parser.parse_args()
    execute(args.output,args.backend,args.rounds,args.blocks)


if __name__ == '__main__':
    main()
