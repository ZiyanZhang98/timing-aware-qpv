"""Exact finite-support T3 instance for the CLOSED six-policy W/E family.

No empirical acceptance rate, grid area, or generic quantum-security bound is
used. Channel delays are the specified binary-float constants; subsequent
inequalities and probabilities are evaluated with exact rational arithmetic.
"""
from fractions import Fraction
from itertools import product
import math
import numpy as np

from .distributed import Deployment, attack_links, validate_protocol
from .timing_model import Clock, EPS, INPUTS
from .security import ConditionalEnvelope, design

MODEL_ID = 'closed-WE-iid-discrete-v1'


def exact(value):
    return Fraction(value)


def validate_law(config):
    validate_protocol(config)
    n = config.noise
    if n.mode not in ('ideal', 'iid_discrete'):
        raise ValueError('certificate requires the known iid finite-support law')
    if (any(c != Clock() for c in list(config.clocks.values())+list(config.clock_estimates.values()))
            or config.input_offsets_ns or config.memory_ns is not None):
        raise ValueError('certificate requires ideal clocks, zero prescribed offsets and ideal memory')
    if (n.sigma_ns or n.common_delay_ns or any(n.input_delays_ns.values())
            or n.timestamp_sigma_ns or n.pre_jitter_ns or n.post_jitter_ns):
        raise ValueError('certificate does not cover additional trigger/device/timestamp errors')
    values = n.discrete_values_ns if n.discrete_values_ns else (-n.discrete_half_range_ns, 0., n.discrete_half_range_ns)
    amplitude = max(abs(x) for x in values) if n.mode == 'iid_discrete' else 0.
    if min(config.first_arrival_ns-config.links()[m].calibration_ns-amplitude for m in INPUTS) < 0:
        raise ValueError('some support states would emit before simulation start')
    return amplitude


def outcome_laws(config, deployment=Deployment()):
    amplitude = exact(validate_law(config))
    noise = config.noise
    values = noise.discrete_values_ns if noise.discrete_values_ns else (-float(amplitude), 0., float(amplitude))
    weights = noise.discrete_weights if noise.discrete_weights else (1, 1, 1)
    states = tuple(zip(values, weights))
    total_weight = sum(weights)**4
    honest = config.links()
    attack = {h: attack_links(config, deployment, h) for h in range(3)}
    tolerance = exact(EPS)
    h_count = 0
    last_event = Fraction(0)
    counts = {(p, h): 0 for p in ('W', 'E') for h in range(3)}
    margins = {k: [] for k in counts}
    for realization in product(states, repeat=4):
        jitter = {m: exact(value) for m, (value, _) in zip(INPUTS, realization)}
        weight = math.prod(w for _, w in realization)
        honest_ready = max(jitter['Q'], max(jitter[m] for m in INPUTS[1:])+exact(config.pre_ns))
        honest_margin = exact(config.processing_budget_ns)+exact(config.deadline_slack_ns)-honest_ready-exact(config.post_ns)
        last_event = max(last_event, honest_ready+exact(config.post_ns)
                         +max(exact(honest['R'+str(j)].delay_ns) for j in range(3)))
        h_count += weight * (honest_margin >= -tolerance)
        for hub, links in attack.items():
            # Times relative to the same nominal honest arrival T_r.
            arrivals = {
                m: -exact(honest[m].calibration_ns)+jitter[m]+exact(links[m].delay_ns)
                   +(exact(links['F'+m].delay_ns) if 'F'+m in links else 0)
                for m in INPUTS}
            latest = min(exact(config.processing_budget_ns)+exact(config.deadline_slack_ns)
                         +exact(honest['R'+str(j)].calibration_ns)-exact(links['R'+str(j)].delay_ns)
                         for j in range(3))
            times = dict(W=max(arrivals['Q'], max(arrivals[m] for m in INPUTS[1:])+exact(deployment.pre_ns)),
                         E=arrivals['Q']+exact(deployment.pre_ns))
            for policy, time in times.items():
                margin = latest-time-exact(deployment.post_ns)
                counts[policy, hub] += weight * (margin >= -tolerance)
                margins[policy, hub].append(margin)
                last_event = max(last_event, time+exact(deployment.post_ns)
                                 +max(exact(links['R'+str(j)].delay_ns) for j in range(3)))
    earliest_release = min(-exact(honest[m].calibration_ns)-amplitude for m in INPUTS)
    if exact(config.interval_ns) <= last_event-earliest_release:
        raise ValueError('conditional certificate requires nonoverlapping rounds for every support state and policy')
    laws = []
    for (policy, hub), count in counts.items():
        timely = Fraction(count, total_weight)
        correct = timely if policy == 'W' else timely*Fraction(3, 4)
        wrong = Fraction(0) if policy == 'W' else timely*Fraction(1, 4)
        laws.append(dict(policy=policy, hub=hub, timely=timely,
                         probabilities=(correct, wrong, Fraction(0), 1-timely),
                         min_margin_ns=float(min(margins[policy, hub])),
                         max_margin_ns=float(max(margins[policy, hub]))))
    return Fraction(h_count, total_weight), laws


def outward(probability, upper):
    if probability in (0, 1):
        return float(probability)
    return float(np.nextafter(float(probability), math.inf if upper else -math.inf))


def certify(config, deployment=Deployment(), alpha=.01, beta=1e-6):
    h, laws = outcome_laws(config, deployment)
    a = max(law['probabilities'][0] for law in laws)
    result = dict(model=MODEL_ID, scope='only W/E and hubs 0,1,2 chosen before each block; fixed supplied deployment',
                  general_qpv_soundness=False,
                  state_count=(len(config.noise.discrete_values_ns) or 3)**4,
                  scores=dict(c=1, w=0, l=0, a=0), hard_abort=False,
                  calibration_failure_budget=0., law_source='assumed known finite-support iid model, not fitted data',
                  honest_correct_exact=str(h), adversary_correct_upper_exact=str(a),
                  honest_lower=outward(h, False), adversary_upper=outward(a, True),
                  policies=[dict(policy=x['policy'], hub=x['hub'], timely_exact=str(x['timely']),
                                 probabilities_exact=[str(p) for p in x['probabilities']],
                                 min_margin_ns=x['min_margin_ns'], max_margin_ns=x['max_margin_ns']) for x in laws])
    if h <= a:
        result.update(status='no_positive_gap', design=None)
    else:
        envelope = ConditionalEnvelope(result['adversary_upper'], result['honest_lower'], 0., 1.,
                                       'docs/TIMING_RESTRICTED_PROOF.md; '+MODEL_ID)
        result.update(status='certified_for_closed_family',
                      design=design(envelope, alpha, beta))
    return result
