"""Closed W/E strategy family: physical interception, one Q route, one answer.

Policy and hub are fixed before a block. This is not an unrestricted No-PE
adversary interface. All classical/quantum forwarding uses Runtime.send.
"""
from dataclasses import asdict, dataclass, replace
import math
import random

from qpv import runtime_session
from qpv.timing import Link, nonnegative
from .timing_model import C, INPUTS, SOURCE, VERIFIERS, XOR_TABLE, distance, schedule, validate_replay
from .simulation import Prover, _run


@dataclass(frozen=True)
class Deployment:
    fractions: tuple = (.2, .2, .2)
    speed_m_s: float = C
    protected_radius_m: float = 10.
    pre_ns: float = 0.
    post_ns: float = 0.

    def __post_init__(self):
        if len(self.fractions) != 3 or not all(math.isfinite(x) and 0 < x < 1 for x in self.fractions):
            raise ValueError("three interception fractions strictly between zero and one required")
        if not 0 < self.speed_m_s <= C:
            raise ValueError("invalid attack speed")
        for name in ("protected_radius_m", "pre_ns", "post_ns"):
            nonnegative(name, getattr(self, name))

    def positions(self, config):
        result = {}
        for i, v in enumerate(VERIFIERS):
            result['A'+str(i)] = tuple(config.positions_m[v][k] + self.fractions[i]*(config.positions_m['P'][k]-config.positions_m[v][k]) for k in range(2))
            if distance(result['A'+str(i)], config.positions_m['P']) <= self.protected_radius_m:
                raise ValueError("attack node lies inside the protected region")
        return result


def validate_protocol(config):
    if config.input_bits != 1 or tuple(config.function_table) != XOR_TABLE:
        raise ValueError("restricted strategy model requires the specified single-bit XOR protocol")
    if config.link_overrides:
        raise ValueError("interception currently requires straight homogeneous honest links; fixed hardware placement is unspecified")


def attack_links(config, deployment, hub):
    validate_protocol(config)
    if type(hub) is not int or hub not in (0, 1, 2):
        raise ValueError("hub must be 0, 1 or 2")
    positions = deployment.positions(config)
    receiver = 'A'+str(hub)
    links = {}
    for m in INPUTS:
        src = SOURCE[m]
        tap = 'A'+src[-1]
        kind = 'quantum' if m == 'Q' else 'classical'
        links[m] = Link(src, tap, kind, distance(config.positions_m[src], positions[tap]), config.honest_speed_m_s)
        if tap != receiver:
            links['F'+m] = Link(tap, receiver, kind, distance(positions[tap], positions[receiver]), deployment.speed_m_s)
    for v in VERIFIERS:
        links['R'+v[-1]] = Link(receiver, v, 'classical', distance(positions[receiver], config.positions_m[v]), deployment.speed_m_s)
    return links


class EarlyProver(Prover):
    def __init__(self, runtime, config, durations, node):
        super().__init__(runtime, config, durations, node=node, bind_inputs=False)
        self.basis_rng = random.Random(config.seed ^ 0x4561726C)

    def receive(self, packet):
        if packet.link != 'Q':
            return
        r = packet.round_id
        # Setup time is a local duration and never waits for classical shares.
        self.runtime.schedule_at(self.node, self.runtime.now_ns+self.durations[r]['pre_ns'],
                                 lambda: self.measure_early(r, packet.payload))

    def measure_early(self, r, qubit):
        basis = self.basis_rng.choice(('X', 'Z'))
        outcome = self.runtime.measure(self.node, qubit, basis)
        self.runtime.record('measurement', self.node, r, outcome=outcome, chosen_basis=basis)
        self.runtime.schedule_at(self.node, self.runtime.now_ns+self.durations[r]['post_ns'],
                                 lambda: self.respond(r, outcome))


def run_attack(config, deployment=Deployment(), policy='W', hub=0, backend='netsquid', replay=None):
    if policy not in ('W', 'E'):
        raise ValueError("closed strategy family contains only W and E")
    links = attack_links(config, deployment, hub)
    plans = schedule(config) if replay is None else replay
    validate_replay(config, plans)
    role_config = replace(config, memory_ns=None)
    durations = [dict(pre_ns=deployment.pre_ns, post_ns=deployment.post_ns) for _ in plans]
    node = 'A'+str(hub)

    def factory(runtime, local_config, local_durations):
        if policy == 'W':
            prover = Prover(runtime, local_config, local_durations, node=node, bind_inputs=False)
        else:
            prover = EarlyProver(runtime, local_config, local_durations, node)

        def forward(packet):
            m = packet.link
            if policy == 'E' and m != 'Q':
                return
            if packet.dst == node:
                prover.receive(packet)
            else:
                runtime.send(packet.dst, 'F'+m, packet.round_id, packet.payload)

        for m in INPUTS:
            runtime.bind(m, forward)
            if 'F'+m in links:
                runtime.bind('F'+m, lambda packet, m=m: prover.receive(replace(packet, link=m)))

    def execute(runtime):
        result = _run(config, role_config, runtime, plans, durations, None, factory)
        result['attack'] = dict(model='closed-WE-v1', policy=policy, hub=hub,
                                deployment=asdict(deployment), positions_m=deployment.positions(config))
        result['links'] = {k: asdict(v) for k, v in links.items()}
        # Interceptor arrivals are NOT counterfactual arrivals at honest P.
        result['statistics'].update(unsync_rate=None, sync_coverage=0.)
        result['sync_observation'] = 'use the paired honest run at P'
        for row in result['rounds']:
            row.update(arrival_unsync=None, residual_spread_ns=None)
        result['security'] = dict(status='strategy_observation_only', soundness_bound=None)
        return result

    with runtime_session(links, config.seed, backend) as runtime:
        return execute(runtime)
