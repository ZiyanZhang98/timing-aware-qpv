"""Local f-BB84 roles on the existing reference/NetSquid causal transport."""
from collections import Counter
from dataclasses import replace
import random

from qpv import runtime_session
from .timing_model import EPS, INPUTS, SOURCE, VERIFIERS, TimingConfig, measurement_basis, schedule, validate_replay


class Prover:
    def __init__(self, runtime, config, durations, node="P", bind_inputs=True):
        self.runtime = runtime
        self.node = node
        self.memory_ns = config.memory_ns
        self.function_table, self.input_bits = config.function_table, config.input_bits
        # Give this role local device durations, never releases/deadlines in plans.
        self.durations = [{k: d[k] for k in ("pre_ns", "post_ns")} for d in durations]
        self.pending = {}
        if bind_inputs:
            for m in INPUTS:
                runtime.bind(m, self.receive)

    def receive(self, packet):
        r = packet.round_id
        state = self.pending.setdefault(r, dict(inputs={}, ready=False, done=False))
        state["inputs"][packet.link] = packet.payload
        if packet.link == "Q" and self.memory_ns is not None:
            self.runtime.schedule_at(self.node, self.runtime.now_ns + self.memory_ns + EPS,
                                     lambda: self.expire(r))
        if packet.link != "Q" and all(m in state["inputs"] for m in INPUTS[1:]):
            self.runtime.record("classical_processing_start", self.node, r)
            self.runtime.schedule_at(self.node, self.runtime.now_ns + self.durations[r]["pre_ns"],
                                     lambda: self.ready(r))
        self.try_measure(r)

    def ready(self, r):
        self.pending[r]["ready"] = True
        self.runtime.record("classical_ready", self.node, r)
        self.try_measure(r)

    def expire(self, r):
        state = self.pending[r]
        if not state["done"]:
            self.runtime.discard(self.node, state["inputs"].pop("Q"))
            state["done"] = True
            self.runtime.record("memory_expired", self.node, r)

    def try_measure(self, r):
        state = self.pending[r]
        if state["done"] or not state["ready"] or "Q" not in state["inputs"]:
            return
        state["done"] = True
        shares = [state["inputs"][m] for m in INPUTS[1:]]
        basis = measurement_basis(self.function_table, self.input_bits, shares)
        outcome = self.runtime.measure(self.node, state["inputs"].pop("Q"), basis)
        self.runtime.record("measurement", self.node, r, outcome=outcome)
        self.runtime.schedule_at(self.node, self.runtime.now_ns + self.durations[r]["post_ns"],
                                 lambda: self.respond(r, outcome))

    def respond(self, r, outcome):
        self.runtime.record("response_ready", self.node, r)
        for v in VERIFIERS:
            self.runtime.send(self.node, "R" + v[-1], r, outcome)


class Verifier:
    def __init__(self, name, runtime, config, challenges, plans):
        self.name, self.runtime, self.config = name, runtime, config
        self.challenges, self.plans, self.responses = challenges, plans, {}
        runtime.bind("R" + name[-1], self.receive)

    def start(self):
        for r, plan in enumerate(self.plans):
            for m in INPUTS:
                if SOURCE[m] == self.name:
                    self.runtime.schedule_at(self.name, plan["sends_ns"][m],
                                             lambda r=r, m=m: self.emit(r, m))
            # Log physical cutoff; this event does not inspect another node or halt simulation.
            self.runtime.schedule_at(self.name, plan["deadlines_ns"][self.name],
                                     lambda r=r: self.runtime.record("deadline", self.name, r))

    def emit(self, r, m):
        bit, shares = self.challenges[r]
        if m == "Q":
            payload = self.runtime.prepare(self.name, bit, self.config.basis(shares))
        else:
            payload = shares[int(m[-1])]
        self.runtime.send(self.name, m, r, payload)

    def receive(self, packet):
        r, plan = packet.round_id, self.plans[packet.round_id]
        local_arrival = (self.config.clock(self.name).local(self.runtime.now_ns)
                         + plan["timestamp_errors_ns"][self.name])
        row = dict(outcome=packet.payload, arrival_ns=self.runtime.now_ns,
                   local_arrival_ns=local_arrival,
                   on_time=local_arrival <= plan["local_deadlines_ns"][self.name] + EPS*self.config.clock(self.name).rate,
                   correct=packet.payload == self.challenges[r][0])
        self.responses[r] = row
        self.runtime.record("response_checked", self.name, r, **row)


def run(config=None, backend="netsquid", replay=None, attack_position=None,
        attack_speed_m_s=299792458., attack_processing_ns=0.):
    """Replay uses trusted schedules only, never grants observer data to P.

    Supplying attack_position executes a single fusion node, with the same
    actual release events and verifier deadlines as an honest run.
    """
    config = config or TimingConfig()
    plans = schedule(config) if replay is None else replay
    validate_replay(config, plans)
    if attack_position is not None:
        from qpv.timing import nonnegative
        nonnegative("attack processing", attack_processing_ns)
        links = config.links(attack_position, attack_speed_m_s)
        role_config = replace(config, pre_ns=0, post_ns=0, memory_ns=None,
                              noise=replace(config.noise, pre_jitter_ns=0, post_jitter_ns=0))
        # τ_A is measured AFTER all inputs, including Q, have arrived.
        durations = [dict(pre_ns=0., post_ns=attack_processing_ns) for _ in plans]
    else:
        links, role_config, durations = config.links(), config, plans
    with runtime_session(links, config.seed, backend) as runtime:
        return _run(config, role_config, runtime, plans, durations, attack_position)


def _run(config, role_config, runtime, plans, durations, attack_position, prover_factory=None):
    rng = random.Random(config.seed)
    challenges = [(rng.randrange(2), tuple(rng.randrange(2**config.input_bits) for _ in VERIFIERS))
                  for _ in plans]
    if prover_factory is None:
        Prover(runtime, role_config, durations)
    else:
        prover_factory(runtime, role_config, durations)
    verifiers = [Verifier(v, runtime, config, challenges, plans) for v in VERIFIERS]
    for verifier in verifiers:
        verifier.start()
    runtime.run()
    events = [[] for _ in plans]
    for event in runtime.trace:
        events[event["round_id"]].append(event)
    rows = []
    for r, plan in enumerate(plans):
        arrivals = {e["link"]: e["time_ns"] for e in events[r] if e["event"] == "arrival"}
        sends = {e["link"]: e["time_ns"] for e in events[r] if e["event"] == "send"}
        residuals = [arrivals[m] - config.input_offsets_ns.get(m, 0) for m in INPUTS if m in arrivals]
        spread = max(residuals)-min(residuals) if len(residuals) == 4 else None
        responses = {v.name: v.responses.get(r) for v in verifiers}
        received = [x for x in responses.values() if x is not None]
        missing = len(received) != 3
        late = any(not x["on_time"] for x in received)
        inconsistent = len({x["outcome"] for x in received}) > 1
        wrong = any(not x["correct"] for x in received)
        label = "a" if missing or late or inconsistent else ("w" if wrong else "c")
        moments = {e["event"] + "_ns": e["time_ns"] for e in events[r]
                   if e["event"] in ("classical_processing_start", "classical_ready", "measurement", "response_ready", "memory_expired")}
        # Additional global deadline slack required, inferred from local comparisons.
        required = None if missing else max(0., max(
            (responses[v]["local_arrival_ns"] - plan["local_deadlines_ns"][v]) / config.estimate(v).rate
            for v in VERIFIERS))
        rows.append(dict(round_id=r, sends_ns=sends, arrivals_ns=arrivals,
                         deadlines_ns=plan["deadlines_ns"], responses=responses,
                         residual_spread_ns=spread, arrival_unsync=None if spread is None else spread > config.sync_window_ns+EPS,
                         missing=missing, late=late, wrong=wrong, inconsistent=inconsistent,
                         outcome=label, accepted=label == "c", required_extra_slack_ns=required, **moments))
    counts = Counter(row["outcome"] for row in rows)
    evaluated = sum(row["arrival_unsync"] is not None for row in rows)
    statistics = dict(rounds=len(rows), acceptance_rate=counts["c"]/len(rows),
                      outcomes={k: counts[k] for k in ("c", "w", "l", "a")},
                      sync_coverage=evaluated/len(rows),
                      unsync_rate=sum(row["arrival_unsync"] is True for row in rows)/evaluated if evaluated else None)
    statistics.update({k: sum(row[k] for row in rows)/len(rows) for k in ("missing", "late", "wrong", "inconsistent")})
    return dict(protocol="three-verifier prepare-and-measure f-BB84", backend=runtime.backend_name,
                config=config.to_dict(), attack_position_m=attack_position,
                plans=plans, rounds=rows, statistics=statistics, trace=runtime.trace,
                final_sim_time_ns=runtime.now_ns,
                security=dict(status="not_certified", soundness_bound=None,
                              reason="No three-verifier conditional cut/resource certificate is supplied."))
