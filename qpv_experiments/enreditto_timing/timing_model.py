"""Physical ns, local affine clocks, and reproducible exogenous timing errors."""
from dataclasses import asdict, dataclass, field
import math
import random
from typing import Optional

from qpv.timing import Link, nonnegative

C = 299792458.0
INPUTS = ("Q", "X0", "X1", "X2")
VERIFIERS = ("V0", "V1", "V2")
SOURCE = dict(Q="V0", X0="V0", X1="V1", X2="V2")
EPS = 1e-7


def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


@dataclass(frozen=True)
class Clock:
    offset_ns: float = 0.0
    drift_ppm: float = 0.0

    def __post_init__(self):
        if not all(math.isfinite(x) for x in (self.offset_ns, self.drift_ppm)):
            raise ValueError("clock parameters must be finite")
        if self.rate <= 0:
            raise ValueError("clock must increase strictly")

    @property
    def rate(self):
        return 1 + self.drift_ppm * 1e-6

    def local(self, physical_ns):
        return self.rate * physical_ns + self.offset_ns

    def physical(self, local_ns):
        return (local_ns - self.offset_ns) / self.rate


@dataclass(frozen=True)
class TimingNoise:
    mode: str = "ideal"
    sigma_ns: float = 0.0
    rho: float = 0.9
    common_delay_ns: float = 0.0
    input_delays_ns: dict = field(default_factory=dict)
    timestamp_sigma_ns: float = 0.0
    pre_jitter_ns: float = 0.0
    post_jitter_ns: float = 0.0
    fault_probability: float = 0.1
    fault_amplitude_ns: float = 20.0
    discrete_half_range_ns: float = 0.0
    discrete_values_ns: tuple = ()
    discrete_weights: tuple = ()

    def __post_init__(self):
        if self.mode not in ("ideal", "iid", "ar1", "fault", "iid_discrete"):
            raise ValueError("unknown timing noise mode")
        for name in ("sigma_ns", "timestamp_sigma_ns", "pre_jitter_ns",
                     "post_jitter_ns", "fault_amplitude_ns", "discrete_half_range_ns"):
            nonnegative(name, getattr(self, name))
        if not math.isfinite(self.rho) or not -1 < self.rho < 1:
            raise ValueError("AR(1) rho must be between -1 and 1")
        if not 0 <= self.fault_probability <= 1:
            raise ValueError("fault probability must be in [0, 1]")
        if set(self.input_delays_ns) - set(INPUTS):
            raise ValueError("unknown input delay")
        if not all(math.isfinite(x) for x in
                   [self.common_delay_ns] + list(self.input_delays_ns.values())):
            raise ValueError("trigger shifts must be finite (signed values allowed)")
        if self.discrete_values_ns or self.discrete_weights:
            if self.mode != "iid_discrete" or not self.discrete_values_ns or len(self.discrete_values_ns) != len(self.discrete_weights):
                raise ValueError("custom discrete values and weights require iid_discrete mode and matching nonempty lists")
            if not all(math.isfinite(x) for x in self.discrete_values_ns):
                raise ValueError("discrete offsets must be finite")
            if not all(type(w) is int and w > 0 for w in self.discrete_weights):
                raise ValueError("discrete weights must be positive integers")


def truth_table():
    # A fixed public balanced demonstration f, not a cryptographic certificate.
    values = [0] * 32 + [1] * 32
    random.Random(1729).shuffle(values)
    return tuple(values)


def measurement_basis(table, input_bits, shares):
    x, y, z = shares
    index = (x << (2*input_bits)) | (y << input_bits) | z
    return ("Z", "X")[table[index]]


XOR_TABLE = (0, 1, 1, 0, 1, 0, 0, 1)


def xor_config(**kwargs):
    """Versioned research protocol; retain legacy TimingConfig defaults for replay."""
    return TimingConfig(input_bits=1, function_table=XOR_TABLE, **kwargs)


@dataclass(frozen=True)
class TimingConfig:
    rounds: int = 200
    seed: int = 7
    positions_m: dict = field(default_factory=lambda: {
        "V0": (-1000., 0.), "V1": (1000., 0.), "V2": (0., 1500.), "P": (0., 500.)})
    clocks: dict = field(default_factory=dict)
    clock_estimates: dict = field(default_factory=dict)
    noise: TimingNoise = field(default_factory=TimingNoise)
    link_overrides: dict = field(default_factory=dict)
    honest_speed_m_s: float = 200000000.
    first_arrival_ns: float = 20000.
    interval_ns: float = 1000.
    pre_ns: float = 20.
    post_ns: float = 10.
    processing_budget_ns: float = 30.
    deadline_slack_ns: float = 0.
    sync_window_ns: float = 10.
    input_offsets_ns: dict = field(default_factory=dict)
    memory_ns: Optional[float] = None
    input_bits: int = 2
    function_table: tuple = field(default_factory=truth_table)

    def __post_init__(self):
        if type(self.rounds) is not int or self.rounds <= 0:
            raise ValueError("rounds must be a positive integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        if set(self.positions_m) != set(VERIFIERS) | {"P"}:
            raise ValueError("positions must specify V0, V1, V2 and P")
        if any(len(p) != 2 or not all(math.isfinite(x) for x in p)
               for p in self.positions_m.values()):
            raise ValueError("positions must be finite 2D coordinates")
        if not 0 < self.honest_speed_m_s <= C:
            raise ValueError("invalid propagation speed")
        if set(self.clocks) - set(VERIFIERS) or set(self.clock_estimates) - set(VERIFIERS):
            raise ValueError("clock keys must name verifiers")
        if any(not isinstance(c, Clock) for c in
               list(self.clocks.values()) + list(self.clock_estimates.values())):
            raise ValueError("use Clock objects or TimingConfig.from_dict")
        for name in ("first_arrival_ns", "interval_ns", "pre_ns", "post_ns",
                     "processing_budget_ns", "deadline_slack_ns", "sync_window_ns"):
            nonnegative(name, getattr(self, name))
        if self.interval_ns == 0:
            raise ValueError("interval must be positive")
        if self.memory_ns is not None:
            nonnegative("memory_ns", self.memory_ns)
        if self.pre_ns < self.noise.pre_jitter_ns or self.post_ns < self.noise.post_jitter_ns:
            raise ValueError("bounded device jitter cannot make duration negative")
        if set(self.input_offsets_ns) - set(INPUTS) or not all(
                math.isfinite(v) for v in self.input_offsets_ns.values()):
            raise ValueError("invalid prescribed input offsets")
        if type(self.input_bits) is not int or not 1 <= self.input_bits <= 6:
            raise ValueError("input_bits must be an integer between 1 and 6")
        if len(self.function_table) != 2**(3*self.input_bits) or any(
                type(b) is not int or b not in (0, 1) for b in self.function_table):
            raise ValueError("f requires an explicit binary truth table of length 2^(3n)")
        # Build now to reject impossible physical links before starting NetSquid.
        self.links()

    def clock(self, node):
        return self.clocks.get(node, Clock())

    def estimate(self, node):
        return self.clock_estimates.get(node, Clock())

    def basis(self, shares):
        return measurement_basis(self.function_table, self.input_bits, shares)

    def target(self, r):
        return self.first_arrival_ns + r*self.interval_ns

    def links(self, position=None, speed=None):
        pos = self.positions_m
        destination = pos["P"] if position is None else position
        velocity = self.honest_speed_m_s if speed is None else speed
        result = {}
        routes = [(m, SOURCE[m], "P", "quantum" if m == "Q" else "classical") for m in INPUTS]
        routes += [("R" + v[-1], "P", v, "classical") for v in VERIFIERS]
        if set(self.link_overrides) - {route[0] for route in routes}:
            raise ValueError("unknown link override")
        for name, src, dst, kind in routes:
            other = dst if src == "P" else src
            length = distance(pos[other], destination)
            values = dict(length_m=length, speed_m_s=velocity)
            # Attack paths are independent of honest calibration and hardware.
            if position is None:
                values.update(self.link_overrides.get(name, {}))
            link = Link(src, dst, kind, **values)
            if link.length_m + 1e-9 < length:
                raise ValueError("path cannot be shorter than geometric separation")
            result[name] = link
        return result

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        if "positions_m" in data:
            data["positions_m"] = {k: tuple(v) for k, v in data["positions_m"].items()}
        for key in ("clocks", "clock_estimates"):
            data[key] = {k: Clock(**v) for k, v in data.get(key, {}).items()}
        noise = dict(data.get("noise", {}))
        for key in ("discrete_values_ns", "discrete_weights"):
            if key in noise:
                noise[key] = tuple(noise[key])
        data["noise"] = TimingNoise(**noise)
        if "function_table" in data:
            data["function_table"] = tuple(data["function_table"])
        return cls(**data)


def schedule(config):
    """Observer realization; protocols receive only their own trigger/deadline data.

    Scheduling in physical time is the simulator's inverse-clock implementation,
    not knowledge given to a controller. Estimates define local setpoints.
    """
    rng = random.Random(config.seed ^ 0x54696D65)
    stamp_rng = random.Random(config.seed ^ 0x5374616D)
    device_rng = random.Random(config.seed ^ 0x44657669)
    noise, links = config.noise, config.links()
    state = {m: rng.gauss(0, noise.sigma_ns) for m in INPUTS}
    result = []
    for r in range(config.rounds):
        fault = rng.random() < noise.fault_probability
        emissions = {}
        for m in INPUTS:
            if noise.mode == "iid":
                jitter = rng.gauss(0, noise.sigma_ns)
            elif noise.mode == "iid_discrete":
                if noise.discrete_values_ns:
                    jitter = rng.choices(noise.discrete_values_ns, weights=noise.discrete_weights)[0]
                else:
                    jitter = rng.choice((-1, 0, 1))*noise.discrete_half_range_ns
            elif noise.mode == "ar1":
                if r:
                    state[m] = noise.rho*state[m] + math.sqrt(1-noise.rho**2)*rng.gauss(0, noise.sigma_ns)
                jitter = state[m]
            elif noise.mode == "fault":
                jitter = noise.fault_amplitude_ns if fault and m == "X2" else 0.
            else:
                jitter = 0.
            node = SOURCE[m]
            intended = config.target(r) + config.input_offsets_ns.get(m, 0) - links[m].calibration_ns
            local_trigger = config.estimate(node).local(intended)
            physical = config.clock(node).physical(local_trigger)
            emissions[m] = physical + jitter + noise.common_delay_ns + noise.input_delays_ns.get(m, 0)
            nonnegative("realized emission (increase first_arrival_ns if needed)", emissions[m])
        local_deadlines, deadlines, stamps = {}, {}, {}
        for v in VERIFIERS:
            nominal = config.target(r) + config.processing_budget_ns + links["R"+v[-1]].calibration_ns
            local_deadlines[v] = config.estimate(v).local(nominal + config.deadline_slack_ns)
            stamps[v] = stamp_rng.gauss(0, noise.timestamp_sigma_ns)
            deadlines[v] = config.clock(v).physical(local_deadlines[v] - stamps[v])
            nonnegative("physical deadline", deadlines[v])
        result.append(dict(sends_ns=emissions, deadlines_ns=deadlines,
                           local_deadlines_ns=local_deadlines, timestamp_errors_ns=stamps,
                           pre_ns=config.pre_ns + device_rng.uniform(-noise.pre_jitter_ns, noise.pre_jitter_ns),
                           post_ns=config.post_ns + device_rng.uniform(-noise.post_jitter_ns, noise.post_jitter_ns)))
    return result


def validate_replay(config, plans):
    """Reject nonphysical or internally inconsistent imported event plans."""
    if len(plans) != config.rounds:
        raise ValueError("replay length must equal rounds")
    for plan in plans:
        for key, names in (("sends_ns", INPUTS), ("deadlines_ns", VERIFIERS),
                           ("local_deadlines_ns", VERIFIERS), ("timestamp_errors_ns", VERIFIERS)):
            if set(plan[key]) != set(names) or not all(math.isfinite(v) for v in plan[key].values()):
                raise ValueError("invalid replay field: " + key)
        for value in list(plan["sends_ns"].values()) + list(plan["deadlines_ns"].values()) + [plan["pre_ns"], plan["post_ns"]]:
            nonnegative("replay physical time/duration", value)
        for node in VERIFIERS:
            expected = config.clock(node).physical(plan["local_deadlines_ns"][node] - plan["timestamp_errors_ns"][node])
            if not math.isclose(expected, plan["deadlines_ns"][node], rel_tol=0, abs_tol=EPS):
                raise ValueError("replay physical and local deadlines disagree")
