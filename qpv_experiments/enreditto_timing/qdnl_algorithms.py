"""Timing-aware VVS and MPLI on an explicitly schematic QDNL map.

The coordinates digitize INFOCOM Fig. 8, with an approximate 500 m per
figure pixel. They are not surveyed site or fibre-route coordinates. The
algorithms also accept any caller-supplied metric map.
"""
from dataclasses import replace
import math

from .geometry import Threat, margin_ns
from .timing_model import C, EPS, TimingNoise, VERIFIERS, schedule, validate_replay
from .simulation import run


# (x, y) in figure pixels, origin at the upper-left of the Fig. 8 map.
# Aalsmeer is moved within the two-pixel digitization uncertainty so that the
# geometric baseline agrees with the four green locations reported in Fig. 8.
QDNL_FIGURE_PIXELS = {
    "Schiphol-rijk": (87, 21), "Amsterdam": (119, 11),
    "Aalsmeer": (132, 48), "Den Haag": (45, 148),
    "Delft": (86, 100), "Utrecht": (174, 91),
    "High-tech Campus": (154, 161), "Eindhoven": (174, 161),
    "Automotive": (205, 161), "Waalre": (190, 197),
}
QDNL_VERIFIERS = ("Amsterdam", "Den Haag", "Waalre")
QDNL_PROVER = "Eindhoven"


def schematic_qdnl_positions(metres_per_pixel=500.):
    if not math.isfinite(metres_per_pixel) or metres_per_pixel <= 0:
        raise ValueError("metres_per_pixel must be positive and finite")
    return {name: (x*metres_per_pixel, -y*metres_per_pixel)
            for name, (x, y) in QDNL_FIGURE_PIXELS.items()}


def inside_verifier_triangle(point, verifiers, tolerance=1e-12):
    """Corrected geometric INFOCOM VVS predicate: strict convex-hull interior.

    The printed Algorithm 1 condition d(x,Vi)+d(x,Vj)<d(Vi,Vj) contradicts
    the triangle inequality. It cannot select any Euclidean point.
    """
    a, b, c = verifiers
    def cross(u, v, w):
        return (v[0]-u[0])*(w[1]-u[1])-(v[1]-u[1])*(w[0]-u[0])
    area = cross(a, b, c)
    if abs(area) <= tolerance:
        raise ValueError("verifier triangle is degenerate")
    weights = (cross(a, b, point)/area,
               cross(b, c, point)/area,
               cross(c, a, point)/area)
    return all(weight > tolerance for weight in weights)


def geometric_vvs(positions, verifier_names):
    """Conference geometric baseline, ordered by distance to centroid."""
    if len(verifier_names) != 3 or len(set(verifier_names)) != 3:
        raise ValueError("three distinct verifiers required")
    vertices = [positions[name] for name in verifier_names]
    centroid = tuple(sum(vertex[i] for vertex in vertices)/3 for i in (0, 1))
    candidates = [name for name, point in positions.items()
                  if name not in verifier_names and inside_verifier_triangle(point, vertices)]
    return sorted(candidates, key=lambda name: (math.dist(positions[name], centroid), name))


def candidate_config(base_config, positions, verifier_names, prover_name):
    if prover_name in verifier_names or prover_name not in positions:
        raise ValueError("prover must be a non-verifier map node")
    mapped = {role: positions[name] for role, name in zip(VERIFIERS, verifier_names)}
    mapped["P"] = positions[prover_name]
    return replace(base_config, positions_m=mapped)


def time_constrained_vvs(positions, verifier_names, base_config, seeds,
                         min_joint_rate=.95, backend="reference"):
    """Empirical operational VVS: inside triangle, aligned and timely-correct.

    The rate is an observed fraction over independent simulation blocks, not
    a history-uniform honest lower bound or a security certificate.
    """
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("supply distinct evaluation seeds")
    if not 0 <= min_joint_rate <= 1:
        raise ValueError("min_joint_rate must be in [0,1]")
    baseline = geometric_vvs(positions, verifier_names)
    rows = []
    for name in baseline:
        candidate = candidate_config(base_config, positions, verifier_names, name)
        joint = correct = aligned = total = 0
        block_rates = []
        for seed in seeds:
            result = run(replace(candidate, seed=seed), backend)
            block_joint = 0
            for row in result["rounds"]:
                is_aligned = (row["residual_spread_ns"] is not None and
                              row["residual_spread_ns"] <= candidate.sync_window_ns+EPS)
                aligned += is_aligned
                correct += row["outcome"] == "c"
                block_joint += is_aligned and row["outcome"] == "c"
                total += 1
            joint += block_joint
            block_rates.append(block_joint/candidate.rounds)
        rows.append(dict(node=name, rounds=total, aligned=aligned, timely_correct=correct,
                         aligned_and_timely_correct=joint, joint_rate=joint/total,
                         block_joint_rates=block_rates,
                         selected=joint/total >= min_joint_rate))
    return dict(model="empirical_time_constrained_vvs", geometric_baseline=baseline,
                selected=[row["node"] for row in rows if row["selected"]],
                min_joint_rate=min_joint_rate, sync_window_ns=base_config.sync_window_ns,
                deadline_slack_ns=base_config.deadline_slack_ns,
                seeds=list(seeds), candidates=rows,
                security_certified=False)


def time_constrained_mpli(positions, verifier_names, prover_name, base_config,
                          plans, processing_ns=0., attack_speed_m_s=C):
    """Per-node complete-input fusion feasibility over actual timed plans.

    A positive frequency is causal opportunity for this attack structure,
    not a forging probability or a claim about other strategies.
    """
    if not math.isfinite(processing_ns) or processing_ns < 0:
        raise ValueError("processing_ns must be nonnegative")
    config = candidate_config(base_config, positions, verifier_names, prover_name)
    if len(plans) != config.rounds:
        raise ValueError("one physical event plan is required per round")
    validate_replay(config, plans)
    threat = Threat(speed_m_s=attack_speed_m_s, processing_ns=processing_ns)
    rows = []
    for name, point in positions.items():
        if name in verifier_names or name == prover_name:
            continue
        if math.dist(point, positions[prover_name]) <= threat.protected_radius_m:
            continue
        margins = [margin_ns(point, plan, config, threat) for plan in plans]
        count = sum(margin >= -EPS for margin in margins)
        rows.append(dict(node=name, feasible_rounds=count,
                         feasibility_frequency=count/len(plans),
                         min_margin_ns=min(margins), max_margin_ns=max(margins)))
    rows.sort(key=lambda row: (-row["feasibility_frequency"], row["node"]))
    return dict(model="time_constrained_single_fusion_mpli", prover=prover_name,
                processing_ns=processing_ns, attack_speed_m_s=attack_speed_m_s,
                possible_nodes=[row["node"] for row in rows if row["feasible_rounds"]],
                nodes=rows, security_certified=False)


def nominal_mpli(positions, verifier_names, prover_name, base_config,
                 processing_ns=0., attack_speed_m_s=C):
    """Static MPLI reference with ideal clocks and nominal release/deadlines."""
    ideal = replace(base_config, rounds=1, clocks={}, clock_estimates={},
                    noise=TimingNoise())
    config = candidate_config(ideal, positions, verifier_names, prover_name)
    result = time_constrained_mpli(positions, verifier_names, prover_name,
                                   config, schedule(config), processing_ns,
                                   attack_speed_m_s)
    result["model"] = "nominal_static_mpli_reference"
    return result
