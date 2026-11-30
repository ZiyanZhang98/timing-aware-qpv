"""Performance experiments for TC-VVS and TC-MPLI under the full theta model.

The benchmark covers every component of Eq. (1) in extended_QPV.pdf with a
versioned synthetic, bounded process.  It separates calibration and test
blocks.  Experiment 2 evaluates finite-sample node selection.  Experiment 3
uses a direct event-timeline oracle which never calls geometry.margin_ns.

The distributions below are stress-test assumptions, not QDNL measurements.
"""
import argparse
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree
from scipy.stats import t as student_t

from .timing_model import C, INPUTS, SOURCE
from .qdnl_algorithms import (QDNL_PROVER, QDNL_VERIFIERS,
                              geometric_vvs, schematic_qdnl_positions)


@dataclass(frozen=True)
class BenchmarkParameters:
    first_target_ns: float = 1_000_000.
    interval_ns: float = 600_000.
    honest_speed_m_s: float = 200_000_000.
    attack_speed_m_s: float = C
    processing_budget_ns: float = 200.
    honest_pre_ns: float = 0.
    honest_post_ns: float = 200.
    attack_nominal_processing_ns: float = 200.
    alignment_window_ns: float = 180.
    release_independent_bound_ns: float = 55.
    release_common_bound_ns: float = 25.
    clock_offset_bound_ns: float = 35.
    clock_drift_bound_ppm: float = 1.5
    forward_fixed_error_bound_ns: float = 35.
    forward_dynamic_bound_ns: float = 35.
    device_pre_bound_ns: float = 20.
    device_post_bound_ns: float = 35.
    return_fixed_error_bound_ns: float = 35.
    return_dynamic_bound_ns: float = 35.
    timestamp_bound_ns: float = 25.
    ar1_rho: float = .85
    attack_path_stretch_bound: float = .001
    attack_queue_bound_ns: float = 40.
    protected_radius_m: float = 10.


THETA_COMPONENTS = ("epsilon_rel", "beta", "nu", "d_fwd", "tau_dev",
                    "d_ret", "eta_obs")
INPUT_SOURCE_INDEX = np.array((0, 0, 1, 2), dtype=int)


def _ar1(rng, rounds, channels, bound, rho):
    if bound == 0:
        return np.zeros((rounds, channels))
    result = np.empty((rounds, channels))
    result[0] = rng.uniform(-bound, bound, channels)
    innovation = bound*math.sqrt(1-rho*rho)
    for r in range(1, rounds):
        result[r] = np.clip(rho*result[r-1]
                            + rng.uniform(-innovation, innovation, channels),
                            -bound, bound)
    return result


def _links(positions, prover, params):
    verifiers = np.array([positions[name] for name in QDNL_VERIFIERS], float)
    p = np.array(positions[prover], float)
    forward = np.linalg.norm(verifiers[INPUT_SOURCE_INDEX]-p, axis=1)
    returned = np.linalg.norm(verifiers-p, axis=1)
    return verifiers, p, forward/params.honest_speed_m_s*1e9, returned/params.honest_speed_m_s*1e9


def _profile(prover, params):
    # Fixed hardware/route calibration residuals, independent of round seeds.
    index = sorted(schematic_qdnl_positions()).index(prover)+1
    rng = np.random.default_rng(910_000+index)
    return dict(
        forward_fixed=rng.uniform(-params.forward_fixed_error_bound_ns,
                                  params.forward_fixed_error_bound_ns, 4),
        return_fixed=rng.uniform(-params.return_fixed_error_bound_ns,
                                 params.return_fixed_error_bound_ns, 3))


def sample_honest_block(positions, prover, slack_ns, stress, rounds, seed,
                        params=BenchmarkParameters(), return_state=False):
    """Sample one independent block and execute the honest event timeline."""
    rng = np.random.default_rng(seed)
    _, _, nominal_fwd, nominal_ret = _links(positions, prover, params)
    profile = _profile(prover, params)
    targets = params.first_target_ns + np.arange(rounds)*params.interval_ns

    beta = rng.uniform(-params.clock_offset_bound_ns*stress,
                       params.clock_offset_bound_ns*stress, 3)
    nu = rng.uniform(-params.clock_drift_bound_ppm*stress,
                     params.clock_drift_bound_ppm*stress, 3)
    rate = 1+nu*1e-6
    common = _ar1(rng, rounds, 1, params.release_common_bound_ns*stress,
                  params.ar1_rho)
    independent = _ar1(rng, rounds, 4,
                       params.release_independent_bound_ns*stress,
                       params.ar1_rho)
    epsilon = common+independent
    intended = targets[:, None]-nominal_fwd[None, :]
    sends = ((intended-beta[INPUT_SOURCE_INDEX][None, :])
             / rate[INPUT_SOURCE_INDEX][None, :]+epsilon)

    forward_dynamic = _ar1(rng, rounds, 4,
                           params.forward_dynamic_bound_ns*stress,
                           params.ar1_rho)
    d_fwd = (nominal_fwd[None, :]
             + stress*profile["forward_fixed"][None, :]+forward_dynamic)
    arrivals = sends+d_fwd
    spread = arrivals.max(axis=1)-arrivals.min(axis=1)

    pre = np.maximum(0., params.honest_pre_ns+rng.uniform(
        -params.device_pre_bound_ns*stress,
        params.device_pre_bound_ns*stress, rounds))
    post = np.maximum(0., params.honest_post_ns+rng.uniform(
        -params.device_post_bound_ns*stress,
        params.device_post_bound_ns*stress, rounds))
    ready = np.maximum(arrivals[:, 0], arrivals[:, 1:].max(axis=1)+pre)+post

    return_dynamic = _ar1(rng, rounds, 3,
                          params.return_dynamic_bound_ns*stress,
                          params.ar1_rho)
    d_ret = (nominal_ret[None, :]
             + stress*profile["return_fixed"][None, :]+return_dynamic)
    response_arrival = ready[:, None]+d_ret
    eta = rng.uniform(-params.timestamp_bound_ns*stress,
                      params.timestamp_bound_ns*stress, (rounds, 3))
    slack = np.broadcast_to(np.asarray(slack_ns, dtype=float), (3,))
    local_deadline = (targets[:, None]+params.processing_budget_ns
                      + nominal_ret[None, :]+slack[None, :])
    observed_local_arrival = response_arrival*rate[None, :]+beta[None, :]+eta
    aligned = spread <= params.alignment_window_ns
    timely = np.all(observed_local_arrival <= local_deadline, axis=1)
    success = aligned & timely
    if not return_state:
        return success
    # Physical deadlines include receiver clock and timestamp effects.
    physical_deadlines = (local_deadline-beta[None, :]-eta)/rate[None, :]
    return dict(success=success, sends_ns=sends,
                deadlines_ns=physical_deadlines,
                theta=dict(epsilon_rel=epsilon, beta=np.broadcast_to(beta, (rounds, 3)),
                           nu=np.broadcast_to(nu, (rounds, 3)), d_fwd=d_fwd,
                           tau_dev=np.column_stack((pre, post)), d_ret=d_ret,
                           eta_obs=eta))


def block_rates(positions, prover, slack, stress, blocks, rounds, seed0, params):
    return np.array([sample_honest_block(positions, prover, slack, stress,
                                         rounds, seed0+b, params).mean()
                     for b in range(blocks)])


def _t_lcb(values, confidence=.95):
    if len(values) < 2:
        return 0.
    sem = np.std(values, ddof=1)/math.sqrt(len(values))
    return max(0., float(np.mean(values)-student_t.ppf(confidence, len(values)-1)*sem))


def experiment_2(params, output, quick=False):
    positions = schematic_qdnl_positions()
    candidates = geometric_vvs(positions, QDNL_VERIFIERS)
    slack_profiles = ((0., 0., 0.), (50., 50., 50.), (100., 100., 100.),
                      (150., 150., 150.), (200., 200., 200.), (250., 250., 250.),
                      (50., 100., 150.), (150., 50., 100.), (100., 150., 50.))
    stresses = (.5, 1., 1.5)
    budgets = (2, 4, 8, 16, 32, 64)
    rounds = 64 if quick else 128
    truth_blocks = 128 if quick else 512
    calibration_blocks = 128 if quick else 512
    trials = 40 if quick else 200
    rho, confidence = .95, .95
    cases, pools = [], []
    for si, stress in enumerate(stresses):
        for wi, slack in enumerate(slack_profiles):
            for pi, prover in enumerate(candidates):
                truth = block_rates(positions, prover, slack, stress,
                                    truth_blocks, rounds,
                                    10_000_000+si*1_000_000+wi*10_000+pi*1_000,
                                    params)
                pool = block_rates(positions, prover, slack, stress,
                                   calibration_blocks, rounds,
                                   20_000_000+si*1_000_000+wi*10_000+pi*1_000,
                                   params)
                p = float(truth.mean())
                standard_error = float(truth.std(ddof=1)/math.sqrt(len(truth)))
                critical = student_t.ppf(.995, len(truth)-1)
                lower, upper = p-critical*standard_error, p+critical*standard_error
                status = "eligible" if lower >= rho else ("ineligible" if upper < rho else "ambiguous")
                cases.append(dict(stress=stress,
                                  slack_vector_ns="/".join(str(int(x)) for x in slack),
                                  mean_slack_ns=float(np.mean(slack)), node=prover,
                                  true_probability=p,
                                  true_standard_error=standard_error,
                                  truth_ci_lower=lower, truth_ci_upper=upper,
                                  truth_status=status,
                                  eligible=None if status == "ambiguous" else int(status == "eligible")))
                pools.append(pool)
    evaluated = np.array([row["truth_status"] != "ambiguous" for row in cases])
    truth_label = np.array([row["truth_status"] == "eligible" for row in cases], bool)
    rows = []
    rng = np.random.default_rng(31_415_926)
    for budget in budgets:
        totals = {method: dict(fp=0, fn=0, tp=0, tn=0, jaccard=0.)
                  for method in ("geometric VVS", "mean TC-VVS", "LCB TC-VVS")}
        rmse = 0.
        for _ in range(trials):
            estimates, lower = [], []
            for pool in pools:
                sample = pool[rng.choice(len(pool), budget, replace=False)]
                estimates.append(float(sample.mean()))
                lower.append(_t_lcb(sample, confidence))
            estimates, lower = np.array(estimates), np.array(lower)
            rmse += float(np.mean((estimates-np.array([c["true_probability"] for c in cases]))**2))
            predictions = {"geometric VVS": np.ones(len(cases), bool),
                           "mean TC-VVS": estimates >= rho,
                           "LCB TC-VVS": lower >= rho}
            for method, predicted in predictions.items():
                predicted, actual = predicted[evaluated], truth_label[evaluated]
                value = totals[method]
                value["fp"] += int(np.sum(predicted & ~actual))
                value["fn"] += int(np.sum(~predicted & actual))
                value["tp"] += int(np.sum(predicted & actual))
                value["tn"] += int(np.sum(~predicted & ~actual))
                union = np.sum(predicted | actual)
                value["jaccard"] += (np.sum(predicted & actual)/union if union else 1.)
        negative = max(1, np.sum(evaluated & ~truth_label))
        positive = max(1, np.sum(evaluated & truth_label))
        for method, value in totals.items():
            rows.append(dict(method=method, calibration_blocks=budget,
                             rounds_per_block=rounds,
                             false_inclusion_rate=value["fp"]/(trials*negative),
                             false_exclusion_rate=value["fn"]/(trials*positive),
                             selection_jaccard=value["jaccard"]/trials,
                             probability_rmse=math.sqrt(rmse/trials) if method == "mean TC-VVS" else None,
                             trials=trials, cases=len(cases), evaluated_cases=int(evaluated.sum()),
                             ambiguous_cases=int((~evaluated).sum()), eligible_cases=int(positive)))
    return dict(cases=cases, metrics=rows, candidates=candidates,
                slack_profiles_ns=slack_profiles,
                stress_levels=stresses, threshold=rho, confidence=confidence,
                truth_blocks=truth_blocks, calibration_pool_blocks=calibration_blocks,
                rounds_per_block=rounds, trials=trials)


def _schedule_states(positions, prover, slack, stress, blocks, rounds, seed0, params):
    sends, deadlines = [], []
    for block in range(blocks):
        state = sample_honest_block(positions, prover, slack, stress, rounds,
                                    seed0+block, params, return_state=True)
        sends.append(state["sends_ns"])
        deadlines.append(state["deadlines_ns"])
    return np.concatenate(sends), np.concatenate(deadlines)


def _predicted_probability(sends, deadlines, input_dist, output_dist, tau_ns,
                           speed, chunk=512):
    """TC-MPLI equation implementation over calibration timing plans."""
    result = np.empty(input_dist.shape[1])
    for start in range(0, len(result), chunk):
        stop = min(len(result), start+chunk)
        arrival = sends[:, :, None]+input_dist[None, :, start:stop]/speed*1e9
        ready = arrival.max(axis=1)+tau_ns
        latest = (deadlines[:, :, None]
                  - output_dist[None, :, start:stop]/speed*1e9).min(axis=1)
        result[start:stop] = np.mean(ready <= latest, axis=0)
    return result


def _predicted_block_ucb(sends, deadlines, input_dist, output_dist, tau_ns,
                         speed, blocks, rounds, confidence=.95):
    values = np.stack([_predicted_probability(
        sends[b*rounds:(b+1)*rounds], deadlines[b*rounds:(b+1)*rounds],
        input_dist, output_dist, tau_ns, speed)
        for b in range(blocks)])
    if blocks < 2:
        return values.mean(axis=0)
    sem = values.std(axis=0, ddof=1)/math.sqrt(blocks)
    return np.clip(values.mean(axis=0)+student_t.ppf(confidence, blocks-1)*sem, 0, 1)


def _event_oracle_probability(sends, deadlines, input_dist, output_dist,
                              stress, seed, params, chunk=384):
    """Independent collect-process-reply event timeline; no margin call."""
    rng = np.random.default_rng(seed)
    states, points = len(sends), input_dist.shape[1]
    in_stretch = rng.uniform(0, params.attack_path_stretch_bound*stress, (states, 4))
    out_stretch = rng.uniform(0, params.attack_path_stretch_bound*stress, (states, 3))
    in_queue = rng.uniform(0, params.attack_queue_bound_ns*stress, (states, 4))
    out_queue = rng.uniform(0, params.attack_queue_bound_ns*stress, (states, 3))
    fraction = min(1., stress)
    tau = (params.attack_nominal_processing_ns
           - rng.uniform(0, params.attack_nominal_processing_ns*fraction, states))
    result = np.empty(points)
    for start in range(0, points, chunk):
        stop = min(points, start+chunk)
        arrivals = (sends[:, :, None]
                    + input_dist[None, :, start:stop]/params.attack_speed_m_s*1e9
                    * (1+in_stretch[:, :, None])+in_queue[:, :, None])
        response_ready = arrivals.max(axis=1)+tau[:, None]
        all_received = np.ones((states, stop-start), bool)
        for j in range(3):
            received = (response_ready
                        + output_dist[None, j, start:stop]/params.attack_speed_m_s*1e9
                        * (1+out_stretch[:, j, None])+out_queue[:, j, None])
            all_received &= received <= deadlines[:, j, None]
        result[start:stop] = all_received.mean(axis=0)
    return result


def _boundary(mask):
    return mask & ~binary_erosion(mask)


def _region_metrics(predicted, truth, xy, cell_area):
    intersection = predicted & truth
    union = predicted | truth
    false_safe = truth & ~predicted
    false_unsafe = predicted & ~truth
    bp, bt = _boundary(predicted), _boundary(truth)
    if np.any(bp) and np.any(bt):
        a, b = xy[bp.ravel()], xy[bt.ravel()]
        hausdorff = max(cKDTree(a).query(b)[0].max(), cKDTree(b).query(a)[0].max())
    else:
        hausdorff = float("nan")
    truth_area = max(cell_area, truth.sum()*cell_area)
    return dict(iou=intersection.sum()/max(1, union.sum()),
                false_safe_area_km2=false_safe.sum()*cell_area/1e6,
                false_unsafe_area_km2=false_unsafe.sum()*cell_area/1e6,
                false_safe_ratio=false_safe.sum()*cell_area/truth_area,
                false_unsafe_ratio=false_unsafe.sum()/max(1, predicted.sum()),
                hausdorff_km=hausdorff/1000,
                truth_area_km2=truth.sum()*cell_area/1e6,
                predicted_area_km2=predicted.sum()*cell_area/1e6)


def _radial_boundary(probability, origin, angles, threshold, protected_radius,
                     max_radius=180_000., iterations=22):
    direction = np.column_stack((np.cos(angles), np.sin(angles)))
    at_origin = probability(np.broadcast_to(origin, direction.shape)) >= threshold
    lo = np.where(at_origin, protected_radius, 0.)
    hi = np.full(len(angles), max_radius)
    at_hi = probability(origin+hi[:, None]*direction) >= threshold
    if np.any(at_hi):
        raise ValueError("radial danger boundary exceeds the benchmark domain")
    for _ in range(iterations):
        mid = (lo+hi)/2
        feasible = probability(origin+mid[:, None]*direction) >= threshold
        lo = np.where(feasible, mid, lo)
        hi = np.where(feasible, hi, mid)
    return lo


def _convex_radial_limit(origin, vertices, angles):
    """Distance from an interior origin to a convex polygon in each direction."""
    vertices = np.asarray(vertices, dtype=float)
    origin = np.asarray(origin, dtype=float)
    signed_twice_area = np.sum(
        vertices[:, 0]*np.roll(vertices[:, 1], -1)
        - np.roll(vertices[:, 0], -1)*vertices[:, 1])
    if signed_twice_area < 0:
        vertices = vertices[::-1]
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    limits = np.full(len(angles), np.inf)
    for start, stop in zip(vertices, np.roll(vertices, -1, axis=0)):
        edge = stop-start
        origin_side = edge[0]*(origin[1]-start[1])-edge[1]*(origin[0]-start[0])
        if origin_side < -1e-8:
            raise ValueError("radial origin must lie inside the verifier polygon")
        direction_side = edge[0]*directions[:, 1]-edge[1]*directions[:, 0]
        leaving = direction_side < -1e-15
        candidate = np.full(len(angles), np.inf)
        candidate[leaving] = origin_side/(-direction_side[leaving])
        limits = np.minimum(limits, candidate)
    if np.any(~np.isfinite(limits)):
        raise ValueError("failed to intersect every ray with the verifier polygon")
    return limits


def _radial_metrics(predicted, truth, angles, protected_radius):
    floor = protected_radius**2
    common = np.maximum(0., np.minimum(predicted, truth)**2-floor)
    pred = np.maximum(0., predicted**2-floor)
    true = np.maximum(0., truth**2-floor)
    union = np.maximum(pred, true)
    scale = .5*(2*math.pi/len(angles))/1e6
    common_area = common.sum()*scale
    pred_area, true_area, union_area = pred.sum()*scale, true.sum()*scale, union.sum()*scale
    false_safe, false_unsafe = true_area-common_area, pred_area-common_area
    dirs = np.column_stack((np.cos(angles), np.sin(angles)))
    pxy, txy = predicted[:, None]*dirs, truth[:, None]*dirs
    hausdorff = max(cKDTree(pxy).query(txy)[0].max(),
                    cKDTree(txy).query(pxy)[0].max())/1000
    return dict(iou=common_area/max(1e-12, union_area),
                false_safe_area_km2=false_safe,
                false_unsafe_area_km2=false_unsafe,
                false_safe_ratio=false_safe/max(1e-12, true_area),
                false_unsafe_ratio=false_unsafe/max(1e-12, pred_area),
                hausdorff_km=hausdorff,
                truth_area_km2=true_area, predicted_area_km2=pred_area)


def experiment_3(params, output, quick=False):
    positions = schematic_qdnl_positions()
    verifiers = np.array([positions[name] for name in QDNL_VERIFIERS], float)
    prover = QDNL_PROVER
    p = np.array(positions[prover], float)
    sources = verifiers[INPUT_SOURCE_INDEX]
    angles = np.linspace(0, 2*math.pi, 120 if quick else 360, endpoint=False)
    triangle_limit = _convex_radial_limit(p, verifiers, angles)

    def distances(points):
        return (np.stack([np.linalg.norm(points-source, axis=1) for source in sources]),
                np.stack([np.linalg.norm(points-v, axis=1) for v in verifiers]))
    stresses = (0., .5, 1., 1.5, 2.)
    slack, risk_threshold = (50., 100., 150.), .05
    calibration_blocks = 4 if quick else 16
    test_blocks = 8 if quick else 32
    rounds = 64
    metrics, maps = [], {}
    # The conference/nominal baseline contains no timing distribution.
    nominal_s, nominal_d = _schedule_states(positions, prover, slack, 0., 1, 1,
                                            30_000_000, params)
    def nominal_probability(points):
        input_dist, output_dist = distances(points)
        return _predicted_probability(nominal_s, nominal_d, input_dist,
                                      output_dist, params.attack_nominal_processing_ns,
                                      params.attack_speed_m_s)
    nominal_boundary = np.minimum(
        _radial_boundary(nominal_probability, p, angles, .5,
                         params.protected_radius_m),
        triangle_limit)
    for si, stress in enumerate(stresses):
        cal_s, cal_d = _schedule_states(positions, prover, slack, stress,
                                        calibration_blocks, rounds,
                                        40_000_000+si*100_000, params)
        test_s, test_d = _schedule_states(positions, prover, slack, stress,
                                          test_blocks, rounds,
                                          50_000_000+si*100_000, params)
        def current_probability(points):
            input_dist, output_dist = distances(points)
            return _predicted_probability(cal_s, cal_d, input_dist, output_dist,
                                          params.attack_nominal_processing_ns,
                                          params.attack_speed_m_s)
        def robust_probability(points):
            input_dist, output_dist = distances(points)
            return _predicted_block_ucb(cal_s, cal_d, input_dist, output_dist,
                                        0., params.attack_speed_m_s,
                                        calibration_blocks, rounds)
        def oracle_probability(points):
            input_dist, output_dist = distances(points)
            return _event_oracle_probability(test_s, test_d, input_dist,
                                             output_dist, stress,
                                             60_000_000+si*100_000, params)
        boundaries = {
            "conference MPLI": nominal_boundary,
            "TC-MPLI": np.minimum(
                _radial_boundary(current_probability, p, angles,
                                 risk_threshold, params.protected_radius_m),
                triangle_limit),
            "robust TC-MPLI": np.minimum(
                _radial_boundary(robust_probability, p, angles,
                                 risk_threshold, params.protected_radius_m),
                triangle_limit)}
        truth = np.minimum(
            _radial_boundary(oracle_probability, p, angles, risk_threshold,
                             params.protected_radius_m),
            triangle_limit)
        for method, boundary in boundaries.items():
            row = _radial_metrics(boundary, truth, angles, params.protected_radius_m)
            row.update(method=method, stress=stress,
                       risk_probability_threshold=risk_threshold)
            metrics.append(row)
        if stress == 1.:
            maps = dict(angles_rad=angles.tolist(), truth_radius_m=truth.tolist(),
                        predicted_radius_m={name: boundary.tolist()
                                            for name, boundary in boundaries.items()},
                        verifier_triangle_radius_m=triangle_limit.tolist(),
                        origin_m=p.tolist())
    return dict(metrics=metrics, map_at_stress_1=maps, stresses=stresses,
                slack_vector_ns=slack, risk_probability_threshold=risk_threshold,
                calibration_blocks=calibration_blocks, test_blocks=test_blocks,
                rounds_per_block=rounds, radial_angles=len(angles),
                radial_bisection_iterations=22, radial_max_m=180_000.,
                mpli_domain="inside the closed convex hull of the three verifiers")


def _write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)


def plot_results(exp2, exp3, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"geometric VVS":"#777777", "mean TC-VVS":"#2474a6",
              "LCB TC-VVS":"#25845b", "conference MPLI":"#777777",
              "TC-MPLI":"#2474a6", "robust TC-MPLI":"#b6554b"}
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5), dpi=200)
    display_names = {"geometric VVS": "geometric VVS",
                     "mean TC-VVS": "TC-VVS"}
    for method in display_names:
        rows = [r for r in exp2["metrics"] if r["method"] == method]
        b = [r["calibration_blocks"] for r in rows]
        axes[0].plot(b, [r["false_inclusion_rate"] for r in rows], "o-",
                     color=colors[method], label=display_names[method])
        axes[1].plot(b, [r["false_exclusion_rate"] for r in rows], "o-",
                     color=colors[method], label=display_names[method])
        axes[2].plot(b, [r["selection_jaccard"] for r in rows], "o-",
                     color=colors[method], label=display_names[method])
    labels = (("false inclusion rate", "unsafe node-selection error"),
              ("false exclusion rate", "lost feasible nodes"),
              ("VVS selection similarity", "agreement with reference VVS"))
    for ax, (ylabel, title) in zip(axes, labels):
        ax.set(xscale="log", xlabel="independent calibration blocks",
               ylabel=ylabel, title=title)
        ax.set_xticks(sorted({r["calibration_blocks"] for r in exp2["metrics"]}))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.grid(alpha=.18)
    # Keep the endpoint-valued curves away from the frame in panel (a), and
    # use the observed small-error range in panel (b).
    axes[0].set_ylim(-.15, 1.15)
    exclusion_max = max(r["false_exclusion_rate"] for r in exp2["metrics"])
    axes[1].set_ylim(-.01, max(.06, 1.25*exclusion_max))
    axes[2].set_ylim(-.05, 1.05)
    axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(output/"experiment2_tc_vvs_performance.png")
    fig.savefig(output/"experiment2_tc_vvs_performance.pdf"); plt.close(fig)

    # Standalone panels have no embedded titles.  Their titles and (a)--(c)
    # labels are supplied by LaTeX subcaptions in the manuscript.
    panel_files = ("vvs_false_inclusion", "vvs_false_exclusion",
                   "vvs_similarity")
    for i, ((ylabel, _), panel_file) in enumerate(zip(labels, panel_files)):
        panel_fig, ax = plt.subplots(figsize=(3.7, 3.0), dpi=200)
        for method in display_names:
            rows = [r for r in exp2["metrics"] if r["method"] == method]
            b = [r["calibration_blocks"] for r in rows]
            metric = ("false_inclusion_rate", "false_exclusion_rate",
                      "selection_jaccard")[i]
            ax.plot(b, [r[metric] for r in rows], "o-",
                    color=colors[method], label=display_names[method])
        ax.set(xscale="log", xlabel="independent calibration blocks",
               ylabel=ylabel)
        ax.set_xticks(sorted({r["calibration_blocks"]
                             for r in exp2["metrics"]}))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.grid(alpha=.18)
        if i == 0:
            ax.set_ylim(-.15, 1.15); ax.legend(fontsize=7)
        elif i == 1:
            ax.set_ylim(-.01, max(.06, 1.25*exclusion_max))
        else:
            ax.set_ylim(-.05, 1.05)
        panel_fig.tight_layout()
        panel_fig.savefig(output/f"{panel_file}.pdf", bbox_inches="tight")
        panel_fig.savefig(output/f"{panel_file}.png", bbox_inches="tight")
        plt.close(panel_fig)

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5), dpi=200)
    display_names = {"conference MPLI": "nominal MPLI", "TC-MPLI": "TC-MPLI"}
    for method, display_name in display_names.items():
        rows = [r for r in exp3["metrics"] if r["method"] == method]
        stress = [r["stress"] for r in rows]
        axes[0].plot(stress, [100*r["false_safe_ratio"] for r in rows], "o-",
                     color=colors[method], label=display_name)
        axes[1].plot(stress, [100*r["false_unsafe_ratio"] for r in rows], "o-",
                     color=colors[method], label=display_name)
        axes[2].plot(stress, [1000*r["hausdorff_km"] for r in rows], "o-",
                     color=colors[method], label=display_name)
    for ax, ylabel in zip(axes, ("false-safe area / true area (%)",
                                 "false-unsafe area / predicted area (%)",
                                 "boundary Hausdorff distance (m)")):
        ax.set(xlabel=r"full-$\theta$ stress factor", ylabel=ylabel)
        ax.grid(alpha=.18)
    axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(output/"experiment3_tc_mpli_robustness.png")
    fig.savefig(output/"experiment3_tc_mpli_robustness.pdf"); plt.close(fig)

    mpli_metrics = ("false_safe_ratio", "false_unsafe_ratio", "hausdorff_km")
    mpli_scales = (100., 100., 1000.)
    mpli_labels = ("false-safe area / true area (%)",
                   "false-unsafe area / predicted area (%)",
                   "boundary Hausdorff distance (m)")
    mpli_files = ("mpli_false_safe", "mpli_false_unsafe", "mpli_hausdorff")
    for i, (metric, scale, ylabel, panel_file) in enumerate(
            zip(mpli_metrics, mpli_scales, mpli_labels, mpli_files)):
        panel_fig, ax = plt.subplots(figsize=(3.7, 3.0), dpi=200)
        for method, display_name in display_names.items():
            rows = [r for r in exp3["metrics"] if r["method"] == method]
            stress = [r["stress"] for r in rows]
            ax.plot(stress, [scale*r[metric] for r in rows], "o-",
                    color=colors[method], label=display_name)
        ax.set(xlabel=r"full-$\theta$ stress factor", ylabel=ylabel)
        ax.grid(alpha=.18)
        if i == 0:
            ax.legend(fontsize=7)
        panel_fig.tight_layout()
        panel_fig.savefig(output/f"{panel_file}.pdf", bbox_inches="tight")
        panel_fig.savefig(output/f"{panel_file}.png", bbox_inches="tight")
        plt.close(panel_fig)

    data = exp3["map_at_stress_1"]
    angle = np.array(data["angles_rad"])
    truth = np.array(data["truth_radius_m"])/1000
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.8), dpi=200,
                             subplot_kw={"projection":"polar"})
    for ax, method in zip(axes, ("conference MPLI", "TC-MPLI")):
        predicted = np.array(data["predicted_radius_m"][method])/1000
        common = np.minimum(predicted, truth)
        ax.fill_between(angle, 0, common, color=(.45,.65,.80), alpha=.85)
        ax.fill_between(angle, predicted, truth, where=truth>predicted,
                        color=(.80,.25,.20), alpha=.9)
        ax.fill_between(angle, truth, predicted, where=predicted>truth,
                        color=(.95,.72,.25), alpha=.9)
        ax.plot(angle, truth, color="black", ls="--", lw=.8)
        ax.plot(angle, predicted, color=colors[method], lw=1.)
        ax.set(title=("nominal MPLI" if method == "conference MPLI" else "TC-MPLI")); ax.grid(alpha=.15)
    from matplotlib.patches import Patch
    axes[-1].legend(handles=[Patch(color=(.45,.65,.80), label="agreement: danger"),
                            Patch(color=(.80,.25,.20), label="false safe"),
                            Patch(color=(.95,.72,.25), label="false unsafe")],
                    fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(output/"experiment3_region_errors.png")
    fig.savefig(output/"experiment3_region_errors.pdf"); plt.close(fig)


def execute(output, quick=False):
    output = Path(output)
    if output.exists():
        raise ValueError("output must be a new path")
    output.mkdir(parents=True)
    params = BenchmarkParameters()
    exp2 = experiment_2(params, output, quick)
    exp3 = experiment_3(params, output, quick)
    payload = dict(model="full_theta_qdnl_algorithm_benchmark_v1",
                   synthetic_not_measured=True,
                   theta_components=THETA_COMPONENTS,
                   theta_process="bounded common/per-link AR(1) within independent blocks; fixed route residuals; affine clocks",
                   parameters=asdict(params), experiment_2=exp2, experiment_3=exp3,
                   limitations=("Performance conclusions apply to the stated synthetic stress family. "
                                "The event oracle covers complete-input single-fusion attacks, not arbitrary distributed quantum attacks."),
                   source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (output/"summary.json").write_text(json.dumps(payload, indent=2)+"\n")
    _write_csv(output/"experiment2_cases.csv", exp2["cases"])
    _write_csv(output/"experiment2_metrics.csv", exp2["metrics"])
    _write_csv(output/"experiment3_metrics.csv", exp3["metrics"])
    plot_results(exp2, exp3, output)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    execute(args.output, args.quick)


if __name__ == "__main__":
    main()
