"""Run a reproducible schematic QDNL timing experiment.

This uses the existing lossless, noiseless quantum transport. It reproduces
the INFOCOM map's named nodes and logical straight-line timing setting, not
its quoted 0.2 dB/km photon loss or 0.4% operation error.
"""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

from .certificate import certify
from .distributed import Deployment
from .timing_model import C, TimingNoise, schedule, xor_config
from .qdnl_algorithms import (QDNL_PROVER, QDNL_VERIFIERS,
                              candidate_config, geometric_vvs,
                              nominal_mpli, schematic_qdnl_positions,
                              time_constrained_mpli, time_constrained_vvs)


def plot_summary(payload, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    positions = payload["nodes_m"]
    baseline = set(payload["geometric_baseline"])
    hazard = {name for group in payload["groups"]
              for name, rate in group["mpli_fusion_frequencies"].items() if rate > 0}
    fig, ax = plt.subplots(figsize=(7.2, 5.6), dpi=180)
    for name, (x, y) in positions.items():
        if name in QDNL_VERIFIERS:
            marker, color, size = "^", "#842750", 95
        elif name == QDNL_PROVER:
            marker, color, size = "*", "#188779", 130
        elif name in hazard:
            marker, color, size = "s", "#e08320", 75
        elif name in baseline:
            marker, color, size = "o", "#3977a6", 70
        else:
            marker, color, size = "o", "#a6aeb3", 55
        ax.scatter(x/1000, y/1000, s=size, marker=marker, color=color,
                   edgecolor="white", linewidth=.8, zorder=3)
        label_offsets = {"High-tech Campus": (-6, -16),
                         "Eindhoven": (3, 7), "Automotive": (5, -14),
                         "Schiphol-rijk": (-4, -14)}
        offset = label_offsets.get(name, (4, 4))
        ax.annotate(name, (x/1000, y/1000), xytext=offset,
                    textcoords="offset points", fontsize=7.5,
                    ha="right" if name == "High-tech Campus" else "left")
    triangle = [positions[name] for name in QDNL_VERIFIERS]
    triangle.append(triangle[0])
    ax.plot([x/1000 for x, _ in triangle], [y/1000 for _, y in triangle],
            color="#842750", lw=1.2, ls="--", alpha=.75)
    ax.set(xlabel="schematic x (km)", ylabel="schematic y (km)",
           title="QDNL schematic: original verifier triple and timed fusion candidates")
    ax.set_aspect("equal")
    ax.grid(alpha=.15)
    ax.legend(handles=[Line2D([], [], marker="^", color="none", markerfacecolor="#842750", label="verifier"),
                       Line2D([], [], marker="*", color="none", markerfacecolor="#188779", label="prover"),
                       Line2D([], [], marker="s", color="none", markerfacecolor="#e08320", label="timed fusion candidate"),
                       Line2D([], [], marker="o", color="none", markerfacecolor="#3977a6", label="geometric VVS")],
              loc="lower left", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(output/"qdnl_map.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), dpi=180)
    slacks = [g["slack_ns"] for g in payload["groups"]]
    axes[0].plot(slacks, [len(g["vvs"]["selected"]) for g in payload["groups"]],
                 "o-", color="#3977a6", label="timed VVS")
    axes[0].axhline(len(baseline), color="#8a8a8a", ls="--", label="geometric VVS")
    axes[0].set(xlabel="reply slack (ns)", ylabel="selected nodes", ylim=(-.2, len(baseline)+.4))
    axes[0].legend(fontsize=8)
    series = {}
    for name in sorted(hazard):
        values = tuple(g["mpli_fusion_frequencies"][name] for g in payload["groups"])
        series.setdefault(values, []).append(name)
    for values, names in series.items():
        axes[1].plot(slacks, values, "o-", label=", ".join(names))
    axes[1].set(xlabel="reply slack (ns)", ylabel="fusion feasibility frequency",
                ylim=(-.05, 1.05))
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.suptitle("Schematic QDNL timing trade-off; no general security claim", fontsize=10)
    fig.tight_layout()
    fig.savefig(output/"timing_tradeoff.png")
    plt.close(fig)


def execute(output, backend="reference", rounds=64, blocks=4,
            jitter_ns=100., sync_window_ns=200.,
            slacks_ns=(0., 100., 300.), min_joint_rate=.95):
    output = Path(output)
    if output.exists():
        raise ValueError("output must be a new path")
    if rounds < 1 or blocks < 2 or jitter_ns < 0 or sync_window_ns < 0:
        raise ValueError("invalid experiment size or timing")
    output.mkdir(parents=True)
    positions = schematic_qdnl_positions()
    seeds = tuple(7001+i for i in range(blocks))
    base = xor_config(rounds=rounds, first_arrival_ns=1_000_000.,
                      interval_ns=2_000_000., pre_ns=0., post_ns=200.,
                      processing_budget_ns=200., sync_window_ns=sync_window_ns,
                      noise=TimingNoise(mode="iid_discrete",
                                        discrete_half_range_ns=jitter_ns))
    groups = []
    for slack in slacks_ns:
        if slack < 0:
            raise ValueError("reply slacks must be nonnegative")
        config = replace(base, deadline_slack_ns=float(slack))
        vvs = time_constrained_vvs(positions, QDNL_VERIFIERS, config,
                                   seeds, min_joint_rate, backend)
        prover_config = candidate_config(config, positions, QDNL_VERIFIERS, QDNL_PROVER)
        mpli_blocks = []
        for seed in seeds:
            plan = schedule(replace(prover_config, seed=seed))
            mpli_blocks.append(time_constrained_mpli(
                positions, QDNL_VERIFIERS, QDNL_PROVER, prover_config,
                plan, processing_ns=200.))
        fusion_rates = {}
        for node in mpli_blocks[0]["nodes"]:
            name = node["node"]
            fusion_rates[name] = sum(next(r["feasible_rounds"] for r in block["nodes"]
                                          if r["node"] == name)
                                     for block in mpli_blocks)/(blocks*rounds)
        certificate = certify(prover_config, Deployment((.26,)*3))
        groups.append(dict(slack_ns=slack, vvs=vvs,
                           ideal_light_speed_mpli=nominal_mpli(
                               positions, QDNL_VERIFIERS, QDNL_PROVER,
                               replace(prover_config, honest_speed_m_s=C),
                               processing_ns=200.),
                           nominal_mpli=nominal_mpli(
                               positions, QDNL_VERIFIERS, QDNL_PROVER,
                               prover_config, processing_ns=200.),
                           mpli_fusion_frequencies=fusion_rates,
                           mpli_blocks=mpli_blocks,
                           restricted_certificate=certificate))
    source_dir = Path(__file__).parent
    source_files = ("qdnl_study.py", "qdnl_algorithms.py", "timing_model.py",
                    "simulation.py", "geometry.py", "certificate.py")
    payload = dict(model="schematic_QDNL_timing_study_v1", backend=backend,
                   map_provenance="INFOCOM Fig. 8, manually digitized; 500 m/figure pixel, not surveyed coordinates",
                   nodes_m=positions, verifiers=QDNL_VERIFIERS, prover=QDNL_PROVER,
                   original_vvs_pseudocode="impossible strict reverse triangle inequality; corrected to triangle interior",
                   geometric_baseline=geometric_vvs(positions, QDNL_VERIFIERS),
                   timing="logical straight-line links; honest speed 2e8 m/s; attacker speed c",
                   quantum_model="ideal prepare/measure and lossless channels; 0.2 dB/km and 0.4% errors not implemented",
                   protocol="three-verifier single-bit XOR f-BB84 prepare-and-measure representation",
                   min_joint_rate=min_joint_rate, jitter_half_range_ns=jitter_ns,
                   sync_window_ns=sync_window_ns, rounds_per_block=rounds,
                   independent_block_seeds=seeds,
                   closed_policy_scope="W0-W2/E0-E2, fixed deployment fraction 0.26; not general QPV soundness",
                   source_sha256={name: hashlib.sha256((source_dir/name).read_bytes()).hexdigest()
                                  for name in source_files},
                   groups=groups)
    (output/"summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False)+"\n")
    plot_summary(payload, output)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--backend", choices=("reference", "netsquid"), default="reference")
    parser.add_argument("--rounds", type=int, default=64)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--jitter-ns", type=float, default=100.)
    parser.add_argument("--sync-window-ns", type=float, default=200.)
    parser.add_argument("--slacks-ns", nargs="+", type=float, default=(0., 100., 300.))
    args = parser.parse_args()
    execute(args.output, args.backend, args.rounds, args.blocks,
            args.jitter_ns, args.sync_window_ns, tuple(args.slacks_ns))


if __name__ == "__main__":
    main()
