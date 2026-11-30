"""Two core experiments with independent calibration and paired evaluation."""
import argparse
import csv
from dataclasses import asdict, replace
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import statistics
import sys

from .geometry import Threat, analyze
from .timing_model import TimingNoise, TimingConfig
from .simulation import run
from .provenance import source_hashes


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def calibrate_slack(results, target):
    """Empirical quantile of extra slack; missing rounds have infinite demand.

    Infinity is internal only. If the target cannot be reached by timing slack,
    return an explicit failure rather than silently discard missing outcomes.
    """
    if not 0 < target < 1:
        raise ValueError("target must be between zero and one")
    demands = [r["required_extra_slack_ns"] if not r["missing"] and not r["wrong"] and not r["inconsistent"] else math.inf
               for result in results for r in result["rounds"]]
    if not demands:
        raise ValueError("empty calibration")
    chosen = sorted(demands)[math.ceil(target*len(demands))-1]
    return dict(status="unattainable_by_slack" if not math.isfinite(chosen) else "empirical_calibration",
                extra_slack_ns=chosen if math.isfinite(chosen) else None,
                target=target, rounds=len(demands),
                missing_fraction=sum(math.isinf(x) for x in demands)/len(demands),
                guarantee="No finite-sample or every-history guarantee is inferred from this quantile.")


def summarize(blocks):
    result = {}
    for key in ("unsync_rate", "acceptance_rate", "mean_area_m2", "spread_p95_ns"):
        values = [b[key] for b in blocks]
        result[key] = dict(mean=statistics.mean(values),
                           block_standard_error=statistics.stdev(values)/math.sqrt(len(values)) if len(values)>1 else None,
                           minimum=min(values), maximum=max(values))
    return result


def execute(output, backend="netsquid", rounds=200, blocks=8,
            strengths=(0., 2., 5., 10., 20., 40.), target=.99, base=None, threat=None):
    if type(blocks) is not int or not 2 <= blocks <= 100000 or type(rounds) is not int or rounds < 1:
        raise ValueError("use 2..100000 independent blocks and positive rounds")
    if not strengths or any(not math.isfinite(s) or s < 0 for s in strengths):
        raise ValueError("error strengths must be finite and nonnegative")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("output directory must be empty; preserve previous experimental results")
    base = replace(base or TimingConfig(), rounds=rounds)
    threat = threat or Threat()
    # Disjoint seed streams; within each level use common random numbers for A/B.
    evaluation_seeds = [base.seed+i for i in range(blocks)]
    calibration_seeds = [base.seed+100000+i for i in range(blocks)]
    if calibration_seeds[-1] >= 2**32:
        raise ValueError("base seed too large for study streams")
    metadata = dict(schema_version=1, backend=backend, python=sys.version, machine=platform.machine(),
                    package_versions={name: version(name) for name in ("numpy", "matplotlib")},
                    base_config=base.to_dict(), threat=asdict(threat),
                    rounds_per_block=rounds, blocks=blocks, strengths_ns=list(strengths),
                    target=target, evaluation_seeds=evaluation_seeds, calibration_seeds=calibration_seeds,
                    assumptions_document="docs/TIMING_ASSUMPTIONS.md", data_origin="synthetic; no sampled experimental timing data",
                    security=dict(status="not_certified", soundness_bound=None),
                    uncertainty="Standard error of independent block means; descriptive, not a security certificate.")
    if backend == "netsquid":
        import netsquid
        metadata["netsquid_version"] = netsquid.__version__
    metadata["source_sha256"] = source_hashes()
    write_json(output/"manifest.json", metadata)
    records, calibrations, groups = [], [], []
    csv_fields = ["experiment", "scenario", "strength_ns", "block", "seed", "round_id", "outcome",
                  "arrival_unsync", "residual_spread_ns", "area_m2", "required_extra_slack_ns", "slack_ns"]
    csv_fields += ["send_"+m+"_ns" for m in ("Q", "X0", "X1", "X2")]
    csv_fields += ["deadline_"+v+"_ns" for v in ("V0", "V1", "V2")]
    with (output/"rounds.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_fields)
        writer.writeheader()

        def evaluate(experiment, scenario, strength, noise, slack):
            group_blocks = []
            for i, seed in enumerate(evaluation_seeds):
                config = replace(base, seed=seed, noise=noise, deadline_slack_ns=base.deadline_slack_ns+slack)
                result = run(config, backend)
                geometry = analyze(result, config, threat)
                spread = sorted(r["residual_spread_ns"] for r in result["rounds"])
                block = dict(experiment=experiment, scenario=scenario, strength_ns=strength, block=i, seed=seed,
                             slack_ns=config.deadline_slack_ns, unsync_rate=result["statistics"]["unsync_rate"],
                             acceptance_rate=result["statistics"]["acceptance_rate"], mean_area_m2=geometry["mean_area_m2"],
                             spread_p95_ns=spread[math.ceil(.95*len(spread))-1], boundary_touched=geometry["boundary_touched"])
                records.append(block)
                group_blocks.append(block)
                for row, geo in zip(result["rounds"], geometry["rounds"]):
                    item = {k: block[k] for k in ("experiment", "scenario", "strength_ns", "block", "seed", "slack_ns")}
                    item.update({k: row[k] for k in ("round_id", "outcome", "arrival_unsync", "residual_spread_ns", "required_extra_slack_ns")})
                    item["area_m2"] = geo["area_m2"]
                    item.update({"send_"+m+"_ns": row["sends_ns"][m] for m in ("Q", "X0", "X1", "X2")})
                    item.update({"deadline_"+v+"_ns": row["deadlines_ns"][v] for v in ("V0", "V1", "V2")})
                    writer.writerow(item)
                if i == 0 and scenario == "iid" and strength == strengths[-1]:
                    write_json(output/("representative_"+experiment+".json"), result)
                    write_json(output/("geometry_"+experiment+".json"), geometry)
            group = dict(experiment=experiment, scenario=scenario, strength_ns=strength,
                         slack_ns=base.deadline_slack_ns+slack, statistics=summarize(group_blocks))
            groups.append(group)
            print("{} {} sigma={} ns: honest={:.3f}, unsync={:.3f}, area={:.0f} m2".format(
                experiment, scenario, strength, group["statistics"]["acceptance_rate"]["mean"],
                group["statistics"]["unsync_rate"]["mean"], group["statistics"]["mean_area_m2"]["mean"]), flush=True)

        for strength in strengths:
            noise = replace(base.noise, mode="iid", sigma_ns=strength)
            evaluate("A_fixed", "iid", strength, noise, 0.)
            calibration_results = [run(replace(base, seed=seed, noise=noise), backend) for seed in calibration_seeds]
            calibration = dict(strength_ns=strength, seeds=calibration_seeds,
                               **calibrate_slack(calibration_results, target))
            calibrations.append(calibration)
            if calibration["extra_slack_ns"] is not None:
                evaluate("B_frozen_slack", "iid", strength, noise, calibration["extra_slack_ns"])
        # Small controls inside A, not additional research campaigns.
        middle = strengths[len(strengths)//2]
        evaluate("A_fixed", "ar1", middle, replace(base.noise, mode="ar1", sigma_ns=middle), 0.)
        for amplitude in (20., 80.):
            evaluate("A_fixed", "fault_"+str(int(amplitude)), amplitude,
                     replace(base.noise, mode="fault", fault_probability=.1, fault_amplitude_ns=amplitude), 0.)
    summary = dict(manifest=metadata, groups=groups, blocks=records, calibration=calibrations,
                   bounding_box_clipped=any(r["boundary_touched"] for r in records))
    write_json(output/"summary.json", summary)
    from .validation import validate
    write_json(output/"validation.json", validate(backend))
    plot(summary, output)
    return summary


def plot(summary, output, scenario="iid", xlabel="Trigger jitter σ (ns)"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
    metrics = (("unsync_rate", "Unsynchronized fraction"), ("acceptance_rate", "Honest acceptance"),
               ("mean_area_m2", "Single-fusion area (m²)"))
    for experiment, label in (("A_fixed", "Fixed deadlines"), ("B_frozen_slack", "Calibrated, frozen slack")):
        groups = [g for g in summary["groups"] if g["experiment"] == experiment and g["scenario"] == scenario]
        if not groups:
            continue
        for ax, (metric, ylabel) in zip(axes, metrics):
            ax.errorbar([g["strength_ns"] for g in groups], [g["statistics"][metric]["mean"] for g in groups],
                        yerr=[g["statistics"][metric]["block_standard_error"] or 0 for g in groups],
                        marker="o", capsize=3, label=label)
            ax.set(xlabel=xlabel, ylabel=ylabel)
            ax.grid(alpha=.25)
    axes[0].legend(fontsize=8)
    fig.savefig(output/"timing_tradeoff.pdf")
    fig.savefig(output/"timing_tradeoff.png", dpi=180)
    plt.close(fig)
    maps = [(name, output/("geometry_"+name+".json")) for name in ("A_fixed", "B_frozen_slack")]
    available = [(name, json.loads(path.read_text())) for name, path in maps if path.exists()]
    if available:
        fig, axes = plt.subplots(1, len(available), figsize=(5*len(available), 4), squeeze=False, constrained_layout=True)
        for ax, (name, data) in zip(axes[0], available):
            grid = data["grid"]
            mesh = ax.pcolormesh(grid["x_m"], grid["y_m"], grid["feasibility_frequency"], shading="nearest", vmin=0, vmax=1)
            pos = summary["manifest"]["base_config"]["positions_m"]
            for node, xy in pos.items():
                ax.plot(*xy, "r+" if node == "P" else "w^")
                ax.annotate(node, xy, color="black" if node == "P" else "white",
                            xytext=(4, 4), textcoords="offset points")
            ax.set(title=name, xlabel="x (m)", ylabel="y (m)", aspect="equal")
            fig.colorbar(mesh, ax=ax, label="Time-feasible frequency (one evaluation block)")
        fig.savefig(output/"danger_maps.pdf")
        fig.savefig(output/"danger_maps.png", dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--backend", choices=("netsquid", "reference"), default="netsquid")
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--strengths", type=float, nargs="+", default=[0, 2, 5, 10, 20, 40])
    parser.add_argument("--target", type=float, default=.99)
    parser.add_argument("--config", type=Path, help="Optional TimingConfig JSON")
    parser.add_argument("--pitch-m", type=float, default=25.)
    args = parser.parse_args()
    base = TimingConfig.from_dict(json.loads(args.config.read_text())) if args.config else TimingConfig()
    execute(args.output, args.backend, args.rounds, args.blocks, tuple(args.strengths), args.target,
            base, Threat(pitch_m=args.pitch_m))


if __name__ == "__main__":
    main()
