"""QDNL timing-boundary study and two clean N-round bound/simulation figures.

This is a reproducible schematic-map stress test for the closed W/E family.
The finite-support timing law is stipulated before simulation; simulated block
frequencies validate the event implementation and are not used as bounds.
"""
import argparse
import csv
from dataclasses import replace
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

from .certificate import certify
from .distributed import Deployment, run_attack
from .timing_model import TimingNoise, xor_config
from .qdnl_algorithms import candidate_config, schematic_qdnl_positions
from .security import ConditionalEnvelope, finite_round_bounds
from .simulation import run


VERIFIERS = ("Amsterdam", "Den Haag", "Utrecht")
PROVER = "Delft"
TIMING_VALUES_NS = (-100., -50., 0., 50., 100.)
TIMING_WEIGHTS = (2, 3, 90, 3, 2)


def base_config(slack_ns=50.):
    noise = TimingNoise(mode="iid_discrete", discrete_values_ns=TIMING_VALUES_NS,
                        discrete_weights=TIMING_WEIGHTS)
    baseline = xor_config(rounds=1, first_arrival_ns=1_000_000.,
                          interval_ns=600_000., pre_ns=0., post_ns=200.,
                          processing_budget_ns=200., deadline_slack_ns=slack_ns,
                          sync_window_ns=200., noise=noise)
    return candidate_config(baseline, schematic_qdnl_positions(), VERIFIERS, PROVER)


def worst_policy(certificate):
    maximum = Fraction(certificate["adversary_correct_upper_exact"])
    for policy in certificate["policies"]:
        if Fraction(policy["probabilities_exact"][0]) == maximum:
            return policy["policy"], policy["hub"]
    raise RuntimeError("certificate contains no maximizing policy")


def paired_block(config, deployment, backend, policy, hub):
    honest = run(config, backend)
    attack = run_attack(config, deployment, policy, hub, backend,
                        replay=honest["plans"])
    return (honest["statistics"]["outcomes"]["c"],
            attack["statistics"]["outcomes"]["c"])


def plot_timing(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8), dpi=200)
    w = [r["slack_ns"] for r in rows]
    axes[0].step(w, [r["h"] for r in rows], where="post", label=r"$h$: honest", color="#2474a6", lw=2)
    axes[0].step(w, [r["a"] for r in rows], where="post", label=r"$a$: W/E upper", color="#b6554b", lw=2)
    sampled = [r for r in rows if "observed_h" in r]
    axes[0].scatter([r["slack_ns"] for r in sampled], [r["observed_h"] for r in sampled],
                    marker="o", facecolors="white", edgecolors="#2474a6", zorder=3,
                    label="honest simulation")
    axes[0].scatter([r["slack_ns"] for r in sampled], [r["observed_a"] for r in sampled],
                    marker="s", facecolors="white", edgecolors="#b6554b", zorder=3,
                    label="worst-policy simulation")
    axes[0].set(xlabel="reply slack $w$ (ns)", ylabel="single-round correct probability",
                ylim=(0.7, 1.025))
    axes[0].legend(fontsize=7, loc="lower right")
    valid = [(r["slack_ns"], r["design_rounds"]) for r in rows if r["design_rounds"] is not None]
    axes[1].step(*zip(*valid), where="post", lw=2, color="#544977")
    axes[1].set(xlabel="reply slack $w$ (ns)", ylabel="sufficient rounds $N$",
                yscale="log")
    for ax in axes:
        ax.grid(alpha=.18)
    fig.tight_layout()
    fig.savefig(output/"theta_sensitivity.png")
    fig.savefig(output/"theta_sensitivity.pdf")
    plt.close(fig)


def plot_n(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    specs = (("forge", "attack block acceptance", "forge_n"),
             ("reject", "honest block rejection", "honest_n"))
    for key, ylabel, name in specs:
        fig, ax = plt.subplots(figsize=(5.4, 3.8), dpi=200)
        ns = [r["N"] for r in rows]
        ax.plot(ns, [r[key+"_upper"] for r in rows], "o-", lw=2,
                color="#b6554b", label="Upper bound")
        ax.plot(ns, [r["observed_"+key] for r in rows], "s-", lw=2,
                color="#2474a6", label="Simulation")
        ax.set(xlabel="rounds $N$", ylabel=ylabel, ylim=(-.02, 1.02))
        ax.grid(alpha=.18)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(output/(name+".png"))
        fig.savefig(output/(name+".pdf"))
        plt.close(fig)


def execute(output, backend="netsquid", blocks=64, sweep_rounds=256,
            sweep_blocks=4,
            ns=(25, 50, 100, 200, 400, 579)):
    output = Path(output)
    if output.exists():
        raise ValueError("output must be a new path")
    if blocks < 2 or sweep_rounds < 1 or sweep_blocks < 1 or not ns or any(n < 1 for n in ns):
        raise ValueError("invalid block or round count")
    output.mkdir(parents=True)
    deployment = Deployment((.356,)*3)
    base = base_config()
    timing_rows = []
    sample_slacks = {0, 50, 100, 110, 155, 200}
    for w in range(0, 226, 5):
        config = replace(base, deadline_slack_ns=float(w))
        certificate = certify(config, deployment)
        row = dict(slack_ns=w,
                   h=float(Fraction(certificate["honest_correct_exact"])),
                   a=float(Fraction(certificate["adversary_correct_upper_exact"])),
                   h_exact=certificate["honest_correct_exact"],
                   a_exact=certificate["adversary_correct_upper_exact"],
                   design_rounds=(certificate["design"] or {}).get("rounds"),
                   status=certificate["status"])
        if w in sample_slacks:
            policy, hub = worst_policy(certificate)
            honest_correct = attack_correct = 0
            for block in range(sweep_blocks):
                sample = replace(config, rounds=sweep_rounds,
                                 seed=600000+100*w+block)
                hc, ac = paired_block(sample, deployment, backend, policy, hub)
                honest_correct += hc
                attack_correct += ac
            total = sweep_rounds*sweep_blocks
            row.update(observed_h=honest_correct/total,
                       observed_a=attack_correct/total,
                       sampled_policy=policy, sampled_hub=hub)
        timing_rows.append(row)
    certificate = certify(base, deployment)
    if certificate["design"] is None:
        raise RuntimeError("N-round figure requires a positive gap")
    policy, hub = worst_policy(certificate)
    threshold = certificate["design"]["threshold"]
    envelope = ConditionalEnvelope(certificate["adversary_upper"],
                                   certificate["honest_lower"], 0., 1.,
                                   "docs/TIMING_RESTRICTED_PROOF.md")
    n_rows, observations = [], []
    for n in ns:
        accepted_attack = rejected_honest = 0
        k = math.ceil(n*threshold)
        for block in range(blocks):
            config = replace(base, rounds=n, seed=800000+block)
            hc, ac = paired_block(config, deployment, backend, policy, hub)
            rejected_honest += hc < k
            accepted_attack += ac >= k
            observations.append(dict(N=n, block=block, seed=config.seed,
                                     honest_correct=hc, attack_correct=ac,
                                     honest_rejected=int(hc < k),
                                     attack_accepted=int(ac >= k)))
        bounds = finite_round_bounds(envelope, n, threshold)
        n_rows.append(dict(N=n, threshold_count=k,
                           forge_upper=bounds["forge_upper"],
                           reject_upper=bounds["reject_upper"],
                           observed_forge=accepted_attack/blocks,
                           observed_reject=rejected_honest/blocks,
                           accepted_attack_blocks=accepted_attack,
                           rejected_honest_blocks=rejected_honest))
    result = dict(model="qdnl_weighted_theta_closed_WE_v1", backend=backend,
                  map_provenance="INFOCOM Fig. 8 manually digitized schematic map; 500 m/image pixel",
                  verifiers=VERIFIERS, prover=PROVER, deployment=deployment.__dict__,
                  timing_law={"values_ns": TIMING_VALUES_NS, "integer_weights": TIMING_WEIGHTS,
                              "independence": "iid across four inputs and rounds"},
                  base_config=base.to_dict(), certificate=certificate,
                  n_policy=dict(policy=policy, hub=hub),
                  blocks_per_N=blocks, sweep_rounds_per_block=sweep_rounds,
                  sweep_blocks=sweep_blocks,
                  timing_rows=timing_rows, n_rows=n_rows,
                  source_sha256={name: hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                                 for name in ("qdnl_theta_study.py", "timing_model.py", "certificate.py",
                                              "security.py", "distributed.py", "simulation.py")},
                  interpretation="Bounds cover the fixed closed W/E family and known weighted iid timing law only; simulation frequencies are not certificates.")
    (output/"summary.json").write_text(json.dumps(result, indent=2)+"\n")
    for name, rows in (("timing.csv", timing_rows), ("n_rounds.csv", n_rows),
                       ("blocks.csv", observations)):
        with (output/name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    plot_timing(timing_rows, output)
    plot_n(n_rows, output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--backend", choices=("reference", "netsquid"), default="netsquid")
    parser.add_argument("--blocks", type=int, default=64)
    parser.add_argument("--sweep-rounds", type=int, default=256)
    parser.add_argument("--sweep-blocks", type=int, default=4)
    parser.add_argument("--rounds", nargs="+", type=int, default=(25, 50, 100, 200, 400, 579))
    args = parser.parse_args()
    execute(args.output, args.backend, args.blocks, args.sweep_rounds,
            args.sweep_blocks, tuple(args.rounds))


if __name__ == "__main__":
    main()
