"""Native/reference QDNL block experiment for the restricted N-round theorem.

The alternative QDNL triple is a positive closed-W/E case; the INFOCOM
triple/prover is a no-gap control under light-speed attack communication.
Empirical block frequencies are validation, never certificates.
"""
import argparse
import csv
from dataclasses import replace
from fractions import Fraction
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path

from scipy.stats import binom

from .certificate import certify
from .distributed import Deployment, run_attack
from .timing_model import TimingNoise, xor_config
from .qdnl_algorithms import (QDNL_PROVER, QDNL_VERIFIERS,
                              candidate_config, geometric_vvs,
                              schematic_qdnl_positions)
from .security import ConditionalEnvelope, finite_round_bounds
from .simulation import run


def plot_summary(result, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = result["rows"]
    ns = [r["N"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8), dpi=180)
    ax = axes[0]
    ax.semilogy(ns, [r["bounds"]["forge_upper"] for r in rows],
                "o-", color="#9a3f56", label="conditional upper bound")
    ax.semilogy(ns, [r["exact_worst_policy_forge"] for r in rows],
                "s-", color="#d58b21", label="exact iid W/E tail")
    positive = [(r["N"], r["empirical_worst_policy_forge"]) for r in rows
                if r["empirical_worst_policy_forge"] > 0]
    if positive:
        ax.scatter(*zip(*positive), color="#306d9b", marker="x", s=50,
                   label="observed, 64 blocks" if result["blocks_per_N"] == 64 else "observed blocks")
    ax.axhline(1e-6, color="black", lw=.8, ls=":", label="forge target")
    ax.set(xlabel="rounds N", ylabel="attack block acceptance", title="Restricted W/E forging")
    ax.legend(fontsize=7)
    ax = axes[1]
    ax.semilogy(ns, [r["bounds"]["reject_upper"] for r in rows],
                "o-", color="#3977a6", label="conditional upper bound")
    ax.axhline(.01, color="black", lw=.8, ls=":", label="honest reject target")
    ax.set(xlabel="rounds N", ylabel="honest block rejection",
           title="Completeness (exact iid rejection is zero)")
    ax.legend(fontsize=7)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.suptitle("Schematic QDNL: Amsterdam/Den Haag/Utrecht verify Delft", fontsize=10)
    fig.tight_layout()
    fig.savefig(output/"n_rounds.png")
    plt.close(fig)


def execute(output, backend="reference", ns=(25, 50, 100, 275), blocks=64):
    output = Path(output)
    if output.exists():
        raise ValueError("output must be a new path")
    if not ns or any(type(n) is not int or n < 1 for n in ns) or blocks < 2:
        raise ValueError("positive round counts and at least two blocks required")
    output.mkdir(parents=True)
    map_positions = schematic_qdnl_positions()
    qdnl_base = xor_config(rounds=1, first_arrival_ns=1_000_000.,
                      interval_ns=2_000_000., pre_ns=0., post_ns=200.,
                      processing_budget_ns=200., deadline_slack_ns=100.,
                      sync_window_ns=200.,
                      noise=TimingNoise(mode="iid_discrete",
                                        discrete_half_range_ns=100.))
    positive_verifiers = ("Amsterdam", "Den Haag", "Utrecht")
    positive_prover = "Delft"
    base = candidate_config(qdnl_base, map_positions,
                            positive_verifiers, positive_prover)
    deployment = Deployment((.26,)*3)
    scan = []
    for verifiers in combinations(map_positions, 3):
        try:
            candidates = geometric_vvs(map_positions, verifiers)
        except ValueError:
            continue
        for prover in candidates:
            trial = candidate_config(qdnl_base, map_positions, verifiers, prover)
            trial_cert = certify(trial, deployment)
            scan.append(dict(verifiers=verifiers, prover=prover,
                             h=trial_cert["honest_correct_exact"],
                             a=trial_cert["adversary_correct_upper_exact"],
                             design_rounds=(trial_cert["design"] or {}).get("rounds")))
    certificate = certify(base, deployment)
    if certificate["design"] is None:
        raise RuntimeError("positive-control instance lost its certified gap")
    t = certificate["design"]["threshold"]
    envelope = ConditionalEnvelope(certificate["adversary_upper"],
                                   certificate["honest_lower"], 0., 1.,
                                   "docs/TIMING_RESTRICTED_PROOF.md")
    policy_probabilities = {(p["policy"], p["hub"]): float(Fraction(p["probabilities_exact"][0]))
                            for p in certificate["policies"]}
    rows = []
    observations = []
    for n in ns:
        k = math.ceil(n*t)
        counts = {("H", None): 0}
        counts.update({key: 0 for key in policy_probabilities})
        for block in range(blocks):
            seed = 900001+block
            config = replace(base, rounds=n, seed=seed)
            honest = run(config, backend)
            accepted = honest["statistics"]["outcomes"]["c"] >= k
            counts["H", None] += not accepted
            observations.append(dict(N=n, block=block, policy="H", hub="",
                                     correct=honest["statistics"]["outcomes"]["c"],
                                     accepted=int(accepted)))
            for policy, hub in policy_probabilities:
                attack = run_attack(config, deployment, policy, hub, backend,
                                    replay=honest["plans"])
                accepted = attack["statistics"]["outcomes"]["c"] >= k
                counts[policy, hub] += accepted
                observations.append(dict(N=n, block=block, policy=policy, hub=hub,
                                         correct=attack["statistics"]["outcomes"]["c"],
                                         accepted=int(accepted)))
        bounds = finite_round_bounds(envelope, n, t)
        policies = []
        for (policy, hub), p in policy_probabilities.items():
            policies.append(dict(policy=policy, hub=hub, single_round_correct=p,
                                 empirical_forge=counts[policy, hub]/blocks,
                                 exact_iid_forge=float(binom.sf(k-1, n, p))))
        rows.append(dict(N=n, integer_threshold=k, threshold=t,
                         empirical_honest_reject=counts["H", None]/blocks,
                         exact_iid_honest_reject=float(binom.cdf(
                             k-1, n, float(Fraction(certificate["honest_correct_exact"])))),
                         empirical_worst_policy_forge=max(p["empirical_forge"] for p in policies),
                         exact_worst_policy_forge=max(p["exact_iid_forge"] for p in policies),
                         bounds=bounds, policies=policies))
    qdnl = candidate_config(qdnl_base, map_positions,
                            QDNL_VERIFIERS, QDNL_PROVER)
    qdnl_certificate = certify(qdnl, deployment)
    result = dict(model="closed_WE_finite_round_study_v1", backend=backend,
                  independent_block_seeds=[900001+i for i in range(blocks)],
                  blocks_per_N=blocks, schematic_map_m=map_positions,
                  map_provenance="INFOCOM Fig. 8, manually digitized; 500 m/figure pixel, not surveyed coordinates",
                  positive_control_verifiers=positive_verifiers,
                  positive_control_prover=positive_prover,
                  exhaustive_geometric_pair_scan=scan,
                  positive_pairs_in_scan=sum(row["design_rounds"] is not None for row in scan),
                  original_case_verifiers=QDNL_VERIFIERS,
                  original_case_prover=QDNL_PROVER,
                  positive_control_config=base.to_dict(),
                  positive_control_deployment=deployment.__dict__,
                  positive_control_certificate=certificate,
                  qdnl_schematic_no_gap_control=qdnl_certificate,
                  source_sha256={name: hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                                 for name in ("finite_round_study.py", "qdnl_algorithms.py",
                                              "certificate.py", "security.py", "distributed.py",
                                              "simulation.py", "timing_model.py")},
                  rows=rows,
                  interpretation="Empirical frequencies are implementation checks; exact iid tails and concentration bounds use the proved closed W/E model only. No general QPV claim.")
    (output/"summary.json").write_text(json.dumps(result, indent=2)+"\n")
    with (output/"blocks.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("N", "block", "policy", "hub", "correct", "accepted"))
        writer.writeheader()
        writer.writerows(observations)
    plot_summary(result, output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--backend", choices=("reference", "netsquid"), default="reference")
    parser.add_argument("--rounds", nargs="+", type=int, default=(25, 50, 100, 275))
    parser.add_argument("--blocks", type=int, default=64)
    args = parser.parse_args()
    execute(args.output, args.backend, tuple(args.rounds), args.blocks)


if __name__ == "__main__":
    main()
