"""Plot only the attacker and honest-prover finite-round upper bounds."""
import argparse
import json
from pathlib import Path


def plot(summary_path, output_stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = json.loads(Path(summary_path).read_text())["n_rows"]
    rounds = [row["N"] for row in rows]
    fig, ax = plt.subplots(figsize=(5.8, 4.0), dpi=200)
    ax.semilogy(rounds, [row["forge_upper"] for row in rows], "o-",
                color="#b6554b", linewidth=2, label="attacker")
    ax.semilogy(rounds, [row["reject_upper"] for row in rows], "s-",
                color="#2474a6", linewidth=2, label="honest prover")
    ax.set(xlabel="rounds $N$", ylabel="upper bound on block error probability",
           xlim=(0, max(rounds)+20), ylim=(5e-7, 1.05))
    ax.grid(alpha=.18, which="both")
    ax.legend(frameon=False)
    fig.tight_layout()
    output_stem = Path(output_stem)
    fig.savefig(output_stem.with_suffix(".png"))
    fig.savefig(output_stem.with_suffix(".pdf"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--output-stem", required=True, type=Path)
    args = parser.parse_args()
    plot(args.summary, args.output_stem)


if __name__ == "__main__":
    main()
