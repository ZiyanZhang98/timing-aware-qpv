# QPV Simulation

Simulation code and archived evaluation data for *Timing-Aware Position
Verification in Multi-Node Quantum Networks* by Ziyan Zhang, Chrysa Papagianni,
Florian Speelman, and Paola Grosso.

## Contents

| Path | Contents |
| --- | --- |
| [simulator/](simulator/) | Enreditto event scheduling, causal message transport, and BB84 example, with reference and NetSquid backends |
| [qpv_experiments/](qpv_experiments/) | Multi-verifier timing model, event-level QPV, TC-VVS, TC-MPLI, scalability benchmarks, and finite-round studies |
| [protocol_examples/three_verifier_netsquid/](protocol_examples/three_verifier_netsquid/) | Original three-verifier NetSquid implementation, including honest-prover and simulated attack routines |
| [journal_data/](journal_data/) | CSV and JSON inputs to the manuscript plotting script, plus the native finite-round observations and certificate records |
| [results/](results/) | Archived study outputs, including per-case data, boundary and deployment arrays, and BB84 traces |
| [calibration_variability/](calibration_variability/) | Additional repeated-calibration data and scripts for TC-VVS and TC-MPLI |

## Installation

Run these commands from the release directory in a Python environment. The
reference backend uses the standard library. The research package installs
NumPy, SciPy, and Matplotlib. For native simulation, use an environment with
NetSquid installed separately.

```sh
python -m pip install -e ./simulator -e ./qpv_experiments
```

## Run the code

Run an ideal BB84 example with the reference backend.

```sh
mkdir -p runs
python -m qpv --backend reference --config simulator/examples/qpv_ideal.json \
  --output runs/bb84.json --trace runs/bb84_trace.jsonl
```

The paper studies have the following entry points. Use fresh output paths to
keep newly generated output separate from the archived data.

```sh
python -m enreditto_timing.qdnl_full_theta_benchmark --output runs/decision_fidelity
python -m enreditto_timing.qdnl_phase_scalability --output runs/timing_slack_scalability
python -m enreditto_timing.figure5_refinement --output runs/timing_slack_radial
python -m enreditto_timing.finite_round_study --backend netsquid --blocks 8 \
  --rounds 25 50 100 275 --output runs/finite_round
```

The finite-round study also accepts `--backend reference`. Its certificate
applies to the six policies and timing law specified in the
[restricted-model proof](qpv_experiments/docs/TIMING_RESTRICTED_PROOF.md).
See the [experiment guide](qpv_experiments/README.md) for additional entry points.

To redraw the manuscript panels from the archived inputs, run
`python build_journal_figures.py`. It writes PDFs to `QPV_figures/` and reads
the existing CSV and JSON files.

## Results

| Evaluation | Plot or table inputs | Supporting datasets |
| --- | --- | --- |
| Fig. 4, VVS selection | `journal_data/vvs_metrics.csv` | `results/qdnl_full_theta_triangle_v2/` contains case labels and benchmark records. `results/tc_vvs_confidence/` contains calibration blocks, confidence intervals, and resampling diagnostics. |
| Fig. 5, MPLI danger zones | `journal_data/mpli_metrics.csv` | `results/qdnl_full_theta_triangle_v2/` contains error metrics and radial boundaries. `results/attack_processing_pilot/` contains a separate processing-delay comparison at stress 1. |
| Fig. 6, timing and reply slack | `journal_data/phase_metrics.csv`, `phase_summary.json`, `phase_sweet_points.csv` | `results/figure5_refined/` contains the radial-area data used in the panels. `results/qdnl_phase_scalability_triangle_v3/` contains the probe-based fractions used in the evaluation text. |
| Fig. 7, scalability | `journal_data/scalability_metrics.csv`, `scalability_overhead.csv` | `results/qdnl_phase_scalability_triangle_v3/` contains the benchmark records. |
| Finite-round case study | `journal_data/finite_round/` | `blocks.csv` lists per-block observations. `summary.json` records the study setup and design. `verified_case.json` includes the no-slack and no-gap controls. |

The Fig. 5 plotting CSV contains the archived TC-MPLI series whose benchmark
used a 200 ns nominal processing delay. The manuscript text describes a
zero-delay assumption. The included zero-delay pilot covers stress 1 only.
For Fig. 6, the radial-area panels and the probe-based text use two saved
estimators. Both sets of inputs are included.

Stored runtimes describe the archived benchmark runs. Source digests in saved
metadata refer to the code used at the time of each run. This release was
assembled from existing files.

