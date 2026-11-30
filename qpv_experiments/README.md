# Enreditto Timing

This package contains the timing-aware QPV experiments. It uses
`qpv.runtime_session` for the reference and native NetSquid event backends.
The [release guide](../read.md) covers installation and the manuscript studies.

| Module | Purpose |
| --- | --- |
| `timing_model`, `simulation` | Clocks, timing noise, event schedules, and verifier and prover execution |
| `qdnl_full_theta_benchmark` | VVS and MPLI decision fidelity using independent timing samples |
| `qdnl_phase_scalability`, `figure5_refinement` | Timing and reply-slack experiments, radial-area refinement, and scalability |
| `confidence_audit` | VVS block-level interval estimates and resampling diagnostics |
| `geometry`, `qdnl_algorithms` | Causal geometry and timing-aware candidate selection and localization |
| `distributed`, `certificate`, `finite_round_study` | Closed-family certificate and native or reference finite-round execution |

The installed commands `enreditto-timing`, `enreditto-timing-restricted`,
and `enreditto-timing-qdnl` expose the general timing, restricted timing,
and schematic QDNL studies. Use `--help` to see their options.

Model assumptions and the restricted proof are in [docs/](docs/).
