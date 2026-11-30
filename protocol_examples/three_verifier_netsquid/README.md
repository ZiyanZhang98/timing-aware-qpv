# Three-verifier NetSquid protocol

The original protocol implements three verifier roles, an honest prover,
and a simulated adversary. Use a Python environment with NetSquid, NumPy, and
Matplotlib, and import the examples from this directory so their local modules
are on the import path.

- `run_honest_prover.py` exposes honest execution functions, including
  `honest_distance_error`, `honest_quantum_error`, and `honest_ptp_sync`.
- `run_attack.py` exposes the `random_guess` and `random_guess_photon_loss`
  simulation functions.

The [timing research package](../../qpv_experiments/) provides the manuscript
evaluation entry points.
