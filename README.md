# Quantum Simulation via Hahn–Jordan Decomposition of Complex Markov Random Fields

Code, data and extended version of the AAAI-27 paper

> Ragavi Krishnamoorthy, Loong Kuan Lee, Nico Piatkowski.
> *Quantum Simulation via Hahn–Jordan Decomposition of Complex Markov Random Fields.*
> Proceedings of the 41st AAAI Conference on Artificial Intelligence (AAAI-27).

A quantum-circuit amplitude is the partition function of a Markov random field
(MRF) with complex potentials. The Hahn–Jordan decomposition rewrites it as a
fixed linear combination of the partition functions of four positive MRFs,
so quantum simulation reduces to standard probabilistic inference.

## Contents

* `paper/qsim_mrf_extended.pdf` — the extended version of the paper, with the
  technical appendices A–J.
* `experiments/` — every script behind the paper's tables and figures.
* `results/` — the JSON outputs and generated LaTeX tables of the runs
  reported in the paper, so figures and tables can be rebuilt without
  recomputing.

## Library

The experiments use our graphical-model library
[pxpy](https://pypi.org/project/pxpy/) and its add-on
[pxpy-quantum](https://pypi.org/project/pxpy-quantum/), both on PyPI:

* `pxpy` — discrete Markov random fields with the native C++ inference
  engines `exact`, `ve` (exact variable elimination), `kikuchi`
  (junction-graph belief propagation), `gibbs`, `sqm` (stochastic
  quadrature, also constraint-aware), `ais`/`ais_block`.
* `pxpy-quantum` — the circuit → four-positive-MRF reduction (Theorem 1,
  `circuit_to_mrfs`), the amplitude reconstruction (Eq. 4,
  `circuit_amplitude`) and the MAP-as-QUBO reduction (App. C, `qubo`).

## Install

Requires Python ≥ 3.10 and a C++ compiler with OpenMP (both packages are
built from source on installation).

```bash
pip install "pxpy>=1.8.2" "pxpy-quantum[qiskit]" scipy matplotlib networkx sympy
python3 experiments/smoke_test.py  # ~10 s sanity check
```

`qiskit` builds the circuits and provides the ground-truth state vectors;
`sympy` is needed by the Shor experiment only.

## Reproducing the paper

| Paper item | Command (from `experiments/`) | Runtime |
|---|---|---|
| Table 2 (state fidelity) + Table A1 (SQM estimators vs. sample budget) | `python3 exp1_textbook.py && python3 exp_csqm_amplitudes.py && python3 build_tables.py` | ~5 min, plus the SQM budget ladder of Table A1 (up to 4×10⁷ samples, not timed on the workstation below; ~5 min on a 12-core ARM machine) |
| Table 3 (QUBO/WISH) | `python3 exp_wish_qubo.py && python3 build_wish_table.py` | ~4 min |
| Fig. 2 (phases) | produced by `exp1_textbook.py` | — |
| Figs. 2 and 3 as printed (from stored data, no recomputation) | `python3 plot_figures.py` | seconds |
| Fig. 3(a,b) + App. F (100-qubit QAOA) | `python3 exp_qaoa.py` | ~2.5 h (p=4 takes ~2 h) |
| Fig. 3(c) + Sec. 4.4 (ZNE: sampling + exact pipelines, schedule-length control) | `python3 exp3_mitigation.py` | ~5.5 h |
| Negativity numbers (Sec. 4.1) | `python3 exp_negativity.py` | ~10 s |
| 4-qubit GHZ timing (Sec. 4.1) | `python3 exp1_ghz4.py` | ~25 min |
| App. B (model size) | `python3 exp_size.py` | seconds |
| App. G (Shor) + Table A2 | `python3 exp_shor.py && python3 build_shor_table.py` | ~30 min |
| App. H (GHZ-100) | `python3 exp_ghz100.py` | ~11 min |
| App. I (budget sensitivity, seed variability) | `python3 exp_sensitivity.py` | ~2 h |
| App. D (unnormalized amplitude errors), App. F (matched complex-contraction comparison), common-random-number covariances | `python3 exp_extra.py` | ~15 min (part A needs up to 40 GB RAM) |

`exp_csqm_amplitudes.py` runs the constraint-aware SQM with two estimators
over the same GF(2) feasible set. The SQM row of Table 2 (and its machine
precision on the stabilizer circuits) is obtained with the *direct*
estimator, which is implemented in that script. The regular constrained SQM
of `pxpy` (index-tuple estimator) is more general and comes close with
respect to fidelity at a larger sample budget (Table A1,
`results/exp_csqm_ladder.json`).

All stochastic components are seeded (seeds in the scripts; see App. I of the
technical appendix), so every number and figure is reproducible. The
runtimes above were measured on a 32-core (64-thread) AMD Ryzen
Threadripper PRO 5975WX workstation with 128 GB RAM and no GPU, with
Python 3.14, NumPy 2.3, SciPy 1.18 and Qiskit 2.4, running one script at a
time with the default number of OpenMP threads. Only `exp_qaoa.py` uses
multiprocessing (6 workers). Each script writes its JSON
to `../results/` and figures to `../figures/`; the bundled `results/` files
are the exact outputs used in the paper.

The quantum-hardware comparison of App. J (`exp_qpu.py`, Table A3 via
`build_qpu_table.py`) needs `qiskit-ibm-runtime` and an IBM Quantum account: put the API token and
instance into a local `apikey.json` in the repository root, which is
git-ignored. Its measured counts and job identifiers are in
`results/exp_qpu.json`; every other claim is reproducible offline.

## License

Copyright (c) 2026 Fraunhofer-Gesellschaft / Fraunhofer IAIS. The code is
released under the PolyForm Noncommercial License 1.0.0, see `LICENSE`.
