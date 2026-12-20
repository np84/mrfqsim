"""Budget-sensitivity and seed-variability study (App. I).

(i)  Budget sensitivity: for every stochastic engine budget we evaluate a
     doubling ladder around the final value, holding all other settings
     fixed. The reported budgets satisfy a doubling-stability criterion:
     one further doubling changes the mean state fidelity across the
     textbook circuits by less than 0.01.
(ii) Seed variability: the Table 2 fidelities of the stochastic engines are
     re-evaluated over 10 seeds; the per-engine standard deviations quantify
     how representative the single-seed table entries are.

Outputs: results/exp_sensitivity.json.
"""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import (pxpy_quantum, circuit_amplitude, nat, TEXTBOOK,
                    true_statevector, index_bitstrings, state_fidelity, RESDIR)
import exp_csqm_amplitudes as csqm

CIRCUITS = ["Bell", "GHZ-3", "H-S-H", "QFT-3", "RX-RY-CZ-T"]
SEEDS_LADDER = [1, 2, 3]
SEEDS_LADDER_CSQM = [1, 2]
SEEDS_VAR = list(range(1, 11))

# name -> (engine, varied kwarg, ladder, fixed kwargs); final values in bold
LADDERS = {
    "ais_chains": ("ais_block", "budget", [64, 128, 256, 512],
                   {"temperatures": 200}),
    "ais_temperatures": ("ais_block", "temperatures", [50, 100, 200, 400],
                         {"budget": 256}),
    "gibbs_sweeps": ("gibbs", "budget", [5000, 10000, 20000, 40000], {}),
}
CSQM_LADDER = [10000, 20000, 40000, 80000]
CSQM_FINAL = 40000
FINAL = {"ais_block": {"budget": 256, "temperatures": 200},
         "gibbs": {"budget": 20000}}


def fidelity(qc, engine, seed, **kw):
    nat.seed(seed)
    mrfs = pxpy_quantum.circuit_to_mrfs(qc, inference=engine, seed=seed, **kw)
    n = qc.num_qubits
    amps = np.array([circuit_amplitude(mrfs, b)
                     for b in index_bitstrings(n)], dtype=complex)
    return float(state_fidelity(true_statevector(qc), amps))


def csqm_fidelity(qc, seed, budget):
    """Constraint-aware SQM (the Table 2 SQM row, direct version) at the
    given budget."""
    mrfs = pxpy_quantum.circuit_to_mrfs(qc, inference="sqm", budget=budget, seed=seed)
    base = {k: csqm.model_constraints(mrfs[k])
            for k in ("re_pos", "re_neg", "im_pos", "im_neg")}
    n = qc.num_qubits
    rng = np.random.default_rng(seed)
    amps = np.array([csqm.csqm_amplitude(mrfs, b, base, budget=budget, rng=rng)
                     for b in index_bitstrings(n)], dtype=complex)
    return float(state_fidelity(true_statevector(qc), amps))


def circuits_for(engine):
    return list(CIRCUITS)


def main():
    t0 = time.perf_counter()
    out = {"seeds_ladder": SEEDS_LADDER, "seeds_var": SEEDS_VAR}

    # (i) budget-sensitivity ladders
    out["ladders"] = {}
    for name, (engine, key, ladder, fixed) in LADDERS.items():
        levels = {}
        for v in ladder:
            fs = [fidelity(qc, engine, s, **{**fixed, key: v})
                  for c in circuits_for(engine)
                  for cname, qc in [(c, dict(TEXTBOOK)[c])]
                  for s in SEEDS_LADDER]
            levels[str(v)] = float(np.mean(fs))
        diffs = {f"{a}->{b}": abs(levels[str(a)] - levels[str(b)])
                 for a, b in zip(ladder, ladder[1:])}
        out["ladders"][name] = {"engine": engine, "levels": levels,
                                "abs_diffs": {k: float(v)
                                              for k, v in diffs.items()}}
        print(f"{name:18s} meanF per level: "
              + "  ".join(f"{v}:{levels[str(v)]:.3f}" for v in ladder))

    # (i b) constraint-aware SQM ladder
    levels = {}
    for v in CSQM_LADDER:
        fs = [csqm_fidelity(dict(TEXTBOOK)[c], s_, v)
              for c in CIRCUITS for s_ in SEEDS_LADDER_CSQM]
        levels[str(v)] = float(np.mean(fs))
        print(f"csqm_samples level {v}: meanF={levels[str(v)]:.3f}", flush=True)
    out["ladders"]["csqm_samples"] = {"engine": "csqm", "levels": levels}

    # (ii) seed variability at the final budgets
    out["variability"] = {}
    for engine, kw in FINAL.items():
        per_circuit = {}
        for c in circuits_for(engine):
            qc = dict(TEXTBOOK)[c]
            fs = [fidelity(qc, engine, s, **kw) for s in SEEDS_VAR]
            per_circuit[c] = {"mean": float(np.mean(fs)),
                              "std": float(np.std(fs))}
        max_std = max(v["std"] for v in per_circuit.values())
        out["variability"][engine] = {"per_circuit": per_circuit,
                                      "max_std": float(max_std)}
        print(f"{engine:10s} F mean/std per circuit: "
              + "  ".join(f"{c}:{v['mean']:.3f}±{v['std']:.3f}"
                          for c, v in per_circuit.items()))

    per_circuit = {}
    for c in CIRCUITS:
        qc = dict(TEXTBOOK)[c]
        fs = [csqm_fidelity(qc, s_, CSQM_FINAL) for s_ in SEEDS_VAR]
        per_circuit[c] = {"mean": float(np.mean(fs)), "std": float(np.std(fs))}
        print(f"csqm var {c}: {per_circuit[c]['mean']:.3f}"
              f"±{per_circuit[c]['std']:.3f}", flush=True)
    out["variability"]["csqm"] = {
        "per_circuit": per_circuit,
        "max_std": float(max(v["std"] for v in per_circuit.values()))}

    out["runtime_s"] = time.perf_counter() - t0
    with open(os.path.join(RESDIR, "exp_sensitivity.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"done in {out['runtime_s']:.0f}s")


if __name__ == "__main__":
    main()
