"""Add the GHZ-4 row to Exp 1, forcing the (slow but feasible) exact engine.

GHZ-4's positive MRF has 31 variables; a single exact amplitude takes ~90s,
so the full 16-amplitude reconstruction is ~20-25 min. This is run
separately so it does not block the rest of Exp 1, then merged into
results/exp1.json and the tables are rebuilt.
"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import (pxpy_quantum, nat, ghz, true_statevector, index_bitstrings,
                    state_fidelity, classical_fidelity, total_variation, RESDIR)
import exp1_textbook as E

nat.seed(E.SEED)


def main():
    qc = ghz(4)
    psi = true_statevector(qc)
    ptrue = np.abs(psi) ** 2
    probe = pxpy_quantum.circuit_to_mrfs(qc, inference="exact")
    nv = int(nat.nvars(probe["re_pos"]))
    print(f"GHZ-4 MRF vars={nv}; forcing exact (heavy=False)", flush=True)
    M = E.methods_for(qc, heavy=False)        # force exact + SQM
    rec = {"n": 4, "nvars": nv, "heavy": False}
    for mname in E.METHOD_ORDER:
        amps, p, dt, phase_aware = M[mname]()
        fst = state_fidelity(psi, amps) if (phase_aware and amps is not None) \
            else None
        rec[mname] = {"F_cl": classical_fidelity(ptrue, p),
                      "TV": total_variation(ptrue, p),
                      "F_state": fst, "time": dt}
        print(f"  {mname:14s} F_cl={rec[mname]['F_cl']:.4f} "
              f"t={dt:.1f}s", flush=True)

    path = os.path.join(RESDIR, "exp1.json")
    with open(path) as f:
        R = json.load(f)
    R["GHZ-4"] = rec
    with open(path, "w") as f:
        json.dump(R, f, indent=2)
    print("merged GHZ-4 into exp1.json", flush=True)
    E_dir = os.path.dirname(__file__)
    os.system(f"{sys.executable} {os.path.join(E_dir, 'build_tables.py')}")


if __name__ == "__main__":
    main()
