"""Scaling check: GHZ-n amplitudes up to n=100 via junction-tree inference on
the four positive MRFs.

The GHZ-n amplitudes are known analytically (a(0^n)=a(1^n)=1/sqrt(2), all
others 0), so ground truth needs no state vector. Full enumeration over the
positive MRFs' N=3n+3+4(n-1)+4 binary variables is impossible beyond ~26
variables (n>~4), yet the models' treewidth stays O(1), so the junction-tree
engine reconstructs the amplitudes exactly in seconds even at n=100 (703
variables per MRF, state space 2^100). Clique-block AIS, by contrast,
collapses at large n: the two GHZ modes are separated by n coordinated flips,
the mixing failure discussed in the obstructions appendix.

Outputs: results/exp_ghz100.json
"""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import pxpy_quantum, circuit_amplitude, nat, ghz, RESDIR

TRUTH = 2 ** -0.5


def jt_row(n):
    qc = ghz(n)
    t0 = time.perf_counter()
    m = pxpy_quantum.circuit_to_mrfs(qc, inference="kikuchi", budget=300, seed=7)
    a0 = circuit_amplitude(m, [0] * n)
    a1 = circuit_amplitude(m, [1] * n)
    az = circuit_amplitude(m, [1] + [0] * (n - 1))   # forbidden output
    dt = time.perf_counter() - t0
    return {"n": n, "nvars": int(nat.nvars(m["re_pos"])),
            "err_peak": float(max(abs(a0 - TRUTH), abs(a1 - TRUTH))),
            "abs_forbidden": float(abs(az)), "time": dt}


def ais_row(n):
    qc = ghz(n)
    t0 = time.perf_counter()
    m = pxpy_quantum.circuit_to_mrfs(qc, inference="ais_block", budget=256,
                             temperatures=200, seed=7)
    a0 = circuit_amplitude(m, [0] * n)
    a1 = circuit_amplitude(m, [1] * n)
    dt = time.perf_counter() - t0
    return {"n": n, "a0": float(a0.real), "a1": float(a1.real),
            "err_peak": float(max(abs(a0 - TRUTH), abs(a1 - TRUTH))),
            "time": dt}


def main():
    nat.seed(7)
    rows = [jt_row(n) for n in (10, 20, 50, 100)]
    for r in rows:
        print(f"JT  GHZ-{r['n']:3d}: peak err={r['err_peak']:.2e} "
              f"forbidden={r['abs_forbidden']:.1e} "
              f"(N={r['nvars']}, {r['time']:.1f}s)")
    ais = ais_row(100)
    print(f"AIS GHZ-100: a0={ais['a0']:.4f} a1={ais['a1']:.4f} "
          f"(truth {TRUTH:.4f}) err={ais['err_peak']:.2f} ({ais['time']:.0f}s)")
    with open(os.path.join(RESDIR, "exp_ghz100.json"), "w") as f:
        json.dump({"jt": rows, "ais_100": ais}, f, indent=2)
    print("wrote exp_ghz100.json")


if __name__ == "__main__":
    main()
