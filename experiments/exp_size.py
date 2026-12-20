"""MRF size growth: how the four positive MRFs scale with n, g1, g2.

We measure the number of variables N and the number of parameters
(weight-table entries) D of a positive MRF as a function of the qubit count
n, the number of one-qubit gates g1, and the number of two-qubit gates g2,
and compare against the closed-form construction sizes
    N(n,g1,g2) = 3n + 3 g1 + 4 g2 + 4,
    D(n,g1,g2) = 32 n + 64 g1 + 256 g2 + 20.

Outputs: results/exp_size.json, paper/figs/exp_size.pdf.
"""
import os
import sys
import json
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from common import pxpy_quantum, nat, FIGDIR, RESDIR
from qiskit import QuantumCircuit


def build(n, g1, g2, seed=0):
    """A circuit on n qubits with exactly g1 one-qubit and g2 two-qubit
    gates, laid out as alternating layers."""
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(n)
    c1 = c2 = 0
    while c1 < g1 or c2 < g2:
        if c1 < g1:
            qc.t(int(rng.integers(n))); c1 += 1
        if c2 < g2 and n >= 2:
            q = int(rng.integers(n - 1)); qc.cx(q, q + 1); c2 += 1
    return qc


def measure(n, g1, g2):
    qc = build(n, g1, g2)
    m = pxpy_quantum.circuit_to_mrfs(qc, inference="exact")
    N = int(nat.nvars(m["re_pos"]))
    D = int(len(np.asarray(nat.weights(m["re_pos"]))))
    return N, D


def formula_N(n, g1, g2): return 3 * n + 3 * g1 + 4 * g2 + 4
def formula_D(n, g1, g2): return 32 * n + 64 * g1 + 256 * g2 + 20


def main():
    rows = {"vary_n": [], "vary_g1": [], "vary_g2": []}
    # vary qubits (fixed gate counts g1=g2=2)
    for n in range(2, 13):
        N, D = measure(n, 2, 2)
        rows["vary_n"].append({"n": n, "g1": 2, "g2": 2, "N": N, "D": D,
                               "N_f": formula_N(n, 2, 2),
                               "D_f": formula_D(n, 2, 2)})
    # vary one-qubit gates (n=4, g2=2)
    for g1 in range(0, 21, 2):
        N, D = measure(4, g1, 2)
        rows["vary_g1"].append({"n": 4, "g1": g1, "g2": 2, "N": N, "D": D,
                                "N_f": formula_N(4, g1, 2),
                                "D_f": formula_D(4, g1, 2)})
    # vary two-qubit gates (n=4, g1=2)
    for g2 in range(0, 21, 2):
        N, D = measure(4, 2, g2)
        rows["vary_g2"].append({"n": 4, "g1": 2, "g2": g2, "N": N, "D": D,
                                "N_f": formula_N(4, 2, g2),
                                "D_f": formula_D(4, 2, g2)})
    with open(os.path.join(RESDIR, "exp_size.json"), "w") as f:
        json.dump(rows, f, indent=2)

    # verify formulas are exact
    allrows = sum(rows.values(), [])
    okN = all(r["N"] == r["N_f"] for r in allrows)
    okD = all(r["D"] == r["D_f"] for r in allrows)
    print("formula N exact:", okN, " formula D exact:", okD)
    for k in rows:
        print(k, [(r.get("n"), r.get("g1"), r.get("g2"), r["N"], r["D"])
                  for r in rows[k][:3]])

    # figure: two stacked panels (single-column), parameters D
    fig, ax = plt.subplots(2, 1, figsize=(3.3, 3.5))
    # panel a: vs qubits
    n = [r["n"] for r in rows["vary_n"]]
    ax[0].plot(n, [r["D"] for r in rows["vary_n"]], "o", color="#1f77b4",
               ms=4, label="measured")
    ax[0].plot(n, [r["D_f"] for r in rows["vary_n"]], "-", color="#1f77b4",
               label="formula")
    ax[0].set_xlabel("qubits $n$  ($g_1{=}g_2{=}2$)", fontsize=8)
    ax[0].set_ylabel("parameters $D$", fontsize=8)
    ax[0].set_title("(a) growth in qubit count", fontsize=8.5)
    ax[0].legend(fontsize=7, frameon=False, loc="upper left")
    # panel b: vs gates, separating 1- and 2-qubit
    g = [r["g1"] for r in rows["vary_g1"]]
    ax[1].plot(g, [r["D"] for r in rows["vary_g1"]], "s", color="#2ca02c", ms=4)
    ax[1].plot(g, [r["D_f"] for r in rows["vary_g1"]], "-", color="#2ca02c",
               label="1-qubit (slope 64)")
    g2 = [r["g2"] for r in rows["vary_g2"]]
    ax[1].plot(g2, [r["D"] for r in rows["vary_g2"]], "^", color="#d62728", ms=4)
    ax[1].plot(g2, [r["D_f"] for r in rows["vary_g2"]], "-", color="#d62728",
               label="2-qubit (slope 256)")
    ax[1].set_xlabel("number of gates  ($n{=}4$)", fontsize=8)
    ax[1].set_ylabel("parameters $D$", fontsize=8)
    ax[1].set_title("(b) 1- vs 2-qubit gates", fontsize=8.5)
    ax[1].legend(fontsize=7, frameon=False, loc="upper left")
    for a in ax:
        a.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "exp_size.pdf"))
    plt.close(fig)
    print("wrote exp_size.pdf")


if __name__ == "__main__":
    main()
