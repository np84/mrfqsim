"""Constraint-aware SQM amplitudes for the textbook circuits (Table 2 row).

The penalty SQM is defeated by the clamped structural zeros (it overestimates
ln Z by tens of nats). Our constraint-aware SQM
integrates the hard constraints directly: for each of the four positive MRFs we
read the GF(2) constraints off the clamped clique structure and compute every
conditional partition function with the native constraint-aware engine
(``select_infer(..., constraints=...)``), appending the output bits as GF(2)
equalities.

This is *exact* exactly when the feasible set is a GF(2)-affine subspace --
the stabilizer circuits (Bell, GHZ), where it reproduces every amplitude to
machine precision. For the non-Clifford circuits the sign-split makes the
feasible set non-affine; the GF(2) constraints then only
approximate F and the absolute amplitudes carry a multiplicative bias, so we
flag those as not GF(2)-integrable (they are handled by the treewidth engines,
JT / path-IS). Validity is decided by the realized amplitude error.

Writes results/exp_csqm.json: per circuit F_cl, F_state, max|amp-err|, valid.
"""
import os
import sys
import json
import numpy as np

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "qugm"))
sys.path.insert(0, HERE)
import qugm
import qugm_native as nat
from qugm import constrained_sqm as cs
from common import (bell, ghz, phase_kickback, qft, w_like,
                    true_statevector, index_bitstrings, state_fidelity,
                    classical_fidelity, probs_from_amps)

ZW = -46.0
SEED = 7
BUDGET = 40000
VALID_TOL = 1e-3

CIRCUITS = [("Bell", bell()), ("GHZ-3", ghz(3)), ("GHZ-4", ghz(4)),
            ("H-S-H", phase_kickback()), ("QFT-3", qft(3)),
            ("RX-RY-CZ-T", w_like())]


def model_constraints(model, zero_weight=ZW):
    """GF(2) constraints read off a model's clamped clique structure."""
    cliques = nat.cliques(model)
    w = np.asarray(nat.weights(model), dtype=float)
    n = int(nat.nvars(model))
    rows, b, off = [], [], 0
    for C in cliques:
        C = list(C)
        bs = 1 << len(C)
        blk = w[off:off + bs]; off += bs
        allowed = np.flatnonzero(blk > zero_weight + 1.0)   # un-clamped states
        if len(allowed) == bs:
            continue                                        # full support
        r, bb, _ = cs.affine_constraints(allowed, C)
        rows += r; b += bb
    return rows, b, n


def _con_matrix(rows, b, n):
    M = np.zeros((len(rows), n + 1), dtype=np.uint64)
    for i, (r, bb) in enumerate(zip(rows, b)):
        for v in range(n):
            if (int(r) >> v) & 1:
                M[i, v] = 1
        M[i, n] = int(bb) & 1
    return M


def csqm_amplitude(mrfs, y, base, budget=BUDGET):
    out = mrfs['output_vars']
    y = [int(b) for b in y]

    def cond_Z(key):
        model = mrfs[key]
        rows, b, n = base[key]
        rows = list(rows); b = list(b)
        for v, yb in zip(out, y):                           # output = y
            rows.append(1 << int(v)); b.append(int(yb) & 1)
        try:
            nat.select_infer(model, inference='sqm', budget=budget, degree=8,
                             constraints=_con_matrix(rows, b, n))
            return float(np.exp(nat.infer(model, task='partition')))
        except ValueError:
            return 0.0                                      # infeasible: Z = 0

    zr = cond_Z('re_pos') - cond_Z('re_neg')
    zi = cond_Z('im_pos') - cond_Z('im_neg')
    return complex(zr, zi)


def main():
    nat.seed(SEED)
    out = {}
    for cname, qc in CIRCUITS:
        n = qc.num_qubits
        psi = true_statevector(qc)
        ptrue = np.abs(psi) ** 2
        nat.seed(SEED)
        mrfs = qugm.circuit_to_mrfs(qc, inference='sqm', budget=BUDGET,
                                    seed=SEED)
        base = {k: model_constraints(mrfs[k]) for k in
                ('re_pos', 're_neg', 'im_pos', 'im_neg')}
        amps = np.array([csqm_amplitude(mrfs, b, base)
                         for b in index_bitstrings(n)], dtype=complex)
        p = probs_from_amps(amps)
        fcl = classical_fidelity(ptrue, p)
        fst = state_fidelity(psi, amps)
        maxerr = float(np.max(np.abs(amps - psi)))
        valid = bool(maxerr < VALID_TOL)
        out[cname] = {"F_cl": fcl, "F_state": fst, "max_err": maxerr,
                      "valid": valid}
        tag = "VALID (GF2-exact)" if valid else "not GF(2)-integrable"
        print(f"{cname:11s} F_cl={fcl:.4f}  F_state={fst:.4f}  "
              f"max|amp-err|={maxerr:.4f}  [{tag}]")
    with open(os.path.join(HERE, "..", "results", "exp_csqm.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("wrote results/exp_csqm.json")


if __name__ == "__main__":
    main()
