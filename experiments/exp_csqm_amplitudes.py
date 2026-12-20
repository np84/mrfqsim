"""Constraint-aware SQM amplitudes for the textbook circuits (Table 2 row).

The penalty SQM is defeated by the clamped structural zeros (it overestimates
ln Z by tens of nats). The constraint-aware SQM integrates the hard
constraints instead: for each of the four positive MRFs the GF(2) constraints
are read off the clamped clique structure (``pxpy.gf2_constraints``), the
output bits are appended as GF(2) equalities, and every conditional partition
function is estimated over the feasible set F of that system.

This script runs two estimators over the same feasible set:

``direct``  (this file, ``direct_sqm``)
    Draw x ~ Uniform(F), evaluate the full energy E(x), fit the degree-8
    Chebyshev interpolant p of exp on the realized energy range and return
    Z = |F| * mean p(E(x)). THE HIGH ACCURACY REPORTED IN THE PAPER (Table 2,
    SQM row; amplitude errors < 1e-12 on the stabilizer circuits) IS OBTAINED
    WITH THIS VERSION. It is exact whenever the weight is constant on F,
    which is the case for the stabilizer circuits (Bell, GHZ). On the
    circuits with non-real amplitudes the sign split makes the feasible set
    non-affine, the GF(2) system only approximates it, and the absolute
    amplitudes carry a common scale bias (App. D).

``sqm``  (pxpy's regular constrained SQM, ``select_infer(..., constraints=)``)
    The index-tuple estimator of the SQM: a sample reads only as many clique
    weights as the drawn polynomial degree, and draws that use a forbidden
    clique state are rejected (``zero_weight``). It is the more general
    method -- no full energy evaluation, and no scale bias from leaked
    states -- but it has a higher variance: it needs a far larger sample
    budget, comes close to the direct version w.r.t. fidelity, and does not
    reach machine precision on the stabilizer circuits. It is run over the
    budgets of ``SQM_LADDER``.

Writes results/exp_csqm.json (direct version, the Table 2 row: per circuit
F_cl, F_state, max|amp-err|, valid) and results/exp_csqm_ladder.json (regular
constrained SQM: the same quantities for every budget of the ladder).
The direct version draws its samples with NumPy, the paper's run used the
generator of the native library, so the entries of the non-stabilizer
circuits agree with the paper within seed variability (App. I).
Requires pxpy >= 1.8.2.
"""
import os
import sys
import json
import numpy as np

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
from common import (pxpy, pxpy_quantum, nat, bell, ghz, phase_kickback, qft,
                    w_like, true_statevector, index_bitstrings, state_fidelity,
                    classical_fidelity, probs_from_amps)

ZW = -46.0
SEED = 7
BUDGET = 40000                      # direct version (paper)
DEGREE = 8
SQM_LADDER = [40_000, 400_000, 4_000_000, 40_000_000]   # regular constrained SQM
VALID_TOL = 1e-3
KEYS = ('re_pos', 're_neg', 'im_pos', 'im_neg')

CIRCUITS = [("Bell", bell()), ("GHZ-3", ghz(3)), ("GHZ-4", ghz(4)),
            ("H-S-H", phase_kickback()), ("QFT-3", qft(3)),
            ("RX-RY-CZ-T", w_like())]


def model_constraints(model, zero_weight=ZW):
    """GF(2) constraints read off a model's clamped clique structure: for
    every clique the parity equations that all its un-clamped states satisfy,
    as the (m, n+1) matrix of the constraint-aware SQM."""
    return pxpy.gf2_constraints(model, zero_weight=zero_weight)


def output_constraints(mrfs, y, ncols):
    """The equalities output = y as rows of a GF(2) constraint matrix."""
    out = mrfs['output_vars']
    Y = np.zeros((len(out), ncols), dtype=np.uint64)
    for i, (v, yb) in enumerate(zip(out, y)):
        Y[i, int(v)] = 1
        Y[i, -1] = int(yb) & 1
    return Y


# ----------------------------------------------------------------------
# direct version (the estimator behind the numbers of the paper)
# ----------------------------------------------------------------------
def gf2_rref(A):
    """Reduced row-echelon form of the GF(2) system [A | b].

    Returns (R, pivots) with one row of R per pivot column, or None if the
    system is infeasible (a row 0 = 1)."""
    R = (np.asarray(A) & 1).astype(np.uint8)
    n = R.shape[1] - 1
    pivots, r = [], 0
    for col in range(n):
        hit = np.flatnonzero(R[r:, col])
        if hit.size == 0:
            continue
        p = r + int(hit[0])
        if p != r:
            R[[r, p]] = R[[p, r]]
        others = np.flatnonzero(R[:, col])
        others = others[others != r]
        R[others] ^= R[r]
        pivots.append(col)
        r += 1
        if r == R.shape[0]:
            break
    if np.any(R[r:, n]):
        return None
    return R[:r], pivots


def direct_sqm(model, A, budget=BUDGET, degree=DEGREE, rng=None):
    """Direct SQM estimate of Z over F = {x : A x = b}.

    x ~ Uniform(F) by GF(2) back-substitution (free variables uniform, pivot
    variables determined), |F| = 2^(#free variables), and
    Z = |F| * mean p(E(x)) with p the degree-``degree`` Chebyshev interpolant
    of exp on the realized energy range. At least 20,000 samples are drawn.
    Returns 0 if F is empty."""
    rng = np.random.default_rng() if rng is None else rng
    red = gf2_rref(A)
    if red is None:
        return 0.0
    R, pivots = red
    n = R.shape[1] - 1
    free = np.setdiff1d(np.arange(n), pivots)
    M = max(int(budget), 20000)
    x = np.zeros((M, n), dtype=np.int64)
    x[:, free] = rng.integers(0, 2, size=(M, free.size))
    if pivots:
        x[:, pivots] = (x[:, free] @ R[:, free].T.astype(np.int64)
                        + R[:, n].astype(np.int64)) & 1
    # full energy: clique state index sum_i x_{C[i]} 2^i, first vertex least
    # significant; the weight blocks of the cliques are concatenated
    w = np.asarray(nat.weights(model), dtype=float)
    E = np.zeros(M)
    off = 0
    for c in nat.cliques(model):
        c = [int(v) for v in c]
        idx = x[:, c] @ (1 << np.arange(len(c), dtype=np.int64))
        E += w[off + idx]
        off += 1 << len(c)
    lo, hi = float(E.min()), float(E.max())
    if lo == hi:
        lo, hi = lo - 0.125, hi + 0.125
    p = np.polynomial.chebyshev.Chebyshev.interpolate(np.exp, degree,
                                                      domain=[lo, hi])
    return float(2.0 ** free.size * max(float(np.mean(p(E))), 1e-300))


# ----------------------------------------------------------------------
# regular constrained SQM of pxpy (index-tuple estimator)
# ----------------------------------------------------------------------
def pxpy_sqm(model, A, budget, degree=DEGREE):
    try:
        nat.select_infer(model, inference='sqm', budget=budget,
                         engine_opt=degree, constraints=A, zero_weight=ZW)
        return float(np.exp(nat.infer(model, task='partition')))
    except ValueError:
        return 0.0                                          # infeasible: Z = 0


def csqm_amplitude(mrfs, y, base, budget=BUDGET, method='direct', rng=None):
    """<y|U|x> from the four conditional partition functions over the
    feasible set; ``method`` is 'direct' (paper) or 'sqm' (pxpy)."""
    y = [int(b) for b in y]

    def cond_Z(key):
        A = base[key]
        A = np.vstack([A, output_constraints(mrfs, y, A.shape[1])])
        if method == 'direct':
            return direct_sqm(mrfs[key], A, budget=budget, rng=rng)
        return pxpy_sqm(mrfs[key], A, budget)

    zr = cond_Z('re_pos') - cond_Z('re_neg')
    zi = cond_Z('im_pos') - cond_Z('im_neg')
    return complex(zr, zi)


def evaluate(qc, mrfs, base, **kw):
    psi = true_statevector(qc)
    amps = np.array([csqm_amplitude(mrfs, b, base, **kw)
                     for b in index_bitstrings(qc.num_qubits)], dtype=complex)
    maxerr = float(np.max(np.abs(amps - psi)))
    return {"F_cl": classical_fidelity(np.abs(psi) ** 2,
                                       probs_from_amps(amps)),
            "F_state": state_fidelity(psi, amps), "max_err": maxerr,
            "valid": bool(maxerr < VALID_TOL)}


def main():
    out, ladder = {}, {}
    for cname, qc in CIRCUITS:
        mrfs = pxpy_quantum.circuit_to_mrfs(qc, inference='sqm',
                                            budget=BUDGET, seed=SEED)
        base = {k: model_constraints(mrfs[k]) for k in KEYS}

        # direct version: the Table 2 row of the paper
        r = evaluate(qc, mrfs, base, budget=BUDGET, method='direct',
                     rng=np.random.default_rng(SEED))
        tag = "VALID (GF2-exact)" if r["valid"] else "not GF(2)-integrable"
        print(f"{cname:11s} direct {BUDGET:>11,d}  F_cl={r['F_cl']:.4f}  "
              f"F_state={r['F_state']:.4f}  max|amp-err|={r['max_err']:.2e}"
              f"  [{tag}]", flush=True)
        out[cname] = r

        # regular constrained SQM of pxpy: more general, close in fidelity
        # at a far larger budget
        ladder[cname] = {}
        for budget in SQM_LADDER:
            nat.seed(SEED)
            s = evaluate(qc, mrfs, base, budget=budget, method='sqm')
            del s["valid"]
            ladder[cname][str(budget)] = s
            print(f"{cname:11s} sqm    {budget:>11,d}  F_cl={s['F_cl']:.4f}  "
                  f"F_state={s['F_state']:.4f}  "
                  f"max|amp-err|={s['max_err']:.2e}", flush=True)
    with open(os.path.join(HERE, "..", "results", "exp_csqm.json"), "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(HERE, "..", "results", "exp_csqm_ladder.json"),
              "w") as f:
        json.dump({"seed": SEED, "degree": DEGREE, "circuits": ladder}, f,
                  indent=2)
    print("wrote results/exp_csqm.json, results/exp_csqm_ladder.json")


if __name__ == "__main__":
    main()
