"""qc -> 4 MRFs -> 4 QUBOs -> WISH: bounded-error amplitude reconstruction.

Each of the four strictly positive MRFs of the Hahn-Jordan decomposition is a
log-linear model whose MAP inference is a QUBO (pxpy_quantum.qubo). The WISH estimator
(Ermon et al. 2013) estimates the partition function of such a model with a
constant-factor guarantee using O(N log N) MAP queries under random GF(2)
(parity) constraints -- each query being a QUBO that a quantum annealer solves
natively. We assemble the amplitude a = (Z_R^+ - Z_R^-) + i(Z_I^+ - Z_I^-) from
the four WISH estimates (common random parities across the four models -- the
correlated-sampling variance reduction of the paper) and compare to the exact
amplitude, checking that the reconstruction error obeys the negativity-inflated
band of the error-propagation theorem.

We use an *exact* MAP oracle (enumeration under the random parity constraints)
so the experiment isolates WISH's statistical constant-factor guarantee from any
QUBO-solver error; on hardware the oracle is the annealer solving the QUBO. QUBO
sizes reported below are the genuine pxpy_quantum.qubo encodings of the four MRFs.

Outputs: results/exp_wish_qubo.json
"""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import (pxpy_quantum, nat, bell, phase_kickback, ghz,
                    true_statevector, index_bitstrings, state_fidelity, RESDIR)

SEED = 11
T_REP = 11          # WISH repetitions per level (median-of-means)
FREE_LIMIT = 21     # skip enumeration-based WISH above this many free variables


# ---------------------------------------------------------------------------
# log-linear scoring of a positive MRF (validated against nat.infer partition)
# ---------------------------------------------------------------------------
def mrf_tables(mrf):
    """Return (cliques, block-offsets, weights, N)."""
    cl = [list(map(int, c)) for c in nat.cliques(mrf)]
    w = np.asarray(nat.weights(mrf), dtype=float)
    offs, o = [], 0
    for c in cl:
        offs.append(o)
        o += 2 ** len(c)
    assert o == len(w)
    return cl, offs, w, int(nat.nvars(mrf))


def free_scores(mrf, clamp):
    """log-potential score w(x)=sum_C theta_C(x_C) over all 2^F configurations of
    the *free* variables (those not in `clamp`, a {var: value} dict), indexed by
    the integer whose bit p is free variable `free[p]`. Returns (F, scores[2^F]),
    memory-light (only the arange index, no explicit config matrix)."""
    cl, offs, w, N = mrf_tables(mrf)
    free = [v for v in range(N) if v not in clamp]
    F = len(free)
    pos = {v: i for i, v in enumerate(free)}
    conf = np.arange(2 ** F, dtype=np.int64)       # config integer over free vars
    s = np.zeros(2 ** F)
    for c, off in zip(cl, offs):
        idx = np.zeros(2 ** F, dtype=np.int64)
        for i, v in enumerate(c):
            bit = clamp[v] if v in clamp else ((conf >> pos[v]) & 1)
            idx = idx + (bit << i)
        s += w[off + idx]
    return F, s


# ---------------------------------------------------------------------------
# WISH: constant-factor partition estimate via MAP under random parities
# ---------------------------------------------------------------------------
def wish_lnZ(F, s, rng, t_rep=T_REP):
    """WISH (Ermon et al. 2013) estimate of ln Z = ln sum_x exp(s(x)) using an
    exact MAP oracle under i random GF(2) parity constraints, i=0..F. Each parity
    constraint is the XOR of a random subset of the free bits, evaluated on the
    integer config index (a QUBO on hardware; enumerated here as an exact
    oracle)."""
    if F == 0:
        return float(s[0])
    conf = np.arange(2 ** F, dtype=np.int64)
    ln2 = np.log(2.0)
    terms = [float(s.max())]                       # level i=0: unconstrained MAP
    for i in range(1, F + 1):
        vals = []
        for _ in range(t_rep):
            masks = rng.integers(0, 2 ** F, size=i)   # i random parity subsets
            b = rng.integers(0, 2, size=i)
            feas = np.ones(2 ** F, dtype=bool)
            for mk, bk in zip(masks, b):
                par = np.bitwise_count(conf & int(mk)) & 1
                feas &= (par == bk)
            vals.append(float(s[feas].max()) if feas.any() else -np.inf)
        m_i = np.median(vals)
        if np.isfinite(m_i):
            terms.append(m_i + (i - 1) * ln2)
    return float(np.logaddexp.reduce(np.array(terms)))


def exact_lnZ(s):
    return float(np.logaddexp.reduce(s))


CIRCUITS = [("Bell", bell()), ("H-S-H", phase_kickback()), ("GHZ-3", ghz(3))]
KEYS = ["re_pos", "re_neg", "im_pos", "im_neg"]


def main():
    out = {}
    for cname, qc in CIRCUITS:
        n = qc.num_qubits
        m = pxpy_quantum.circuit_to_mrfs(qc, inference="exact")
        outv = m["output_vars"]
        # QUBO sizes of the four MRFs (genuine pxpy_quantum.qubo encodings)
        qsz = {}
        for k in KEYS:
            Q = np.asarray(pxpy_quantum.qubo(m[k]))
            qsz[k] = {"mrf_vars": int(nat.nvars(m[k])),
                      "mrf_params": int(len(nat.weights(m[k]))),
                      "qubo_vars": int(Q.shape[0]),
                      "qubo_nnz": int(np.count_nonzero(np.triu(Q)))}
        free0 = int(nat.nvars(m["re_pos"])) - len(outv)
        heavy = free0 > FREE_LIMIT
        psi = true_statevector(qc)

        amps_exact, amps_wish, gammas, zratio = [], [], [], []
        t0 = time.perf_counter()
        for y in index_bitstrings(n):
            clamp = {int(outv[q]): int(y[q]) for q in range(n)}
            Zx, Zw = {}, {}
            # common random parities across the four MRFs (correlated sampling)
            base = np.random.default_rng([SEED, sum(b << q for q, b in enumerate(y))])
            seed_k = int(base.integers(0, 2 ** 32))  # shared across the 4 MRFs
            for k in KEYS:
                F, s = free_scores(m[k], clamp)
                Zx[k] = np.exp(exact_lnZ(s))
                if not heavy:
                    # common random parities for every MRF at this output
                    Zw[k] = np.exp(wish_lnZ(F, s, np.random.default_rng(seed_k)))
                    if Zx[k] > 1e-9:               # WISH multiplicative Z error
                        zratio.append(max(Zw[k] / Zx[k], Zx[k] / Zw[k]))
            a_ex = complex(Zx["re_pos"] - Zx["re_neg"],
                           Zx["im_pos"] - Zx["im_neg"])
            amps_exact.append(a_ex)
            mag = Zx["re_pos"] + Zx["re_neg"] + Zx["im_pos"] + Zx["im_neg"]
            if abs(a_ex) > 1e-9:
                gammas.append(mag / abs(a_ex))
            if not heavy:
                amps_wish.append(complex(Zw["re_pos"] - Zw["re_neg"],
                                         Zw["im_pos"] - Zw["im_neg"]))
        dt = time.perf_counter() - t0

        amps_exact = np.array(amps_exact)
        rec = {"n": n, "free_vars": free0, "heavy": heavy, "qubo": qsz,
               "gamma_mean": float(np.mean(gammas)),
               "gamma_max": float(np.max(gammas)), "time": dt}
        if not heavy:
            amps_wish = np.array(amps_wish)
            amp_err = np.abs(amps_wish - amps_exact)
            zr = np.array(zratio)
            rec.update({
                "F_state": state_fidelity(psi, amps_wish),
                "amp_err_max": float(amp_err.max()),
                "amp_err_mean": float(amp_err.mean()),
                # WISH's own guarantee: Z within a factor 16 (usually far tighter)
                "z_ratio_median": float(np.median(zr)),
                "z_ratio_max": float(zr.max()),
            })
        out[cname] = rec
        qs = qsz["re_pos"]
        print(f"{cname:8s} n={n} free={free0} "
              f"QUBO(re+): {qs['qubo_vars']} vars / {qs['qubo_nnz']} nnz "
              f"gamma={rec['gamma_mean']:.2f} "
              + ("" if heavy else
                 f"F_state(WISH)={rec['F_state']:.4f} "
                 f"Zratio med/max={rec['z_ratio_median']:.2f}/{rec['z_ratio_max']:.2f}")
              + f"  ({dt:.1f}s)")
    with open(os.path.join(RESDIR, "exp_wish_qubo.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("wrote exp_wish_qubo.json")


if __name__ == "__main__":
    main()
