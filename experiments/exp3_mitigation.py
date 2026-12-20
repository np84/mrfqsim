"""Experiment 3: zero-noise extrapolation (ZNE) for the approximate-inference
pipeline.

The four-MRF construction replaces exact-zero gate entries by a finite
log-domain stand-in; the leakage eps = e^{zero_weight} is a *classical,
controllable* perturbation of the model parameters, and every amplitude is
an analytic (polynomial) function of eps. That makes eps a valid ZNE dial:
amplify the perturbation to c*eps0 (c = 1,2,3,4), re-run the SAME inference
engine at every level, fit a polynomial in c, and read off c = 0.

Two pipelines are mitigated:
  - sampling (clique-block AIS): the genuinely approximate pipeline. Each
    level is averaged over R seeded runs; common random numbers correlate
    the statistical error across levels, so the fit isolates the systematic
    (dial-coupled) bias. Order-2 fit (variance-robust).
  - exact contraction: pure deterministic bias; order-3 fit.

Negative control (reported alongside): shortening the AIS annealing schedule
(temperatures K0/c) is NOT a valid dial. The induced error is
variance-dominated (bias-to-noise <~ 1), and Richardson extrapolation
*amplifies* it. ZNE removes smooth systematic bias, never variance.

Outputs: results/exp3.json, paper/figs/exp3_zne.pdf.
"""
import os
import sys
import json
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from common import (pxpy_quantum, circuit_amplitude, nat, TEXTBOOK,
                    true_statevector, all_bitstrings,
                    FIGDIR, RESDIR)

EPS0 = 2.0 ** -5            # native leakage rate
FACTORS = np.array([1.0, 2.0, 3.0, 4.0])   # ZNE noise-scaling factors
K0 = 200                    # AIS annealing-schedule length (temperatures)
BUDGET = 256                # AIS chains
R = 48                      # seeded AIS runs per noise level
R_SCHED = 32                # runs for the schedule-dial negative control
ORDER_AIS = 2               # fit order, sampling pipeline
ORDER_EXACT = 3             # fit order, exact pipeline
CIRCUITS = ["Bell", "GHZ-3", "H-S-H"]


def amps(qc, eps, engine, seed=None, **kw):
    """Reconstructed amplitude vector at leakage eps with the given engine."""
    zw = float(np.log(eps))           # zero_weight is a natural log
    if seed is not None:
        nat.seed(seed)
        kw["seed"] = seed
    mrfs = pxpy_quantum.circuit_to_mrfs(qc, inference=engine, zero_weight=zw, **kw)
    n = qc.num_qubits
    return np.array([circuit_amplitude(mrfs, list(y))
                     for y in all_bitstrings(n)], dtype=complex)


def extrapolate(means, order):
    """Per-amplitude polynomial fit over the noise factors, value at c=0."""
    ext = np.empty(means.shape[1], dtype=complex)
    for j in range(means.shape[1]):
        cr = np.polyfit(FACTORS, means[:, j].real, order)
        ci = np.polyfit(FACTORS, means[:, j].imag, order)
        ext[j] = complex(np.polyval(cr, 0.0), np.polyval(ci, 0.0))
    return ext


def reference(qc):
    n = qc.num_qubits
    sv = true_statevector(qc)
    return np.array([sv[sum(b << j for j, b in enumerate(y))]
                     for y in all_bitstrings(n)], dtype=complex)


def leakage_zne(qc, ref):
    """AIS and exact pipelines under the leakage dial."""
    runs = {c: np.array([amps(qc, c * EPS0, "ais_block", seed=s,
                              budget=BUDGET, temperatures=K0)
                         for s in range(R)]) for c in FACTORS}
    m_ais = np.stack([runs[c].mean(axis=0) for c in FACTORS])
    sem = {f"{c:.0f}": float(np.mean(runs[c].std(axis=0) / np.sqrt(R)))
           for c in FACTORS}
    m_ex = np.stack([amps(qc, c * EPS0, "exact") for c in FACTORS])
    res = {
        "ais_native": float(np.mean(np.abs(m_ais[0] - ref))),
        "ais_zne": float(np.mean(np.abs(extrapolate(m_ais, ORDER_AIS) - ref))),
        "ais_sem": sem,
        "exact_native": float(np.mean(np.abs(m_ex[0] - ref))),
        "exact_zne": float(np.mean(np.abs(extrapolate(m_ex, ORDER_EXACT) - ref))),
    }
    res["ais_improvement"] = res["ais_native"] / max(res["ais_zne"], 1e-18)
    res["exact_improvement"] = res["exact_native"] / max(res["exact_zne"], 1e-18)
    return res, runs, m_ais


def schedule_control(qc, ref):
    """Negative control: schedule length K0/c as (invalid) dial. Run at the
    library's default (negligible) leakage, so the only error is the
    sampler's own; that error is variance-dominated, not a smooth bias."""
    stats, means = {}, []
    for c in FACTORS:
        K = max(4, round(K0 / c))
        runs = np.array([amps(qc, np.exp(-46.0), "ais_block",
                              seed=1000 * int(c) + s,
                              budget=BUDGET, temperatures=K)
                         for s in range(R_SCHED)])
        mean = runs.mean(axis=0)
        means.append(mean)
        stats[f"{c:.0f}"] = {
            "bias": float(np.mean(np.abs(mean - ref))),
            "sem": float(np.mean(runs.std(axis=0) / np.sqrt(R_SCHED)))}
    means = np.stack(means)
    native = float(np.mean(np.abs(means[0] - ref)))
    zne = float(np.mean(np.abs(extrapolate(means, ORDER_AIS) - ref)))
    return {"stats": stats, "native": native, "zne": zne,
            "degradation": zne / max(native, 1e-18)}


def figure(runs, ref):
    """Panel (c): AIS estimates of the dominant Bell amplitude vs c, with
    s.e.m. error bars, order-2 fit, and the c=0 extrapolation."""
    j = 0                                   # amplitude <00|U|00>
    cs = FACTORS
    m = np.array([runs[c][:, j].real.mean() for c in cs])
    e = np.array([runs[c][:, j].real.std() / np.sqrt(R) for c in cs])
    cr = np.polyfit(cs, m, ORDER_AIS)
    xx = np.linspace(0, cs.max() * 1.05, 60)
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    ax.errorbar(cs, m, yerr=e, fmt="o", ms=6, color="#d62728", capsize=3,
                label="AIS estimate", zorder=3)
    ax.plot(xx, np.polyval(cr, xx), "--", color="#1f77b4", label="fit")
    ax.plot(0, np.polyval(cr, 0.0), "*", ms=15, color="#2ca02c",
            label="ZNE", zorder=4)
    ax.axhline(ref[j].real, color="#222222", lw=0.9, label="true")
    ax.set_xlabel(r"noise factor $c$  ($\varepsilon=c\,\varepsilon_0$)")
    ax.set_ylabel(r"$\mathrm{Re}\,\langle 00|U|00\rangle$")
    ax.set_title("(c) zero-noise extrapolation, AIS on Bell", fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "exp3_zne.pdf"))
    plt.close(fig)
    print("wrote exp3_zne.pdf")


def main():
    res = {"eps0": EPS0, "factors": FACTORS.tolist(), "K0": K0,
           "budget": BUDGET, "R": R, "R_sched": R_SCHED,
           "order_ais": ORDER_AIS, "order_exact": ORDER_EXACT}
    bell_runs = None
    for cname in CIRCUITS:
        qc = dict(TEXTBOOK)[cname]
        ref = reference(qc)
        lz, runs, _ = leakage_zne(qc, ref)
        sc = schedule_control(qc, ref)
        res[cname] = {"leakage": lz, "schedule_control": sc}
        if cname == "Bell":
            bell_runs, bell_ref = runs, ref
        print(f"{cname}: AIS  native={lz['ais_native']:.3e} -> "
              f"ZNE={lz['ais_zne']:.3e}  ({lz['ais_improvement']:.2f}x)")
        print(f"{cname}: exact native={lz['exact_native']:.3e} -> "
              f"ZNE={lz['exact_zne']:.3e}  ({lz['exact_improvement']:.2f}x)")
        print(f"{cname}: schedule control: ZNE/native = "
              f"{sc['degradation']:.1f}x (worse)\n")
    with open(os.path.join(RESDIR, "exp3.json"), "w") as f:
        json.dump(res, f, indent=2)
    figure(bell_runs, bell_ref)
    print("done")


if __name__ == "__main__":
    main()
