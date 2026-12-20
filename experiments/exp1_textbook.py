"""Experiment 1: textbook circuits.

For each small textbook circuit we reconstruct the full output state with
(a) exact statevector simulation (ground truth), (b) our MRF method using
several inference engines for the partition functions, and (c) a QPU-style
Born-rule sampling baseline (noiseless finite shots + a depolarizing
density-matrix surrogate). We report classical fidelity of the output
distribution and -- for the phase-aware MRF estimators -- the full state
fidelity.

Outputs: results/exp1.json, paper/figs/exp1_ghz_hist.pdf,
paper/figs/exp1_qft_phase.pdf, and a LaTeX table fragment.
"""
import os
import sys
import json
import time
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from common import (pxpy_quantum, circuit_amplitude, nat, TEXTBOOK,
                    true_statevector, all_bitstrings,
                    index_bitstrings, amp_index, state_fidelity,
                    classical_fidelity, total_variation, probs_from_amps,
                    noisy_probs, FIGDIR, RESDIR)

SEED = 7
BORN_SHOTS = 8192
DEPOL_P = 0.02


def reconstruct_mrf(qc, engine, **kw):
    """Full complex statevector via the four-MRF construction."""
    n = qc.num_qubits
    t0 = time.perf_counter()
    mrfs = pxpy_quantum.circuit_to_mrfs(qc, inference=engine, seed=SEED, **kw)
    amps = np.array([circuit_amplitude(mrfs, b)
                     for b in index_bitstrings(n)], dtype=complex)
    return amps, time.perf_counter() - t0


# the full-enumeration engines (exact, SQM) are limited by the construction's
# treewidth; we skip them above this variable count and report "--"
EXACT_NVARS_LIMIT = 26


# method name -> callable(qc) -> (amps_or_None, probs, seconds, phase_aware)
def methods_for(qc, heavy=False):
    n = qc.num_qubits
    M = {}

    def amp_method(engine, **kw):
        def run():
            amps, dt = reconstruct_mrf(qc, engine, **kw)
            return amps, probs_from_amps(amps), dt, True
        return run

    if not heavy:                       # exact enumeration only when feasible
        M["MRF-Exact"] = amp_method("exact")
        # Chebyshev degree 8, the setting of the paper (pxpy defaults to 16)
        M["MRF-SQM"] = amp_method("sqm", budget=800,
                                  engine_opts={"engine_opt": 8})
    M["MRF-JT"] = amp_method("kikuchi", budget=300)
    M["MRF-Gibbs"] = amp_method("gibbs", budget=20000)
    # clique-block AIS: single-site AIS mixes poorly across the hard parity
    # constraints (it splits the GHZ peaks unevenly); the block kernel resamples
    # each clique's variable group jointly and crosses those constraint basins.
    M["MRF-AIS"] = amp_method("ais_block", budget=256, temperatures=200)

    def born():
        t0 = time.perf_counter()
        p = noisy_probs(qc, p=0.0, shots=BORN_SHOTS, seed=SEED)
        return None, p, time.perf_counter() - t0, False
    M["QPU-Born"] = born

    def depol():
        t0 = time.perf_counter()
        p = noisy_probs(qc, p=DEPOL_P, shots=BORN_SHOTS, seed=SEED)
        return None, p, time.perf_counter() - t0, False
    M["QPU-Depol"] = depol
    return M


METHOD_ORDER = ["MRF-Exact", "MRF-JT", "MRF-SQM", "MRF-Gibbs", "MRF-AIS",
                "QPU-Born", "QPU-Depol"]


def main():
    nat.seed(SEED)
    results = {}
    for cname, qc in TEXTBOOK:
        psi = true_statevector(qc)
        ptrue = np.abs(psi) ** 2
        # decide feasibility of full-enumeration engines from the model size
        probe = pxpy_quantum.circuit_to_mrfs(qc, inference="exact")
        nv = int(nat.nvars(probe["re_pos"]))
        heavy = nv > EXACT_NVARS_LIMIT
        print(f"\n=== {cname}  (n={qc.num_qubits}, MRF vars={nv}"
              f"{', heavy' if heavy else ''}) ===")
        results[cname] = {"n": qc.num_qubits, "nvars": nv, "heavy": heavy}
        M = methods_for(qc, heavy=heavy)
        for mname in METHOD_ORDER:
            if mname not in M:
                results[cname][mname] = {
                    "F_cl": None, "TV": None, "F_state": None, "time": None}
                print(f"  {mname:14s} skipped (treewidth)")
                continue
            amps, p, dt, phase_aware = M[mname]()
            fcl = classical_fidelity(ptrue, p)
            tv = total_variation(ptrue, p)
            fst = state_fidelity(psi, amps) if (phase_aware and amps is not
                                                None) else None
            results[cname][mname] = {
                "F_cl": fcl, "TV": tv, "F_state": fst, "time": dt}
            fst_s = f"{fst:.4f}" if fst is not None else "  -  "
            print(f"  {mname:14s} F_cl={fcl:.4f}  TV={tv:.4f}  "
                  f"F_state={fst_s}  t={dt:6.2f}s")
        # incremental save so a long run never loses completed circuits
        with open(os.path.join(RESDIR, "exp1_partial.json"), "w") as f:
            json.dump(results, f, indent=2)

    with open(os.path.join(RESDIR, "exp1.json"), "w") as f:
        json.dump(results, f, indent=2)

    make_ghz_hist(results)
    make_qft_phase()


def _labels(n):
    return ["".join(str((i >> j) & 1) for j in reversed(range(n)))
            for i in range(2 ** n)]


def make_ghz_hist(results):
    cname = "GHZ-3"
    qc = dict(TEXTBOOK)[cname]
    n = qc.num_qubits
    psi = true_statevector(qc)
    ptrue = np.abs(psi) ** 2
    labels = _labels(n)

    show = ["MRF-JT", "MRF-AIS", "QPU-Born", "QPU-Depol"]
    # recompute probability vectors for plotting
    M = methods_for(qc)
    pvecs = {"True": ptrue}
    for m in show:
        _, p, _, _ = M[m]()
        pvecs[m] = p

    series = ["True"] + show
    x = np.arange(2 ** n)
    w = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(6.6, 2.7))
    colors = ["#222222", "#1f77b4", "#2ca02c", "#d62728", "#9467bd"]
    for i, s in enumerate(series):
        ax.bar(x + (i - (len(series) - 1) / 2) * w, pvecs[s], w,
               label=s, color=colors[i % len(colors)])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0, fontsize=8)
    ax.set_ylabel("probability")
    ax.set_xlabel("output bitstring")
    ax.legend(ncol=5, fontsize=7, loc="upper center",
              frameon=False, columnspacing=1.0)
    ax.set_ylim(0, 0.62)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "exp1_ghz_hist.pdf"))
    plt.close(fig)
    print("wrote exp1_ghz_hist.pdf")


def make_qft_phase():
    """Show that the MRF method recovers complex amplitudes (phases), which a
    Born-rule sampler cannot. The non-Clifford RX-RY-CZ-T circuit has a
    genuinely complex output at low treewidth, so exact four-MRF inference is
    machine-precise."""
    qc = dict(TEXTBOOK)["RX-RY-CZ-T"]
    n = qc.num_qubits
    psi = true_statevector(qc)
    mrfs = pxpy_quantum.circuit_to_mrfs(qc, inference="exact", seed=SEED)
    amps = np.array([circuit_amplitude(mrfs, b)
                     for b in index_bitstrings(n)], dtype=complex)
    labels = _labels(n)
    x = np.arange(2 ** n)
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
    ax[0].bar(x - 0.2, psi.real, 0.4, label="true", color="#222222")
    ax[0].bar(x + 0.2, amps.real, 0.4, label="MRF", color="#1f77b4")
    ax[0].set_title(r"$\mathrm{Re}\,\langle y|U|x\rangle$", fontsize=9)
    ax[1].bar(x - 0.2, psi.imag, 0.4, label="true", color="#222222")
    ax[1].bar(x + 0.2, amps.imag, 0.4, label="MRF", color="#1f77b4")
    ax[1].set_title(r"$\mathrm{Im}\,\langle y|U|x\rangle$", fontsize=9)
    for a in ax:
        a.set_xticks(x); a.set_xticklabels(labels, rotation=90, fontsize=7)
        a.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "exp1_qft_phase.pdf"))
    plt.close(fig)
    print("wrote exp1_qft_phase.pdf  max|amp err|=%.2e"
          % np.max(np.abs(psi - amps)))


if __name__ == "__main__":
    main()
