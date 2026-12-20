"""Negativity of the Hahn-Jordan decomposition.

For each textbook circuit and output, the amplitude is
a = (Z_R^+ - Z_R^-) + i(Z_I^+ - Z_I^-) with the four Z's >= 0. The negativity
    gamma = (Z_R^+ + Z_R^- + Z_I^+ + Z_I^-) / |a|  >= 1
is the factor by which a relative error on the partition functions is
amplified in the amplitude (Theorem on error propagation), and the analogue
of the negativity that controls the cost of quasiprobability sampling. We
report its mean and max over the nonzero output amplitudes.

Outputs: results/exp_negativity.json
"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import (pxpy_quantum, nat, TEXTBOOK,
                    true_statevector, index_bitstrings, RESDIR)

NVARS_LIMIT = 26  # exact-feasible models only


def four_Z(mrfs, y, out):
    def cz(m):
        obs = np.full(int(nat.nvars(m)), -1.0)
        for v, b in zip(out, y):
            obs[v] = float(b)
        return float(np.exp(nat.infer(m, observed=obs, task="partition")))
    return cz(mrfs["re_pos"]), cz(mrfs["re_neg"]), \
        cz(mrfs["im_pos"]), cz(mrfs["im_neg"])


def main():
    res = {}
    for name, qc in TEXTBOOK:
        n = qc.num_qubits
        m = pxpy_quantum.circuit_to_mrfs(qc, inference="exact")
        if int(nat.nvars(m["re_pos"])) > NVARS_LIMIT:
            continue
        out = m["output_vars"]
        gammas = []
        for y in index_bitstrings(n):
            rp, rn, ip, inn = four_Z(m, y, out)
            a = complex(rp - rn, ip - inn)
            mag = rp + rn + ip + inn
            if abs(a) > 1e-9:
                gammas.append(mag / abs(a))
        gammas = np.array(gammas)
        res[name] = {"gamma_mean": float(gammas.mean()),
                     "gamma_max": float(gammas.max()),
                     "n_amps": int(len(gammas))}
        print(f"{name:12s} gamma mean={res[name]['gamma_mean']:.2f} "
              f"max={res[name]['gamma_max']:.2f}")
    with open(os.path.join(RESDIR, "exp_negativity.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
