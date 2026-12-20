"""Additional analyses (App. D, App. F of the technical appendix).

A  matched contraction: the four positive MRFs (one shared real contraction,
   hj_ve.HJContractor) vs. direct complex tensor contraction of the SAME
   QAOA light-cone circuits with the SAME min-degree variable-elimination
   routine. Reports elimination width, contraction time, and agreement.
B  common random numbers: covariance of the paired AIS estimates Z+ and Z-
   and the variance of their difference, CRN (one seed for all four models)
   vs. independent seeds.
C  unnormalized amplitude errors |a_hat - a| of the textbook reconstructions
   (exact, JT, Gibbs, AIS; same engine settings as Table 2).

Usage: python exp_extra.py [A] [B] [C]   (default: all)
Outputs: results/exp_extra_{A,B,C}.json
A needs up to 40 GB of memory per light cone (wider cones are recorded as skipped).
"""
import os
import sys
import json
import time
import multiprocessing as mp
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import (pxpy_quantum, circuit_amplitude, nat, TEXTBOOK,
                    true_statevector, index_bitstrings, RESDIR)

LET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
SEED = 7
N_WORKERS = 16
A_WIDTH_CAP = 29  # skip wider cones (memory)
A_MEM_CAP = 40 << 30  # address-space cap per A job; exceeding it -> "oom"


# ----------------------------------------------------------------------
# A: matched contraction
# ----------------------------------------------------------------------
def complex_network(qc):
    """Direct complex tensor network of Prop. 1: one variable per wire value,
    one complex factor per gate (its matrix elements). Returns (factors,
    input_vars, output_vars)."""
    from qiskit.quantum_info import Operator
    cur = list(range(qc.num_qubits))
    inp = list(cur)
    nxt = qc.num_qubits
    F = []
    for ins in qc.data:
        qs = [qc.find_bit(q).index for q in ins.qubits]
        U = Operator(ins.operation).data
        k = len(qs)
        new = list(range(nxt, nxt + k)); nxt += k
        # qiskit little-endian: row index = sum_i out_i 2^i over qs order
        T = U.reshape([2] * (2 * k))          # axes: out_{k-1..0}, in_{k-1..0}
        vars_ = [new[i] for i in reversed(range(k))] + \
                [cur[qs[i]] for i in reversed(range(k))]
        F.append((vars_, T))
        for i, q in enumerate(qs):
            cur[q] = new[i]
    return F, inp, cur


def _clamp(F, clamp):
    G = []
    for c, T in F:
        if any(v in clamp for v in c):
            sl = tuple(clamp[v] if v in clamp else slice(None) for v in c)
            T = T[sl]
            c = [v for v in c if v not in clamp]
        G.append((list(c), T))
    return G


def elim_width_sets(Fs):
    """Min-degree elimination width (largest frontier incl. the eliminated
    variable) of a list of variable sets."""
    Fs = [set(f) for f in Fs if f]
    rem = set().union(*Fs) if Fs else set()
    w = 0
    while rem:
        v = min(rem, key=lambda v: len(set().union(*[f for f in Fs if v in f]) - {v}))
        inv = [f for f in Fs if v in f]
        Fs = [f for f in Fs if v not in f]
        u = set().union(*inv) if inv else {v}
        w = max(w, len(u)); Fs.append(u - {v}); rem.discard(v)
    return w


def ve_scalar(F, dtype):
    """Min-degree sum-product elimination to a scalar (same routine as
    hj_ve._ve, generic dtype)."""
    F = [[list(c), np.asarray(T, dtype=dtype)] for c, T in F]
    rem = set().union(*[set(c) for c, _ in F])

    def deg(v):
        u = set()
        for c, _ in F:
            if v in c:
                u |= set(c)
        return len(u) - 1
    while rem:
        v = min(rem, key=deg)
        rem.discard(v)
        inv = [f for f in F if v in f[0]]
        F = [f for f in F if v not in f[0]]
        union = []
        for c, _ in inv:
            for x in c:
                if x not in union:
                    union.append(x)
        let = {x: LET[i] for i, x in enumerate(union)}
        sub = ",".join("".join(let[x] for x in c) for c, _ in inv)
        prod = np.einsum(sub + "->" + "".join(let[x] for x in union),
                         *[a for _, a in inv], optimize=True)
        F.append([[x for x in union if x != v], prod.sum(axis=union.index(v))])
    out = dtype(1)
    for _, a in F:
        out *= a if np.ndim(a) == 0 else a.sum()
    return out


def _a_job(args):
    p, gam, bet, (a, b) = args
    import networkx as nx
    from exp_qaoa import zz_circuit, elim_width, WIDTH_CAP, SEED as QSEED
    from hj_ve import HJContractor
    G = nx.random_regular_graph(3, 100, seed=QSEED)
    qc = zz_circuit(G, a, b, gam, bet, p)
    k = qc.num_qubits
    w_hj = elim_width(qc)
    F, inp, out = complex_network(qc)
    clamp = {v: 0 for v in inp + out}
    Fc = _clamp(F, clamp)
    w_c = elim_width_sets([c for c, _ in Fc])
    rec = {"p": p, "edge": [a, b], "qubits": k, "width_hj": w_hj,
           "width_complex": w_c, "gates": len(qc.data)}
    if w_hj > min(WIDTH_CAP, A_WIDTH_CAP):
        rec["skipped"] = True
        return rec
    t0 = time.perf_counter(); hc = HJContractor(qc); t_build = time.perf_counter() - t0
    t0 = time.perf_counter(); z_hj = hc.amplitude([0] * k).real
    t_hj = time.perf_counter() - t0
    t0 = time.perf_counter(); z_c = ve_scalar(Fc, np.complex128)
    t_c = time.perf_counter() - t0
    rec.update({"t_build_hj": t_build, "t_contract_hj": t_hj,
                "t_contract_complex": t_c, "zz_hj": z_hj,
                "zz_complex": float(np.real(z_c)), "zz_complex_imag": float(np.imag(z_c)),
                "abs_diff": abs(z_hj - float(np.real(z_c))), "skipped": False})
    if k <= 20:
        from qiskit.quantum_info import Statevector
        sv = Statevector.from_instruction(qc).data
        rec["zz_true"] = float(np.real(sv[0]))
        rec["err_hj"] = abs(z_hj - rec["zz_true"])
        rec["err_complex"] = abs(float(np.real(z_c)) - rec["zz_true"])
    return rec


def _a_worker(job, q):
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (A_MEM_CAP, A_MEM_CAP))
    try:
        q.put(_a_job(job))
    except MemoryError:
        q.put({"p": job[0], "edge": list(job[3]), "skipped": True, "oom": True})


def _run_isolated(ctx, job):
    """Run one A job in its own process. A pool would hang for good if the
    kernel killed a worker; here a dead process is recorded and skipped."""
    q = ctx.Queue()
    pr = ctx.Process(target=_a_worker, args=(job, q))
    pr.start()
    rec = None
    while rec is None and (pr.is_alive() or not q.empty()):
        try:
            rec = q.get(timeout=5)
        except Exception:
            pass
    pr.join(10)
    if pr.is_alive():
        pr.kill()
    if rec is None:
        rec = {"p": job[0], "edge": list(job[3]), "skipped": True,
               "crashed": True, "exitcode": pr.exitcode}
    return rec


def part_A():
    import networkx as nx
    from exp_qaoa import SEED as QSEED
    runs = json.load(open(os.path.join(RESDIR, "exp_qaoa.json")))["runs"]
    G = nx.random_regular_graph(3, 100, seed=QSEED)
    E = list(G.edges()); edges = E[::max(1, len(E) // 24)]
    # sanity check of the complex network on a textbook circuit
    for cname, qc in TEXTBOOK:
        psi = true_statevector(qc)
        F, inp, out = complex_network(qc)
        for i, y in enumerate(index_bitstrings(qc.num_qubits)):
            cl = {v: 0 for v in inp}; cl.update({out[q]: int(y[q]) for q in range(len(y))})
            z = ve_scalar(_clamp(F, cl), np.complex128)
            assert abs(z - psi[i]) < 1e-10, (cname, y, z, psi[i])
    print("complex network validated on textbook circuits")
    jobs = [(r["p"], r["gamma"], r["beta"], e) for r in runs if r["p"] <= 2
            for e in edges]
    ctx = mp.get_context("spawn")
    recs = []
    for job in jobs:  # one process per job, sequential (wide cones need tens of GB)
        rec = _run_isolated(ctx, job)
        recs.append(rec)
        print(job[0], job[3], {k: rec.get(k) for k in
              ("width_hj", "width_complex", "skipped", "oom", "crashed")}, flush=True)
    summ = {}
    for p in (1, 2):
        P = [r for r in recs if r["p"] == p]
        R = [r for r in P if not r["skipped"]]
        W = [r for r in P if r.get("width_hj") is not None]
        ratio = [r["t_contract_hj"] / r["t_contract_complex"] for r in R]
        summ[p] = {
            "edges_sampled": len(P), "edges_contracted": len(R),
            "edges_skipped_width": sum(r["skipped"] for r in W),
            "edges_out_of_memory": sum(bool(r.get("oom")) for r in P),
            "edges_crashed": sum(bool(r.get("crashed")) for r in P),
            "width_hj": [min(r["width_hj"] for r in W), max(r["width_hj"] for r in W)],
            "width_complex": [min(r["width_complex"] for r in W), max(r["width_complex"] for r in W)],
            "time_ratio": [float(np.min(ratio)), float(np.median(ratio)), float(np.max(ratio))],
            "abs_diff": [min(r["abs_diff"] for r in R), max(r["abs_diff"] for r in R)],
            "err_hj_max": max([r["err_hj"] for r in R if "err_hj" in r], default=None),
            "err_complex_max": max([r["err_complex"] for r in R if "err_complex" in r], default=None),
            "n_with_truth": sum("err_hj" in r for r in R)}
        print(f"p={p}: {summ[p]}")
    json.dump({"records": recs, "summary": summ},
              open(os.path.join(RESDIR, "exp_extra_A.json"), "w"), indent=2)


# ----------------------------------------------------------------------
# B: common random numbers
# ----------------------------------------------------------------------
KEYS = ("re_pos", "re_neg", "im_pos", "im_neg")


def _cond_Z(model, out, y):
    obs = np.full(int(nat.nvars(model)), -1.0)
    for v, b in zip(out, y):
        obs[v] = float(b)
    return float(np.exp(nat.infer(model, observed=obs, task="partition")))


def _four_Z(qc, seeds, **kw):
    """Four AIS partition functions per output; seeds = one per model."""
    if len(set(seeds)) == 1:
        m = pxpy_quantum.circuit_to_mrfs(qc, seed=seeds[0], **kw)
        models = {k: m[k] for k in KEYS}; out = m["output_vars"]
    else:
        models = {}
        for k, s in zip(KEYS, seeds):
            m = pxpy_quantum.circuit_to_mrfs(qc, seed=s, **kw)
            models[k] = m[k]; out = m["output_vars"]
    n = qc.num_qubits
    return np.array([[_cond_Z(models[k], out, y) for k in KEYS]
                     for y in index_bitstrings(n)])


def _b_job(args):
    cname, mode, r = args
    from qiskit import QuantumCircuit
    qc = dict(B_CIRCUITS())[cname]
    seeds = [1000 + r] * 4 if mode == "crn" else [1000 + r + 7919 * i for i in range(4)]
    return cname, mode, r, _four_Z(qc, seeds, inference="ais_block",
                                   budget=256, temperatures=200).tolist()


def B_CIRCUITS():
    from qiskit import QuantumCircuit
    hrzh = QuantumCircuit(1); hrzh.h(0); hrzh.rz(np.pi / 3, 0); hrzh.h(0)
    return list(TEXTBOOK) + [("H-Rz-H", hrzh)]


R_B = 32


def part_B():
    names = [c for c, _ in B_CIRCUITS() if c != "QFT-3"]
    exact = {}
    for c in names:
        qc = dict(B_CIRCUITS())[c]
        m = pxpy_quantum.circuit_to_mrfs(qc, inference="exact")
        exact[c] = np.array([[_cond_Z(m[k], m["output_vars"], y) for k in KEYS]
                             for y in index_bitstrings(qc.num_qubits)])
    jobs = [(c, mode, r) for c in names for mode in ("crn", "ind") for r in range(R_B)]
    ctx = mp.get_context("spawn")
    with ctx.Pool(N_WORKERS) as pool:
        out = pool.map(_b_job, jobs)
    res = {}
    for c in names:
        Zx = exact[c]
        D = {mode: np.array([z for (cc, mm, r, z) in out if cc == c and mm == mode])
             for mode in ("crn", "ind")}           # runs x outputs x 4
        rows = []
        for j in range(Zx.shape[0]):
            for ch, (ip, im) in (("re", (0, 1)), ("im", (2, 3))):
                zp, zm = Zx[j, ip], Zx[j, im]
                if min(zp, zm) < 1e-6:              # no cancellation in channel
                    continue
                X = D["crn"][:, j]; Y = D["ind"][:, j]
                cov = float(np.cov(X[:, ip], X[:, im])[0, 1])
                corr = float(np.corrcoef(X[:, ip], X[:, im])[0, 1])
                v_crn = float(np.var(X[:, ip] - X[:, im], ddof=1))
                v_ind = float(np.var(Y[:, ip] - Y[:, im], ddof=1))
                rows.append({"output": j, "channel": ch, "Zp": zp, "Zm": zm,
                             "cov_crn": cov, "corr_crn": corr,
                             "var_diff_crn": v_crn, "var_diff_ind": v_ind,
                             "var_reduction": v_ind / max(v_crn, 1e-300)})
        res[c] = rows
        for row in rows:
            print(c, row["output"], row["channel"],
                  f"corr={row['corr_crn']:.3f} var_ind/var_crn={row['var_reduction']:.2f}")
        if not rows:
            print(c, "no channel with cancellation (Z- ~ 0 everywhere)")
    json.dump({"R": R_B, "results": res},
              open(os.path.join(RESDIR, "exp_extra_B.json"), "w"), indent=2)


# ----------------------------------------------------------------------
# C: unnormalized amplitude errors
# ----------------------------------------------------------------------
ENGINES = {"MRF-Exact": ("exact", {}),
           "MRF-JT": ("kikuchi", {"budget": 300}),
           "MRF-Gibbs": ("gibbs", {"budget": 20000}),
           "MRF-AIS": ("ais_block", {"budget": 256, "temperatures": 200})}


def _c_job(args):
    cname, ename = args
    qc = dict(TEXTBOOK)[cname]
    eng, kw = ENGINES[ename]
    probe = pxpy_quantum.circuit_to_mrfs(qc, inference="exact")
    if ename == "MRF-Exact" and int(nat.nvars(probe["re_pos"])) > 26:
        return cname, ename, None
    nat.seed(SEED)
    m = pxpy_quantum.circuit_to_mrfs(qc, inference=eng, seed=SEED, **kw)
    amps = np.array([circuit_amplitude(m, y)
                     for y in index_bitstrings(qc.num_qubits)])
    psi = true_statevector(qc)
    err = np.abs(amps - psi)
    return cname, ename, {"max_abs_err": float(err.max()),
                          "mean_abs_err": float(err.mean()),
                          "norm": float(np.linalg.norm(amps))}


def part_C():
    jobs = [(c, e) for c, _ in TEXTBOOK for e in ENGINES]
    ctx = mp.get_context("spawn")
    with ctx.Pool(N_WORKERS) as pool:
        out = pool.map(_c_job, jobs)
    res = {}
    for c, e, r in out:
        res.setdefault(c, {})[e] = r
    csqm = json.load(open(os.path.join(RESDIR, "exp_csqm.json")))
    for c in res:
        if c in csqm:
            res[c]["MRF-SQM (constraint-aware)"] = {"max_abs_err": csqm[c]["max_err"]}
    for c, d in res.items():
        print(c, {e: (None if r is None else f"{r['max_abs_err']:.1e}") for e, r in d.items()})
    json.dump(res, open(os.path.join(RESDIR, "exp_extra_C.json"), "w"), indent=2)


if __name__ == "__main__":
    parts = sys.argv[1:] or ["A", "B", "C"]
    for P in parts:
        {"A": part_A, "B": part_B, "C": part_C}[P]()
