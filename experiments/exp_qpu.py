"""Run the 5 textbook circuits on IBM QPUs and compute the classical
(Bhattacharyya) fidelity of the measured output distribution against the exact
distribution -- the only fidelity observable on hardware (the complex-state
fidelity of Table tab:state is not). One SamplerV2 job per backend.

Credentials are read at runtime, never hardcoded:
  * API token  <- apikey.json["apikey"]  (in the repo root; git-ignored)
  * instance   <- env var IBM_QUANTUM_CRN, or apikey.json["instance"]
Choose backends with env var IBM_QPU_BACKENDS (comma-separated); default is the
two least-busy real (non-simulator) devices in the instance.

Outputs: results/exp_qpu.json
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import TEXTBOOK, true_statevector, classical_fidelity, total_variation
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

HERE = os.path.dirname(__file__)
REPO = os.path.join(HERE, "..")
RESDIR = os.path.join(REPO, "results")
SHOTS = 8192

def exact_probs(qc):
    return np.abs(true_statevector(qc)) ** 2      # index i = sum b_j 2^j (qubit 0 LSB)

def counts_to_probs(counts, n):
    q = np.zeros(2 ** n)
    for key, c in counts.items():
        q[int(key, 2)] += c                       # qiskit key c_{n-1}..c_0 -> index
    return q / q.sum()

def get_service():
    cfg = json.load(open(os.path.join(REPO, "apikey.json")))
    token = cfg["apikey"]
    instance = os.environ.get("IBM_QUANTUM_CRN") or cfg.get("instance")
    if not instance:
        sys.exit("set IBM_QUANTUM_CRN (the IBM Cloud CRN) or add 'instance' to apikey.json")
    return QiskitRuntimeService(channel="ibm_quantum_platform", token=token, instance=instance)

def pick_backends(svc):
    env = os.environ.get("IBM_QPU_BACKENDS")
    if env:
        return [b.strip() for b in env.split(",")]
    real = [b for b in svc.backends(simulator=False, operational=True)]
    real.sort(key=lambda b: b.status().pending_jobs)
    return [b.name for b in real[:2]]

def main():
    svc = get_service()
    backends = pick_backends(svc)
    print("backends:", backends, flush=True)

    circ, pexact = [], {}
    for name, qc in TEXTBOOK:
        m = qc.copy(); m.measure_all()
        circ.append((name, m)); pexact[name] = exact_probs(qc)

    out = {"shots": SHOTS, "backends": {}}
    for bname in backends:
        backend = svc.backend(bname)
        pm = generate_preset_pass_manager(optimization_level=3, backend=backend,
                                          seed_transpiler=7)
        isa = [pm.run(m) for _, m in circ]
        job = SamplerV2(mode=backend).run(isa, shots=SHOTS)
        print(f"[{bname}] submitted job {job.job_id()}", flush=True)
        t0 = time.time(); res = job.result(); dt = time.time() - t0
        print(f"[{bname}] done in {dt:.0f}s", flush=True)
        rows = {}
        for k, (name, m) in enumerate(circ):
            q = counts_to_probs(res[k].data.meas.get_counts(), m.num_qubits)
            rows[name] = {"nq": m.num_qubits,
                          "F_cl": classical_fidelity(pexact[name], q),
                          "TV": total_variation(pexact[name], q),
                          "n_outcomes": int((q > 0).sum())}
            print(f"    {name:12s} F_cl={rows[name]['F_cl']:.4f}  "
                  f"TV={rows[name]['TV']:.4f}", flush=True)
        out["backends"][bname] = {"job_id": job.job_id(), "runtime_s": dt,
                                  "num_qubits": backend.num_qubits, "results": rows}
        json.dump(out, open(os.path.join(RESDIR, "exp_qpu.json"), "w"), indent=2)
    print("wrote exp_qpu.json")

if __name__ == "__main__":
    main()
