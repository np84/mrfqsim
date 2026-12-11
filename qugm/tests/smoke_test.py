"""Sanity check for the qugm build (~10 s).

Verifies the circuit -> four-positive-MRF reduction, exact amplitudes via the
've' variable-elimination engine, the QUBO reduction, and the availability of
the sampling engines used in the paper.

Run:  python3 tests/smoke_test.py   (from the qugm/ directory, after
      `python3 setup.py build_ext --inplace`)
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import qugm
import qugm_native as nat

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

nat.seed(7)

# GHZ-3: exact amplitudes through the four positive MRFs (VE engine)
qc = QuantumCircuit(3)
qc.h(0); qc.cx(0, 1); qc.cx(1, 2)
m = qugm.circuit_to_mrfs(qc, inference="ve", seed=7)
t = 2 ** -0.5
assert abs(qugm.circuit_amplitude(m, [0, 0, 0]) - t) < 1e-12
assert abs(qugm.circuit_amplitude(m, [1, 1, 1]) - t) < 1e-12
assert abs(qugm.circuit_amplitude(m, [1, 0, 0])) < 1e-12
print("four-MRF reduction + VE amplitudes: ok")

# non-Clifford circuit vs the state vector (phases included)
qc2 = QuantumCircuit(2)
qc2.rx(0.7, 0); qc2.ry(1.3, 1); qc2.cz(0, 1); qc2.t(0)
sv = Statevector(qc2).data
m2 = qugm.circuit_to_mrfs(qc2, inference="ve")
for i in range(4):
    bits = [(i >> q) & 1 for q in range(2)]
    assert abs(qugm.circuit_amplitude(m2, bits) - sv[i]) < 1e-12, bits
print("non-Clifford amplitudes match the state vector: ok")

# QUBO reduction of a positive MRF (App. C)
Q = np.asarray(qugm.qubo(m2["re_pos"]))
assert Q.ndim == 2 and Q.shape[0] == Q.shape[1] and Q.shape[0] > 0
print("MAP-as-QUBO reduction: ok (%d one-hot variables)" % Q.shape[0])

# sampling engines used in the paper construct and run
for eng, kw in [("gibbs", {"budget": 2000}),
                ("ais_block", {"budget": 32, "temperatures": 50}),
                ("kikuchi", {"budget": 100})]:
    m3 = qugm.circuit_to_mrfs(qc, inference=eng, seed=7, **kw)
    a = qugm.circuit_amplitude(m3, [0, 0, 0])
    assert np.isfinite(a.real) and np.isfinite(a.imag), eng
print("engines gibbs/ais_block/kikuchi: ok")

# constraint-aware SQM module
from qugm import constrained_sqm  # noqa: F401
print("constrained_sqm import: ok")

print("all smoke tests passed")
