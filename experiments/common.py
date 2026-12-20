"""Shared utilities for the qsim-MRF experiments.

Imports the graphical-model library (pxpy with its add-on pxpy-quantum, both
on PyPI) and defines the textbook circuits, the ground-truth statevector,
fidelity metrics, and a noisy "hardware surrogate" built only from
qiskit.quantum_info (no Aer needed).
"""
import os
import itertools
import numpy as np

import pxpy
import pxpy_quantum
from qiskit import QuantumCircuit
from qiskit.quantum_info import (
    Statevector, DensityMatrix, Kraus, Operator)

nat = pxpy.nat          # the native core: models and inference engines

FIGDIR = os.path.join(os.path.dirname(__file__), "..", "figures")
RESDIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(FIGDIR, exist_ok=True)
os.makedirs(RESDIR, exist_ok=True)


# ----------------------------------------------------------------------
# library interface
# ----------------------------------------------------------------------
def circuit_amplitude(mrfs, y):
    """<y|U|x> from the four positive MRFs (Eq. 4): each partition function
    is taken by the models' engine with only the output variables observed.
    pxpy-quantum can first fix what follows from y through the zero factors
    (constraint propagation, its default); the paper evaluates the engines on
    the unreduced models, so that step is turned off here."""
    return pxpy_quantum.circuit_amplitude(mrfs, y, propagate=False)


# ----------------------------------------------------------------------
# textbook circuits
# ----------------------------------------------------------------------
def bell():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc


def ghz(n=3):
    qc = QuantumCircuit(n)
    qc.h(0)
    for q in range(n - 1):
        qc.cx(q, q + 1)
    return qc


def phase_kickback():
    # H - S - H : produces a genuinely complex intermediate, real output
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.s(0)
    qc.h(0)
    return qc


def qft(n=3):
    qc = QuantumCircuit(n)
    for j in range(n):
        qc.h(j)
        for k in range(j + 1, n):
            qc.cp(np.pi / 2 ** (k - j), k, j)
    for j in range(n // 2):
        qc.swap(j, n - 1 - j)
    return qc


def w_like():
    # small non-stabilizer circuit with T gates and entanglement
    qc = QuantumCircuit(2)
    qc.rx(0.7, 0)
    qc.ry(1.3, 1)
    qc.cz(0, 1)
    qc.t(0)
    return qc


TEXTBOOK = [
    ("Bell", bell()),
    ("GHZ-3", ghz(3)),
    ("H-S-H", phase_kickback()),
    ("QFT-3", qft(3)),
    ("RX-RY-CZ-T", w_like()),
]


# ----------------------------------------------------------------------
# ground truth + metrics
# ----------------------------------------------------------------------
def true_statevector(qc, input_state=None):
    n = qc.num_qubits
    init = Statevector.from_label(
        "".join(str(b) for b in reversed(input_state or [0] * n)))
    sv = init.evolve(qc)
    # index by sum b_j 2^j (qubit 0 = LSB), matching circuit_amplitude
    return np.array([sv.data[i] for i in range(2 ** n)])


def all_bitstrings(n):
    return [list(b) for b in itertools.product([0, 1], repeat=n)]


def index_bitstrings(n):
    """Bit lists in statevector-index order: entry i has qubit j bit
    (i>>j)&1, so amps[i] aligns with the qiskit statevector index i."""
    return [[(i >> j) & 1 for j in range(n)] for i in range(2 ** n)]


def amp_index(bits):
    return sum(b << j for j, b in enumerate(bits))


def state_fidelity(psi_true, psi_est):
    """|<psi_true|psi_est>|^2 with both vectors L2-normalized."""
    a = psi_true / (np.linalg.norm(psi_true) + 1e-300)
    b = psi_est / (np.linalg.norm(psi_est) + 1e-300)
    return float(np.abs(np.vdot(a, b)) ** 2)


def classical_fidelity(p, q):
    """(sum sqrt(p q))^2 between two probability vectors (Bhattacharyya)."""
    p = np.clip(np.real(p), 0, None)
    q = np.clip(np.real(q), 0, None)
    p = p / (p.sum() + 1e-300)
    q = q / (q.sum() + 1e-300)
    return float(np.sum(np.sqrt(p * q)) ** 2)


def total_variation(p, q):
    p = np.clip(np.real(p), 0, None); p = p / (p.sum() + 1e-300)
    q = np.clip(np.real(q), 0, None); q = q / (q.sum() + 1e-300)
    return float(0.5 * np.sum(np.abs(p - q)))


def probs_from_amps(amps):
    p = np.abs(np.asarray(amps)) ** 2
    return p / (p.sum() + 1e-300)


# ----------------------------------------------------------------------
# noisy hardware surrogate (depolarizing channel, via quantum_info only)
# ----------------------------------------------------------------------
def _depol_kraus(p):
    I = np.eye(2); X = np.array([[0, 1], [1, 0]])
    Y = np.array([[0, -1j], [1j, 0]]); Z = np.array([[1, 0], [0, -1]])
    c0 = np.sqrt(1 - 3 * p / 4)
    c = np.sqrt(p / 4)
    return Kraus([c0 * I, c * X, c * Y, c * Z])


def noisy_probs(qc, p=0.0, shots=None, seed=0):
    """Density-matrix simulation with per-qubit depolarizing noise after
    every gate (a faithful, Aer-free surrogate for hardware), optionally
    sampled with a finite number of shots."""
    n = qc.num_qubits
    rho = DensityMatrix.from_label("0" * n)
    dep = _depol_kraus(p) if p > 0 else None
    for inst in qc.data:
        op = inst.operation
        if op.name in ("measure", "barrier"):
            continue
        qubits = [qc.find_bit(q).index for q in inst.qubits]
        rho = rho.evolve(Operator(op), qubits)
        if dep is not None:
            for q in qubits:
                rho = rho.evolve(dep, [q])
    probs = np.array([np.real(rho.data[i, i]) for i in range(2 ** n)])
    probs = np.clip(probs, 0, None); probs = probs / probs.sum()
    if shots is None:
        return probs
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(shots, probs)
    return counts / shots
