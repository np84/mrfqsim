"""qugm -- undirected graphical models for quantum-circuit simulation.

Library accompanying the paper "Quantum Simulation via Hahn-Jordan
Decomposition of Complex Markov Random Fields" (AAAI-27). It contains exactly
the components the paper's experiments use:

  * circuit_to_mrfs(circuit, ...):  reduce a qiskit circuit to the four
        strictly positive MRFs of Theorem 1 (real embedding + sign split).
  * circuit_amplitude(mrfs, y):     <y|U|x> from the four partition
        functions, Eq. (4).
  * qubo(model) / qubo_decode():    the MAP-as-QUBO reduction of App. C.
  * constrained_sqm:                GF(2) constraints for the
        constraint-aware stochastic quadrature.

The native inference engines (exact, ve, kikuchi, gibbs, sqm, ais/ais_block)
live in the C++ extension qugm_native; build it with
`python3 setup.py build_ext --inplace` (see README).

Copyright (c) 2026 Fraunhofer-Gesellschaft / Fraunhofer IAIS.
Licensed under the PolyForm Noncommercial License 1.0.0 (see LICENSE).
"""
import numpy as np

import qugm_native as nat

__all__ = ['circuit_to_mrfs', 'circuit_amplitude', 'qubo', 'qubo_decode']

def _canonical_kwarg(new_val, legacy_val, new_name, legacy_name, default):
    """Resolve a renamed kwarg: prefer the canonical name, accept the legacy
    one with a DeprecationWarning, reject conflicting values."""
    import warnings
    if legacy_val is not None:
        warnings.warn("kwarg '%s' is deprecated; use '%s'"
                      % (legacy_name, new_name), DeprecationWarning,
                      stacklevel=3)
        if new_val is not None and new_val != legacy_val:
            raise ValueError("conflicting values for '%s' and its deprecated "
                             "alias '%s'" % (new_name, legacy_name))
        return legacy_val
    return default if new_val is None else new_val

def _circuit_factors(circuit, input_state):
    """
    Map a quantum circuit to a complex factor graph (docs/circuit_mrf.tex,
    Sec. 2): one binary variable per wire segment (a fresh variable per qubit
    each time a gate acts on it), a clique per gate over [outputs, inputs]
    holding the gate's matrix elements, and input unary deltas. Factor tables
    are ndarrays with one axis per clique vertex IN CLIQUE ORDER (axis 0 =
    first vertex), matching qugm's first-vertex-least-significant layout via
    Fortran-order flattening.

    Returns (cliques, num_vars, tables, output_vars).
    """
    from qiskit.quantum_info import Operator

    qc = circuit.copy()
    qc.remove_final_measurements()
    n = qc.num_qubits

    wire = list(range(n))
    num_vars = n
    cliques, tables = [], []

    for j in range(n):
        t = np.zeros(2, dtype=complex)
        t[int(input_state[j])] = 1.0
        cliques.append([j])
        tables.append(t)

    for inst in qc.data:
        op = inst.operation
        if op.name == 'barrier':
            continue
        if op.name in ('measure', 'reset', 'delay'):
            raise ValueError(
                f"non-unitary operation '{op.name}' is not supported "
                "(only final measurements are removed automatically)")
        qubits = [qc.find_bit(q).index for q in inst.qubits]
        k = len(qubits)
        U = Operator(op).data  # qiskit convention: gate qubit 0 = LSB

        ins = [wire[j] for j in qubits]
        outs = list(range(num_vars, num_vars + k))
        num_vars += k
        for p, j in enumerate(qubits):
            wire[j] = outs[p]

        # <b_out|U|b_in> = U[row, col], row/col = sum_p b_p 2^p; with clique
        # [outs..., ins...] and first-vertex-LSB indexing, the flat weight
        # index is row + col * 2^k = Fortran order of U
        T = np.reshape(U, (2,) * (2 * k), order='F')
        cliques.append(outs + ins)
        tables.append(T)

    return cliques, num_vars, tables, list(wire)

def _complex_to_real_signed(cliques, num_vars, tables):
    """
    Step 1 (docs/complex_mrf.tex): embed each complex factor psi = a + ib as
    the real 2x2 block M(psi) over an auxiliary h-chain; with the boundary
    unaries h_0 = 0 and h_m in {0, 1}, the two resulting real (signed) MRFs
    have partition functions Re(Z) and Im(Z). The orientation used here
    (Phi[..., h_k=0, h_{k+1}=1] = +b) makes the h_m = 1 model equal +Im(Z).
    """
    m = len(cliques)
    h0 = num_vars

    cl = [[h0]]
    tab_re = [np.array([1.0, 0.0])]
    tab_im = [np.array([1.0, 0.0])]

    for k, (c, T) in enumerate(zip(cliques, tables)):
        a = np.real(T)
        b = np.imag(T)
        ext = np.zeros(T.shape + (2, 2))
        ext[..., 0, 0] = a
        ext[..., 0, 1] = b
        ext[..., 1, 0] = -b
        ext[..., 1, 1] = a
        cl.append(list(c) + [h0 + k, h0 + k + 1])
        tab_re.append(ext)
        tab_im.append(ext)

    cl.append([h0 + m])
    tab_re.append(np.array([1.0, 0.0]))
    tab_im.append(np.array([0.0, 1.0]))
    return cl, num_vars + m + 1, tab_re, tab_im

def _signed_to_positive(cliques, num_vars, tables):
    """
    Step 2 (docs/complex_mrf.tex): split a signed real MRF into two
    nonnegative MRFs via a parity s-chain: each factor becomes |phi| gated on
    s_{k+1} = s_k XOR sign(phi); with s_0 = 0 the even-parity (s_m = 0) and
    odd-parity (s_m = 1) models satisfy Z = Z_pos - Z_neg.
    """
    m = len(cliques)
    s0 = num_vars

    cl = [[s0]]
    tab_pos = [np.array([1.0, 0.0])]
    tab_neg = [np.array([1.0, 0.0])]

    for k, (c, T) in enumerate(zip(cliques, tables)):
        mag = np.abs(T)
        sig = (np.asarray(T) < 0)
        ext = np.zeros(T.shape + (2, 2))
        for sp in (0, 1):
            ext[..., sp, sp] = np.where(sig, 0.0, mag)
            ext[..., sp, 1 - sp] = np.where(sig, mag, 0.0)
        cl.append(list(c) + [s0 + k, s0 + k + 1])
        tab_pos.append(ext)
        tab_neg.append(ext)

    cl.append([s0 + m])
    tab_pos.append(np.array([1.0, 0.0]))
    tab_neg.append(np.array([0.0, 1.0]))
    return cl, num_vars + m + 1, tab_pos, tab_neg

def _tables_to_model(cliques, num_vars, tables, zero_weight, inference,
                     budget, engine_opt=0, extra=None):
    """Assemble a native model from nonnegative factor tables (log domain;
    zero entries are clamped to zero_weight, making potentials strictly
    positive)."""
    Y = np.full(num_vars, 2, dtype=np.uint64)
    blocks = []
    for T in tables:
        flat = np.asarray(T, dtype=float).ravel(order='F')
        lw = np.full(flat.shape, float(zero_weight))
        pos = flat > 0
        lw[pos] = np.log(flat[pos])
        blocks.append(lw)
    kwargs = {'inference': inference}
    if budget:
        kwargs['budget'] = int(budget)
    if engine_opt:
        kwargs['engine_opt'] = int(engine_opt)
    if extra:
        extra = dict(extra)
        if 'degree' in extra:      # legacy alias of engine_opt
            extra.setdefault('engine_opt', extra.pop('degree'))
        if 'engine_opt' in extra and engine_opt:
            raise ValueError(
                "engine_opts['engine_opt'] conflicts with the 'temperatures' "
                "argument (both set the generic engine option); pass one")
        kwargs.update(extra)
    model = nat.model([list(c) for c in cliques], Y, **kwargs)
    nat.weights(model)[:] = np.concatenate(blocks)
    return model

def circuit_to_mrfs(circuit, input_state=None, zero_weight=-46.0,
                    inference='exact', budget=0, temperatures=0,
                    seed=None, engine_opts=None, crn_seed=None):
    """
    Convert a quantum circuit into four MRFs with strictly positive
    potentials whose partition functions encode the circuit's amplitudes.

    Implements the construction of Theorem 1 of the paper:
    the circuit becomes a complex-potential factor graph over wire variables
    (partition function = amplitude); the M(z) embedding with an auxiliary
    h-chain yields two real signed MRFs for Re(Z) and Im(Z); a parity
    s-chain splits each into two nonnegative MRFs. Exact zeros are clamped
    to ``zero_weight`` in the log domain (strictly positive potentials), so
    derived quantities are approximate to ~exp(zero_weight) per state. The
    input state is baked in as unary deltas; the OUTPUT wire variables stay
    free, so a single set of models serves amplitude queries for every
    output bit vector via :func:`circuit_amplitude`:

        <y|U|x>  approx  (Z_re_pos - Z_re_neg) + 1j*(Z_im_pos - Z_im_neg),

    each Z evaluated with the output variables observed to y.

    Args:
        circuit (qiskit.QuantumCircuit): Unitary circuit (final measurements
            are removed automatically; other non-unitary ops raise).
        input_state (sequence | None): Input bits per qubit; None = |0...0>.
        zero_weight (float): Log-domain stand-in for zero potentials.
        inference (str): Engine of the four models ('ve' contracts exactly
            at 2^O(treewidth) cost -- the engine of choice; 'exact' enumerates
            and is feasible only for small circuits; 'kikuchi'/'ais' give
            approximate amplitudes).
        budget (int): Engine budget (0 = engine default). For 'ais' this is
            the number of annealing chains.
        temperatures (int): For 'ais', the number of annealing temperatures
            per chain (0 = engine default, 200).
        engine_opts (dict | None): Extra kwargs forwarded verbatim to the
            native model constructor (e.g. ``{'burn': 100}`` or
            ``{'engine_opt': 30}``, the generic engine option: Chebyshev
            degree for 'sqm', temperatures for 'ais', thinning for 'gibbs',
            frontier-width cap for 've'). Conflicts with ``temperatures`` are
            rejected rather than silently resolved.
        seed (int | None): Common random numbers for stochastic engines:
            reseed the native RNG with this value before building EACH of the
            four models, so all four engines draw identical random sequences.
            The models differ only in one boundary unary, so their partition
            function estimates become strongly correlated and the differences
            Z+ - Z- (which carry the amplitude) lose most of the sampling
            noise. Affects the global RNG seed as a side effect.

    Returns:
        dict: Keys 're_pos', 're_neg', 'im_pos', 'im_neg' (model capsules)
        plus 'output_vars' (wire variable id per qubit), 'num_qubits', and
        'input_state'.
    """
    seed = _canonical_kwarg(seed, crn_seed, 'seed', 'crn_seed', None)

    n = int(circuit.num_qubits)
    if input_state is None:
        input_state = [0] * n
    input_state = [int(b) for b in input_state]
    if len(input_state) != n or any(b not in (0, 1) for b in input_state):
        raise ValueError(f"input_state must be {n} bits")

    cliques, num_vars, tables, out_vars = _circuit_factors(
        circuit, input_state)

    cl1, nv1, tab_re, tab_im = _complex_to_real_signed(
        cliques, num_vars, tables)

    models = {}
    for part, tabs in (('re', tab_re), ('im', tab_im)):
        cl2, nv2, tab_pos, tab_neg = _signed_to_positive(cl1, nv1, tabs)
        for sign, tab in (('_pos', tab_pos), ('_neg', tab_neg)):
            if seed is not None:
                # each engine captures the RNG at construction: identical
                # seeds here mean identical random sequences across models
                nat.seed(int(seed))
            models[part + sign] = _tables_to_model(
                cl2, nv2, tab, zero_weight, inference, budget, temperatures,
                engine_opts)

    models['output_vars'] = out_vars
    models['num_qubits'] = n
    models['input_state'] = input_state
    return models

def circuit_amplitude(mrfs, y):
    """
    Approximate amplitude <y|U|x> of a classical state from the four MRFs.

    Evaluates the four partition functions with the output wire variables
    observed to the bits of ``y`` and combines them as
    (Z_re_pos - Z_re_neg) + 1j*(Z_im_pos - Z_im_neg). The accuracy is set by
    the models' inference engine ('exact' up to the zero-clamping leakage)
    and by ``zero_weight`` used at construction.

    Args:
        mrfs (dict): Result of :func:`circuit_to_mrfs`.
        y (sequence): Output bits, one per qubit.

    Returns:
        complex: Approximate amplitude.
    """
    n = mrfs['num_qubits']
    out = mrfs['output_vars']
    y = [int(b) for b in y]
    if len(y) != n or any(b not in (0, 1) for b in y):
        raise ValueError(f"y must be {n} bits")

    def cond_Z(model):
        obs = np.full(int(nat.nvars(model)), -1.0)
        for v, b in zip(out, y):
            obs[v] = float(b)
        return np.exp(nat.infer(model, observed=obs, task='partition'))

    zr = cond_Z(mrfs['re_pos']) - cond_Z(mrfs['re_neg'])
    zi = cond_Z(mrfs['im_pos']) - cond_Z(mrfs['im_neg'])
    return complex(zr, zi)

def qubo(model, penalty=None, sparse=False):
    """
    Build the QUBO whose minimizer is the MAP state of the model.

    One binary variable q_i per model parameter (clique-state pair); the
    energy is ``E(q) = q^T Q q`` with symmetric Q. The diagonal carries the
    negated weights minus the one-hot reward (``-w_i - A``); off-diagonal
    entries hold ``A`` for two states of the same clique (one-hot constraint)
    and ``P`` for states of different cliques that disagree on a shared
    vertex (consistency constraint), with ``A = P = penalty``. The minimizer
    selects exactly one state per clique, consistent across cliques, and
    maximizes the total weight -- i.e. it encodes the MRF's MAP state.
    Use :func:`qubo_decode` to map a solution vector back to vertex states.

    With ``sparse=True`` the result is the annealer-style upper-triangular
    dict ``{(i, j): value}`` with ``E(q) = sum_{i<=j} D[i,j] q_i q_j``
    (off-diagonal values are doubled relative to the symmetric matrix so
    both forms define the identical energy). Only nonzero entries are
    stored -- for sparse structures this avoids the dense O(d^2) matrix and
    feeds directly into D-Wave / neal / QAOA toolchains.

    Args:
        model: model capsule.
        penalty (float | None): Constraint penalty; None auto-computes
            ``1 + 2 * sum_C max_x |w_C(x)|`` (dominates any energy gain).
        sparse (bool): If True, return the upper-triangular QUBO dict
            instead of the dense symmetric matrix.

    Returns:
        numpy.ndarray | dict: Symmetric (d, d) matrix, or ``{(i, j): value}``
        with i <= j, d = number of model parameters.
    """
    kwargs = {} if penalty is None else {'penalty': float(penalty)}
    if sparse:
        rows, cols, vals = nat.qubo_sparse(model, **kwargs)
        rows = np.asarray(rows)
        cols = np.asarray(cols)
        vals = np.asarray(vals)
        return {(int(i), int(j)): float(v)
                for i, j, v in zip(rows, cols, vals)}
    return np.asarray(nat.qubo(model, **kwargs))

def qubo_decode(model, q):
    """
    Map a QUBO solution vector back to an MRF vertex-state vector.

    Args:
        model: model capsule the QUBO was built from.
        q (array-like): Binary vector of length d (one entry per parameter).

    Returns:
        numpy.ndarray: Vertex states (length = number of variables).

    Raises:
        ValueError: If the assignment violates the one-hot or consistency
            constraints (i.e. q is not a valid minimizer candidate).
    """
    cliques = nat.cliques(model)
    Y = np.asarray(nat.nstates(model=model), dtype=np.int64)
    n = int(nat.nvars(model))
    q = np.asarray(q).ravel()
    x = np.full(n, -1, dtype=np.int64)
    off = 0
    for C in cliques:
        size = 1
        for v in C:
            size *= int(Y[v])
        sel = np.flatnonzero(q[off:off + size])
        if len(sel) != 1:
            raise ValueError(
                f"clique {C}: {len(sel)} states selected (need exactly 1)")
        rest = int(sel[0])
        for v in C:
            s = rest % int(Y[v])
            rest //= int(Y[v])
            if x[v] >= 0 and x[v] != s:
                raise ValueError(f"inconsistent assignment at vertex {v}")
            x[v] = s
        off += size
    if (x < 0).any():
        raise ValueError("not all variables covered by the clique structure")
    return x
