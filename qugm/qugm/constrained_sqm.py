"""GF(2) constraints for the constraint-aware stochastic quadrature (SQM).

The hard zeros of a clique potential restrict its variables to an allowed set
of local states. When that set is an affine subspace over GF(2) (parities,
equalities, classical-reversible gates), the feasible set of the whole model
has a closed-form size and can be sampled uniformly, so the native ``sqm``
engine integrates the constraints directly instead of emulating them with a
large penalty weight.

``affine_constraints`` reads the linear equations off a clique's allowed
states; the experiments pass them to the native engine through
``qugm_native.select_infer(model, inference='sqm', constraints=...)``.

Variables are binary ({0,1}); a clique C has a weight block of length
2^|C| indexed by sum_i x_{C[i]} 2^i (first listed vertex least significant).
"""


# ======================================================================
# GF(2) linear constraints  A x = b   (rows are int bitmasks over n vars)
# ======================================================================
def gf2_rref(rows, b):
    """Row-reduce the GF(2) system to reduced row-echelon form.

    rows : list[int]  -- each an n-bit mask (bit v set iff variable v occurs)
    b    : list[int]  -- right-hand sides in {0,1}
    Returns (piv_rows, piv_b, pivots, feasible) where piv_rows[i] has leading
    bit ``pivots[i]`` and the system is feasible iff no row is (0 -> 1).
    """
    rows = [int(r) for r in rows]
    b = [int(x) & 1 for x in b]
    piv_rows, piv_b, pivots = [], [], []
    used_cols = set()
    for r, bit in zip(rows, b):
        # eliminate against existing pivots
        for pr, pb, pc in zip(piv_rows, piv_b, pivots):
            if (r >> pc) & 1:
                r ^= pr
                bit ^= pb
        if r == 0:
            if bit == 1:
                return piv_rows, piv_b, pivots, False  # 0 = 1, infeasible
            continue
        lead = (r & -r).bit_length() - 1  # lowest set bit as pivot column
        # back-eliminate this pivot out of previous rows
        for i in range(len(piv_rows)):
            if (piv_rows[i] >> lead) & 1:
                piv_rows[i] ^= r
                piv_b[i] ^= bit
        piv_rows.append(r)
        piv_b.append(bit)
        pivots.append(lead)
        used_cols.add(lead)
    return piv_rows, piv_b, pivots, True


def gf2_logcount(rows, b, n):
    """(feasible, log2|F|) for the affine solution set of A x = b over n vars."""
    piv_rows, piv_b, pivots, feasible = gf2_rref(rows, b)
    if not feasible:
        return False, None
    return True, n - len(pivots)


# ======================================================================
# Extracting GF(2) constraints from a clique's allowed-state set
# ======================================================================
def affine_constraints(allowed, var_ids):
    """Linear (GF(2)) equations satisfied by every allowed local state.

    ``allowed`` : iterable of integers, each the index sum_i s_i 2^i of an
                  allowed joint state of the clique's ``k=len(var_ids)``
                  binary variables (first listed vertex least significant).
    ``var_ids`` : the global variable ids of the clique, in order.

    Returns (rows, b, exact): GF(2) rows (global bitmasks) and parities b such
    that every allowed state satisfies ``sum_{i in row} x_i = b``; ``exact`` is
    True iff those equations have *exactly* the allowed set as their solutions
    (the allowed set is then an affine subspace -- closed-form integrable).
    A full-support clique (all 2^k states allowed) yields no rows.
    """
    k = len(var_ids)
    allowed = sorted(set(int(a) for a in allowed))
    # A valid equation vector (a_0..a_{k-1}, c) satisfies sum_i a_i s_i + c = 0
    # for every allowed state s. These are the null space (over GF(2)) of the
    # data matrix whose rows are the augmented states (s_0,...,s_{k-1}, 1).
    data = []
    for s in allowed:
        row = (1 << k)                     # constant column always set
        for i in range(k):
            if (s >> i) & 1:
                row |= (1 << i)
        data.append(row)
    dr, _, dpiv, _ = gf2_rref(data, [0] * len(data))
    dpiv_set = set(dpiv)
    rows_local, b_local = [], []
    for fc in [c for c in range(k + 1) if c not in dpiv_set]:
        vec = 1 << fc
        for r, pc in zip(dr, dpiv):
            if (r >> fc) & 1:
                vec |= (1 << pc)
        amask = vec & ((1 << k) - 1)
        if amask == 0:
            continue                       # trivial / handled by feasibility
        rows_local.append(amask)
        b_local.append((vec >> k) & 1)
    # exactness: do these local equations have exactly |allowed| solutions?
    feas, log2sol = gf2_logcount(rows_local, b_local, k)
    exact = feas and (2 ** log2sol == len(allowed))
    # lift local masks to global variable ids
    rows, b = [], []
    for am, bb in zip(rows_local, b_local):
        g = 0
        m = am
        while m:
            low = m & -m
            i = low.bit_length() - 1
            g |= (1 << var_ids[i])
            m ^= low
        rows.append(g)
        b.append(bb)
    return rows, b, exact
