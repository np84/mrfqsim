"""Exact variable elimination on the four positive MRFs of the Hahn-Jordan
decomposition.

The amplitude is recovered as a = (Z_R^+ - Z_R^-) + i(Z_I^+ - Z_I^-), where each
Z is the partition function of one strictly positive MRF, computed by classical
sum-product variable elimination over its real, nonnegative clique tables
(min-degree order). No complex arithmetic appears anywhere: the four models are
real and positive, and the only signed operation is the final fixed linear
combination of Theorem 1. Floating-point cancellation in that combination is
bounded by machine epsilon times the negativity gamma (Theorem 2).
"""
import string
import numpy as np

import qugm
import qugm_native as nat

LET = string.ascii_letters
KEYS = ("re_pos", "re_neg", "im_pos", "im_neg")


def _tables(mrf):
    """Nonnegative clique tables of one positive MRF: list of (vars, tensor),
    tensor axis i = variable vars[i] (2 states each, exp of log-potentials)."""
    cl = [list(map(int, c)) for c in nat.cliques(mrf)]
    w = np.asarray(nat.weights(mrf), dtype=float)
    out, o = [], 0
    for c in cl:
        k = len(c)
        block = w[o:o + 2 ** k]
        o += 2 ** k
        # qugm state index: sum_i x_{c[i]} << i  -> axis order c[0] fastest
        T = np.exp(block).reshape([2] * k, order="F")
        out.append((c, T))
    assert o == len(w)
    return out


class WidthExceeded(Exception):
    """Raised when an elimination frontier exceeds the width cap."""


def _ve(F, keep=(), cap=None):
    """Sum-product variable elimination (min-degree) over nonnegative real
    tables F = [(vars, tensor), ...]. Sums out every variable except those in
    `keep`; returns the scalar partition function (keep empty) or the joint
    table over the kept variables (axes in the order of `keep`). If `cap` is
    set, raises WidthExceeded before materialising any frontier larger than
    2^cap."""
    F = [[list(c), np.asarray(T, dtype=float)] for c, T in F]
    keep = list(keep)

    def deg(v):
        u = set()
        for c, _ in F:
            if v in c:
                u |= set(c)
        return len(u) - 1

    rem = set().union(*[set(c) for c, _ in F]) if F else set()
    rem -= set(keep)
    while rem:
        v = min(rem, key=deg)
        rem.discard(v)
        inv = [f for f in F if v in f[0]]
        if not inv:
            continue
        F = [f for f in F if v not in f[0]]
        union = []
        for c, _ in inv:
            for x in c:
                if x not in union:
                    union.append(x)
        if cap is not None and len(union) > cap:
            raise WidthExceeded(f"frontier {len(union)} > cap {cap}")
        let = {x: LET[i] for i, x in enumerate(union)}
        sub = ",".join("".join(let[x] for x in c) for c, _ in inv)
        prod = np.einsum(sub + "->" + "".join(let[x] for x in union),
                         *[a for _, a in inv], optimize=True)
        F.append([[x for x in union if x != v], prod.sum(axis=union.index(v))])
    if not keep:
        Z = 1.0
        for _, a in F:
            Z *= float(a) if np.ndim(a) == 0 else float(a.sum())
        return Z
    # combine the remaining tables over the kept variables
    let = {x: LET[i] for i, x in enumerate(keep)}
    parts, scal = [], 1.0
    for c, T in F:
        if c:
            parts.append((c, T))
        else:
            scal *= float(T)
    if not parts:
        return np.full([2] * len(keep), scal)
    sub = ",".join("".join(let[x] for x in c) for c, _ in parts)
    out = np.einsum(sub + "->" + "".join(let[x] for x in keep),
                    *[T for _, T in parts], optimize=True)
    return out * scal


def _clamped(tabs, clamp):
    """Clamp variables (dict var->bit) into the tables."""
    G = []
    for c, T in tabs:
        if any(v in clamp for v in c):
            sl = tuple(clamp[v] if v in clamp else slice(None) for v in c)
            T = T[sl]
            c = [v for v in c if v not in clamp]
        G.append((c, T))
    return G


class HJContractor:
    """Build the four positive MRFs of a circuit once; answer amplitude queries
    <y|U|x> by exact real sum-product contraction. The four models share every
    bulk table and differ only in two boundary readers (the h-chain real/imag
    selector and the s-chain sign selector), so a single contraction keeping
    those two bits free returns all four partition functions at once."""

    def __init__(self, qc, input_state=None):
        self.m = qugm.circuit_to_mrfs(qc, input_state=input_state,
                                      inference="exact")
        self.out = [int(v) for v in self.m["output_vars"]]
        self.tabs = {k: _tables(self.m[k]) for k in KEYS}
        self.nvars = int(nat.nvars(self.m["re_pos"]))
        self._build_shared()

    def _build_shared(self):
        """Detect the two reader cliques and build the shared table set."""
        rp, rn, ip = self.tabs["re_pos"], self.tabs["re_neg"], self.tabs["im_pos"]
        h_idx = s_idx = None
        for i, ((c, Tr), (_, Ti)) in enumerate(zip(rp, ip)):
            if not np.array_equal(Tr, Ti):
                h_idx = i                      # re/im reader clique
        for i, ((c, Tr), (_, Tn)) in enumerate(zip(rp, rn)):
            if not np.array_equal(Tr, Tn):
                s_idx = i                      # +/- reader (unary)
        assert h_idx is not None and s_idx is not None and h_idx != s_idx
        ch, Th_r = rp[h_idx]
        _, Th_i = ip[h_idx]
        # the selector variable: re-table is supported on v=0, im-table on v=1
        self.vh = None
        for ax, v in enumerate(ch):
            if np.allclose(np.take(Th_r, 1, axis=ax), Th_r.min()) and \
               np.allclose(np.take(Th_i, 0, axis=ax), Th_i.min()):
                self.vh = v
                self._h_ax = ax
                break
        assert self.vh is not None, "re/im selector variable not found"
        cs, Ts_p = rp[s_idx]
        assert len(cs) == 1
        self.vs = cs[0]
        # shared tables: union of re/im reader, free (all-ones) sign reader
        Th = np.maximum(Th_r, Th_i)            # complementary supports
        shared = [(c, T) for i, (c, T) in enumerate(rp)
                  if i not in (h_idx, s_idx)]
        shared.append((ch, Th))
        self.shared = shared

    def four_Z(self, y, cap=None):
        clamp = {self.out[q]: int(b) for q, b in enumerate(y)}
        M = _ve(_clamped(self.shared, clamp), keep=(self.vh, self.vs), cap=cap)
        return {"re_pos": float(M[0, 0]), "re_neg": float(M[0, 1]),
                "im_pos": float(M[1, 0]), "im_neg": float(M[1, 1])}

    def amplitude(self, y, cap=None):
        Z = self.four_Z(y, cap=cap)
        return complex(Z["re_pos"] - Z["re_neg"], Z["im_pos"] - Z["im_neg"])

    def gamma(self, y):
        Z = self.four_Z(y)
        a = complex(Z["re_pos"] - Z["re_neg"], Z["im_pos"] - Z["im_neg"])
        tot = sum(Z.values())
        return (tot / abs(a) if abs(a) > 0 else np.inf), a


def hj_amplitude(qc, y, input_state=None):
    """One-shot amplitude via exact VE on the four positive MRFs."""
    return HJContractor(qc, input_state).amplitude(y)
