"""Build the state-fidelity LaTeX table from results/exp1.json.

The paper reports a single fidelity metric: the *state* fidelity
|<psi|psi_hat>|^2, which certifies that the method reconstructs the full
complex amplitude (phase included), not merely the Born distribution. The SQM
row uses the constraint-aware amplitudes of exp_csqm_amplitudes.py.
"""
import os
import json

HERE = os.path.dirname(__file__)
RESDIR = os.path.join(HERE, "..", "results")

CIRC = ["Bell", "GHZ-3", "GHZ-4", "H-S-H", "QFT-3", "RX-RY-CZ-T"]
COL = {"Bell": "Bell", "GHZ-3": "GHZ$_3$", "GHZ-4": "GHZ$_4$",
       "H-S-H": "$HSH$", "QFT-3": "QFT$_3$", "RX-RY-CZ-T": "$R_xR_yC_zT$"}
STATE_ROWS = ["MRF-Exact", "MRF-JT", "MRF-SQM", "MRF-Gibbs", "MRF-AIS"]


def fmt(v):
    if v is None:
        return "--"
    return f"{v:.3f}" if v < 0.9995 else "1.000"


def main():
    with open(os.path.join(RESDIR, "exp1.json")) as f:
        R = json.load(f)
    # constraint-aware SQM amplitudes (exp_csqm_amplitudes.py); the SQM row uses
    # these instead of the penalty baseline in exp1.json.
    csqm_path = os.path.join(RESDIR, "exp_csqm.json")
    CSQM = json.load(open(csqm_path)) if os.path.exists(csqm_path) else {}

    circuits = [c for c in CIRC if c in R]
    colspec = "@{}l" + "c" * len(circuits) + "@{}"

    def sqm_cell(c, key):
        # constraint-aware SQM fidelity. On the real stabilizer circuits the
        # feasible set is GF(2)-affine and the amplitudes are exact; on circuits
        # with non-real amplitudes it is not, so the (normalization-invariant)
        # stays high but the absolute amplitudes carry a common scale bias --
        # flagged with a dagger superscript.
        e = CSQM.get(c)
        if e is None:
            return fmt(R[c]["MRF-SQM"][key])
        return fmt(e[key]) + ("" if e["valid"] else r"$^{\dagger}$")

    hdr = " & ".join([r"\textbf{Method}"] + [COL[c] for c in circuits]) + r" \\"
    body = []
    for m in STATE_ROWS:
        cells = [m]
        for c in circuits:
            cells.append(sqm_cell(c, "F_state") if m == "MRF-SQM"
                         else fmt(R[c][m]["F_state"]))
        body.append(" & ".join(cells) + r" \\")
    tab = [
        r"\begin{table}[t]", r"\centering",
        r"{\setlength{\tabcolsep}{2.8pt}\small",
        r"\begin{tabular}{" + colspec + "}", r"\toprule",
        hdr, r"\midrule"] + body + [r"\bottomrule", r"\end{tabular}}",
        r"\caption{State fidelity $|\langle\psi|\hat\psi\rangle|^2$ of the "
        r"reconstructed output state on the textbook circuits: the four-MRF "
        r"method returns the full complex amplitude (phase included), not just "
        r"$|\,\cdot\,|^2$. Exact inference is machine-precise and "
        r"junction-tree (JT) inference accurate to $10^{-10}$. The mark ``--'' denotes "
        r"circuits whose treewidth makes full "
        r"enumeration infeasible (the QFT's all-to-all phase couplings), where "
        r"JT stays fast and accurate. AIS (clique-block kernel) is accurate except "
        r"on the QFT. Single-site Gibbs is trapped by the hard parity "
        r"constraints (collapsing toward $0.5$ on GHZ). SQM is our "
        r"constraint-aware stochastic quadrature, which "
        r"integrates the hard constraints directly. The $\dagger$ marks the "
        r"circuits with non-real amplitudes, where the $\mathrm{GF}(2)$ constraints only "
        r"approximate the feasible set, so it recovers the state direction "
        r"($F\approx1$) but the absolute amplitudes carry a common scale bias "
        r"(App.~\ref{app:csqm}). Maximal unnormalized amplitude errors: "
        r"exact $0$, JT ${\le}1.2\times10^{-10}$, AIS $0.06$--$0.67$, "
        r"SQM ${<}10^{-12}$ to $0.51$ ($\dagger$).}",
        r"\label{tab:state}",
        r"\end{table}"]
    with open(os.path.join(RESDIR, "tab_state.tex"), "w") as f:
        f.write("\n".join(tab))
    print("wrote tab_state.tex for", circuits)


if __name__ == "__main__":
    main()
