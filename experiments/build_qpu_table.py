"""Build the QPU measurement-distribution fidelity table (tab:qpu) from
results/exp1.json (classical engines + device-style baselines) and
results/exp_qpu.json (real IBM QPUs). The figure of merit is the classical
(Bhattacharyya) fidelity of the output distribution against the exact target,
the only fidelity observable on hardware (the complex-state fidelity of
Table~ref{tab:state} is not).
"""
import os, json

HERE = os.path.dirname(__file__)
RESDIR = os.path.join(HERE, "..", "results")
CIRC = ["Bell", "GHZ-3", "H-S-H", "QFT-3", "RX-RY-CZ-T"]
COL = {"Bell": "Bell", "GHZ-3": "GHZ$_3$", "H-S-H": "$HSH$",
       "QFT-3": "QFT$_3$", "RX-RY-CZ-T": "$R_xR_yC_zT$"}

def fmt(v):
    if v is None:
        return "--"
    return f"{v:.3f}" if v < 0.9995 else "1.000"

def main():
    R = json.load(open(os.path.join(RESDIR, "exp1.json")))
    Q = json.load(open(os.path.join(RESDIR, "exp_qpu.json")))
    qb = Q["backends"]
    bnames = list(qb)                                   # e.g. ibm_berlin, ibm_aachen
    circuits = [c for c in CIRC if c in R]

    def jt(c):   # MRF classical route: JT is exact-quality on every circuit
        return R[c]["MRF-JT"]["F_cl"]
    def born(c): return R[c]["QPU-Born"]["F_cl"]
    def depol(c): return R[c]["QPU-Depol"]["F_cl"]
    def qpu(c, b): return qb[b]["results"].get(c, {}).get("F_cl")

    headcols = ["MRF (JT)", "ideal", "depol."] + \
               [r"\texttt{%s}" % b.replace("ibm_", "") for b in bnames]
    hdr = " & ".join([r"\textbf{Circuit}"] + headcols) + r" \\"
    body = []
    for c in circuits:
        cells = [COL[c], fmt(jt(c)), fmt(born(c)), fmt(depol(c))]
        cells += [fmt(qpu(c, b)) for b in bnames]
        body.append(" & ".join(cells) + r" \\")

    colspec = "@{}l" + "c" * (3 + len(bnames)) + "@{}"
    shots = Q.get("shots", 8192)
    nqs = " and ".join(f"\\texttt{{{b.replace('_', chr(92)+'_')}}} ({qb[b]['num_qubits']}~qubits)"
                       for b in bnames)
    tab = [
        r"\begin{table}[t]", r"\centering",
        r"{\setlength{\tabcolsep}{4pt}\small",
        r"\begin{tabular}{" + colspec + "}", r"\toprule",
        hdr, r"\midrule"] + body + [r"\bottomrule", r"\end{tabular}}",
        r"\caption{Classical (Bhattacharyya) fidelity "
        r"$F_{\mathrm{cl}}=\big(\sum_{\vy}\sqrt{p(\vy)\hat p(\vy)}\big)^2$ of the "
        r"measured output distribution against the exact target, for the five "
        r"textbook circuits. Unlike the complex-state fidelity of "
        r"Table~\ref{tab:state}, $F_{\mathrm{cl}}$ is observable on quantum hardware, so "
        r"real QPUs can be compared directly. The MRF classical route (junction "
        r"tree) reconstructs the distribution exactly. Here ``ideal'' is noiseless "
        f"Born sampling at $N={shots}$ shots and ``depol.'' is the depolarizing "
        r"surrogate at $p=0.02$. The two IBM quantum devices are " + nqs + r", with Qiskit "
        r"transpilation at optimization level~3 and $N=" + str(shots) + r"$ shots per "
        r"circuit. Quantum hardware loses the most on the sparse Bell and GHZ$_3$ "
        r"targets ($F_{\mathrm{cl}}\approx0.97$--$0.99$) and stays near unity on "
        r"the full-support circuits, matching the depolarizing surrogate. The "
        r"quantum-device-style baselines in the main text are therefore realistic, and the MRF "
        r"route is exact where quantum hardware is noise-limited.}",
        r"\label{tab:qpu}",
        r"\end{table}"]
    with open(os.path.join(RESDIR, "tab_qpu.tex"), "w") as f:
        f.write("\n".join(tab))
    print("wrote tab_qpu.tex for", circuits, "backends", bnames)

if __name__ == "__main__":
    main()
