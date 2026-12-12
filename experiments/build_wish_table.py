"""Build the QUBO/WISH LaTeX table (results/tab_wish.tex) from
results/exp_wish_qubo.json."""
import os
import json

HERE = os.path.dirname(__file__)
RESDIR = os.path.join(HERE, "..", "results")
COL = {"Bell": "Bell", "H-S-H": "$HSH$", "GHZ-3": "GHZ$_3$"}


def main():
    R = json.load(open(os.path.join(RESDIR, "exp_wish_qubo.json")))
    body = []
    for c in ["Bell", "H-S-H", "GHZ-3"]:
        e = R[c]
        q = e["qubo"]["re_pos"]
        fs = f"{e['F_state']:.3f}" if e['F_state'] < 0.9995 else "1.000"
        body.append(
            f"{COL[c]} & {q['qubo_vars']} & {q['qubo_nnz']:,} & "
            f"{e['gamma_mean']:.2f} & {e['z_ratio_median']:.2f}/"
            f"{e['z_ratio_max']:.2f} & {fs} \\\\".replace(",", "{,}"))
    tab = [
        r"\begin{table}[t]", r"\centering",
        r"{\setlength{\tabcolsep}{4pt}\small",
        r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
        r"Circuit & QUBO $D$ & nnz & $\gamma$ & $\rho$ & $F$ \\",
        r"\midrule"] + body + [r"\bottomrule", r"\end{tabular}}",
        r"\caption{The QUBO/WISH pipeline (Sec.~\ref{sec:qubo}) on textbook "
        r"circuits. Each of the four positive MRFs becomes a QUBO of "
        r"$D$ binary variables with nnz nonzero couplings (shown for "
        r"$\Z_R^{+}$, the other three match). "
        r"WISH estimates every partition function within the symmetric factor "
        r"$\rho=\max(\hat\Z/\Z,\Z/\hat\Z)$ listed (median/max over the four "
        r"models and all outputs with $\Z>10^{-9}$), far inside its "
        r"$16\times$ guarantee, and the reconstructed state fidelity follows the "
        r"partition-function error through the $\varepsilon\gamma$ band of "
        r"Theorem~\ref{thm:err}. On quantum hardware an annealer supplies the "
        r"MAP oracle by minimizing the QUBO, and here exact enumeration over "
        r"the $\le\!24$ underlying MRF variables takes that role, which "
        r"measures WISH's statistical guarantee on its own.}",
        r"\label{tab:wish}",
        r"\end{table}"]
    with open(os.path.join(RESDIR, "tab_wish.tex"), "w") as f:
        f.write("\n".join(tab))
    print("wrote tab_wish.tex")


if __name__ == "__main__":
    main()
