"""Build results/tab_shor.tex from results/exp_shor.json."""
import os
import json

HERE = os.path.dirname(__file__)
RESDIR = os.path.join(HERE, "..", "results")


def sci(x):
    m, e = f"{x:.0e}".split("e")
    return f"${m}{{\\times}}10^{{{int(e)}}}$"


def main():
    d = json.load(open(os.path.join(RESDIR, "exp_shor.json")))
    rows = []
    for R in d["results"]:
        fac = f"${min(R['factors'])}\\times{max(R['factors'])}$" if R["factors"] \
            else "prime"
        rows.append(f"${R['N']}$ & {fac} & ${R['r_true']}$ & ${R['t']}$ & "
                    f"${2*R['n']}$ & ${R['Q']}$ & ${R['width']}$ & "
                    f"{sci(R['amp_err'])}\\\\")
    seen = []
    for w in d["wall"]:
        pair = (w["Q"], w["width_2n"])
        if pair not in seen:
            seen.append(pair)
    wall = ", ".join(f"$Q{{=}}{q}{{:}}\\,{ww}$" for q, ww in seen)
    tab = [
        r"\begin{table}[t]", r"\centering",
        r"{\small\begin{tabular}{@{}rlcccccc@{}}", r"\toprule",
        r"$N$ & result & $r$ & $t$ & $2n$ & $Q$ & width & "
        r"$\max|\Delta\text{amp}|$\\", r"\midrule"] + rows + [
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\emph{full-resolution} ($t{=}2n$) width: "
        + wall + r"}\\",
        r"\bottomrule", r"\end{tabular}}",
        r"\caption{Uncompiled Shor through the four positive MRFs. The "
        r"contracted register uses $t\le2n$ counting qubits ($Q=t+n$ total). "
        r"Width is the positive-MRF elimination width (contraction cost "
        r"$2^{\text{width}}$). The column $\max|\Delta\text{amp}|$ is the worst amplitude "
        r"deviation from the state vector. The factorisation is exact for "
        r"every case. The width grows with $Q$, walling off exact contraction "
        r"near $20$ qubits.}",
        r"\label{tab:shor}", r"\end{table}"]
    with open(os.path.join(RESDIR, "tab_shor.tex"), "w") as f:
        f.write("\n".join(tab))
    print("wrote tab_shor.tex")


if __name__ == "__main__":
    main()
