"""Draw the main-paper figures at their printed size from stored data.

    python3 plot_figures.py

Reads results/fig_data.json (Fig. 2 amplitudes, Fig. 3(c) per-level AIS
statistics) and results/exp_qaoa.json (Fig. 3(a,b)); no experiment is
re-run and no inference library is needed. Each figure is created at the
width it has in the paper, so the 9 pt used for all text is 9 pt in print,
the minimum the AAAI author kit allows inside illustrations.

Writes figures/exp1_qft_phase.pdf, exp_qaoa.pdf and exp3_zne.pdf.
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")
FIGDIR = os.path.join(HERE, "..", "figures")
os.makedirs(FIGDIR, exist_ok=True)

COLUMN = 3.3            # inches; \columnwidth of the AAAI style
TEXT = 7.0              # inches; \textwidth
PT = 9                  # every text element, in points at printed size
KNOWN = {1: 0.6924, 2: 0.7559, 3: 0.7924, 4: 0.8169}   # large-girth optima

plt.rcParams.update({
    "font.family": ["Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Nimbus Sans",
    "mathtext.it": "Nimbus Sans:italic",
    "mathtext.bf": "Nimbus Sans:bold",
    "font.size": PT, "axes.titlesize": PT, "axes.labelsize": PT,
    "xtick.labelsize": PT, "ytick.labelsize": PT, "legend.fontsize": PT,
    "axes.linewidth": 0.6, "lines.linewidth": 1.2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
    "axes.titlepad": 4, "legend.frameon": False,
    "legend.handlelength": 1.4, "legend.handletextpad": 0.4,
    "legend.borderaxespad": 0.2, "legend.labelspacing": 0.2,
    "legend.columnspacing": 0.8,
})


def save(fig, name):
    fig.savefig(os.path.join(FIGDIR, name))
    plt.close(fig)
    print("wrote", name)


def fig2(d):
    """Real and imaginary parts of the R_x R_y C_z T amplitudes."""
    x = np.arange(len(d["labels"]))
    fig, ax = plt.subplots(1, 2, figsize=(0.99 * COLUMN, 1.24),
                           layout="constrained")
    for a, part, name in ((ax[0], "re", "Re"), (ax[1], "im", "Im")):
        a.bar(x - 0.2, d["true_" + part], 0.4, label="true", color="#222222")
        a.bar(x + 0.2, d["mrf_" + part], 0.4, label="MRF", color="#1f77b4")
        a.set_title(r"$\mathrm{%s}\,\langle y|U|x\rangle$" % name)
        a.set_xticks(x)
        a.set_xticklabels(d["labels"])
        a.axhline(0, color="#222222", lw=0.5)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=2)
    save(fig, "exp1_qft_phase.pdf")


def fig3ab(q):
    runs, floor = q["runs"], {int(k): v for k, v in q["nisq_floor"].items()}
    fig, ax = plt.subplots(1, 2, figsize=(0.64 * TEXT, 1.7),
                           layout="constrained")
    cols = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    for r, col in zip(runs, cols):
        best = np.maximum.accumulate(r["traj"])
        ax[0].plot(range(1, len(best) + 1), best, "-", color=col,
                   label="$p=%d$" % r["p"])
    ax[0].axhline(0.5, color="#777777", ls=":", lw=0.8)
    ax[0].set_xlim(1, 100)
    ax[0].text(99, 0.512, "random cut", color="#555555", ha="right",
               va="bottom")
    ax[0].set_xlabel("optimizer evaluation")
    ax[0].set_ylabel(r"cut ratio $\langle C\rangle/|E|$")
    ax[0].set_title("(a) optimize from zero, $n=100$")
    ax[0].legend(ncol=2, loc="lower right", bbox_to_anchor=(1.0, 0.13))

    ps = [r["p"] for r in runs]
    ax[1].plot(ps, [r["ratio"] for r in runs], "o-", color="#1f77b4", ms=4,
               label="MRF (this work)")
    ax[1].plot(ps, [KNOWN[p] for p in ps], "x--", color="#2ca02c", ms=5,
               label="large-girth opt.")
    ax[1].plot(ps, [floor[p] for p in ps], "s:", color="#d62728", ms=3.5,
               label=r"NISQ floor ($\varepsilon=0.5\%$)")
    ax[1].axhline(0.5, color="#777777", ls=":", lw=0.8)
    ax[1].set_xticks(ps)
    ax[1].set_ylim(0.48, 1.30)
    ax[1].set_yticks([0.5, 0.6, 0.7, 0.8])
    ax[1].set_xlabel("QAOA depth $p$")
    ax[1].set_ylabel(r"cut ratio $\langle C\rangle/|E|$")
    ax[1].set_title(r"(b) depth gains end at the $\gamma$ wall")
    ax[1].legend(loc="upper left")
    save(fig, "exp_qaoa.pdf")


def fig3c(d):
    cs = np.array(d["factors"])
    m, e = np.array(d["mean_re"]), np.array(d["sem_re"])
    cr = np.polyfit(cs, m, d["fit_order"])
    xx = np.linspace(0, cs.max() * 1.05, 60)
    fig, ax = plt.subplots(figsize=(0.32 * TEXT, 1.7), layout="constrained")
    ax.errorbar(cs, m, yerr=e, fmt="o", ms=4, color="#d62728", capsize=2.5,
                label="AIS estimate", zorder=3)
    ax.plot(xx, np.polyval(cr, xx), "--", color="#1f77b4", label="fit")
    ax.plot(0, np.polyval(cr, 0.0), "*", ms=11, color="#2ca02c", label="ZNE",
            zorder=4, clip_on=False)
    ax.axhline(d["true_re"], color="#222222", lw=0.8, label="true")
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xlabel(r"noise factor $c$  ($\varepsilon=c\,\varepsilon_0$)")
    ax.set_ylabel(r"$\mathrm{Re}\,\langle 00|U|00\rangle$")
    ax.set_title("(c) ZNE, AIS on Bell")
    ax.legend(loc="lower left")
    save(fig, "exp3_zne.pdf")


def main():
    with open(os.path.join(RESDIR, "fig_data.json")) as f:
        data = json.load(f)
    with open(os.path.join(RESDIR, "exp_qaoa.json")) as f:
        qaoa = json.load(f)
    fig2(data["fig2"])
    fig3ab(qaoa)
    fig3c(data["fig3c"])


if __name__ == "__main__":
    main()
