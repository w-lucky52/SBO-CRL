"""V8.1 figures (English labels, 300 dpi). All numbers come from ../summary."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
SUM = ROOT / "summary"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

CRIT = ["color", "shape", "texture", "count", "number", "suits"]
DATASET = {"color": "CLEVR4", "shape": "CLEVR4", "texture": "CLEVR4",
           "count": "CLEVR4", "number": "Cards", "suits": "Cards"}
C_CLEVR, C_CARDS = "#2f6f9f", "#c0783a"
plt.rcParams.update({"figure.dpi": 160, "savefig.dpi": 300, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "grid.linewidth": .6})


def rows(name):
    with open(SUM / name, encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def f(x):
    return float(x) if x not in ("", None) else float("nan")


# ---------------------------------------------------------------- fig 1
def fig1():
    recs = rows("t01_main_cluster.csv")
    methods = ["clip", "crl", "sbo_crl"]
    label = {"clip": "CLIP", "crl": "CRL", "sbo_crl": "SBO-CRL"}
    color = {"clip": "#9aa7b4", "crl": "#6d8f6d", "sbo_crl": "#2f6f9f"}
    val = defaultdict(dict)
    for r in recs:
        if r["metric"] in ("NMI", "ACC"):
            val[(r["metric"], r["method"])][r["criterion"]] = (f(r["mean"]), f(r["sd"]))
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.6), sharex=True)
    for ax, metric in zip(axes, ("NMI", "ACC")):
        x = np.arange(len(CRIT))
        w = 0.26
        for i, m in enumerate(methods):
            means = [val[(metric, m)][c][0] for c in CRIT]
            errs = [val[(metric, m)][c][1] for c in CRIT]
            ax.bar(x + (i - 1) * w, means, w, yerr=errs, capsize=2.5,
                   color=color[m], label=label[m], error_kw=dict(lw=.8))
        ax.set_ylabel(f"clustering {metric}")
        ax.set_ylim(0, 100)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="upper center",
               bbox_to_anchor=(.5, .955))
    fig.suptitle("Full-pool clustering, 20 seeds (mean ± 1 SD)", y=.995, fontsize=10)
    axes[-1].set_xticks(np.arange(len(CRIT)))
    axes[-1].set_xticklabels(CRIT)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_v81_main_cluster.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig 2
def fig2():
    recs = rows("t02_main_fewshot.csv")
    val = {(r["criterion"], r["method"], r["mode"], int(r["shots"])): (f(r["acc_mean"]), f(r["acc_sd"]))
           for r in recs}
    styles = [("clip", "transductive", "CLIP", "#9aa7b4", "o", "-"),
              ("crl", "transductive", "CRL, full-pool adapt.", "#6d8f6d", "s", "-"),
              ("crl", "inductive", "CRL, train-only adapt.", "#6d8f6d", "s", "--"),
              ("sbo_crl", "transductive", "SBO-CRL, full-pool", "#2f6f9f", "D", "-"),
              ("sbo_crl", "inductive", "SBO-CRL, train-only", "#2f6f9f", "D", "--")]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), sharey=True)
    for ax, ds in zip(axes, ("CLEVR4", "Cards")):
        crits = [c for c in CRIT if DATASET[c] == ds]
        for meth, mode, lab, col, mk, ls in styles:
            xs, ys, es = [], [], []
            for sh in (1, 5, 10):
                vals = [val[(c, meth, mode, sh)][0] for c in crits]
                sds = [val[(c, meth, mode, sh)][1] for c in crits]
                xs.append(sh)
                ys.append(np.mean(vals))
                es.append(np.sqrt(np.mean(np.square(sds))))
            ax.errorbar(xs, ys, yerr=es, marker=mk, ls=ls, color=col, label=lab,
                        capsize=2.5, lw=1.2, ms=4)
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10])
        ax.set_xticklabels(["1", "5", "10"])
        ax.set_xlabel("training samples per class")
        ax.set_title(ds, fontsize=9)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("few-shot accuracy")
    axes[0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig2_v81_main_fewshot.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig 3
ARMS = ["matched_center", "matched_white", "synth_none",
        "synth_center", "sbo_crl", "pca"]
NICE = {"matched_center": "full width\n+center", "matched_white": "full width\n+center+white",
        "synth_none": "synth, k\nno cal.", "synth_center": "synth, k\n+center",
        "sbo_crl": "synth, k\n+center+white\n(SBO-CRL)", "pca": "PCA at\nsame k"}


def fig3():
    recs = rows("t06_ablation_increment.csv")
    val = {(r["dataset"], r["arm"], r["criterion"], r["mode"], r["metric"]): f(r["mean_diff"])
           for r in recs}
    crits = {"CLEVR4": [c for c in CRIT if DATASET[c] == "CLEVR4"],
             "Cards": [c for c in CRIT if DATASET[c] == "Cards"]}
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.8), sharex=True)
    for ax, (metric, mode) in zip(axes, (("nmi", "cluster"), ("acc", "transductive"))):
        x = np.arange(len(ARMS))
        for j, ds in enumerate(("CLEVR4", "Cards")):
            col = C_CLEVR if ds == "CLEVR4" else C_CARDS
            ys = [[val[(ds, a, c, mode, metric)] for c in crits[ds]] for a in ARMS]
            means = [np.mean(v) for v in ys]
            ax.plot(x + (j - .5) * .26, means, "o", color=col, ms=6,
                    label=f"{ds} mean (n={len(crits[ds])})")
            for xi, v in zip(x + (j - .5) * .26, ys):
                ax.plot([xi, xi], [min(v), max(v)], color=col, lw=.8, alpha=.45)
                ax.plot([xi - .09, xi + .09], [np.mean(v)] * 2, color=col, lw=2.2)
        ax.axhline(0, color="black", lw=.8)
        ax.set_ylabel("NMI change vs full-width,\nno calibration (pp)" if metric == "nmi"
                      else "accuracy change vs full-width,\nno calibration (pp)")
    axes[1].set_xticks(np.arange(len(ARMS)))
    axes[1].set_xticklabels([NICE[a] for a in ARMS], fontsize=7.5)
    axes[0].legend(frameon=False, ncol=2, loc="upper right", fontsize=8)
    fig.suptitle("Calibration and synthesis ablation, full-pool protocol\n"
                 "dots: dataset mean; thin bar: spread over criteria", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(FIG / "fig3_v81_ablation.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig 4
def fig4():
    recs = rows("t07_controls.csv")
    ctl = ["random_text_none", "random_text_white", "random_orth_none",
           "random_orth_white", "pca"]
    lab = ["rand text\nnone", "rand text\nwhite", "rand orth\nnone",
           "rand orth\nwhite", "PCA\nsame k"]
    val = {(r["criterion"], r["control"]): f(r["v81_minus_control"]) for r in recs
           if r["mode"] == "cluster"}
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    x = np.arange(len(CRIT))
    w = 0.16
    colors = ["#8fb3d0", "#2f6f9f", "#d9b48a", "#c0783a", "#8d8d8d"]
    for i, (c2, l2, col) in enumerate(zip(ctl, lab, colors)):
        ys = [val[(c, c2)] for c in CRIT]
        ax.bar(x + (i - 2) * w, ys, w, color=col, label=l2)
    ax.axhline(0, color="black", lw=.8)
    ax.set_xticks(x)
    ax.set_xticklabels(CRIT)
    ax.set_ylabel("SBO-CRL minus control, NMI (pp)")
    fig.suptitle("Same-rank controls, 20 evaluation seeds\n"
                 "five selection seeds averaged inside each seed first", fontsize=9.5)
    ax.legend(frameon=False, ncol=5, fontsize=7.5, loc="lower center",
              bbox_to_anchor=(.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, .9))
    fig.savefig(FIG / "fig4_v81_controls.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig 5
def fig5():
    recs = rows("t08_dimensions.csv")
    cl = {r["criterion"]: (int(r["M"]), int(r["k"])) for r in recs if r["scope"] == "cluster(full pool)"}
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    y = np.arange(len(CRIT))
    for i, c in enumerate(CRIT):
        M, k = cl[c]
        col = C_CLEVR if DATASET[c] == "CLEVR4" else C_CARDS
        ax.barh(i, k / M, color=col, height=.6)
        ax.text(k / M + .02, i, f"{M}→{k}  ({100 * (1 - k / M):.1f}% cut)",
                va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(CRIT)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.25)
    ax.set_xlabel("share of original response width kept (full-pool fit)")
    ax.set_title("V8.1 synthesis rank on the complete dataset", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_v81_dimensions.png")
    plt.close(fig)


for fn in (fig1, fig2, fig3, fig4, fig5):
    fn()
    print(fn.__name__, "ok")