"""Figures for the member-4 result section (English labels; caption text lives in the docs).

fig4  dimensionality compression per criterion
fig5  spectral-calibration ablation, six arms
fig6  V8.0 minus same-budget random and PCA controls
fig7  per-shot change
fig8  energy-threshold sensitivity
fig9  measured speed-up at full batch

All numbers are read from ../v8_summary or ../v8_*; nothing is hard-coded.
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve()
EXP = HERE.parents[1]
SUM = EXP / "v8_summary"
FIG = EXP / "v8_figures"
FIG.mkdir(exist_ok=True)

CRIT = ["color", "shape", "texture", "count", "number", "suits"]
DATASET = {"color": "CLEVR4", "shape": "CLEVR4", "texture": "CLEVR4",
           "count": "CLEVR4", "number": "Cards", "suits": "Cards"}
C_CLEVR = "#2f6f9f"
C_CARDS = "#c0783a"
plt.rcParams.update({"figure.dpi": 160, "savefig.dpi": 300, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": .25, "grid.linewidth": .6})


def rows(p):
    with open(p, encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def color_of(c):
    return C_CLEVR if DATASET[c] == "CLEVR4" else C_CARDS


def fig4():
    recs = rows(SUM / "t04_compression.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    y = np.arange(len(recs))
    kept = [float(r["retention"]) for r in recs]
    ax.barh(y, kept, color=[color_of(r["criterion"]) for r in recs], height=.6, label="retained")
    ax.barh(y, [1 - k for k in kept], left=kept, color="#dcdcdc", height=.6, label="removed")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['criterion']}  {r['M']}→{r['k']}" for r in recs])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of original response width")
    ax.axvline(1, color="none")
    for i, r in enumerate(recs):
        ax.text(float(r["retention"]) - .02, i, f"{float(r['compression_pct']):.1f}% cut",
                va="center", ha="right", fontsize=8,
                color="white" if float(r["retention"]) > .35 else "black")
    ax.set_title("V8.0 dimensionality allocation (97% residual-energy threshold)")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, -.52), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_compression.png", dpi=300)
    plt.close(fig)


ARMS = ["full_none", "full_center", "full_white", "synth_none", "synth_center", "synth_white"]
NICE = {"full_none": "full\nnone", "full_center": "full\ncenter",
        "full_white": "full\ncenter+white", "synth_none": "synth\nnone",
        "synth_center": "synth\ncenter", "synth_white": "synth\ncenter+white\n(V8.0)"}


def fig5():
    recs = rows(SUM / "t06_ablation.csv")
    agg = defaultdict(list)
    for r in recs:
        agg[(r["dataset"], r["arm"])].append((float(r["nmi"]), float(r["fewshot"])))
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    for ax, idx, title in ((axes[0], 0, "Clustering NMI"), (axes[1], 1, "Few-shot accuracy")):
        x = np.arange(len(ARMS))
        w = .38
        for j, (ds, col) in enumerate((("CLEVR4", C_CLEVR), ("Cards", C_CARDS))):
            vals = [np.mean([v[idx] for v in agg[(ds, a)]]) for a in ARMS]
            ax.bar(x + (j - .5) * w, vals, w, color=col, label=ds)
            for xi, v in zip(x, vals):
                ax.text(xi + (j - .5) * w, v + .4, f"{v:.1f}", ha="center", fontsize=6.2)
        ax.set_xticks(x)
        ax.set_xticklabels([NICE[a] for a in ARMS], fontsize=6.8)
        ax.set_title(title)
        ax.set_ylim(0, 68)
        if idx == 0:
            ax.set_ylabel("mean over criteria")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.5, -.06), ncol=2, frameon=False)
    fig.suptitle("Ablation: dimensionality x spectral calibration (same split and eval seeds)", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_ablation.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def fig6():
    recs = rows(SUM / "t05_controls_same_budget.csv")
    ctrls = ["random_text_none", "random_text_white", "random_orth_none", "random_orth_white",
             "pca_same_budget"]
    fig, ax = plt.subplots(figsize=(8.0, 3.4))
    x = np.arange(len(CRIT))
    w = .16
    for j, c in enumerate(ctrls):
        vals = [float(next(r["v8_minus_control_nmi"] for r in recs
                           if r["criterion"] == cc and r["control"] == c)) for cc in CRIT]
        ax.bar(x + (j - 2) * w, vals, w, label=c.replace("_", " "))
    ax.axhline(0, color="black", linewidth=.8)
    ax.set_xticks(x)
    ax.set_xticklabels(CRIT)
    ax.set_ylabel("V8.0 minus control (NMI, pp)")
    ax.set_title("Same-budget controls: difference from V8.0 (positive = V8.0 better)")
    ax.legend(frameon=False, ncol=3, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig6_controls.png", dpi=300)
    plt.close(fig)


def fig7():
    recs = rows(SUM / "t08_shots.csv")
    agg = defaultdict(list)
    for r in recs:
        agg[(r["dataset"], int(r["shots"]))].append(float(r["delta"]))
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    x = np.arange(3)
    for j, (ds, col) in enumerate((("CLEVR4", C_CLEVR), ("Cards", C_CARDS))):
        vals = [np.mean(agg[(ds, h)]) for h in (1, 5, 10)]
        ax.bar(x + (j - .5) * .36, vals, .36, color=col, label=ds)
        for xi, v in zip(x, vals):
            ax.text(xi + (j - .5) * .36, v + (.14 if v >= 0 else -.14), f"{v:+.2f}",
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=7)
    ax.axhline(0, color="black", linewidth=.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["1-shot", "5-shot", "10-shot"])
    ax.set_ylabel("V8.0 minus matched_full (pp)")
    ax.set_title("Few-shot change by shot count")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig7_shots.png", dpi=300)
    plt.close(fig)


def fig8():
    recs = rows(SUM / "t09_sensitivity.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0))
    for ds, col in (("CLEVR4", C_CLEVR), ("Cards", C_CARDS)):
        part = [r for r in recs if r["dataset"] == ds]
        taus = [float(r["tau"]) for r in part]
        axes[0].plot(taus, [float(r["cluster_nmi"]) for r in part], "o-", color=col, label=ds)
        axes[1].plot(taus, [float(r["retention"]) for r in part], "o-", color=col, label=ds)
    axes[0].set_xlabel("energy threshold tau")
    axes[0].set_ylabel("clustering NMI")
    axes[0].set_title("Downstream NMI")
    axes[1].set_xlabel("energy threshold tau")
    axes[1].set_ylabel("retained share of width")
    axes[1].set_title("Resulting budget")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig8_sensitivity.png", dpi=300)
    plt.close(fig)


def fig9():
    recs = rows(SUM / "t10_efficiency.csv")
    full = {}
    for r in recs:
        full[r["criterion"]] = max(full.get(r["criterion"], 0), int(r["batch"]))
    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    tasks = ["projection", "cluster", "fewshot"]
    x = np.arange(len(CRIT))
    w = .26
    for j, t in enumerate(tasks):
        vals = [float(next(r["speedup"] for r in recs
                           if r["criterion"] == cc and r["task"] == t
                           and int(r["batch"]) == full[cc])) for cc in CRIT]
        ax.bar(x + (j - 1) * w, vals, w, label=t)
    ax.axhline(1, color="black", linewidth=.9, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(CRIT)
    ax.set_ylabel("speed-up vs native_fitmean (x)")
    ax.set_title("Measured speed-up at full batch, single-thread CPU")
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(FIG / "fig9_efficiency.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    for fn in (fig4, fig5, fig6, fig7, fig8, fig9):
        fn()
        print(fn.__name__, "ok")
