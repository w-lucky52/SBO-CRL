"""Round-1 figures, English-labelled versions for the English report.

Same data and same layout as ``figures.py``; only the text is translated, so the
two versions stay comparable.

Output (figures_en/):
  fig1_method_delta_b50_en.png   50% budget, NMI delta per filtering method (95% CI)
  fig2_tau_sensitivity_en.png    keep ratio vs tau, raw / centered
  fig3_budget_curve_en.png       budget vs clustering NMI
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BASE = str(Path(__file__).resolve().parents[1])
SUM = os.path.join(BASE, "summary")
FIG = os.path.join(BASE, "figures_en")
os.makedirs(FIG, exist_ok=True)

plt.rcParams["axes.unicode_minus"] = False

CRIT_EN = {"color": "color", "shape": "shape", "texture": "texture", "count": "count"}
CRIT_ORDER = ["color", "shape", "texture", "count"]
METHOD_EN = {
    "random": "random",
    "fixed_rcs": "fixed tau + capacity",
    "semantic_repr": "semantic representativeness",
    "arrs": "dedup + representativeness",
    "semantic_repr_centered": "semantic repr. (centred)",
}
METHOD_ORDER = ["random", "fixed_rcs", "semantic_repr", "arrs", "semantic_repr_centered"]
COLORS = ["#8c8c8c", "#f2a33c", "#3f7fbf", "#c0504d", "#4f9d69"]

comp = pd.read_csv(os.path.join(SUM, "comparison_stats.csv"))
tau = pd.read_csv(os.path.join(SUM, "tau_grid.csv"))

# ---------------------------------------------------------------- fig1
d = comp[(comp["budget"] == "b50") & (comp["task"] == "cluster") & (comp["metric"] == "nmi")]
fig, ax = plt.subplots(figsize=(10, 4.6))
width = 0.15
for i, m in enumerate(METHOD_ORDER):
    sub = d[d["method"] == m].set_index("criterion").reindex(CRIT_ORDER)
    if sub["delta"].isna().all():
        continue
    x = [j + (i - 2) * width for j in range(len(CRIT_ORDER))]
    err = [(sub["delta"] - sub["ci95_low"]).fillna(0), (sub["ci95_high"] - sub["delta"]).fillna(0)]
    ax.bar(x, sub["delta"].fillna(0), width, label=METHOD_EN[m], color=COLORS[i],
           yerr=err, capsize=2.5, error_kw={"elinewidth": 0.9, "ecolor": "#333"})
ax.axhline(0, color="#333", lw=0.9)
ax.set_xticks(range(len(CRIT_ORDER)))
ax.set_xticklabels([CRIT_EN[c] for c in CRIT_ORDER])
ax.set_ylabel("NMI change (pp, vs. original width)")
ax.set_title("Clustering NMI after compressing to 50% of the width "
             "(error bars: 95% CI, 20 evaluation seeds)")
ax.legend(fontsize=9, ncol=3, frameon=False)
ax.grid(axis="y", ls=":", alpha=0.5)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig1_method_delta_b50_en.png"), dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- fig2
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, method, title in zip(axes, ["cosine_dedup", "centered_dedup"],
                             ["raw cosine", "centred cosine"]):
    sub = tau[(tau["method"] == method) & (tau["task"] == "cluster")]
    for c in CRIT_ORDER:
        g = sub[sub["criterion"] == c].sort_values("tau")
        ax.plot(g["tau"], g["keep_ratio"], marker="o", ms=3.5, label=CRIT_EN[c])
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("cosine threshold tau")
    ax.set_ylim(0, 1.05)
    ax.grid(ls=":", alpha=0.5)
axes[0].set_ylabel("keep ratio (k / M)")
axes[1].legend(fontsize=9, frameon=False, title="condition", title_fontsize=9)
fig.suptitle("Keep ratio of a fixed threshold across conditions: one tau does not "
             "give a comparable width", fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig2_tau_sensitivity_en.png"), dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- fig3
fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharey=False)
budget_x = {"b25": 25, "b50": 50, "b75": 75}
for ax, c in zip(axes.ravel(), CRIT_ORDER):
    sub = comp[(comp["task"] == "cluster") & (comp["metric"] == "nmi") & (comp["criterion"] == c)]
    off = sub["off_mean"].iloc[0]
    ax.axhline(off, color="#333", ls="--", lw=1.2, label="original width (no filtering)")
    for m, col in zip(["random", "fixed_rcs", "semantic_repr", "arrs"], COLORS[:4]):
        g = sub[sub["method"] == m]
        xs, ys = [100], [off]
        for b, x in budget_x.items():
            row = g[g["budget"] == b]
            if not row.empty:
                xs.append(x)
                ys.append(float(row["mean"].iloc[0]))
        ax.plot(xs, ys, marker="o", ms=4, color=col, label=METHOD_EN[m])
    ax.set_title(CRIT_EN[c], fontsize=11)
    ax.set_xlabel("retained width (%)")
    ax.grid(ls=":", alpha=0.5)
axes[0, 0].set_ylabel("clustering NMI")
axes[1, 0].set_ylabel("clustering NMI")
axes[0, 1].legend(fontsize=8.5, frameon=True, framealpha=0.92, loc="lower right")
fig.suptitle("Budget vs. clustering NMI (CLEVR4, 20 evaluation seeds)", fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig3_budget_curve_en.png"), dpi=200)
plt.close(fig)

print("figures written to", FIG)
