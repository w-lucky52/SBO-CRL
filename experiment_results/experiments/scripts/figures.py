"""T7：根据 summary/ 下的汇总表出图。

输出：
  figures/fig1_method_delta_b50.png   50% 预算下各方法的 NMI 差值（带 95% CI）
  figures/fig2_tau_sensitivity.png    固定阈值 tau 的保留比例与 NMI
  figures/fig3_budget_curve.png       预算 25/50/75/100% 下的 NMI 曲线
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BASE = str(Path(__file__).resolve().parents[1])
SUM = os.path.join(BASE, "summary")
FIG = os.path.join(BASE, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

CRIT_CN = {"color": "颜色", "shape": "形状", "texture": "纹理", "count": "数量"}
CRIT_ORDER = ["color", "shape", "texture", "count"]
METHOD_CN = {
    "random": "随机筛选",
    "fixed_rcs": "固定阈值+容量",
    "semantic_repr": "语义代表性",
    "arrs": "去重+代表性",
    "semantic_repr_centered": "语义代表性(centered)",
}
METHOD_ORDER = ["random", "fixed_rcs", "semantic_repr", "arrs", "semantic_repr_centered"]
COLORS = ["#8c8c8c", "#f2a33c", "#3f7fbf", "#c0504d", "#4f9d69"]

comp = pd.read_csv(os.path.join(SUM, "comparison_stats.csv"))
tau = pd.read_csv(os.path.join(SUM, "tau_grid.csv"))

# ---------------------------------------------------------------- 图1
d = comp[(comp["budget"] == "b50") & (comp["task"] == "cluster") & (comp["metric"] == "nmi")]
fig, ax = plt.subplots(figsize=(10, 4.6))
width = 0.15
for i, m in enumerate(METHOD_ORDER):
    sub = d[d["method"] == m].set_index("criterion").reindex(CRIT_ORDER)
    if sub["delta"].isna().all():
        continue
    x = [j + (i - 2) * width for j in range(len(CRIT_ORDER))]
    err = [(sub["delta"] - sub["ci95_low"]).fillna(0), (sub["ci95_high"] - sub["delta"]).fillna(0)]
    ax.bar(x, sub["delta"].fillna(0), width, label=METHOD_CN[m], color=COLORS[i],
           yerr=err, capsize=2.5, error_kw={"elinewidth": 0.9, "ecolor": "#333"})
ax.axhline(0, color="#333", lw=0.9)
ax.set_xticks(range(len(CRIT_ORDER)))
ax.set_xticklabels([CRIT_CN[c] for c in CRIT_ORDER])
ax.set_ylabel("NMI 变化（百分点，相对原维度）")
ax.set_title("压缩到 50% 维度后各筛选方法的聚类 NMI 变化（误差棒为 95% CI，20 个评测种子）")
ax.legend(fontsize=9, ncol=3, frameon=False)
ax.grid(axis="y", ls=":", alpha=0.5)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig1_method_delta_b50.png"), dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- 图2
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, method, title in zip(axes, ["cosine_dedup", "centered_dedup"],
                             ["原始余弦口径（raw）", "中心化口径（centered）"]):
    sub = tau[(tau["method"] == method) & (tau["task"] == "cluster")]
    for c in CRIT_ORDER:
        g = sub[sub["criterion"] == c].sort_values("tau")
        ax.plot(g["tau"], g["keep_ratio"], marker="o", ms=3.5, label=CRIT_CN[c])
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("余弦阈值 τ")
    ax.set_ylim(0, 1.05)
    ax.grid(ls=":", alpha=0.5)
axes[0].set_ylabel("保留比例（k / M）")
axes[1].legend(fontsize=9, frameon=False, title="条件", title_fontsize=9)
fig.suptitle("固定阈值在不同条件上的保留比例：同一 τ 无法给出可比维度", fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig2_tau_sensitivity.png"), dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- 图3
fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharey=False)
budget_x = {"b25": 25, "b50": 50, "b75": 75}
for ax, c in zip(axes.ravel(), CRIT_ORDER):
    sub = comp[(comp["task"] == "cluster") & (comp["metric"] == "nmi") & (comp["criterion"] == c)]
    off = sub["off_mean"].iloc[0]
    ax.axhline(off, color="#333", ls="--", lw=1.2, label="原维度（不筛选）")
    for m, col in zip(["random", "fixed_rcs", "semantic_repr", "arrs"], COLORS[:4]):
        g = sub[sub["method"] == m]
        xs, ys = [100], [off]
        for b, x in budget_x.items():
            row = g[g["budget"] == b]
            if not row.empty:
                xs.append(x)
                ys.append(float(row["mean"].iloc[0]))
        ax.plot(xs, ys, marker="o", ms=4, color=col, label=METHOD_CN[m])
    ax.set_title(CRIT_CN[c], fontsize=11)
    ax.set_xlabel("保留维度比例（%）")
    ax.grid(ls=":", alpha=0.5)
axes[0, 0].set_ylabel("聚类 NMI")
axes[1, 0].set_ylabel("聚类 NMI")
axes[0, 1].legend(fontsize=8.5, frameon=False)
fig.suptitle("压缩预算与聚类 NMI 的关系（Clevr4，20 个评测种子）", fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig3_budget_curve.png"), dpi=200)
plt.close(fig)

print("图已写入", FIG)