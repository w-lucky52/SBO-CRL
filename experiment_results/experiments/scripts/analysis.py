"""T6：预算对照、消融、tau 敏感性汇总表。

口径：
1. random 先按 eval_seed 把 5 个 selection_seed 平均掉（RandomMean），再做配对。
2. Delta = 该方法 − off（同条件同 eval_seed 配对），CI 用 t 分布，df = n−1。
3. off 参照固定取 T1 的 E2（原维度，20 个评测种子）。
"""
import glob
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats as sps

RUNS = str(Path(__file__).resolve().parents[1] / "runs")
OUT = str(Path(__file__).resolve().parents[1] / "summary")

OFF_FILE = os.path.join(RUNS, "T1_clevr4_e2_off_runs.csv")

COMPARISON: Dict[tuple, List[str]] = {}
for budget in ("b25", "b50", "b75"):
    for method, pat in (
        ("random", "e3_random"),
        ("fixed_rcs", "e4_fixedrcs"),
        ("semantic_repr", "e5_semrepr"),
        ("arrs", "e6_arrs"),
    ):
        if budget == "b50":
            files = sorted(glob.glob(os.path.join(RUNS, f"T2_clevr4_{pat}_b50_*_runs.csv")))
        else:
            files = sorted(glob.glob(os.path.join(RUNS, f"T5_clevr4_{budget}_{method}_*_runs.csv")))
        COMPARISON[(budget, method)] = files

COMPARISON[("b50", "semantic_repr_centered")] = sorted(
    glob.glob(os.path.join(RUNS, "T5_clevr4_b50_semrepr_centered_*_runs.csv"))
)


def read(paths: List[str]) -> pd.DataFrame:
    frames = []
    for p in paths:
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        d = pd.read_csv(p)
        frames.append(d[d["status"] == "ok"])
    if not frames:
        raise RuntimeError("没有读到任何文件")
    return pd.concat(frames, ignore_index=True)


def per_eval_seed(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["criterion", "task", "shots", "eval_seed"]
    agg = df.groupby(keys, dropna=False)[["nmi", "acc", "ari", "n_selected"]].mean().reset_index()
    agg["n_selected"] = agg["n_selected"].round().astype(int)
    return agg


def ci95(v: np.ndarray) -> float:
    n = len(v)
    if n < 2:
        return float("nan")
    return float(sps.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n))


def build_comparison() -> pd.DataFrame:
    off = per_eval_seed(read([OFF_FILE])).drop(columns=["n_selected"]).rename(
        columns={"nmi": "nmi_off", "acc": "acc_off", "ari": "ari_off"}
    )
    rows = []
    for (budget, method), paths in COMPARISON.items():
        df = per_eval_seed(read(paths))
        merged = df.merge(off, on=["criterion", "task", "shots", "eval_seed"], how="inner")
        for (crit, task, shots), g in merged.groupby(["criterion", "task", "shots"], dropna=False):
            for metric in ("nmi", "acc", "ari"):
                delta = (g[metric] - g[f"{metric}_off"]).to_numpy()
                rows.append({
                    "budget": budget,
                    "method": method,
                    "criterion": crit,
                    "task": task,
                    "shots": shots,
                    "metric": metric,
                    "k": int(g["n_selected"].iloc[0]),
                    "mean": round(float(g[metric].mean()), 4),
                    "off_mean": round(float(g[f"{metric}_off"].mean()), 4),
                    "delta": round(float(delta.mean()), 4),
                    "ci95_low": round(float(delta.mean() - ci95(delta)), 4),
                    "ci95_high": round(float(delta.mean() + ci95(delta)), 4),
                    "n_eval_seeds": int(len(g)),
                })
    return pd.DataFrame(rows)


def build_tau() -> pd.DataFrame:
    rows = []
    for method, prefix in (("cosine_dedup", "cosine"), ("centered_dedup", "centered")):
        for tau in ("0.80", "0.85", "0.90", "0.95", "0.98"):
            tag = f"T4_clevr4_{prefix}_{tau.replace('.', '')}_runs.csv"
            d = read([os.path.join(RUNS, tag)])
            for (crit, task, shots), g in d.groupby(["criterion", "task", "shots"], dropna=False):
                rows.append({
                    "method": method,
                    "tau": float(tau),
                    "criterion": crit,
                    "task": task,
                    "shots": shots,
                    "n_selected": int(g["n_selected"].iloc[0]),
                    "keep_ratio": round(float(g["keep_ratio"].iloc[0]), 4),
                    "nmi": round(float(g["nmi"].mean()), 4) if task == "cluster" else None,
                    "acc": round(float(g["acc"].mean()), 4),
                    "ari": round(float(g["ari"].mean()), 4) if task == "cluster" else None,
                })
    return pd.DataFrame(rows)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)

    comp = build_comparison()
    comp.to_csv(os.path.join(OUT, "comparison_stats.csv"), index=False, encoding="utf-8-sig")

    tau = build_tau()
    tau.to_csv(os.path.join(OUT, "tau_grid.csv"), index=False, encoding="utf-8-sig")

    view = comp[(comp["task"] == "cluster") & (comp["metric"] == "nmi")]
    print("=== 聚类 NMI 相对原维度的差值（负值表示下降）===")
    print(view.pivot_table(index=["budget", "criterion"], columns="method", values="delta").round(2).to_string())
    print("\n=== 同一 tau 下 4 个条件的 keep_ratio 离散情况 ===")
    st = tau.groupby(["method", "tau"])["keep_ratio"].agg(["mean", "std", "min", "max"]).round(3)
    print(st.to_string())
    print(f"\n写出 {OUT}\\comparison_stats.csv、tau_grid.csv")


if __name__ == "__main__":
    main()