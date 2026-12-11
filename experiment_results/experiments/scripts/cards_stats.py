"""S1：Cards 数据集 50% 预算下的同维度对照（与 Clevr4 同一套方法）。"""
import glob
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats as sps

RUNS = str(Path(__file__).resolve().parents[1] / "runs")
OUT = str(Path(__file__).resolve().parents[1] / "summary")
OFF_FILE = os.path.join(RUNS, "..", "smoke", "cards_smoke_off20_runs.csv")

FILES: Dict[str, List[str]] = {
    "random": sorted(glob.glob(os.path.join(RUNS, "S1_cards_b50_random_*_runs.csv"))),
    "fixed_rcs": sorted(glob.glob(os.path.join(RUNS, "S1_cards_b50_fixed_rcs_*_runs.csv"))),
    "semantic_repr": sorted(glob.glob(os.path.join(RUNS, "S1_cards_b50_semantic_repr_*_runs.csv"))),
    "arrs": sorted(glob.glob(os.path.join(RUNS, "S1_cards_b50_arrs_*_runs.csv"))),
}


def read(paths: List[str]) -> pd.DataFrame:
    frames = []
    for p in paths:
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        d = pd.read_csv(p)
        frames.append(d[d["status"] == "ok"])
    return pd.concat(frames, ignore_index=True)


def per_eval_seed(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["criterion", "task", "shots", "eval_seed"]
    agg = df.groupby(keys, dropna=False)[["nmi", "acc", "ari", "n_selected"]].mean().reset_index()
    agg["n_selected"] = agg["n_selected"].round().astype(int)
    return agg


def ci95(v: np.ndarray) -> float:
    n = len(v)
    return float(sps.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")


def main() -> None:
    off = per_eval_seed(read([OFF_FILE])).drop(columns=["n_selected"]).rename(
        columns={"nmi": "nmi_off", "acc": "acc_off", "ari": "ari_off"}
    )
    rows = []
    for method, paths in FILES.items():
        merged = per_eval_seed(read(paths)).merge(
            off, on=["criterion", "task", "shots", "eval_seed"], how="inner"
        )
        for (crit, task, shots), g in merged.groupby(["criterion", "task", "shots"], dropna=False):
            for metric in ("nmi", "acc", "ari"):
                delta = (g[metric] - g[f"{metric}_off"]).to_numpy()
                rows.append({
                    "dataset": "cards",
                    "budget": "b50",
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
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "cards_comparison.csv"), index=False, encoding="utf-8-sig")

    v = out[(out["task"] == "cluster") & out["metric"].isin(["nmi", "acc"])]
    print(v.pivot_table(index=["criterion", "metric"], columns="method", values="delta").round(2).to_string())
    print(f"\n写出 {OUT}\\cards_comparison.csv")


if __name__ == "__main__":
    main()