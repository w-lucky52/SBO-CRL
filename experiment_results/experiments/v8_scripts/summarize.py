"""Build the ten final experiment tables (member-4 deliverables).

Reads only existing records: the V8.0 main records on the improvement branch,
the round-1 exploration records in this directory, and the new ablation /
control / efficiency runs produced by the member-4 verification scripts.
Writes one CSV per table into ../v8_summary and prints a compact report.
"""
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve()
EXP = HERE.parents[1]                     # experiment_results/experiments
V8 = HERE.parents[2] / "improvement" / "v8_0"
OUT = EXP / "v8_summary"
OUT.mkdir(exist_ok=True)

CRIT = ["color", "shape", "texture", "count", "number", "suits"]
DATASET = {"color": "CLEVR4", "shape": "CLEVR4", "texture": "CLEVR4",
           "count": "CLEVR4", "number": "Cards", "suits": "Cards"}
MAIN_EVAL_SEEDS = (0, 1, 2)


def rows(path):
    with open(path, encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def write(name, header, data):
    with (OUT / name).open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(header)
        w.writerows(data)


def mean(v):
    return sum(v) / len(v) if v else float("nan")


# ---------------------------------------------------------------- T1 复现
# 两套协议必须分开：官方 20 种子跑完整数据集；V8.0 跑 20/80 单次划分 + 3 个评测种子。
# 第一版把 T1_clevr4_e1_origin_runs.csv 里 clip_origin 与 off 两种方法混在一起平均，
# color 的 CLIP NMI 被抬到 44.8385（实际 clip_origin 只有 0.9571），Cards 少样本因引用只含
# 聚类的 smoke 文件而全是 nan。本版改为直接读官方基线汇总表，不再混算。
OFFICIAL = HERE.parents[2] / "baseline" / "baseline_summary.csv"
METRIC_COL = {"nmi": "NMI", "acc": "ACC", "ari": "ARI",
              "acc_1shot": "1-shot", "acc_5shot": "5-shot", "acc_10shot": "10-shot"}


def t1_reproduction():
    """官方 20 种子基线（完整数据集）与 V8.0 匹配协议（20/80 划分、3 种子）。"""
    out = []
    for r in rows(OFFICIAL):
        c, method = r["criterion"], r["method"]
        label = "CLIP+CRL" if "CRL" in method else "CLIP"
        for metric, col in METRIC_COL.items():
            if not r.get(col):
                continue
            out.append([DATASET[c], c, label, r["feature_dim"],
                        "official_20seed_full_dataset", metric,
                        round(float(r[col]), 4), "baseline_summary.csv"])

    for c in CRIT:
        recs = rows(V8 / "results" / c / "runs.csv")
        k = int(recs[0]["k"])
        M = int(recs[0]["M"])
        for method, dim in (("anchor", k), ("matched_full", M)):
            name = "V8.0" if method == "anchor" else "matched_full"
            for metric in ("nmi", "acc", "ari"):
                vals = [float(r[metric]) for r in recs
                        if r["method"] == method and r["task"] == "cluster" and r.get(metric)]
                out.append([DATASET[c], c, name, dim, "v8_matched_3seed",
                            metric, round(mean(vals), 4), "improvement/v8_0"])
            for shots in (1, 5, 10):
                vals = [float(r["acc"]) for r in recs
                        if r["method"] == method and r["task"] == "fewshot"
                        and r.get("shots") and int(r["shots"]) == shots]
                out.append([DATASET[c], c, name, dim, "v8_matched_3seed",
                            f"acc_{shots}shot", round(mean(vals), 4), "improvement/v8_0"])
    write("t01_reproduction.csv",
          ["dataset", "criterion", "method", "feature_dim", "protocol", "metric", "value", "source"], out)
    col = [r for r in out if r[1] == "color" and r[2] == "CLIP" and r[5] == "nmi"]
    print(f"  T01 校验：color CLIP NMI = {col[0][6]}（官方口径），行数 {len(out)}")


# ---------------------------------------------------------- T2 第一轮探索
def t2_round1():
    recs = rows(EXP / "summary" / "comparison_stats.csv")
    out = []
    for r in recs:
        if r["metric"] not in ("nmi", "acc") or not r["mean"]:
            continue
        out.append([r["budget"], DATASET[r["criterion"]], r["criterion"], r["method"],
                    r["task"], r["metric"], round(float(r["mean"]), 4),
                    round(float(r["off_mean"]), 4), round(float(r["delta"]), 4),
                    round(float(r["ci95_low"]), 4), round(float(r["ci95_high"]), 4)])
    write("t02_round1_exploration.csv",
          ["budget", "dataset", "criterion", "method", "task", "metric",
           "mean", "off_mean", "delta", "ci95_low", "ci95_high"], out)


# ------------------------------------------------------------- T3 主实验
def t3_main():
    recs = rows(V8 / "results" / "color" / "runs.csv")  # 表头来源
    out = []
    for c in CRIT:
        recs = rows(V8 / "results" / c / "runs.csv")
        for task in ("cluster", "fewshot"):
            for metric in (("nmi", "ari", "acc") if task == "cluster" else ("acc",)):
                a = [float(r[metric]) for r in recs if r["method"] == "anchor"
                     and r["task"] == task and r.get(metric)]
                b = [float(r[metric]) for r in recs if r["method"] == "matched_full"
                     and r["task"] == task and r.get(metric)]
                k = int(recs[0]["k"])
                M = int(recs[0]["M"])
                out.append([DATASET[c], c, task, metric, M, k,
                            round(mean(a), 4), round(mean(b), 4), round(mean(a) - mean(b), 4)])
    write("t03_v8_main.csv",
          ["dataset", "criterion", "task", "metric", "M", "k", "v8", "matched_full", "delta"], out)


# --------------------------------------------------------- T4 维度压缩
def t4_compression():
    out = []
    for c in CRIT:
        m = json.loads((V8 / "results" / c / "meta.json").read_text(encoding="utf-8"))
        M, k = int(recs_m(c)), int(m["rank"])
        out.append([DATASET[c], c, M, k, M - k, round(100 * (M - k) / M, 2), round(k / M, 4)])
    write("t04_compression.csv",
          ["dataset", "criterion", "M", "k", "removed", "compression_pct", "retention"], out)
    for ds in ("CLEVR4", "Cards"):
        vals = [100 * (r[2] - r[3]) / r[2] for r in out if r[0] == ds]
        print(f"  {ds} 平均压缩 {mean(vals):.2f}%")


def recs_m(c):
    recs = rows(V8 / "results" / c / "runs.csv")
    return recs[0]["M"]


# ----------------------------------------------- T5 同维度随机与 PCA 对照
def t5_controls():
    out = []
    ctrl = EXP / "v8_controls"
    for c in CRIT:
        recs = rows(ctrl / c / "runs.csv")

        def arm(fam):
            n = [float(r["nmi"]) for r in recs
                 if r["family"] == fam and r["task"] == "cluster" and r["nmi"]]
            f = [float(r["acc"]) for r in recs if r["family"] == fam and r["task"] == "fewshot"]
            return mean(n), mean(f)

        # anchor 与 pca 两臂与随机对照同脚本、同进程、同划分、同 k、同归一化与谱校准，
        # 因此本表五列的差值不跨进程、不跨实现
        v8_nmi, v8_shot = arm("anchor")
        for family in ("random_text", "random_orth"):
            for level in ("none", "white"):
                per_sel = defaultdict(list)
                per_shot = defaultdict(list)
                for r in recs:
                    if r["family"] == family and r["level"] == level:
                        if r["task"] == "cluster" and r["nmi"]:
                            per_sel[int(r["selection_seed"])].append(float(r["nmi"]))
                        if r["task"] == "fewshot" and r["acc"]:
                            per_shot[int(r["selection_seed"])].append(float(r["acc"]))
                nmi_seeds = [mean(v) for v in per_sel.values()]
                shot_seeds = [mean(v) for v in per_shot.values()]
                out.append([DATASET[c], c, f"{family}_{level}",
                            round(mean(nmi_seeds), 4),
                            round(statistics.stdev(nmi_seeds), 4) if len(nmi_seeds) > 1 else "",
                            round(mean(shot_seeds), 4),
                            round(statistics.stdev(shot_seeds), 4) if len(shot_seeds) > 1 else "",
                            round(v8_nmi - mean(nmi_seeds), 4),
                            round(v8_shot - mean(shot_seeds), 4)])
        # 同维度 PCA 强基线：同一份对照记录里的 pca 臂（严格未中心化 PCA，同 k）
        pca_n, pca_f = arm("pca")
        out.append([DATASET[c], c, "pca_same_budget",
                    round(pca_n, 4), "", round(pca_f, 4), "",
                    round(v8_nmi - pca_n, 4), round(v8_shot - pca_f, 4)])
    write("t05_controls_same_budget.csv",
          ["dataset", "criterion", "control", "nmi_mean", "nmi_sd_over_selection_seeds",
           "fewshot_mean", "fewshot_sd_over_selection_seeds", "v8_minus_control_nmi",
           "v8_minus_control_fewshot"], out)


# ------------------------------------------------------------ T6 模块消融
def t6_ablation():
    out = []
    for c in CRIT:
        recs = rows(EXP / "v8_ablation" / c / "runs.csv")
        base = {}
        for arm in ("full_none", "full_center", "full_white", "synth_none", "synth_center", "synth_white"):
            base[arm] = (
                mean([float(r["nmi"]) for r in recs if r["arm"] == arm and r["task"] == "cluster"]),
                mean([float(r["acc"]) for r in recs if r["arm"] == arm and r["task"] == "fewshot"]),
            )
        for arm in ("full_none", "full_center", "full_white", "synth_none", "synth_center", "synth_white"):
            n, s = base[arm]
            ref = base["full_none"] if arm.startswith("full") else base["synth_none"]
            out.append([DATASET[c], c, arm, round(n, 4), round(s, 4),
                        round(n - ref[0], 4), round(s - ref[1], 4)])
    write("t06_ablation.csv",
          ["dataset", "criterion", "arm", "nmi", "fewshot", "d_nmi_vs_own_none", "d_fewshot_vs_own_none"], out)


# --------------------------------------------- T7 自适应分配与等预算对照
def t7_budget():
    out = []
    for r in rows(V8 / "v710_budget" / "summary.csv"):
        out.append(["v710", "pooled", r["control"], round(float(r["nmi"]), 4), round(float(r["fewshot"]), 4)])
    for r in rows(V8 / "v710_budget" / "by_shot.csv"):
        out.append([f"v710_shot{r['shots']}", r["dataset"], r["control"],
                    "", round(float(r["delta"]), 4)])
    write("t07_budget_control.csv", ["source", "dataset_or_pooled", "control", "nmi_delta_pp", "fewshot_delta_pp"], out)


# --------------------------------------------------------- T8 分 shot 表现
def t8_shots():
    out = []
    for c in CRIT:
        recs = rows(V8 / "results" / c / "runs.csv")
        for h in ("1", "5", "10"):
            a = [float(r["acc"]) for r in recs if r["method"] == "anchor"
                 and r["task"] == "fewshot" and r["shots"] == h]
            b = [float(r["acc"]) for r in recs if r["method"] == "matched_full"
                 and r["task"] == "fewshot" and r["shots"] == h]
            out.append([DATASET[c], c, int(h), round(mean(a), 4), round(mean(b), 4), round(mean(a) - mean(b), 4)])
    write("t08_shots.csv", ["dataset", "criterion", "shots", "v8", "matched_full", "delta"], out)
    for ds in ("CLEVR4", "Cards"):
        for h in (1, 5, 10):
            vals = [r[5] for r in out if r[0] == ds and r[2] == h]
            print(f"  {ds} {h}-shot 平均差值 {mean(vals):.3f} pp")


# ------------------------------------------------------------ T9 敏感性
def t9_sensitivity():
    out = []
    for r in rows(V8 / "v8_preflight_results" / "sensitivity_by_dataset.csv"):
        out.append([r["dataset"], float(r["tau"]), round(float(r["cluster"]), 4),
                    round(float(r["fewshot"]), 4), round(float(r["retention"]), 4)])
    write("t09_sensitivity.csv", ["dataset", "tau", "cluster_nmi", "fewshot_acc", "retention"], out)


# ------------------------------------------------------------ T10 效率
def t10_efficiency():
    recs = rows(EXP / "v8_efficiency" / "timings.csv")
    d = defaultdict(list)
    for r in recs:
        d[(r["criterion"], r["task"], r["method"], r["batch"])].append(float(r["ms"]))
    out = []
    for c in CRIT:
        full = max(int(r["batch"]) for r in recs if r["criterion"] == c)
        for task in ("projection", "cluster", "fewshot"):
            for b in ("1", "256", str(full)):
                nb = d.get((c, task, "native_fitmean", b))
                na = d.get((c, task, "anchor_api", b))
                if not nb or not na:
                    continue
                n, a = statistics.median(nb), statistics.median(na)
                out.append([DATASET[c], c, task, int(b), round(n, 4), round(a, 4), round(n / a, 4)])
    write("t10_efficiency.csv",
          ["dataset", "criterion", "task", "batch", "native_fitmean_ms", "v8_ms", "speedup"], out)
    meta = json.loads((EXP / "v8_efficiency" / "meta.json").read_text(encoding="utf-8"))
    (OUT / "t10_environment.json").write_text(json.dumps(dict(
        device="Intel Core i7-14650HX (16C/24T), 15.7 GB RAM, Windows 10 10.0.26300",
        versions=meta["versions"], protocol=meta["protocol"],
        baseline="native_fitmean", note="单线程 CPU，中位数，不含编码器/校准拟合/IO/下游训练"
    ), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    for fn in (t1_reproduction, t2_round1, t3_main, t4_compression, t5_controls,
               t6_ablation, t7_budget, t8_shots, t9_sensitivity, t10_efficiency):
        print(fn.__name__)
        fn()
    print("written to", OUT)
