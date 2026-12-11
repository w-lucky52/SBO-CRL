"""V5.1 诊断（按独立复审修订版）。

修正点：
1. 同时报告 Gini-Simpson 指数与真正的基尼系数；
2. 表征质量一律使用“同一保存配置”的 indices/counts/weights（不再混用重算索引）；
3. 增加完整 CRL（off）与同 k Random 的表征质量对照；
4. 增加 PC1 的类间方差占比（不把高方差方向直接解释为类别无关）；
5. 措辞：跨条件聚合相关性与条件内相关性的差异（不称辛普森悖论）。

标签只用于表征质量的度量，不参与筛选/权重/参数选择。
"""
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import pairwise_distances, silhouette_score
from sklearn.model_selection import cross_val_score

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V501 = os.path.join(REPO, "..", "experiment_results", "improvement", "v5_0_1")
sys.path[:0] = [REPO, os.path.join(REPO, "tools")]

from response_selection import (calibration_split, centered_pearson, load_dataset,  # noqa: E402
                                map_labels, response_matrix, response_variance)
from text_selection import ratio_to_count  # noqa: E402
from run_selection_eval import normalize_for_clustering  # noqa: E402

CRITS = ("color", "shape", "texture", "count")
SEED = 20261210


def load_csv(p):
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def l2n(x):
    return normalize_for_clustering(torch.from_numpy(np.asarray(x, dtype=np.float32))).numpy()


def gini_coefficient(x):
    """真正的基尼系数（平均绝对差 / 2·均值）。"""
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = x.size
    if n == 0 or x.sum() <= 0:
        return float("nan")
    cum = np.cumsum(x)
    return float((n + 1 - 2 * np.sum(cum) / cum[-1]) / n)


def gini_simpson(counts):
    p = np.asarray(counts, dtype=np.float64)
    p = p / p.sum()
    return float(1.0 - np.sum(p ** 2))


def quality(rep, y, n_sample=2000, seed=0):
    rng = np.random.default_rng(seed)
    if len(y) > n_sample:
        idx = rng.choice(len(y), n_sample, replace=False)
        rep, y = rep[idx], y[idx]
    z = l2n(rep).astype(np.float64)
    out = {}
    try:
        out["silhouette"] = float(silhouette_score(z, y))
    except Exception:  # noqa: BLE001
        out["silhouette"] = float("nan")
    d = pairwise_distances(z)
    np.fill_diagonal(d, np.inf)
    nn = np.argsort(d, axis=1)[:, :10]
    out["knn_purity"] = float(np.mean(y[nn] == y[:, None]))
    mu = z.mean(0)
    between = 0.0
    within = 0.0
    for c in np.unique(y):
        zc = z[y == c]
        between += len(zc) * ((zc.mean(0) - mu) ** 2).sum()
        within += ((zc - zc.mean(0)) ** 2).sum()
    out["fisher"] = float(between / max(within, 1e-12))
    clf = LogisticRegression(max_iter=500)
    out["probe_acc"] = float(100 * cross_val_score(clf, z, y, cv=3).mean())
    return out


def pc1_stats(R, y):
    """PC1 的方差占比与 PC1 投影中的类间方差占比。"""
    X = R - R.mean(0, keepdims=True)
    _, sv, vt = np.linalg.svd(X, full_matrices=False)
    ev = sv ** 2 / (sv ** 2).sum()
    proj = X @ vt[0]
    total = proj.var()
    between = sum(len(proj[y == c]) * (proj[y == c].mean() - proj.mean()) ** 2
                  for c in np.unique(y)) / len(proj)
    return float(ev[0]), float(between / total if total > 0 else float("nan"))


def main():
    runs = load_csv(os.path.join(V501, "reproduction", "runs.csv"))
    geo = load_csv(os.path.join(V501, "reproduction", "geometry.csv"))
    agg = load_csv(os.path.join(V501, "summaries", "aggregate.csv"))

    per = defaultdict(lambda: defaultdict(list))
    for r in runs:
        if r["status"] != "ok":
            continue
        key = (r["criterion"], r["selector"], r["assignment"], r["weight"])
        if r["task"] == "cluster":
            for m in ("nmi", "acc", "ari", "fm"):
                per[key][m].append(float(r[m]))
        else:
            per[key][f"{int(r['shots'])}shot"].append(float(r["acc"]))

    print("=" * 90)
    print("A. 响应相关分布、选中结构与表征质量（同一保存配置）")
    print("=" * 90)
    structures = {}
    for crit in CRITS:
        img, txt, labels, _ = load_dataset(os.path.join(REPO, "data", "clevr4"), crit)
        y, _ = map_labels(labels)
        R = response_matrix(img, txt)
        cal, ev, _ = calibration_split(len(y), seed=SEED)
        Sr, _ = centered_pearson(R[cal])
        M = txt.shape[0]
        k = ratio_to_count(0.5, M)
        cfgs = json.load(open(os.path.join(V501, "reproduction", f"{crit}_configs.json"),
                              encoding="utf-8"))
        base = [c for c in cfgs if c["selector"] == "response"
                and c["assignment"] == "response" and c["weight"] == "count"][0]
        rnd = [c for c in cfgs if c["selector"] == "random"
               and c["assignment"] == "response" and c["weight"] == "count"][0]
        idx = np.asarray(base["indices"], dtype=np.int64)
        cnt = np.asarray(base["counts"])
        w = np.asarray(base["weights"])
        rnd_idx = np.asarray(rnd["indices"], dtype=np.int64)
        rnd_w = np.asarray(rnd["weights"])

        iu = np.triu_indices(M, 1)
        vals = Sr[iu]
        print(f"\n[{crit}] M={M} k={k}")
        print(f"  相关分布: mean={vals.mean():+.3f} median={np.median(vals):+.3f} "
              f"p90={np.quantile(vals,0.9):+.3f} p99={np.quantile(vals,0.99):+.3f}")
        print(f"  组大小: min={cnt.min()} median={np.median(cnt):.1f} max={cnt.max()} "
              f"基尼={gini_coefficient(cnt):.3f} Gini-Simpson={gini_simpson(cnt):.3f} "
              f"权重=[{w.min():.2f},{w.max():.2f}]")
        print(f"  响应方差 median={np.median(response_variance(R[cal])):.4f}")

        reps = {
            "off": (np.arange(M), np.ones(M)),
            "random+count": (rnd_idx, rnd_w),
            "raw+count": (idx, w),
        }
        for name, (ix, wt) in reps.items():
            q = quality(R[ev][:, ix] * wt, y[ev])
            print(f"  {name:14s} sil={q['silhouette']:+.4f} knn={q['knn_purity']:.4f} "
                  f"fisher={q['fisher']:.3f} probe={q['probe_acc']:.1f}")
        structures[crit] = dict(R=R[ev], y=y[ev], M=M, k=k, idx=idx, cnt=cnt, w=w,
                                rnd_idx=rnd_idx, rnd_w=rnd_w)

    print()
    print("=" * 90)
    print("B. 几何保持 vs 下游：跨条件聚合相关性与条件内相关性")
    print("=" * 90)
    nmi_by_cfg = defaultdict(list)
    for r in runs:
        if r["status"] == "ok" and r["task"] == "cluster":
            nmi_by_cfg[r["config_id"]].append(float(r["nmi"]))
    rows = []
    for g in geo:
        if g["config_id"] not in nmi_by_cfg:
            continue
        rows.append(dict(criterion=g["criterion"], selector=g["selector"],
                         weight=g["weight"],
                         improv=float(g["l2_before"]) - float(g["l2_after"]),
                         nmi=float(np.mean(nmi_by_cfg[g["config_id"]]))))
    rho, _ = spearmanr([r["improv"] for r in rows], [r["nmi"] for r in rows])
    print(f"  聚合（跨条件，n={len(rows)}）rho={rho:+.3f}  [描述性，不作显著性推断]")
    for crit in CRITS:
        sub = [r for r in rows if r["criterion"] == crit]
        rr, _ = spearmanr([r["improv"] for r in sub], [r["nmi"] for r in sub])
        print(f"    {crit:8s} 条件内 rho={rr:+.3f} (n={len(sub)})")
    for crit in CRITS:
        sub = [r for r in rows if r["criterion"] == crit]
        bg = max(sub, key=lambda r: r["improv"])
        bn = max(sub, key=lambda r: r["nmi"])
        print(f"    {crit:8s} 几何最佳={bg['selector']:9s} NMI={bg['nmi']:.2f} | "
              f"NMI 最佳={bn['selector']:9s} NMI={bn['nmi']:.2f} "
              f"(其几何改善 {bn['improv']:+.4f})")

    print()
    print("=" * 90)
    print("C. 三环节独立贡献（四条件等权）")
    print("=" * 90)
    def num(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return float("nan")
    def get(sel, asm, w, met):
        for r in agg:
            if (r["selector"], r["assignment"], r["weight"]) == (sel, asm, w) and r["metric"] == met:
                return r
        return None
    for met in ("nmi", "acc", "ari", "1shot", "5shot", "10shot"):
        a, b = get("response", "none", "none", met), get("response", "response", "count", met)
        c = get("response", "response", "amplitude", met)
        d = get("text", "text", "count", met)
        e = get("text", "none", "none", met)
        def g(r, f):
            return num(r[f]) if r else float("nan")
        print(f"  {met:6s} 响应筛选={g(a,'delta_random'):+.3f} 文本筛选={g(e,'delta_random'):+.3f} "
              f"| 响应+count={g(b,'delta_random'):+.3f}（相对无补偿 {g(b,'delta_unweighted'):+.3f}）"
              f" | 响应+amp={g(c,'delta_random'):+.3f} | 文本+count={g(d,'delta_random'):+.3f}")

    print()
    print("=" * 90)
    print("D. 响应空间的类别结构（PC1 是否也承载类别信息）")
    print("=" * 90)
    for crit in CRITS:
        s = structures[crit]
        R, y, M = s["R"], s["y"], s["M"]
        mus = np.stack([R[y == c].mean(0) for c in np.unique(y)])
        mu_n = mus / np.linalg.norm(mus, axis=1, keepdims=True)
        cos = mu_n @ mu_n.T
        iu = np.triu_indices(len(mus), 1)
        ev1, pc1_between = pc1_stats(R, y)
        tot = ((R - R.mean(0)) ** 2).sum()
        betw = sum(len(R[y == c]) * ((R[y == c].mean(0) - R.mean(0)) ** 2).sum()
                   for c in np.unique(y))
        sel = np.zeros(M, bool)
        sel[s["idx"]] = True
        def ratio(cols):
            X = R[:, cols]
            t = ((X - X.mean(0)) ** 2).sum()
            b = sum(len(X[y == c]) * ((X[y == c].mean(0) - X.mean(0)) ** 2).sum()
                    for c in np.unique(y))
            return float(b / t)
        print(f"  [{crit}] 类均值余弦 mean={cos[iu].mean():+.3f} min={cos[iu].min():+.3f} | "
              f"PC1 方差占比={ev1:.3f} 其中类间占比={pc1_between:.3f} | "
              f"类间/总={betw/tot:.3f} 选中列={ratio(np.where(sel)[0]):.3f}")

    print()
    print("=" * 90)
    print("E. Texture 对照")
    print("=" * 90)
    for key in [("texture", "response", "response", "count"),
                ("texture", "random", "response", "count"),
                ("texture", "off", "none", "none")]:
        d = per.get(key, {})
        print(f"  {key}: NMI={np.mean(d.get('nmi',[np.nan])):.3f} "
              f"ACC={np.mean(d.get('acc',[np.nan])):.3f} "
              f"1shot={np.mean(d.get('1shot',[np.nan])):.2f} "
              f"5shot={np.mean(d.get('5shot',[np.nan])):.2f} "
              f"10shot={np.mean(d.get('10shot',[np.nan])):.2f}")


if __name__ == "__main__":
    main()
