"""V2.0 批量实验：自适应冗余约束代表性筛选（ARRS）的统计与对照。

    pre : shape 的 exact_dedup(295) / centered_dedup(294) 索引核对，
          以及 k=295 的补齐随机对照（修正 V1.1 里 295 vs 294 的错配）。
    d   : adaptive_dedup 的分位数-阈值-保留比例统计（不跑下游）。
    e   : 同维度对照（random / semantic_repr / fixed_rcs / arrs，raw 与 centered），
          外加 off 参考线与配对差值。

结果目录：experiment_results/improvement/v2_0/
    diagnostics/        shape 核对、fallback 汇总
    similarity_analysis/D_adaptive_stats.csv, D_quantile_stability.csv
    exploratory/        E_runs.csv, E_summary.csv, E_summary_pooled.csv, E_paired.csv

用法（在 Clustering & Few-shot 目录下）：
    python tools/run_v2_0_experiments.py --stage pre d e
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Sequence

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(ROOT, "tools")
for p in (ROOT, TOOLS):
    if p not in sys.path:
        sys.path.insert(0, p)

from text_selection import (  # noqa: E402
    greedy_threshold_dedup,
    quantile_threshold,
    ratio_to_count,
    select_text_basis,
    similarity_matrix,
    upper_triangle_values,
)
from run_selection_eval import (  # noqa: E402
    STATUS_ALGO_ERROR,
    STATUS_INVALID_NORM,
    STATUS_OK,
    InvalidNormConfig,
    build_representation,
    env_info,
    eval_clustering,
    eval_fewshot,
    load_cache,
    make_experiment_id,
)

CRITERIA = ("color", "shape", "texture", "count")
MODES = ("raw", "centered")
EVAL_SEEDS = (0, 1, 2)
SEL_SEEDS = (0, 1, 2, 3, 4)
RATIOS = (0.25, 0.50, 0.75)
SHOTS = (1, 5, 10)
QUANTILES = (0.80, 0.85, 0.90, 0.95, 0.98)
FIXED_TAU = {"raw": 0.95, "centered": 0.50}
ARRS_Q = 0.90

FIELDNAMES = [
    "experiment_id", "criterion", "method", "variant", "task", "shots", "similarity_mode",
    "threshold", "quantile", "adaptive_threshold", "ratio_target", "selection_seed",
    "keep_count", "keep_ratio", "n_original", "compression_ratio",
    "fallback_count", "fallback_ratio", "coverage_final",
    "selected_pair_mean_sim", "selected_pair_max_sim", "n_pairs_over_threshold",
    "eval_seed", "status", "warning", "cluster_n_found",
    "nmi", "acc", "ari", "fm", "selection_ms", "representation_ms", "downstream_ms",
]


class Pool:
    def __init__(self, data_dir: str, criterion: str):
        self.img, self.txt, self.labels, self.cache_meta = load_cache(data_dir, criterion)
        self.n_classes = int(len(np.unique(self.labels)))
        self.criterion = criterion


# ---------------------------------------------------------------------------
def run_config(pool: Pool, label: str, method: str, variant: str, kwargs: Dict,
               sel_seeds: Sequence[int], ratio_target: Optional[float] = None,
               with_downstream: bool = True) -> List[Dict]:
    rows: List[Dict] = []
    for sel_seed in sel_seeds:
        call_kwargs = dict(kwargs)
        call_kwargs["selection_seed"] = int(sel_seed)
        t0 = time.perf_counter()
        try:
            result = select_text_basis(pool.txt, **call_kwargs)
        except ValueError as exc:
            rows.append({"criterion": pool.criterion, "method": method, "variant": variant,
                         "selection_seed": int(sel_seed), "status": "invalid_params",
                         "warning": str(exc),
                         "selection_ms": round((time.perf_counter() - t0) * 1000, 3)})
            print(f"  [{pool.criterion}] {label} sel={sel_seed}: invalid params: {exc}", flush=True)
            continue
        sel_ms = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        texts = pool.txt if result.is_off else pool.txt[result.indices]
        rep = build_representation(pool.img, texts)
        rep_ms = (time.perf_counter() - t1) * 1000

        diag = result.diagnostics
        cfg = {
            "experiment_id": make_experiment_id(
                pool.criterion, method, call_kwargs.get("threshold"),
                result.params.get("effective_similarity_mode"), sel_seed, result.n_selected),
            "criterion": pool.criterion,
            "method": method, "variant": variant,
            "similarity_mode": result.params.get("effective_similarity_mode"),
            "threshold": call_kwargs.get("threshold"),
            "quantile": result.params.get("quantile"),
            "adaptive_threshold": diag.get("adaptive_threshold", ""),
            "ratio_target": ratio_target,
            "selection_seed": int(sel_seed),
            "keep_count": result.n_selected,
            "keep_ratio": round(result.keep_ratio, 6),
            "n_original": result.n_original,
            "compression_ratio": round(1.0 - result.keep_ratio, 6),
            "fallback_count": diag.get("fallback_count", ""),
            "fallback_ratio": diag.get("fallback_ratio", ""),
            "coverage_final": diag.get("final_coverage", ""),
            "selected_pair_mean_sim": diag.get("selected_pair_mean_sim", ""),
            "selected_pair_max_sim": diag.get("selected_pair_max_sim", ""),
            "n_pairs_over_threshold": diag.get("n_pairs_over_threshold", ""),
            "selection_ms": round(sel_ms, 3), "representation_ms": round(rep_ms, 3),
        }

        if not with_downstream:
            rows.append({**cfg, "task": "selection_only", "status": STATUS_OK})
            print(f"  [{pool.criterion}] {label} sel={sel_seed}: {result.n_original}->"
                  f"{result.n_selected} sel={sel_ms:.1f}ms", flush=True)
            continue

        t2 = time.perf_counter()
        try:
            crows, warn = eval_clustering(rep, pool.labels, EVAL_SEEDS, normalize=True)
            status = STATUS_OK
        except InvalidNormConfig as exc:
            crows, warn, status = [], str(exc), STATUS_INVALID_NORM
        except Exception as exc:  # noqa: BLE001
            crows, warn, status = [], f"{type(exc).__name__}: {exc}", STATUS_ALGO_ERROR
        dur = (time.perf_counter() - t2) * 1000
        if crows:
            for r in crows:
                rows.append({**cfg, "task": "cluster", "shots": "", "status": status,
                             "warning": warn or "", "downstream_ms": round(dur / len(crows), 3), **r})
        else:
            rows.append({**cfg, "task": "cluster", "shots": "", "eval_seed": "",
                         "status": status, "warning": warn, "downstream_ms": round(dur, 3)})

        for shots in SHOTS:
            t3 = time.perf_counter()
            try:
                frows = eval_fewshot(rep, pool.labels, EVAL_SEEDS, shots, normalize=True)
                fstatus, fwarn = STATUS_OK, ""
            except InvalidNormConfig as exc:
                frows, fstatus, fwarn = [], STATUS_INVALID_NORM, str(exc)
            except Exception as exc:  # noqa: BLE001
                frows, fstatus, fwarn = [], STATUS_ALGO_ERROR, f"{type(exc).__name__}: {exc}"
            fdur = (time.perf_counter() - t3) * 1000
            if frows:
                for r in frows:
                    rows.append({**cfg, "task": "fewshot", "shots": shots, "status": fstatus,
                                 "warning": fwarn, "downstream_ms": round(fdur / len(frows), 3), **r})
            else:
                rows.append({**cfg, "task": "fewshot", "shots": shots, "eval_seed": "",
                             "status": fstatus, "warning": fwarn, "downstream_ms": round(fdur, 3)})

        acc = [r["acc"] for r in rows if r.get("task") == "fewshot" and r.get("shots") == 10
               and r.get("acc") not in ("", None)]
        print(f"  [{pool.criterion}] {label} sel={sel_seed}: {result.n_original}->"
              f"{result.n_selected} sel={sel_ms:.1f}ms fallback={diag.get('fallback_ratio', '')} "
              f"fewshot10={np.mean(acc) if acc else 'NA'}", flush=True)
    return rows


# ---------------------------------------------------------------------------
# stage pre：shape 索引核对 + 补齐的 k=295 随机对照
# ---------------------------------------------------------------------------
def stage_pre(data_dir: str, out_dir: str) -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    check: Dict = {}
    txt = np.load(os.path.join(data_dir, "shape_common_texts.npy")).astype(np.float32)
    ex = select_text_basis(txt, method="exact_dedup")
    ce = select_text_basis(txt, method="centered_dedup", threshold=0.95)
    co = select_text_basis(txt, method="cosine_dedup", threshold=0.95)
    ex_set, ce_set = set(ex.indices.tolist()), set(ce.indices.tolist())
    check = {
        "n_original": int(txt.shape[0]),
        "exact_dedup_kept": ex.n_selected,
        "centered_dedup_tau0.95_kept": ce.n_selected,
        "cosine_dedup_tau0.95_kept": co.n_selected,
        "exact_equals_centered": bool(ex_set == ce_set),
        "centered_is_subset_of_exact": bool(ce_set <= ex_set),
        "indices_kept_by_exact_only": sorted(ex_set - ce_set),
        "index_removed_by_centered": sorted(ex_set - ce_set),
        "v1_1_mispaired_comparison": {
            "methods_compared": "exact_dedup (k=295) vs random control (k=294, matched to centered_dedup)",
            "problem": "两者保留数量不同（295 vs 294），不能作为同维度对照",
        },
        "correction": "本轮补跑 random@295（5 个筛选择子），与 exact_dedup(295) 正确配对",
    }
    with open(os.path.join(out_dir, "shape_dedup_check.json"), "w", encoding="utf-8") as fh:
        json.dump(check, fh, ensure_ascii=False, indent=2)
    print(f"[pre] shape exact={ex.n_selected} centered={ce.n_selected} "
          f"exact_only={check['indices_kept_by_exact_only']}", flush=True)

    # 补跑 k=295 的随机对照（5 个筛选择子），与 exact_dedup 正确配对
    pool = Pool(data_dir, "shape")
    rows = run_config(pool, "random@295", "random", "matched_k295",
                      {"method": "random", "keep_count": 295}, SEL_SEEDS)
    ex_rows = run_config(pool, "exact_dedup", "exact_dedup", "exact",
                         {"method": "exact_dedup"}, [0])
    rows.extend(ex_rows)
    path = os.path.join(out_dir, "shape_matched_random.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"[pre] wrote {path}", flush=True)
    return check


# ---------------------------------------------------------------------------
# stage d：adaptive_dedup 统计
# ---------------------------------------------------------------------------
def stage_d(data_dir: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    rows: List[Dict] = []
    for crit in CRITERIA:
        pool = Pool(data_dir, crit)
        n = pool.txt.shape[0]
        for mode in MODES:
            sim, sim_diag = similarity_matrix(pool.txt, mode=mode)
            for q in QUANTILES:
                t0 = time.perf_counter()
                res = select_text_basis(pool.txt, method="adaptive_dedup",
                                        quantile=q, similarity_mode=mode)
                sel_ms = (time.perf_counter() - t0) * 1000
                kept = res.indices
                sub = sim[np.ix_(kept, kept)] if kept.size > 1 else np.zeros((0, 0))
                pair_vals = upper_triangle_values(sub) if kept.size > 1 else np.array([])
                over = int((pair_vals >= res.diagnostics["adaptive_threshold"]).sum()) \
                    if pair_vals.size and res.diagnostics["adaptive_threshold"] is not None else 0
                rows.append({
                    "criterion": crit, "method": "adaptive_dedup", "similarity_mode": mode,
                    "quantile": q,
                    "adaptive_threshold": res.diagnostics["adaptive_threshold"],
                    "n_original": n, "n_kept": int(kept.size),
                    "keep_ratio": round(kept.size / n, 6),
                    "compression_ratio": round(1 - kept.size / n, 6),
                    "removed": int(n - kept.size),
                    "selected_pair_mean_sim": round(float(pair_vals.mean()), 8) if pair_vals.size else "",
                    "selected_pair_max_sim": round(float(pair_vals.max()), 8) if pair_vals.size else "",
                    "n_pairs_over_threshold": over,
                    "selection_ms": round(sel_ms, 3),
                    "n_zero_norm_rows": sim_diag["n_zero_norm_rows"],
                })
                print(f"[d] {crit} {mode} q={q}: tau={res.diagnostics['adaptive_threshold']:.4f} "
                      f"kept={kept.size}/{n} ({kept.size/n:.3f})", flush=True)

    path = os.path.join(out_dir, "D_adaptive_stats.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[d] wrote {path}", flush=True)

    # 跨条件稳定性：同一 (mode, q) 下四个条件的保留比例
    stab = []
    for mode in MODES:
        for q in QUANTILES:
            vals = [r["keep_ratio"] for r in rows if r["similarity_mode"] == mode and r["quantile"] == q]
            taus = [r["adaptive_threshold"] for r in rows if r["similarity_mode"] == mode and r["quantile"] == q]
            stab.append({
                "source": "adaptive", "similarity_mode": mode, "param": q,
                "keep_ratio_mean": round(float(np.mean(vals)), 6),
                "keep_ratio_std": round(float(np.std(vals)), 6),
                "keep_ratio_range": round(float(max(vals) - min(vals)), 6),
                "threshold_mean": round(float(np.mean(taus)), 6),
                "threshold_range": round(float(max(taus) - min(taus)), 6),
                "per_criterion": ";".join(f"{r['criterion']}={r['keep_ratio']:.3f}"
                                          for r in rows if r["similarity_mode"] == mode and r["quantile"] == q),
            })

    # 与 V1.1 固定阈值统计对照
    v11 = os.path.join(ROOT, "..", "experiment_results", "improvement", "v1_1",
                       "similarity_analysis", "C_threshold_stats.csv")
    if os.path.exists(v11):
        with open(v11, encoding="utf-8") as fh:
            fixed_rows = list(csv.DictReader(fh))
        for mode in MODES:
            taus = sorted({float(r["threshold"]) for r in fixed_rows if r["similarity_mode"] == mode})
            for tau in taus:
                vals = [float(r["keep_ratio"]) for r in fixed_rows
                        if r["similarity_mode"] == mode and float(r["threshold"]) == tau]
                stab.append({
                    "source": "fixed_v1_1", "similarity_mode": mode, "param": tau,
                    "keep_ratio_mean": round(float(np.mean(vals)), 6),
                    "keep_ratio_std": round(float(np.std(vals)), 6),
                    "keep_ratio_range": round(float(max(vals) - min(vals)), 6),
                    "threshold_mean": tau,
                    "threshold_range": 0.0,
                    "per_criterion": ";".join(f"{r['criterion']}={float(r['keep_ratio']):.3f}"
                                              for r in fixed_rows if r["similarity_mode"] == mode
                                              and float(r["threshold"]) == tau),
                })
    else:
        print(f"[d] WARNING: V1.1 threshold stats not found at {v11}", flush=True)

    path2 = os.path.join(out_dir, "D_quantile_stability.csv")
    with open(path2, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(stab[0].keys()))
        writer.writeheader()
        writer.writerows(stab)
    print(f"[d] wrote {path2}", flush=True)


# ---------------------------------------------------------------------------
# stage e：同维度对照
# ---------------------------------------------------------------------------
def stage_e(data_dir: str, out_dir: str) -> List[Dict]:
    os.makedirs(out_dir, exist_ok=True)
    rows: List[Dict] = []
    for crit in CRITERIA:
        pool = Pool(data_dir, crit)
        n = pool.txt.shape[0]
        print(f"== E[{crit}] n_text={n}", flush=True)
        rows += run_config(pool, "off", "off", "full", {"method": "off"}, [0])

        for ratio in RATIOS:
            k = ratio_to_count(ratio, n)
            tag = f"pct{int(ratio * 100)}"
            print(f"  -- ratio={ratio} -> k={k}", flush=True)
            # random 与 similarity_mode 无关，跑一次供两种模式共用
            rows += run_config(pool, f"random_{tag}", "random", tag,
                               {"method": "random", "keep_count": k}, SEL_SEEDS,
                               ratio_target=ratio)
            for mode in MODES:
                rows += run_config(pool, f"semantic_{mode}_{tag}", "semantic_repr", f"{mode}_{tag}",
                                   {"method": "semantic_repr", "keep_count": k,
                                    "similarity_mode": mode}, [0], ratio_target=ratio)
                rows += run_config(pool, f"fixed_rcs_{mode}_{tag}", "fixed_rcs", f"fixed_{mode}_{tag}",
                                   {"method": "fixed_rcs", "keep_count": k,
                                    "similarity_mode": mode,
                                    "threshold": FIXED_TAU[mode]}, [0], ratio_target=ratio)
                rows += run_config(pool, f"arrs_{mode}_{tag}", "arrs", f"arrs_{mode}_{tag}",
                                   {"method": "arrs", "keep_count": k,
                                    "similarity_mode": mode, "quantile": ARRS_Q},
                                   [0], ratio_target=ratio)
    return rows


def summarize(rows: List[Dict], path: str, group_extra: Sequence[str] = ()) -> None:
    groups: Dict[tuple, Dict[str, List[float]]] = {}
    for row in rows:
        if row.get("status") != STATUS_OK:
            continue
        key = (row["criterion"], row["method"], row["variant"], row.get("task", ""),
               str(row.get("shots", "")), row.get("similarity_mode", "") or "",
               row.get("keep_count", ""))
        key = key + tuple(str(row.get(k, "")) for k in group_extra)
        groups.setdefault(key, {"nmi": [], "acc": [], "ari": [], "fm": []})
        for metric in ("nmi", "acc", "ari", "fm"):
            v = row.get(metric)
            if v not in ("", None):
                groups[key][metric].append(float(v))

    header = ["criterion", "method", "variant", "task", "shots", "similarity_mode",
              "keep_count"] + list(group_extra)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header + ["n_runs", "nmi_mean", "nmi_std", "acc_mean", "acc_std",
                                  "ari_mean", "ari_std", "fm_mean", "fm_std"])
        for key in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
            vals = groups[key]

            def ms(x):
                if not x:
                    return "", ""
                return round(float(np.mean(x)), 4), round(float(np.std(x)), 4)

            writer.writerow([*key, len(vals["acc"]), *ms(vals["nmi"]), *ms(vals["acc"]),
                             *ms(vals["ari"]), *ms(vals["fm"])])


def paired_deltas(rows: List[Dict], path: str) -> None:
    """按评测种子配对：RandomMean(e) 先对 5 个筛选择子取均值，再算 Delta(e)。"""
    # random 指标表：(crit, ratio, mode, task, shots, eval_seed) -> [metrics over sel seeds]
    rand: Dict[tuple, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get("method") != "random" or r.get("status") != STATUS_OK:
            continue
        ratio = r.get("ratio_target")
        key = (r["criterion"], str(ratio), r.get("similarity_mode") or "", r.get("task", ""),
               str(r.get("shots", "")), str(r.get("eval_seed", "")))
        for metric in ("nmi", "acc", "ari", "fm"):
            v = r.get(metric)
            if v not in ("", None):
                rand[key][metric].append(float(v))

    out_rows = []
    for r in rows:
        if r.get("method") in ("random", "off") or r.get("status") != STATUS_OK:
            continue
        ratio = r.get("ratio_target")
        # random 与 similarity_mode 无关：对照键里的 mode 恒为空串
        key = (r["criterion"], str(ratio), "", r.get("task", ""),
               str(r.get("shots", "")), str(r.get("eval_seed", "")))
        base = rand.get(key)
        if not base:
            continue
        mode = r.get("similarity_mode") or ""
        for metric in ("nmi", "acc", "ari", "fm"):
            v = r.get(metric)
            if v in ("", None) or not base.get(metric):
                continue
            rmean = float(np.mean(base[metric]))
            out_rows.append({
                "criterion": r["criterion"], "method": r["method"], "variant": r["variant"],
                "similarity_mode": mode, "task": r.get("task", ""), "shots": r.get("shots", ""),
                "ratio_target": ratio, "keep_count": r.get("keep_count"),
                "eval_seed": r.get("eval_seed"), "metric": metric,
                "method_value": round(float(v), 4),
                "random_mean": round(rmean, 4),
                "delta": round(float(v) - rmean, 4),
                "n_random_seeds": len(base[metric]),
            })

    # 再按 (配置, metric) 汇总：均值/标准差/逐种子
    agg: Dict[tuple, List[float]] = defaultdict(list)
    for r in out_rows:
        agg[(r["criterion"], r["method"], r["variant"], r["similarity_mode"],
             r["task"], r["shots"], r["ratio_target"], r["metric"])].append(r["delta"])

    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["criterion", "method", "variant", "similarity_mode", "task", "shots",
                         "ratio_target", "metric", "n_eval_seeds", "delta_mean", "delta_std",
                         "delta_min", "delta_max"])
        for key in sorted(agg, key=lambda k: tuple(str(x) for x in k)):
            vals = agg[key]
            writer.writerow([*key, len(vals), round(float(np.mean(vals)), 4),
                             round(float(np.std(vals)), 4),
                             round(float(min(vals)), 4), round(float(max(vals)), 4)])


# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    global CRITERIA, EVAL_SEEDS, SEL_SEEDS, SHOTS, RATIOS
    parser = argparse.ArgumentParser(description="V2.0 experiments (ARRS)")
    parser.add_argument("--stage", nargs="+", default=["pre", "d", "e"],
                        choices=["pre", "d", "e"])
    parser.add_argument("--criteria", nargs="+", default=list(CRITERIA), choices=list(CRITERIA))
    parser.add_argument("--eval-seeds", nargs="+", type=int, default=list(EVAL_SEEDS))
    parser.add_argument("--sel-seeds", nargs="+", type=int, default=list(SEL_SEEDS))
    parser.add_argument("--shots", nargs="+", type=int, default=list(SHOTS))
    parser.add_argument("--ratios", nargs="+", type=float, default=list(RATIOS))
    parser.add_argument("--data-dir", default=os.path.join(ROOT, "data", "clevr4"))
    parser.add_argument("--out-root",
                        default=os.path.join(ROOT, "..", "experiment_results", "improvement", "v2_0"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    CRITERIA = tuple(args.criteria)
    EVAL_SEEDS = tuple(args.eval_seeds)
    SEL_SEEDS = tuple(args.sel_seeds)
    SHOTS = tuple(args.shots)
    RATIOS = tuple(args.ratios)

    out_root = os.path.abspath(args.out_root)
    diag_dir = os.path.join(out_root, "diagnostics")
    sim_dir = os.path.join(out_root, "similarity_analysis")
    exp_dir = os.path.join(out_root, "exploratory")
    for d in (out_root, diag_dir, sim_dir, exp_dir):
        os.makedirs(d, exist_ok=True)

    env = env_info()
    started = time.perf_counter()
    print("env:", json.dumps(env, ensure_ascii=False), flush=True)

    if "pre" in args.stage:
        stage_pre(args.data_dir, diag_dir)

    if "d" in args.stage:
        stage_d(args.data_dir, sim_dir)

    if "e" in args.stage:
        for name in ("E_runs.csv", "E_summary.csv", "E_paired.csv"):
            p = os.path.join(exp_dir, name)
            if os.path.exists(p) and not args.overwrite:
                raise SystemExit(f"refusing to overwrite {p} (pass --overwrite)")
        rows = stage_e(args.data_dir, exp_dir)
        with open(os.path.join(exp_dir, "E_runs.csv"), "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDNAMES, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        summarize(rows, os.path.join(exp_dir, "E_summary.csv"), group_extra=("selection_seed",))
        summarize(rows, os.path.join(exp_dir, "E_summary_pooled.csv"))
        paired_deltas(rows, os.path.join(exp_dir, "E_paired.csv"))
        print(f"[e] wrote {len(rows)} rows", flush=True)

    with open(os.path.join(out_root, "protocol_v2_0.json"), "w", encoding="utf-8") as fh:
        json.dump({
            "env": env,
            "eval_seeds": list(EVAL_SEEDS),
            "selection_seeds": list(SEL_SEEDS),
            "ratios": list(RATIOS),
            "shots": list(SHOTS),
            "quantiles": list(QUANTILES),
            "fixed_tau": FIXED_TAU,
            "arrs_quantile": ARRS_Q,
            "stages": list(args.stage),
            "note": "3 个评测种子的探索性实验；不做显著性宣称",
            "elapsed_s": round(time.perf_counter() - started, 2),
        }, fh, ensure_ascii=False, indent=2)
    print(f"elapsed {time.perf_counter() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
