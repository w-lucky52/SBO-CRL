"""V1.1 探索性实验批量脚本（A / B / C 三个子实验）。

协作方式：复用 run_selection_eval.py 的数值路径与评测函数，只负责组织实验矩阵、
落盘配置与逐种子结果，不在本文件里重写任何归一化或指标。

    A：基线与基础方法（off / exact_dedup / cosine_dedup τ=0.95 / centered_dedup τ=0.95）
        —— 阈值方法额外配同保留数量的随机对照（5 个 selection_seed）。
    B：同维度代表性筛选（25% / 50% / 75% 保留比例）
        —— random（5 个 selection_seed）、semantic_repr(raw)、semantic_repr(centered)，
           三者保留数量完全一致。
    C：阈值与筛选强度（只做统计，不跑下游）
        —— 原始余弦 0.80/0.85/0.90/0.95/0.98；
           中心化余弦 0.10/0.20/0.30/0.50/0.70/0.90/0.95。

评测种子固定 0/1/2；筛选种子 0-4（与评测种子分别记录）。

用法（在 Clustering & Few-shot 目录下）：
    python tools/run_v1_1_experiments.py --stage a
    python tools/run_v1_1_experiments.py --stage b
    python tools/run_v1_1_experiments.py --stage c
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(ROOT, "tools")
for p in (ROOT, TOOLS):
    if p not in sys.path:
        sys.path.insert(0, p)

from text_selection import (  # noqa: E402
    greedy_threshold_dedup,
    ratio_to_count,
    similarity_matrix,
    upper_triangle_values,
)
from run_selection_eval import (  # noqa: E402
    STATUS_ALGO_ERROR,
    STATUS_INVALID_NORM,
    STATUS_OK,
    build_representation,
    env_info,
    eval_clustering,
    eval_fewshot,
    load_cache,
    make_experiment_id,
    normalize_for_clustering,
    normalize_for_fewshot,
    InvalidNormConfig,
)
from text_selection import select_text_basis  # noqa: E402

CRITERIA = ("color", "shape", "texture", "count")
EVAL_SEEDS = (0, 1, 2)
SEL_SEEDS = (0, 1, 2, 3, 4)
RATIOS = (0.25, 0.50, 0.75)
SHOTS = (1, 5, 10)
RAW_TAUS = (0.80, 0.85, 0.90, 0.95, 0.98)
CENTERED_TAUS = (0.10, 0.20, 0.30, 0.50, 0.70, 0.90, 0.95)

FIELDNAMES = [
    "experiment_id", "criterion", "method", "variant", "matched_to", "task", "shots",
    "similarity_mode", "threshold", "ratio_target", "selection_seed", "keep_count",
    "keep_ratio", "n_original", "compression_ratio", "eval_seed", "status", "warning",
    "cluster_n_found", "nmi", "acc", "ari", "fm", "selection_ms", "representation_ms",
    "downstream_ms",
]


# ---------------------------------------------------------------------------
class Pool:
    """单个条件的缓存，只加载一次。"""

    def __init__(self, data_dir: str, criterion: str):
        self.img, self.txt, self.labels, self.cache_meta = load_cache(data_dir, criterion)
        self.n_classes = int(len(np.unique(self.labels)))
        self.criterion = criterion


def evaluate_selection(pool: Pool, result, variant: str, matched_to: Optional[str],
                       cfg: Dict, sel_ms: float, rep_ms: float,
                       downstream_rows: List[Dict]) -> List[Dict]:
    """把一个筛选结果的下游指标展开成 CSV 行。"""
    common = {
        "experiment_id": cfg["experiment_id"],
        "criterion": pool.criterion,
        "method": cfg["method"],
        "variant": variant,
        "matched_to": matched_to or "",
        "similarity_mode": cfg.get("similarity_mode") or "",
        "threshold": cfg.get("threshold") if cfg.get("threshold") is not None else "",
        "ratio_target": cfg.get("ratio_target") if cfg.get("ratio_target") is not None else "",
        "selection_seed": cfg.get("selection_seed", ""),
        "keep_count": result.n_selected,
        "keep_ratio": round(result.keep_ratio, 6),
        "n_original": result.n_original,
        "compression_ratio": round(1.0 - result.keep_ratio, 6),
        "selection_ms": round(sel_ms, 3),
        "representation_ms": round(rep_ms, 3),
    }
    rows = []
    for r in downstream_rows:
        rows.append({**common, **r})
    return rows


def run_config(pool: Pool, label: str, method: str, variant: str,
               selection_kwargs: Dict, sel_seeds: Sequence[int], matched_to: Optional[str],
               with_fewshot: bool = True, ratio_target: Optional[float] = None) -> List[Dict]:
    """跑一个（方法, 配置）组合，返回 CSV 行。"""
    rows: List[Dict] = []
    for sel_seed in sel_seeds:
        kwargs = dict(selection_kwargs)
        kwargs["selection_seed"] = int(sel_seed)
        t0 = time.perf_counter()
        try:
            result = select_text_basis(pool.txt, **kwargs)
        except ValueError as exc:
            rows.append({
                "criterion": pool.criterion, "method": method, "variant": variant,
                "matched_to": matched_to or "", "selection_seed": int(sel_seed),
                "status": "invalid_params", "warning": str(exc),
                "selection_ms": round((time.perf_counter() - t0) * 1000, 3),
            })
            print(f"  [{pool.criterion}] {label} sel={sel_seed}: invalid params: {exc}", flush=True)
            continue
        sel_ms = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        texts = pool.txt if result.is_off else pool.txt[result.indices]
        rep = build_representation(pool.img, texts)
        rep_ms = (time.perf_counter() - t1) * 1000

        cfg = {
            "experiment_id": make_experiment_id(
                pool.criterion, method, kwargs.get("threshold"),
                result.params.get("effective_similarity_mode"), sel_seed, result.n_selected),
            "method": method,
            "similarity_mode": result.params.get("effective_similarity_mode"),
            "threshold": kwargs.get("threshold"),
            "ratio_target": ratio_target,
            "selection_seed": int(sel_seed),
        }

        downstream: List[Dict] = []
        # 聚类
        t2 = time.perf_counter()
        try:
            crows, warn = eval_clustering(rep, pool.labels, EVAL_SEEDS, normalize=True)
            status = STATUS_OK
        except InvalidNormConfig as exc:
            crows, warn, status = [], str(exc), STATUS_INVALID_NORM
        except Exception as exc:  # noqa: BLE001
            crows, warn, status = [], f"{type(exc).__name__}: {exc}", STATUS_ALGO_ERROR
        dur = (time.perf_counter() - t2) * 1000
        if not crows:
            downstream.append({"task": "cluster", "shots": "", "eval_seed": "",
                               "status": status, "warning": warn,
                               "downstream_ms": round(dur, 3)})
        else:
            for r in crows:
                downstream.append({"task": "cluster", "shots": "", "status": status,
                                   "warning": warn or "", **r,
                                   "downstream_ms": round(dur / len(crows), 3)})
        # Few-shot
        if with_fewshot:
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
                if not frows:
                    downstream.append({"task": "fewshot", "shots": shots, "eval_seed": "",
                                       "status": fstatus, "warning": fwarn,
                                       "downstream_ms": round(fdur, 3)})
                else:
                    for r in frows:
                        downstream.append({"task": "fewshot", "shots": shots,
                                           "status": fstatus, "warning": fwarn, **r,
                                           "downstream_ms": round(fdur / len(frows), 3)})

        rows.extend(evaluate_selection(pool, result, variant, matched_to, cfg,
                                       sel_ms, rep_ms, downstream))
        acc = [d["acc"] for d in downstream if d.get("task") == "fewshot" and d.get("shots") == 10
               and d.get("acc") not in ("", None)]
        print(f"  [{pool.criterion}] {label} sel={sel_seed}: {result.n_original}->"
              f"{result.n_selected} sel={sel_ms:.0f}ms rep={rep_ms:.0f}ms "
              f"cluster={np.mean([r['nmi'] for r in crows]) if crows else 'NA'} "
              f"fewshot10={np.mean(acc) if acc else 'NA'}", flush=True)
    return rows


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------
def summarize(rows: List[Dict], out_csv: str, by_selection_seed: bool = True) -> None:
    """汇总：by_selection_seed=True 时逐筛选种子一行；False 时把 5 个筛选种子合并。"""
    groups: Dict[tuple, Dict[str, List[float]]] = {}
    for row in rows:
        if row.get("status") != STATUS_OK:
            continue
        key = (row["criterion"], row["method"], row["variant"], row["matched_to"],
               row.get("task", ""), str(row.get("shots", "")), row.get("similarity_mode", ""),
               row.get("keep_count", ""))
        if by_selection_seed:
            key = key + (str(row.get("selection_seed", "")),)
        groups.setdefault(key, {"nmi": [], "acc": [], "ari": [], "fm": []})
        for metric in ("nmi", "acc", "ari", "fm"):
            v = row.get(metric)
            if v not in ("", None):
                groups[key][metric].append(float(v))

    header = ["criterion", "method", "variant", "matched_to", "task", "shots",
              "similarity_mode", "keep_count"]
    if by_selection_seed:
        header = header + ["selection_seed"]
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header + ["n_runs", "nmi_mean", "nmi_std", "acc_mean", "acc_std",
                                  "ari_mean", "ari_std", "fm_mean", "fm_std"])
        for key in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
            vals = groups[key]

            def ms(x):
                if not x:
                    return "", ""
                return round(float(np.mean(x)), 4), round(float(np.std(x)), 4)

            writer.writerow([*key, len(vals["acc"]),
                             *ms(vals["nmi"]), *ms(vals["acc"]),
                             *ms(vals["ari"]), *ms(vals["fm"])])


def write_rows(rows: List[Dict], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# 实验 A
# ---------------------------------------------------------------------------
def stage_a(data_dir: str, out_dir: str) -> List[Dict]:
    rows: List[Dict] = []
    for crit in CRITERIA:
        pool = Pool(data_dir, crit)
        print(f"== A[{crit}] n_text={pool.txt.shape[0]}", flush=True)

        rows += run_config(pool, "off", "off", "full",
                           {"method": "off"}, [0], None)
        rows += run_config(pool, "exact_dedup", "exact_dedup", "exact",
                           {"method": "exact_dedup"}, [0], None)

        for method, tau, variant in (("cosine_dedup", 0.95, "tau0.95"),
                                     ("centered_dedup", 0.95, "tau0.95")):
            kwargs = {"method": method, "threshold": tau}
            rows += run_config(pool, method, method, variant, kwargs, [0], None)
            # 阈值方法额外配同保留数量的随机对照（5 个筛选种子）
            probe = select_text_basis(pool.txt, **kwargs)
            rows += run_config(
                pool, f"random_matched_{method}", "random",
                f"matched_k{probe.n_selected}_tau0.95",
                {"method": "random", "keep_count": int(probe.n_selected)},
                SEL_SEEDS, matched_to=f"{method}:tau0.95")
    return rows


# ---------------------------------------------------------------------------
# 实验 B
# ---------------------------------------------------------------------------
def stage_b(data_dir: str, out_dir: str) -> List[Dict]:
    rows: List[Dict] = []
    for crit in CRITERIA:
        pool = Pool(data_dir, crit)
        n = pool.txt.shape[0]
        print(f"== B[{crit}] n_text={n}", flush=True)
        for ratio in RATIOS:
            k = ratio_to_count(ratio, n)
            tag = f"pct{int(ratio * 100)}"
            print(f"  -- ratio={ratio} -> keep_count={k}", flush=True)
            rows += run_config(pool, f"random_{tag}", "random", tag,
                               {"method": "random", "keep_count": k}, SEL_SEEDS, None,
                               ratio_target=ratio)
            rows += run_config(pool, f"semantic_raw_{tag}", "semantic_repr", f"raw_{tag}",
                               {"method": "semantic_repr", "keep_count": k,
                                "similarity_mode": "raw"}, [0], None, ratio_target=ratio)
            rows += run_config(pool, f"semantic_centered_{tag}", "semantic_repr", f"centered_{tag}",
                               {"method": "semantic_repr", "keep_count": k,
                                "similarity_mode": "centered"}, [0], None, ratio_target=ratio)
    return rows


# ---------------------------------------------------------------------------
# 实验 C：阈值统计（不跑下游）
# ---------------------------------------------------------------------------
def stage_c(data_dir: str, out_dir: str) -> List[Dict]:
    rows: List[Dict] = []
    for crit in CRITERIA:
        pool = Pool(data_dir, crit)
        print(f"== C[{crit}] n_text={pool.txt.shape[0]}", flush=True)
        for mode, taus in (("raw", RAW_TAUS), ("centered", CENTERED_TAUS)):
            sim, diag = similarity_matrix(pool.txt, mode=mode)
            pairs = upper_triangle_values(sim)
            n = sim.shape[0]
            for tau in taus:
                res = greedy_threshold_dedup(sim, tau)
                kept = res["indices"]
                cover = sim[:, kept].max(axis=1)          # 每个向量到保留集合的最大相似度
                removed = res["removed"]
                max_kept_sim = float(np.max(res["max_sim_to_kept"])) if res["max_sim_to_kept"] else np.nan
                rows.append({
                    "criterion": crit,
                    "method": "cosine_dedup" if mode == "raw" else "centered_dedup",
                    "similarity_mode": mode,
                    "threshold": tau,
                    "n_original": int(n),
                    "n_kept": int(kept.size),
                    "keep_ratio": round(kept.size / n, 6),
                    "compression_ratio": round(1 - kept.size / n, 6),
                    "n_removed": int(removed.size),
                    "max_sim_removed": round(max_kept_sim, 6) if removed.size else "",
                    "pair_mean": round(float(pairs.mean()), 6),
                    "pair_p95": round(float(np.percentile(pairs, 95)), 6),
                    "n_pairs": int(pairs.size),
                    "coverage_mean": round(float(cover.mean()), 6),
                    "coverage_min": round(float(cover.min()), 6),
                    "coverage_p5": round(float(np.percentile(cover, 5)), 6),
                    "n_zero_norm_rows": int(diag["n_zero_norm_rows"]),
                })
                print(f"  {mode} tau={tau}: kept {kept.size}/{n} "
                      f"cov_mean={cover.mean():.4f} cov_min={cover.min():.4f}", flush=True)
    return rows


# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V1.1 exploratory experiments (A/B/C)")
    parser.add_argument("--stage", nargs="+", default=["a", "b", "c"],
                        choices=["a", "b", "c"])
    parser.add_argument("--criteria", nargs="+", default=list(CRITERIA),
                        choices=list(CRITERIA))
    parser.add_argument("--eval-seeds", nargs="+", type=int, default=list(EVAL_SEEDS))
    parser.add_argument("--sel-seeds", nargs="+", type=int, default=list(SEL_SEEDS))
    parser.add_argument("--shots", nargs="+", type=int, default=list(SHOTS))
    parser.add_argument("--ratios", nargs="+", type=float, default=list(RATIOS))
    parser.add_argument("--data-dir", default=os.path.join(ROOT, "data", "clevr4"))
    parser.add_argument("--out-root",
                        default=os.path.join(ROOT, "..", "experiment_results", "improvement", "v1_1"))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    # 允许缩小规模做冒烟；正式实验用默认值
    global CRITERIA, EVAL_SEEDS, SEL_SEEDS, SHOTS, RATIOS
    CRITERIA = tuple(args.criteria)
    EVAL_SEEDS = tuple(args.eval_seeds)
    SEL_SEEDS = tuple(args.sel_seeds)
    SHOTS = tuple(args.shots)
    RATIOS = tuple(args.ratios)

    out_root = os.path.abspath(args.out_root)
    os.makedirs(out_root, exist_ok=True)
    env = env_info()
    started = time.perf_counter()
    print("env:", json.dumps(env, ensure_ascii=False), flush=True)

    plan = []
    if "a" in args.stage:
        plan.append(("a", os.path.join(out_root, "exploratory"), stage_a))
    if "b" in args.stage:
        plan.append(("b", os.path.join(out_root, "exploratory"), stage_b))
    if "c" in args.stage:
        plan.append(("c", os.path.join(out_root, "similarity_analysis"), stage_c))

    for name, out_dir, fn in plan:
        os.makedirs(out_dir, exist_ok=True)
        rows = fn(args.data_dir, out_dir)
        if name == "c":
            path = os.path.join(out_dir, f"C_threshold_stats.csv")
            if os.path.exists(path) and not args.overwrite:
                raise SystemExit(f"refusing to overwrite {path} (pass --overwrite)")
            with open(path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            print(f"wrote {path}", flush=True)
        else:
            runs_path = os.path.join(out_dir, f"{name.upper()}_runs.csv")
            sum_path = os.path.join(out_dir, f"{name.upper()}_summary.csv")
            pooled_path = os.path.join(out_dir, f"{name.upper()}_summary_pooled.csv")
            for p in (runs_path, sum_path, pooled_path):
                if os.path.exists(p) and not args.overwrite:
                    raise SystemExit(f"refusing to overwrite {p} (pass --overwrite)")
            write_rows(rows, runs_path)
            summarize(rows, sum_path, by_selection_seed=True)
            summarize(rows, pooled_path, by_selection_seed=False)
            print(f"wrote {runs_path}", flush=True)
            print(f"wrote {sum_path}", flush=True)
            print(f"wrote {pooled_path}", flush=True)

    with open(os.path.join(out_root, "protocol_v1_1.json"), "w", encoding="utf-8") as fh:
        json.dump({
            "env": env,
            "eval_seeds": list(EVAL_SEEDS),
            "selection_seeds": list(SEL_SEEDS),
            "ratios": list(RATIOS),
            "shots": list(SHOTS),
            "raw_taus": list(RAW_TAUS),
            "centered_taus": list(CENTERED_TAUS),
            "stages": list(args.stage),
            "note": "探索性实验：评测种子 0/1/2，随机筛选种子 0-4；正式 20 seed 实验未在本阶段进行",
            "elapsed_s": round(time.perf_counter() - started, 2),
        }, fh, ensure_ascii=False, indent=2)
    print(f"elapsed {time.perf_counter() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
