"""V2.1：自适应阈值方案验证与方案收束。

阶段：
    fix : 修正历史 CSV 里 compress_ratio 的语义（不覆盖原文件，另存修正版）
    f   : 匹配平均保留比例的全局固定阈值 vs 条件自适应阈值（不跑下游）
    g   : 自适应阈值的 20-seed 下游验证（raw 口径，q ∈ {0.80, 0.90, 0.98}）
    h   : ARRS 两个条件依赖现象的 20-seed 复核（count/centered、texture/raw）

结果目录：experiment_results/improvement/v2_1/
    validation/         环境与缓存哈希
    threshold_matching/ F_matched.csv, F_stability.csv
    adaptive_evaluation/G_runs.csv, G_summary.csv, G_paired_rows.csv, G_paired_summary.csv
    arrs_recheck/       H_runs.csv, H_summary.csv, H_paired_rows.csv, H_paired_summary.csv
    diagnostics/        完整筛选诊断、历史字段修正版
    summaries/          跨实验汇总

用法（在 Clustering & Few-shot 目录下）：
    python tools/run_v2_1_experiments.py --stage fix f g h
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(ROOT, "tools")
for p in (ROOT, TOOLS):
    if p not in sys.path:
        sys.path.insert(0, p)

from text_selection import (  # noqa: E402
    greedy_threshold_dedup,
    ratio_to_count,
    select_text_basis,
    similarity_matrix,
    upper_triangle_values,
)
from run_selection_eval import (  # noqa: E402
    STATUS_ALGO_ERROR,
    make_config_id,
    STATUS_INVALID_NORM,
    STATUS_OK,
    InvalidNormConfig,
    build_representation,
    eval_clustering,
    eval_fewshot,
    load_cache,
    make_run_id,
    make_selection_id,
)

DATASET = "clevr4"
CRITERIA = ("color", "shape", "texture", "count")
MODES = ("raw", "centered")
F_QS = (0.80, 0.90, 0.98)
G_QS = (0.80, 0.90, 0.98)
EVAL_SEEDS = tuple(range(20))
SEL_SEEDS = tuple(range(5))
SHOTS = (1, 5, 10)
H_CASES = (("count", "centered"), ("texture", "raw"))
H_RATIOS = (0.25, 0.50, 0.75)
ARRS_Q = 0.90
FIXED_TAU = {"raw": 0.95, "centered": 0.50}

FIELDNAMES = [
    "experiment_id", "config_id", "run_id", "dataset", "criterion", "method", "variant", "task", "shots",
    "similarity_mode", "threshold", "quantile", "adaptive_threshold",
    "n_original", "n_selected", "keep_ratio", "compression_ratio",
    "selection_seed", "eval_seed", "status", "warning", "cluster_n_found",
    "nmi", "acc", "ari", "fm",
    "fallback_count", "fallback_ratio", "coverage_final",
    "selected_pair_mean_sim", "selected_pair_max_sim", "n_pairs_over_threshold",
    "selection_ms", "representation_ms", "downstream_ms",
]


# ---------------------------------------------------------------------------
# 环境与缓存
# ---------------------------------------------------------------------------
def env_info() -> Dict:
    import platform

    import scipy
    import sklearn
    import torch

    return {
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "torch_num_threads": int(torch.get_num_threads()),
        "scikit_learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", ""),
        "device": "cpu",
    }


def cache_hashes(data_dir: str) -> Dict:
    out = {}
    for criterion in CRITERIA:
        for suffix in ("_image_embedding.npy", "_common_texts.npy", "_labels.txt"):
            path = os.path.join(data_dir, f"{criterion}{suffix}")
            h = hashlib.sha256()
            with open(path, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            out[os.path.basename(path)] = {
                "sha256": h.hexdigest(),
                "size": os.path.getsize(path),
            }
    return out


# ---------------------------------------------------------------------------
def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Pool:
    def __init__(self, data_dir: str, criterion: str):
        self.img, self.txt, self.labels, self.cache_meta = load_cache(data_dir, criterion)
        self.criterion = criterion
        self.n = int(self.txt.shape[0])
        self.n_classes = int(len(np.unique(self.labels)))
        # 缓存来源留痕：文本基 / 图像特征 / 标签
        self.cache_sha256 = {
            f"{criterion}_common_texts.npy": _sha256_file(
                os.path.join(data_dir, f"{criterion}_common_texts.npy")),
            f"{criterion}_image_embedding.npy": _sha256_file(
                os.path.join(data_dir, f"{criterion}_image_embedding.npy")),
            f"{criterion}_labels.txt": _sha256_file(
                os.path.join(data_dir, f"{criterion}_labels.txt")),
        }


def _diag_payload(result, dataset: str, criterion: str, variant: str,
                  selection_ms: float, cache_sha256: Optional[Dict] = None) -> Dict:
    """统一的筛选诊断记录。不适用的字段显式标 null 并列入 not_applicable。"""
    diag = result.diagnostics or {}
    n = result.n_original
    if result.indices is None:
        keep = list(range(n))
        removed: List[int] = []
        order = keep
    else:
        keep = [int(i) for i in result.indices]
        keep_set = set(keep)
        removed = [i for i in range(n) if i not in keep_set]
        order = [int(i) for i in diag.get("selection_order", keep)]
    na = []
    for field, value in (
        ("adaptive_threshold", diag.get("adaptive_threshold")),
        ("quantile", result.params.get("quantile")),
        ("threshold", result.params.get("threshold")),
        ("fallback_count", diag.get("fallback_count")),
        ("round_gains", diag.get("round_gains")),
        ("cumulative_coverage", diag.get("cumulative_coverage")),
        ("final_coverage", diag.get("final_coverage")),
        ("selected_pair_mean_sim", diag.get("selected_pair_mean_sim")),
        ("selected_pair_max_sim", diag.get("selected_pair_max_sim")),
        ("n_pairs_over_threshold", diag.get("n_pairs_over_threshold")),
        ("similarity_distribution", diag.get("similarity_distribution")),
    ):
        if value is None:
            na.append(field)
    return {
        "experiment_id": make_selection_id(
            dataset, criterion, result.method,
            result.params.get("effective_similarity_mode"),
            result.params.get("threshold"), result.params.get("quantile"),
            result.n_selected, int(result.params.get("selection_seed", 0)),
        ),
        "dataset": dataset,
        "criterion": criterion,
        "method": result.method,
        "variant": variant,
        "params": dict(result.params),
        "effective_similarity_mode": result.params.get("effective_similarity_mode"),
        "threshold": result.params.get("threshold"),
        "quantile": result.params.get("quantile"),
        "adaptive_threshold": diag.get("adaptive_threshold"),
        "threshold_source": diag.get("threshold_source"),
        "n_original": n,
        "n_selected": result.n_selected,
        "keep_ratio": round(result.keep_ratio, 8),
        "compression_ratio": round(1.0 - result.keep_ratio, 8),
        "keep_indices": keep,
        "removed_indices": removed,
        "selection_order": order,
        "round_gains": diag.get("round_gains"),
        "cumulative_coverage": diag.get("cumulative_coverage"),
        "fallback_flags": diag.get("fallback_flags"),
        "fallback_count": diag.get("fallback_count"),
        "fallback_ratio": diag.get("fallback_ratio"),
        "round_max_redundancy": diag.get("round_max_redundancy"),
        "final_coverage": diag.get("final_coverage"),
        "selected_pair_mean_sim": diag.get("selected_pair_mean_sim"),
        "selected_pair_max_sim": diag.get("selected_pair_max_sim"),
        "n_pairs_over_threshold": diag.get("n_pairs_over_threshold"),
        "pair_over_ratio": diag.get("pair_over_ratio"),
        "similarity_distribution": diag.get("similarity_distribution"),
        "n_zero_norm_rows": diag.get("n_zero_norm_rows"),
        "indices_sha256": (
            None if result.indices is None
            else hashlib.sha256(np.asarray(result.indices, dtype=np.int64).tobytes()).hexdigest()
        ),
        "cache_sha256": cache_sha256 or {},
        "selection_ms": round(selection_ms, 3),
        "not_applicable": sorted(set(na)),
    }


def run_config(pool: Pool, method: str, variant: str, kwargs: Dict,
               sel_seeds: Sequence[int], details: Dict,
               eval_seeds: Optional[Sequence[int]] = None,
               shots: Optional[Sequence[int]] = None,
               tasks: Sequence[str] = ("cluster", "fewshot")) -> List[Dict]:
    # 默认值在调用时解析，避免函数定义时绑定全局常量（否则 --eval-seeds 无效）
    if eval_seeds is None:
        eval_seeds = EVAL_SEEDS
    if shots is None:
        shots = SHOTS
    rows: List[Dict] = []
    for sel_seed in sel_seeds:
        call = dict(kwargs)
        call["selection_seed"] = int(sel_seed)
        t0 = time.perf_counter()
        try:
            result = select_text_basis(pool.txt, **call)
        except ValueError as exc:
            rows.append({"dataset": DATASET, "criterion": pool.criterion, "method": method,
                         "variant": variant, "selection_seed": int(sel_seed),
                         "status": "invalid_params", "warning": str(exc),
                         "selection_ms": round((time.perf_counter() - t0) * 1000, 3)})
            print(f"  [{pool.criterion}] {variant} sel={sel_seed}: invalid params: {exc}", flush=True)
            continue
        sel_ms = (time.perf_counter() - t0) * 1000

        payload = _diag_payload(result, DATASET, pool.criterion, variant, sel_ms,
                                pool.cache_sha256)
        details[payload["experiment_id"]] = payload
        sel_id = payload["experiment_id"]

        t1 = time.perf_counter()
        texts = pool.txt if result.is_off else pool.txt[result.indices]
        rep = build_representation(pool.img, texts)
        rep_ms = (time.perf_counter() - t1) * 1000

        base = {
            "experiment_id": sel_id,
            "config_id": make_config_id(sel_id, variant),
            "dataset": DATASET, "criterion": pool.criterion, "method": method,
            "variant": variant,
            "similarity_mode": result.params.get("effective_similarity_mode"),
            "threshold": result.params.get("threshold"),
            "quantile": result.params.get("quantile"),
            "adaptive_threshold": payload["adaptive_threshold"],
            "n_original": result.n_original, "n_selected": result.n_selected,
            "keep_ratio": round(result.keep_ratio, 8),
            "compression_ratio": round(1.0 - result.keep_ratio, 8),
            "selection_seed": int(sel_seed),
            "fallback_count": payload["fallback_count"],
            "fallback_ratio": payload["fallback_ratio"],
            "coverage_final": payload["final_coverage"],
            "selected_pair_mean_sim": payload["selected_pair_mean_sim"],
            "selected_pair_max_sim": payload["selected_pair_max_sim"],
            "n_pairs_over_threshold": payload["n_pairs_over_threshold"],
            "selection_ms": round(sel_ms, 3), "representation_ms": round(rep_ms, 3),
        }

        if "cluster" in tasks:
            t2 = time.perf_counter()
            try:
                crows, warn = eval_clustering(rep, pool.labels, eval_seeds, normalize=True)
                status = STATUS_OK
            except InvalidNormConfig as exc:
                crows, warn, status = [], str(exc), STATUS_INVALID_NORM
            except Exception as exc:  # noqa: BLE001
                crows, warn, status = [], f"{type(exc).__name__}: {exc}", STATUS_ALGO_ERROR
            dur = (time.perf_counter() - t2) * 1000
            if crows:
                for r in crows:
                    rows.append({**base, "task": "cluster", "shots": "",
                                 "run_id": make_run_id(sel_id, "cluster", "", r["eval_seed"]),
                                 "status": status, "warning": warn or "",
                                 "downstream_ms": round(dur / len(crows), 3), **r})
            else:
                rows.append({**base, "task": "cluster", "shots": "", "eval_seed": "",
                             "run_id": make_run_id(sel_id, "cluster", "", ""),
                             "status": status, "warning": warn, "downstream_ms": round(dur, 3)})

        for shot in shots:
            t3 = time.perf_counter()
            try:
                frows = eval_fewshot(rep, pool.labels, eval_seeds, shot, normalize=True)
                fstatus, fwarn = STATUS_OK, ""
            except InvalidNormConfig as exc:
                frows, fstatus, fwarn = [], STATUS_INVALID_NORM, str(exc)
            except Exception as exc:  # noqa: BLE001
                frows, fstatus, fwarn = [], STATUS_ALGO_ERROR, f"{type(exc).__name__}: {exc}"
            fdur = (time.perf_counter() - t3) * 1000
            if frows:
                for r in frows:
                    rows.append({**base, "task": "fewshot", "shots": shot,
                                 "run_id": make_run_id(sel_id, "fewshot", shot, r["eval_seed"]),
                                 "status": fstatus, "warning": fwarn,
                                 "downstream_ms": round(fdur / len(frows), 3), **r})
            else:
                rows.append({**base, "task": "fewshot", "shots": shot, "eval_seed": "",
                             "run_id": make_run_id(sel_id, "fewshot", shot, ""),
                             "status": fstatus, "warning": fwarn, "downstream_ms": round(fdur, 3)})

        print(f"  [{pool.criterion}] {variant} sel={sel_seed}: {result.n_original}->"
              f"{result.n_selected} (keep={result.keep_ratio:.3f}) sel={sel_ms:.1f}ms "
              f"rep={rep_ms:.1f}ms rows={len(rows)}", flush=True)
    return rows


def guard_outputs(paths: Sequence[str], overwrite: bool) -> None:
    """默认禁止覆盖已有实验记录；只有显式 --overwrite 才允许。"""
    existing = [p for p in paths if os.path.exists(p)]
    if existing and not overwrite:
        raise SystemExit(
            "refusing to overwrite existing results (pass --overwrite):\n  "
            + "\n  ".join(existing)
        )


def write_rows(rows: List[Dict], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: List[Dict], path: str, extra: Sequence[str] = ()) -> None:
    groups: Dict[tuple, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get("status") != STATUS_OK:
            continue
        key = (r.get("criterion", ""), r.get("method", ""), r.get("variant", ""),
               r.get("task", ""), str(r.get("shots", "")),
               r.get("similarity_mode") or "", r.get("n_selected", ""))
        key = key + tuple(str(r.get(k, "")) for k in extra)
        for metric in ("nmi", "acc", "ari", "fm"):
            v = r.get(metric)
            if v not in (None, ""):
                groups[key][metric].append(float(v))
    header = ["criterion", "method", "variant", "task", "shots", "similarity_mode",
              "n_selected"] + list(extra)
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


# ---------------------------------------------------------------------------
# 配对差值
# ---------------------------------------------------------------------------
def build_pairs(rows: List[Dict], out_rows: str, out_summary: str) -> None:
    """按评测种子配对：A vs off、B vs 同 k 随机均值、C vs 同 k 代表性筛选。"""
    def val(r, metric):
        v = r.get(metric)
        return None if v in (None, "") else float(v)

    # 索引：同一 (criterion, task, shots, eval_seed, n_selected)
    idx: Dict[tuple, Dict[str, Dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    off_idx: Dict[tuple, Dict[str, float]] = defaultdict(dict)
    rand_acc: Dict[tuple, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    sem_idx: Dict[tuple, Dict[str, float]] = {}

    for r in rows:
        if r.get("status") != STATUS_OK:
            continue
        crit, task, shots = r.get("criterion"), r.get("task"), str(r.get("shots", ""))
        e, k = str(r.get("eval_seed", "")), r.get("n_selected", "")
        key = (crit, task, shots, e, k)
        method = r.get("method")
        variant = r.get("variant", "")
        for metric in ("nmi", "acc", "ari", "fm"):
            v = val(r, metric)
            if v is None:
                continue
            if method == "off":
                off_idx[(crit, task, shots, e)][metric] = v
            elif method == "random":
                rand_acc[key][metric].append(v)
            elif method == "semantic_repr":
                sem_idx[(crit, task, shots, e, k, metric)] = v
            else:
                idx[key][variant][metric] = v

    detail_rows = []
    for key, variants in idx.items():
        crit, task, shots, e, k = key
        for variant, metrics in variants.items():
            for metric, v in metrics.items():
                refs = []
                offv = off_idx.get((crit, task, shots, e), {}).get(metric)
                if offv is not None:
                    refs.append(("off", offv))
                rvals = rand_acc.get(key, {}).get(metric, [])
                if rvals:
                    refs.append(("random", float(np.mean(rvals))))
                semv = sem_idx.get((crit, task, shots, e, k, metric))
                if semv is not None:
                    refs.append(("semantic_repr", semv))
                for kind, ref in refs:
                    detail_rows.append({
                        "criterion": crit, "task": task, "shots": shots,
                        "eval_seed": e, "n_selected": k, "method_variant": variant,
                        "metric": metric, "reference_kind": kind,
                        "method_value": round(v, 6), "reference_value": round(ref, 6),
                        "delta": round(v - ref, 6),
                    })

    if not detail_rows:
        open(out_rows, "w", encoding="utf-8").close()
        open(out_summary, "w", encoding="utf-8").close()
        return
    with open(out_rows, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(detail_rows[0].keys()))
        writer.writeheader()
        writer.writerows(detail_rows)

    agg: Dict[tuple, List[float]] = defaultdict(list)
    for r in detail_rows:
        agg[(r["criterion"], r["method_variant"], r["task"], r["shots"],
             r["n_selected"], r["metric"], r["reference_kind"])].append(r["delta"])

    with open(out_summary, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["criterion", "method_variant", "task", "shots", "n_selected", "metric",
                         "reference_kind", "n_pairs", "delta_mean", "delta_std",
                         "delta_min", "delta_max", "ci95_low", "ci95_high"])
        for key in sorted(agg, key=lambda k: tuple(str(x) for x in k)):
            vals = np.array(agg[key], dtype=float)
            mean, std = float(vals.mean()), float(vals.std(ddof=1)) if vals.size > 1 else 0.0
            half = 2.093 * std / np.sqrt(vals.size) if vals.size > 1 else 0.0
            writer.writerow([*key, vals.size, round(mean, 4), round(std, 4),
                             round(float(vals.min()), 4), round(float(vals.max()), 4),
                             round(mean - half, 4), round(mean + half, 4)])


# ---------------------------------------------------------------------------
# stage fix：历史 compress_ratio 语义修正
# ---------------------------------------------------------------------------
HISTORICAL_CSVS = [
    ("v1_1/exploratory/A_runs.csv", "compress_ratio", "keep_ratio"),
    ("v1_1/exploratory/B_runs.csv", "compress_ratio", "keep_ratio"),
    ("v1_1/baseline/baseline20_runs.csv", "compress_ratio", "keep_ratio"),
    ("v1_1/similarity_analysis/C_threshold_stats.csv", "compress_ratio", "keep_ratio"),
    ("v2_0/exploratory/E_runs.csv", "compress_ratio", "keep_ratio"),
]


def stage_fix(out_root: str) -> None:
    out_dir = os.path.join(out_root, "diagnostics", "compression_fix")
    os.makedirs(out_dir, exist_ok=True)
    index = []
    for rel, old, new in HISTORICAL_CSVS:
        src = os.path.join(ROOT, "..", "experiment_results", "improvement", rel)
        if not os.path.exists(src):
            print(f"[fix] MISSING {src}", flush=True)
            continue
        with open(src, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            continue
        names = list(rows[0].keys())
        out_name = rel.replace("/", "__")
        dst = os.path.join(out_dir, out_name)
        with open(dst, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=names + ["compression_ratio_corrected"])
            writer.writeheader()
            for r in rows:
                try:
                    kr = float(r.get("keep_ratio") or 0.0)
                except (TypeError, ValueError):
                    kr = 0.0
                writer.writerow({**r, "compression_ratio_corrected": round(1.0 - kr, 8)})
        index.append({
            "source": f"experiment_results/improvement/{rel}",
            "corrected_copy": f"v2_1/diagnostics/compression_fix/{out_name}",
            "rows": len(rows),
            "old_field": old,
            "old_meaning_observed": "1 - k/M 被误写成 k/M（即等于 keep_ratio）",
            "corrected_field": "compression_ratio_corrected = 1 - keep_ratio",
        })
        print(f"[fix] {rel}: {len(rows)} rows -> {dst}", flush=True)

    # v2_0 的 D_adaptive_stats 当时就是 1-k/M，单独核实后记录
    d_path = os.path.join(ROOT, "..", "experiment_results", "improvement", "v2_0",
                          "similarity_analysis", "D_adaptive_stats.csv")
    d_note = "not found"
    if os.path.exists(d_path):
        with open(d_path, encoding="utf-8") as fh:
            drows = list(csv.DictReader(fh))
        ok = all(abs((1 - float(r["keep_ratio"])) - float(r["compress_ratio"])) < 1e-6 for r in drows)
        d_note = ("correct (already 1 - k/M)" if ok else "INCONSISTENT")
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as fh:
        fh.write("# compress_ratio 历史字段修正\n\n")
        fh.write("V1.0–V2.0 的 `compress_ratio` 字段实际保存的是 `k / M`（即 keep_ratio），\n")
        fh.write("与本轮统一定义 `compression_ratio = 1 - k/M` 相反。原文件未改动；\n")
        fh.write("本目录给出逐文件的修正版（新增列 `compression_ratio_corrected`）。\n\n")
        fh.write(f"- `v2_0/similarity_analysis/D_adaptive_stats.csv` 的 `compress_ratio`：{d_note}\n")
        for item in index:
            fh.write(f"- `{item['source']}`：{item['rows']} 行，旧字段 `{item['old_field']}`，"
                     f"修正版 `{item['corrected_copy']}`\n")
    with open(os.path.join(out_dir, "fix_index.json"), "w", encoding="utf-8") as fh:
        json.dump(index, fh, ensure_ascii=False, indent=2)
    print(f"[fix] wrote {out_dir}", flush=True)


# ---------------------------------------------------------------------------
# stage f：匹配平均保留比例的固定阈值
# ---------------------------------------------------------------------------
def _kept_counts_for_taus(sim: np.ndarray, grid: np.ndarray) -> np.ndarray:
    return np.array([greedy_threshold_dedup(sim, float(t))["indices"].size for t in grid],
                    dtype=np.int64)


def stage_f(data_dir: str, out_root: str, overwrite: bool = False) -> Dict:
    out_dir = os.path.join(out_root, "threshold_matching")
    os.makedirs(out_dir, exist_ok=True)
    guard_outputs([os.path.join(out_dir, "F_matched.csv"),
                   os.path.join(out_dir, "F_stability.csv")], overwrite)
    pools = {c: Pool(data_dir, c) for c in CRITERIA}
    matched_rows: List[Dict] = []
    stability_rows: List[Dict] = []

    for mode in MODES:
        sims = {c: similarity_matrix(pools[c].txt, mode=mode)[0] for c in CRITERIA}
        pair_vals = {c: upper_triangle_values(sims[c]) for c in CRITERIA}
        lo = float(min(v.min() for v in pair_vals.values()))
        hi = float(max(v.max() for v in pair_vals.values()))
        grid = np.round(np.arange(lo, hi + 1e-12, 0.001), 6)
        kept = {c: _kept_counts_for_taus(sims[c], grid) for c in CRITERIA}
        print(f"[f] mode={mode} grid=[{lo:.4f},{hi:.4f}] n={grid.size}", flush=True)

        for q in F_QS:
            adaptive = {}
            for c in CRITERIA:
                adaptive[c] = select_text_basis(pools[c].txt, method="adaptive_dedup",
                                                quantile=q, similarity_mode=mode)
            adapt_ratio = {c: adaptive[c].n_selected / pools[c].n for c in CRITERIA}
            adapt_mean = float(np.mean(list(adapt_ratio.values())))

            mean_ratio = np.mean(
                np.stack([kept[c] / pools[c].n for c in CRITERIA]), axis=0)
            err = np.abs(mean_ratio - adapt_mean)
            best = int(np.lexsort((grid, err))[0])   # 先误差最小，再阈值最小
            tau = float(grid[best])
            fixed_mean = float(mean_ratio[best])
            error = float(abs(fixed_mean - adapt_mean))

            # 局部细化：误差 > 0.001 时在 ±0.003 内用 0.0001 步长再扫一次
            if error > 0.001:
                fine = np.round(np.arange(tau - 0.003, tau + 0.003 + 1e-12, 0.0001), 6)
                fine_kept = {c: _kept_counts_for_taus(sims[c], fine) for c in CRITERIA}
                fine_mean = np.mean(np.stack([fine_kept[c] / pools[c].n for c in CRITERIA]), axis=0)
                fine_err = np.abs(fine_mean - adapt_mean)
                b2 = int(np.lexsort((fine, fine_err))[0])
                if fine_err[b2] < error:
                    tau, fixed_mean, error = float(fine[b2]), float(fine_mean[b2]), float(fine_err[b2])
                    print(f"[f] refined {mode} q={q}: tau={tau:.4f}", flush=True)

            # 固定阈值必须在同一相似度口径下筛选：raw -> cosine_dedup，centered -> centered_dedup
            fixed_method = "cosine_dedup" if mode == "raw" else "centered_dedup"
            fixed = {c: select_text_basis(pools[c].txt, method=fixed_method, threshold=tau)
                     for c in CRITERIA}
            fixed_ratio = {c: fixed[c].n_selected / pools[c].n for c in CRITERIA}

            for c in CRITERIA:
                matched_rows.append({
                    "similarity_mode": mode, "quantile": q,
                    "adaptive_threshold": adaptive[c].diagnostics.get("adaptive_threshold"),
                    "adaptive_n_selected": adaptive[c].n_selected,
                    "adaptive_keep_ratio": round(adapt_ratio[c], 6),
                    "adaptive_compression_ratio": round(1 - adapt_ratio[c], 6),
                    "fixed_threshold": tau,
                    "fixed_n_selected": fixed[c].n_selected,
                    "fixed_keep_ratio": round(fixed_ratio[c], 6),
                    "fixed_compression_ratio": round(1 - fixed_ratio[c], 6),
                    "criterion": c, "n_original": pools[c].n,
                    "note": "相同固定阈值在四个条件中共享",
                })
            for name, ratios in (("adaptive", adapt_ratio), ("fixed", fixed_ratio)):
                vals = np.array([ratios[c] for c in CRITERIA])
                stability_rows.append({
                    "similarity_mode": mode, "quantile": q, "method": name,
                    "fixed_threshold": tau if name == "fixed" else "",
                    "keep_ratio_mean": round(float(vals.mean()), 6),
                    "keep_ratio_std_ddof0": round(float(vals.std(ddof=0)), 6),
                    "keep_ratio_range": round(float(vals.max() - vals.min()), 6),
                    "keep_ratio_min": round(float(vals.min()), 6),
                    "keep_ratio_max": round(float(vals.max()), 6),
                    "match_error": round(error, 6) if name == "fixed" else "",
                    "per_criterion": ";".join(f"{c}={ratios[c]:.4f}" for c in CRITERIA),
                })
            print(f"[f] {mode} q={q}: adaptive_mean={adapt_mean:.4f} fixed_tau={tau:.4f} "
                  f"fixed_mean={fixed_mean:.4f} err={error:.4f}", flush=True)

    with open(os.path.join(out_dir, "F_matched.csv"), "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(matched_rows[0].keys()))
        writer.writeheader()
        writer.writerows(matched_rows)
    with open(os.path.join(out_dir, "F_stability.csv"), "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(stability_rows[0].keys()))
        writer.writeheader()
        writer.writerows(stability_rows)

    matched = {(r["similarity_mode"], float(r["quantile"])): float(r["fixed_threshold"])
               for r in stability_rows if r["method"] == "fixed"}
    print(f"[f] wrote {out_dir}", flush=True)
    return matched


# ---------------------------------------------------------------------------
# stage g：adaptive_dedup 的 20-seed 下游验证（raw）
# ---------------------------------------------------------------------------
def stage_g(data_dir: str, out_root: str, matched: Dict, overwrite: bool = False) -> None:
    out_dir = os.path.join(out_root, "adaptive_evaluation")
    os.makedirs(out_dir, exist_ok=True)
    guard_outputs([os.path.join(out_dir, n) for n in (
        "G_runs.csv", "G_summary.csv", "G_paired_rows.csv", "G_paired_summary.csv",
        "G_diagnostics.json", "G_matched_thresholds.json")], overwrite)
    details: Dict = {}
    rows: List[Dict] = []

    for crit in CRITERIA:
        pool = Pool(data_dir, crit)
        rows += run_config(pool, "off", "off", {"method": "off"}, [0], details)
        for q in G_QS:
            tau = matched[("raw", q)]
            adaptive = select_text_basis(pool.txt, method="adaptive_dedup",
                                         quantile=q, similarity_mode="raw")
            k_a = adaptive.n_selected
            fixed = select_text_basis(pool.txt, method="cosine_dedup", threshold=tau)
            k_f = fixed.n_selected
            print(f"[g] {crit} q={q}: adaptive k={k_a}, fixed(tau={tau:.4f}) k={k_f}", flush=True)

            rows += run_config(pool, "adaptive_dedup", f"q{q:.2f}_raw",
                               {"method": "adaptive_dedup", "quantile": q,
                                "similarity_mode": "raw"}, [0], details)
            rows += run_config(pool, "cosine_dedup", f"fixed_tau{tau:.4f}_k{k_f}",
                               {"method": "cosine_dedup", "threshold": tau}, [0], details)
            rows += run_config(pool, "random", f"rand_k{k_a}_q{q:.2f}",
                               {"method": "random", "keep_count": k_a}, SEL_SEEDS, details)
            rows += run_config(pool, "semantic_repr", f"sem_k{k_a}_q{q:.2f}",
                               {"method": "semantic_repr", "keep_count": k_a,
                                "similarity_mode": "raw"}, [0], details)
            rows += run_config(pool, "random", f"rand_k{k_f}_fixed_tau{tau:.4f}",
                               {"method": "random", "keep_count": k_f}, SEL_SEEDS, details)
            rows += run_config(pool, "semantic_repr", f"sem_k{k_f}_fixed_tau{tau:.4f}",
                               {"method": "semantic_repr", "keep_count": k_f,
                                "similarity_mode": "raw"}, [0], details)

    write_rows(rows, os.path.join(out_dir, "G_runs.csv"))
    summarize(rows, os.path.join(out_dir, "G_summary.csv"), extra=("threshold",))
    build_pairs(rows, os.path.join(out_dir, "G_paired_rows.csv"),
                os.path.join(out_dir, "G_paired_summary.csv"))
    with open(os.path.join(out_dir, "G_diagnostics.json"), "w", encoding="utf-8") as fh:
        json.dump(details, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "G_matched_thresholds.json"), "w", encoding="utf-8") as fh:
        json.dump({f"q{q}": matched[("raw", q)] for q in G_QS}, fh, ensure_ascii=False, indent=2)
    print(f"[g] wrote {len(rows)} rows", flush=True)


# ---------------------------------------------------------------------------
# stage h：ARRS 条件依赖现象复核
# ---------------------------------------------------------------------------
def stage_h(data_dir: str, out_root: str, overwrite: bool = False) -> None:
    out_dir = os.path.join(out_root, "arrs_recheck")
    os.makedirs(out_dir, exist_ok=True)
    guard_outputs([os.path.join(out_dir, n) for n in (
        "H_runs.csv", "H_summary.csv", "H_paired_rows.csv", "H_paired_summary.csv",
        "H_diagnostics.json")], overwrite)
    details: Dict = {}
    rows: List[Dict] = []

    for crit, mode in H_CASES:
        pool = Pool(data_dir, crit)
        rows += run_config(pool, "off", "off", {"method": "off"}, [0], details)
        for ratio in H_RATIOS:
            k = ratio_to_count(ratio, pool.n)
            tag = f"pct{int(ratio * 100)}"
            print(f"[h] {crit}/{mode} {tag}: k={k}", flush=True)
            rows += run_config(pool, "random", f"rand_{tag}",
                               {"method": "random", "keep_count": k}, SEL_SEEDS, details)
            rows += run_config(pool, "semantic_repr", f"sem_{tag}",
                               {"method": "semantic_repr", "keep_count": k,
                                "similarity_mode": mode}, [0], details)
            rows += run_config(pool, "fixed_rcs", f"fixed_{mode}_{tag}",
                               {"method": "fixed_rcs", "keep_count": k,
                                "similarity_mode": mode, "threshold": FIXED_TAU[mode]},
                               [0], details)
            rows += run_config(pool, "arrs", f"arrs_{mode}_{tag}",
                               {"method": "arrs", "keep_count": k, "quantile": ARRS_Q,
                                "similarity_mode": mode}, [0], details)

    write_rows(rows, os.path.join(out_dir, "H_runs.csv"))
    summarize(rows, os.path.join(out_dir, "H_summary.csv"))
    build_pairs(rows, os.path.join(out_dir, "H_paired_rows.csv"),
                os.path.join(out_dir, "H_paired_summary.csv"))
    with open(os.path.join(out_dir, "H_diagnostics.json"), "w", encoding="utf-8") as fh:
        json.dump(details, fh, ensure_ascii=False, indent=2)
    print(f"[h] wrote {len(rows)} rows", flush=True)


# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="V2.1 experiments")
    parser.add_argument("--stage", nargs="+", default=["fix", "f", "g", "h"],
                        choices=["fix", "f", "g", "h"])
    parser.add_argument("--data-dir", default=os.path.join(ROOT, "data", "clevr4"))
    parser.add_argument("--out-root",
                        default=os.path.join(ROOT, "..", "experiment_results", "improvement", "v2_1"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--eval-seeds", nargs="+", type=int, default=None)
    parser.add_argument("--sel-seeds", nargs="+", type=int, default=None)
    parser.add_argument("--shots", nargs="+", type=int, default=None)
    args = parser.parse_args(argv)

    global EVAL_SEEDS, SEL_SEEDS, SHOTS
    if args.eval_seeds:
        EVAL_SEEDS = tuple(args.eval_seeds)
    if args.sel_seeds:
        SEL_SEEDS = tuple(args.sel_seeds)
    if args.shots:
        SHOTS = tuple(args.shots)

    out_root = os.path.abspath(args.out_root)
    os.makedirs(out_root, exist_ok=True)
    for sub in ("validation", "threshold_matching", "adaptive_evaluation",
                "arrs_recheck", "diagnostics", "summaries"):
        os.makedirs(os.path.join(out_root, sub), exist_ok=True)

    started = time.perf_counter()
    env = env_info()
    with open(os.path.join(out_root, "validation", "env.json"), "w", encoding="utf-8") as fh:
        json.dump({"env": env, "stages": list(args.stage),
                   "eval_seeds": list(EVAL_SEEDS), "selection_seeds": list(SEL_SEEDS),
                   "quantiles": list(F_QS), "shots": list(SHOTS)}, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(out_root, "validation", "cache_hashes.json"), "w", encoding="utf-8") as fh:
        json.dump(cache_hashes(args.data_dir), fh, ensure_ascii=False, indent=2)
    print("env:", json.dumps(env, ensure_ascii=False), flush=True)

    if "fix" in args.stage:
        stage_fix(out_root)

    matched: Dict = {}
    if "f" in args.stage:
        matched = stage_f(data_dir=args.data_dir, out_root=out_root,
                          overwrite=args.overwrite)
    if "g" in args.stage:
        if not matched:
            with open(os.path.join(out_root, "threshold_matching", "F_stability.csv"),
                      encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            matched = {(r["similarity_mode"], float(r["quantile"])): float(r["fixed_threshold"])
                       for r in rows if r["method"] == "fixed"}
        stage_g(args.data_dir, out_root, matched, overwrite=args.overwrite)
    if "h" in args.stage:
        stage_h(args.data_dir, out_root, overwrite=args.overwrite)

    print(f"elapsed {time.perf_counter() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
