"""文本基统计分析工具（只读缓存特征，不训练、不评测）。

对 color / shape / texture / count 四个条件分别输出：
- 原始特征维度、向量数量
- 精确重复数量与重复组
- 文本向量范数统计
- 原始余弦相似度统计（排除对角线、每对只统计一次）
- 中心化余弦相似度统计
- 指定阈值下的贪心去冗余保留数量

原始候选池与精确去重后的候选池分别统计，输出中显式区分。
结果落地为 CSV + JSON，便于论文引用与复现。

用法（在 Clustering & Few-shot 目录下）：
    python tools/analyze_text_basis.py
    python tools/analyze_text_basis.py --criteria color --thresholds 0.95 0.99
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Dict, List, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from text_selection import (  # noqa: E402
    describe,
    greedy_threshold_dedup,
    norm_stats,
    similarity_matrix,
    upper_triangle_values,
)
from text_selection.selectors import _exact_dedup  # noqa: E402  统计工具复用同一实现

CRITERIA = ("color", "shape", "texture", "count")
DEFAULT_THRESHOLDS = (0.90, 0.92, 0.95, 0.97, 0.99, 0.995)


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="text basis statistics for CRL caches")
    parser.add_argument(
        "--data-dir",
        default=os.path.join(ROOT, "data", "clevr4"),
        help="cache directory containing <criterion>_common_texts.npy",
    )
    parser.add_argument("--criteria", nargs="+", default=list(CRITERIA), choices=list(CRITERIA))
    parser.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=list(DEFAULT_THRESHOLDS),
        help="cosine thresholds for greedy dedup counts",
    )
    parser.add_argument(
        "--out-dir",
        default=os.path.join(ROOT, "..", "experiment_results", "improvement", "analysis"),
        help="output directory for CSV/JSON",
    )
    parser.add_argument("--tag", default="", help="suffix for output filenames")
    return parser.parse_args(argv)


def load_texts(data_dir: str, criterion: str) -> np.ndarray:
    path = os.path.join(data_dir, f"{criterion}_common_texts.npy")
    if not os.path.exists(path):
        raise FileNotFoundError(f"missing text cache: {path}")
    arr = np.load(path)
    if arr.ndim != 2:
        raise ValueError(f"{path} is not 2-D: shape {arr.shape}")
    if not np.isfinite(arr.astype(np.float32)).all():
        raise ValueError(f"{path} contains non-finite values")
    # 与原始脚本一致：先把缓存（float16）转成 float32，再进入计算
    return arr.astype(np.float32)


def analyze_pool(matrix: np.ndarray, pool: str, thresholds: List[float]) -> Tuple[Dict, List[Dict]]:
    """统计单个候选池（original / exact_dedup），返回 (json_dict, sweep_rows)。"""
    n, dim = matrix.shape
    out: Dict = {
        "pool": pool,
        "n_vectors": int(n),
        "dim": int(dim),
        "norm": norm_stats(matrix),
    }

    # 精确重复信息（对 original 池有意义；对已去重池恒为 0，仍然记录以示区分）
    _, dedup_diag = _exact_dedup(matrix)
    out["exact_duplicates"] = {
        "n_unique_vectors": dedup_diag["n_unique_vectors"],
        "n_duplicate_groups": dedup_diag["n_duplicate_groups"],
        "n_removed": dedup_diag["n_removed"],
        "removed_indices": dedup_diag["removed_indices"],
        "duplicate_pairs": dedup_diag["duplicate_pairs"],
    }

    sweep_rows: List[Dict] = []
    for mode in ("raw", "centered"):
        sim, sim_diag = similarity_matrix(matrix, mode=mode)
        vals = upper_triangle_values(sim)
        out[f"cosine_{mode}"] = describe(vals)
        out[f"cosine_{mode}"]["n_pairs"] = int(vals.size)
        out[f"cosine_{mode}"]["n_zero_norm_rows"] = sim_diag["n_zero_norm_rows"]
        if mode == "centered":
            out[f"cosine_{mode}"]["mean_vector_norm"] = sim_diag["mean_vector_norm"]

        for tau in thresholds:
            res = greedy_threshold_dedup(sim, tau)
            kept = int(res["indices"].size)
            sweep_rows.append(
                {
                    "pool": pool,
                    "method": "cosine_dedup" if mode == "raw" else "centered_dedup",
                    "similarity_mode": mode,
                    "threshold": tau,
                    "n_vectors": int(n),
                    "n_kept": kept,
                    "dr_removed": int(n - kept),
                    "keep_ratio": round(kept / float(n), 6),
                }
            )
    return out, sweep_rows


def flatten_rows(criterion: str, pool_stats: Dict) -> List[Dict]:
    """把嵌套统计摊平成 (criterion, pool, metric, value) 长表。"""
    rows: List[Dict] = []

    def walk(prefix: str, value):
        if isinstance(value, dict):
            for k, v in value.items():
                walk(f"{prefix}.{k}" if prefix else str(k), v)
        elif isinstance(value, (list, tuple)):
            rows.append(
                {
                    "criterion": criterion,
                    "pool": pool_stats["pool"],
                    "metric": prefix,
                    "value": json.dumps(value),
                }
            )
        else:
            rows.append(
                {
                    "criterion": criterion,
                    "pool": pool_stats["pool"],
                    "metric": prefix,
                    "value": value,
                }
            )

    for key, val in pool_stats.items():
        if key == "pool":
            continue
        walk(key, val)
    return rows


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    thresholds = sorted({float(t) for t in args.thresholds})
    os.makedirs(args.out_dir, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""

    all_json: Dict[str, Dict] = {}
    rows: List[Dict] = []
    sweep_rows: List[Dict] = []

    for criterion in args.criteria:
        texts = load_texts(args.data_dir, criterion)
        print(f"[{criterion}] n_vectors={texts.shape[0]} dim={texts.shape[1]}", flush=True)

        # 池 1：原始候选池
        orig_stats, orig_sweep = analyze_pool(texts, "original", thresholds)

        # 池 2：精确去重后的候选池（独立统计，mu 在本池上重新计算）
        kept_idx, _ = _exact_dedup(texts)
        dedup_texts = texts[kept_idx]
        dedup_stats, dedup_sweep = analyze_pool(dedup_texts, "exact_dedup", thresholds)

        all_json[criterion] = {"original": orig_stats, "exact_dedup": dedup_stats}
        for stats, sweep in ((orig_stats, orig_sweep), (dedup_stats, dedup_sweep)):
            rows.extend(flatten_rows(criterion, stats))
            for r in sweep:
                rr = dict(r)
                rr["criterion"] = criterion
                sweep_rows.append(rr)

        print(
            "    exact_dup_removed={} raw_cos_mean={:.4f} centered_cos_mean={:.4f}".format(
                orig_stats["exact_duplicates"]["n_removed"],
                orig_stats["cosine_raw"]["mean"],
                orig_stats["cosine_centered"]["mean"],
            ),
            flush=True,
        )

    stats_csv = os.path.join(args.out_dir, f"text_basis_stats{suffix}.csv")
    with open(stats_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["criterion", "pool", "metric", "value"])
        writer.writeheader()
        writer.writerows(rows)

    sweep_csv = os.path.join(args.out_dir, f"threshold_sweep{suffix}.csv")
    fieldnames = [
        "criterion",
        "pool",
        "method",
        "similarity_mode",
        "threshold",
        "n_vectors",
        "n_kept",
        "dr_removed",
        "keep_ratio",
    ]
    with open(sweep_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sweep_rows)

    stats_json = os.path.join(args.out_dir, f"text_basis_stats{suffix}.json")
    with open(stats_json, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "data_dir": os.path.abspath(args.data_dir),
                "criteria": list(args.criteria),
                "thresholds": thresholds,
                "pools": "original 与 exact_dedup 分别统计，centered 统计的均值向量在各池上重新计算",
                "stats": all_json,
            },
            fh,
            ensure_ascii=False,
            indent=2,
        )

    print(f"wrote {stats_csv}")
    print(f"wrote {sweep_csv}")
    print(f"wrote {stats_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
