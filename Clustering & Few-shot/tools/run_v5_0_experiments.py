"""IR-SBO V5.0 正式复现：Response-Count + VRN（V4.2 锁定协议）。

步骤：
    reproduce : 四条件、50% 保留、校准划分 20261210（20% 校准 / 80% 评测池）、
                评测种子 0–19、Random 筛选种子 101/102/103。
                支持三种模式：
                  reuse     用 V4.2 已保存的划分/索引/权重（校验哈希后）
                  recompute 用 response_selection 重新计算，并记录与 V4.2 是否一致
                  both      两者都做（默认）
    nnls      : 在复现得到的无权重配置上做 V4.3 风格 NNLS（聚类 + 几何，可选扩展）

输出：experiment_results/improvement/v5_0/
    protocol.json / reproduction/{criterion}_*.csv|json / summaries/*.csv
    nnls/*.csv

用法（在 Clustering & Few-shot 目录下）：
    python tools/run_v5_0_experiments.py --stage reproduce --mode both \
        --v4-dir ../IR-SBO-research/extracted/V4.2_validation_results
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy
import sklearn
import torch
import threadpoolctl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from response_selection import (  # noqa: E402
    PROTOCOL_LOCKED,
    RunConfig,
    amplitude_nnls,
    build_groups,
    cache_hashes,
    calibration_pairs,
    calibration_split,
    centered_pearson,
    index_sha256,
    load_dataset,
    map_labels,
    residual_similarity,
    response_matrix,
    response_variance,
    run_id,
    scale_only_weights,
    select_indices,
    text_similarity,
    VRNFailure,
    vrn_transform,
    weights_sha256,
)
from text_selection import ratio_to_count  # noqa: E402
from run_selection_eval import (  # noqa: E402
    InvalidNormConfig,
    build_representation,
    eval_clustering,
    few_shot_split,
    linear_probe,
    normalize_for_clustering,
)
from response_selection import geometry as geometry_diag  # noqa: E402
from response_selection import anchor_split  # noqa: E402
from response_selection.nnls import geometry as nnls_geometry  # noqa: E402

CRITERIA = ("color", "shape", "texture", "count")
SPLIT_SEED = 20261210
CAL_FRACTION = 0.2
RATIO = 0.5
EVAL_SEEDS = tuple(range(20))
RANDOM_SEEDS = (101, 102, 103)
SHOTS = (1, 5, 10)
ANCHOR_SEED = 20261211
NNLS_PAIRS = 16384
NNLS_PAIR_SEED = 20261212


def _json_dump(path: str, obj) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)


def _write_csv(path: str, rows: List[Dict], fieldnames: Optional[Sequence[str]] = None) -> None:
    if not rows:
        return
    names = list(fieldnames or dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=names, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _load_rows(path: str) -> List[Dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _l2_norm(x: np.ndarray) -> np.ndarray:
    return normalize_for_clustering(torch.from_numpy(np.asarray(x, dtype=np.float32))).numpy()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="IR-SBO V5.0 reproduction")
    parser.add_argument("--stage", nargs="+", default=["reproduce"],
                        choices=["reproduce", "geometry", "nnls", "summarize"])
    parser.add_argument("--mode", default="both", choices=["reuse", "recompute", "both"])
    parser.add_argument("--dataset", default="clevr4")
    parser.add_argument("--criteria", nargs="+", default=None)
    parser.add_argument("--data-dir", default=os.path.join(ROOT, "data", "clevr4"))
    parser.add_argument("--v5-dir", default=None,
                        help="NNLS 使用 V5 自身保存的基础配置")
    parser.add_argument("--v4-dir", default=os.path.join(
        ROOT, "..", "..", "IR-SBO-research", "extracted", "V4.2_validation_results"))
    parser.add_argument("--out-root", default=os.path.join(
        ROOT, "..", "experiment_results", "improvement", "v5_0"))
    parser.add_argument("--eval-seeds", nargs="+", type=int, default=list(EVAL_SEEDS))
    parser.add_argument("--shots", nargs="+", type=int, default=list(SHOTS))
    parser.add_argument("--selection-seeds", nargs="+", type=int, default=list(RANDOM_SEEDS))
    parser.add_argument("--ratio", type=float, default=RATIO)
    parser.add_argument("--residual-rank", type=int, default=1,
                        help="H1 残差响应去掉的主方向数（固定 1，不搜索）")
    parser.add_argument("--source-dir", default=None,
                        help="summarize 的原始结果目录（默认 v5_0）")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.criteria is None:
        args.criteria = list(CRITERIA) if args.dataset == "clevr4" else ["number", "suits"]
    if args.dataset == "clevr4" and any(c not in CRITERIA for c in args.criteria):
        parser.error(f"--criteria must be within {CRITERIA} for clevr4")
    return args


def check_outputs(paths: Sequence[str], overwrite: bool) -> None:
    existing = [p for p in paths if os.path.exists(p)]
    if existing and not overwrite:
        raise SystemExit("refusing to overwrite existing results (pass --overwrite):\n  "
                         + "\n  ".join(existing))


# ---------------------------------------------------------------------------
# 配置构建
# ---------------------------------------------------------------------------
def _normalization(weight: str) -> str:
    # 幅度补偿只做聚类；其余带权/无权配置的 few-shot 走 VRN
    return "none" if weight == "amplitude" else "vrn"


def make_runconfig(cfg: Dict, dataset: str, criterion: str, fraction: float) -> RunConfig:
    return RunConfig(
        dataset=dataset, criterion=criterion, protocol=PROTOCOL_LOCKED,
        split_seed=SPLIT_SEED, calibration_fraction=fraction,
        selector=cfg["selector"], assignment=cfg["assignment"], weight=cfg["weight"],
        normalization=_normalization(cfg["weight"]),
        k=int(cfg["k"]), n_texts=int(cfg["M"]),
        selection_seed=int(cfg["selection_seed"] or 0),
        residual_rank=int(cfg.get("residual_rank") or 0),
    )


def _v4_consistency(cfg: Dict, M: int) -> Optional[Dict]:
    """重算与历史配置的对照；没有历史配置时返回 None（JSON null）。"""
    v4 = cfg.get("v4")
    if not v4:
        return None
    idx = np.asarray(cfg["indices"], dtype=np.int64)
    sidx = np.asarray(v4["indices"], dtype=np.int64)
    cnt = np.asarray(cfg["counts"], dtype=np.int64)
    scnt = np.asarray(v4["counts"], dtype=np.int64)
    w = np.asarray(cfg["weights"], dtype=np.float64)
    sw = np.asarray(v4["weights"], dtype=np.float64)
    saved_k = int(v4.get("k", -1))
    saved_M = int(v4.get("M", -1))
    sha = v4.get("indices_sha256")
    return {
        "status": "compared",
        "indices_match": bool(idx.shape == sidx.shape and np.array_equal(idx, sidx)),
        "counts_match": bool(cnt.shape == scnt.shape and np.array_equal(cnt, scnt)),
        "weights_close": bool(w.shape == sw.shape and np.allclose(w, sw, atol=1e-12)),
        "k_match": int(cfg["k"]) == saved_k,
        "M_match": int(M) == saved_M,
        "saved_indices_len_ok": bool(sidx.size == saved_k),
        "saved_counts_len_ok": bool(scnt.size == saved_k),
        "saved_weights_len_ok": bool(sw.size == saved_k),
        "indices_sha256_match": (not sha) or index_sha256(sidx) == sha,
    }


def _validate_saved_config(c: Dict, sig: Tuple, M: int, k: int, crit: str) -> None:
    """reuse 前校验历史配置：k、索引类型/范围/唯一性、计数与权重合法性。"""
    idx = np.asarray(c["indices"])
    saved_k = int(c.get("k", -1))
    expected_k = int(M) if str(c.get("selector")) == "off" else int(k)
    if int(saved_k) != expected_k:
        raise SystemExit(f"[{crit}] reuse 请求 k={k} 与历史 k={saved_k} 不符: {sig}")
    if idx.ndim != 1 or idx.dtype.kind not in ("i", "u"):
        raise SystemExit(f"[{crit}] 历史索引必须是整型一维数组: {sig}")
    idx = idx.astype(np.int64)
    if idx.size != saved_k:
        raise SystemExit(f"[{crit}] 历史索引长度 {idx.size} != k {saved_k}: {sig}")
    if int(c.get("M", -1)) != int(M):
        raise SystemExit(f"[{crit}] 历史 M={c.get('M')} 与缓存 M={M} 不符: {sig}")
    if idx.min() < 0 or idx.max() >= M:
        raise SystemExit(f"[{crit}] 历史索引越界: {sig}")
    if np.unique(idx).size != idx.size:
        raise SystemExit(f"[{crit}] 历史索引含重复: {sig}")
    cnt = np.asarray(c["counts"])
    w = np.asarray(c["weights"])
    if cnt.shape != (saved_k,) or w.shape != (saved_k,):
        raise SystemExit(f"[{crit}] 历史 counts/weights 形状不符: {sig}")
    if cnt.dtype.kind not in ("i", "u", "f") or not np.isfinite(cnt).all() or not np.all(cnt == np.floor(cnt)) or np.any(cnt < 1) or np.any(cnt > M):
        raise SystemExit(f"[{crit}] 历史 counts 必须为有限正整数且不超过 M: {sig}")
    if str(c.get("weight", "none")) == "none":
        if not np.all(cnt == 1) or not np.allclose(w, 1.0):
            raise SystemExit(f"[{crit}] 无补偿配置的 counts/weights 必须全为 1: {sig}")
    else:
        if (cnt < 1).any() or sum(int(v) for v in cnt) != int(M):
            raise SystemExit(f"[{crit}] 历史 counts 非法（需 >=1 且和为 M）: {sig}")
    if not np.isfinite(w).all() or (w <= 0).any():
        raise SystemExit(f"[{crit}] 历史权重非法（需有限且 >0）: {sig}")


def _selection_diff(configs: List[Dict], criterion: str, random_seeds: Sequence[int]) -> List[Dict]:
    """残差筛选 / 原始响应 / 随机 的索引差异。"""
    def find(sel, asm, w, rs=0):
        for c in configs:
            if (c["selector"], c["assignment"], c["weight"],
                    int(c["selection_seed"] or 0)) == (sel, asm, w, int(rs)):
                return set(np.asarray(c["indices"], dtype=np.int64).tolist())
        return None

    raw = find("response", "none", "none")
    res = find("response_residual", "none", "none")
    rows = []
    rnds = {}
    for rs in random_seeds:
        s = find("random", "none", "none", rs)
        if s is not None:
            rnds[rs] = s

    def add(pair, a, b):
        if a is None or b is None:
            return
        inter = len(a & b)
        union = len(a | b)
        rows.append({
            "criterion": criterion, "pair": pair, "k": len(a),
            "overlap": inter, "jaccard": inter / union if union else 0.0,
            "n_replaced": len(a - b),
            "indices_a_sha256": index_sha256(np.array(sorted(a), dtype=np.int64)),
            "indices_b_sha256": index_sha256(np.array(sorted(b), dtype=np.int64)),
        })

    if res is not None and raw is not None:
        add("residual_vs_raw", res, raw)
    if res is not None and rnds:
        mean = np.mean([len(res & s) / len(res) for s in rnds.values()])
        first = sorted(rnds)[0]
        add(f"residual_vs_random{first}", res, rnds[first])
        rows.append({"criterion": criterion, "pair": "residual_vs_random_mean",
                     "k": len(res), "overlap": float(mean * len(res)),
                     "jaccard": "", "n_replaced": "", "indices_a_sha256": "",
                     "indices_b_sha256": ""})
    if raw is not None and rnds:
        first = sorted(rnds)[0]
        add(f"raw_vs_random{first}", raw, rnds[first])
    return rows


def configs_for(selector: str, assignment: str, weight: str, criterion: str,
                v4_cfg: Optional[Dict], mode: str, *, M: int, k: int,
                texts, St, Sr, Rc, var, selection_seed: int = 0,
                indices: Optional[np.ndarray] = None,
                residual_sim: Optional[np.ndarray] = None) -> Tuple[Dict, Dict]:
    """返回 (v5_config, saved_v4_config_if_any)。"""
    v4 = v4_cfg if v4_cfg else None
    if mode == "reuse" and v4 is None:
        raise SystemExit("reuse 模式缺少历史配置，拒绝退回 recompute")
    use_saved = bool(mode == "reuse" and v4 is not None)
    if use_saved:
        idx = np.asarray(v4["indices"], dtype=np.int64)
        idx_sha = v4.get("indices_sha256")
        if idx_sha and index_sha256(idx) != idx_sha:
            raise SystemExit(f"saved index hash mismatch for {v4.get('config_id')}")
    elif indices is not None:
        idx = np.asarray(indices, dtype=np.int64)
    else:
        idx = select_indices(selector, n_texts=M, keep_count=k,
                             text_sim=St, response_sim=Sr,
                             response_residual_sim=residual_sim,
                             selection_seed=selection_seed, texts=texts)

    cnt = np.ones(idx.size, dtype=np.int64)
    w = np.ones(idx.size, dtype=np.float64)
    assign = None
    if weight != "none":
        sim = St if assignment == "text" else Sr
        if use_saved:
            cnt = np.asarray(v4["counts"], dtype=np.int64)
            w = np.asarray(v4["weights"], dtype=np.float64)
            assign = v4.get("assignments")
            if cnt.size != idx.size or w.size != idx.size:
                raise SystemExit(f"saved counts/weights length mismatch for {v4.get('config_id')}")
        else:
            cnt, w, diag = build_groups(sim, idx, weight, response_var=var)
            assign = diag.get("assignment")

    saved = None
    if v4 is not None:
        saved = dict(selector=v4["selector"], assignment=v4["assignment"],
                     weight=v4["weight"], selection_seed=v4["selection_seed"],
                     k=v4["k"], M=v4.get("M"), indices=v4["indices"],
                     counts=v4["counts"], weights=v4["weights"],
                     config_id=v4["config_id"],
                     indices_sha256=v4.get("indices_sha256"))
    cfg = dict(selector=selector, assignment=assignment, weight=weight,
               k=int(idx.size), M=int(M), selection_seed=int(selection_seed or 0))
    return dict(cfg, indices=idx, counts=cnt, weights=w, assignment_map=assign,
                v4=saved, v4_config_id=(v4 or {}).get("config_id"))


# ---------------------------------------------------------------------------
# 单个配置评测
# ---------------------------------------------------------------------------
def evaluate_config(*, criterion: str, dataset: str, cfg: Dict, Re: np.ndarray, ye: np.ndarray,
                    Rc: np.ndarray, y_all_n: int, n_classes: int, eval_seeds: Sequence[int],
                    shots: Sequence[int], splits: Dict, anchors, references,
                    eval_idx: np.ndarray, run_mode: str) -> Tuple[List[Dict], Dict]:
    idx = cfg["indices"]
    w = cfg["weights"]
    cnt = cfg["counts"]
    rc = make_runconfig(cfg, dataset, criterion, CAL_FRACTION)
    rows: List[Dict] = []
    base = {
        "dataset": dataset, "criterion": criterion, "protocol": PROTOCOL_LOCKED,
        "mode": run_mode, "selector": cfg["selector"], "assignment": cfg["assignment"],
        "weight": cfg["weight"], "normalization": rc.normalization,
        "selection_seed": cfg["selection_seed"], "k": int(idx.size), "M": int(cfg["M"]),
        "ratio": round(idx.size / cfg["M"], 6),
        "config_id": rc.config_id, "v4_config_id": cfg.get("v4_config_id") or "",
        "indices_sha256": index_sha256(idx), "weights_sha256": weights_sha256(w),
        "n_classes": n_classes,
        "residual_rank": int(cfg.get("residual_rank") or 0),
    }

    rep_np = (Re[:, idx] * w).astype(np.float32)
    rep = torch.from_numpy(rep_np)

    def _row(task, sh, seed, status, warning, found="", nmi="", acc="", ari="", fm=""):
        return {
            **base, "task": task, "shots": sh, "eval_seed": seed,
            "status": status, "cluster_n_found": found, "warning": warning or "",
            "nmi": nmi, "acc": acc, "ari": ari, "fm": fm,
            "run_id": run_id(base["config_id"], task,
                             None if sh in ("", None) else int(sh),
                             None if seed in ("", None) else int(seed)),
        }

    try:
        cr, warn = eval_clustering(rep, ye, list(eval_seeds))
    except InvalidNormConfig as exc:
        rows.append(_row("cluster", "", "", "invalid_norm_config", str(exc)))
    except Exception as exc:  # noqa: BLE001
        rows.append(_row("cluster", "", "", "algorithm_error", f"{type(exc).__name__}: {exc}"))
    else:
        for r in cr:
            rows.append(_row(
                "cluster", "", r["eval_seed"],
                "ok" if r["cluster_n_found"] == n_classes else "degenerate",
                warn or "", found=r["cluster_n_found"], nmi=r["nmi"],
                acc=r["acc"], ari=r["ari"], fm=r["fm"]))

    if rc.normalization == "vrn":
        feat = None
        try:
            feat = vrn_transform(Rc[:, idx], Re[:, idx], cnt)
        except VRNFailure as exc:
            for shot in shots:
                for s in eval_seeds:
                    rows.append(_row("fewshot", int(shot), int(s),
                                     "invalid_norm_config", str(exc)))
        except Exception as exc:  # noqa: BLE001
            for shot in shots:
                for s in eval_seeds:
                    rows.append(_row("fewshot", int(shot), int(s), "algorithm_error",
                                     f"{type(exc).__name__}: {exc}"))
        if feat is not None:
            for shot in shots:
                for s in eval_seeds:
                    try:
                        tr, te = splits[(int(s), int(shot))]
                        acc = linear_probe(feat[tr], ye[tr], feat[te], ye[te])
                    except Exception as exc:  # noqa: BLE001
                        rows.append(_row("fewshot", int(shot), int(s), "algorithm_error",
                                         f"{type(exc).__name__}: {exc}"))
                        continue
                    rows.append(_row("fewshot", int(shot), int(s), "ok", "",
                                     acc=100 * acc))

    geo = None
    geo_error = ""
    if cfg["weight"] != "none":
        try:
            before = nnls_geometry(Re, Re[:, idx].astype(np.float32),
                                   anchors, references, _l2_norm)
            after = nnls_geometry(Re, rep_np, anchors, references, _l2_norm)
            geo = {
                "l2_before": before["l2_nrmse"], "l2_after": after["l2_nrmse"],
                "raw_before": before["raw_nrmse"], "raw_after": after["raw_nrmse"],
                "knn_before": before["knn10"], "knn_after": after["knn10"],
                "n_anchors": after["n_anchors"], "n_references": after["n_references"],
            }
        except Exception as exc:  # noqa: BLE001
            geo_error = f"{type(exc).__name__}: {exc}"
    return rows, {
        **base,
        "counts_sha256": hashlib.sha256(cnt.astype(np.int64).tobytes()).hexdigest(),
        "count_min": int(cnt.min()) if cnt.size else 0,
        "count_max": int(cnt.max()) if cnt.size else 0,
        "weight_min": float(w.min()), "weight_max": float(w.max()),
        "normalization": rc.normalization,
        "geometry": geo,
        "geometry_error": geo_error,
    }


# ---------------------------------------------------------------------------
# 复现主流程
# ---------------------------------------------------------------------------
def stage_reproduce(args) -> None:
    out_root = os.path.abspath(args.out_root)
    repro_dir = os.path.join(out_root, "reproduction")
    summ_dir = os.path.join(out_root, "summaries")
    for d in (out_root, repro_dir, summ_dir):
        os.makedirs(d, exist_ok=True)
    check_outputs([os.path.join(repro_dir, f"{c}_runs.csv") for c in args.criteria], args.overwrite)

    protocol = {
        "protocol": PROTOCOL_LOCKED,
        "dataset": args.dataset,
        "criteria": list(args.criteria),
        "split_seed": SPLIT_SEED,
        "calibration_fraction": CAL_FRACTION,
        "ratio": args.ratio,
        "eval_seeds": list(args.eval_seeds),
        "random_selection_seeds": list(args.selection_seeds),
        "shots": list(args.shots),
        "mode": args.mode,
        "v4_dir": os.path.abspath(args.v4_dir),
        "env": _env_info(),
        "external_files_required": {
            "reuse_both": ["<v4-dir>/<criterion>_configs.json",
                           "<v4-dir>/<criterion>_split.json"],
            "nnls": ["<v5-dir or v4-dir>/<criterion>_configs.json"],
        },
        "note": "V4.2 锁定协议复现；reuse 用保存索引，recompute 重新计算",
    }
    _json_dump(os.path.join(out_root, "protocol.json"), protocol)

    all_rows: List[Dict] = []
    all_geo: List[Dict] = []
    all_diff: List[Dict] = []
    for crit in args.criteria:
        t0 = time.perf_counter()
        img, texts, labels, _ = load_dataset(args.data_dir, crit)
        y, label_diag = map_labels(labels)
        N = len(y)
        cal_idx, eval_idx, split_diag = calibration_split(N, seed=SPLIT_SEED,
                                                          fraction=CAL_FRACTION)
        saved_split = None
        if args.mode in ("reuse", "both"):
            split_path = os.path.join(args.v4_dir, f"{crit}_split.json")
            if os.path.exists(split_path):
                with open(split_path, encoding="utf-8") as fh:
                    saved_split = json.load(fh)
                s_cal = np.asarray(saved_split["calibration"], dtype=np.int64)
                s_ev = np.asarray(saved_split["evaluation"], dtype=np.int64)
                if (s_cal.size == cal_idx.size and s_ev.size == eval_idx.size
                        and set(s_cal.tolist()) == set(cal_idx.tolist())
                        and set(s_ev.tolist()) == set(eval_idx.tolist())):
                    cal_idx, eval_idx = s_cal, s_ev   # 与 V4.2 完全同序
                else:
                    raise SystemExit(f"saved split mismatch for {crit}")
            elif args.mode == "reuse":
                raise SystemExit(f"reuse mode requires {split_path}")
        R = build_representation(img, texts).numpy().astype(np.float64)
        Rc, Re = R[cal_idx], R[eval_idx]
        ye = y[eval_idx]
        M = int(texts.shape[0])
        k = ratio_to_count(args.ratio, M)
        St = text_similarity(texts)
        Sr, pearson_diag = centered_pearson(Rc)
        Sr_res, residual_diag = residual_similarity(Rc, rank=args.residual_rank)
        var = response_variance(Rc)

        # 几何诊断的锚点规模：Clevr4 用锁定值 128/1024；小数据集（Cards 冒烟）按比例缩小
        if args.dataset == "clevr4":
            anchors, references = anchor_split(len(eval_idx), seed=ANCHOR_SEED)
        else:
            n_a = min(128, max(4, len(eval_idx) // 6))
            n_b = min(1024, len(eval_idx) - n_a)
            anchors, references = anchor_split(len(eval_idx), n_anchors=n_a,
                                               n_references=n_b, seed=ANCHOR_SEED)
        splits = {(int(s), int(shot)): few_shot_split(ye, int(s), int(shot))
                  for shot in args.shots for s in args.eval_seeds}

        v4_cfgs = []
        if args.mode in ("reuse", "both"):
            v4_path = os.path.join(args.v4_dir, f"{crit}_configs.json")
            if not os.path.exists(v4_path):
                raise SystemExit(f"missing V4.2 configs: {v4_path}")
            with open(v4_path, encoding="utf-8") as fh:
                v4_cfgs = json.load(fh)
        by_sig = {(c["selector"], c["assignment"], c["weight"],
                   int(c.get("selection_seed") or 0)): c for c in v4_cfgs}

        specs = [
            ("off", "none", "none", 0),
            ("text", "none", "none", 0),
            ("response", "none", "none", 0),
            ("text", "text", "count", 0),
            ("text", "response", "count", 0),
            ("response", "response", "count", 0),
            ("response", "response", "amplitude", 0),
            ("response_residual", "none", "none", 0),
            ("response_residual", "response", "count", 0),
        ]
        for rs in args.selection_seeds:
            specs += [("random", "none", "none", rs),
                      ("random", "text", "count", rs),
                      ("random", "response", "count", rs),
                      ("random", "response", "amplitude", rs)]

        if args.mode == "reuse":
            h1_specs = [sig for sig in specs if sig[0] == "response_residual"]
            if h1_specs:
                print(f"[{crit}] reuse: H1 selector 无 V4.2 历史配置，跳过 "
                      f"{len(h1_specs)} 个（不会退回 recompute）", flush=True)
                specs = [sig for sig in specs if sig[0] != "response_residual"]
            missing = [sig for sig in specs if sig not in by_sig]
            if missing:
                raise SystemExit(f"[{crit}] reuse 模式缺少历史配置，拒绝退回 recompute: "
                                 f"{missing}")
            for sig in specs:
                _validate_saved_config(by_sig[sig], sig, M, k, crit)
            ours = cache_hashes(args.data_dir, crit)
            theirs = (saved_split or {}).get("cache_hashes") or {}
            lacking = sorted(set(ours) - set(theirs))
            if lacking:
                raise SystemExit(f"[{crit}] 历史划分缺少缓存哈希，无法校验: {lacking}")
            for name, h in ours.items():
                if theirs[name] != h:
                    raise SystemExit(f"[{crit}] 缓存与历史划分不兼容: {name}")

        configs, cfg_meta = [], []
        for selector, assignment, weight, rs in specs:
            v4 = by_sig.get((selector, assignment, weight, rs))
            cfg = configs_for(selector, assignment, weight, crit, v4, args.mode,
                              M=M, k=k, texts=texts, St=St, Sr=Sr, Rc=Rc, var=var,
                              selection_seed=rs, residual_sim=Sr_res)
            cfg["residual_rank"] = args.residual_rank if selector == "response_residual" else 0
            configs.append(cfg)

        diff_rows = _selection_diff(configs, crit, args.selection_seeds)
        all_diff.extend(diff_rows)
        rows, geos = [], []
        for cfg in configs:
            r, meta = evaluate_config(
                criterion=crit, dataset=args.dataset, cfg=cfg, Re=Re, ye=ye, Rc=Rc,
                y_all_n=N, n_classes=label_diag["n_classes"],
                eval_seeds=args.eval_seeds, shots=args.shots, splits=splits,
                anchors=anchors, references=references, eval_idx=eval_idx,
                run_mode=args.mode)
            rows.extend(r)
            if meta["geometry"] or meta["geometry_error"]:
                geos.append({**{k2: meta[k2] for k2 in (
                    "dataset", "criterion", "selector", "assignment", "weight",
                    "selection_seed", "k", "config_id", "v4_config_id")},
                    **(meta["geometry"] or {}),
                    "geometry_error": meta["geometry_error"]})
            cfg_meta.append({
                "dataset": args.dataset, "criterion": crit, "protocol": PROTOCOL_LOCKED,
                "mode": args.mode,
                "selector": cfg["selector"], "assignment": cfg["assignment"],
                "weight": cfg["weight"], "normalization": _normalization(cfg["weight"]),
                "selection_seed": cfg["selection_seed"], "k": int(cfg["indices"].size),
                "M": int(cfg["M"]), "ratio": round(cfg["indices"].size / cfg["M"], 6),
                "config_id": make_runconfig(cfg, args.dataset, crit, CAL_FRACTION).config_id,
                "v4_config_id": cfg.get("v4_config_id"),
                "residual_rank": int(cfg.get("residual_rank") or 0),
                "indices": cfg["indices"].tolist(),
                "indices_sha256": index_sha256(cfg["indices"]),
                "counts": cfg["counts"].tolist(),
                "weights": [float(v) for v in cfg["weights"]],
                "weights_sha256": weights_sha256(cfg["weights"]),
                "assignments": cfg["assignment_map"],
                "v4_consistent": _v4_consistency(cfg, M=M),
                "geometry_error": meta["geometry_error"],
            })

        split_record = {
            "criterion": crit, "protocol": PROTOCOL_LOCKED,
            "cache_hashes": cache_hashes(args.data_dir, crit),
            "n_samples": N, "n_calibration": int(cal_idx.size),
            "n_evaluation": int(eval_idx.size),
            "calibration": cal_idx.tolist(), "evaluation": eval_idx.tolist(),
            "split_sha256": split_diag["calibration_sha256"],
            "split_source": "v4_2_saved" if saved_split is not None else "recomputed",
            "labels": label_diag, "metadata": {
                "M": M, "k": k, "ratio": args.ratio,
                "pearson": pearson_diag,
                "residual": residual_diag,
                "n_classes": label_diag["n_classes"],
            },
        }
        _write_csv(os.path.join(repro_dir, f"{crit}_runs.csv"), rows)
        _write_csv(os.path.join(repro_dir, f"{crit}_geometry.csv"), geos)
        _json_dump(os.path.join(repro_dir, f"{crit}_configs.json"), cfg_meta)
        _json_dump(os.path.join(repro_dir, f"{crit}_split.json"), split_record)
        _json_dump(os.path.join(repro_dir, f"{crit}_failures.json"),
                   _failures(rows, crit) + _geometry_failures(geos, crit))
        all_rows.extend(rows)
        all_geo.extend(geos)
        print(f"[reproduce] {crit}: configs={len(cfg_meta)} rows={len(rows)} "
              f"geo={len(geos)} {time.perf_counter() - t0:.1f}s", flush=True)

    uniq = _add_run_ids(all_rows)
    if uniq["duplicates"]:
        raise SystemExit(f"run_id 不唯一：{uniq['duplicates']} 个重复（复现阶段）")
    _json_dump(os.path.join(out_root, "failures.json"), _failures(all_rows) + _geometry_failures(all_geo))
    _write_csv(os.path.join(out_root, "reproduction", "runs.csv"), all_rows)
    _write_csv(os.path.join(out_root, "reproduction", "selection_diff.csv"), all_diff)
    _write_csv(os.path.join(out_root, "reproduction", "geometry.csv"), all_geo)
    write_summaries(all_rows, summ_dir)


# ---------------------------------------------------------------------------
# 汇总与配对比较
# ---------------------------------------------------------------------------
def _metric_value(row: Dict, metric: str) -> Optional[float]:
    """聚类指标只从 task=="cluster" 取；Few-shot ACC 只从对应 shots 的 fewshot 行取。"""
    task = row.get("task")
    if metric in ("nmi", "acc", "ari", "fm"):
        if task != "cluster":
            return None
        v = row.get(metric)
        return None if v in ("", None) else float(v)
    if metric in ("1shot", "5shot", "10shot"):
        if task != "fewshot":
            return None
        try:
            row_shots = int(row.get("shots"))
        except (TypeError, ValueError):
            return None
        if row_shots != int(metric[:-4]):
            return None
        v = row.get("acc")
        return None if v in ("", None) else float(v)
    raise ValueError(metric)


METRICS = ("nmi", "acc", "ari", "fm", "1shot", "5shot", "10shot")


def _norm_seed(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _key(row: Dict) -> Tuple:
    return (row.get("criterion"), row.get("selector"), row.get("assignment"),
            row.get("weight"), _norm_seed(row.get("selection_seed")),
            _norm_seed(row.get("residual_rank")))


def _seed_means(rows: List[Dict]) -> Dict[Tuple, Dict[str, float]]:
    """每个配置、每个评测种子的指标；Random 的多个筛选种子在此保持分开。"""
    out: Dict[Tuple, Dict[str, float]] = {}
    grouped: Dict[Tuple, List[Dict]] = {}
    for r in rows:
        grouped.setdefault(_key(r), []).append(r)
    for key, rs in grouped.items():
        per_seed: Dict[int, Dict[str, List[float]]] = {}
        for r in rs:
            if r.get("status") != "ok":
                continue
            s = r.get("eval_seed")
            if s in ("", None):
                continue
            s = int(s)
            for metric in METRICS:
                v = _metric_value(r, metric)
                if v is not None:
                    per_seed.setdefault(s, {}).setdefault(metric, []).append(v)
        out[key] = {s: {m: float(np.mean(v)) for m, v in d.items()}
                    for s, d in per_seed.items()}
    return out


def _per_seed(seed_means: Dict, key: Tuple) -> Dict[int, Dict[str, float]]:
    return {int(s): d for s, d in seed_means.get(key, {}).items()}


def _paired_deltas(target: Dict[int, float], reference: Dict[int, float]) -> List[float]:
    """同一评测种子下配对：target[seed] - reference[seed]。"""
    seeds = sorted(set(target) & set(reference))
    return [target[s] - reference[s] for s in seeds]


def write_summaries(rows: List[Dict], out_dir: str) -> None:
    seed_means = _seed_means(rows)

    # Random：先在同一评测种子下对多个筛选种子取平均，再参与配对
    random_by: Dict[Tuple, Dict[int, List[float]]] = {}
    for key, per_seed in seed_means.items():
        crit, selector, assignment, weight, selection_seed, rank = key
        if selector != "random":
            continue
        for s, d in per_seed.items():
            for metric, v in d.items():
                random_by.setdefault((crit, assignment, weight, metric),
                                     {}).setdefault(int(s), []).append(v)
    random_by = {k: {s: float(np.mean(v)) for s, v in d.items()}
                 for k, d in random_by.items()}

    # off 参照：每个条件、每个指标、每个评测种子
    off_by: Dict[Tuple, Dict[int, float]] = {}
    for key, per_seed in seed_means.items():
        crit, selector, _, _, _, _ = key
        if selector != "off":
            continue
        for s, d in per_seed.items():
            for metric, v in d.items():
                off_by.setdefault((crit, metric), {})[int(s)] = v

    summary = []
    for key in sorted({_key(r) for r in rows}, key=str):
        per_seed = _per_seed(seed_means, key)
        crit, selector, assignment, weight, selection_seed, rank = key
        for metric in METRICS:
            vals = [d[metric] for d in per_seed.values() if metric in d]
            if not vals:
                continue
            summary.append({
                "criterion": crit, "selector": selector, "assignment": assignment,
                "weight": weight, "residual_rank": rank, "selection_seed": selection_seed, "metric": metric,
                "mean": float(np.mean(vals)), "std": float(np.std(vals)),
                "n_seeds": len(vals),
            })
    _write_csv(os.path.join(out_dir, "summary.csv"), summary)

    matched = []
    for key in sorted({_key(r) for r in rows if r["selector"] != "random"}, key=str):
        crit, selector, assignment, weight, selection_seed, rank = key
        per_seed = _per_seed(seed_means, key)
        for metric in METRICS:
            target = {s: d[metric] for s, d in per_seed.items() if metric in d}
            if not target:
                continue
            value = float(np.mean(list(target.values())))
            ref_random = random_by.get((crit, assignment, weight, metric), {})
            ref_off = off_by.get((crit, metric), {})
            ref_unw = {s: d[metric] for s, d in
                       _per_seed(seed_means, (crit, selector, "none", "none", selection_seed, rank)).items()
                       if metric in d}
            d_r = _paired_deltas(target, ref_random)
            d_o = _paired_deltas(target, ref_off)
            d_u = _paired_deltas(target, ref_unw)
            matched.append({
                "criterion": crit, "selector": selector, "assignment": assignment,
                "weight": weight, "residual_rank": rank, "metric": metric, "value": value,
                "random": (float(np.mean([ref_random[s] for s in sorted(set(target) & set(ref_random))]))
                           if d_r else ""),
                "off": (float(np.mean([ref_off[s] for s in sorted(set(target) & set(ref_off))]))
                        if d_o else ""),
                "unweighted": (float(np.mean([ref_unw[s] for s in sorted(set(target) & set(ref_unw))]))
                               if d_u else ""),
                "delta_random": float(np.mean(d_r)) if d_r else "",
                "delta_off": float(np.mean(d_o)) if d_o else "",
                "delta_unweighted": float(np.mean(d_u)) if d_u else "",
                "wins": int(sum(1 for x in d_r if x > 0)) if d_r else "",
                "n_paired": len(d_r),
                "seed_diff_std": float(np.std(d_r)) if d_r else "",
            })
    _write_csv(os.path.join(out_dir, "matched_comparison.csv"), matched)

    aggregate = []
    for selector, assignment, weight, rank in sorted({(r["selector"], r["assignment"], r["weight"], r["residual_rank"])
                                                for r in matched}):
        for metric in METRICS:
            rows_m = [r for r in matched
                      if (r["selector"], r["assignment"], r["weight"], r["residual_rank"])
                      == (selector, assignment, weight, rank) and r["metric"] == metric]
            if not rows_m:
                continue
            def mean_of(field):
                vals = [float(r[field]) for r in rows_m if r[field] not in ("", None)]
                return float(np.mean(vals)) if vals else ""
            aggregate.append({
                "selector": selector, "assignment": assignment, "weight": weight,
                "residual_rank": rank, "metric": metric,
                "delta_random": mean_of("delta_random"),
                "delta_off": mean_of("delta_off"),
                "delta_unweighted": mean_of("delta_unweighted"),
            })
    _write_csv(os.path.join(out_dir, "aggregate.csv"), aggregate)


# ---------------------------------------------------------------------------
# NNLS 扩展
# ---------------------------------------------------------------------------
GEO_FIELDS = ["dataset", "criterion", "selector", "assignment", "weight",
              "selection_seed", "k", "config_id", "v4_config_id",
              "l2_before", "l2_after", "raw_before", "raw_after",
              "knn_before", "knn_after", "n_anchors", "n_references"]


RUN_COLUMNS = ["run_id", "config_id", "v4_config_id", "dataset", "criterion",
               "protocol", "mode", "selector", "assignment", "weight",
               "normalization", "selection_seed", "k", "M", "ratio",
               "task", "shots", "eval_seed", "status", "cluster_n_found",
               "nmi", "acc", "ari", "fm", "warning", "indices_sha256",
               "weights_sha256", "residual_rank"]


def _env_info() -> Dict:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "torch": torch.__version__,
        "threadpoolctl": getattr(threadpoolctl, "__version__", ""),
        "platform": platform.platform(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "torch_num_threads": torch.get_num_threads(),
    }


def _add_run_ids(rows: List[Dict]) -> Dict:
    """为每一行生成并校验 run_id；返回唯一性统计。"""
    for r in rows:
        if r.get("run_id"):
            continue
        shots = str(r.get("shots", "")).strip()
        seed = str(r.get("eval_seed", "")).strip()
        r["run_id"] = run_id(
            r.get("config_id", ""), r.get("task", ""),
            int(shots) if shots not in ("", "None") else None,
            int(seed) if seed not in ("", "None") else None,
        )
    ids = [r["run_id"] for r in rows]
    dup = len(ids) - len(set(ids))
    return {"n_rows": len(ids), "n_unique": len(set(ids)), "duplicates": dup}


def _failures(rows: List[Dict], criterion: Optional[str] = None) -> List[Dict]:
    """由实际记录生成 failures（只收 invalid_norm_config / algorithm_error）。"""
    out = []
    for r in rows:
        if r.get("status") not in ("invalid_norm_config", "algorithm_error"):
            continue
        if criterion is not None and r.get("criterion") != criterion:
            continue
        out.append({
            "run_id": r.get("run_id"), "config_id": r.get("config_id"),
            "criterion": r.get("criterion"), "task": r.get("task"),
            "shots": r.get("shots"), "eval_seed": r.get("eval_seed"),
            "status": r.get("status"), "warning": r.get("warning"),
        })
    return out


def _geometry_failures(rows: List[Dict], criterion: Optional[str] = None) -> List[Dict]:
    """Geometry is diagnostic only; do not add failures to downstream metric rows."""
    return [{"run_id": run_id(r["config_id"], "geometry", None, None),
             "config_id": r["config_id"], "criterion": r["criterion"],
             "task": "geometry", "shots": "", "eval_seed": "",
             "status": "geometry_error", "warning": r["geometry_error"]}
            for r in rows if r.get("geometry_error") and
            (criterion is None or r.get("criterion") == criterion)]


def _read_geometry_failures(path: str, criterion: Optional[str] = None) -> List[Dict]:
    return _geometry_failures(_load_rows(path), criterion) if os.path.isfile(path) else []


def _eval_nnls_clustering(rep, ye, eval_seeds):
    try:
        cr, warn = eval_clustering(torch.from_numpy(rep), ye, list(eval_seeds))
        return cr, warn, "ok" if cr else "algorithm_error"
    except InvalidNormConfig as exc:
        return [], str(exc), "invalid_norm_config"
    except Exception as exc:  # noqa: BLE001
        return [], f"{type(exc).__name__}: {exc}", "algorithm_error"


def stage_summarize(args) -> None:
    """用已有原始 runs.csv 重新生成汇总（不重跑实验），写入独立目录。"""
    import shutil

    src = os.path.abspath(args.source_dir or os.path.join(
        ROOT, "..", "experiment_results", "improvement", "v5_0"))
    dst = os.path.abspath(args.out_root)
    repro_src = os.path.join(src, "reproduction")
    repro_dst = os.path.join(dst, "reproduction")
    summ_dst = os.path.join(dst, "summaries")
    for d in (dst, repro_dst, summ_dst):
        os.makedirs(d, exist_ok=True)
    check_outputs([os.path.join(repro_dst, "runs.csv")], args.overwrite)

    rows = _load_rows(os.path.join(repro_src, "runs.csv"))
    uniq = _add_run_ids(rows)
    if uniq["duplicates"]:
        raise SystemExit(f"run_id 不唯一：{uniq['duplicates']} 个重复")
    for name in os.listdir(repro_src):
        if name.endswith(("_configs.json", "_split.json", "_geometry.csv",
                          "_failures.json", "geometry.csv")):
            shutil.copy2(os.path.join(repro_src, name), os.path.join(repro_dst, name))
    _write_csv(os.path.join(repro_dst, "runs.csv"), rows,
               list(dict.fromkeys(RUN_COLUMNS + [k for r in rows for k in r])))

    failures = _failures(rows) + _read_geometry_failures(os.path.join(repro_src, "geometry.csv"))
    _json_dump(os.path.join(dst, "failures.json"), failures)
    for crit in sorted({r.get("criterion") for r in rows if r.get("criterion")}):
        _json_dump(os.path.join(repro_dst, f"{crit}_failures.json"),
                   _failures(rows, crit) + _read_geometry_failures(
                       os.path.join(repro_src, "geometry.csv"), crit))

    status_counts = {}
    for r in rows:
        status_counts[r.get("status", "")] = status_counts.get(r.get("status", ""), 0) + 1
    src_sha = hashlib.sha256(open(os.path.join(repro_src, "runs.csv"), "rb").read()).hexdigest()

    # NNLS：同样补 run_id，并生成聚类汇总
    nnls_src = os.path.join(src, "nnls")
    nnls_info = None
    if os.path.isdir(nnls_src) and os.path.exists(os.path.join(nnls_src, "runs.csv")):
        nnls_rows = _load_rows(os.path.join(nnls_src, "runs.csv"))
        nnls_uniq = _add_run_ids(nnls_rows)
        if nnls_uniq["duplicates"]:
            raise SystemExit(f"NNLS run_id 不唯一：{nnls_uniq['duplicates']} 个重复")
        nn_dst = os.path.join(dst, "nnls")
        os.makedirs(nn_dst, exist_ok=True)
        _write_csv(os.path.join(nn_dst, "runs.csv"), nnls_rows,
                   list(dict.fromkeys(RUN_COLUMNS + [k for r in nnls_rows for k in r])))
        for name in os.listdir(nnls_src):
            if name.endswith(("_geometry.csv", "geometry.csv", "_meta.json")):
                shutil.copy2(os.path.join(nnls_src, name), os.path.join(nn_dst, name))
        clusters = []
        for r in nnls_rows:
            if r.get("task") != "cluster" or r.get("status") != "ok":
                continue
            clusters.append(r)
        summary = []
        for crit in sorted({r["criterion"] for r in clusters}):
            for selector in sorted({r["selector"] for r in clusters if r["criterion"] == crit}):
                for method in sorted({r["method"] for r in clusters
                                      if r["criterion"] == crit and r["selector"] == selector}):
                    eligible = [r for r in clusters if (r["criterion"], r["selector"], r["method"])
                                == (crit, selector, method)]
                    for rank in sorted({_norm_seed(r.get("residual_rank")) for r in eligible}):
                        sub = [r for r in eligible if _norm_seed(r.get("residual_rank")) == rank]
                        row = {"criterion": crit, "selector": selector, "method": method,
                               "residual_rank": rank, "k": int(float(sub[0]["k"])), "n_seeds": len(sub)}
                        for metric in ("nmi", "acc", "ari", "fm"):
                            row[metric] = float(np.mean([float(r[metric]) for r in sub]))
                        row["active"] = int(float(sub[0]["active"]))
                        summary.append(row)
        _write_csv(os.path.join(nn_dst, "cluster_summary.csv"), summary)
        nn_failures = _failures(nnls_rows) + _read_geometry_failures(os.path.join(nnls_src, "geometry.csv"))
        _json_dump(os.path.join(nn_dst, "failures.json"), nn_failures)
        nnls_info = {**nnls_uniq, "failures": len(nn_failures)}

    write_summaries(rows, summ_dst)

    _json_dump(os.path.join(dst, "summarize_meta.json"), {
        "source_dir": src,
        "source_runs_sha256": src_sha,
        "n_rows": uniq["n_rows"],
        "run_id_unique": uniq["duplicates"] == 0,
        "unique_run_id": uniq["n_unique"],
        "status_counts": status_counts,
        "failures": len(failures),
        "nnls": nnls_info,
        "env": _env_info(),
        "note": ("V5.0.1 修正：聚类指标仅取 task=cluster，Few-shot ACC 按 shots 区分；"
                 "Random 在同一评测种子内对筛选种子平均后配对"),
    })
    print(f"[summarize] rows={uniq['n_rows']} unique_run_id={uniq['n_unique']} "
          f"failures={len(failures)} -> {dst}", flush=True)


def stage_geometry(args) -> None:
    """只重算几何诊断（读取已保存的配置与划分，不重跑聚类/分类）。"""
    out_root = os.path.abspath(args.out_root)
    repro_dir = os.path.join(out_root, "reproduction")
    target = os.path.join(repro_dir, "geometry.csv")
    check_outputs([target], args.overwrite)
    rows = []
    for crit in args.criteria:
        img, texts, _, _ = load_dataset(args.data_dir, crit)
        with open(os.path.join(repro_dir, f"{crit}_split.json"), encoding="utf-8") as fh:
            split = json.load(fh)
        ev = np.asarray(split["evaluation"], dtype=np.int64)
        R = build_representation(img, texts).numpy().astype(np.float64)
        Re = R[ev]
        if args.dataset == "clevr4":
            anchors, references = anchor_split(len(ev), seed=ANCHOR_SEED)
        else:
            n_a = min(128, max(4, len(ev) // 6))
            n_b = min(1024, len(ev) - n_a)
            anchors, references = anchor_split(len(ev), n_anchors=n_a,
                                               n_references=n_b, seed=ANCHOR_SEED)
        with open(os.path.join(repro_dir, f"{crit}_configs.json"), encoding="utf-8") as fh:
            cfgs = json.load(fh)
        for c in cfgs:
            if c["weight"] == "none":
                continue
            idx = np.asarray(c["indices"], dtype=np.int64)
            w = np.asarray(c["weights"], dtype=np.float64)
            before = nnls_geometry(Re, Re[:, idx].astype(np.float32),
                                   anchors, references, _l2_norm)
            after = nnls_geometry(Re, (Re[:, idx] * w).astype(np.float32),
                                  anchors, references, _l2_norm)
            geo = {"l2_before": before["l2_nrmse"], "l2_after": after["l2_nrmse"],
                   "raw_before": before["raw_nrmse"], "raw_after": after["raw_nrmse"],
                   "knn_before": before["knn10"], "knn_after": after["knn10"],
                   "n_anchors": after["n_anchors"],
                   "n_references": after["n_references"]}
            rows.append({"dataset": args.dataset, "criterion": crit,
                         "selector": c["selector"], "assignment": c["assignment"],
                         "weight": c["weight"], "selection_seed": c["selection_seed"],
                         "k": int(idx.size), "config_id": c["config_id"],
                         "v4_config_id": c.get("v4_config_id") or "", **geo})
        print(f"[geometry] {crit}: {sum(1 for c in cfgs if c['weight'] != 'none')} weighted configs",
              flush=True)
    _write_csv(target, rows, GEO_FIELDS)


def stage_nnls(args) -> None:
    out_root = os.path.abspath(args.out_root)
    nn_dir = os.path.join(out_root, "nnls")
    os.makedirs(nn_dir, exist_ok=True)
    check_outputs([os.path.join(nn_dir, f"{c}_runs.csv") for c in args.criteria], args.overwrite)

    rows_all, geo_all = [], []
    for crit in args.criteria:
        img, texts, labels, _ = load_dataset(args.data_dir, crit)
        y, label_diag = map_labels(labels)
        cal_idx, eval_idx, _ = calibration_split(len(y), seed=SPLIT_SEED, fraction=CAL_FRACTION)
        R = build_representation(img, texts).numpy().astype(np.float64)
        Rc, Re = R[cal_idx], R[eval_idx]
        ye = y[eval_idx]
        M = int(texts.shape[0])
        k = ratio_to_count(args.ratio, M)
        anchors, references = anchor_split(len(eval_idx), seed=ANCHOR_SEED)
        pairs, pair_diag = calibration_pairs(len(cal_idx), n_pairs=NNLS_PAIRS,
                                             seed=NNLS_PAIR_SEED)

        v5_dir = (args.v5_dir or os.path.join(out_root, "reproduction"))
        src_path = os.path.join(v5_dir, f"{crit}_configs.json")
        cfg_source = "v5"
        if not os.path.exists(src_path):
            src_path = os.path.join(args.v4_dir, f"{crit}_configs.json")
            cfg_source = "v4.2"
        if not os.path.exists(src_path):
            raise SystemExit(f"NNLS 需要基础配置: {src_path}")
        with open(src_path, encoding="utf-8") as fh:
            v4_cfgs = json.load(fh)
        base = [c for c in v4_cfgs if c["weight"] == "none"]
        print(f"[nnls] {crit}: base configs from {cfg_source} ({src_path})", flush=True)
        rows, geos = [], []
        for conf in base:
            idx = np.asarray(conf["indices"], dtype=np.int64)
            if index_sha256(idx) != conf.get("indices_sha256", index_sha256(idx)):
                raise SystemExit("saved index hash mismatch in NNLS stage")
            cfg = dict(selector=conf["selector"], assignment="none", weight="nnls",
                       k=int(idx.size), M=M, selection_seed=int(conf["selection_seed"] or 0),
                       indices=idx, v4_config_id=conf["config_id"],
                       residual_rank=int(conf.get("residual_rank") or 0))
            w, fit_diag = amplitude_nnls(Rc, idx, pairs)
            ws, scale_diag = scale_only_weights(Rc, idx, pairs)
            for method, weights in (("nnls", w), ("scale_only", ws), ("none", np.ones(idx.size))):
                rc = RunConfig(dataset=args.dataset, criterion=crit, protocol=PROTOCOL_LOCKED,
                               split_seed=SPLIT_SEED, calibration_fraction=CAL_FRACTION,
                               selector=cfg["selector"], assignment="none",
                               weight=method, normalization="none",
                               k=int(idx.size), n_texts=M,
                               selection_seed=cfg["selection_seed"],
                               residual_rank=cfg.get("residual_rank", 0))
                rep = (Re[:, idx] * weights).astype(np.float32)
                cr, warn, status = _eval_nnls_clustering(rep, ye, args.eval_seeds)
                base_row = {
                    "dataset": args.dataset, "criterion": crit, "protocol": PROTOCOL_LOCKED,
                    "selector": cfg["selector"], "method": method,
                    "residual_rank": cfg.get("residual_rank", 0),
                    "selection_seed": cfg["selection_seed"], "k": int(idx.size), "M": M,
                    "config_id": rc.config_id, "v4_config_id": cfg["v4_config_id"],
                    "active": int((weights > 1e-10).sum()),
                    "indices_sha256": index_sha256(idx),
                    "weights_sha256": weights_sha256(weights),
                    "warning": warn or "",
                }
                if not cr:
                    rows.append({**base_row, "task": "cluster", "status": status,
                                 "eval_seed": "", "cluster_n_found": "",
                                 "nmi": "", "acc": "", "ari": "", "fm": "",
                                 "run_id": run_id(rc.config_id, "cluster", None, None)})
                for r in cr:
                    rows.append({**base_row, "task": "cluster",
                                 "status": "ok" if r["cluster_n_found"] == label_diag["n_classes"]
                                 else "degenerate",
                                 "eval_seed": r["eval_seed"], "cluster_n_found": r["cluster_n_found"],
                                 "nmi": r["nmi"], "acc": r["acc"], "ari": r["ari"], "fm": r["fm"],
                                 "run_id": run_id(rc.config_id, "cluster", None, r["eval_seed"])})
                try:
                    before = nnls_geometry(Re, Re[:, idx].astype(np.float32),
                                           anchors, references, _l2_norm)
                    after = nnls_geometry(Re, rep, anchors, references, _l2_norm)
                    geos.append({**base_row,
                                 "l2_before": before["l2_nrmse"],
                                 "l2_after": after["l2_nrmse"],
                                 "raw_before": before["raw_nrmse"],
                                 "raw_after": after["raw_nrmse"],
                                 "knn_before": before["knn10"],
                                 "knn_after": after["knn10"],
                                 "n_anchors": after["n_anchors"],
                                 "n_references": after["n_references"]})
                except Exception as exc:  # noqa: BLE001
                    geos.append({**base_row, "geometry_error": f"{type(exc).__name__}: {exc}"})
        _json_dump(os.path.join(nn_dir, f"{crit}_failures.json"), _failures(rows, crit) + _geometry_failures(geos, crit))
        _write_csv(os.path.join(nn_dir, f"{crit}_runs.csv"), rows)
        _write_csv(os.path.join(nn_dir, f"{crit}_geometry.csv"), geos)
        _json_dump(os.path.join(nn_dir, f"{crit}_meta.json"),
                   {"criterion": crit, "pairs": pair_diag, "pairs_sha256":
                    hashlib.sha256(pairs.tobytes()).hexdigest(),
                    "label_mapping": label_diag, "env": {
                        "torch": torch.__version__, "numpy": np.__version__}})
        rows_all.extend(rows)
        geo_all.extend(geos)
        print(f"[nnls] {crit}: runs={len(rows)} geo={len(geos)}", flush=True)
    uniq = _add_run_ids(rows_all)
    if uniq["duplicates"]:
        raise SystemExit(f"NNLS run_id 不唯一：{uniq['duplicates']} 个重复")
    _json_dump(os.path.join(nn_dir, "failures.json"), _failures(rows_all) + _geometry_failures(geo_all))
    _write_csv(os.path.join(nn_dir, "runs.csv"), rows_all)
    _write_csv(os.path.join(nn_dir, "geometry.csv"), geo_all)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    torch.set_num_threads(1)
    started = time.perf_counter()
    if "reproduce" in args.stage:
        stage_reproduce(args)
    if "summarize" in args.stage:
        stage_summarize(args)
    if "geometry" in args.stage:
        stage_geometry(args)
    if "nnls" in args.stage:
        stage_nnls(args)
    print(f"elapsed {time.perf_counter() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
