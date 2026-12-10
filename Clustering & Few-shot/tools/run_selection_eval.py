"""独立评测入口：用缓存特征跑「文本基筛选 + CRL 下游任务」。

V1.1 修正
---------
1. 条件表征与两条归一化全部改为 **PyTorch CPU float32**，与原始
   `sim_embedding.py` / `linear_probe.py` 的运算实现一致（V1.0 用 numpy，
   相同输入下与 torch 有约 2e-7 的最大绝对误差）。原始 CLIP 参考线仍沿用
   原始脚本的路径（raw 特征、不做任何归一化）。
2. 输出 CSV 增加 experiment_id / threshold / similarity_mode / selection_seed /
   keep_count / keep_ratio / 压缩比例 / 各阶段耗时。
3. 明确区分四类状态：ok / invalid_norm_config / invalid_params / algorithm_error。
4. 聚类退化（实际聚类数 < 目标类别数）记录 warning 与实际数量。
5. 支持多个 selection_seed（随机筛选要求分别记录）。
6. 输出文件默认不覆盖已有结果，需显式 --overwrite。

原始脚本等价性
--------------
- R = I @ T^T（float32；原脚本 torch.from_numpy(...).type(torch.float32)）
- 聚类：R /= ‖R‖₂（逐行）；KMeans(n_clusters=类别数, random_state=seed, n_init='auto')
- Few-shot：R = R − mean(所有元素)；R /= std(R, dim=1)（torch 默认 unbiased=True）
- 划分：np.random.seed(seed) + 逐类 shuffle，取前 shots 个
- 分类器：LogisticRegression(max_iter=1000)
- 指标：NMI / ARI / FM / Hungarian ACC，×100
- Hungarian 用 scipy.optimize.linear_sum_assignment，等价于 utils/evaluation.py 的 Munkres

用法（在 Clustering & Few-shot 目录下）：
    python tools/run_selection_eval.py --criteria color --methods off \
        --tasks cluster fewshot --num-seeds 3 --shots 1 5 10
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    confusion_matrix,
    fowlkes_mallows_score,
    normalized_mutual_info_score,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from text_selection import (  # noqa: E402
    CAPACITY_METHODS,
    METHODS,
    QUANTILE_METHODS,
    THRESHOLD_METHODS,
    select_text_basis,
)

ORIGIN_METHOD = "clip_origin"  # 不筛选的 512 维原始 CLIP 特征参考线

STATUS_OK = "ok"
STATUS_INVALID_NORM = "invalid_norm_config"
STATUS_INVALID_PARAMS = "invalid_params"
STATUS_ALGO_ERROR = "algorithm_error"


class InvalidNormConfig(ValueError):
    """逐行 std 为零/非有限：该配置下归一化无定义（不是代码 bug）。"""


# ---------------------------------------------------------------------------
# 数值路径：与原始脚本一致的 PyTorch float32
# ---------------------------------------------------------------------------
def to_torch_float32(x) -> torch.Tensor:
    """等价于原始脚本的 torch.from_numpy(arr).type(torch.float32)。"""
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    return torch.from_numpy(arr)


def build_representation(img, texts) -> torch.Tensor:
    """条件表征 R = I @ T^T（float32，与原始 torch matmul 一致）。"""
    with torch.no_grad():
        return to_torch_float32(img) @ to_torch_float32(texts).t()


def normalize_for_clustering(rep: torch.Tensor) -> torch.Tensor:
    """sim_embedding.py:85 —— 逐行 L2 归一化（无去均值）。"""
    if not torch.is_tensor(rep):
        rep = to_torch_float32(rep)
    norm = torch.norm(rep, p=2, dim=1, keepdim=True)
    if torch.any(norm == 0):
        raise InvalidNormConfig("zero L2 norm row in clustering representation")
    return rep / norm


def normalize_for_fewshot(rep: torch.Tensor) -> torch.Tensor:
    """linear_probe.py:93-94 —— 全局标量减均值 + 逐行 std（torch 默认 unbiased=True）。"""
    if not torch.is_tensor(rep):
        rep = to_torch_float32(rep)
    if rep.shape[1] < 2:
        raise InvalidNormConfig(
            f"n_selected={rep.shape[1]} < 2; row-wise std with unbiased=True is undefined"
        )
    rep = rep - torch.mean(rep)
    std = torch.std(rep, dim=1, keepdim=True)
    if not torch.isfinite(std).all():
        raise InvalidNormConfig("non-finite row-wise std")
    if torch.any(std == 0):
        raise InvalidNormConfig("zero row-wise std (constant rows); config is invalid")
    return rep / std


def rep_to_numpy(rep) -> np.ndarray:
    if torch.is_tensor(rep):
        return rep.numpy()
    return np.asarray(rep, dtype=np.float32)


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------
def evaluate_clustering(y_true, y_pred, n_clusters: int) -> Dict[str, float]:
    """与 utils/evaluation.py::evaluate 等价（LAP 代替 Munkres）。"""
    y_true = np.asarray(y_true).astype(np.int64)
    y_pred = np.asarray(y_pred).astype(np.int64)
    nmi = normalized_mutual_info_score(y_true, y_pred)
    ari = adjusted_rand_score(y_true, y_pred)
    fm = fowlkes_mallows_score(y_true, y_pred)
    _, y_true_mapped = np.unique(y_true, return_inverse=True)
    cm = confusion_matrix(y_true_mapped, y_pred, labels=np.arange(n_clusters))
    rows, cols = linear_sum_assignment(-cm)
    acc = cm[rows, cols].sum() / float(cm.sum())
    return {"nmi": nmi * 100, "acc": acc * 100, "ari": ari * 100, "fm": fm * 100}


# ---------------------------------------------------------------------------
# 数据与划分
# ---------------------------------------------------------------------------
def load_cache(data_dir: str, criterion: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    img = np.load(os.path.join(data_dir, f"{criterion}_image_embedding.npy"))
    txt = np.load(os.path.join(data_dir, f"{criterion}_common_texts.npy"))
    lab = np.loadtxt(os.path.join(data_dir, f"{criterion}_labels.txt"))
    img_dtype, txt_dtype = str(img.dtype), str(txt.dtype)
    img = np.asarray(img, dtype=np.float32)  # float16 -> float32（与 torch .type(float32) 同值）
    txt = np.asarray(txt, dtype=np.float32)
    lab = np.asarray(lab).astype(np.int64)
    if img.ndim != 2 or txt.ndim != 2 or lab.ndim != 1:
        raise ValueError(f"bad cache shapes for {criterion}: {img.shape}, {txt.shape}, {lab.shape}")
    if img.shape[0] != lab.shape[0] or img.shape[1] != txt.shape[1]:
        raise ValueError(f"cache shape mismatch for {criterion}")
    return img, txt, lab, {"img_cache_dtype": img_dtype, "text_cache_dtype": txt_dtype}


def few_shot_split(labels: np.ndarray, seed: int, shots: int) -> Tuple[np.ndarray, np.ndarray]:
    np.random.seed(seed)
    train_idx: List[int] = []
    test_idx: List[int] = []
    for cls in np.unique(labels):
        cls_indices = np.where(labels == cls)[0]
        np.random.shuffle(cls_indices)
        train_idx.extend(cls_indices[:shots])
        test_idx.extend(cls_indices[shots:])
    return np.asarray(train_idx, dtype=np.int64), np.asarray(test_idx, dtype=np.int64)


def linear_probe(train_x, train_y, test_x, test_y) -> float:
    clf = LogisticRegression(max_iter=1000)
    clf.fit(train_x, train_y)
    return float(accuracy_score(test_y, clf.predict(test_x)))


# ---------------------------------------------------------------------------
# 单次评测
# ---------------------------------------------------------------------------
def eval_clustering(rep, labels: np.ndarray, seeds: Sequence[int],
                    normalize: bool = True) -> Tuple[List[Dict], Optional[str]]:
    """返回 (逐种子指标行, warning)。normalize=False 用于原始 CLIP 参考线。"""
    feats = normalize_for_clustering(rep).numpy() if normalize else rep_to_numpy(rep)
    k = int(len(np.unique(labels)))
    rows: List[Dict] = []
    warnings: List[str] = []
    for seed in seeds:
        km = KMeans(n_clusters=k, random_state=int(seed), n_init="auto").fit(feats)
        n_found = int(len(np.unique(km.labels_)))
        if n_found < k:
            warnings.append(f"estimator_seed={int(seed)}: only {n_found}/{k} non-empty clusters")
        metrics = evaluate_clustering(labels, km.labels_, k)
        rows.append({"eval_seed": int(seed), "cluster_n_found": n_found,
                     "warning": "; ".join(warnings), **metrics})
    return rows, ("; ".join(warnings) if warnings else None)


def eval_fewshot(rep, labels: np.ndarray, seeds: Sequence[int], shots: int,
                 normalize: bool = True) -> List[Dict]:
    feats = normalize_for_fewshot(rep).numpy() if normalize else rep_to_numpy(rep)
    rows = []
    for seed in seeds:
        train_idx, test_idx = few_shot_split(labels, int(seed), int(shots))
        acc = linear_probe(feats[train_idx], labels[train_idx], feats[test_idx], labels[test_idx])
        rows.append({"eval_seed": int(seed), "acc": acc * 100})
    return rows


# ---------------------------------------------------------------------------
# 实验标识与落盘
# ---------------------------------------------------------------------------
def _id_token(value) -> str:
    """把参数值规范成标识字符串，避免 None / "" / 0 混用导致碰撞。"""
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def make_experiment_id(criterion: str, method: str, threshold, mode, sel_seed: int,
                       n_selected: int) -> str:
    """V2.0 及更早版本使用的旧标识（保留以维持历史结果可追溯）。"""
    key = f"{criterion}|{method}|{threshold}|{mode}|{sel_seed}|{n_selected}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


def make_selection_id(dataset: str, criterion: str, method: str, similarity_mode,
                      threshold, quantile, n_selected: int, selection_seed: int) -> str:
    """V2.1 起使用的筛选级标识。

    覆盖：数据集 / 条件 / 方法 / 相似度口径 / 阈值 / 分位数 / 实际保留数 / 筛选种子。
    下游任务、shot、评测种子由 make_run_id 追加，二者组合唯一确定一次评测。
    """
    key = "|".join(
        [
            _id_token(dataset), _id_token(criterion), _id_token(method),
            _id_token(similarity_mode), _id_token(threshold), _id_token(quantile),
            _id_token(int(n_selected)), _id_token(int(selection_seed)),
        ]
    )
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def make_run_id(selection_id: str, task: str, shots, eval_seed) -> str:
    """评测级标识：selection_id + 任务 + shot + 评测种子。"""
    key = "|".join([selection_id, _id_token(task),
                    _id_token("" if shots in ("", None) else int(shots)),
                    _id_token(eval_seed)])
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:20]


def make_config_id(selection_id: str, variant: str) -> str:
    """配置级标识：同一个 run（筛选 + 评测）可能被多个配置引用，用 config_id 区分引用方。"""
    key = f"{selection_id}|{_id_token(variant)}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:20]


def compression_ratio(keep_ratio: float) -> float:
    """compression_ratio = 1 - k/M（与 keep_ratio 严格互补）。"""
    return 1.0 - float(keep_ratio)


def selection_params_for(method: str, args) -> Dict:
    """只把该方法接受的参数传下去（API 对多余参数是严格报错的）。"""
    kwargs: Dict = {
        "method": method,
        "selection_seed": int(args.selection_seeds[0]),
        "similarity_mode": args.similarity_mode,
    }
    if method in THRESHOLD_METHODS:
        kwargs["threshold"] = args.threshold
    if method in CAPACITY_METHODS:
        if args.keep_count is not None:
            kwargs["keep_count"] = args.keep_count
        else:
            kwargs["keep_ratio"] = args.keep_ratio
    if method in QUANTILE_METHODS:
        kwargs["quantile"] = args.quantile
    return kwargs


def ensure_not_exist(paths: Sequence[str], overwrite: bool) -> None:
    existing = [p for p in paths if os.path.exists(p)]
    if existing and not overwrite:
        raise SystemExit(
            "refusing to overwrite existing results (pass --overwrite):\n  "
            + "\n  ".join(existing)
        )


def env_info() -> Dict:
    import platform
    import sklearn
    import scipy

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
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", ""),
        "device": "cpu",
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="selection + CRL downstream evaluation (V1.1)")
    parser.add_argument("--data-dir", default=os.path.join(ROOT, "data", "clevr4"),
                        help="缓存目录（默认 data/clevr4；Cards 使用 data/cards）")
    parser.add_argument("--criteria", nargs="+", default=["color"],
                        help="缓存文件的条件前缀，如 color、number、suits")
    parser.add_argument("--methods", nargs="+", default=["off"], choices=list(METHODS))
    parser.add_argument("--threshold", type=float, default=None,
                        help="余弦阈值 tau ∈ [-1,1]（cosine_dedup / centered_dedup / fixed_rcs）")
    parser.add_argument("--keep-count", type=int, default=None,
                        help="保留条数（random / semantic_repr / fixed_rcs / arrs）")
    parser.add_argument("--keep-ratio", type=float, default=None,
                        help="保留比例（与 keep-count 互斥）")
    parser.add_argument("--quantile", type=float, default=0.90,
                        help="自适应阈值分位数 ∈ (0,1)（adaptive_dedup / arrs，默认 0.90）")
    parser.add_argument("--selection-seed", type=int, default=0, help="单个筛选随机种子")
    parser.add_argument("--selection-seeds", nargs="+", type=int, default=None,
                        help="多个筛选随机种子（仅 random 会逐个运行）")
    parser.add_argument("--similarity-mode", default="raw", choices=["raw", "centered"],
                        help="semantic_repr 的相似度口径")
    parser.add_argument("--tasks", nargs="+", default=["cluster", "fewshot"],
                        choices=["cluster", "fewshot"])
    parser.add_argument("--shots", nargs="+", type=int, default=[10])
    parser.add_argument("--num-seeds", type=int, default=20, help="评测种子个数（0..num_seeds-1）")
    parser.add_argument("--eval-seeds", nargs="+", type=int, default=None,
                        help="显式指定评测种子")
    parser.add_argument("--with-origin", action="store_true",
                        help="额外评测原始 512 维 CLIP 特征作为参考线")
    parser.add_argument("--out-dir",
                        default=os.path.join(ROOT, "..", "experiment_results", "improvement", "eval"))
    parser.add_argument("--tag", default="run")
    parser.add_argument("--no-details", action="store_true", help="不写出筛选细节 JSON")
    parser.add_argument("--overwrite", action="store_true", help="允许覆盖同名结果")
    args = parser.parse_args(argv)
    if args.selection_seeds is None:
        args.selection_seeds = [int(args.selection_seed)]
    else:
        args.selection_seeds = [int(s) for s in args.selection_seeds]
    return args


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.keep_count is not None and args.keep_ratio is not None:
        raise SystemExit("--keep-count and --keep-ratio are mutually exclusive")
    if any(m in THRESHOLD_METHODS for m in args.methods) and args.threshold is None:
        raise SystemExit(
            "--threshold is required for cosine_dedup / centered_dedup / fixed_rcs"
        )
    if any(m in CAPACITY_METHODS for m in args.methods) and (
        args.keep_count is None and args.keep_ratio is None
    ):
        raise SystemExit(
            "--keep-count or --keep-ratio is required for random / semantic_repr / fixed_rcs / arrs"
        )

    seeds = args.eval_seeds if args.eval_seeds is not None else list(range(args.num_seeds))
    os.makedirs(args.out_dir, exist_ok=True)

    runs_csv = os.path.join(args.out_dir, f"{args.tag}_runs.csv")
    summary_csv = os.path.join(args.out_dir, f"{args.tag}_summary.csv")
    details_json = os.path.join(args.out_dir, f"{args.tag}_selection.json")
    config_json = os.path.join(args.out_dir, f"{args.tag}_config.json")
    targets = [runs_csv, summary_csv, config_json] + ([] if args.no_details else [details_json])
    ensure_not_exist(targets, args.overwrite)

    run_rows: List[Dict] = []
    details: Dict = {}
    env = env_info()
    t_start = time.perf_counter()

    for criterion in args.criteria:
        img, txt, labels, cache_meta = load_cache(args.data_dir, criterion)
        n_classes = int(len(np.unique(labels)))
        details[criterion] = {"cache": cache_meta, "selections": {}}

        # ---- 原始 CLIP 参考线（原始脚本逻辑：raw 特征，不做归一化） ----
        if args.with_origin:
            if "cluster" in args.tasks:
                t = time.perf_counter()
                rows, warn = eval_clustering(img, labels, seeds, normalize=False)
                dur = (time.perf_counter() - t) * 1000
                for r in rows:
                    run_rows.append({
                        "experiment_id": make_experiment_id(criterion, ORIGIN_METHOD, "", "", 0, img.shape[1]),
                        "criterion": criterion, "method": ORIGIN_METHOD, "task": "cluster",
                        "shots": "", "similarity_mode": "", "threshold": "", "selection_seed": "",
                        "keep_count": img.shape[1], "keep_ratio": 1.0,
                        "n_original": img.shape[1], "n_selected": img.shape[1], "compression_ratio": 0.0,
                        "status": STATUS_OK, "warning": warn, "selection_ms": 0.0,
                        "representation_ms": 0.0, "downstream_ms": round(dur / max(len(seeds), 1), 3),
                        **r})
            if "fewshot" in args.tasks:
                for shots in args.shots:
                    t = time.perf_counter()
                    try:
                        rows = eval_fewshot(img, labels, seeds, shots, normalize=False)
                        status, warn = STATUS_OK, None
                    except Exception as exc:  # noqa: BLE001
                        rows, status, warn = [], STATUS_ALGO_ERROR, str(exc)
                    dur = (time.perf_counter() - t) * 1000
                    for r in rows:
                        run_rows.append({
                            "experiment_id": make_experiment_id(criterion, ORIGIN_METHOD, "", "", 0, img.shape[1]),
                            "criterion": criterion, "method": ORIGIN_METHOD, "task": "fewshot",
                            "shots": shots, "similarity_mode": "", "threshold": "", "selection_seed": "",
                            "keep_count": img.shape[1], "keep_ratio": 1.0,
                            "n_original": img.shape[1], "n_selected": img.shape[1], "compression_ratio": 0.0,
                            "status": status, "warning": warn, "selection_ms": 0.0,
                            "representation_ms": 0.0, "downstream_ms": round(dur / max(len(seeds), 1), 3),
                            **r})

        # ---- 各筛选方法 ----
        for method in args.methods:
            sel_seeds = args.selection_seeds if method == "random" else args.selection_seeds[:1]
            for sel_seed in sel_seeds:
                kwargs = selection_params_for(method, args)
                kwargs["selection_seed"] = int(sel_seed)
                base_cfg = {
                    "criterion": criterion, "method": method,
                    "similarity_mode": args.similarity_mode,
                    "threshold": args.threshold,
                    "selection_seed": int(sel_seed),
                }

                t_sel = time.perf_counter()
                try:
                    result = select_text_basis(txt, **kwargs)
                except ValueError as exc:
                    run_rows.append({**base_cfg, "experiment_id": "", "task": "", "shots": "",
                                     "keep_count": "", "keep_ratio": "", "n_original": txt.shape[0],
                                     "n_selected": "", "compression_ratio": "", "eval_seed": "",
                                     "status": STATUS_INVALID_PARAMS, "warning": str(exc),
                                     "selection_ms": round((time.perf_counter() - t_sel) * 1000, 3),
                                     "representation_ms": "", "downstream_ms": ""})
                    print(f"[{criterion}] {method} seed={sel_seed}: invalid params -> {exc}", flush=True)
                    continue
                except Exception as exc:  # noqa: BLE001
                    run_rows.append({**base_cfg, "experiment_id": "", "task": "", "shots": "",
                                     "keep_count": "", "keep_ratio": "", "n_original": txt.shape[0],
                                     "n_selected": "", "compression_ratio": "", "eval_seed": "",
                                     "status": STATUS_ALGO_ERROR, "warning": f"{type(exc).__name__}: {exc}",
                                     "selection_ms": round((time.perf_counter() - t_sel) * 1000, 3),
                                     "representation_ms": "", "downstream_ms": ""})
                    print(f"[{criterion}] {method} seed={sel_seed}: selection error -> {exc}", flush=True)
                    continue
                sel_ms = (time.perf_counter() - t_sel) * 1000

                t_rep = time.perf_counter()
                try:
                    texts_used = txt if result.is_off else txt[result.indices]
                    rep = build_representation(img, texts_used)
                except Exception as exc:  # noqa: BLE001
                    run_rows.append({**base_cfg, "experiment_id": "", "task": "", "shots": "",
                                     "keep_count": result.n_selected, "keep_ratio": round(result.keep_ratio, 6),
                                     "n_original": result.n_original,
                                     "n_selected": result.n_selected, "compression_ratio": "",
                                     "eval_seed": "", "status": STATUS_ALGO_ERROR,
                                     "warning": f"{type(exc).__name__}: {exc}",
                                     "selection_ms": round(sel_ms, 3), "representation_ms": "",
                                     "downstream_ms": ""})
                    continue
                rep_ms = (time.perf_counter() - t_rep) * 1000

                exp_id = make_experiment_id(criterion, method, args.threshold,
                                            result.params.get("effective_similarity_mode"),
                                            sel_seed, result.n_selected)
                key = f"{method}|sel{sel_seed}" if method == "random" else method
                details[criterion]["selections"][key] = {
                    "experiment_id": exp_id,
                    "summary": result.summary(),
                    "indices": None if result.is_off else [int(i) for i in result.indices],
                    "diagnostics": result.diagnostics,
                }
                print(
                    f"[{criterion}] {method} sel={sel_seed}: {result.n_original} -> "
                    f"{result.n_selected} (ratio={result.keep_ratio:.3f}) "
                    f"sel={sel_ms:.1f}ms rep={rep_ms:.1f}ms",
                    flush=True,
                )

                diag = result.diagnostics
                common = {
                    "experiment_id": exp_id, "criterion": criterion, "method": method,
                    "similarity_mode": result.params.get("effective_similarity_mode"),
                    "threshold": args.threshold, "selection_seed": int(sel_seed),
                    "keep_count": result.n_selected, "keep_ratio": round(result.keep_ratio, 6),
                    "n_original": result.n_original, "n_selected": result.n_selected,
                    "compression_ratio": round(1.0 - result.keep_ratio, 6),
                    "quantile": result.params.get("quantile"),
                    "adaptive_threshold": diag.get("adaptive_threshold", ""),
                    "fallback_count": diag.get("fallback_count", ""),
                    "fallback_ratio": diag.get("fallback_ratio", ""),
                    "coverage_final": diag.get("final_coverage", ""),
                    "selected_pair_mean_sim": diag.get("selected_pair_mean_sim", ""),
                    "selected_pair_max_sim": diag.get("selected_pair_max_sim", ""),
                    "n_pairs_over_threshold": diag.get("n_pairs_over_threshold", ""),
                    "selection_ms": round(sel_ms, 3), "representation_ms": round(rep_ms, 3),
                }

                if "cluster" in args.tasks:
                    t_down = time.perf_counter()
                    try:
                        rows, warn = eval_clustering(rep, labels, seeds, normalize=True)
                        status = STATUS_OK
                    except InvalidNormConfig as exc:
                        rows, warn, status = [], str(exc), STATUS_INVALID_NORM
                    except Exception as exc:  # noqa: BLE001
                        rows, warn, status = [], f"{type(exc).__name__}: {exc}", STATUS_ALGO_ERROR
                    dur = (time.perf_counter() - t_down) * 1000
                    if not rows:
                        run_rows.append({**common, "task": "cluster", "shots": "", "eval_seed": "",
                                         "status": status, "warning": warn,
                                         "downstream_ms": round(dur, 3)})
                        print(f"    cluster INVALID ({status}): {warn}", flush=True)
                    else:
                        for r in rows:
                            run_rows.append({**common, "task": "cluster", "shots": "",
                                             "status": status, "downstream_ms": round(dur / len(rows), 3),
                                             **r})
                        print("    cluster nmi={:.2f} acc={:.2f} ari={:.2f}".format(
                            float(np.mean([x["nmi"] for x in rows])),
                            float(np.mean([x["acc"] for x in rows])),
                            float(np.mean([x["ari"] for x in rows]))), flush=True)

                if "fewshot" in args.tasks:
                    for shots in args.shots:
                        t_down = time.perf_counter()
                        try:
                            rows = eval_fewshot(rep, labels, seeds, shots, normalize=True)
                            status, warn = STATUS_OK, None
                        except InvalidNormConfig as exc:
                            rows, status, warn = [], STATUS_INVALID_NORM, str(exc)
                        except Exception as exc:  # noqa: BLE001
                            rows, status, warn = [], STATUS_ALGO_ERROR, f"{type(exc).__name__}: {exc}"
                        dur = (time.perf_counter() - t_down) * 1000
                        if not rows:
                            run_rows.append({**common, "task": "fewshot", "shots": shots,
                                             "eval_seed": "", "status": status, "warning": warn,
                                             "downstream_ms": round(dur, 3)})
                            print(f"    fewshot shots={shots} INVALID ({status}): {warn}", flush=True)
                        else:
                            for r in rows:
                                run_rows.append({**common, "task": "fewshot", "shots": shots,
                                                 "status": status, "warning": warn,
                                                 "downstream_ms": round(dur / len(rows), 3), **r})
                            print(f"    fewshot shots={shots} acc={np.mean([x['acc'] for x in rows]):.2f}",
                                  flush=True)

    # ---- 落盘 -------------------------------------------------------------
    fieldnames = [
        "experiment_id", "criterion", "method", "task", "shots", "similarity_mode",
        "threshold", "quantile", "adaptive_threshold", "selection_seed",
        "keep_count", "keep_ratio", "n_original", "n_selected",
        "compression_ratio", "fallback_count", "fallback_ratio", "coverage_final",
        "selected_pair_mean_sim", "selected_pair_max_sim", "n_pairs_over_threshold",
        "eval_seed", "status", "warning", "cluster_n_found",
        "nmi", "acc", "ari", "fm", "selection_ms", "representation_ms", "downstream_ms",
    ]
    for path in (runs_csv,):
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(run_rows)

    # 汇总：只有 ok 的行参与均值
    summary: Dict[Tuple, Dict[str, List[float]]] = {}
    for row in run_rows:
        if row.get("status") != STATUS_OK:
            continue
        key = (row["criterion"], row["method"], row.get("task", ""), str(row.get("shots", "")),
               row.get("similarity_mode", ""), row.get("n_selected", ""),
               row.get("selection_seed", ""), row.get("experiment_id", ""))
        summary.setdefault(key, {"nmi": [], "acc": [], "ari": [], "fm": []})
        for metric in ("nmi", "acc", "ari", "fm"):
            v = row.get(metric)
            if v not in ("", None):
                summary[key][metric].append(float(v))

    with open(summary_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["criterion", "method", "task", "shots", "similarity_mode",
                         "n_selected", "selection_seed", "experiment_id", "n_runs",
                         "nmi_mean", "nmi_std", "acc_mean", "acc_std", "ari_mean", "ari_std",
                         "fm_mean", "fm_std"])
        for key in sorted(summary, key=lambda k: tuple(str(x) for x in k)):
            vals = summary[key]
            nmi, acc, ari, fm = vals["nmi"], vals["acc"], vals["ari"], vals["fm"]

            def ms(x):
                if not x:
                    return "", ""
                return round(float(np.mean(x)), 4), round(float(np.std(x)), 4)

            writer.writerow([*key, len(acc), *ms(nmi), *ms(acc), *ms(ari), *ms(fm)])

    if not args.no_details:
        with open(details_json, "w", encoding="utf-8") as fh:
            json.dump({
                "env": env,
                "protocol": {
                    "eval_seeds": list(map(int, seeds)),
                    "selection_seeds": list(map(int, args.selection_seeds)),
                    "shots": list(args.shots),
                    "tasks": list(args.tasks),
                    "threshold": args.threshold,
                    "keep_count": args.keep_count,
                    "keep_ratio": args.keep_ratio,
                    "similarity_mode": args.similarity_mode,
                    "data_dir": os.path.abspath(args.data_dir),
                },
                "details": details,
            }, fh, ensure_ascii=False, indent=2)

    with open(config_json, "w", encoding="utf-8") as fh:
        json.dump({"env": env, "argv": sys.argv[1:], "elapsed_s": round(time.perf_counter() - t_start, 2)},
                  fh, ensure_ascii=False, indent=2)

    print(f"wrote {runs_csv}")
    print(f"wrote {summary_csv}")
    print(f"wrote {config_json}")
    print(f"elapsed {time.perf_counter() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
