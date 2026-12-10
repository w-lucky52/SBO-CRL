"""九种文本基筛选方法。

统一入口：select_text_basis(...) -> SelectionResult

方法一览（V1.0–V1.1）
--------
off              : 不筛选，返回 None（调用方必须走原始张量）
exact_dedup      : 去掉数值完全相同的向量，保留每组首次出现的位置
random           : 固定数量随机不放回采样（公平对照组）
cosine_dedup     : 原始向量 L2 归一化后的余弦阈值贪心去冗余
centered_dedup   : 中心化后再 L2 归一化的余弦阈值贪心去冗余
semantic_repr    : Facility Location 贪心最大化语义覆盖（C = max(0, S)）

方法一览（V2.0）
--------
adaptive_dedup   : 阈值取自上三角相似度分布的分位数，再做同款贪心去冗余
fixed_rcs        : 固定冗余约束下的代表性筛选（FL + r(j|A) < tau，容量不足时 fallback）
arrs             : 自适应冗余约束的代表性筛选（= fixed_rcs，但 tau 由分位数决定）

共同约束
--------
- 只读入文本特征，不接触图像标签与下游指标。
- 不修改入参矩阵；所有中间结果都是新数组。
- 只输出原始列索引；最终参与 R = I @ T_keep.T 的文本向量保持原值。
- 同一输入与参数必须给出相同结果（random 由 selection_seed 唯一决定）。
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from .config import (
    CAPACITY_METHODS,
    DEDUP_METHODS,
    METHOD_ADAPTIVE_DEDUP,
    METHOD_ARRS,
    METHOD_CENTERED_DEDUP,
    METHOD_COSINE_DEDUP,
    METHOD_EXACT_DEDUP,
    METHOD_FIXED_RCS,
    METHOD_OFF,
    METHOD_RANDOM,
    METHOD_SEMANTIC_REPR,
    SelectionConfig,
    SelectionResult,
)
from .similarity import (
    as_2d_float,
    greedy_threshold_dedup,
    similarity_matrix,
    upper_triangle_values,
)


# ---------------------------------------------------------------------------
# 1. exact_dedup
# ---------------------------------------------------------------------------
def _exact_dedup(x: np.ndarray) -> Tuple[np.ndarray, Dict]:
    """按数值完全相等去重，保留每组第一次出现的位置与原始相对顺序。

    判定方式：float64 逐元素相等（先把 ±0 统一成 +0，保证 -0.0 与 0.0 视为同一个值）。
    不使用任何近似阈值。
    """
    arr = as_2d_float(x).copy()
    arr[arr == 0.0] = 0.0  # -0.0 -> 0.0，使“数值相等”与判定一致
    n = arr.shape[0]

    uniq, first_index, inverse = np.unique(
        arr, axis=0, return_index=True, return_inverse=True
    )
    inverse = np.asarray(inverse).ravel()

    kept = np.sort(first_index.astype(np.int64))
    kept_mask = np.zeros(n, dtype=bool)
    kept_mask[kept] = True
    removed = np.flatnonzero(~kept_mask).astype(np.int64)

    # 每个重复向量对应到它那一组的首次出现位置
    group_first = first_index.astype(np.int64)
    dup_pairs = [[int(i), int(group_first[inverse[i]])] for i in removed]

    groups = []
    for g in range(group_first.size):
        members = np.flatnonzero(inverse == g)
        if members.size > 1:
            groups.append(
                {
                    "kept": int(group_first[g]),
                    "duplicates": sorted(int(i) for i in members if int(i) != int(group_first[g])),
                }
            )

    diagnostics = {
        "n_unique_vectors": int(uniq.shape[0]),
        "n_duplicate_groups": len(groups),
        "n_removed": int(removed.size),
        "kept_indices": kept.tolist(),
        "removed_indices": removed.tolist(),
        "duplicate_pairs": dup_pairs,  # [重复向量索引, 它保留的代表索引]
        "duplicate_groups": groups,
        "equality_rule": "exact_float64_value_equality",
    }
    return kept, diagnostics


# ---------------------------------------------------------------------------
# 2. random
# ---------------------------------------------------------------------------
def _random_select(n: int, k: int, seed: int) -> Tuple[np.ndarray, Dict]:
    """不放回的随机采样，结果按原始索引升序返回。"""
    rng = np.random.default_rng(int(seed))
    picked = rng.choice(n, size=k, replace=False)
    indices = np.sort(picked.astype(np.int64))
    diagnostics = {
        "selection_seed": int(seed),
        "keep_count": int(k),
        "sampling": "without_replacement",
        "rng": "numpy.random.default_rng(PCG64)",
        "sorted_by_original_index": True,
    }
    return indices, diagnostics


# ---------------------------------------------------------------------------
# 3/4. cosine_dedup 与 centered_dedup
# ---------------------------------------------------------------------------
def _threshold_dedup(x: np.ndarray, mode: str, threshold: float) -> Tuple[np.ndarray, Dict]:
    sim, sim_diag = similarity_matrix(x, mode=mode)
    result = greedy_threshold_dedup(sim, threshold)
    indices = result["indices"]
    diagnostics = {
        "threshold": float(threshold),
        "similarity_mode": mode,
        "n_removed": int(sim.shape[0] - indices.size),
        "removed_indices": result["removed"].tolist(),
        "max_sim_to_kept": [round(float(v), 6) for v in result["max_sim_to_kept"]],
        "greedy_order": "original_index_order",
        "rule": "drop if max cosine to any kept vector >= threshold",
    }
    diagnostics.update(sim_diag)
    return indices, diagnostics


# ---------------------------------------------------------------------------
# 5. semantic_repr（Facility Location 贪心）
# ---------------------------------------------------------------------------
def _facility_location(sim: np.ndarray, k: int) -> Tuple[np.ndarray, Dict]:
    """贪心最大化 F(A) = sum_i max_{j in A} C(i, j)，C = max(0, S)。

    每轮选增益最大的未选向量；增益相同则取原始索引较小者（np.argmax 取首个最大）。
    复杂度 O(k * n^2)，n <= 318 时开销可忽略。
    """
    mat = np.asarray(sim, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"expected a square similarity matrix, got shape {mat.shape}")
    n = mat.shape[0]
    c = np.maximum(mat, 0.0)

    cover = np.zeros(n, dtype=np.float64)   # 每个向量当前被覆盖到的最大相似度
    selected = np.zeros(n, dtype=bool)
    order = []
    gains = []
    for _ in range(int(k)):
        gains_vec = np.maximum(c - cover[:, None], 0.0).sum(axis=0)
        gains_vec[selected] = -np.inf      # 不重复选择
        j = int(np.argmax(gains_vec))      # 并列时取索引最小者
        gains.append(float(gains_vec[j]))
        selected[j] = True
        order.append(j)
        cover = np.maximum(cover, c[:, j])

    indices = np.sort(np.asarray(order, dtype=np.int64))
    cumulative = np.cumsum(gains)
    diagnostics = {
        "selection_order": [int(i) for i in order],
        "round_gains": [round(g, 8) for g in gains],
        "cumulative_coverage": [round(float(v), 8) for v in cumulative],
        "final_coverage": round(float(cover.sum()), 8),
        "objective": "F(A) = sum_i max_{j in A} max(0, S_ij)",
        "tie_break": "smallest original index",
        "keep_count": int(k),
    }
    return indices, diagnostics


# ---------------------------------------------------------------------------
# 统一入口
# ---------------------------------------------------------------------------
# 6. V2.0：自适应阈值 / 冗余约束代表性筛选
# ---------------------------------------------------------------------------
def quantile_threshold(sim: np.ndarray, quantile: float) -> Tuple[Optional[float], Dict]:
    """从严格上三角相似度分布取分位数作为自适应阈值。

    - 只统计 i < j，排除对角线，每对只算一次；
    - 使用 numpy 的线性插值分位数（method="linear"，与 numpy 默认一致）；
    - 单向量输入没有可用的向量对，返回 (None, {...})。
    """
    pairs = upper_triangle_values(sim)
    if pairs.size == 0:
        return None, {
            "n_pairs": 0,
            "note": "no off-diagonal pairs (single vector); quantile undefined",
        }
    tau = float(np.quantile(pairs, float(quantile), method="linear"))
    stats = {
        "n_pairs": int(pairs.size),
        "mean": float(pairs.mean()),
        "std": float(pairs.std()),
        "min": float(pairs.min()),
        "max": float(pairs.max()),
    }
    for p in (1, 5, 50, 95, 99):
        stats[f"p{p}"] = float(np.percentile(pairs, p))
    stats["interpolation"] = "numpy.quantile(method='linear')"
    return tau, stats


def _adaptive_dedup(x: np.ndarray, mode: str, quantile: float
                    ) -> Tuple[np.ndarray, Dict]:
    """阈值 = upper-triangle 相似度的分位数，然后做同款贪心去冗余。"""
    sim, sim_diag = similarity_matrix(x, mode=mode)
    tau, dist = quantile_threshold(sim, quantile)

    diagnostics: Dict = {
        "similarity_mode": mode,
        "quantile": float(quantile),
        "adaptive_threshold": tau,
        "similarity_distribution": dist,
        "threshold_source": "quantile",
        "greedy_order": "original_index_order",
        "rule": "drop if max cosine to any kept vector >= tau",
    }
    if tau is None:  # 单向量：无法计算分位数，直接保留
        diagnostics["n_removed"] = 0
        diagnostics["removed_indices"] = []
        diagnostics["max_sim_to_kept"] = []
        diagnostics.update(sim_diag)
        return np.array([0], dtype=np.int64), diagnostics

    result = greedy_threshold_dedup(sim, tau)
    indices = result["indices"]
    diagnostics.update(
        {
            "n_removed": int(sim.shape[0] - indices.size),
            "removed_indices": result["removed"].tolist(),
            "max_sim_to_kept": [round(float(v), 6) for v in result["max_sim_to_kept"]],
        }
    )
    diagnostics.update(sim_diag)
    return indices, diagnostics


def _representative_rcs(sim: np.ndarray, k: int, tau: float) -> Tuple[np.ndarray, Dict]:
    """固定冗余约束下的代表性筛选（fixed_rcs 与 arrs 共用）。

    每轮在"与已选集合的相似度严格小于 tau"的候选中选覆盖增益最大者；
    若全部候选都被约束挡住但还没选满 k，则进入 fallback：
        先选最大冗余度最小者，再选覆盖增益最大者，最后取原始索引最小者。
    """
    mat = np.asarray(sim, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"expected a square similarity matrix, got shape {mat.shape}")
    n = mat.shape[0]
    if not (1 <= int(k) <= n):
        raise ValueError(f"keep_count must be in [1, {n}], got {k}")
    tau = float(tau)
    c = np.maximum(mat, 0.0)

    cover = np.zeros(n, dtype=np.float64)
    selected = np.zeros(n, dtype=bool)
    redundancy = np.full(n, -np.inf, dtype=np.float64)  # r(j|A)，空集时为 -inf

    order: list = []
    gains: list = []
    cumulative: list = []
    round_red: list = []
    fallback_flags: list = []
    fallback_count = 0

    for _ in range(int(k)):
        gain = np.maximum(c - cover[:, None], 0.0).sum(axis=0)
        if not selected.any():
            allowed = ~selected
        else:
            allowed = (~selected) & (redundancy < tau)

        is_fallback = False
        if allowed.any():
            masked = np.where(allowed, gain, -np.inf)
            j = int(np.argmax(masked))          # 并列时 argmax 取最小索引
        else:
            cand = np.flatnonzero(~selected)
            # 最小冗余 -> 最大增益 -> 最小索引
            rank = np.lexsort((cand, -gain[cand], redundancy[cand]))
            j = int(cand[rank[0]])
            is_fallback = True
            fallback_count += 1

        step_gain = float(gain[j])
        order.append(j)
        gains.append(step_gain)
        round_red.append(0.0 if not np.isfinite(redundancy[j]) else float(redundancy[j]))
        fallback_flags.append(bool(is_fallback))
        selected[j] = True
        cover = np.maximum(cover, c[:, j])
        redundancy = np.maximum(redundancy, mat[:, j])
        cumulative.append(float(np.sum(gains)))

    idx = np.asarray(order, dtype=np.int64)
    sub = mat[np.ix_(idx, idx)] if idx.size > 1 else np.zeros((0, 0))
    pair_vals = upper_triangle_values(sub) if idx.size > 1 else np.array([])
    n_over = int((pair_vals >= tau).sum()) if pair_vals.size else 0

    diagnostics: Dict = {
        "similarity_mode": None,          # 由调用方填充
        "threshold": tau,
        "threshold_source": None,
        "selection_order": order,
        "round_gains": [round(g, 8) for g in gains],
        "cumulative_coverage": [round(v, 8) for v in cumulative],
        "round_max_redundancy": [round(v, 8) for v in round_red],
        "fallback_flags": fallback_flags,
        "fallback_count": int(fallback_count),
        "fallback_ratio": round(fallback_count / float(k), 6),
        "final_coverage": round(float(cover.sum()), 8),
        "selected_pair_mean_sim": round(float(pair_vals.mean()), 8) if pair_vals.size else None,
        "selected_pair_max_sim": round(float(pair_vals.max()), 8) if pair_vals.size else None,
        "n_pairs_over_threshold": n_over,
        "pair_over_ratio": round(n_over / float(pair_vals.size), 8) if pair_vals.size else 0.0,
        "keep_count": int(k),
        "objective": "F(A) = sum_i max_{j in A} max(0, S_ij)",
        "constraint": "candidate j allowed iff max_{a in A} S_ja < tau",
        "tie_break": "normal: largest gain -> smallest index; fallback: min redundancy -> largest gain -> smallest index",
    }
    return np.sort(idx), diagnostics


# ---------------------------------------------------------------------------
def select_text_basis(
    text_embeddings,
    method: str = METHOD_OFF,
    *,
    threshold: Optional[float] = None,
    keep_count: Optional[int] = None,
    keep_ratio: Optional[float] = None,
    selection_seed: int = 0,
    similarity_mode: str = "raw",
    quantile: Optional[float] = None,
    equality_mode: str = "inherited",
) -> SelectionResult:
    """按指定方法选出要保留的原始文本列索引。

    参数
    ----
    text_embeddings : array-like, (n_texts, dim)
    method          : off / exact_dedup / random / cosine_dedup / centered_dedup /
                      semantic_repr / adaptive_dedup / fixed_rcs / arrs
    threshold       : 余弦阈值 tau（cosine_dedup / centered_dedup / fixed_rcs）
    keep_count      : 目标保留条数（random / semantic_repr / fixed_rcs / arrs）
    keep_ratio      : 目标保留比例（与 keep_count 互斥）
    selection_seed  : random 的采样种子
    similarity_mode : 相似度口径 raw / centered（semantic_repr / adaptive_dedup /
                      fixed_rcs / arrs；cosine_dedup、centered_dedup 的口径固定）
    quantile        : 自适应阈值分位数（adaptive_dedup / arrs，默认 0.90）
    equality_mode   : 内部调试用，默认继承 config 的固定行为，保留参数位以便未来扩展

    返回
    ----
    SelectionResult：indices=None 表示 off（必须使用原始文本矩阵）。
    """
    if equality_mode != "inherited":  # 目前只有一种精确相等口径，避免误用
        raise ValueError(f"unsupported equality_mode {equality_mode!r}")

    x = as_2d_float(text_embeddings)
    n_original = int(x.shape[0])

    cfg = SelectionConfig(
        method=method,
        threshold=threshold,
        keep_count=keep_count,
        keep_ratio=keep_ratio,
        selection_seed=selection_seed,   # 不做 int() 截断：类型/符号由 validate 判定
        similarity_mode=similarity_mode,
        quantile=quantile,
    )
    cfg.validate(n_original)
    params = cfg.as_params(n_original)

    if method == METHOD_OFF:
        return SelectionResult(
            method=METHOD_OFF,
            indices=None,
            n_original=n_original,
            n_selected=n_original,
            params=params,
            diagnostics={
                "texts_used": "original_tensor",
                "modification": "none",
                "effective_similarity_mode": None,
            },
        )

    if method == METHOD_EXACT_DEDUP:
        indices, diag = _exact_dedup(x)
    elif method == METHOD_RANDOM:
        indices, diag = _random_select(
            n_original, int(params["keep_count"]), cfg.selection_seed
        )
    elif method == METHOD_COSINE_DEDUP:
        indices, diag = _threshold_dedup(x, "raw", float(threshold))
    elif method == METHOD_CENTERED_DEDUP:
        indices, diag = _threshold_dedup(x, "centered", float(threshold))
    elif method == METHOD_SEMANTIC_REPR:
        sim, sim_diag = similarity_matrix(x, mode=cfg.similarity_mode)
        indices, diag = _facility_location(sim, int(params["keep_count"]))
        diag.update(sim_diag)
    elif method == METHOD_ADAPTIVE_DEDUP:
        indices, diag = _adaptive_dedup(
            x, cfg.effective_similarity_mode, cfg.resolved_quantile
        )
    elif method in (METHOD_FIXED_RCS, METHOD_ARRS):
        sim, sim_diag = similarity_matrix(x, mode=cfg.effective_similarity_mode)
        k = int(params["keep_count"])
        if method == METHOD_ARRS:
            tau, dist = quantile_threshold(sim, cfg.resolved_quantile)
            source = "quantile"
        else:
            tau, dist, source = float(threshold), None, "fixed"
        if tau is None:  # 单向量：分位数无定义，直接保留
            indices = np.array([0], dtype=np.int64)
            diag = {
                "similarity_mode": cfg.effective_similarity_mode,
                "threshold": None,
                "threshold_source": source,
                "quantile": cfg.resolved_quantile,
                "adaptive_threshold": None,
                "similarity_distribution": dist,
                "selection_order": [0],
                "round_gains": [],
                "cumulative_coverage": [],
                "fallback_flags": [],
                "fallback_count": 0,
                "fallback_ratio": 0.0,
                "n_pairs_over_threshold": 0,
                "pair_over_ratio": 0.0,
                "note": "single vector; threshold undefined",
            }
        else:
            indices, diag = _representative_rcs(sim, k, tau)
            diag["similarity_mode"] = cfg.effective_similarity_mode
            diag["threshold_source"] = source
            if method == METHOD_ARRS:
                diag["quantile"] = cfg.resolved_quantile
                diag["adaptive_threshold"] = tau
                diag["similarity_distribution"] = dist
        diag.update(sim_diag)
    else:  # pragma: no cover - validate 已拦截
        raise ValueError(f"unhandled method {method!r}")

    indices = np.asarray(indices, dtype=np.int64)
    if indices.ndim != 1 or indices.size == 0:
        raise ValueError("selector returned no indices; this is a bug")
    if np.any(indices < 0) or np.any(indices >= n_original):
        raise ValueError("selector returned out-of-range indices; this is a bug")
    if np.unique(indices).size != indices.size:
        raise ValueError("selector returned duplicate indices; this is a bug")

    diag.setdefault("n_duplicate_groups", 0)
    diag.setdefault("n_removed", int(n_original - indices.size))
    # 记录实际生效的相似度口径（cosine_dedup 恒 raw、centered_dedup 恒 centered）
    diag["effective_similarity_mode"] = cfg.effective_similarity_mode
    diag["selection_seed"] = int(cfg.selection_seed)
    return SelectionResult(
        method=method,
        indices=indices,
        n_original=n_original,
        n_selected=int(indices.size),
        params=params,
        diagnostics=diag,
    )


def resolve_texts(text_embeddings, result: SelectionResult):
    """按筛选结果取出用于矩阵乘法的文本矩阵。

    off（indices is None）时原样返回输入对象本身，绝不重建完整索引数组，
    以保证原始计算路径逐行一致。
    """
    if result.indices is None:
        return text_embeddings
    arr = np.asarray(text_embeddings)
    return arr[result.indices]
