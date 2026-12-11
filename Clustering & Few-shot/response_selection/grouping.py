"""语义基分组与补偿权重（V4.2 冻结口径）。

分组
----
把每个原始语义基分配给“相似度最高”的保留语义基：
    a = argmax(S[:, idx], axis=1)
    a[idx] = arange(k)          # 代表必须归属自己对应的组
因此每组至少 1 个语义基，Σ 组大小 = M。

数量补偿
--------
    w_j = sqrt(m_j)

幅度补偿（仅聚类）
------------------
    w_j = sqrt( Σ_{i∈group j} Var(R_cal[:, i]) / Var(R_cal[:, idx_j]) )
方差为 ddof=0；代表列的方差必须 > 1e-16，否则抛错而不是静默兜底。
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

ZERO_VAR_EPS = 1e-16
WEIGHTS: Tuple[str, ...] = ("count", "amplitude")


def assign_groups(sim: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """按相似度矩阵把每个语义基分配给最近的保留代表。

    sim: (M, M) 相似度（text 余弦或 response Pearson）
    idx: (k,) 保留索引（唯一、升序）
    返回 a: (M,) 每个语义基所属的组编号（0..k-1）。
    """
    mat = np.asarray(sim, dtype=np.float64)
    idx = np.asarray(idx, dtype=np.int64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"sim must be square, got {mat.shape}")
    if not np.isfinite(mat).all():
        raise ValueError("sim contains non-finite values")
    m = mat.shape[0]
    if idx.ndim != 1 or idx.size == 0:
        raise ValueError("idx must be a non-empty 1-D array")
    if np.unique(idx).size != idx.size:
        raise ValueError("idx contains duplicates")
    if idx.min() < 0 or idx.max() >= m:
        raise ValueError(f"idx out of range [0,{m})")

    a = np.argmax(mat[:, idx], axis=1).astype(np.int64)
    a[idx] = np.arange(idx.size, dtype=np.int64)   # 代表自归属
    return a


def group_counts(assign: np.ndarray, n_groups: int, n_texts: int) -> np.ndarray:
    """组大小，正整数，和为 n_texts。"""
    a = np.asarray(assign, dtype=np.int64)
    if a.ndim != 1:
        raise ValueError("assign must be 1-D")
    if a.size != n_texts:
        raise ValueError(f"assign length {a.size} != n_texts {n_texts}")
    if a.min() < 0 or a.max() >= n_groups:
        raise ValueError("assign out of range")
    cnt = np.bincount(a, minlength=n_groups).astype(np.int64)
    if (cnt < 1).any():
        raise ValueError(f"every group must be non-empty, got counts {cnt.tolist()}")
    if int(cnt.sum()) != int(n_texts):
        raise ValueError(f"counts sum {int(cnt.sum())} != n_texts {n_texts}")
    return cnt


def count_weights(counts: np.ndarray) -> np.ndarray:
    """w = sqrt(m_j)。保留全部语义基时（cnt 全 1）权重全为 1。"""
    cnt = np.asarray(counts, dtype=np.float64)
    if cnt.ndim != 1 or cnt.size == 0:
        raise ValueError("counts must be a non-empty 1-D array")
    if not np.isfinite(cnt).all() or (cnt < 1).any():
        raise ValueError("counts must be finite and >= 1")
    w = np.sqrt(cnt)
    if not np.isfinite(w).all():
        raise ValueError("count weights are non-finite")
    return w


def amplitude_weights(assign: np.ndarray, response_var: np.ndarray,
                      idx: np.ndarray, eps: float = ZERO_VAR_EPS
                      ) -> Tuple[np.ndarray, Dict]:
    """w_j = sqrt(组内响应方差之和 / 代表响应方差)。"""
    a = np.asarray(assign, dtype=np.int64)
    var = np.asarray(response_var, dtype=np.float64)
    idx = np.asarray(idx, dtype=np.int64)
    n_groups = idx.size
    if var.ndim != 1:
        raise ValueError("response_var must be 1-D")
    if not np.isfinite(var).all():
        raise ValueError("response_var contains non-finite values")
    if var.size <= int(idx.max()):
        raise ValueError("response_var shorter than idx range")

    rep_var = var[idx]
    bad = np.flatnonzero(~(rep_var > eps))
    if bad.size:
        raise ValueError(
            "representative response variance is zero or too small at indices "
            f"{idx[bad].tolist()} (values {rep_var[bad].tolist()}); "
            "amplitude compensation is undefined for constant response columns")

    sums = np.bincount(a, weights=var, minlength=n_groups).astype(np.float64)
    if not np.isfinite(sums).all() or (sums <= 0).any():
        raise ValueError("group variance sums must be finite and positive")
    ratio = sums / rep_var
    if not np.isfinite(ratio).all() or (ratio <= 0).any():
        raise ValueError("amplitude ratios must be finite and positive")
    w = np.sqrt(ratio)
    diagnostics = {
        "group_variance_sum": sums.tolist(),
        "representative_variance": rep_var.tolist(),
        "amplitude_ratio": ratio.tolist(),
        "weight_min": float(w.min()),
        "weight_max": float(w.max()),
        "zero_variance_policy": "raise (no silent fallback)",
    }
    return w, diagnostics


def build_groups(sim: np.ndarray, idx: np.ndarray, weight: str,
                 response_var: Optional[np.ndarray] = None,
                 eps: float = ZERO_VAR_EPS) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """一次性完成分组 + 权重。

    weight: "none" / "count" / "amplitude"
    返回 (counts, weights, diagnostics)。
    """
    idx = np.asarray(idx, dtype=np.int64)
    m = int(np.asarray(sim).shape[0])
    if weight not in ("none", "count", "amplitude"):
        raise ValueError(f"unknown weight {weight!r}")

    if weight == "none":
        cnt = np.ones(idx.size, dtype=np.int64)
        w = np.ones(idx.size, dtype=np.float64)
        return cnt, w, {"weight": "none", "counts": cnt.tolist()}

    a = assign_groups(sim, idx)
    cnt = group_counts(a, idx.size, m)
    diagnostics: Dict = {
        "assignment": a.tolist(),
        "counts": cnt.tolist(),
        "count_sum": int(cnt.sum()),
        "weight": weight,
    }
    if weight == "count":
        w = count_weights(cnt)
        diagnostics["weight_rule"] = "sqrt(group_size)"
    else:
        if response_var is None:
            raise ValueError("amplitude compensation requires response_var")
        w, amp_diag = amplitude_weights(a, response_var, idx, eps=eps)
        diagnostics.update(amp_diag)
        diagnostics["weight_rule"] = "sqrt(sum_group_var / representative_var)"
    if not np.isfinite(w).all():
        raise ValueError("weights contain non-finite values")
    return cnt, w, diagnostics
