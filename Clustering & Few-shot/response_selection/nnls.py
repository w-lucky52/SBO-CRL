"""NNLS 几何优化（V4.3 探索方法，可选扩展，不是默认算法）。

V4.3 冻结口径：
- 从校准集局部索引里取 16384 个互不相同的无序对（seed 20261212）；
- X = (R_cal[p0] − R_cal[p1])²，逐语义基平方差；目标 target = X.sum(1)（原始平方距离）；
- 在选中列上解非负最小二乘 u = argmin ||X[:,idx]·u − target||，列先按范数归一化；
- 权重 w = sqrt(u)；有效维度 active = #{w > 1e-10}；
- 仅报告几何诊断与聚类，不引入任意权重的 Few-shot 归一化。

本模块不宣称稳定收益，只提供可复现的实现与诊断。
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from scipy.optimize import nnls
from scipy.spatial.distance import cdist

ACTIVE_EPS = 1e-10
COLUMN_SCALE_EPS = 1e-15


def calibration_pairs(n_cal: int, n_pairs: int = 16384,
                      seed: int = 20261212) -> Tuple[np.ndarray, Dict]:
    """确定性的无序对采样（与 V4.3 `pairs()` 相同）。"""
    n_cal = int(n_cal)
    n_pairs = int(n_pairs)
    if n_cal < 2:
        raise ValueError("need at least 2 calibration images")
    out = set()
    rng = np.random.default_rng(int(seed))
    while len(out) < n_pairs:
        for x, y in rng.integers(0, n_cal, size=(n_pairs, 2)):
            x, y = int(x), int(y)
            if x != y:
                out.add((min(x, y), max(x, y)))
            if len(out) == n_pairs:
                break
    arr = np.array(sorted(out), dtype=np.int64)
    return arr, {
        "n_calibration": n_cal,
        "n_pairs": int(arr.shape[0]),
        "seed": int(seed),
        "distinct_pairs": True,
        "ordered": "sorted (i<j)",
    }


def squared_difference_matrix(cal_responses: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """X = (R[p0] − R[p1])²，形状 (n_pairs, M)。"""
    cal = np.asarray(cal_responses, dtype=np.float64)
    pairs = np.asarray(pairs, dtype=np.int64)
    if cal.ndim != 2:
        raise ValueError("cal_responses must be 2-D")
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("pairs must be (n,2)")
    if pairs.min() < 0 or pairs.max() >= cal.shape[0]:
        raise ValueError("pairs index out of range")
    diff = cal[pairs[:, 0]] - cal[pairs[:, 1]]
    x = diff ** 2
    if not np.isfinite(x).all():
        raise ValueError("squared difference matrix contains non-finite values")
    return x


def scaled_nnls(x: np.ndarray, target: np.ndarray,
                max_iter_factor: int = 30) -> Tuple[np.ndarray, Dict]:
    """列归一化后的 NNLS，返回原始尺度的权重 u（未开方）。"""
    mat = np.asarray(x, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    if mat.ndim != 2 or y.ndim != 1 or mat.shape[0] != y.size:
        raise ValueError(f"shape mismatch: {mat.shape} vs {y.shape}")
    if not np.isfinite(mat).all() or not np.isfinite(y).all():
        raise ValueError("nnls inputs contain non-finite values")

    scale = np.linalg.norm(mat, axis=0)
    good = scale > COLUMN_SCALE_EPS
    u = np.zeros(mat.shape[1], dtype=np.float64)
    if not good.any():
        raise ValueError("all columns are (near) zero; NNLS is undefined")
    z, residual = nnls(mat[:, good] / scale[good], y,
                       maxiter=max_iter_factor * mat.shape[1])
    u[good] = z / scale[good]
    if not np.isfinite(u).all() or np.any(u < -1e-12):
        raise ValueError("nnls returned invalid weights")
    return u, {
        "n_columns": int(mat.shape[1]),
        "n_used_columns": int(good.sum()),
        "residual_norm": float(residual),
        "max_iter": int(max_iter_factor * mat.shape[1]),
        "zero_columns": int((~good).sum()),
    }


def amplitude_nnls(cal_responses: np.ndarray, idx: np.ndarray,
                   pairs: np.ndarray) -> Tuple[np.ndarray, Dict]:
    """在选中列上拟合 NNLS 权重 w = sqrt(u)，返回 (w, diagnostics)。"""
    idx = np.asarray(idx, dtype=np.int64)
    x = squared_difference_matrix(cal_responses, pairs)
    target = x.sum(axis=1)
    z = x[:, idx]
    u, fit_diag = scaled_nnls(z, target)
    if np.any(u < 0):
        raise ValueError("nnls weights must be non-negative")
    w = np.sqrt(u)
    if not np.isfinite(w).all():
        raise ValueError("sqrt(nnls) weights contain non-finite values")
    return w, {
        **fit_diag,
        "k": int(idx.size),
        "active": int((w > ACTIVE_EPS).sum()),
        "weight_min": float(w.min()),
        "weight_max": float(w.max()),
        "method": "nnls",
    }


def scale_only_weights(cal_responses: np.ndarray, idx: np.ndarray,
                       pairs: np.ndarray) -> Tuple[np.ndarray, Dict]:
    """对照：单一全局尺度 sqrt(scale2)，满足 Σ w²·x = target 的最小二乘标量解。"""
    idx = np.asarray(idx, dtype=np.int64)
    x = squared_difference_matrix(cal_responses, pairs)
    target = x.sum(axis=1)
    raw = x[:, idx].sum(axis=1)
    denom = float(raw @ raw)
    if denom <= 0:
        raise ValueError("scale-only control is undefined (zero raw distance)")
    scale2 = float(raw @ target) / denom
    if not np.isfinite(scale2) or scale2 <= 0:
        raise ValueError(f"invalid scale2={scale2}")
    w = np.full(idx.size, np.sqrt(scale2), dtype=np.float64)
    return w, {"method": "scale_only", "scale2": scale2, "k": int(idx.size)}


def distance_nrmse(d: np.ndarray, ref: np.ndarray) -> float:
    """NRMSE = sqrt(mean((d-ref)²) / mean(ref²))。"""
    d = np.asarray(d, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    denom = float(np.mean(ref ** 2))
    if denom <= 0:
        raise ValueError("reference distance has zero energy")
    return float(np.sqrt(np.mean((d - ref) ** 2) / denom))


def knn_overlap(d: np.ndarray, ref: np.ndarray, k: int = 10) -> float:
    """Top-k 近邻重合率（按行比较）。"""
    d = np.asarray(d, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    if d.shape != ref.shape:
        raise ValueError(f"distance matrices differ: {d.shape} vs {ref.shape}")
    if k > ref.shape[1]:
        raise ValueError(f"k={k} exceeds reference population {ref.shape[1]}")
    a = np.argsort(d, axis=1)[:, :k]
    b = np.argsort(ref, axis=1)[:, :k]
    return float(np.mean([len(set(i) & set(j)) / k for i, j in zip(a, b)]))


def anchor_split(n_eval: int, n_anchors: int = 128, n_references: int = 1024,
                 seed: int = 20261211) -> Tuple[np.ndarray, np.ndarray]:
    """V4.2/V4.3 共用的锚点/参考集划分（评测池内、与校准集无关）。"""
    n_eval = int(n_eval)
    if n_eval < n_anchors + n_references:
        raise ValueError(f"n_eval={n_eval} too small for {n_anchors}+{n_references}")
    perm = np.random.default_rng(int(seed)).permutation(n_eval)
    return perm[:n_anchors], perm[n_anchors:n_anchors + n_references]


def geometry(ref_raw: np.ndarray, cfg_raw: np.ndarray,
             anchors: np.ndarray, references: np.ndarray,
             l2_normalize_fn, k: int = 10) -> Dict:
    """相对“全基未加权几何”的偏差（与 V4.2 run.py 一致）。

    ref_raw : 完整响应矩阵 (N_eval, M)
    cfg_raw : 当前配置的表征 (N_eval, k)，已乘权重（未加权配置则 w=1）
    返回 l2_nrmse / raw_nrmse（越小说明越接近全基几何）与 knn10 重合率。
    """
    a = np.asarray(anchors, dtype=np.int64)
    b = np.asarray(references, dtype=np.int64)
    ref = np.asarray(ref_raw, dtype=np.float64)
    cfg = np.asarray(cfg_raw, dtype=np.float64)
    if ref.ndim != 2 or cfg.ndim != 2:
        raise ValueError("representations must be 2-D")
    if ref.shape[0] != cfg.shape[0]:
        raise ValueError(f"row mismatch: {ref.shape} vs {cfg.shape}")

    d0 = cdist(ref[a], ref[b])
    z_ref = l2_normalize_fn(ref)
    dn0 = cdist(z_ref[a], z_ref[b])
    nn0 = np.argsort(dn0, axis=1)[:, :k]

    d1 = cdist(cfg[a], cfg[b])
    z_cfg = l2_normalize_fn(cfg)
    dn1 = cdist(z_cfg[a], z_cfg[b])
    nn1 = np.argsort(dn1, axis=1)[:, :k]
    return {
        "raw_nrmse": distance_nrmse(d1, d0),
        "l2_nrmse": distance_nrmse(dn1, dn0),
        "knn10": float(np.mean([len(set(i) & set(j)) / k for i, j in zip(nn1, nn0)])),
        "n_anchors": int(a.size),
        "n_references": int(b.size),
    }
