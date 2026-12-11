"""图像响应相似度（V4.2 冻结口径）。

R_cal = I_cal · Tᵀ
对 R_cal 的每一列（每个语义基在所有校准图像上的响应）做中心化，
再在语义基之间计算余弦 —— 即 Pearson 相关系数。

关键约定（与 V4.2 `run.py` 第 38 行一致）：
    Sr = cosine_similarity((Rc - Rc.mean(0)).T)
- 不使用相关系数绝对值；
- 常量响应列中心化后为零向量，按 `similarity.l2_normalize` 的零范数规则，
  它与所有语义基（包括自身）的相关系数记为 0，并在诊断里显式记录；
- 只使用校准图像，不使用标签。
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from text_selection.similarity import cosine_similarity, l2_normalize

# 判定“常量响应列”的阈值（与 V4.2/V4.3 的 1e-16 对齐）
ZERO_VAR_EPS = 1e-16


def response_matrix(img: np.ndarray, texts: np.ndarray,
                    dtype: np.dtype = np.float64) -> np.ndarray:
    """R = I · Tᵀ，返回 (n_images, n_texts) 的 float 矩阵。

    与 V4.2 相同：先按 float32 计算（torch），再转 float64 供后续统计。
    """
    img = np.asarray(img)
    texts = np.asarray(texts)
    if img.ndim != 2 or texts.ndim != 2:
        raise ValueError("img and texts must be 2-D")
    if img.shape[1] != texts.shape[1]:
        raise ValueError(f"dimension mismatch: {img.shape} vs {texts.shape}")
    rep = (img.astype(np.float32) @ texts.astype(np.float32).T).astype(dtype)
    if not np.isfinite(rep).all():
        raise ValueError("response matrix contains non-finite values")
    return rep


def centered_pearson(responses: np.ndarray, eps: float = ZERO_VAR_EPS
                     ) -> Tuple[np.ndarray, Dict]:
    """对响应矩阵的列做中心化后的 Pearson 相关矩阵（语义基 × 语义基）。

    responses: (n_images, n_texts)，通常只含校准图像。
    返回 (S, diagnostics)。诊断包含常量列数量、方差范围、是否含非有限值。
    """
    arr = np.asarray(responses, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"responses must be 2-D, got shape {arr.shape}")
    if arr.shape[0] < 2:
        raise ValueError("need at least 2 calibration images for Pearson correlation")
    if not np.isfinite(arr).all():
        raise ValueError("responses contain non-finite values")

    var = arr.var(axis=0, ddof=0)
    constant = var <= eps
    centered = arr - arr.mean(axis=0, keepdims=True)
    # 与 V4.2 一致：centered.T 的行是语义基，cosine_similarity 内部再做行归一化
    sim = cosine_similarity(centered.T)

    # 与 V4.2 完全一致：不对角线做任何“修正”。
    # 非常量列的对角自然约为 1；常量列（零向量）对角为 0，与 V4.2 相同。
    diag = np.diag(sim).copy()

    diagnostics = {
        "n_images": int(arr.shape[0]),
        "n_texts": int(arr.shape[1]),
        "n_constant_columns": int(constant.sum()),
        "constant_indices": np.flatnonzero(constant).tolist(),
        "variance_min": float(var.min()),
        "variance_max": float(var.max()),
        "diagonal_min": float(diag.min()),
        "diagonal_max": float(diag.max()),
        "n_finite": bool(np.isfinite(sim).all()),
        "definition": "pearson r of centered response columns; abs not used",
        "zero_variance_policy": "constant column -> zero vector -> correlation 0 with all",
    }
    return sim, diagnostics


def residual_similarity(responses: np.ndarray, rank: int = 1,
                        eps: float = ZERO_VAR_EPS) -> Tuple[np.ndarray, Dict]:
    """去掉前 rank 个主方向后的残差响应相关矩阵（H1：Residual Response）。

    1. 对每列中心化 → X；
    2. 对 X 做 SVD，取前 rank 个右奇异向量 V；
    3. X_res = X − (X Vᵀ) V；
    4. 计算 X_res 各列之间的余弦（= Pearson 相关）。

    残差只用于“选出哪些列”，下游表征仍用原始响应；不使用标签。
    """
    arr = np.asarray(responses, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"responses must be 2-D, got shape {arr.shape}")
    if arr.shape[0] < 2:
        raise ValueError("need at least 2 calibration images")
    if not np.isfinite(arr).all():
        raise ValueError("responses contain non-finite values")
    rank = int(rank)
    if rank < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")

    x = arr - arr.mean(axis=0, keepdims=True)
    u, sv, vt = np.linalg.svd(x, full_matrices=False)
    r = min(rank, vt.shape[0])
    v = vt[:r]                                  # (r, M)
    x_res = x - (x @ v.T) @ v                   # (N, M)
    sim = cosine_similarity(x_res.T)

    total = float((sv ** 2).sum())
    removed = float((sv[:r] ** 2).sum())
    diag = {
        "n_images": int(arr.shape[0]),
        "n_texts": int(arr.shape[1]),
        "rank": r,
        "removed_variance_ratio": (removed / total) if total > 0 else 0.0,
        "top_singular_values": [float(x) for x in sv[: max(r, 3)]],
        "residual_norm_ratio": float(np.linalg.norm(x_res) / max(np.linalg.norm(x), eps)),
        "diagonal_min": float(np.diag(sim).min()),
        "diagonal_max": float(np.diag(sim).max()),
        "n_constant_columns_after": int((x_res.var(axis=0) <= eps).sum()),
        "definition": "cosine of column-centered residuals after removing top-rank SVD directions",
        "abs_used": False,
        "labels_used": False,
    }
    return sim, diag


def response_variance(responses: np.ndarray) -> np.ndarray:
    """每个语义基在校准集上的响应方差（ddof=0），供幅度补偿使用。"""
    arr = np.asarray(responses, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"responses must be 2-D, got shape {arr.shape}")
    var = arr.var(axis=0, ddof=0)
    if not np.isfinite(var).all():
        raise ValueError("response variance contains non-finite values")
    return var


def pearson_from_calibration(img: np.ndarray, texts: np.ndarray, cal_idx: np.ndarray,
                             eps: float = ZERO_VAR_EPS) -> Tuple[np.ndarray, Dict]:
    """便捷入口：只用校准图像计算响应相关矩阵。"""
    cal_idx = np.asarray(cal_idx, dtype=np.int64)
    if cal_idx.ndim != 1 or cal_idx.size == 0:
        raise ValueError("cal_idx must be a non-empty 1-D array")
    if cal_idx.min() < 0 or cal_idx.max() >= len(img):
        raise ValueError("cal_idx out of range")
    responses = response_matrix(np.asarray(img)[cal_idx], texts)
    return centered_pearson(responses, eps=eps)
