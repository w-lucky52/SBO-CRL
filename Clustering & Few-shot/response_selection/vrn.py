"""VRN：Virtual Replication Normalization（严格复现 V4.2 的 fewfeat）。

数学定义（与 V4.2 `run.py::fewfeat` 逐项一致）：

    M      = Σ_j m_j                         （校准集总维度）
    μ      = Σ_a Σ_j m_j r_aj / (N_cal·M)    （只用校准集拟合的全局标量均值）
    μ_i    = Σ_j m_j r_ij / M                （当前样本的加权行均值）
    σ_i    = sqrt( Σ_j m_j (r_ij − μ_i)² / (M − 1) )
    z_ij   = sqrt(m_j) · (r_ij − μ) / σ_i

- μ 只在校准集上拟合；σ_i 只用当前样本自身计算；
- 先标准化再乘 sqrt(m_j)，等价于把每个代表列“虚拟复制” m_j 份后做 z-score；
- 禁止“先乘 sqrt(m_j) 再用旧版 Few-shot 归一化”这种替代做法。
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

DTYPE = np.float32


class VRNFailure(ValueError):
    """VRN 归一化无定义（例如 σ=0、M<2、计数非法）。"""


def _validate_counts(counts: np.ndarray, n_cols: int) -> np.ndarray:
    cnt = np.asarray(counts)
    if cnt.ndim != 1 or cnt.size != n_cols:
        raise VRNFailure(f"counts must be 1-D of length {n_cols}, got shape {cnt.shape}")
    if cnt.dtype.kind not in ("i", "u"):
        raise VRNFailure(f"counts must be integers, got dtype {cnt.dtype}")
    cnt = cnt.astype(np.int64, copy=False)
    if (cnt < 1).any():
        raise VRNFailure(f"counts must be >= 1, got {cnt.tolist()}")
    if int(cnt.sum()) < 2:
        raise VRNFailure("M = sum(counts) must be >= 2 for the (M-1) denominator")
    return cnt


def _as_matrix(x: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise VRNFailure(f"{name} must be 2-D, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise VRNFailure(f"{name} contains non-finite values")
    return arr


def vrn_transform(cal: np.ndarray, x: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """按 V4.2 定义把 (N, k) 的选中响应转成 VRN 表征（float32）。

    cal: 校准集上选中列的响应 (N_cal, k)
    x:   待转换样本的选中列响应 (N, k)
    counts: 每个代表语义基代表的原始维度数 (k,)
    """
    cal = _as_matrix(cal, "cal")
    x = _as_matrix(x, "x")
    if cal.shape[1] != x.shape[1]:
        raise VRNFailure(f"cal has {cal.shape[1]} cols but x has {x.shape[1]}")
    cnt = _validate_counts(counts, cal.shape[1])
    m = int(cnt.sum())

    mu = float((cal * cnt).sum() / (cal.shape[0] * m))
    if not np.isfinite(mu):
        raise VRNFailure("global calibration mean is non-finite")

    row_mean = (x * cnt).sum(axis=1, keepdims=True) / m
    sd = np.sqrt(((x - row_mean) ** 2 * cnt).sum(axis=1, keepdims=True) / (m - 1))
    if not np.isfinite(sd).all():
        raise VRNFailure("per-sample weighted std is non-finite")
    if np.any(sd <= 0):
        bad = np.flatnonzero(sd.ravel() <= 0).tolist()
        raise VRNFailure(f"per-sample weighted std is zero for rows {bad[:10]}")

    z = ((x - mu) / sd) * np.sqrt(cnt)
    z = z.astype(DTYPE)
    if not np.isfinite(z).all():
        raise VRNFailure("VRN output contains non-finite values")
    return z


def expand_counts(counts: np.ndarray) -> np.ndarray:
    """把每个代表列展开成 m_j 份的列索引（用于“显式复制”等价性测试）。"""
    cnt = np.asarray(counts)
    if cnt.ndim != 1 or cnt.dtype.kind not in ("i", "u") or (cnt < 1).any():
        raise VRNFailure("counts must be positive integers")
    return np.repeat(np.arange(cnt.size, dtype=np.int64), cnt.astype(np.int64))


def replicate(matrix: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """显式复制：第 j 列重复 m_j 次，供等价性验证与教学用途。"""
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2:
        raise VRNFailure("matrix must be 2-D")
    rep = expand_counts(counts)
    if arr.shape[1] != int(np.asarray(counts).size):
        raise VRNFailure("matrix columns must equal len(counts)")
    return arr[:, rep]


def gram(matrix: np.ndarray) -> np.ndarray:
    """Gram 矩阵 z zᵀ（float64）。"""
    arr = np.asarray(matrix, dtype=np.float64)
    return arr @ arr.T


def diagnostics(cal: np.ndarray, x: np.ndarray, counts: np.ndarray) -> Dict:
    """VRN 的可落盘诊断（不含逐样本数据）。"""
    cal = _as_matrix(cal, "cal")
    x = _as_matrix(x, "x")
    cnt = _validate_counts(counts, cal.shape[1])
    m = int(cnt.sum())
    mu = float((cal * cnt).sum() / (cal.shape[0] * m))
    row_mean = (x * cnt).sum(axis=1, keepdims=True) / m
    sd = np.sqrt(((x - row_mean) ** 2 * cnt).sum(axis=1, keepdims=True) / (m - 1))
    return {
        "n_calibration": int(cal.shape[0]),
        "n_eval": int(x.shape[0]),
        "k": int(cal.shape[1]),
        "M": m,
        "global_mean": mu,
        "std_min": float(np.min(sd)),
        "std_max": float(np.max(sd)),
        "count_min": int(cnt.min()),
        "count_max": int(cnt.max()),
        "formula": "z_ij = sqrt(m_j) * (r_ij - mu_cal) / sigma_i",
        "mu_source": "calibration only",
        "sigma_source": "per-sample only",
    }
