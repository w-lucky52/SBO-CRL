"""文本相似度计算：L2 归一化、中心化、余弦相似度与统计。

数值约定（research/DESIGN.md 有完整说明）：
- 内部统一用 float64 计算，避免缓存里的 float16 在累加时溢出（实测 float16 std 会变 inf）。
- 零范数 / 近零范数行的归一化结果定义为全零向量，其与其他向量的余弦相似度因此为 0，
  不会产生 NaN / Inf。中心化后若整行退化（例如所有文本向量相同），同样按此规则处理。
- 余弦相似度结果裁剪到 [-1, 1]，抵消浮点误差导致的 1.0000001。
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

# 归一化时视为“零范数”的阈值
ZERO_NORM_EPS = 1e-12

# 统计输出里使用的分位数（%）
PERCENTILES: Tuple[int, ...] = (1, 5, 25, 50, 75, 95, 99)


def as_2d_float(x, name: str = "text_embeddings") -> np.ndarray:
    """校验并转换为 (n, d) 的 float64 矩阵，不做任何数值改动。"""
    if isinstance(x, np.ndarray) and x.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got shape {x.shape}")
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} is empty, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values (NaN/Inf)")
    return arr


def l2_normalize(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """按行 L2 归一化，返回 (归一化矩阵, 零范数行掩码)。

    零范数行原样保留为零向量，不抛异常、不产生 NaN。
    """
    arr = np.ascontiguousarray(x, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=1)
    zero_mask = norms <= ZERO_NORM_EPS
    safe = np.where(zero_mask, 1.0, norms)
    out = arr / safe[:, None]
    out[zero_mask] = 0.0
    return out, zero_mask


def center(x: np.ndarray) -> np.ndarray:
    """减去特征维上的公共均值 mu = mean(T, axis=0)。返回新数组，不改入参。"""
    arr = np.asarray(x, dtype=np.float64)
    return arr - arr.mean(axis=0, keepdims=True)


def cosine_similarity(a: np.ndarray, b: Optional[np.ndarray] = None) -> np.ndarray:
    """余弦相似度矩阵 S(i, j) = <a_i, b_j> / (||a_i|| ||b_j||)。

    a 与 b 分别做行归一化；零范数行对应的相似度为 0。
    b 为空时计算 a 与自身的对称矩阵。
    """
    a_norm, _ = l2_normalize(as_2d_float(a, "a"))
    if b is None:
        b_norm = a_norm
    else:
        b_arr = as_2d_float(b, "b")
        if b_arr.shape[1] != a_norm.shape[1]:
            raise ValueError(
                f"dimension mismatch: a has {a_norm.shape[1]} dims, b has {b_arr.shape[1]}"
            )
        b_norm, _ = l2_normalize(b_arr)
    sim = a_norm @ b_norm.T
    return np.clip(sim, -1.0, 1.0)


def similarity_matrix(x: np.ndarray, mode: str = "raw") -> Tuple[np.ndarray, Dict]:
    """按模式计算文本自相似度矩阵。

    mode="raw"      : 直接对原始文本向量求余弦。
    mode="centered" : 先减去公共均值再做余弦（注意：只用于筛选依据，
                      返回的索引仍然指向原始文本向量）。
    """
    arr = as_2d_float(x)
    if mode == "raw":
        work = arr
        n_zero = int((np.linalg.norm(arr, axis=1) <= ZERO_NORM_EPS).sum())
        diag = {"sim_input": "raw", "n_zero_norm_rows": n_zero}
    elif mode == "centered":
        work = center(arr)
        _, zero_mask = l2_normalize(work)
        n_zero = int(zero_mask.sum())
        diag = {
            "sim_input": "centered",
            "n_zero_norm_rows": n_zero,
            "mean_vector_norm": float(np.linalg.norm(arr.mean(axis=0))),
        }
    else:
        raise ValueError(f"unknown similarity mode {mode!r}; expected 'raw' or 'centered'")

    sim = cosine_similarity(work)
    diag["n"] = int(arr.shape[0])
    diag["dim"] = int(arr.shape[1])
    return sim, diag


def upper_triangle_values(sim: np.ndarray) -> np.ndarray:
    """取严格上三角（i < j）的值：既排除对角线，也避免同一对向量统计两次。"""
    arr = np.asarray(sim)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"expected a square matrix, got shape {arr.shape}")
    iu = np.triu_indices(arr.shape[0], k=1)
    return arr[iu]


def describe(values: np.ndarray) -> Dict[str, float]:
    """均值、标准差、极值与分位数的紧凑描述。空输入返回 NaN 计数 0。"""
    vals = np.asarray(values, dtype=np.float64).ravel()
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {"count": 0}
    out: Dict[str, float] = {
        "count": int(vals.size),
        "mean": float(vals.mean()),
        "std": float(vals.std()),
        "min": float(vals.min()),
        "max": float(vals.max()),
    }
    for p in PERCENTILES:
        out[f"p{p}"] = float(np.percentile(vals, p))
    return out


def norm_stats(x: np.ndarray) -> Dict[str, float]:
    """文本向量范数统计。"""
    norms = np.linalg.norm(as_2d_float(x), axis=1)
    stats = describe(norms)
    stats["n_zero_norm"] = int((norms <= ZERO_NORM_EPS).sum())
    # 归一化后范数应接近 1；记录偏离程度便于识别未归一化的输入
    stats["max_abs_dev_from_1"] = float(np.abs(norms - 1.0).max())
    return stats


def greedy_threshold_dedup(sim: np.ndarray, threshold: float) -> Dict:
    """按原始顺序的贪心去冗余。

    保留第 0 个向量；依次检查后续向量，若与任一已保留向量的余弦相似度
    >= threshold 则舍弃，否则保留。返回 {'indices', 'removed', 'max_sim_to_kept'}。
    """
    mat = np.asarray(sim, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"expected a square similarity matrix, got shape {mat.shape}")
    n = mat.shape[0]
    tau = float(threshold)

    keep = [0]
    removed = []
    max_sims = []
    for i in range(1, n):
        if keep:
            best = float(mat[i, keep].max())
        else:  # pragma: no cover - keep 永远非空
            best = -np.inf
        if best >= tau:
            removed.append(i)
            max_sims.append(best)
        else:
            keep.append(i)

    return {
        "indices": np.asarray(keep, dtype=np.int64),
        "removed": np.asarray(removed, dtype=np.int64),
        "max_sim_to_kept": max_sims,
    }
