"""代表性语义基筛选（复用 V3.0.1 的 Facility Location 与 random 选择器）。

选择依据：
    off      保留全部语义基
    text     原始文本余弦相似度（similarity_matrix(T, "raw")）
    response 校准图像响应 Pearson 相关矩阵
    random   固定种子的随机筛选（与 V4.2 完全相同的抽样：select_text_basis random）

保留数量 k 由 `ratio_to_count(ratio, M)` 决定（四舍五入后裁剪到 [1, M]）。
本模块只做“选哪些列”，不涉及分组、权重与标签。
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from text_selection import ratio_to_count, select_text_basis
from text_selection.selectors import _facility_location

SELECTORS: Sequence[str] = ("off", "text", "response", "response_residual", "random")


def validate_selector(name: str) -> None:
    if name not in SELECTORS:
        raise ValueError(f"unknown selector {name!r}; expected one of {SELECTORS}")


def select_indices(selector: str, *, n_texts: int, keep_count: Optional[int] = None,
                   keep_ratio: Optional[float] = None,
                   text_sim: Optional[np.ndarray] = None,
                   response_sim: Optional[np.ndarray] = None,
                   response_residual_sim: Optional[np.ndarray] = None,
                   selection_seed: int = 0,
                   texts: Optional[np.ndarray] = None) -> np.ndarray:
    """返回按原始索引升序排列的保留列索引（int64，唯一）。

    - off: 返回 arange(n_texts)
    - text / response: 需要对应的相似度矩阵（n_texts × n_texts）
    - random: 需要原始文本矩阵（与 V4.2 的 select_text_basis 抽样一致）
    """
    validate_selector(selector)
    n_texts = int(n_texts)
    if n_texts <= 0:
        raise ValueError("n_texts must be positive")

    if keep_count is None and keep_ratio is None:
        raise ValueError("keep_count or keep_ratio is required")
    if keep_count is not None and keep_ratio is not None:
        raise ValueError("keep_count and keep_ratio are mutually exclusive")
    k = int(keep_count) if keep_count is not None else ratio_to_count(float(keep_ratio), n_texts)
    if not (1 <= k <= n_texts):
        raise ValueError(f"keep_count must be in [1, {n_texts}], got {k}")

    if selector == "off":
        return np.arange(n_texts, dtype=np.int64)
    if selector == "random":
        if texts is None:
            raise ValueError("selector 'random' requires texts")
        return np.asarray(select_text_basis(texts, method="random", keep_count=k,
                                           selection_seed=int(selection_seed)).indices,
                          dtype=np.int64)

    if selector == "text":
        sim = text_sim
    elif selector == "response":
        sim = response_sim
    else:  # response_residual
        sim = response_residual_sim
    if sim is None:
        raise ValueError(f"selector {selector!r} requires its similarity matrix")
    sim = np.asarray(sim, dtype=np.float64)
    if sim.shape != (n_texts, n_texts):
        raise ValueError(f"similarity matrix must be ({n_texts},{n_texts}), got {sim.shape}")
    if not np.isfinite(sim).all():
        raise ValueError("similarity matrix contains non-finite values")
    idx, _ = _facility_location(sim, k)
    idx = np.asarray(idx, dtype=np.int64)
    if idx.size != k or np.unique(idx).size != k:
        raise ValueError(f"facility location returned {idx.size} indices, expected {k}")
    return idx


def text_similarity(texts: np.ndarray) -> np.ndarray:
    """原始文本余弦相似度（与 V4.2 的 `similarity_matrix(T,'raw')` 相同）。"""
    from text_selection.similarity import similarity_matrix

    return similarity_matrix(np.asarray(texts), mode="raw")[0]
