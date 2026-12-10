"""文本基筛选模块。

对外只暴露少量稳定入口，便于 sim_embedding.py / linear_probe.py 未来各加两行接入：

    from text_selection import select_text_basis, resolve_texts
    result = select_text_basis(common_texts, method=args.text_select, ...)
    texts_used = resolve_texts(common_texts, result)     # off 时就是原对象本身
    sim_features = img_features @ torch.from_numpy(texts_used).float().T

本轮不修改原始脚本，实际接线在下一阶段进行。
"""

from .config import (
    CAPACITY_METHODS,
    DEFAULT_QUANTILE,
    DEDUP_METHODS,
    METHODS,
    METHOD_ADAPTIVE_DEDUP,
    METHOD_ARRS,
    METHOD_CENTERED_DEDUP,
    METHOD_COSINE_DEDUP,
    METHOD_EXACT_DEDUP,
    METHOD_FIXED_RCS,
    METHOD_OFF,
    METHOD_RANDOM,
    METHOD_SEMANTIC_REPR,
    QUANTILE_METHODS,
    SIMILARITY_MODES,
    THRESHOLD_METHODS,
    SelectionConfig,
    SelectionResult,
    ratio_to_count,
)
from .selectors import quantile_threshold, resolve_texts, select_text_basis
from .similarity import (
    center,
    cosine_similarity,
    describe,
    greedy_threshold_dedup,
    l2_normalize,
    norm_stats,
    similarity_matrix,
    upper_triangle_values,
)

__all__ = [
    "METHODS",
    "DEDUP_METHODS",
    "THRESHOLD_METHODS",
    "QUANTILE_METHODS",
    "CAPACITY_METHODS",
    "SIMILARITY_MODES",
    "DEFAULT_QUANTILE",
    "METHOD_OFF",
    "METHOD_EXACT_DEDUP",
    "METHOD_RANDOM",
    "METHOD_COSINE_DEDUP",
    "METHOD_CENTERED_DEDUP",
    "METHOD_SEMANTIC_REPR",
    "METHOD_ADAPTIVE_DEDUP",
    "METHOD_FIXED_RCS",
    "METHOD_ARRS",
    "SelectionConfig",
    "SelectionResult",
    "ratio_to_count",
    "select_text_basis",
    "resolve_texts",
    "quantile_threshold",
    "center",
    "cosine_similarity",
    "describe",
    "greedy_threshold_dedup",
    "l2_normalize",
    "norm_stats",
    "similarity_matrix",
    "upper_triangle_values",
]
