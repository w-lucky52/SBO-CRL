"""响应感知语义基优化（IR-SBO V5.0）。

模块划分：
    response.py  图像响应矩阵与 Pearson 相关（V4.2 口径）
    selectors.py 代表性筛选：off / text / response / random
    grouping.py  分组 + 数量补偿（sqrt 组大小）+ 幅度补偿（sqrt 方差比）
    vrn.py       VRN 归一化（虚拟复制 z-score，严格复现 V4.2 fewfeat）
    nnls.py      NNLS 几何优化（V4.3，可选扩展，非默认）
    protocol.py  校准划分、标签映射、配置/运行标识、缓存哈希

主方法（第二轮）：Response-Count + VRN
    selector="response", assignment="response", weight="count", normalization="vrn"
"""

from .grouping import (
    amplitude_weights,
    assign_groups,
    build_groups,
    count_weights,
    group_counts,
)
from .nnls import (
    amplitude_nnls,
    anchor_split,
    calibration_pairs,
    distance_nrmse,
    geometry,
    knn_overlap,
    scale_only_weights,
    scaled_nnls,
    squared_difference_matrix,
)
from .protocol import (
    ASSIGNMENTS,
    NORMALIZATIONS,
    PROTOCOL_LOCKED,
    SELECTORS,
    WEIGHTS,
    RunConfig,
    cache_hashes,
    calibration_split,
    index_sha256,
    load_dataset,
    map_labels,
    run_id,
    weights_sha256,
)
from .response import (
    centered_pearson,
    pearson_from_calibration,
    residual_similarity,
    response_matrix,
    response_variance,
)
from .selectors import select_indices, text_similarity
from .vrn import (
    VRNFailure,
    diagnostics as vrn_diagnostics,
    expand_counts,
    gram,
    replicate,
    vrn_transform,
)

__all__ = [
    "PROTOCOL_LOCKED",
    "SELECTORS",
    "ASSIGNMENTS",
    "WEIGHTS",
    "NORMALIZATIONS",
    "RunConfig",
    "calibration_split",
    "map_labels",
    "run_id",
    "index_sha256",
    "weights_sha256",
    "cache_hashes",
    "load_dataset",
    "response_matrix",
    "centered_pearson",
    "pearson_from_calibration",
    "response_variance",
    "residual_similarity",
    "select_indices",
    "text_similarity",
    "assign_groups",
    "group_counts",
    "count_weights",
    "amplitude_weights",
    "build_groups",
    "vrn_transform",
    "vrn_diagnostics",
    "expand_counts",
    "replicate",
    "gram",
    "VRNFailure",
    "calibration_pairs",
    "squared_difference_matrix",
    "scaled_nnls",
    "amplitude_nnls",
    "scale_only_weights",
    "anchor_split",
    "distance_nrmse",
    "knn_overlap",
    "geometry",
]
