"""文本基筛选（text basis selection）的公共配置与结果结构。

设计约束（详见 research/DESIGN.md）：
- 筛选器只看文本特征，不看图像标签、不看下游指标。
- 只输出“保留哪些原始列”的索引，不改写文本向量本身。
- off 模式返回 None，调用方必须走原始张量、原始计算路径。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np

METHOD_OFF = "off"
METHOD_EXACT_DEDUP = "exact_dedup"
METHOD_RANDOM = "random"
METHOD_COSINE_DEDUP = "cosine_dedup"
METHOD_CENTERED_DEDUP = "centered_dedup"
METHOD_SEMANTIC_REPR = "semantic_repr"
METHOD_ADAPTIVE_DEDUP = "adaptive_dedup"
METHOD_FIXED_RCS = "fixed_rcs"
METHOD_ARRS = "arrs"

METHODS: Tuple[str, ...] = (
    METHOD_OFF,
    METHOD_EXACT_DEDUP,
    METHOD_RANDOM,
    METHOD_COSINE_DEDUP,
    METHOD_CENTERED_DEDUP,
    METHOD_SEMANTIC_REPR,
    METHOD_ADAPTIVE_DEDUP,
    METHOD_FIXED_RCS,
    METHOD_ARRS,
)

# 通过“相似度阈值”决定保留量的去冗余方法
DEDUP_METHODS: Tuple[str, ...] = (METHOD_COSINE_DEDUP, METHOD_CENTERED_DEDUP)
# 需要显式阈值的方法（去冗余 + 固定冗余约束的代表性筛选）
THRESHOLD_METHODS: Tuple[str, ...] = (
    METHOD_COSINE_DEDUP,
    METHOD_CENTERED_DEDUP,
    METHOD_FIXED_RCS,
)
# 由分位数自动确定阈值的方法
QUANTILE_METHODS: Tuple[str, ...] = (METHOD_ADAPTIVE_DEDUP, METHOD_ARRS)
# 通过 keep_count / keep_ratio 指定保留量的方法
CAPACITY_METHODS: Tuple[str, ...] = (
    METHOD_RANDOM,
    METHOD_SEMANTIC_REPR,
    METHOD_FIXED_RCS,
    METHOD_ARRS,
)

SIMILARITY_MODES: Tuple[str, ...] = ("raw", "centered")

# 自适应阈值默认分位数（V2.0 协议）
DEFAULT_QUANTILE = 0.90

# keep_ratio -> keep_count 的换算规则：四舍五入（floor(x + 0.5)），
# 结果裁剪到 [1, n]。这样任何正比例至少保留 1 条文本，也绝不会超过原始数量。
RATIO_ROUNDING = "round_half_up_then_clip_1_n"


def ratio_to_count(ratio: float, n_original: int) -> int:
    """把保留比例换算成保留条数（规则固定、可复现）。"""
    if not math.isfinite(ratio):
        raise ValueError(f"keep_ratio must be finite, got {ratio!r}")
    if not (0.0 < ratio <= 1.0):
        raise ValueError(f"keep_ratio must be in (0, 1], got {ratio!r}")
    count = int(math.floor(ratio * n_original + 0.5))
    return max(1, min(int(n_original), count))


@dataclass
class SelectionConfig:
    """统一筛选参数。字段与任务书 §5 建议的接口一一对应。"""

    method: str = METHOD_OFF
    threshold: Optional[float] = None
    keep_count: Optional[int] = None
    keep_ratio: Optional[float] = None
    selection_seed: int = 0
    similarity_mode: str = "raw"
    quantile: Optional[float] = None

    # ---- 校验 -------------------------------------------------------------
    def validate(self, n_original: int) -> None:
        if self.method not in METHODS:
            raise ValueError(
                f"unknown method {self.method!r}; expected one of {METHODS}"
            )
        if self.similarity_mode not in SIMILARITY_MODES:
            raise ValueError(
                f"unknown similarity_mode {self.similarity_mode!r}; "
                f"expected one of {SIMILARITY_MODES}"
            )
        if int(n_original) <= 0:
            raise ValueError(f"n_original must be positive, got {n_original!r}")

        # selection_seed：必须是非负整数；浮点数不允许静默截断
        seed = self.selection_seed
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValueError(
                f"selection_seed must be a non-negative int, got {type(seed).__name__}: {seed!r}"
            )
        if int(seed) < 0:
            raise ValueError(f"selection_seed must be >= 0, got {seed!r}")

        if self.keep_count is not None and self.keep_ratio is not None:
            raise ValueError("keep_count and keep_ratio are mutually exclusive")

        if self.method in CAPACITY_METHODS:
            if self.keep_count is None and self.keep_ratio is None:
                raise ValueError(
                    f"method {self.method!r} requires keep_count or keep_ratio"
                )
            if self.keep_count is not None:
                k = self.keep_count
                if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
                    raise ValueError(f"keep_count must be an int, got {type(k).__name__}")
                if not (1 <= int(k) <= n_original):
                    raise ValueError(
                        f"keep_count must satisfy 1 <= keep_count <= {n_original}, got {k}"
                    )
            if self.keep_ratio is not None:
                ratio_to_count(self.keep_ratio, n_original)  # 只做合法性校验
        else:
            if self.keep_count is not None or self.keep_ratio is not None:
                raise ValueError(
                    f"method {self.method!r} does not accept keep_count/keep_ratio"
                )

        if self.method in THRESHOLD_METHODS:
            if self.threshold is None:
                raise ValueError(f"method {self.method!r} requires threshold")
            if not isinstance(self.threshold, (int, float, np.floating)) or isinstance(
                self.threshold, bool
            ):
                raise ValueError(f"threshold must be a number, got {self.threshold!r}")
            if not math.isfinite(float(self.threshold)):
                raise ValueError(f"threshold must be finite, got {self.threshold!r}")
            if not (-1.0 <= float(self.threshold) <= 1.0):
                raise ValueError(
                    f"threshold must be within [-1, 1] for cosine similarity, "
                    f"got {self.threshold!r}"
                )
        else:
            if self.threshold is not None:
                raise ValueError(
                    f"method {self.method!r} does not accept threshold"
                )

        if self.method in QUANTILE_METHODS:
            q = DEFAULT_QUANTILE if self.quantile is None else self.quantile
            if not isinstance(q, (int, float, np.floating)) or isinstance(q, bool):
                raise ValueError(f"quantile must be a number, got {q!r}")
            if not math.isfinite(float(q)):
                raise ValueError(f"quantile must be finite, got {q!r}")
            if not (0.0 < float(q) < 1.0):
                raise ValueError(f"quantile must be in (0, 1), got {q!r}")
        else:
            if self.quantile is not None:
                raise ValueError(
                    f"method {self.method!r} does not accept quantile"
                )

    # ---- 派生值 -----------------------------------------------------------
    @property
    def resolved_quantile(self) -> Optional[float]:
        """实际生效的分位数（None 表示该方法不使用分位数）。"""
        if self.method not in QUANTILE_METHODS:
            return None
        return DEFAULT_QUANTILE if self.quantile is None else float(self.quantile)

    @property
    def effective_similarity_mode(self) -> Optional[str]:
        """实际参与相似度计算的口径（而不是调用方传进来的值）。

        cosine_dedup 恒为 raw、centered_dedup 恒为 centered；
        其余计算文本相似度的方法（semantic_repr / adaptive_dedup / fixed_rcs / arrs）
        由 similarity_mode 决定；不计算相似度的方法（off / exact_dedup / random）为 None。
        """
        if self.method == METHOD_COSINE_DEDUP:
            return "raw"
        if self.method == METHOD_CENTERED_DEDUP:
            return "centered"
        if self.method in (
            METHOD_SEMANTIC_REPR,
            METHOD_ADAPTIVE_DEDUP,
            METHOD_FIXED_RCS,
            METHOD_ARRS,
        ):
            return self.similarity_mode
        return None

    def resolve_keep_count(self, n_original: int) -> Optional[int]:
        """返回该配置下的目标保留条数；不涉及保留量的方法返回 None。"""
        if self.method not in CAPACITY_METHODS:
            return None
        if self.keep_count is not None:
            return int(self.keep_count)
        return ratio_to_count(float(self.keep_ratio), n_original)

    def as_params(self, n_original: int) -> Dict[str, Any]:
        """落盘用参数字典（记录实际生效的值，而不是原始输入）。"""
        resolved = self.resolve_keep_count(n_original)
        return {
            "method": self.method,
            "threshold": None if self.threshold is None else float(self.threshold),
            "keep_count": resolved,
            "keep_ratio": (
                None if resolved is None else round(resolved / float(n_original), 6)
            ),
            "keep_ratio_input": None if self.keep_ratio is None else float(self.keep_ratio),
            "ratio_rounding": RATIO_ROUNDING,
            "selection_seed": int(self.selection_seed),
            "similarity_mode": self.similarity_mode,
            "effective_similarity_mode": self.effective_similarity_mode,
            "quantile": self.resolved_quantile,
        }


@dataclass
class SelectionResult:
    """筛选结果。indices=None 是 off 模式的唯一合法表示。"""

    method: str
    indices: Optional[Any]          # np.ndarray 或 None
    n_original: int
    n_selected: int
    params: Dict[str, Any] = field(default_factory=dict)
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_off(self) -> bool:
        return self.indices is None

    @property
    def keep_ratio(self) -> float:
        if self.n_original <= 0:
            return 0.0
        return self.n_selected / float(self.n_original)

    def summary(self) -> Dict[str, Any]:
        """不包含长列表的概要，用于 CSV / 日志。

        注意：实际保留比例是派生量，必须由 n_selected/n_original 决定，
        不能被 params 里的 keep_ratio（目标比例）覆盖 —— 阈值筛选的
        params.keep_ratio 为 None，但实际比例不是 None。
        """
        out: Dict[str, Any] = dict(self.params)   # 先放配置参数
        out.update(                          # 再放派生量与标识，派生量优先
            {
                "method": self.method,
                "n_original": self.n_original,
                "n_selected": self.n_selected,
                "keep_ratio": round(self.keep_ratio, 6),
            }
        )
        diag = self.diagnostics
        for key in (
            "n_duplicate_groups",
            "n_removed",
            "n_zero_norm_rows",
            "final_coverage",
            "similarity_mode",
            "adaptive_threshold",
            "quantile",
            "fallback_count",
            "fallback_ratio",
            "n_pairs_over_threshold",
            "selected_pair_mean_sim",
            "selected_pair_max_sim",
        ):
            if key in diag:
                out[key] = diag[key]
        return out

    def to_dict(self) -> Dict[str, Any]:
        """完整结果（含索引列表与逐轮诊断），用于 JSON 留痕。"""
        data = asdict(self)
        data["indices"] = None if self.indices is None else [int(i) for i in self.indices]
        data["keep_ratio"] = round(self.keep_ratio, 6)
        data["is_off"] = self.is_off
        return data
