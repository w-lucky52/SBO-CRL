"""V5.0 实验协议：校准划分、标签映射、配置/运行标识。

与 V4.2 冻结口径一致：
    perm = default_rng(20261210).permutation(N)
    n_cal = floor(0.2 * N)
    calibration = perm[:n_cal], evaluation = perm[n_cal:]

标识（V5.0 起）：
    config_id = sha256(canonical JSON of 完整配置)[:24]
    run_id    = sha256(config_id | task | shots | eval_seed)[:28]
配置字段覆盖：数据集、条件、协议、划分种子、校准比例、筛选方法、分组依据、
补偿方法、归一化方式、保留数量、相关参数与筛选种子；任务/shot/评测种子只出现在 run_id。
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

PROTOCOL_LOCKED = "calibration20_holdout80"
PROTOCOL_LEGACY_FULLPOOL = "fullpool_transductive"

SELECTORS = ("off", "text", "response", "response_residual", "random")
ASSIGNMENTS = ("none", "text", "response")
WEIGHTS = ("none", "count", "amplitude", "nnls", "scale_only")
NORMALIZATIONS = ("none", "vrn")


def calibration_split(n_samples: int, seed: int = 20261210,
                      fraction: float = 0.2) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """V4.2 锁定划分：均匀随机置换，前 floor(frac·N) 为校准集，其余为评测池。"""
    n = int(n_samples)
    if n < 10:
        raise ValueError(f"too few samples for a calibration split: {n}")
    if not (0.0 < float(fraction) < 1.0):
        raise ValueError(f"fraction must be in (0,1), got {fraction}")
    n_cal = int(np.floor(float(fraction) * n))
    if n_cal < 2 or n - n_cal < 2:
        raise ValueError(f"degenerate split: n={n}, n_cal={n_cal}")
    perm = np.random.default_rng(int(seed)).permutation(n)
    # 保持置换顺序（与 V4.2 一致）：顺序会影响 KMeans 初始化与 few-shot 抽样
    cal = perm[:n_cal].astype(np.int64)
    ev = perm[n_cal:].astype(np.int64)
    overlap = np.intersect1d(cal, ev)
    if overlap.size:
        raise ValueError(f"calibration/evaluation overlap: {overlap[:5].tolist()}")
    diag = {
        "protocol": PROTOCOL_LOCKED,
        "n_samples": n,
        "n_calibration": int(cal.size),
        "n_evaluation": int(ev.size),
        "calibration_fraction": float(cal.size) / n,
        "split_seed": int(seed),
        "fraction_requested": float(fraction),
        "disjoint": True,
        "order": "permutation (not sorted, matches V4.2)",
        "calibration_sha256": hashlib.sha256(cal.tobytes()).hexdigest(),
        "evaluation_sha256": hashlib.sha256(ev.tobytes()).hexdigest(),
    }
    return cal, ev, diag


def map_labels(labels: np.ndarray) -> Tuple[np.ndarray, Dict]:
    """把任意标签（可非连续、可为浮点整数、可含负值）映射成 0..C-1。

    只用于下游评测；原始标签与映射关系完整保留。
    """
    raw = np.asarray(labels)
    if raw.ndim != 1:
        raise ValueError(f"labels must be 1-D, got shape {raw.shape}")
    if not np.isfinite(raw.astype(np.float64)).all():
        raise ValueError("labels contain non-finite values")
    uniq = np.unique(raw)
    if uniq.size < 2:
        raise ValueError(f"need at least 2 classes, got {uniq.size}")
    mapping = {float(v): int(i) if not isinstance(v, np.integer) else int(i)
               for i, v in enumerate(uniq)}
    inverse = {int(i): float(v) for i, v in enumerate(uniq)}
    y = np.searchsorted(uniq, raw).astype(np.int64)
    diagnostics = {
        "n_classes": int(uniq.size),
        "original_classes": [float(v) for v in uniq],
        "mapping": {str(float(v)): int(i) for i, v in enumerate(uniq)},
        "inverse": {str(i): float(v) for i, v in enumerate(uniq)},
        "was_contiguous": bool(np.array_equal(uniq, np.arange(uniq.size))),
        "original_min": float(uniq.min()),
        "original_max": float(uniq.max()),
    }
    return y, diagnostics


@dataclass
class RunConfig:
    """一次筛选 + 补偿 + 归一化的完整配置（不含任务/种子）。"""

    dataset: str
    criterion: str
    protocol: str
    split_seed: int
    calibration_fraction: float
    selector: str
    assignment: str
    weight: str
    normalization: str
    k: int
    n_texts: int
    selection_seed: int = 0
    residual_rank: int = 0
    extra: Dict = field(default_factory=dict)

    def validate(self) -> None:
        if self.selector not in SELECTORS:
            raise ValueError(f"unknown selector {self.selector!r}")
        if self.assignment not in ASSIGNMENTS:
            raise ValueError(f"unknown assignment {self.assignment!r}")
        if self.weight not in WEIGHTS:
            raise ValueError(f"unknown weight {self.weight!r}")
        if self.normalization not in NORMALIZATIONS:
            raise ValueError(f"unknown normalization {self.normalization!r}")
        if not (1 <= int(self.k) <= int(self.n_texts)):
            raise ValueError(f"k must be in [1, {self.n_texts}], got {self.k}")
        if self.selector == "off" and int(self.k) != int(self.n_texts):
            raise ValueError("selector 'off' must keep all semantic bases")
        if self.selector == "response_residual":
            if int(self.residual_rank) < 1:
                raise ValueError("response_residual requires residual_rank >= 1")
        elif int(self.residual_rank) != 0:
            raise ValueError("residual_rank only applies to response_residual")
        if self.weight == "none" and self.assignment != "none":
            raise ValueError("assignment is only meaningful with a compensation weight")
        if self.weight in ("count", "amplitude"):
            if self.assignment == "none":
                raise ValueError("compensation requires an assignment criterion")
        elif self.assignment != "none":
            raise ValueError(f"weight {self.weight!r} does not use group assignment")
        if self.weight in ("amplitude", "nnls", "scale_only") and self.normalization != "none":
            raise ValueError(
                "amplitude/nnls compensation supports clustering only (normalization='none')")

    def as_dict(self) -> Dict:
        self.validate()
        data = asdict(self)
        data["ratio"] = round(float(self.k) / float(self.n_texts), 6)
        if self.selector != "response_residual":
            data.pop("residual_rank", None)
        return data

    @property
    def config_id(self) -> str:
        payload = json.dumps(self.as_dict(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def run_id(config_id: str, task: str, shots: Optional[int], eval_seed: Optional[int]) -> str:
    """单次运行标识；与 config_id 组合唯一确定一行结果。"""
    key = "|".join([config_id, str(task), "" if shots is None else str(int(shots)),
                    "" if eval_seed is None else str(int(eval_seed))])
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:28]


def index_sha256(idx: np.ndarray) -> str:
    arr = np.ascontiguousarray(np.asarray(idx, dtype=np.int64))
    return hashlib.sha256(arr.tobytes()).hexdigest()


def weights_sha256(w: np.ndarray) -> str:
    arr = np.ascontiguousarray(np.asarray(w, dtype=np.float64))
    return hashlib.sha256(arr.tobytes()).hexdigest()


def cache_hashes(data_dir: str, criterion: str) -> Dict[str, str]:
    """缓存文件 SHA256（只记录实际存在的三个文件）。"""
    out = {}
    for suffix in ("_image_embedding.npy", "_common_texts.npy", "_labels.txt"):
        name = f"{criterion}{suffix}"
        path = os.path.join(data_dir, name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"missing cache file: {path}")
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        out[name] = h.hexdigest()
    return out


def load_dataset(data_dir: str, criterion: str):
    """通用的缓存加载（clevr4 与 cards 使用相同的文件命名约定）。"""
    import sys

    tools_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from run_selection_eval import load_cache

    return load_cache(data_dir, criterion)
