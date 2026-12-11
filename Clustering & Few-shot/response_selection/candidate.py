"""V7 candidate: response selection, count/VRN, fixed partial whitening.
Fit uses only calibration responses; input is original R=I@T.T (float32 projection).
No downstream algorithm or labels are used. Modules can be disabled independently.
"""
from dataclasses import dataclass
import numpy as np
import torch
from .response import centered_pearson
from .selectors import select_indices
from .grouping import build_groups
from .vrn import vrn_transform, VRNFailure
from .spectral import SpectralCalibration, matrix


def row_unit(x):
    t = torch.from_numpy(np.asarray(x, dtype=np.float32))
    norm = torch.norm(t, p=2, dim=1, keepdim=True)
    if not torch.isfinite(norm).all() or torch.any(norm == 0):
        raise ValueError('invalid L2 row norm')
    z = (t / norm).numpy()
    if not np.isfinite(z).all():
        raise ValueError('nonfinite normalized response')
    return z


def readonly(x):
    x = np.array(x, copy=True)
    x.setflags(write=False)
    return x


@dataclass(frozen=True)
class ResponseCandidate:
    n_bases: int
    indices: np.ndarray
    counts: np.ndarray
    weights: np.ndarray
    few_mean: float
    cluster_spectral: SpectralCalibration | None
    few_spectral: SpectralCalibration | None

    @classmethod
    def fit(cls, calibration, *, selector='response', retention=.5,
            compensation=True, spectral=True, texts=None, selection_seed=0):
        cal = matrix(calibration)
        if len(cal) < 2 or cal.shape[1] < 2:
            raise ValueError('need >=2 calibration rows and bases')
        if selector not in ('off','response','random') or not np.isfinite(retention) or not 0 < retention <= 1:
            raise ValueError('invalid selector or retention')
        if not isinstance(compensation, bool) or not isinstance(spectral, bool):
            raise ValueError('switches must be bool')
        if selector == 'random':
            texts = matrix(texts)
            if len(texts) != cal.shape[1]:
                raise ValueError('text count must match response width')
        sim, _ = centered_pearson(cal)
        idx = select_indices(selector, n_texts=cal.shape[1], keep_ratio=retention,
                             response_sim=sim, texts=texts, selection_seed=selection_seed)
        if len(idx) < 2:
            raise ValueError('candidate requires >=2 retained bases for VRN')
        counts, weights, _ = build_groups(sim, idx, 'count' if compensation else 'none')
        f = cal[:, idx]
        mean = float((f * counts).sum() / (len(f) * int(counts.sum())))
        cluster = row_unit(f * weights)
        few = vrn_transform(f, f, counts)
        return cls(cal.shape[1], readonly(idx), readonly(counts), readonly(weights), mean,
                   SpectralCalibration.fit(cluster) if spectral else None,
                   SpectralCalibration.fit(few) if spectral else None)

    def transform(self, responses, *, task, calibrated=True):
        x = matrix(responses)
        if x.shape[1] != self.n_bases:
            raise ValueError('response width differs from fit')
        return self.transform_selected(x[:, self.indices], task=task, calibrated=calibrated)

    def transform_selected(self, responses, *, task, calibrated=True):
        """Accept already-selected columns, in fitted index order (for reduced projection)."""
        x = matrix(responses)
        if x.shape[1] != len(self.indices):
            raise ValueError('selected response width differs from fit')
        if task == 'cluster':
            z = row_unit(x * self.weights)
            return row_unit(self.cluster_spectral.transform(z)) if calibrated and self.cluster_spectral is not None else z
        if task != 'fewshot':
            raise ValueError('unknown task')
        m = int(self.counts.sum())
        row_mean = (x * self.counts).sum(1, keepdims=True) / m
        sd = np.sqrt(((x-row_mean)**2*self.counts).sum(1,keepdims=True)/(m-1))
        if not np.isfinite(sd).all() or np.any(sd <= 0):
            raise VRNFailure('invalid per-row weighted std')
        z = (((x-self.few_mean)/sd)*np.sqrt(self.counts)).astype(np.float32)
        if not np.isfinite(z).all():
            raise VRNFailure('invalid VRN output')
        if calibrated and self.few_spectral is not None:
            z = self.few_spectral.transform(z).astype(np.float32)
            if not np.isfinite(z).all():
                raise ValueError('invalid float32 spectral output')
        return z
