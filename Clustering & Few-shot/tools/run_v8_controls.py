"""V8.0 same-budget control arms (member-4 independent verification).

Two randomised families, each in a no-calibration and a whitened variant, all at
exactly the V8.0 synthesized rank k for that criterion:

  random_text  k text bases drawn at random, projected through the frozen VRN
               normalization (the frozen ResponseCandidate selector='random'
               path).  Built with spectral=False so the base transform performs
               no calibration at all; the calibrated variant then fits exactly one
               SpectralCalibration(alpha=.25) on the calibration split.
  random_orth  a random orthonormal k-frame applied to the full image response,
               followed by the frozen normalization protocol (see below).

Both randomised families start from an *uncalibrated* representation, so that
level 'none' performs zero calibrations and level 'white' performs exactly one.
Every row carries n_calibrations (0 or 1) so the count is auditable from the
records themselves, not from reading this script.

random_orth normalization follows the frozen calibration-mean protocol instead
of normalising each pool with its own statistics:

  cluster    z = y / ||y||                     (row unit, same as both frozen arms)
  fewshot    a = q^T 1_M / sqrt(M)             (mean direction in the k-frame)
             mu = mean_{calibration}(y @ a)     (frozen calibration statistic)
             z = (y - mu a) / sqrt((||y||^2 - (y@a)^2) / (M - 1))

which is the same formula the frozen PCA branch uses (method != 'anchor' in
synthesis._normalize).  mu is fitted once on the calibration split and then
applied unchanged to the evaluation pool, so the two pools share one statistic.

Two deterministic reference arms are fitted in the same process, on the same
calibration split, at the same k, through the same normalisation and the same
SpectralCalibration(alpha=.25):

  anchor  the frozen V8.0 synthesis (mean-anchored basis), i.e. the reference
          every difference in the table is measured against;
  pca     SynthesisCandidate.fit(method='pca') -> uncentred principal axes of the
          same image-response matrix, same k (run_v8_synthesis.py asserts the two
          ranks are equal).  Uncentred because choose_basis uses eigh(f.T@f/len(f))
          without subtracting the mean, which is the "strict uncentred PCA"
          comparison; it is PCA of the response matrix, not of raw CLIP features.
          No extra row_unit is applied: transform(calibrated=True) already
          row-normalises the cluster output.

Putting anchor/pca in this run keeps every number in one process, same library
versions, same split and same evaluation seeds, so no delta mixes two
implementations.

Every randomised arm is repeated over several selection seeds so that the
subspace-draw variance can be reported; selection seeds are never pooled with
evaluation seeds as independent samples.

Revision note (2026-12): the first version of this script had three defects that
the reviewer caught and this revision fixes -- (1) the base transform already
applied one spectral calibration, so 'none' was calibrated once and 'white'
twice; (2) random_orth normalised the calibration and evaluation pools with
their own statistics; (3) the cluster reference arms re-applied row_unit on top
of the frozen transform.  The old records are kept under v8_controls_legacy/.

A fourth point came out of review of this revision and is now settled by reading
the frozen code (synthesis.py: _normalize at 62-81, cluster operator fitted at
113-116, transform_projected at 122-133). The frozen cluster path is

    projection -> row L2 -> spectral calibration -> row L2

so the operator is fitted on rows that are already L2-normalised, and the second
normalisation runs only where a calibration was applied. random_orth_prep
therefore returns float32 L2-normalised cluster rows (the same arithmetic as
_normalize) and 'run' re-normalises cluster rows only for level 'white'; level
'none' keeps the pre-normalised rows. The six-arm ablation fits its operators on
the same pre-normalised 'calibrated=False' representation.
"""
import argparse, csv, json, platform, sys, warnings
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from response_selection import calibration_split, cache_hashes, index_sha256, load_dataset, map_labels
from response_selection.candidate import ResponseCandidate, row_unit
from response_selection.spectral import SpectralCalibration
from response_selection.synthesis import SynthesisCandidate

from run_selection_eval import (
    build_representation,
    evaluate_clustering,
    few_shot_split,
    linear_probe,
)

FAMILIES = ("random_text", "random_orth")
LEVELS = ("none", "white")
REFERENCES = ("anchor", "pca")


def orth_frame(d, k, seed):
    g = np.random.default_rng(seed).standard_normal((d, k))
    q, _ = np.linalg.qr(g)
    return q[:, :k]


def random_text_prep(cand):
    """Frozen VRN path with the base-transform calibration switched off."""
    def prep(rows_, task):
        return np.asarray(cand.transform(rows_, task=task, calibrated=False))
    return prep


def random_orth_prep(q, mu, M):
    """Frozen calibration-mean protocol applied to a random k-frame.

    Cluster rows follow the frozen order: project, row L2 normalise (same
    arithmetic as synthesis._normalize, float32 output), then the caller fits
    ``SpectralCalibration`` on these rows and re-normalises after calibration.
    Few-shot rows use the frozen calibration mean and the reconstructed-
    coordinate variance, the same formula as the ``pca`` branch.
    """
    a = q.T @ np.ones(M) / np.sqrt(M)

    def prep(rows_, task):
        y = np.asarray(rows_, dtype=np.float64)
        if task == "cluster":
            d = np.linalg.norm(y, axis=1, keepdims=True)
            if not np.isfinite(d).all() or np.any(d <= 0):
                raise ValueError("invalid row norm")
            z = (y / d).astype(np.float32)
            if not np.isfinite(z).all():
                raise ValueError("nonfinite normalization")
            return z
        if task == "fewshot":
            proj = y @ a
            d = np.sqrt(np.maximum(np.sum(y ** 2, axis=1) - proj ** 2, 0.0) / (M - 1))
            d = d[:, None]
            y = y - mu * a
        else:
            raise ValueError(f"unknown task {task}")
        if not np.isfinite(d).all() or np.any(d <= 0):
            raise ValueError("invalid row norm or variance")
        z = y / d
        if not np.isfinite(z).all():
            raise ValueError("nonfinite normalization")
        return z
    return prep


def run(a):
    dest = Path(a.out) / a.criterion
    dest.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    rows = []
    with threadpool_limits(limits=1):
        hashes = cache_hashes(a.data_dir, a.criterion)
        img, txt, lab, _ = load_dataset(a.data_dir, a.criterion)
        y, _ = map_labels(np.asarray(lab))
        ci, ei, _ = calibration_split(len(y), seed=a.split, fraction=.2)
        M = len(txt)
        K = len(np.unique(y[ei]))
        ye = y[ei]

        rep = build_representation(img, txt)
        k = SynthesisCandidate.fit(img[ci], txt, method="anchor").rank
        print(f"{a.criterion}: M={M} k={k}", flush=True)

        for s in range(a.selection_seeds):
            for family in FAMILIES:
                if family == "random_text":
                    cand = ResponseCandidate.fit(rep[ci].numpy(), selector="random",
                                                 retention=k / M, compensation=True,
                                                 spectral=False, texts=txt, selection_seed=s)
                    if len(cand.indices) != k:
                        raise SystemExit(f"retention mismatch: {len(cand.indices)} != {k}")
                    prep = random_text_prep(cand)
                    cal_raw, ev_raw = rep[ci].numpy(), rep[ei].numpy()
                else:
                    q = orth_frame(M, k, 1000 + s)
                    cal_raw = np.asarray(rep[ci].numpy(), dtype=np.float64) @ q
                    ev_raw = np.asarray(rep[ei].numpy(), dtype=np.float64) @ q
                    a_vec = q.T @ np.ones(M) / np.sqrt(M)
                    mu = float(np.mean(cal_raw @ a_vec))       # calibration statistic only
                    prep = random_orth_prep(q, mu, M)

                for level in LEVELS:
                    for task in ("cluster", "fewshot"):
                        z_cal = prep(cal_raw, task)
                        z_eval = prep(ev_raw, task)
                        if level == "none":
                            H, n_cal = z_eval, 0
                        else:
                            op = SpectralCalibration.fit(z_cal, alpha=.25)
                            H, n_cal = np.asarray(op.transform(z_eval)), 1
                        if task == "cluster":
                            # frozen order: projection -> row L2 (already in prep) ->
                            # calibration -> row L2, the second step only where a
                            # calibration actually ran
                            if level == "white":
                                H = row_unit(H)
                        else:
                            H = np.asarray(H, dtype=np.float32)
                        assert H.shape[1] == k, (family, task, H.shape, k)
                        _emit(rows, a, family, level, s, task, k, M, ye, H, K, n_cal)
            print(a.criterion, f"selection_seed={s}", "done", flush=True)

        # 两个确定性参考臂：同进程、同划分、同 k、同归一化与谱校准，无选择种子
        for family in REFERENCES:
            model = SynthesisCandidate.fit(img[ci], txt, method=family)
            if model.rank != k:
                raise SystemExit(f"{family} rank mismatch: {model.rank} != {k}")
            for task in ("cluster", "fewshot"):
                H = model.transform(img[ei], task=task, calibrated=True)
                _emit(rows, a, family, "calibrated", -1, task, k, M, ye, H, K, 1)
            print(a.criterion, f"reference={family}", "done", flush=True)

        assert hashes == cache_hashes(a.data_dir, a.criterion)
        with (dest / "runs.csv").open("w", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=list(dict.fromkeys(key for r in rows for key in r)))
            w.writeheader()
            w.writerows(rows)
        (dest / "meta.json").write_text(json.dumps(dict(
            cache_hashes=hashes, fit_hash=index_sha256(ci), eval_hash=index_sha256(ei),
            python=sys.version, numpy=np.__version__, torch=torch.__version__,
            sklearn=sklearn.__version__, platform=platform.platform(),
            rank=k, M=M, selection_seeds=a.selection_seeds,
            note="frozen cluster order: projection -> row L2 (in prep) -> spectral "
                 "calibration -> row L2 (only for level white); base transform carries "
                 "no calibration, so level none = 0 calibrations and level white = 1 "
                 "SpectralCalibration(alpha=.25) fitted on the pre-normalised calibration "
                 "rows; random_orth uses the frozen calibration-mean normalisation "
                 "(a = q^T 1/sqrt(M), mu fitted on the calibration split only); "
                 "reference arms apply no extra row_unit",
            revisions=["base transform calibrated=False, spectral=False",
                       "random_orth uses frozen calibration-mean normalisation",
                       "cluster reference arms drop the duplicate row_unit",
                       "random_orth cluster: row L2 before calibration, second row_unit "
                       "only after calibration (frozen order)"],
            n_clusters=K), indent=2))


def _emit(rows, a, family, level, s, task, width, M, ye, H, K, n_cal):
    for es in range(3):
        base = dict(criterion=a.criterion, family=family, level=level,
                    selection_seed=s, task=task, split_seed=a.split, eval_seed=es,
                    k=width, M=M, n_calibrations=n_cal)
        if task == "cluster":
            with warnings.catch_warnings(record=True) as ws:
                warnings.simplefilter("always")
                km = KMeans(n_clusters=K, n_init=10, random_state=es).fit(H)
            rows.append(dict(**base, n_found=len(np.unique(km.labels_)),
                             **evaluate_clustering(ye, km.labels_, K),
                             warning="; ".join(str(w.message) for w in ws)))
        else:
            for h in (1, 5, 10):
                tr, te = few_shot_split(ye, es, h)
                with warnings.catch_warnings(record=True) as ws:
                    warnings.simplefilter("always")
                    acc = 100 * linear_probe(H[tr], ye[tr], H[te], ye[te])
                rows.append(dict(**base, shots=h, acc=acc,
                                 warning="; ".join(str(w.message) for w in ws)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--criterion", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--split", type=int, default=20261210)
    p.add_argument("--selection-seeds", type=int, default=5)
    run(p.parse_args())
