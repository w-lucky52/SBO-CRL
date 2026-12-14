"""V8.0 same-budget control arms (member-4 independent verification).

Two randomised families, each in a no-calibration and a whitened variant, all at
exactly the V8.0 synthesized rank k for that criterion:

  random_text  k text bases drawn at random, projected directly (VRN compensation),
               i.e. the frozen ResponseCandidate selector='random' path.
  random_orth  a random orthonormal k-frame applied to the full image response,
               then the native task normalisation.

random_text reuses the frozen pipeline wholesale, so its whitened variant is
directly comparable with synth_white.  random_orth cannot use the VRN text
grouping (there are no text bases behind the axes), so it uses the native task
normalisation followed by the same SpectralCalibration(alpha=.25).  This
difference is recorded in meta.json and must be stated when reporting.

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

Putting anchor/pca in this run keeps every number in one process, same library
versions, same split and same evaluation seeds, so no delta mixes two
implementations.

Every randomised arm is repeated over several selection seeds so that the
subspace-draw variance can be reported; selection seeds are never pooled with
evaluation seeds as independent samples.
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
    normalize_for_clustering,
    normalize_for_fewshot,
)

FAMILIES = ("random_text", "random_orth")
LEVELS = ("none", "white")
REFERENCES = ("anchor", "pca")


def orth_frame(d, k, seed):
    g = np.random.default_rng(seed).standard_normal((d, k))
    q, _ = np.linalg.qr(g)
    return q[:, :k]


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
                                                 spectral=True, texts=txt, selection_seed=s)
                    if len(cand.indices) != k:
                        raise SystemExit(f"retention mismatch: {len(cand.indices)} != {k}")
                    cal_raw, ev_raw = rep[ci].numpy(), rep[ei].numpy()

                    def uncal(rows_, task, calibrated=True, _c=cand):
                        return _c.transform(rows_, task=task, calibrated=calibrated)
                else:
                    q = orth_frame(M, k, 1000 + s)
                    cal_raw = np.asarray(rep[ci].numpy(), dtype=np.float64) @ q
                    ev_raw = np.asarray(rep[ei].numpy(), dtype=np.float64) @ q

                    def uncal(rows_, task, calibrated=True, _task=None):
                        f = normalize_for_clustering if task == "cluster" else normalize_for_fewshot
                        return f(torch.from_numpy(rows_)).numpy().astype(np.float64)

                for level in LEVELS:
                    for task in ("cluster", "fewshot"):
                        z_cal = uncal(cal_raw, task)
                        z_eval = uncal(ev_raw, task)
                        if level == "none":
                            H = z_eval
                        else:
                            op = SpectralCalibration.fit(z_cal, alpha=.25)
                            H = op.transform(z_eval)
                        H = row_unit(H) if task == "cluster" else H.astype(np.float32)
                        assert H.shape[1] == k, (family, task, H.shape, k)
                        _emit(rows, a, family, level, s, task, k, M, ye, H, K)
            print(a.criterion, f"selection_seed={s}", "done", flush=True)

        # 两个确定性参考臂：同进程、同划分、同 k、同归一化与谱校准，无选择种子
        for family in REFERENCES:
            model = SynthesisCandidate.fit(img[ci], txt, method=family)
            if model.rank != k:
                raise SystemExit(f"{family} rank mismatch: {model.rank} != {k}")
            for task in ("cluster", "fewshot"):
                H = model.transform(img[ei], task=task, calibrated=True)
                if task == "cluster":
                    H = row_unit(H)
                _emit(rows, a, family, "calibrated", -1, task, k, M, ye, H, K)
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
            note="random_text uses frozen VRN+spectral path; random_orth uses native task "
                 "normalisation then the same SpectralCalibration(alpha=.25)",
            n_clusters=K), indent=2))


def _emit(rows, a, family, level, s, task, width, M, ye, H, K):
    for es in range(3):
        base = dict(criterion=a.criterion, family=family, level=level,
                    selection_seed=s, task=task, split_seed=a.split, eval_seed=es,
                    k=width, M=M)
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
