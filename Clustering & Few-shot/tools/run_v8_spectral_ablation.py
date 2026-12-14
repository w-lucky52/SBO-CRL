"""V8.0 spectral-calibration ablation (member-4 independent verification).

Six arms, one criterion per invocation, no overwrite:

                 no calibration      centering only (a=0)   center + partial whitening (a=.25)
  full width     full_none           full_center            full_white
  synthesized    synth_none          synth_center           synth_white  (frozen V8.0)

Nothing here changes the frozen algorithm: every arm is obtained by calling the
existing SynthesisCandidate / ResponseCandidate / SpectralCalibration code paths,
with the one difference that the spectral operator is rebuilt for a chosen a
using SpectralCalibration.fit(z_calibration, alpha=...).  a=0 yields identity,
so "centering only" = mean subtraction without whitening.

For the cluster task the frozen protocol applies row L2 normalisation after the
spectral step; that order is kept identical across all six arms.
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

ARMS = ("full_none", "full_center", "full_white", "synth_none", "synth_center", "synth_white")
ALPHA = {"none": None, "center": 0.0, "white": 0.25}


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

        # Build every model once.
        rep = build_representation(img, txt)
        match = ResponseCandidate.fit(rep[ci].numpy(), selector="off", compensation=True,
                                      spectral=True, texts=txt)
        synth = SynthesisCandidate.fit(img[ci], txt, method="anchor")
        ranks = {"full": match.n_bases, "synth": synth.rank}

        for arm in ARMS:
            family, level = arm.split("_")
            alpha = ALPHA[level]
            if family == "full":
                get = lambda rows_, task, calibrated: match.transform(rows_, task=task, calibrated=calibrated)
                cal_in = rep[ci].numpy()
                ev_in = rep[ei].numpy()
                k = match.n_bases
            else:
                get = lambda rows_, task, calibrated: synth.transform(rows_, task=task, calibrated=calibrated)
                cal_in = img[ci]
                ev_in = img[ei]
                k = synth.rank

            for task in ("cluster", "fewshot"):
                z_cal = get(cal_in, task, False)
                z_eval = get(ev_in, task, False)
                if alpha is None:
                    H = z_eval
                else:
                    op = SpectralCalibration.fit(z_cal, alpha=alpha)
                    H = op.transform(z_eval)
                    if task == "cluster":
                        H = row_unit(H)
                    else:
                        H = H.astype(np.float32)
                assert H.shape[1] == k, (arm, task, H.shape, k)

                for es in range(3):
                    base = dict(criterion=a.criterion, arm=arm, family=family, level=level,
                                task=task, split_seed=a.split, eval_seed=es, k=k, M=M)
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
            print(a.criterion, arm, "done", flush=True)

        assert len(rows) == 72, len(rows)
        assert hashes == cache_hashes(a.data_dir, a.criterion)
        with (dest / "runs.csv").open("w", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=list(dict.fromkeys(key for r in rows for key in r)))
            w.writeheader()
            w.writerows(rows)
        (dest / "meta.json").write_text(json.dumps(dict(
            cache_hashes=hashes, fit_hash=index_sha256(ci), eval_hash=index_sha256(ei),
            python=sys.version, numpy=np.__version__, torch=torch.__version__,
            sklearn=sklearn.__version__, platform=platform.platform(),
            ranks=ranks, arms=list(ARMS), alpha=ALPHA, n_clusters=K), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--criterion", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--split", type=int, default=20261210)
    run(p.parse_args())
