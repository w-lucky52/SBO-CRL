"""V8.1 full-pool protocol: isolated evaluator of the frozen V8.0 algorithm.

No labels are passed to representation fit. For inductive few-shot, every
fit (including normalization mean, rank, basis and spectral parameters) sees
only the current shot/seed's training features.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from dataclasses import dataclass
import json
from pathlib import Path
import platform
import sys
import warnings

import numpy as np
import scipy
import sklearn
import torch
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from response_selection import cache_hashes, index_sha256, map_labels
from response_selection.candidate import ResponseCandidate, row_unit
from response_selection.spectral import SpectralCalibration
from response_selection.synthesis import SynthesisCandidate
from run_selection_eval import (build_representation, evaluate_clustering,
                                few_shot_split, linear_probe, normalize_for_clustering)
from run_v8_controls import orth_frame, random_orth_prep, random_text_prep

PROTOCOL = "v8.1-fullpool"
SEEDS = tuple(range(20))
SHOTS = (1, 5, 10)
SELECTION_SEEDS = tuple(range(5))
CRITERIA = {"clevr4": ("color", "shape", "texture", "count"),
            "cards": ("number", "suits")}
MAIN = (("clip", -1), ("crl", -1), ("sbo_crl", -1))
EXTRA = tuple((m, -1) for m in (
    "matched_full", "matched_center", "matched_white",
    "synth_none", "synth_center", "pca"))
RANDOM = tuple((f"{family}_{level}", seed)
               for family in ("random_text", "random_orth")
               for level in ("none", "white")
               for seed in SELECTION_SEEDS)
ARMS = {"main": MAIN, "all": MAIN + EXTRA + RANDOM}


def warning_text(caught):
    return "; ".join(f"{w.category.__name__}: {w.message}" for w in caught)


def load_cache_exact(data_dir, criterion):
    """Keep original image cache dtype for the official CLIP few-shot path."""
    root = Path(data_dir)
    img = np.load(root / f"{criterion}_image_embedding.npy", allow_pickle=False)
    txt = np.load(root / f"{criterion}_common_texts.npy", allow_pickle=False)
    labels = np.loadtxt(root / f"{criterion}_labels.txt")
    if (img.ndim != 2 or txt.ndim != 2 or labels.ndim != 1
            or len(img) != len(labels) or img.shape[1] != txt.shape[1]
            or min(img.shape) < 1 or len(txt) < 2):
        raise ValueError("invalid cache shape or mismatched cache triplet")
    if not np.isfinite(img).all() or not np.isfinite(txt).all():
        raise ValueError("nonfinite image/text cache")
    y, label_meta = map_labels(labels)
    return img, txt, y, label_meta


def official_split(y, seed, shots):
    """Original class-order/MT19937 shuffle, with explicit validity checks."""
    _, counts = np.unique(y, return_counts=True)
    if np.any(counts < shots):
        raise ValueError(f"fewer than {shots} samples in at least one class")
    tr, te = few_shot_split(y, seed, shots)
    if not len(te):
        raise ValueError("empty test set")
    if len(tr) != len(counts) * shots or len(tr) + len(te) != len(y):
        raise ValueError("invalid few-shot split cardinality")
    if not np.array_equal(np.sort(np.concatenate([tr, te])), np.arange(len(y))):
        raise ValueError("split does not partition all samples")
    note = "at least one class has no test samples" if np.any(counts == shots) else ""
    return tr, te, note


def crl_features(rep, fit_idx, task):
    if task == "cluster":
        return normalize_for_clustering(rep).numpy()
    # Official full-pool mean when fit_idx=all; training-only scalar otherwise.
    # Row-wise sample SD does not learn any statistics across images.
    # Preserve original float32 subtraction-before-std arithmetic. For the
    # inductive mode both train/test are transformed with the training mean.
    centered = rep - rep[fit_idx].mean()
    sd = torch.std(centered, dim=1, keepdim=True)
    if not torch.isfinite(sd).all() or torch.any(sd <= 0):
        raise ValueError("invalid CRL per-row sample std")
    return (centered / sd).numpy()


def apply_calibration(z_fit, z, task, alpha):
    h = SpectralCalibration.fit(z_fit, alpha=alpha).transform(z)
    return row_unit(h) if task == "cluster" else h.astype(np.float32)


@dataclass
class Prepared:
    features: np.ndarray | None
    k: int | None
    fit_n: int
    fit_hash: str
    warning: str
    error: str
    energy: float | None = None
    n_calibrations: int = 0


def prepare(img, txt, rep, fit_idx, task, arms):
    """Fit from the explicit image indices only; no label argument.

    Return features in original cache order for common downstream indexing.
    Fit and transforms are kept separate. Do not replace failed configurations
    or change the energy threshold/ridge/whitening exponent on failures.
    """
    f = rep[fit_idx].numpy()
    x = rep.numpy()
    fit_img = img[fit_idx]
    M = len(txt)
    fh = index_sha256(fit_idx)
    results = {}
    models = {}
    model_warnings = {}

    def get_model(key, fn):
        if key not in models:
            with warnings.catch_warnings(record=True) as ws:
                warnings.simplefilter("always")
                try:
                    models[key] = fn()
                except Exception as exc:
                    models[key] = exc
            model_warnings[key] = warning_text(ws)
        if model_warnings[key]:
            warnings.warn(model_warnings[key], RuntimeWarning)
        if isinstance(models[key], Exception):
            raise models[key]
        return models[key]

    def anchor():
        return get_model("anchor", lambda: SynthesisCandidate.fit(fit_img, txt, method="anchor"))

    def full():
        return get_model("full", lambda: ResponseCandidate.fit(
            f, selector="off", compensation=True, spectral=True, texts=txt))

    for method, s in arms:
        needs_fit = not (method == "clip" or (method == "crl" and task == "cluster"))
        rank, energy, h, error = None, None, None, ""
        n_cal = 0
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                if method == "clip":
                    rank = img.shape[1]
                    # sim_embedding.py casts to torch float32, linear_probe.py
                    # uses the untouched np.load array for the original probe.
                    h = img.astype(np.float32, copy=False) if task == "cluster" else img
                elif method == "crl":
                    rank = M
                    h = crl_features(rep, fit_idx, task)
                elif method in ("sbo_crl", "synth_none", "synth_center", "pca"):
                    model = anchor()
                    if method == "pca":
                        model = get_model("pca", lambda: SynthesisCandidate.fit(
                            fit_img, txt, method="pca", rank=anchor().rank))
                    rank, energy = model.rank, model.energy
                    calibrated = method in ("sbo_crl", "pca")
                    h = model.transform(img, task=task, calibrated=calibrated)
                    n_cal = int(calibrated)
                    if method == "synth_center":
                        z_fit = model.transform(fit_img, task=task, calibrated=False)
                        h = apply_calibration(z_fit, h, task, 0.0)
                        n_cal = 1
                elif method.startswith("matched_"):
                    rank = M
                    model = full()
                    calibrated = method == "matched_white"
                    h = model.transform(x, task=task, calibrated=calibrated)
                    n_cal = int(calibrated)
                    if method == "matched_center":
                        z_fit = model.transform(f, task=task, calibrated=False)
                        h = apply_calibration(z_fit, h, task, 0.0)
                        n_cal = 1
                elif method.startswith(("random_text_", "random_orth_")):
                    # Dimension is recomputed for this exact fit scope. Random
                    # controls cannot borrow a rank from a full-pool fit.
                    rank = anchor().rank
                    if method.startswith("random_text_"):
                        cand = get_model(("random_text", s), lambda: ResponseCandidate.fit(
                            f, selector="random", retention=rank / M, compensation=True,
                            spectral=False, texts=txt, selection_seed=s))
                        if len(cand.indices) != rank:
                            raise ValueError("random-text dimension differs from anchor")
                        prep = random_text_prep(cand)
                        fit_raw, raw = f, x
                    else:
                        q = get_model(("random_orth", s), lambda: orth_frame(M, rank, 1000 + s))
                        fit_raw = np.asarray(f, dtype=np.float64) @ q
                        raw = np.asarray(x, dtype=np.float64) @ q
                        a_vec = q.T @ np.ones(M) / np.sqrt(M)
                        mu = float(np.mean(fit_raw @ a_vec))
                        prep = random_orth_prep(q, mu, M)
                    h = prep(raw, task)
                    if method.endswith("_white"):
                        h = apply_calibration(prep(fit_raw, task), h, task, .25)
                        n_cal = 1
                    elif task == "fewshot":
                        h = np.asarray(h, dtype=np.float32)
                else:
                    raise ValueError(f"unknown method {method}")
                h = np.asarray(h)
                if h.shape != (len(img), rank) or not np.isfinite(h).all():
                    raise ValueError("invalid output shape or nonfinite features")
            except Exception as exc:
                h, error = None, f"{type(exc).__name__}: {exc}"
        results[method, s] = Prepared(h, rank, len(fit_idx) if needs_fit else 0,
                                    fh if needs_fit else "", warning_text(caught),
                                    error, energy, n_cal)
    return results


def make_row(arm, prep, y, task, mode, seed, tr, te, shots, M, note=""):
    method, selection_seed = arm
    row = dict(protocol=PROTOCOL, method=method, selection_seed=selection_seed,
               task=task, mode=mode, eval_seed=seed, shots=shots,
               k=prep.k, M=M, energy=prep.energy, n_calibrations=prep.n_calibrations,
               n_fit=prep.fit_n, fit_hash=prep.fit_hash,
               n_train=len(tr), train_hash=index_sha256(tr) if len(tr) else "",
               n_test=len(te), test_hash=index_sha256(te) if len(te) else "",
               status="ok", warning="", error=prep.error)
    downstream = ""
    if prep.error:
        row["status"] = "representation_error"
    else:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                H = prep.features
                if task == "cluster":
                    K = len(np.unique(y))
                    km = KMeans(n_clusters=K, n_init="auto", random_state=seed).fit(H)
                    n_found = len(np.unique(km.labels_))
                    row.update(n_found=n_found, **evaluate_clustering(y, km.labels_, K))
                    if n_found != K:
                        warnings.warn(f"only {n_found}/{K} non-empty clusters", RuntimeWarning)
                else:
                    row["acc"] = 100 * linear_probe(H[tr], y[tr], H[te], y[te])
            except Exception as exc:
                row.update(status="downstream_error", error=f"{type(exc).__name__}: {exc}")
        downstream = warning_text(caught)
    row["warning"] = "; ".join(x for x in (note, prep.warning, downstream) if x)
    return row


def iter_rows(img, txt, y, arms, *, seeds=SEEDS, shots_list=SHOTS):
    """Internal seed/shot arguments exist for tests; the production CLI is fixed."""
    rep = build_representation(img, txt)
    all_idx = np.arange(len(y), dtype=np.int64)
    empty = np.empty(0, dtype=np.int64)
    M = len(txt)

    cluster = prepare(img, txt, rep, all_idx, "cluster", arms)
    for seed in seeds:
        for arm in arms:
            yield make_row(arm, cluster[arm], y, "cluster", "fullpool",
                           seed, empty, all_idx, None, M)
    del cluster

    trans = prepare(img, txt, rep, all_idx, "fewshot", arms)
    for seed in seeds:
        for shots in shots_list:
            try:
                tr, te, note = official_split(y, seed, shots)
            except ValueError as exc:
                # An invalid split still occupies its expected result slots.
                for mode in ("transductive", "inductive"):
                    for method, s in arms:
                        yield dict(protocol=PROTOCOL, method=method, selection_seed=s,
                                   task="fewshot", mode=mode, eval_seed=seed,
                                   shots=shots, M=M, status="split_error",
                                   error=str(exc))
                continue
            for arm in arms:
                yield make_row(arm, trans[arm], y, "fewshot", "transductive",
                               seed, tr, te, shots, M, note)
            ind = prepare(img, txt, rep, tr, "fewshot", arms)
            for arm in arms:
                yield make_row(arm, ind[arm], y, "fewshot", "inductive",
                               seed, tr, te, shots, M, note)
            del ind


FIELDS = ("dataset", "criterion", "protocol", "method", "selection_seed", "task",
          "mode", "eval_seed", "shots", "n_fit", "fit_hash", "n_train", "train_hash",
          "n_test", "test_hash", "k", "M", "energy", "n_calibrations", "n_found",
          "nmi", "acc", "ari", "fm", "status", "warning", "error")


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    paths = ("tools/run_v81_protocol.py", "tools/run_selection_eval.py",
             "tools/run_v8_controls.py", "response_selection/synthesis.py",
             "response_selection/candidate.py", "response_selection/spectral.py")
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in paths}


def run(a):
    if a.criterion not in CRITERIA[a.dataset]:
        raise ValueError("criterion does not belong to the requested dataset")
    out = Path(a.out).resolve()
    archive = Path(__file__).resolve().parents[2] / "experiment_results"
    dedicated = archive / "improvement" / "v8_1"
    if out.is_relative_to(archive) and not out.is_relative_to(dedicated):
        raise ValueError("use a fresh external output root or experiment_results/improvement/v8_1")
    dest = out / a.dataset / a.criterion
    dest.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        hashes = cache_hashes(a.data_dir, a.criterion)
        img, txt, y, label_meta = load_cache_exact(a.data_dir, a.criterion)
        arms = ARMS[a.suite]
        meta = dict(protocol=PROTOCOL, dataset=a.dataset, criterion=a.criterion,
                    suite=a.suite, cache_hashes=hashes, source_hashes=source_hashes(),
                    frozen_base="v8.0.0 (730d404889e43774eeecd2a11b9e4d7dae9ba214)",
                    n_samples=len(y),
                    feature_dtype=str(img.dtype), text_dtype=str(txt.dtype),
                    n_clusters=len(np.unique(y)), labels=label_meta,
                    n_init="auto", eval_seeds=list(SEEDS), shots=list(SHOTS),
                    selection_seeds=list(SELECTION_SEEDS), arms=arms,
                    modes=["fullpool", "transductive", "inductive"],
                    threshold=.97, alpha=.25, ridge_ratio=.1,
                    python=sys.version, numpy=np.__version__, sklearn=sklearn.__version__,
                    torch=torch.__version__, scipy=scipy.__version__, platform=platform.platform(),
                    metrics_scale="0-100", max_iter=1000, threads=1,
                    complete=False)
        meta_path = dest / "meta.json"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        counts = {}
        rows = 0
        with (dest / "runs.csv").open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=FIELDS)
            writer.writeheader()
            for row in iter_rows(img, txt, y, arms):
                writer.writerow(dict(dataset=a.dataset, criterion=a.criterion, **row))
                counts[row["status"]] = counts.get(row["status"], 0) + 1
                rows += 1
                if rows % (len(arms) * 20) == 0:
                    fp.flush()
                    print(a.criterion, rows, "records", flush=True)
        expected = len(arms) * len(SEEDS) * (1 + 2 * len(SHOTS))
        if rows != expected or hashes != cache_hashes(a.data_dir, a.criterion):
            raise RuntimeError("record count mismatch or feature cache changed")
        meta.update(complete=True, n_rows=rows, expected_rows=expected, status_counts=counts)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(a.criterion, counts, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=tuple(CRITERIA))
    p.add_argument("--criterion", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", required=True, help="new result root; existing criterion directories are refused")
    p.add_argument("--suite", choices=tuple(ARMS), default="main")
    run(p.parse_args())


if __name__ == "__main__":
    main()
