"""V8.1 protocol tests use synthetic features, not formal benchmark results."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import run_v81_protocol as v81

from response_selection import index_sha256
from response_selection.synthesis import SynthesisCandidate
from run_selection_eval import build_representation, evaluate_clustering


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        yield
    torch.set_num_threads(previous)


@pytest.fixture
def features():
    rng = np.random.default_rng(42)
    img = rng.normal(size=(48, 10)).astype(np.float32)
    txt = rng.normal(size=(9, 10)).astype(np.float32)
    labels = np.repeat(np.arange(3), 16)
    return img, txt, labels


def test_official_split_exact_and_complete(features):
    _, _, y = features
    for seed in range(20):
        for shots in (1, 5, 10):
            tr, te, note = v81.official_split(y, seed, shots)
            rng = np.random.RandomState(seed)
            expected_tr, expected_te = [], []
            for cls in sorted(set(y)):
                ids = np.flatnonzero(y == cls)
                rng.shuffle(ids)
                expected_tr.extend(ids[:shots])
                expected_te.extend(ids[shots:])
            np.testing.assert_array_equal(tr, expected_tr)
            np.testing.assert_array_equal(te, expected_te)
            assert len(tr) == 3 * shots and len(te) == 48 - 3 * shots
            assert not note


def test_native_baselines_match_official_arithmetic(features):
    img, txt, y = features
    rep = torch.from_numpy(img) @ torch.from_numpy(txt).T
    all_idx = np.arange(len(y))
    cluster = v81.prepare(img, txt, rep, all_idx, "cluster", v81.MAIN)
    few = v81.prepare(img, txt, rep, all_idx, "fewshot", v81.MAIN)
    np.testing.assert_array_equal(cluster["clip", -1].features, img)
    np.testing.assert_array_equal(few["clip", -1].features, img)
    normalized = rep.clone()
    normalized /= torch.norm(normalized, p=2, dim=1, keepdim=True)
    np.testing.assert_array_equal(cluster["crl", -1].features, normalized.numpy())
    normalized = rep - torch.mean(rep)
    normalized /= torch.std(normalized, dim=1, keepdim=True)
    np.testing.assert_array_equal(few["crl", -1].features, normalized.numpy())
    tr, te, note = v81.official_split(y, 5, 5)
    row = v81.make_row(("crl", -1), few["crl", -1], y, "fewshot",
                       "transductive", 5, tr, te, 5, len(txt), note)
    clf = LogisticRegression(max_iter=1000).fit(normalized.numpy()[tr], y[tr])
    assert row["acc"] == 100 * clf.score(normalized.numpy()[te], y[te])
    km = KMeans(n_clusters=3, random_state=5, n_init="auto").fit(
        cluster["crl", -1].features)
    row = v81.make_row(("crl", -1), cluster["crl", -1], y, "cluster",
                       "fullpool", 5, np.array([], dtype=int), all_idx, None, len(txt))
    for key, val in evaluate_clustering(y, km.labels_, 3).items():
        assert row[key] == val


def test_train_only_fits_are_invariant_to_test_features(features):
    img, txt, y = features
    tr, te, _ = v81.official_split(y, 3, 5)
    changed = img.copy()
    changed[te] = np.random.default_rng(3).normal(size=changed[te].shape) * 10
    arm_set = v81.ARMS["all"]
    a = v81.prepare(img, txt, build_representation(img, txt), tr, "fewshot", arm_set)
    b = v81.prepare(changed, txt, build_representation(changed, txt), tr, "fewshot", arm_set)
    for arm in arm_set:
        assert not a[arm].error, (arm, a[arm].error)
        assert not b[arm].error, (arm, b[arm].error)
        assert a[arm].k == b[arm].k
        assert a[arm].fit_n == (0 if arm[0] == "clip" else len(tr))
        assert a[arm].fit_hash == ("" if arm[0] == "clip" else index_sha256(tr))
        np.testing.assert_allclose(a[arm].features[tr], b[arm].features[tr],
                                   rtol=1e-5, atol=1e-6)


def test_all_arms_and_scope_pairing(features):
    img, txt, y = features
    rows = list(v81.iter_rows(img, txt, y, v81.ARMS["all"], seeds=(0, 1), shots_list=(1, 5)))
    n_arms = len(v81.ARMS["all"])
    assert len(rows) == n_arms * 2 * 5
    assert all(r["status"] == "ok" for r in rows), [r for r in rows if r["status"] != "ok"]
    for seed in (0, 1):
        for shot in (1, 5):
            tr, te, _ = v81.official_split(y, seed, shot)
            for mode in ("transductive", "inductive"):
                group = [r for r in rows if r["eval_seed"] == seed
                         and r["shots"] == shot and r["mode"] == mode]
                assert len(group) == n_arms
                assert {r["train_hash"] for r in group} == {index_sha256(tr)}
                assert {r["test_hash"] for r in group} == {index_sha256(te)}
                assert {r["n_test"] for r in group} == {len(te)}
                anchor = next(r for r in group if r["method"] == "sbo_crl")
                assert anchor["fit_hash"] == index_sha256(
                    np.arange(len(y)) if mode == "transductive" else tr)
                for r in group:
                    if r["method"] == "pca" or r["method"].startswith(("synth_", "random_")):
                        assert r["k"] == anchor["k"]
                    if r["method"].endswith(("_white", "_center")) or r["method"] in ("sbo_crl", "pca"):
                        assert r["n_calibrations"] == 1
                    else:
                        assert r["n_calibrations"] == 0
    for row in rows:
        if row["task"] == "cluster":
            assert row["n_test"] == len(y) and row["mode"] == "fullpool"
            assert row["test_hash"] == index_sha256(np.arange(len(y)))
            assert row["n_fit"] in (0, len(y))


def test_failed_fit_recorded_without_replacing_method(features, monkeypatch):
    img, txt, y = features

    def fail(*args, **kwargs):
        raise ValueError("synthetic fit failure")

    monkeypatch.setattr(SynthesisCandidate, "fit", fail)
    rows = list(v81.iter_rows(img, txt, y, v81.MAIN, seeds=(0,), shots_list=(1,)))
    assert len(rows) == 9
    rejected = [r for r in rows if r["method"] == "sbo_crl"]
    assert all(r["status"] == "representation_error" and "synthetic fit failure" in r["error"]
               and "acc" not in r for r in rejected)
    assert all(r["status"] == "ok" for r in rows if r["method"] != "sbo_crl")


def test_infeasible_split_retains_expected_records(features):
    img, txt, y = features
    rows = list(v81.iter_rows(img, txt, y, v81.MAIN, seeds=(0,), shots_list=(17,)))
    assert len(rows) == 9
    assert sum(r["status"] == "split_error" for r in rows) == 6


def test_production_main_cli_counts_and_no_overwrite(features, tmp_path):
    img, txt, y = features
    data = tmp_path / "data"
    data.mkdir()
    np.save(data / "color_image_embedding.npy", img.astype(np.float16))
    np.save(data / "color_common_texts.npy", txt)
    np.savetxt(data / "color_labels.txt", y * 10 + 1)
    args = argparse.Namespace(dataset="clevr4", criterion="color",
                              data_dir=str(data), out=str(tmp_path / "v81"), suite="main")
    v81.run(args)
    dest = Path(args.out) / "clevr4" / "color"
    meta = json.loads((dest / "meta.json").read_text())
    assert meta["complete"] and meta["n_rows"] == meta["expected_rows"] == 420
    assert meta["feature_dtype"] == "float16"
    assert meta["eval_seeds"] == list(range(20))
    assert meta["n_init"] == "auto"
    with (dest / "runs.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 420
    assert all(r["status"] == "ok" for r in rows), [r for r in rows if r["status"] != "ok"]
    with pytest.raises(FileExistsError):
        v81.run(args)


def test_sbo_output_uses_frozen_algorithm(features):
    img, txt, y = features
    tr, _, _ = v81.official_split(y, 6, 5)
    rep = build_representation(img, txt)
    for fit_idx in (np.arange(len(y)), tr):
        model = SynthesisCandidate.fit(img[fit_idx], txt, method="anchor")
        for task in ("cluster", "fewshot"):
            result = v81.prepare(img, txt, rep, fit_idx, task, v81.MAIN + v81.EXTRA)
            np.testing.assert_array_equal(result["sbo_crl", -1].features,
                                          model.transform(img, task=task))
            np.testing.assert_array_equal(result["synth_none", -1].features,
                                          model.transform(img, task=task, calibrated=False))
            assert result["sbo_crl", -1].k == model.rank
