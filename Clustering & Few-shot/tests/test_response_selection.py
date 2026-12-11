"""response_selection（IR-SBO V5.0）的单元测试。

运行：python -m unittest discover -s tests -v
"""

from __future__ import annotations

import itertools
import json
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from response_selection import (  # noqa: E402
    ASSIGNMENTS,
    PROTOCOL_LOCKED,
    RunConfig,
    VRNFailure,
    amplitude_nnls,
    amplitude_weights,
    assign_groups,
    build_groups,
    cache_hashes,
    calibration_pairs,
    calibration_split,
    centered_pearson,
    count_weights,
    expand_counts,
    gram,
    group_counts,
    map_labels,
    pearson_from_calibration,
    replicate,
    response_matrix,
    response_variance,
    run_id,
    scale_only_weights,
    scaled_nnls,
    select_indices,
    squared_difference_matrix,
    text_similarity,
    vrn_diagnostics,
    vrn_transform,
)


def _toy(n_cal=40, m=6, dim=5, seed=0):
    rng = np.random.default_rng(seed)
    img = rng.normal(size=(n_cal + 30, dim)).astype(np.float32)
    txt = rng.normal(size=(m, dim)).astype(np.float32)
    return img, txt


class TestResponse(unittest.TestCase):
    def test_pearson_matches_manual(self):
        img, txt = _toy()
        rep = response_matrix(img, txt)
        sim, diag = centered_pearson(rep)
        x = rep - rep.mean(axis=0, keepdims=True)
        manual = np.corrcoef(x.T)
        np.testing.assert_allclose(sim, manual, atol=1e-10)
        self.assertEqual(diag["n_constant_columns"], 0)

    def test_centered_pearson_is_not_absolute(self):
        # 构造负相关：t1 = -t0 的响应
        img = np.array([[1.0, -1.0], [2.0, -2.0], [3.0, -3.0]], dtype=np.float32)
        txt = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        rep = response_matrix(img, txt)
        sim, _ = centered_pearson(rep)
        self.assertAlmostEqual(sim[0, 1], -1.0, places=10)
        self.assertAlmostEqual(sim[1, 0], -1.0, places=10)

    def test_constant_column_policy(self):
        img, txt = _toy(m=4)
        rep = response_matrix(img, txt)
        rep[:, 2] = 0.5           # 常量响应
        sim, diag = centered_pearson(rep)
        self.assertTrue(np.isfinite(sim).all())
        self.assertEqual(diag["n_constant_columns"], 1)
        self.assertEqual(diag["constant_indices"], [2])
        self.assertEqual(sim[2, 2], 0.0)          # 零向量自相关 0（与 V4.2 一致）
        self.assertEqual(sim[2, 0], 0.0)

    def test_non_finite_rejected(self):
        img, txt = _toy()
        rep = response_matrix(img, txt)
        rep[0, 0] = np.nan
        with self.assertRaises(ValueError):
            centered_pearson(rep)

    def test_calibration_only(self):
        img, txt = _toy()
        cal = np.arange(10)
        sim, diag = pearson_from_calibration(img, txt, cal)
        self.assertEqual(diag["n_images"], 10)
        self.assertEqual(sim.shape, (txt.shape[0],) * 2)

    def test_variance_matches_numpy(self):
        img, txt = _toy()
        rep = response_matrix(img, txt)
        np.testing.assert_allclose(response_variance(rep), rep.var(axis=0), atol=1e-12)


class TestSelection(unittest.TestCase):
    def setUp(self):
        self.img, self.txt = _toy(m=8)
        rep = response_matrix(self.img, self.txt)
        self.rs, _ = centered_pearson(rep)
        self.ts = text_similarity(self.txt)

    def test_off_keeps_all(self):
        idx = select_indices("off", n_texts=8, keep_count=8)
        np.testing.assert_array_equal(idx, np.arange(8))

    def test_ratio_to_count_used(self):
        idx = select_indices("text", n_texts=8, keep_ratio=0.5, text_sim=self.ts)
        self.assertEqual(idx.size, 4)          # floor(0.5*8+0.5)=4

    def test_text_and_response_selectors(self):
        for selector, sim in (("text", self.ts), ("response", self.rs)):
            idx = select_indices(selector, n_texts=8, keep_count=3,
                                 **{f"{selector}_sim": sim})
            self.assertEqual(idx.size, 3)
            self.assertEqual(len(np.unique(idx)), 3)

    def test_random_is_deterministic(self):
        a = select_indices("random", n_texts=8, keep_count=3, selection_seed=7,
                           texts=self.txt)
        b = select_indices("random", n_texts=8, keep_count=3, selection_seed=7,
                           texts=self.txt)
        np.testing.assert_array_equal(a, b)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            select_indices("nope", n_texts=8, keep_count=3)
        with self.assertRaises(ValueError):
            select_indices("text", n_texts=8, keep_count=0, text_sim=self.ts)
        with self.assertRaises(ValueError):
            select_indices("text", n_texts=8, keep_count=3)


class TestGrouping(unittest.TestCase):
    def setUp(self):
        self.img, self.txt = _toy(m=9)
        rep = response_matrix(self.img, self.txt)
        self.rs, _ = centered_pearson(rep)
        self.var = response_variance(rep)
        self.idx = np.array([0, 3, 6], dtype=np.int64)

    def test_counts_and_self_assignment(self):
        a = assign_groups(self.rs, self.idx)
        for j, i in enumerate(self.idx):
            self.assertEqual(a[i], j)          # 代表自归属
        cnt = group_counts(a, len(self.idx), 9)
        self.assertTrue((cnt >= 1).all())
        self.assertEqual(int(cnt.sum()), 9)

    def test_count_weights_are_sqrt_counts(self):
        cnt = np.array([1, 4, 9])
        np.testing.assert_allclose(count_weights(cnt), np.array([1.0, 2.0, 3.0]))

    def test_amplitude_formula(self):
        a = assign_groups(self.rs, self.idx)
        w, diag = amplitude_weights(a, self.var, self.idx)
        sums = np.bincount(a, weights=self.var, minlength=3)
        np.testing.assert_allclose(w, np.sqrt(sums / self.var[self.idx]), atol=1e-12)
        self.assertTrue(np.isfinite(w).all())

    def test_amplitude_zero_variance_raises(self):
        var = self.var.copy()
        var[self.idx[0]] = 0.0
        with self.assertRaises(ValueError):
            amplitude_weights(assign_groups(self.rs, self.idx), var, self.idx)

    def test_amplitude_non_finite_raises(self):
        var = self.var.copy()
        var[0] = np.inf
        with self.assertRaises(ValueError):
            amplitude_weights(assign_groups(self.rs, self.idx), var, self.idx)

    def test_full_basis_weights_are_one(self):
        idx = np.arange(9)
        cnt, w, _ = build_groups(self.rs, idx, "count")
        np.testing.assert_array_equal(cnt, np.ones(9, dtype=int))
        np.testing.assert_allclose(w, np.ones(9))

    def test_deterministic(self):
        a1 = assign_groups(self.rs, self.idx)
        a2 = assign_groups(self.rs, self.idx)
        np.testing.assert_array_equal(a1, a2)


class TestVRN(unittest.TestCase):
    def test_matches_manual_formula(self):
        rng = np.random.default_rng(3)
        cal = rng.normal(size=(7, 4))
        x = rng.normal(size=(5, 4))
        cnt = np.array([1, 2, 3, 1])
        z = vrn_transform(cal, x, cnt)
        m = cnt.sum()
        mu = (cal * cnt).sum() / (cal.shape[0] * m)
        rm = (x * cnt).sum(1, keepdims=True) / m
        sd = np.sqrt(((x - rm) ** 2 * cnt).sum(1, keepdims=True) / (m - 1))
        expect = ((x - mu) / sd * np.sqrt(cnt)).astype(np.float32)
        np.testing.assert_allclose(z, expect, atol=1e-6)

    def test_explicit_replication_gram_equivalence(self):
        # V4.2 自带的小例子
        cal = np.array([[1.0, 4.0], [2.0, 5.0]])
        x = np.array([[4.0, 9.0], [2.0, 8.0]])
        cnt = np.array([2, 3])
        z = vrn_transform(cal, x, cnt)
        z0 = vrn_transform(np.repeat(cal, cnt, axis=1), np.repeat(x, cnt, axis=1),
                           np.ones(5, dtype=np.int64))
        np.testing.assert_allclose(z @ z.T, z0 @ z0.T, atol=1e-5)

    def test_gram_equivalence_random(self):
        rng = np.random.default_rng(11)
        cal = rng.normal(size=(9, 5))
        x = rng.normal(size=(6, 5))
        cnt = np.array([1, 3, 1, 2, 2])
        z = vrn_transform(cal, x, cnt)
        z0 = vrn_transform(replicate(cal, cnt), replicate(x, cnt), np.ones(int(cnt.sum()), dtype=np.int64))
        np.testing.assert_allclose(gram(z), gram(z0), atol=1e-4)

    def test_no_compression_identity_with_project_normalization(self):
        # cnt 全 1 且 cal=x 时，VRN 等价于项目原有 few-shot 归一化
        import torch

        from run_selection_eval import normalize_for_fewshot

        rng = np.random.default_rng(5)
        x = rng.normal(size=(6, 12))
        cnt = np.ones(12, dtype=np.int64)
        z = vrn_transform(x, x, cnt)
        ref = normalize_for_fewshot(torch.from_numpy(x.astype(np.float32))).numpy()
        np.testing.assert_allclose(z, ref, atol=1e-5)

    def test_single_dimension_raises(self):
        cal = np.array([[1.0], [2.0]])
        x = np.array([[3.0], [4.0]])
        with self.assertRaises(VRNFailure):
            vrn_transform(cal, x, np.array([1]))

    def test_zero_std_raises(self):
        cal = np.zeros((3, 2))
        x = np.tile(np.array([[1.0, 1.0]]), (4, 1))   # 每行常数 → σ=0
        with self.assertRaises(VRNFailure):
            vrn_transform(cal, x, np.array([2, 2]))

    def test_non_finite_raises(self):
        cal = np.ones((3, 2))
        x = np.array([[np.nan, 1.0], [2.0, 3.0]])
        with self.assertRaises(VRNFailure):
            vrn_transform(cal, x, np.array([1, 1]))

    def test_bad_counts_raise(self):
        cal = np.ones((3, 2))
        x = np.ones((2, 2))
        for bad in (np.array([0, 1]), np.array([1.5, 1.5]), np.array([1])):
            with self.assertRaises(VRNFailure):
                vrn_transform(cal, x, bad)

    def test_diagnostics_keys(self):
        rng = np.random.default_rng(7)
        cal = rng.normal(size=(5, 3))
        x = rng.normal(size=(4, 3))
        d = vrn_diagnostics(cal, x, np.array([1, 1, 1]))
        self.assertEqual(d["M"], 3)
        self.assertAlmostEqual(d["global_mean"], float(cal.mean()), places=10)
        self.assertEqual(d["mu_source"], "calibration only")


class TestDuplicateEquivalence(unittest.TestCase):
    def test_distance_and_inner_product_with_exact_duplicates(self):
        rng = np.random.default_rng(13)
        base = rng.normal(size=(8, 3))          # 8 个“原始列”，每组 1 个
        mult = np.array([2, 3, 4])              # 每组实际重复次数（组大小）
        # 加权表示：base * sqrt(m)
        weighted = base * np.sqrt(mult)
        # 显式复制：每列重复 m 次
        explicit = replicate(base, mult)
        np.testing.assert_allclose(weighted @ weighted.T, explicit @ explicit.T,
                                   atol=1e-10)
        from scipy.spatial.distance import cdist

        np.testing.assert_allclose(cdist(weighted, weighted),
                                   cdist(explicit, explicit), atol=1e-10)


class TestProtocol(unittest.TestCase):
    def test_split_disjoint_and_sizes(self):
        cal, ev, diag = calibration_split(10531)
        self.assertEqual(cal.size + ev.size, 10531)
        self.assertEqual(np.intersect1d(cal, ev).size, 0)
        self.assertEqual(cal.size, 2106)        # floor(0.2*10531)
        self.assertEqual(diag["protocol"], PROTOCOL_LOCKED)

    def test_split_deterministic(self):
        a, b, _ = calibration_split(1000)
        c, d, _ = calibration_split(1000)
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)

    def test_non_contiguous_labels(self):
        y, diag = map_labels(np.array([3, 7, 9, 3, 7, 9]))
        np.testing.assert_array_equal(y, np.array([0, 1, 2, 0, 1, 2]))
        self.assertEqual(diag["original_classes"], [3.0, 7.0, 9.0])
        self.assertFalse(diag["was_contiguous"])
        self.assertEqual(diag["inverse"]["2"], 9.0)

    def test_labels_do_not_affect_selection_or_weights(self):
        img, txt = _toy(m=10)
        rep = response_matrix(img, txt)
        rs, _ = centered_pearson(rep)
        idx = select_indices("response", n_texts=10, keep_count=4, response_sim=rs)
        cnt, w, _ = build_groups(rs, idx, "count")
        labels_a = np.array([0, 1] * (rep.shape[0] // 2))
        labels_b = np.array([7, 3] * (rep.shape[0] // 2))
        map_labels(labels_a)
        map_labels(labels_b)
        cnt2, w2, _ = build_groups(rs, idx, "count")
        np.testing.assert_array_equal(cnt, cnt2)
        np.testing.assert_allclose(w, w2)

    def test_config_ids_unique_and_complete(self):
        base = dict(dataset="clevr4", criterion="color", protocol=PROTOCOL_LOCKED,
                    split_seed=20261210, calibration_fraction=0.2,
                    selector="response", assignment="response", weight="count",
                    normalization="vrn", k=54, n_texts=108)
        ids = {RunConfig(**base).config_id}
        variants = [
            dict(selector="text"), dict(assignment="text"), dict(weight="amplitude",
                                                                normalization="none"),
            dict(k=55), dict(split_seed=1), dict(criterion="shape"),
            dict(dataset="cards"), dict(protocol="other"), dict(normalization="none"),
        ]
        for v in variants:
            ids.add(RunConfig(**{**base, **v}).config_id)
        self.assertEqual(len(ids), len(variants) + 1)
        cfg = RunConfig(**base)
        self.assertEqual(len(cfg.config_id), 24)
        self.assertEqual(run_id(cfg.config_id, "cluster", None, 0),
                         run_id(cfg.config_id, "cluster", None, 0))
        self.assertNotEqual(run_id(cfg.config_id, "fewshot", 1, 0),
                            run_id(cfg.config_id, "fewshot", 5, 0))
        self.assertNotEqual(run_id(cfg.config_id, "cluster", None, 0),
                            run_id(cfg.config_id, "cluster", None, 1))

    def test_invalid_config_rejected(self):
        base = dict(dataset="clevr4", criterion="color", protocol=PROTOCOL_LOCKED,
                    split_seed=20261210, calibration_fraction=0.2,
                    selector="response", assignment="response", weight="count",
                    normalization="vrn", k=54, n_texts=108)
        for bad in (dict(selector="nope"), dict(assignment="nope"), dict(weight="nope"),
                    dict(normalization="nope"), dict(k=0), dict(k=109),
                    dict(weight="amplitude"),              # amplitude 不能配 vrn
                    dict(assignment="none")):              # count 需要 assignment
            with self.assertRaises(ValueError, msg=str(bad)):
                RunConfig(**{**base, **bad}).validate()


class TestNNLS(unittest.TestCase):
    def test_exact_recovery(self):
        x = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 1.0], [6.0, 0.0]]) ** 2
        u, diag = scaled_nnls(x, x @ np.array([3.0, 2.0]))
        np.testing.assert_allclose(u, np.array([3.0, 2.0]), atol=1e-8)
        self.assertEqual(diag["n_columns"], 2)

    def test_full_basis_identity(self):
        x = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 1.0], [6.0, 0.0]]) ** 2
        u, _ = scaled_nnls(x, x.sum(axis=1))
        np.testing.assert_allclose(u, np.ones(2), atol=1e-8)

    def test_pairs_deterministic_and_distinct(self):
        p, diag = calibration_pairs(100, n_pairs=200)
        q, _ = calibration_pairs(100, n_pairs=200)
        np.testing.assert_array_equal(p, q)
        self.assertTrue((p[:, 0] < p[:, 1]).all())
        self.assertEqual(len({tuple(r) for r in p.tolist()}), 200)
        self.assertEqual(diag["n_pairs"], 200)

    def test_amplitude_nnls_active_and_scale_only(self):
        rng = np.random.default_rng(17)
        cal = rng.normal(size=(60, 6))
        pairs, _ = calibration_pairs(60, n_pairs=500)
        idx = np.array([0, 2, 4])
        w, diag = amplitude_nnls(cal, idx, pairs)
        self.assertEqual(w.size, 3)
        self.assertTrue(np.isfinite(w).all())
        self.assertEqual(diag["active"], int((w > 1e-10).sum()))
        ws, sd = scale_only_weights(cal, idx, pairs)
        np.testing.assert_allclose(ws, np.full(3, ws[0]))
        self.assertGreater(sd["scale2"], 0)


class TestCardsCompat(unittest.TestCase):
    """Cards 两条件（number / suits）的加载与代表性运行冒烟。"""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cards_")
        rng = np.random.default_rng(21)
        n, dim = 60, 8
        for crit, n_text, classes in (("number", 5, [3, 7, 9, 11, 13]),
                                      ("suits", 4, [1, 2, 5, 8])):
            np.save(os.path.join(self.tmp, f"{crit}_image_embedding.npy"),
                    rng.normal(size=(n, dim)).astype(np.float32))
            np.save(os.path.join(self.tmp, f"{crit}_common_texts.npy"),
                    rng.normal(size=(n_text, dim)).astype(np.float32))
            np.savetxt(os.path.join(self.tmp, f"{crit}_labels.txt"),
                       np.repeat(classes, n // len(classes)))

    def tearDown(self):
        import shutil

        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_load_and_run_both_conditions(self):
        from run_selection_eval import load_cache

        for crit, k in (("number", 3), ("suits", 2)):
            img, txt, labels, _ = load_cache(self.tmp, crit)
            y, diag = map_labels(labels)
            self.assertEqual(diag["n_classes"], 5 if crit == "number" else 4)
            self.assertFalse(diag["was_contiguous"])
            cal, ev, _ = calibration_split(len(y), seed=20261210, fraction=0.2)
            rep = response_matrix(img, txt)
            sim, _ = centered_pearson(rep[cal])
            idx = select_indices("response", n_texts=txt.shape[0], keep_count=k,
                                 response_sim=sim)
            cnt, w, _ = build_groups(sim, idx, "count")
            z = vrn_transform(rep[np.ix_(cal, idx)], rep[np.ix_(ev, idx)], cnt)
            self.assertEqual(z.shape, (len(ev), k))
            self.assertTrue(np.isfinite(z).all())
            self.assertEqual(int(cnt.sum()), txt.shape[0])
            self.assertEqual(cache_hashes(self.tmp, crit).__len__(), 3)


class TestOutputGuard(unittest.TestCase):
    def test_guard_blocks_existing_outputs(self):
        from run_v5_0_experiments import check_outputs

        tmp = tempfile.mkdtemp(prefix="guard_")
        try:
            path = os.path.join(tmp, "a_runs.csv")
            check_outputs([path], overwrite=False)      # 文件不存在 → 放行
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("x")
            with self.assertRaises(SystemExit):
                check_outputs([path], overwrite=False)
            check_outputs([path], overwrite=True)       # 显式覆盖 → 放行
        finally:
            import shutil

            shutil.rmtree(tmp, ignore_errors=True)


class TestV501Statistics(unittest.TestCase):
    """V5.0.1：聚类指标与 Few-shot 同名字段不能混合统计。"""

    def _row(self, task, shots, seed, **kw):
        base = {"config_id": "cfg1", "criterion": "color", "selector": "response",
                "assignment": "none", "weight": "none", "selection_seed": 0,
                "task": task, "shots": shots, "eval_seed": seed, "status": "ok",
                "nmi": "", "acc": "", "ari": "", "fm": ""}
        base.update(kw)
        return base

    def _rows(self):
        rows = []
        for s in range(3):
            rows.append(self._row("cluster", "", s, nmi=50.0 + s, acc=80.0 + s,
                                  ari=40.0 + s, fm=45.0 + s))
        for shot in (1, 5, 10):
            for s in range(3):
                rows.append(self._row("fewshot", shot, s, acc=90.0 + shot))
        return rows

    def test_metric_value_task_separation(self):
        from run_v5_0_experiments import _metric_value

        few = self._row("fewshot", 5, 0, acc=91.0)
        clu = self._row("cluster", "", 0, nmi=50.0, acc=80.0)
        self.assertIsNone(_metric_value(few, "nmi"))
        self.assertIsNone(_metric_value(few, "ari"))
        self.assertIsNone(_metric_value(few, "1shot"))
        self.assertAlmostEqual(_metric_value(self._row("fewshot", 5, 0, acc=91.0), "5shot"), 91.0)
        self.assertIsNone(_metric_value(clu, "1shot"))
        self.assertAlmostEqual(_metric_value(clu, "acc"), 80.0)

    def test_summary_cluster_acc_excludes_fewshot(self):
        import csv
        import tempfile

        from run_v5_0_experiments import write_summaries

        tmp = tempfile.mkdtemp(prefix="sum_")
        try:
            write_summaries(self._rows(), tmp)
            with open(os.path.join(tmp, "summary.csv"), encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            acc = [r for r in rows if r["metric"] == "acc"]
            self.assertEqual(len(acc), 1)
            self.assertAlmostEqual(float(acc[0]["mean"]), 81.0)   # 80,81,82
            for metric, expect in (("1shot", 91.0), ("5shot", 95.0), ("10shot", 100.0)):
                got = [r for r in rows if r["metric"] == metric][0]
                self.assertAlmostEqual(float(got["mean"]), expect)
        finally:
            import shutil

            shutil.rmtree(tmp, ignore_errors=True)

    def test_random_pairing_same_seed(self):
        import csv
        import tempfile

        from run_v5_0_experiments import write_summaries

        rows = []
        target = [10.0, 20.0, 30.0]
        rnd = {101: [8.0, 18.0, 28.0], 102: [10.0, 20.0, 30.0]}
        for s, v in enumerate(target):
            rows.append(self._row("cluster", "", s, selector="response",
                                  assignment="response", weight="count", nmi=v))
        for seed, vals in rnd.items():
            for s, v in enumerate(vals):
                rows.append(self._row("cluster", "", s, selector="random",
                                      assignment="response", weight="count",
                                      selection_seed=seed, nmi=v))
        # off 与 unweighted 也补上，避免配对缺参照
        for s in range(3):
            rows.append(self._row("cluster", "", s, selector="off",
                                  assignment="none", weight="none", nmi=5.0))
            rows.append(self._row("cluster", "", s, selector="response",
                                  assignment="none", weight="none", nmi=7.0))
        tmp = tempfile.mkdtemp(prefix="pair_")
        try:
            write_summaries(rows, tmp)
            with open(os.path.join(tmp, "matched_comparison.csv"), encoding="utf-8") as fh:
                m = list(csv.DictReader(fh))
            row = [r for r in m if (r["selector"], r["assignment"], r["weight"],
                                    r["metric"]) == ("response", "response", "count", "nmi")][0]
            self.assertAlmostEqual(float(row["delta_random"]), 1.0)
            self.assertEqual(int(row["wins"]), 3)
            self.assertAlmostEqual(float(row["seed_diff_std"]), 0.0)
        finally:
            import shutil

            shutil.rmtree(tmp, ignore_errors=True)

    def test_run_id_unique(self):
        from run_v5_0_experiments import _add_run_ids

        rows = self._rows()
        stats = _add_run_ids(rows)
        self.assertEqual(stats["duplicates"], 0)
        self.assertEqual(stats["n_unique"], len(rows))
        rows[1]["run_id"] = rows[0]["run_id"]
        stats2 = _add_run_ids(rows)
        self.assertEqual(stats2["duplicates"], 1)

    def test_metric_value_returns_none_for_empty(self):
        from run_v5_0_experiments import _metric_value

        row = self._row("cluster", "", 0)
        self.assertIsNone(_metric_value(row, "acc"))


class TestV501FailureCapture(unittest.TestCase):
    """人工注入异常，验证状态记录与 failures 生成。"""

    def _setup(self):
        import torch

        from response_selection import RunConfig

        Re = np.random.default_rng(0).normal(size=(6, 8)).astype(np.float64)
        Rc = np.random.default_rng(1).normal(size=(6, 8)).astype(np.float64)
        ye = np.array([0, 1, 2, 0, 1, 2])
        cfg = {"selector": "off", "assignment": "none", "weight": "none",
               "k": 8, "M": 8, "selection_seed": 0,
               "indices": np.arange(8), "counts": np.ones(8, dtype=np.int64),
               "weights": np.ones(8), "assignment_map": None, "v4": None,
               "v4_config_id": None}
        return Re, Rc, ye, cfg

    def test_algorithm_error_recorded(self):
        import run_v5_0_experiments as R

        Re, Rc, ye, cfg = self._setup()
        original = R.eval_clustering

        def boom(*a, **kw):
            raise RuntimeError("injected failure")

        R.eval_clustering = boom
        try:
            rows, _ = R.evaluate_config(criterion="color", dataset="clevr4", cfg=cfg,
                                        Re=Re, ye=ye, Rc=Rc, y_all_n=6, n_classes=3,
                                        eval_seeds=[0], shots=[], splits={},
                                        anchors=np.arange(2), references=np.arange(2, 4),
                                        eval_idx=np.arange(6), run_mode="recompute")
        finally:
            R.eval_clustering = original
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "algorithm_error")
        self.assertIn("injected failure", rows[0]["warning"])
        self.assertTrue(rows[0]["run_id"])
        fails = R._failures(rows)
        self.assertEqual(len(fails), 1)
        self.assertEqual(fails[0]["status"], "algorithm_error")

    def test_vrn_failure_recorded(self):
        import run_v5_0_experiments as R

        Re, Rc, ye, cfg = self._setup()
        cfg.update({"selector": "response", "assignment": "response", "weight": "count"})
        # 每行内部常数（σ=0），但行与行不同（几何仍可算）
        Re = np.repeat(np.arange(1, 7, dtype=np.float64)[:, None], 8, axis=1)
        Rc = Re.copy()
        rows, _ = R.evaluate_config(criterion="color", dataset="clevr4", cfg=cfg,
                                    Re=Re, ye=ye, Rc=Rc, y_all_n=6, n_classes=3,
                                    eval_seeds=[0], shots=[1], splits={(0, 1): (np.arange(2), np.arange(2, 6))},
                                    anchors=np.arange(2), references=np.arange(2, 4),
                                    eval_idx=np.arange(6), run_mode="recompute")
        statuses = {r["status"] for r in rows}
        self.assertIn("invalid_norm_config", statuses)
        self.assertTrue(any(r["task"] == "fewshot" for r in rows))
        self.assertTrue(R._failures(rows))

    def test_reuse_requires_history(self):
        import run_v5_0_experiments as R

        with self.assertRaises(SystemExit):
            R.configs_for("response", "response", "count", "color", None, "reuse",
                          M=8, k=4, texts=np.zeros((8, 3)), St=np.eye(8), Sr=np.eye(8),
                          Rc=np.zeros((5, 8)), var=np.ones(8), selection_seed=0)


class TestH1Residual(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(31)
        self.n, self.m = 40, 6
        self.R = rng.normal(size=(self.n, self.m))

    def test_residual_removes_first_direction(self):
        from response_selection import residual_similarity

        x = self.R - self.R.mean(0, keepdims=True)
        u, sv, vt = np.linalg.svd(x, full_matrices=False)
        sim, diag = residual_similarity(self.R, rank=1)
        x_res = x - (x @ vt[0][:, None]) * vt[0][None, :]
        np.testing.assert_allclose(x_res @ vt[0], 0.0, atol=1e-10)
        self.assertEqual(diag["rank"], 1)
        self.assertGreater(diag["removed_variance_ratio"], 0.0)
        self.assertLess(diag["residual_norm_ratio"], 1.0)
        self.assertTrue(np.isfinite(sim).all())
        np.testing.assert_allclose(sim, sim.T, atol=1e-12)
        np.testing.assert_allclose(np.diag(sim), 1.0, atol=1e-9)

    def test_residual_pearson_matches_manual(self):
        from response_selection import residual_similarity

        sim, _ = residual_similarity(self.R, rank=1)
        x = self.R - self.R.mean(0, keepdims=True)
        _, _, vt = np.linalg.svd(x, full_matrices=False)
        v = vt[:1]
        x_res = x - (x @ v.T) @ v
        manual = np.corrcoef(x_res.T)
        np.testing.assert_allclose(sim, manual, atol=1e-10)

    def test_residual_selector_deterministic(self):
        from response_selection import residual_similarity, select_indices

        sim, _ = residual_similarity(self.R, rank=1)
        a = select_indices("response_residual", n_texts=self.m, keep_count=3,
                           response_residual_sim=sim)
        b = select_indices("response_residual", n_texts=self.m, keep_count=3,
                           response_residual_sim=sim)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.size, 3)
        self.assertEqual(len(np.unique(a)), 3)

    def test_residual_selector_requires_matrix(self):
        from response_selection import select_indices

        with self.assertRaises(ValueError):
            select_indices("response_residual", n_texts=self.m, keep_count=3)

    def test_residual_rank_in_config_id(self):
        from response_selection import RunConfig

        base = dict(dataset="clevr4", criterion="color", protocol="p", split_seed=1,
                    calibration_fraction=0.2, selector="response_residual",
                    assignment="none", weight="none", normalization="vrn",
                    k=3, n_texts=6, residual_rank=1)
        id1 = RunConfig(**base).config_id
        id2 = RunConfig(**{**base, "residual_rank": 2}).config_id
        self.assertNotEqual(id1, id2)
        self.assertIn("residual_rank", RunConfig(**base).as_dict())
        plain = RunConfig(**{**base, "selector": "response", "residual_rank": 0})
        self.assertNotIn("residual_rank", plain.as_dict())
        with self.assertRaises(ValueError):
            RunConfig(**{**base, "residual_rank": 0}).validate()
        with self.assertRaises(ValueError):
            RunConfig(**{**base, "selector": "response", "residual_rank": 1}).validate()

    def test_residual_negative_rank_rejected(self):
        from response_selection import residual_similarity

        with self.assertRaises(ValueError):
            residual_similarity(self.R, rank=0)


class TestV5_1Guards(unittest.TestCase):
    def _cfg(self):
        return {"indices": np.arange(4), "counts": np.ones(4, dtype=int),
                "weights": np.ones(4), "k": 4, "M": 8, "weight": "none"}

    def _weighted(self):
        return {"indices": np.arange(4), "counts": np.array([1, 1, 3, 3]),
                "weights": np.sqrt(np.array([1.0, 1.0, 3.0, 3.0])), "k": 4,
                "M": 8, "weight": "count"}

    def test_validate_saved_ok(self):
        from run_v5_0_experiments import _validate_saved_config

        _validate_saved_config(self._cfg(), ("response", "none", "none", 0), 8, 4, "color")

    def test_validate_saved_rejects_bad(self):
        from run_v5_0_experiments import _validate_saved_config

        sig = ("response", "none", "none", 0)
        bad = [
            {**self._cfg(), "k": 5},
            {**self._cfg(), "indices": np.array([0, 1, 1, 2])},
            {**self._cfg(), "indices": np.array([0, 1, 2, 9])},
            {**self._weighted(), "counts": np.array([0, 1, 3, 3])},
            {**self._weighted(), "counts": np.array([1, 1, 1, 6])},
            {**self._weighted(), "weights": np.array([1.0, 1.0, np.nan, np.sqrt(3)])},
            {**self._weighted(), "weights": np.array([1.0, 1.0, 0.0, np.sqrt(3)])},
            {**self._cfg(), "M": 9},
            {**self._cfg(), "counts": np.array([1, 2, 1, 1])},
        ]
        for b in bad:
            with self.assertRaises(SystemExit):
                _validate_saved_config(b, sig, 8, 4, "color")

    def test_selection_diff(self):
        from run_v5_0_experiments import _selection_diff

        def cfg(sel, asm, w, rs, idx):
            return {"selector": sel, "assignment": asm, "weight": w,
                    "selection_seed": rs, "indices": np.asarray(idx)}
        configs = [cfg("response", "none", "none", 0, [0, 1, 2, 3]),
                   cfg("response_residual", "none", "none", 0, [2, 3, 4, 5]),
                   cfg("random", "none", "none", 101, [0, 2, 4, 6])]
        rows = _selection_diff(configs, "color", [101])
        by = {r["pair"]: r for r in rows}
        self.assertIn("residual_vs_raw", by)
        self.assertEqual(by["residual_vs_raw"]["overlap"], 2)
        self.assertAlmostEqual(by["residual_vs_raw"]["jaccard"], 2 / 6)


class TestV511Engineering(unittest.TestCase):
    def test_counts_fractional_nonfinite_and_overflow_rejected(self):
        from run_v5_0_experiments import _validate_saved_config
        base = {"indices": [0, 1], "counts": [2, 2], "weights": [1., 1.],
                "k": 2, "M": 4, "weight": "count"}
        for counts in ([1.9, 2.1], [float("nan"), 3], [float("inf"), 1],
                       [2, 3], [0, 4], [[2, 2]], [True, True], [2**64 - 1, 5]):
            with self.subTest(counts=counts), self.assertRaises(SystemExit):
                _validate_saved_config({**base, "counts": counts}, (), 4, 2, "color")
        _validate_saved_config(base, (), 4, 2, "color")

    def test_nnls_exception_status_uses_type(self):
        from unittest.mock import patch
        import run_v5_0_experiments as R
        for err, expected in [(R.InvalidNormConfig("zero L2 norm row"), "invalid_norm_config"),
                              (RuntimeError("invalid but not a normalization failure"), "algorithm_error")]:
            with patch.object(R, "eval_clustering", side_effect=err):
                rows, msg, status = R._eval_nnls_clustering(np.ones((2, 2), dtype=np.float32),
                                                           np.arange(2), [0])
            self.assertEqual(rows, [])
            self.assertEqual(status, expected)
            self.assertIn(str(err), msg)

    def test_geometry_failure_is_separate_and_roundtrips(self):
        from unittest.mock import patch
        import tempfile
        import run_v5_0_experiments as R
        Re, Rc, ye, cfg = TestV501FailureCapture()._setup()
        cfg.update(selector="response", assignment="response", weight="count")
        with patch.object(R, "nnls_geometry", side_effect=RuntimeError("injected geometry")):
            rows, meta = R.evaluate_config(criterion="color", dataset="clevr4", cfg=cfg,
                Re=Re, ye=ye, Rc=Rc, y_all_n=6, n_classes=3, eval_seeds=[0], shots=[],
                splits={}, anchors=np.arange(2), references=np.arange(2, 4),
                eval_idx=np.arange(6), run_mode="recompute")
        self.assertTrue(all(r["status"] == "ok" for r in rows))
        self.assertIsNone(meta["geometry"])
        self.assertIn("injected geometry", meta["geometry_error"])
        self.assertEqual(R._failures(rows), [])
        geo = {"config_id": meta["config_id"], "criterion": "color",
               "geometry_error": meta["geometry_error"]}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "geometry.csv")
            R._write_csv(path, [geo])
            fails = R._read_geometry_failures(path, "color")
            self.assertEqual(len(fails), 1)
            self.assertEqual(fails[0]["status"], "geometry_error")
            self.assertEqual(R._read_geometry_failures(path, "shape"), [])

    def test_residual_rank_separated_in_all_summaries(self):
        import csv
        import tempfile
        import run_v5_0_experiments as R
        make = TestV501Statistics()._row
        rows = [make("cluster", "", 0, selector="response_residual", assignment="response",
                     weight="count", residual_rank=rank, nmi=nmi)
                for rank, nmi in [(1, 30.), (2, 40.)]]
        rows += [make("cluster", "", 0, selector="response_residual", residual_rank=rank, nmi=nmi)
                 for rank, nmi in [(1, 25.), (2, 32.)]]
        rows += [make("cluster", "", 0, selector="random", assignment="response", weight="count", nmi=20.)]
        with tempfile.TemporaryDirectory() as d:
            R.write_summaries(rows, d)
            for name in ("summary.csv", "matched_comparison.csv", "aggregate.csv"):
                with open(os.path.join(d, name), encoding="utf-8") as fh:
                    selected = [r for r in csv.DictReader(fh) if r["selector"] == "response_residual"
                                and r["weight"] == "count" and r["metric"] == "nmi"]
                self.assertEqual({int(r["residual_rank"]) for r in selected}, {1, 2})
                self.assertEqual(len(selected), 2)
                if name != "summary.csv":
                    self.assertEqual({int(r["residual_rank"]): float(r["delta_unweighted"]) for r in selected},
                                     {1: 5., 2: 8.})


if __name__ == "__main__":
    unittest.main(verbosity=2)
