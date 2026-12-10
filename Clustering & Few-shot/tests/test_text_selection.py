"""text_selection 的功能测试（unittest，不依赖网络/CLIP/数据集）。

运行（在 Clustering & Few-shot 目录下）：
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import copy
import itertools
import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from text_selection import (  # noqa: E402
    center,
    cosine_similarity,
    ratio_to_count,
    resolve_texts,
    select_text_basis,
    similarity_matrix,
    upper_triangle_values,
)


def small_matrix() -> np.ndarray:
    """带精确重复与近重复的小矩阵，四行两列。"""
    return np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],   # 与第 0 行完全相同
            [1.0, 0.0],   # 与第 0 行完全相同
            [0.6, 0.8],   # 与第 0 行余弦 0.6
        ],
        dtype=np.float32,
    )


class TestOffMode(unittest.TestCase):
    def test_off_returns_none_and_identity(self):
        txt = small_matrix()
        res = select_text_basis(txt, method="off")
        self.assertIsNone(res.indices)
        self.assertTrue(res.is_off)
        self.assertEqual(res.n_selected, res.n_original)
        self.assertEqual(res.keep_ratio, 1.0)
        # off 必须原样返回输入对象，不能重建完整索引数组
        self.assertIs(resolve_texts(txt, res), txt)

    def test_off_rejects_selection_params(self):
        txt = small_matrix()
        with self.assertRaises(ValueError):
            select_text_basis(txt, method="off", threshold=0.9)
        with self.assertRaises(ValueError):
            select_text_basis(txt, method="off", keep_count=2)


class TestExactDedup(unittest.TestCase):
    def test_removes_duplicates_keeps_first_in_order(self):
        txt = small_matrix()
        res = select_text_basis(txt, method="exact_dedup")
        np.testing.assert_array_equal(res.indices, np.array([0, 1, 4]))
        self.assertEqual(res.n_selected, 3)
        self.assertEqual(res.diagnostics["n_removed"], 2)
        self.assertEqual(res.diagnostics["removed_indices"], [2, 3])
        self.assertEqual(res.diagnostics["n_duplicate_groups"], 1)
        self.assertEqual(res.diagnostics["duplicate_pairs"], [[2, 0], [3, 0]])

    def test_all_identical_rows_keep_one(self):
        txt = np.ones((6, 3), dtype=np.float32)
        res = select_text_basis(txt, method="exact_dedup")
        np.testing.assert_array_equal(res.indices, np.array([0]))

    def test_no_mutation(self):
        txt = small_matrix()
        before = txt.copy()
        select_text_basis(txt, method="exact_dedup")
        np.testing.assert_array_equal(txt, before)


class TestRandom(unittest.TestCase):
    def test_reproducible(self):
        txt = np.random.default_rng(0).normal(size=(30, 4)).astype(np.float32)
        a = select_text_basis(txt, method="random", keep_count=7, selection_seed=11)
        b = select_text_basis(txt, method="random", keep_count=7, selection_seed=11)
        np.testing.assert_array_equal(a.indices, b.indices)

    def test_different_seed_changes_selection(self):
        txt = np.random.default_rng(0).normal(size=(30, 4)).astype(np.float32)
        a = select_text_basis(txt, method="random", keep_count=7, selection_seed=11)
        b = select_text_basis(txt, method="random", keep_count=7, selection_seed=12)
        self.assertFalse(np.array_equal(a.indices, b.indices))

    def test_no_duplicate_indices_and_sorted(self):
        txt = np.random.default_rng(1).normal(size=(50, 6)).astype(np.float32)
        res = select_text_basis(txt, method="random", keep_count=13, selection_seed=3)
        self.assertEqual(len(res.indices), 13)
        self.assertEqual(len(np.unique(res.indices)), 13)
        self.assertTrue(np.all(np.diff(res.indices) > 0))
        self.assertTrue(np.all(res.indices >= 0) and np.all(res.indices < 50))

    def test_keep_all_is_identity(self):
        txt = np.random.default_rng(2).normal(size=(20, 3)).astype(np.float32)
        res = select_text_basis(txt, method="random", keep_count=20, selection_seed=5)
        np.testing.assert_array_equal(res.indices, np.arange(20))


class TestCosine(unittest.TestCase):
    def test_raw_cosine_matches_manual(self):
        txt = np.array([[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0], [0.3, 0.3, 0.3]], dtype=np.float64)
        got = cosine_similarity(txt)
        manual = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                manual[i, j] = txt[i] @ txt[j] / (np.linalg.norm(txt[i]) * np.linalg.norm(txt[j]))
        np.testing.assert_allclose(got, manual, atol=1e-12)
        np.testing.assert_allclose(np.diag(got), np.ones(3), atol=1e-12)
        np.testing.assert_allclose(got, got.T, atol=1e-12)

    def test_centered_cosine_matches_manual(self):
        txt = np.array([[1.5, 0.5], [1.0, 0.5], [-0.5, -1.5]], dtype=np.float64)
        sim, diag = similarity_matrix(txt, mode="centered")
        centered = txt - txt.mean(axis=0)
        manual = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                manual[i, j] = centered[i] @ centered[j] / (
                    np.linalg.norm(centered[i]) * np.linalg.norm(centered[j])
                )
        np.testing.assert_allclose(sim, manual, atol=1e-12)
        self.assertEqual(diag["sim_input"], "centered")

    def test_offdiagonal_stats_exclude_diagonal_and_duplicates(self):
        txt = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float64)
        sim = cosine_similarity(txt)
        vals = upper_triangle_values(sim)
        self.assertEqual(vals.size, 3)  # C(3,2)
        expected = np.array([sim[0, 1], sim[0, 2], sim[1, 2]])
        np.testing.assert_allclose(np.sort(vals), np.sort(expected))


class TestDedupThreshold(unittest.TestCase):
    def test_boundary_ge_drops_equal_pair(self):
        txt = np.array([[1.0, 0.0], [2.0, 0.0]], dtype=np.float64)  # cos == 1.0
        kept = select_text_basis(txt, method="cosine_dedup", threshold=1.0)
        np.testing.assert_array_equal(kept.indices, np.array([0]))
        # 不是完全相同、但极近的两条：cos < 1，tau=1.0 时保留
        near = np.array([[1.0, 0.0], [1.0, 1e-4]], dtype=np.float64)
        kept_near = select_text_basis(near, method="cosine_dedup", threshold=1.0)
        np.testing.assert_array_equal(kept_near.indices, np.array([0, 1]))

    def test_boundary_zero_threshold_drops_orthogonal(self):
        # 正交向量余弦为 0；tau=0.0 时 ">= " 生效，第二行被舍弃，反向向量保留
        txt = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float64)
        res = select_text_basis(txt, method="cosine_dedup", threshold=0.0)
        np.testing.assert_array_equal(res.indices, np.array([0, 2]))
        res_strict = select_text_basis(txt, method="cosine_dedup", threshold=1e-9)
        np.testing.assert_array_equal(res_strict.indices, np.array([0, 1, 2]))

    def test_order_dependence_recorded(self):
        txt = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.001]], dtype=np.float64)
        res = select_text_basis(txt, method="cosine_dedup", threshold=0.99)
        self.assertEqual(res.diagnostics["greedy_order"], "original_index_order")
        self.assertIn("max_sim_to_kept", res.diagnostics)

    def test_centered_uses_centered_for_decision_but_original_for_output(self):
        # 公共均值占主导：原始余弦很高，中心化后两向量几乎正交
        txt = np.array([[10.0, 1.0], [10.0, -1.0], [10.0, 0.0]], dtype=np.float64)
        raw = select_text_basis(txt, method="cosine_dedup", threshold=0.95)
        centered = select_text_basis(txt, method="centered_dedup", threshold=0.95)
        np.testing.assert_array_equal(raw.indices, np.array([0]))
        np.testing.assert_array_equal(centered.indices, np.array([0, 1, 2]))
        # 输出索引必须指向未经修改的原始向量
        np.testing.assert_array_equal(txt[centered.indices], txt[[0, 1, 2]])
        self.assertEqual(centered.diagnostics["similarity_mode"], "centered")


class TestFacilityLocation(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.txt = rng.normal(size=(25, 5)).astype(np.float32)

    def test_gains_monotone_and_cumulative(self):
        res = select_text_basis(self.txt, method="semantic_repr", keep_count=8)
        gains = np.array(res.diagnostics["round_gains"], dtype=np.float64)
        cumulative = np.array(res.diagnostics["cumulative_coverage"], dtype=np.float64)
        self.assertEqual(gains.size, 8)
        self.assertTrue(np.all(gains >= -1e-9))
        np.testing.assert_allclose(cumulative, np.cumsum(gains), atol=1e-6)
        self.assertTrue(np.all(np.diff(cumulative) >= -1e-9))
        self.assertAlmostEqual(
            float(cumulative[-1]), float(res.diagnostics["final_coverage"]), places=5
        )

    def test_first_gain_equals_total_similarity_of_first_pick(self):
        sim, _ = similarity_matrix(self.txt, mode="raw")
        c = np.maximum(sim, 0.0)
        res = select_text_basis(self.txt, method="semantic_repr", keep_count=1)
        first = res.diagnostics["selection_order"][0]
        self.assertAlmostEqual(res.diagnostics["round_gains"][0], float(c[:, first].sum()), places=5)

    def test_no_repeat_selection(self):
        res = select_text_basis(self.txt, method="semantic_repr", keep_count=10)
        order = res.diagnostics["selection_order"]
        self.assertEqual(len(order), len(set(order)))
        self.assertEqual(len(set(res.indices.tolist())), 10)

    def test_keep_all_returns_all_indices(self):
        n = self.txt.shape[0]
        res = select_text_basis(self.txt, method="semantic_repr", keep_count=n)
        np.testing.assert_array_equal(res.indices, np.arange(n))

    def test_centered_mode_supported(self):
        res = select_text_basis(
            self.txt, method="semantic_repr", keep_count=6, similarity_mode="centered"
        )
        self.assertEqual(res.n_selected, 6)
        self.assertEqual(res.diagnostics["sim_input"], "centered")

    def test_deterministic(self):
        a = select_text_basis(self.txt, method="semantic_repr", keep_count=9)
        b = select_text_basis(self.txt, method="semantic_repr", keep_count=9)
        np.testing.assert_array_equal(a.indices, b.indices)
        self.assertEqual(a.diagnostics["selection_order"], b.diagnostics["selection_order"])


class TestDegenerateNorms(unittest.TestCase):
    def test_zero_norm_rows_no_nan(self):
        txt = np.array(
            [[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 2.0]], dtype=np.float64
        )
        for mode in ("raw", "centered"):
            sim, diag = similarity_matrix(txt, mode=mode)
            self.assertTrue(np.isfinite(sim).all())
        _, raw_diag = similarity_matrix(txt, mode="raw")
        self.assertEqual(raw_diag["n_zero_norm_rows"], 2)  # 第 0、2 行是零向量
        res = select_text_basis(txt, method="cosine_dedup", threshold=0.99)
        self.assertTrue(np.isfinite(np.array(res.diagnostics["max_sim_to_kept"], dtype=float)).all())
        res_c = select_text_basis(txt, method="centered_dedup", threshold=0.99)
        self.assertGreaterEqual(res_c.n_selected, 1)

    def test_centered_identical_rows_degenerate(self):
        # 所有文本向量相同 -> 中心化后全为零向量，不能产生 NaN/Inf
        txt = np.tile(np.array([0.3, -0.7, 1.1]), (5, 1))
        sim, diag = similarity_matrix(txt, mode="centered")
        self.assertTrue(np.isfinite(sim).all())
        np.testing.assert_allclose(sim, np.zeros((5, 5)))
        self.assertEqual(diag["n_zero_norm_rows"], 5)
        res = select_text_basis(txt, method="centered_dedup", threshold=0.9)
        np.testing.assert_array_equal(res.indices, np.arange(5))
        res_repr = select_text_basis(txt, method="semantic_repr", keep_count=2,
                                     similarity_mode="centered")
        self.assertEqual(res_repr.n_selected, 2)


class TestInvalidArguments(unittest.TestCase):
    def setUp(self):
        self.txt = small_matrix()

    def test_unknown_method(self):
        with self.assertRaises(ValueError):
            select_text_basis(self.txt, method="nope")

    def test_both_keep_count_and_ratio(self):
        with self.assertRaises(ValueError):
            select_text_basis(self.txt, method="random", keep_count=2, keep_ratio=0.5)

    def test_keep_count_out_of_range(self):
        for k in (0, -1, 99):
            with self.assertRaises(ValueError):
                select_text_basis(self.txt, method="random", keep_count=k)

    def test_keep_count_type(self):
        with self.assertRaises(ValueError):
            select_text_basis(self.txt, method="random", keep_count=2.5)
        with self.assertRaises(ValueError):
            select_text_basis(self.txt, method="random", keep_count=True)

    def test_keep_ratio_out_of_range(self):
        for r in (0.0, -0.1, 1.5, float("nan")):
            with self.assertRaises(ValueError):
                select_text_basis(self.txt, method="random", keep_ratio=r)

    def test_dedup_requires_threshold(self):
        with self.assertRaises(ValueError):
            select_text_basis(self.txt, method="cosine_dedup")
        with self.assertRaises(ValueError):
            select_text_basis(self.txt, method="centered_dedup")

    def test_threshold_must_be_finite(self):
        with self.assertRaises(ValueError):
            select_text_basis(self.txt, method="cosine_dedup", threshold=float("inf"))

    def test_non_2d_input(self):
        with self.assertRaises(ValueError):
            select_text_basis(np.array([1.0, 2.0, 3.0]), method="off")

    def test_non_finite_input(self):
        bad = self.txt.copy()
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            select_text_basis(bad, method="exact_dedup")

    def test_empty_input(self):
        with self.assertRaises(ValueError):
            select_text_basis(np.zeros((0, 3)), method="off")

    def test_capacity_method_requires_keep(self):
        with self.assertRaises(ValueError):
            select_text_basis(self.txt, method="semantic_repr")


class TestNoMutation(unittest.TestCase):
    def test_all_methods_leave_input_untouched(self):
        rng = np.random.default_rng(3)
        txt = rng.normal(size=(12, 4)).astype(np.float32)
        txt[1] = txt[0]  # 制造重复
        calls = [
            dict(method="exact_dedup"),
            dict(method="random", keep_count=5, selection_seed=1),
            dict(method="cosine_dedup", threshold=0.9),
            dict(method="centered_dedup", threshold=0.9),
            dict(method="semantic_repr", keep_count=5),
            dict(method="semantic_repr", keep_count=5, similarity_mode="centered"),
        ]
        for kwargs in calls:
            before = txt.copy()
            select_text_basis(txt, **kwargs)
            np.testing.assert_array_equal(txt, before, err_msg=str(kwargs))


class TestRatioRule(unittest.TestCase):
    def test_round_half_up_then_clip(self):
        self.assertEqual(ratio_to_count(0.5, 10), 5)
        self.assertEqual(ratio_to_count(0.05, 10), 1)   # 0.5 -> 1
        self.assertEqual(ratio_to_count(0.04, 10), 1)   # 0.4 -> 0 -> 裁剪到 1
        self.assertEqual(ratio_to_count(1.0, 7), 7)
        self.assertEqual(ratio_to_count(0.21, 318), 67)  # 66.78 -> 67


class TestHungarianAccEquivalence(unittest.TestCase):
    """验证用 scipy LAP 计算的聚类 ACC 与暴力枚举置换的最大匹配一致。"""

    @staticmethod
    def _bruteforce_acc(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
        cm = np.zeros((k, k), dtype=np.int64)
        for t, p in zip(y_true, y_pred):
            cm[int(t), int(p)] += 1
        best = 0
        for perm in itertools.permutations(range(k)):
            best = max(best, sum(cm[i, perm[i]] for i in range(k)))
        return best / float(cm.sum())

    def test_matches_bruteforce(self):
        sys.path.insert(0, str(ROOT / "tools"))
        from run_selection_eval import evaluate_clustering  # noqa: E402

        rng = np.random.default_rng(11)
        for _ in range(20):
            k = 3
            y_true = rng.integers(0, k, size=24)
            y_pred = rng.integers(0, k, size=24)
            got = evaluate_clustering(y_true, y_pred, k)["acc"] / 100.0
            want = self._bruteforce_acc(y_true, y_pred, k)
            self.assertAlmostEqual(got, want, places=12)


    def test_noncontiguous_true_labels(self):
        from run_selection_eval import evaluate_clustering

        y_true = np.array([3, 3, 7, 7, 13, 13])
        y_pred = np.array([1, 1, 2, 2, 0, 0])
        self.assertAlmostEqual(evaluate_clustering(y_true, y_pred, 3)["acc"], 100.0)

    def test_cards_cli(self):
        from run_selection_eval import parse_args

        args = parse_args(["--criteria", "number", "suits", "--data-dir", "data/cards"])
        self.assertEqual(args.criteria, ["number", "suits"])
        self.assertEqual(args.data_dir, "data/cards")
        self.assertEqual(parse_args([]).criteria, ["color"])


class TestConfigFixes(unittest.TestCase):
    """V1.1 参数与输出修正。"""

    def setUp(self):
        self.txt = np.random.default_rng(5).normal(size=(20, 4)).astype(np.float32)

    def test_threshold_range_limited_to_cosine_domain(self):
        for bad in (-1.01, 1.01, 2.0, -5.0):
            with self.assertRaises(ValueError):
                select_text_basis(self.txt, method="cosine_dedup", threshold=bad)
        # 边界值合法：[-1, 1]
        for good in (-1.0, 0.0, 1.0):
            select_text_basis(self.txt, method="centered_dedup", threshold=good)

    def test_selection_seed_must_be_non_negative_int(self):
        for bad in (1.0, 2.5, -1, True, "3"):
            with self.assertRaises(ValueError):
                select_text_basis(self.txt, method="random", keep_count=5, selection_seed=bad)
        # numpy 整数被接受
        res = select_text_basis(self.txt, method="random", keep_count=5,
                                selection_seed=np.int64(3))
        self.assertEqual(res.diagnostics["selection_seed"], 3)

    def test_summary_keep_ratio_not_overridden_by_params(self):
        # 阈值方法没有目标 keep_ratio，实际比例必须由 n_selected 决定，不能变成 None
        res = select_text_basis(self.txt, method="cosine_dedup", threshold=0.99)
        summary = res.summary()
        self.assertIsNone(summary["keep_count"])
        self.assertIsNotNone(summary["keep_ratio"])
        self.assertAlmostEqual(summary["keep_ratio"], res.n_selected / res.n_original, places=6)
        self.assertEqual(summary["n_selected"], res.n_selected)

        # 容量方法的目标比例与实际比例一致
        res2 = select_text_basis(self.txt, method="random", keep_count=5, selection_seed=0)
        summary2 = res2.summary()
        self.assertEqual(summary2["keep_count"], 5)
        self.assertAlmostEqual(summary2["keep_ratio"], 5 / 20, places=6)

    def test_effective_similarity_mode_recorded(self):
        cases = [
            (dict(method="off"), None),
            (dict(method="exact_dedup"), None),
            (dict(method="cosine_dedup", threshold=0.9), "raw"),
            (dict(method="centered_dedup", threshold=0.9), "centered"),
            (dict(method="semantic_repr", keep_count=5, similarity_mode="centered"), "centered"),
            (dict(method="semantic_repr", keep_count=5, similarity_mode="raw"), "raw"),
        ]
        for kwargs, expected in cases:
            res = select_text_basis(self.txt, **kwargs)
            self.assertEqual(res.params["effective_similarity_mode"], expected, msg=str(kwargs))
            self.assertEqual(res.diagnostics["effective_similarity_mode"], expected, msg=str(kwargs))

    def test_off_records_effective_mode_none(self):
        res = select_text_basis(self.txt, method="off")
        self.assertIsNone(res.diagnostics["effective_similarity_mode"])


class TestTorchAlignment(unittest.TestCase):
    """V1.1 评测入口与原版 PyTorch 运算对齐。"""

    def setUp(self):
        from run_selection_eval import (  # noqa: E402
            build_representation,
            normalize_for_clustering,
            normalize_for_fewshot,
            InvalidNormConfig,
        )

        self.build_representation = staticmethod(build_representation)
        self.normalize_for_clustering = staticmethod(normalize_for_clustering)
        self.normalize_for_fewshot = staticmethod(normalize_for_fewshot)
        self.InvalidNormConfig = InvalidNormConfig

    def test_representation_matches_torch_matmul_exactly(self):
        import torch

        rng = np.random.default_rng(0)
        img = rng.normal(size=(11, 8)).astype(np.float32)
        txt = rng.normal(size=(5, 8)).astype(np.float32)
        got = self.build_representation(img, txt)
        want = torch.from_numpy(img) @ torch.from_numpy(txt).t()
        self.assertTrue(torch.equal(got, want))
        self.assertEqual(got.dtype, torch.float32)

    def test_clustering_normalization_is_row_l2(self):
        import torch

        rep = torch.tensor([[3.0, 4.0], [0.0, 2.0]], dtype=torch.float32)
        out = self.normalize_for_clustering(rep)
        torch.testing.assert_close(out[0], torch.tensor([0.6, 0.8]))
        torch.testing.assert_close(out[1], torch.tensor([0.0, 1.0]))

    def test_clustering_rejects_zero_norm_row(self):
        import torch

        with self.assertRaises(self.InvalidNormConfig):
            self.normalize_for_clustering(torch.zeros(3, 4))

    def test_fewshot_normalization_uses_unbiased_std(self):
        import torch

        torch.manual_seed(0)
        rep = torch.randn(6, 9, dtype=torch.float32)
        out = self.normalize_for_fewshot(rep)
        centered = rep - torch.mean(rep)
        manual = centered / torch.std(centered, dim=1, keepdim=True)
        self.assertTrue(torch.equal(out, manual))
        # 输出行标准差应为 1（unbiased=True 的刻度，而不是 ddof=0）
        torch.testing.assert_close(out.std(dim=1, unbiased=True), torch.ones(6))
        self.assertFalse(torch.allclose(out.std(dim=1, unbiased=False), torch.ones(6)))

    def test_fewshot_global_scalar_mean(self):
        import torch

        rep = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        out = self.normalize_for_fewshot(rep)
        # 减的是全局标量 3.5，而不是按行/按列
        centered = rep - torch.mean(rep)
        torch.testing.assert_close(out * torch.std(centered, dim=1, keepdim=True), centered)

    def test_single_column_is_invalid_norm(self):
        import torch

        with self.assertRaises(self.InvalidNormConfig):
            self.normalize_for_fewshot(torch.randn(10, 1, dtype=torch.float32))

    def test_constant_row_is_invalid_norm(self):
        import torch

        rep = torch.randn(4, 3, dtype=torch.float32)
        rep[2] = rep[2, 0]
        with self.assertRaises(self.InvalidNormConfig):
            self.normalize_for_fewshot(rep)


class TestExperimentId(unittest.TestCase):
    def test_ids_are_distinct_for_different_configs(self):
        from run_selection_eval import make_experiment_id  # noqa: E402

        base = make_experiment_id("color", "random", None, None, 0, 84)
        self.assertNotEqual(base, make_experiment_id("color", "random", None, None, 1, 84))
        self.assertNotEqual(base, make_experiment_id("shape", "random", None, None, 0, 84))
        self.assertNotEqual(base, make_experiment_id("color", "random", None, None, 0, 83))
        self.assertEqual(len(base), 12)


class TestQuantileThreshold(unittest.TestCase):
    """V2.0 新增：自适应阈值。"""

    def test_quantile_uses_upper_triangle_only(self):
        from text_selection import quantile_threshold

        sim = np.array([[1.0, 0.2, 0.4],
                        [0.2, 1.0, 0.6],
                        [0.4, 0.6, 1.0]])
        tau, stats = quantile_threshold(sim, 0.5)
        # 上三角是 [0.2, 0.4, 0.6]，中位数 0.4；若含对角线就不是这个值
        self.assertAlmostEqual(tau, 0.4, places=12)
        self.assertEqual(stats["n_pairs"], 3)
        self.assertAlmostEqual(stats["max"], 0.6, places=12)

    def test_quantile_matches_manual_interpolation(self):
        rng = np.random.default_rng(9)
        txt = rng.normal(size=(9, 4)).astype(np.float64)
        from text_selection import quantile_threshold, similarity_matrix

        sim, _ = similarity_matrix(txt, mode="raw")
        pairs = np.array([sim[i, j] for i in range(9) for j in range(i + 1, 9)])
        for q in (0.80, 0.90, 0.98):
            tau, _ = quantile_threshold(sim, q)
            self.assertAlmostEqual(tau, float(np.quantile(pairs, q, method="linear")), places=12)

    def test_invalid_quantile_raises(self):
        txt = np.random.default_rng(0).normal(size=(6, 3)).astype(np.float32)
        for bad in (0.0, 1.0, -0.1, 1.5, float("nan"), True, "0.9"):
            with self.assertRaises(ValueError):
                select_text_basis(txt, method="adaptive_dedup", quantile=bad)

    def test_single_vector_supported(self):
        vec = np.array([[1.0, 0.0]], dtype=np.float32)
        res = select_text_basis(vec, method="adaptive_dedup", quantile=0.9)
        np.testing.assert_array_equal(res.indices, np.array([0]))
        self.assertIsNone(res.diagnostics["adaptive_threshold"])
        self.assertEqual(res.diagnostics["similarity_distribution"]["n_pairs"], 0)

        res2 = select_text_basis(vec, method="arrs", keep_count=1, quantile=0.9)
        np.testing.assert_array_equal(res2.indices, np.array([0]))

        res3 = select_text_basis(vec, method="fixed_rcs", keep_count=1, threshold=0.5)
        np.testing.assert_array_equal(res3.indices, np.array([0]))

    def test_adaptive_equals_plain_dedup_with_same_threshold(self):
        rng = np.random.default_rng(3)
        txt = rng.normal(size=(15, 5)).astype(np.float32)
        for mode, method in (("raw", "cosine_dedup"), ("centered", "centered_dedup")):
            res = select_text_basis(txt, method="adaptive_dedup", quantile=0.85,
                                    similarity_mode=mode)
            tau = res.diagnostics["adaptive_threshold"]
            self.assertIsNotNone(tau)
            plain = select_text_basis(txt, method=method, threshold=tau)
            np.testing.assert_array_equal(res.indices, plain.indices)


class TestFixedRCS(unittest.TestCase):
    """V2.0 新增：冗余约束代表性筛选（fixed_rcs / arrs 共用核心）。"""

    def setUp(self):
        from text_selection.selectors import _representative_rcs

        self.rcs = staticmethod(_representative_rcs)

    @staticmethod
    def _sim(rows):
        return np.asarray(rows, dtype=np.float64)

    def test_prefers_max_gain_when_allowed(self):
        # 手写相似度矩阵：索引 1 的覆盖增益最大，且与已选集无冗余冲突
        sim = self._sim([
            [1.0, 0.9, 0.0],
            [0.9, 1.0, 0.44],
            [0.0, 0.44, 1.0],
        ])
        idx, diag = self.rcs(sim, 2, tau=0.95)
        self.assertEqual(diag["selection_order"][0], 1)   # F({1}) = 2.34 最大
        self.assertEqual(diag["selection_order"][1], 2)   # 之后增益 0.56 > 0.1
        np.testing.assert_array_equal(idx, np.array([1, 2]))

    def test_fallback_triggers_when_all_candidates_violate(self):
        sim = self._sim([
            [1.0, 0.9, 0.9, 0.0],
            [0.9, 1.0, 0.5, 0.0],
            [0.9, 0.5, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
        idx, diag = self.rcs(sim, 4, tau=0.5)
        # 第 1 轮选 0，第 2 轮选 3（唯一满足 r<0.5 的），之后 1/2 全部违反 -> fallback
        self.assertEqual(diag["selection_order"][:2], [0, 3])
        self.assertEqual(diag["fallback_count"], 2)
        self.assertEqual(sum(diag["fallback_flags"]), 2)
        self.assertAlmostEqual(diag["fallback_ratio"], 0.5, places=12)
        self.assertEqual(len(idx), 4)

    def test_fallback_prefers_smallest_redundancy(self):
        # 两个候选都违反约束：索引 1 的冗余 0.99 高于索引 2 的 0.95，应选 2
        sim = self._sim([
            [1.0, 0.99, 0.95],
            [0.99, 1.0, 0.5],
            [0.95, 0.5, 1.0],
        ])
        idx, diag = self.rcs(sim, 3, tau=0.4)
        self.assertEqual(diag["selection_order"][0], 0)
        self.assertTrue(diag["fallback_flags"][1])
        self.assertEqual(diag["selection_order"][1], 2)
        self.assertAlmostEqual(diag["round_max_redundancy"][1], 0.95, places=12)

    def test_fallback_tie_break_by_gain_then_index(self):
        # 已选 0 之后，1/2/3 的冗余都等于 0.9（全部违反 tau=0.5）；
        # 增益：1 -> 0.15、2 -> 0.10、3 -> 0.15，所以应先淘汰 2，1 与 3 并列取小索引。
        sim = self._sim([
            [1.0, 0.9, 0.9, 0.9],
            [0.9, 1.0, 0.5, 0.95],
            [0.9, 0.5, 1.0, 0.1],
            [0.9, 0.95, 0.1, 1.0],
        ])
        idx, diag = self.rcs(sim, 4, tau=0.5)
        self.assertEqual(diag["selection_order"], [0, 1, 2, 3])
        self.assertTrue(diag["fallback_flags"][1])
        self.assertEqual(diag["selection_order"][1], 1)   # 增益并列取小索引
        self.assertEqual(diag["selection_order"][2], 2)   # 冗余最小（0.9 < 0.95）
        self.assertEqual(diag["fallback_count"], 3)

        # 完全对称时按原始索引最小（第 2 轮并列，取索引 1）
        sym = self._sim([
            [1.0, 0.9, 0.9],
            [0.9, 1.0, 0.5],
            [0.9, 0.5, 1.0],
        ])
        _, diag2 = self.rcs(sym, 3, tau=0.5)
        self.assertEqual(diag2["selection_order"], [0, 1, 2])
        self.assertTrue(diag2["fallback_flags"][1])

    def test_returns_exactly_k_unique_indices(self):
        rng = np.random.default_rng(11)
        txt = rng.normal(size=(20, 5)).astype(np.float32)
        for k in (1, 5, 19, 20):
            res = select_text_basis(txt, method="fixed_rcs", keep_count=k,
                                    threshold=0.95, similarity_mode="raw")
            self.assertEqual(res.n_selected, k)
            self.assertEqual(len(np.unique(res.indices)), k)
            self.assertTrue(np.all(res.indices >= 0) and np.all(res.indices < 20))

    def test_k_equals_n_covers_everything(self):
        rng = np.random.default_rng(12)
        txt = rng.normal(size=(9, 4)).astype(np.float32)
        res = select_text_basis(txt, method="fixed_rcs", keep_count=9, threshold=0.5)
        np.testing.assert_array_equal(res.indices, np.arange(9))
        res2 = select_text_basis(txt, method="arrs", keep_count=9, quantile=0.9)
        np.testing.assert_array_equal(res2.indices, np.arange(9))

    def test_cumulative_coverage_never_decreases(self):
        rng = np.random.default_rng(13)
        txt = rng.normal(size=(16, 5)).astype(np.float32)
        res = select_text_basis(txt, method="arrs", keep_count=10, quantile=0.9)
        cum = np.array(res.diagnostics["cumulative_coverage"])
        self.assertTrue(np.all(np.diff(cum) >= -1e-12))
        self.assertAlmostEqual(float(cum[-1]), float(res.diagnostics["final_coverage"]), places=5)

    def test_fallback_stats_consistent(self):
        rng = np.random.default_rng(14)
        txt = rng.normal(size=(18, 5)).astype(np.float32)
        res = select_text_basis(txt, method="fixed_rcs", keep_count=12,
                                threshold=0.99, similarity_mode="centered")
        diag = res.diagnostics
        self.assertEqual(diag["fallback_count"], sum(diag["fallback_flags"]))
        self.assertAlmostEqual(diag["fallback_ratio"], diag["fallback_count"] / 12, places=12)
        self.assertEqual(len(diag["selection_order"]), 12)
        self.assertEqual(len(diag["round_max_redundancy"]), 12)
        self.assertEqual(len(diag["cumulative_coverage"]), 12)

    def test_selected_pair_stats_match_matrix(self):
        from text_selection import similarity_matrix

        rng = np.random.default_rng(15)
        txt = rng.normal(size=(12, 4)).astype(np.float32)
        res = select_text_basis(txt, method="arrs", keep_count=6, quantile=0.9)
        sim, _ = similarity_matrix(txt, mode="raw")
        sub = sim[np.ix_(res.indices, res.indices)]
        iu = np.triu_indices(6, k=1)
        self.assertAlmostEqual(res.diagnostics["selected_pair_mean_sim"],
                               float(sub[iu].mean()), places=6)
        self.assertAlmostEqual(res.diagnostics["selected_pair_max_sim"],
                               float(sub[iu].max()), places=6)


class TestARRS(unittest.TestCase):
    def test_arrs_equals_fixed_rcs_with_same_threshold(self):
        rng = np.random.default_rng(21)
        txt = rng.normal(size=(25, 6)).astype(np.float32)
        for mode in ("raw", "centered"):
            arrs = select_text_basis(txt, method="arrs", keep_count=10, quantile=0.9,
                                     similarity_mode=mode)
            tau = arrs.diagnostics["adaptive_threshold"]
            fixed = select_text_basis(txt, method="fixed_rcs", keep_count=10, threshold=tau,
                                      similarity_mode=mode)
            np.testing.assert_array_equal(arrs.indices, fixed.indices)
            self.assertEqual(arrs.diagnostics["selection_order"], fixed.diagnostics["selection_order"])

    def test_arrs_records_threshold_and_mode(self):
        rng = np.random.default_rng(22)
        txt = rng.normal(size=(14, 5)).astype(np.float32)
        res = select_text_basis(txt, method="arrs", keep_count=7, quantile=0.85,
                                similarity_mode="centered")
        self.assertAlmostEqual(res.params["quantile"], 0.85, places=12)
        self.assertEqual(res.params["effective_similarity_mode"], "centered")
        self.assertIsNotNone(res.diagnostics["adaptive_threshold"])
        self.assertEqual(res.diagnostics["threshold_source"], "quantile")

    def test_deterministic(self):
        rng = np.random.default_rng(23)
        txt = rng.normal(size=(15, 5)).astype(np.float32)
        a = select_text_basis(txt, method="arrs", keep_count=8, quantile=0.9)
        b = select_text_basis(txt, method="arrs", keep_count=8, quantile=0.9)
        np.testing.assert_array_equal(a.indices, b.indices)
        self.assertEqual(a.diagnostics["selection_order"], b.diagnostics["selection_order"])

    def test_no_mutation_and_original_vectors(self):
        rng = np.random.default_rng(24)
        txt = rng.normal(size=(13, 4)).astype(np.float32)
        before = txt.copy()
        for mode in ("raw", "centered"):
            res = select_text_basis(txt, method="arrs", keep_count=6, quantile=0.9,
                                    similarity_mode=mode)
            np.testing.assert_array_equal(txt, before)
            # 输出索引必须指向未修改的原始向量
            np.testing.assert_array_equal(txt[res.indices], before[res.indices])


class TestV2InterfaceGuards(unittest.TestCase):
    def setUp(self):
        self.txt = np.random.default_rng(30).normal(size=(10, 3)).astype(np.float32)

    def test_conflicting_params_rejected(self):
        cases = [
            dict(method="adaptive_dedup", keep_count=3),
            dict(method="adaptive_dedup", threshold=0.9),
            dict(method="fixed_rcs", keep_count=3),                      # 缺 threshold
            dict(method="fixed_rcs", threshold=0.9),                     # 缺容量
            dict(method="fixed_rcs", keep_count=3, threshold=0.9, quantile=0.9),
            dict(method="arrs", keep_count=3, threshold=0.9),
            dict(method="arrs", quantile=0.9),                           # 缺容量
            dict(method="off", quantile=0.9),
            dict(method="random", keep_count=3, quantile=0.9),
        ]
        for kwargs in cases:
            with self.assertRaises(ValueError, msg=str(kwargs)):
                select_text_basis(self.txt, **kwargs)

    def test_old_methods_still_work(self):
        off = select_text_basis(self.txt, method="off")
        self.assertIsNone(off.indices)
        ex = select_text_basis(self.txt, method="exact_dedup")
        self.assertEqual(ex.n_selected, 10)
        rd = select_text_basis(self.txt, method="random", keep_count=4, selection_seed=1)
        self.assertEqual(rd.n_selected, 4)
        for method, kw in (("cosine_dedup", dict(threshold=0.9)),
                           ("centered_dedup", dict(threshold=0.9)),
                           ("semantic_repr", dict(keep_count=4))):
            res = select_text_basis(self.txt, method=method, **kw)
            self.assertGreaterEqual(res.n_selected, 1)
            self.assertLessEqual(res.n_selected, 10)

    def test_eval_tool_filters_params_per_method(self):
        from argparse import Namespace
        from run_selection_eval import selection_params_for  # noqa: E402

        args = Namespace(threshold=0.9, keep_count=5, keep_ratio=None,
                         selection_seeds=[0], similarity_mode="centered", quantile=0.9)
        self.assertEqual(selection_params_for("off", args), {"method": "off", "selection_seed": 0, "similarity_mode": "centered"})
        self.assertEqual(selection_params_for("cosine_dedup", args)["similarity_mode"], "centered")
        self.assertIn("threshold", selection_params_for("fixed_rcs", args))
        self.assertIn("quantile", selection_params_for("arrs", args))
        self.assertNotIn("quantile", selection_params_for("fixed_rcs", args))
        self.assertNotIn("threshold", selection_params_for("arrs", args))
        self.assertNotIn("keep_count", selection_params_for("adaptive_dedup", args))


class TestV2_1Identifiers(unittest.TestCase):
    """V2.1：筛选级 / 评测级实验标识与压缩率定义。"""

    def test_compression_ratio_is_complement_of_keep(self):
        from run_selection_eval import compression_ratio  # noqa: E402

        for k in (0.0, 0.25, 0.5, 1.0):
            self.assertAlmostEqual(compression_ratio(k) + k, 1.0, places=12)

    def test_selection_id_covers_every_component(self):
        from run_selection_eval import make_selection_id  # noqa: E402

        base = make_selection_id("clevr4", "color", "arrs", "raw", None, 0.9, 30, 0)
        variants = [
            make_selection_id("other", "color", "arrs", "raw", None, 0.9, 30, 0),
            make_selection_id("clevr4", "shape", "arrs", "raw", None, 0.9, 30, 0),
            make_selection_id("clevr4", "color", "fixed_rcs", "raw", None, 0.9, 30, 0),
            make_selection_id("clevr4", "color", "arrs", "centered", None, 0.9, 30, 0),
            make_selection_id("clevr4", "color", "arrs", "raw", 0.95, 0.9, 30, 0),
            make_selection_id("clevr4", "color", "arrs", "raw", None, 0.8, 30, 0),
            make_selection_id("clevr4", "color", "arrs", "raw", None, 0.9, 31, 0),
            make_selection_id("clevr4", "color", "arrs", "raw", None, 0.9, 30, 1),
        ]
        self.assertEqual(len({base, *variants}), 9)
        self.assertEqual(base, make_selection_id("clevr4", "color", "arrs", "raw", None, 0.9, 30, 0))
        self.assertEqual(len(base), 16)

    def test_run_id_covers_task_shot_seed(self):
        from run_selection_eval import make_run_id  # noqa: E402

        sel = "0" * 16
        ids = {
            make_run_id(sel, "cluster", "", 0),
            make_run_id(sel, "fewshot", 1, 0),
            make_run_id(sel, "fewshot", 5, 0),
            make_run_id(sel, "fewshot", 10, 0),
            make_run_id(sel, "fewshot", 10, 1),
        }
        self.assertEqual(len(ids), 5)
        self.assertEqual(len(make_run_id(sel, "fewshot", 10, 0)), 20)

    def test_csv_fieldnames_use_corrected_compression(self):
        from run_v2_1_experiments import FIELDNAMES  # noqa: E402

        self.assertIn("keep_ratio", FIELDNAMES)
        self.assertIn("compression_ratio", FIELDNAMES)
        self.assertNotIn("compress_ratio", FIELDNAMES)


class TestV2_1Diagnostics(unittest.TestCase):
    """V2.1：统一诊断记录必须包含完整字段，不适用字段显式标 null。"""

    def setUp(self):
        from run_v2_1_experiments import _diag_payload  # noqa: E402

        self.payload = _diag_payload
        rng = np.random.default_rng(41)
        self.txt = rng.normal(size=(14, 5)).astype(np.float32)

    def _payload_for(self, **kwargs):
        res = select_text_basis(self.txt, **kwargs)
        return self.payload(res, "clevr4", "color", "test", 1.0)

    def test_off_payload(self):
        p = self._payload_for(method="off")
        self.assertEqual(p["keep_indices"], list(range(14)))
        self.assertEqual(p["removed_indices"], [])
        self.assertAlmostEqual(p["compression_ratio"] + p["keep_ratio"], 1.0, places=12)
        for field in ("adaptive_threshold", "quantile", "fallback_count", "round_gains"):
            self.assertIsNone(p[field])
            self.assertIn(field, p["not_applicable"])

    def test_adaptive_payload(self):
        p = self._payload_for(method="adaptive_dedup", quantile=0.9, similarity_mode="raw")
        self.assertEqual(sorted(p["keep_indices"] + p["removed_indices"]), list(range(14)))
        self.assertAlmostEqual(p["compression_ratio"] + p["keep_ratio"], 1.0, places=12)
        self.assertIsNotNone(p["adaptive_threshold"])
        self.assertIn("fallback_count", p["not_applicable"])   # 去冗余没有 fallback
        self.assertNotIn("quantile", p["not_applicable"])

    def test_fixed_rcs_payload_has_full_round_diagnostics(self):
        p = self._payload_for(method="fixed_rcs", keep_count=6, threshold=0.9,
                              similarity_mode="raw")
        self.assertEqual(len(p["selection_order"]), 6)
        self.assertIsNotNone(p["fallback_count"])
        self.assertNotIn("fallback_count", p["not_applicable"])
        self.assertEqual(len(p["round_gains"]), 6)
        self.assertEqual(len(p["cumulative_coverage"]), 6)
        self.assertIsNotNone(p["selected_pair_mean_sim"])

    def test_pair_stats_are_bounded(self):
        p = self._payload_for(method="arrs", keep_count=8, quantile=0.9)
        self.assertGreaterEqual(p["selected_pair_mean_sim"], -1.0)
        self.assertLessEqual(p["selected_pair_max_sim"], 1.0)
        self.assertGreaterEqual(p["n_pairs_over_threshold"], 0)


class TestV3_0Guards(unittest.TestCase):
    """V3.0：输出覆盖保护、配置标识、索引复用。"""

    def setUp(self):
        import tempfile

        self.tmp = tempfile.mkdtemp(prefix="v30_")
        self.rng = np.random.default_rng(77)
        self.txt = self.rng.normal(size=(16, 5)).astype(np.float32)

    def tearDown(self):
        import shutil

        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_guard_outputs_blocks_existing(self):
        import os

        from run_v2_1_experiments import guard_outputs  # noqa: E402

        path = os.path.join(self.tmp, "runs.csv")
        Path(path).write_text("x", encoding="utf-8")
        with self.assertRaises(SystemExit):
            guard_outputs([path], overwrite=False)
        guard_outputs([path], overwrite=True)          # 显式覆盖不报错
        guard_outputs([os.path.join(self.tmp, "none.csv")], overwrite=False)

    def test_config_id_distinguishes_variants(self):
        from run_selection_eval import make_config_id  # noqa: E402

        a = make_config_id("abc", "q0.90_raw")
        b = make_config_id("abc", "q0.98_raw")
        self.assertNotEqual(a, b)
        self.assertEqual(a, make_config_id("abc", "q0.90_raw"))
        self.assertEqual(len(a), 20)

    def test_validate_indices_rejects_bad(self):
        from reuse_selection_indices import validate_indices  # noqa: E402

        good = {"keep_indices": [0, 2, 5], "n_original": 16, "n_selected": 3}
        np.testing.assert_array_equal(validate_indices(good, 16), np.array([0, 2, 5]))

        cases = [
            {"keep_indices": [0, 0, 1], "n_original": 16, "n_selected": 3},   # 重复
            {"keep_indices": [0, 2, 16], "n_original": 16, "n_selected": 3},  # 越界
            {"keep_indices": [0, 2], "n_original": 16, "n_selected": 3},      # 长度不符
            {"keep_indices": [], "n_original": 16, "n_selected": 0},          # 空
            {"keep_indices": [0, 1, 2], "n_original": 99, "n_selected": 3},   # 候选池不符
        ]
        for payload in cases:
            with self.assertRaises(ValueError, msg=str(payload)):
                validate_indices(payload, 16)

    def test_kwargs_from_payload_per_method(self):
        from reuse_selection_indices import kwargs_from_payload  # noqa: E402
        from run_v2_1_experiments import _diag_payload  # noqa: E402

        def payload_for(**kwargs):
            res = select_text_basis(self.txt, **kwargs)
            return _diag_payload(res, "clevr4", "color", "test", 0.5)

        off = kwargs_from_payload(payload_for(method="off"))
        self.assertEqual(off["method"], "off")
        self.assertNotIn("keep_count", off)

        rnd = kwargs_from_payload(payload_for(method="random", keep_count=5, selection_seed=2))
        self.assertEqual(rnd["keep_count"], 5)
        self.assertEqual(rnd["selection_seed"], 2)

        cos = kwargs_from_payload(payload_for(method="cosine_dedup", threshold=0.93))
        self.assertAlmostEqual(cos["threshold"], 0.93, places=12)

        ada = kwargs_from_payload(payload_for(method="adaptive_dedup", quantile=0.85,
                                               similarity_mode="raw"))
        self.assertAlmostEqual(ada["quantile"], 0.85, places=12)
        self.assertEqual(ada["similarity_mode"], "raw")

        fix = kwargs_from_payload(payload_for(method="fixed_rcs", keep_count=6, threshold=0.9,
                                              similarity_mode="centered"))
        self.assertEqual(fix["keep_count"], 6)
        self.assertAlmostEqual(fix["threshold"], 0.9, places=12)

        arr = kwargs_from_payload(payload_for(method="arrs", keep_count=7, quantile=0.9))
        self.assertEqual(arr["keep_count"], 7)

    def test_recompute_reproduces_saved_indices(self):
        from reuse_selection_indices import kwargs_from_payload  # noqa: E402
        from run_v2_1_experiments import _diag_payload  # noqa: E402

        for kwargs in (dict(method="random", keep_count=5, selection_seed=1),
                       dict(method="cosine_dedup", threshold=0.9),
                       dict(method="adaptive_dedup", quantile=0.8),
                       dict(method="semantic_repr", keep_count=6),
                       dict(method="fixed_rcs", keep_count=6, threshold=0.85),
                       dict(method="arrs", keep_count=6, quantile=0.9)):
            res = select_text_basis(self.txt, **kwargs)
            payload = _diag_payload(res, "clevr4", "color", "test", 0.5)
            rerun = select_text_basis(self.txt, **kwargs_from_payload(payload))
            np.testing.assert_array_equal(
                np.asarray(res.indices), np.asarray(rerun.indices), err_msg=str(kwargs))


class TestV3_0_1ReuseTool(unittest.TestCase):
    """V3.0.1：缓存哈希校验、严格索引校验、任务分支、覆盖保护。"""

    def setUp(self):
        import tempfile

        self.tmp = tempfile.mkdtemp(prefix="v301_")
        self.data = os.path.join(self.tmp, "data")
        os.makedirs(self.data)
        rng = np.random.default_rng(5)
        n, dim, m = 30, 4, 8
        np.save(os.path.join(self.data, "color_image_embedding.npy"),
                rng.normal(size=(n, dim)).astype(np.float32))
        np.save(os.path.join(self.data, "color_common_texts.npy"),
                rng.normal(size=(m, dim)).astype(np.float32))
        np.savetxt(os.path.join(self.data, "color_labels.txt"),
                   np.tile(np.arange(3), n // 3))
        # 用真实的 random 选择结果作为“保存索引”，使 recompute 能对上
        txt = np.load(os.path.join(self.data, "color_common_texts.npy"))
        real = select_text_basis(txt, method="random", keep_count=4, selection_seed=0)
        self.saved_indices = [int(i) for i in real.indices]
        self.payload = {
            "color": {
                "abc123": {
                    "criterion": "color", "method": "random", "variant": "demo",
                    "n_original": m, "n_selected": 4,
                    "keep_indices": self.saved_indices,
                    "params": {"method": "random", "keep_count": 4,
                               "selection_seed": 0, "similarity_mode": "raw"},
                }
            }
        }
        self.details_path = os.path.join(self.tmp, "details.json")
        Path(self.details_path).write_text(json.dumps(self.payload["color"]),
                                           encoding="utf-8")

    def tearDown(self):
        import shutil

        shutil.rmtree(self.tmp, ignore_errors=True)

    # ---- 哈希校验 ----
    def _manifest(self, mutate: bool = False) -> Dict:
        import hashlib

        out = {}
        for suffix in ("_image_embedding.npy", "_common_texts.npy", "_labels.txt"):
            name = f"color{suffix}"
            h = hashlib.sha256(Path(os.path.join(self.data, name)).read_bytes()).hexdigest()
            if mutate:
                h = "0" * 64
            out[name] = {"sha256": h, "size": 1}
        return out

    def test_verify_cache_hashes_ok(self):
        from reuse_selection_indices import verify_cache_hashes

        res = verify_cache_hashes(self.data, ["color"], self._manifest())
        self.assertTrue(res["verified"])
        self.assertEqual(res["mismatch"], [])
        self.assertEqual(len(res["checked"]), 3)

    def test_verify_cache_hashes_mismatch(self):
        from reuse_selection_indices import verify_cache_hashes

        res = verify_cache_hashes(self.data, ["color"], self._manifest(mutate=True))
        self.assertFalse(res["verified"])
        self.assertEqual(len(res["mismatch"]), 3)

    def test_verify_cache_hashes_without_manifest_is_unverified(self):
        from reuse_selection_indices import verify_cache_hashes

        res = verify_cache_hashes(self.data, ["color"], None)
        self.assertFalse(res["verified"])
        self.assertFalse(res["manifest_provided"])
        self.assertEqual(len(res["actual"]), 3)

    def test_verify_cache_hashes_missing_entry(self):
        from reuse_selection_indices import verify_cache_hashes

        manifest = self._manifest()
        manifest.pop("color_common_texts.npy")
        res = verify_cache_hashes(self.data, ["color"], manifest)
        self.assertFalse(res["verified"])
        self.assertIn("color_common_texts.npy", res["missing_expected"])

    # ---- 索引校验 ----
    def test_indices_reject_float_and_bool(self):
        from reuse_selection_indices import validate_indices

        base = {"n_original": 8, "n_selected": 3}
        for bad in ([0.0, 1.0, 2.0], [True, False, True], [[0, 1]], []):
            with self.assertRaises(ValueError, msg=str(bad)):
                validate_indices({**base, "keep_indices": bad}, 8)
        # numpy 整数可以
        np.testing.assert_array_equal(
            validate_indices({**base, "keep_indices": np.array([0, 3, 5], dtype=np.int32)}, 8),
            np.array([0, 3, 5]))

    # ---- 任务分支与索引来源 ----
    def _run(self, mode: str, tasks: List[str], tag: str) -> List[Dict]:
        import csv

        from reuse_selection_indices import main as reuse_main

        out_dir = os.path.join(self.tmp, tag)
        reuse_main([
            "--details", self.details_path, "--data-dir", self.data,
            "--mode", mode, "--tasks", *tasks, "--eval-seeds", "0",
            "--out-dir", out_dir, "--tag", tag,
        ])
        with open(os.path.join(out_dir, f"{tag}_runs.csv"), encoding="utf-8") as fh:
            return list(csv.DictReader(fh))

    def test_cluster_only_does_not_run_fewshot(self):
        import reuse_selection_indices as rsi

        calls = {"n": 0}
        original = rsi.eval_fewshot

        def spy(*a, **kw):
            calls["n"] += 1
            return original(*a, **kw)

        rsi.eval_fewshot = spy
        try:
            rows = self._run("reuse", ["cluster"], "cluster_only")
        finally:
            rsi.eval_fewshot = original
        self.assertEqual(calls["n"], 0)
        self.assertEqual({r["task"] for r in rows}, {"cluster"})

    def test_reuse_uses_saved_indices(self):
        from reuse_selection_indices import sha256_indices

        rows = self._run("reuse", ["cluster"], "reuse_mode")
        self.assertTrue(rows)
        for r in rows:
            self.assertEqual(r["indices_used"], "reuse")
            self.assertEqual(r["indices_sha256_used"],
                             sha256_indices(np.array(self.saved_indices)))

    def test_recompute_uses_recomputed_indices_and_records_match(self):
        rows = self._run("recompute", ["cluster"], "recompute_mode")
        self.assertTrue(rows)
        for r in rows:
            self.assertEqual(r["indices_used"], "recompute")
            self.assertEqual(r["indices_match"], "True")

    def test_recompute_records_mismatch_and_still_uses_new_indices(self):
        # 故意把保存索引写错（用另一个种子），recompute 应记录 False 并仍用新索引评测
        details = {"bad": {
            "criterion": "color", "method": "random", "variant": "bad",
            "n_original": 8, "n_selected": 4,
            "keep_indices": [1, 3, 5, 7],
            "params": {"method": "random", "keep_count": 4,
                       "selection_seed": 0, "similarity_mode": "raw"},
        }}
        path = os.path.join(self.tmp, "bad.json")
        Path(path).write_text(json.dumps(details), encoding="utf-8")
        out_dir = os.path.join(self.tmp, "mismatch")
        from reuse_selection_indices import main as reuse_main

        reuse_main(["--details", path, "--data-dir", self.data, "--mode", "recompute",
                    "--tasks", "cluster", "--eval-seeds", "0", "--out-dir", out_dir,
                    "--tag", "mismatch"])
        import csv

        with open(os.path.join(out_dir, "mismatch_runs.csv"), encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertTrue(rows)
        for r in rows:
            self.assertEqual(r["indices_match"], "False")
            self.assertEqual(r["indices_used"], "recompute")

    def test_output_guard_blocks_overwrite(self):
        out_dir = os.path.join(self.tmp, "guard")
        args = ["--details", self.details_path, "--data-dir", self.data,
                "--tasks", "cluster", "--eval-seeds", "0", "--out-dir", out_dir,
                "--tag", "guard", "--check-only"]
        from reuse_selection_indices import main as reuse_main

        reuse_main(args)
        with self.assertRaises(SystemExit):
            reuse_main(args)          # 第二次：CSV 与 meta 已存在
        reuse_main(args + ["--overwrite"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
