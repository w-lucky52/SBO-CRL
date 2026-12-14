# 旧版同维度对照记录（只作追溯）

本目录保存修正前的 `v8_controls/` 记录（6 条件 × 264 条 = 1584 条）以及当时生成的 `t05_controls_same_budget.csv` 与 `fig6_controls.png`。

## 为什么作废

`run_v8_controls.py` 原版有三处缺陷，都是“校准次数与归一化口径不符合设计”，不是数值精度问题：

1. **基础转换自带一次谱校准。** `random_text` 建模型时 `spectral=True`，而 `uncal()` 默认 `calibrated=True`，于是 `random_text_none` 实际执行了 1 次校准、`random_text_white` 执行了 2 次。修正版关闭基础转换的校准（`spectral=False`、`calibrated=False`），none = 0 次、white = 1 次，并在每行写入 `n_calibrations` 供核对。
2. **`random_orth` 的少样本归一化各池自用均值。** 原版分别用校准集与评测池自身的全局均值，与冻结算法的校准均值协议不一致。修正版改为冻结校准统计量 + 投影后重构坐标归一化（`random_orth_prep`），与 `pca` 分支同公式，均值只在校准集上拟合。
3. **参考臂重复行归一化。** `anchor` 与 `pca` 在冻结 `transform`（已对聚类输出做行归一化）之后又执行了一次 `row_unit`。修正版移除重复调用。

## 影响

- “无校准”列在修正后系统性下移，与 V8.0 的差距因此扩大；方向不变。
- `random_text_white` 的新值等于旧 `random_text_none` 的值，可用来确认“旧 none 实际上是一次校准”。
- `anchor` 六个条件的聚类与少样本数值与旧记录差 0.000（说明重复 `row_unit` 在该路径上是幂等的，删掉不改变结果）；`pca` 只有 count 的聚类值变动 +0.032（KMeans 输入由 float64 回到 float32 路径）。
- 只重跑同维度对照，未重跑消融（432 条）、效率（2394 条）与 V8.0 主实验，也未改冻结算法。

## 使用规则

只用于问题追溯与版本对比，**任何表、图、正文结论都不得引用本目录的数值**。现行数字以 `v8_controls/`、`v8_summary/t05_controls_same_budget.csv`、`v8_figures/fig6_controls.png` 为准。
