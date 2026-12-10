# 对照实验与消融实验（成员4）

本目录存放 `experiments` 分支的实验产物。所有数字必须能用本目录下的脚本或
`experiment_results/improvement/` 中的原始 CSV 复算出来。

## 1. 实验矩阵

数据集：Clevr4-10k（color / shape / texture / count）、Cards（number / suits）。
共 6 个条件。评价流程与基线一致：聚类 20 个 KMeans 种子，few-shot 1/5/10-shot。

| 编号 | 方法 | 关键参数 | 目的 |
|---|---|---|---|
| E1 | `off` + 原始 CLIP 特征 | — | 下界参照 |
| E2 | `off`（原始 CRL） | — | 主线基线 |
| E3 | `random` | 与 E4/E5 同维度 | 容量对照 |
| E4 | `cosine_dedup` / `centered_dedup` | τ 网格 | 去冗余强度 |
| E5 | `semantic_repr` | 同维度 | 代表性筛选取代 |
| E6 | `adaptive_dedup` / `arrs` | q 网格 | 主方法 |

阈值网格：τ ∈ {0.80, 0.85, 0.90, 0.95, 0.98}；分位数 q ∈ {0.80, 0.90, 0.98}。

## 2. 统计口径（必须遵守）

- **评测种子**（`eval_seed`）与 **筛选种子**（`selection_seed`）分开记录。
- 配对差值：先对每个评测种子 e 求 `RandomMean(e) = mean_s RandomMetric(e,s)`，
  再算 `Delta(e) = Method(e) − RandomMean(e)`，最后对 20 个 `Delta(e)` 求均值与标准差。
  **不能把 5×20 当作 100 个独立样本。**
- 同维度对照必须 `n_selected` 完全相同；不同 k 的两行不可直接比较。
- 显著性只报 95% CI（t 分布），只反映种子随机性。

## 3. 环境与复现

本机环境（已通过逐位对齐验证，与成员3 的结果一致）：

```text
Python 3.10.11  (D:\ai-class\venvs\crl)
torch 2.14.1+cu126 / numpy 1.26.4 / scikit-learn 1.5.2 / scipy 1.13.1
OMP_NUM_THREADS=8
```

对齐验证（color，cluster）：`off` 前 3 个评测种子 NMI = 88.53 / 88.53 / 89.11，
`adaptive_dedup q=0.90` = 84.71 / 80.50 / 81.23，与
`experiment_results/improvement/v1_1/baseline/baseline20_runs.csv` 和
`v2_1/adaptive_evaluation/G_runs.csv` 逐位相同。

## 4. 目录约定

```text
experiment_results/experiments/
├── README.md              本文件
├── plan.csv               实验矩阵（配置 → 状态）
├── runs/                  逐种子明细 CSV
├── summary/               汇总 CSV
├── logs/                  原始运行日志
└── figures/               图表（png + 生成脚本）
```

## 5. 待办

- [x] 与成员3 确认 `run_selection_eval.py` 能否放开 `--criteria`，支持 Cards 的
      `number` / `suits`（已由 `14df6fb` 放开）
- [x] 确认 `experiments` 分支如何取得 `text_selection` 包（已按 cherry-pick 引入）
- [ ] 补齐 τ 固定阈值完整网格（成员3 只做了 q 分位数版本）
- [ ] 六条件 × E1–E6 全量运行
- [ ] 出图与实验章节
## 6. Cards 接入验证（2026-12-10）

代码：`dee8cfb`（V3.0.1，含 `text_selection` 包）+ `14df6fb`（Cards 兼容性补丁）已按顺序
cherry-pick 到 `experiments`，无冲突。运行命令统一加 `--data-dir data/cards`。

单元测试：`python -m pytest tests -q` → 97 passed（当前分支收集到的全部用例）。

### 6.1 与官方基线对齐（`--methods off`，20 个评测种子）

| 条件 | dim | NMI | ACC | ARI | 基线 NMI/ACC/ARI |
| --- | --- | --- | --- | --- | --- |
| cards / number | 27 | 24.76 | 28.45 | 12.19 | 24.76 / 28.45 / 12.19 |
| cards / suits | 46 | 38.65 | 64.57 | 35.95 | 38.65 / 64.57 / 35.95 |

逐位一致，说明非连续标签下的 ACC 修复在真实数据上口径正确，且没有改变原有数值。

补充：`14df6fb` 的 ACC 修复只在 `y_pred` 为 0..K-1（KMeans 输出的常态）时保证
标签平移/非连续不变性；若 `y_pred` 本身非连续，混淆矩阵会退化。当前流程不触发。

### 6.2 真实数据跑通自适应筛选（`adaptive_dedup`，q=0.90，5 个评测种子）

| 条件 | 压缩 | NMI | 1-shot | 5-shot | 10-shot |
| --- | --- | --- | --- | --- | --- |
| number | 27→16（59.3%） | 26.50 | 16.40 | 41.44 | 48.87 |
| suits | 46→15（32.6%） | 33.53 | 38.25 | 65.86 | 70.73 |

对照 `off`：number 的 NMI 略升（24.76→26.50），suits 明显下降（38.65→33.53），
再次印证"压缩后精度不保证提升"，符合主方法定位（稳定性/效率，而非精度）。

明细见 `smoke/cards_smoke_off20_*.csv`、`smoke/cards_smoke_adaptive_*.csv`。
