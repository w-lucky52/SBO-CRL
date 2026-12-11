# V5.1 H1 实验：协议、结果与结论

> 状态：**探索性后续研究**（CLEVR4 结果此前已用于诊断，不构成独立确认性验证）。
> 结果目录：`experiment_results/improvement/v5_1/`。未 commit/push/merge。

---

## 1. 协议

沿用 V5.0.1 锁定协议，未改任何参数：

| 项 | 值 |
|---|---|
| 数据 | Clevr4-10k；10531 张，10 类 |
| 条件 | color / shape / texture / count（全部测试） |
| 校准划分 | `default_rng(20261210)`，前 2106 张校准，8425 评测池 |
| 保留率 | 50%：k = 54 / 159 / 40 / 30 |
| 评测种子 | 0–19 |
| 随机筛选种子 | 101 / 102 / 103 |
| 残差秩 | r = 1（固定，不搜索） |

### 对照组（同一运行环境、同一划分）

1. 完整 CRL（off）
2. Random（无补偿）
3. Raw Response（无补偿）
4. **Residual Response（无补偿）**
5. Random + Count + VRN
6. Raw Response + Count + VRN
7. **Residual Response + Count + VRN**

共 21 个配置 × 4 条件 = 84 个配置，5760 条记录（84 个聚类配置 × 20 种子 + 68 个 Few-shot 配置 × 20 种子 × 3 shots；amplitude 不参加 Few-shot）。
Raw 与 Random 基线在**同一进程、同一环境**下重跑，避免跨环境差异。

---

## 2. 实现

- `response_selection/response.py::residual_similarity(R_cal, rank=1)`：
  列中心化 → SVD → 去掉第一右奇异向量 → 列相关。
- 新 selector：`response_residual`；Facility Location 与 `ratio_to_count` 复用原实现。
- 下游、分组、补偿、VRN 全部使用原始响应（见 `V5_1_ALGORITHM.md` §2）。
- `config_id` 区分残差选择器与 `residual_rank`。
- 索引差异写入 `v5_1/reproduction/selection_diff.csv`。

---

## 3. 结果

### 3.1 主判据（+Count + VRN，四条件等权）

| 指标 | Residual − Raw | Residual − Random（同种子配对） |
|---|---:|---:|
| NMI | **−0.320** | **−0.276** |
| ACC | +0.595 | +0.547 |
| ARI | −0.324 | +0.260 |
| FM | −0.321 | +0.203 |
| 1-shot | +0.231 | +0.464 |
| 5-shot | −0.226 | −0.180 |
| 10-shot | −0.199 | +0.033 |

无补偿版（Residual − Raw）：NMI **−0.663**、ACC +0.320、ARI −0.511、FM −0.503。

### 3.2 逐条件（+Count + VRN）

| 条件 | 配置 | NMI | ACC | ARI | FM | 1/5/10-shot |
|---|---|---:|---:|---:|---:|---|
| Color | Residual | 86.98 | 85.40 | 78.64 | 80.99 | 66.92 / 87.12 / 92.32 |
| Color | Raw | 87.52 | 83.32 | 78.67 | 81.10 | 67.15 / 87.98 / 93.32 |
| Color | Random | 85.83 | 83.55 | 76.48 | 79.05 | 66.10 / 87.45 / 92.72 |
| Color | off | 87.80 | 86.09 | 80.11 | 82.25 | 66.79 / 87.87 / 93.31 |
| Shape | Residual | 77.36 | 82.27 | 70.08 | 73.21 | 58.13 / 86.40 / 91.68 |
| Shape | Raw | 78.26 | 83.10 | 71.72 | 74.70 | 57.46 / 86.68 / 91.77 |
| Shape | Random | 77.81 | 81.48 | 70.47 | 73.62 | 57.66 / 86.63 / 91.80 |
| Shape | off | 78.43 | 81.78 | 70.93 | 74.03 | 57.88 / 87.16 / 92.24 |
| Texture | Residual | **12.15** | **26.44** | **7.28** | **16.84** | **18.91 / 33.82 / 43.23** |
| Texture | Raw | 10.97 | 24.94 | 6.57 | 16.20 | 18.52 / 33.64 / 43.11 |
| Texture | Random | 13.24 | 26.62 | 7.57 | 17.09 | 18.63 / 33.81 / 42.78 |
| Texture | off | 10.84 | 24.65 | 6.41 | 16.03 | 19.14 / 35.51 / 45.69 |
| Count | Residual | 24.52 | 26.09 | 12.03 | 21.07 | 22.56 / 28.89 / 32.58 |
| Count | Raw | 25.54 | 26.46 | 12.36 | 21.38 | 22.46 / 28.84 / 32.41 |
| Count | Random | 25.23 | 26.36 | 12.47 | 21.54 | 22.28 / 29.06 / 32.39 |
| Count | off | 25.53 | 26.35 | 12.53 | 21.54 | 22.77 / 29.22 / 32.78 |

### 3.3 筛选索引差异（Residual vs Raw）

| 条件 | k | 重合 | Jaccard | 被替换 |
|---|---:|---:|---:|---:|
| Color | 54 | 38 | 0.543 | 16 |
| Shape | 159 | 100 | 0.459 | 59 |
| Texture | 40 | 24 | 0.429 | 16 |
| Count | 30 | 14 | 0.304 | 16 |

[E] 残差筛选确实改变了选择（替换 16–59 个索引），不是"几乎没变"。

### 3.4 几何

[E] Residual 的几何保持**更差**（l2 before→after，L2 NRMSE 越小越接近全基）：

| 条件 | Residual | Raw |
|---|---|---|
| Color | 0.1317 → 0.0510（kNN 0.812） | 0.0910 → 0.0419（0.840） |
| Shape | 0.1063 → 0.0387（0.850） | 0.0461 → 0.0306（0.892） |
| Texture | 0.0802 → 0.0791（0.681） | 0.0822 → 0.0614（0.743） |
| Count | 0.0929 → 0.1015（0.703） | 0.0992 → 0.0629（0.732） |

---

## 4. 判据核对（预先固定）

| 判据 | 结果 | 判定 |
|---|---|---|
| 四条件平均 NMI 提升 ≥ +0.5 | −0.320 | **FAIL** |
| Texture 或 Count 至少一个 ≥ +1 | Texture +1.18（Count −1.02） | PASS（仅 Texture） |
| Color、Shape 各自下降 ≤ 0.5 | Color −0.54、Shape −0.90 | **FAIL** |
| Residual 相对同 k Random 有正收益 | 1/4（仅 Color +1.15） | **FAIL** |
| Few-shot 不出现明显退化 | +0.23 / −0.23 / −0.20 | 接近中性 |

**总结论：H1 未达到预注册判据，判定为否定结果。**

观察到的模式（描述性，不作机制断言）：

- Texture 是唯一七项平均指标相对 Raw 一致改善的条件：NMI +1.18、ACC +1.50、ARI +0.71、FM +0.64，
  三个 shot 的平均值也一致小幅为正。20 个种子中 NMI/ACC/ARI/FM 正收益数为 16/16/16/17，1/5/10-shot 为 15/12/11；并非每个种子都改善；
- Color/Shape/Count 的 NMI 均为负；Color 的 ACC 反而 +2.08；
- 残差筛选在几何上更差，说明"去掉主方向"不是靠几何改善起作用的。

按约定：**不调整 r、不搜索参数、不开启 H2/H3**。

---

## 5. 工程修复（本轮）

| 项 | 处理 |
|---|---|
| `stage_nnls` 缺 run_id | 每条记录写入 `run_id = sha256(config_id|task|shots|eval_seed)[:28]`，运行后断言唯一 |
| `stage_nnls` 异常 | `eval_clustering` 异常被捕获为 `status` 行，`{crit}_failures.json` / `failures.json` 由实际记录生成 |
| `stage_reproduce` | 写盘前断言 run_id 唯一（5760/5760） |
| reuse 校验 | 请求 k（off 例外 k=M）、索引整型/一维/范围/唯一、counts 合法（无补偿必须全 1，加权需和为 M）、weights 有限且 >0、M 一致、三份缓存哈希必须齐全且匹配；H1 selector 无历史时**显式跳过并打印**，不会退回 recompute |
| 测试 | 新增 9 项：残差数学（去方向、手算 Pearson、确定性）、选择器、config ID、reuse 校验（8 种非法）、选择差异 |

全量测试：**152/152 通过**。

---

## 6. 局限性

1. 探索性后续研究，不是独立确认（CLEVR4 已参与过诊断）；
2. 只测了 r=1；r 的其他取值未探索，且按约定不做参数搜索；
3. Texture 的改善可能来自与"去公共方向"无关的副作用（例如 SVD 排序带来的数值扰动），
   当前实验无法区分；
4. 20 个评测种子共享图像，差值只是描述性；
5. 无 Cards 验证；无显著性检验。
6. 此前独立 Linux CPU 复审报告记录：Residual 重算索引与保存索引的交集为 Color 51/54、Shape 153/159、Texture 38/40、Count 25/30。SVD 方差比例高度一致，具体差异原因未确认；未改变筛选算法。本次工程收尾未重新执行跨环境重算。

---

## 7. 复现

```powershell
cd "E:\WorkProjects\人工智能\SBO-CRL\Clustering & Few-shot"
$env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"; $env:OPENBLAS_NUM_THREADS="1"

# 完整 21 配置 × 4 条件（约 8 分钟）
python tools\run_v5_0_experiments.py --stage reproduce --mode both `
    --out-root ..\experiment_results\improvement\v5_1

# 只重算汇总（不重跑实验）
python tools\run_v5_0_experiments.py --stage summarize `
    --source-dir ..\experiment_results\improvement\v5_1 `
    --out-root  ..\experiment_results\improvement\v5_1_recheck
```

输出：`reproduction/{runs,geometry,selection_diff}.csv`、`{crit}_configs.json`、
`{crit}_split.json`、`summaries/{summary,matched_comparison,aggregate}.csv`、
`failures.json`、`protocol.json`。
