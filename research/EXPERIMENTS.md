# 实验记录（V1.0 + V1.1）

> 本文件只记录**真实执行过**的运行。所有数字都来自落盘文件，路径写在每节命令里。
> 明确区分三类：**[人工测试]**（构造小矩阵）、**[冒烟]**（真实缓存、少量种子）、
> **[基线复现]**（20 seed，仅用于验证评测流程等价性，不是改进对照实验）。
> **V1.0 未做任何改进方法的正式对照实验；V1.1 只做了 3-seed 探索性实验。**
>
> - §1–§8：V1.0（保留原记录，未改动）
> - §9 起：V1.1（框架修正 + 同环境基线 + 探索性实验 A/B/C）


---

## 1. 环境

| 项 | 值 |
|---|---|
| 解释器 | `D:\anaconda3\python.exe`（Python 3.13.9） |
| numpy | 2.3.5 |
| scikit-learn | 1.7.2 |
| scipy | 1.16.3 |
| torch | 2.15.0+cpu（评测入口未使用） |
| GPU | RTX 4060 Laptop 8 GB（本轮未使用，torch 为 CPU 版） |
| 工作目录 | `SBO-CRL/Clustering & Few-shot`（脚本使用相对路径 `./data/<dataset>/`） |
| 数据 | 组长提供的缓存特征（12 个文件，10531 条图像 / 文本 108·318·80·60 条） |
| CLIP | **未安装、未加载**（评测入口只用缓存） |
| munkres | **未安装**（用 scipy `linear_sum_assignment` 等价替代，见 §5.1） |

与 `docs/reproduction.md` 记录的基线环境差异：Python 3.13.9 vs 3.10.22、numpy 2.3.5 vs 1.26.4、
sklearn 1.7.2 vs 1.5.2、torch CPU vs cu126。影响见 §6.2。

---

## 2. [人工测试] 单元测试

```powershell
cd "E:\WorkProjects\人工智能\SBO-CRL\Clustering & Few-shot"
D:\anaconda3\python.exe -m unittest discover -s tests -v
```

结果：**Ran 38 tests, OK**（4.3 s）。

覆盖 15 项验收点 + 3 项附加检查：

| # | 验收点 | 测试 |
|---|---|---|
| 1 | off 不改变原始计算路径 | `TestOffMode.test_off_returns_none_and_identity`（断言 `resolve_texts` 返回同一对象） |
| 2 | 精确重复正确去除 | `TestExactDedup.*`（含全同行、索引映射、不修改输入） |
| 3 | 随机筛选可复现 | `TestRandom.test_reproducible` |
| 4 | 随机不产生重复索引 | `TestRandom.test_no_duplicate_indices_and_sorted` |
| 5 | 原始余弦正确 | `TestCosine.test_raw_cosine_matches_manual` |
| 6 | 中心化余弦正确 | `TestCosine.test_centered_cosine_matches_manual` |
| 7 | 阈值边界 | `TestDedupThreshold.*`（cos=1 且 τ=1 → 丢弃；τ=1.0001 → 保留；τ=0 时正交对丢弃） |
| 8 | FL 覆盖逐步增加 | `TestFacilityLocation.test_gains_monotone_and_cumulative` |
| 9 | FL 不重复选择 | `TestFacilityLocation.test_no_repeat_selection` |
| 10 | 保留全部与输入一致 | `TestRandom.test_keep_all_is_identity`、`TestFacilityLocation.test_keep_all_returns_all_indices` |
| 11 | 零范数无 NaN/Inf | `TestDegenerateNorms.*`（含"所有向量相同 → 中心化全零"） |
| 12 | 非法参数异常 | `TestInvalidArguments.*`（11 种情形） |
| 13 | 不修改输入矩阵 | `TestNoMutation.test_all_methods_leave_input_untouched`（六种方法逐一比对） |
| 14 | 输出索引指向原始向量 | `TestDedupThreshold.test_centered_uses_centered_for_decision_but_original_for_output` |
| 15 | 稳定复现 | `TestFacilityLocation.test_deterministic` + 随机复现 |
| + | 比例换算规则 | `TestRatioRule.test_round_half_up_then_clip` |
| + | 对角线与重复对 | `TestCosine.test_offdiagonal_stats_exclude_diagonal_and_duplicates` |
| + | Hungarian ACC 与暴力枚举一致 | `TestHungarianAccEquivalence.test_matches_bruteforce`（20 组随机混淆矩阵，k=3） |

---

## 3. [真实缓存] 文本基分析

```powershell
D:\anaconda3\python.exe tools\analyze_text_basis.py
```

输出（`experiment_results/improvement/analysis/`）：

| 文件 | 内容 |
|---|---|
| `text_basis_stats.csv` | 长表：criterion / pool / metric / value |
| `text_basis_stats.json` | 嵌套结构 + 重复组明细 + 阈值列表 |
| `threshold_sweep.csv` | 每个条件 × 池 × 方法 × τ 的保留数量 |

`pool` 取 `original` 与 `exact_dedup` 两个值，两套统计独立计算（中心化统计的均值向量在各池上重新求）。

关键结果（original 池）：

| 条件 | n | 精确重复 | 范数均值 | raw cos 均值±std | centered cos 均值±std |
|---|---:|---:|---:|---:|---:|
| color | 108 | 6 | 1.0000 | 0.8403 ± 0.0391 | −0.0090 ± 0.1650 |
| shape | 318 | 23 | 1.0000 | 0.8636 ± 0.0387 | −0.0023 ± 0.1238 |
| texture | 80 | 1 | 1.0000 | 0.9002 ± 0.0278 | −0.0118 ± 0.1400 |
| count | 60 | 0 | 1.0000 | 0.9400 ± 0.0216 | −0.0151 ± 0.2322 |

`exact_dedup` 池的行范数仍 ≈1、余弦统计与 original 池差异 < 0.002（去重只删完全相同的行），
唯一的可见变化是 raw 余弦最大值从 1.0 降到 0.9748/0.9939/0.9865/0.9952（不再有完全相同的对）。

详细的阈值扫描表见 `DESIGN.md` §2.2。

---

## 4. [冒烟] 六种方法真实筛选 + 下游任务

参数选择：`τ = 0.95`；容量法 `k = 84`（取 `cosine_dedup` 在 τ=0.95 时的实际保留数，构造同维度对照）；
评测种子 0–2（3 个），聚类 + 10-shot；条件 color。

```powershell
$py = "D:\anaconda3\python.exe"
& $py tools\run_selection_eval.py --criteria color --methods off exact_dedup `
    --tasks cluster fewshot --num-seeds 3 --shots 10 --tag smoke_dedup
& $py tools\run_selection_eval.py --criteria color --methods cosine_dedup centered_dedup `
    --threshold 0.95 --tasks cluster fewshot --num-seeds 3 --shots 10 --tag smoke_tau095
& $py tools\run_selection_eval.py --criteria color --methods random semantic_repr `
    --keep-count 84 --tasks cluster fewshot --num-seeds 3 --shots 10 --tag smoke_k84
```

结果（均值，3 seed）：

| 方法 | 保留数 | 聚类 NMI | 聚类 ACC | 聚类 ARI | 10-shot ACC |
|---|---:|---:|---:|---:|---:|
| off | 108 | 88.720 | 89.086 | 82.692 | 92.963 |
| exact_dedup | 102 | 87.624 | 85.130 | 79.635 | 92.848 |
| centered_dedup (τ=0.95) | 102 | 87.624 | 85.130 | 79.635 | 92.848 |
| cosine_dedup (τ=0.95) | 84 | 87.319 | 84.588 | 79.295 | 92.679 |
| random (k=84) | 84 | 87.416 | 86.988 | 79.805 | 92.752 |
| semantic_repr (k=84, raw) | 84 | 88.292 | 88.415 | 82.091 | 92.561 |

**这些数字不能用来判断方法优劣**：只有 3 个评测种子，聚类 ACC 的标准差在
2.5–9.9 之间（`cosine_dedup` 的 ACC std 高达 9.86），种子间波动远大于方法间差异。
本表的唯一用途是证明整条流程（筛选 → 表征 → 聚类/分类 → 指标）可运行、输出可落盘。

两条可核对的一致性（[事实]）：

1. `centered_dedup(τ=0.95)` 与 `exact_dedup` 的指标**完全相同**，因为该 τ 下中心化只删掉了
   那 6 个精确重复项，两者给出的索引集合相同（`smoke_tau095_selection.json` 与
   `smoke_dedup_selection.json` 的 `indices` 一致）。这说明两条代码路径没有各自漂移。
2. `random(k=84)` 与 `cosine_dedup(τ=0.95)` 的保留数都是 84，**同维度随机对照组可以正常构建**。

### 4.1 四条件 off 冒烟（3 seed）

```powershell
& $py tools\run_selection_eval.py --criteria color shape texture count --methods off `
    --tasks cluster fewshot --num-seeds 3 --shots 10 --with-origin --tag smoke_off_all
```

| 条件 | CLIP NMI / ACC / ARI | CRL NMI / ACC / ARI | CRL 10-shot |
|---|---|---:|---:|
| color | 0.957 / 12.427 / 0.371 | 88.720 / 89.086 / 82.692 | 92.963 |
| shape | 73.979 / 74.798 / 64.724 | 79.544 / 86.415 / 74.580 | 91.727 |
| texture | 1.302 / 13.338 / 0.533 | 11.016 / 25.857 / 6.719 | 46.378 |
| count | 9.225 / 18.928 / 5.715 | 25.348 / 26.693 / 12.614 | 31.962 |

### 4.2 无效配置的显式标记（[事实]）

```powershell
& $py tools\run_selection_eval.py --criteria count --methods cosine_dedup `
    --threshold 0.90 --tasks fewshot --num-seeds 1 --tag smoke_invalid
```

`count` 在 τ=0.90 下只保留 1 条文本，`R` 的形状是 `(10531, 1)`，逐行 std 无定义。
程序输出 `fewshot SKIPPED: n_selected < 2 -> row-wise std undefined`，
`smoke_invalid_runs.csv` 中该行 `status=invalid_norm_undefined`，指标列留空。
**没有为了让流程跑通而修改原始归一化规则。**

### 4.3 六方法一次跑通（参数分流校验）

正式用的时候会把 `--threshold` 和 `--keep-count` 同时写在一条命令里，
由评测入口按方法分流（去冗余方法只收 `threshold`，容量方法只收 `keep_count`）。
本轮验证了这条组合路径：

```powershell
& $py tools\run_selection_eval.py --criteria color `
    --methods off exact_dedup random cosine_dedup centered_dedup semantic_repr `
    --threshold 0.95 --keep-count 84 --tasks cluster --num-seeds 1 --tag smoke_all6
```

| 方法 | 保留数 | NMI | ACC | ARI |
|---|---:|---:|---:|---:|
| off | 108 | 88.53 | 90.87 | 83.06 |
| exact_dedup | 102 | 87.55 | 82.68 | 78.60 |
| random (k=84) | 84 | 87.86 | 89.82 | 81.48 |
| cosine_dedup (τ=0.95) | 84 | 89.00 | 91.51 | 84.23 |
| centered_dedup (τ=0.95) | 102 | 87.55 | 82.68 | 78.60 |
| semantic_repr (k=84) | 84 | 88.81 | 91.32 | 83.95 |

`smoke_all6_selection.json` 里逐方法检查了参数分流：
`off` / `exact_dedup` 的 `threshold` 与 `keep_count` 均为 `null`，
`random` / `semantic_repr` 的 `keep_count=84`、`threshold=null`，
两个 dedup 的 `threshold=0.95`、`keep_count=null` —— 没有把不相关参数悄悄塞进方法。

**注意**：这一列是**单种子**。`cosine_dedup` 在这里 NMI 89.00 > `off` 88.53，
但同一方法 3 seed 的均值是 87.32 < 88.72（§4 表）。同一个配置在种子间的翻转，
正好说明**单点数字不能当结论**，也说明正式实验必须跑满种子并报标准差。

---

## 5. [基线复现] 评测入口与原始脚本的等价性

### 5.1 munkres → scipy 的等价性

原始 `utils/evaluation.py` 用 `Munkres` 求解混淆矩阵的最优一一匹配；
本实现用 `scipy.optimize.linear_sum_assignment(-confusion)`，即最大化对角线之和，ACC = 最优匹配命中数 / 样本数。

- 逻辑等价性：单元测试 `TestHungarianAccEquivalence` 用暴力枚举全部置换（k=3）对 20 组随机混淆矩阵验证，完全一致（误差 < 1e-12）。
- 数值等价性：见 §5.2，四个条件 20-seed 的 ACC 与基线文档一致到 0.02 以内。

### 5.2 20 seed 复现（聚类 + few-shot）

```powershell
& $py tools\run_selection_eval.py --criteria color shape texture count --methods off `
    --tasks cluster --num-seeds 20 --with-origin --tag off_cluster20
& $py tools\run_selection_eval.py --criteria color --methods off `
    --tasks fewshot --num-seeds 20 --shots 1 5 10 --tag off_fewshot20
```

| 条件 | 方法 | NMI | ACC | ARI | 文档值 | 判定 |
|---|---|---:|---:|---:|---|---|
| color | CLIP | 0.687 | 12.135 | 0.213 | 0.69 / 12.14 / 0.21 | 一致 |
| color | CLIP+CRL | 88.182 | 87.413 | 81.267 | 88.18 / 87.41 / 81.27 | **逐位一致** |
| shape | CLIP | 74.604 | 74.367 | 65.204 | 74.59 / 74.35 / 65.18 | 一致 |
| shape | CLIP+CRL | 78.585 | 82.427 | 71.958 | 78.58 / 82.43 / 71.96 | **逐位一致** |
| texture | CLIP | 1.142 | 13.150 | 0.433 | 1.14 / 13.15 / 0.43 | 一致 |
| texture | CLIP+CRL | 10.789 | 25.344 | 6.348 | 10.62 / 25.14 / 6.29 | **偏差 0.17 / 0.20 / 0.06** |
| count | CLIP | 9.411 | 18.897 | 5.673 | 9.42 / 18.90 / 5.68 | 一致 |
| count | CLIP+CRL | 25.748 | 26.417 | 12.659 | 25.75 / 26.42 / 12.66 | **逐位一致** |

color 条件 few-shot（20 seed）：

| shots | 本实现 | 文档值 |
|---|---:|---:|
| 1 | 65.715 | 65.71 |
| 5 | 89.131 | 89.13 |
| 10 | 93.216 | 93.21 |

结论：**评测入口与原始脚本等价**。8 组聚类里 6 组逐位一致、1 组在舍入范围内，
唯一的偏差是 texture 的 CRL 聚类（原因见 §6.2）。

---

## 6. 异常与处理记录

### 6.1 [已修复] origin 参考线误用了 CRL 的归一化

第一次跑 `smoke_off` 时，`clip_origin`（原始 512 维 CLIP 特征）的 10-shot 准确率是 **86.12**，
而基线文档是 69.99，差得离谱。排查发现：评测函数对"原始特征参考线"也套用了
`linear_probe.py` 的"全局减均值 + 行 std"归一化，而原始脚本对 raw 特征这一步是**跳过的**
（`linear_probe.py` L77–84 直接用 `img_features`）。

修复：`eval_clustering/eval_fewshot` 增加 `normalize` 开关，origin 路径传 `False`。
修复后 origin 的 10-shot 为 **70.81**（3 seed），与文档 69.99（20 seed）及其波动范围一致；
20 seed 聚类 NMI 0.687 也与文档 0.69 对上（§5.2 表）。

这条记录说明：把"归一化"当成无差别预处理会直接污染对照线，这也是后续所有对比必须
分别报"聚类分支"和"few-shot 分支"的原因。

### 6.2 texture 的 CRL 聚类偏差

本机 sklearn 1.7.2 / numpy 2.3.5 下 texture 的 CRL 聚类为 10.789 / 25.344 / 6.348，
文档（sklearn 1.5.2 / numpy 1.26.4）为 10.62 / 25.14 / 6.29。其余 7 组一致。
texture 本身 CRL 质量最差（NMI≈11），KMeans 划分对初始化实现的微小差异最敏感，
属于版本差异导致的正常漂移。

处理：不修改任何代码去"凑"文档数字；在 `PROGRESS.md` 记录为**正式实验前必须解决的问题**
（同环境重跑基线，或钉版本）。

### 6.3 边界路径的覆盖情况

本轮在真实缓存上补跑了两条容易被忽略的分支：

| 分支 | 命令要点 | 结果 |
|---|---|---|
| `--keep-ratio` | color / `random` / 0.3 / 1 seed / 5-shot | 108 → 32（实际比例 0.296，符合 `floor(0.3·108+0.5)=32`） |
| `semantic_repr` + `centered` | color / `keep-count 16` / 1 seed / 聚类 | 108 → 16，聚类 NMI 88.17 |

仍未覆盖：shape / texture / count 上的六方法冒烟（本轮只有 color）。

---

## 7. 初步观察（**不构成结论**）

以下都是 3 seed 的单点现象，标准误远大于差异，写在这里只是给下一阶段指路：

1. color 条件下，`exact_dedup`（108→102）聚类 NMI 掉了约 1.1，ACC 掉了约 4.0；
   但只有 3 个种子，且 ACC 的种子间标准差本来就有 4.1，无法判断是"删重复伤信息"还是噪声。
2. `semantic_repr(k=84)` 的聚类均值（NMI 88.29 / ACC 88.42）略高于同维度 `random(k=84)`
   （87.42 / 86.99），差 0.9 / 1.4 个点；3 seed 下不足以称之为效应。
3. 所有方法的 10-shot 准确率都挤在 92.5–93.0 之间，说明 color 的 10-shot 已经接近饱和，
   这个指标对文本基筛选**几乎没有区分度**；若要观察差异，应优先看 1-shot / 5-shot。
4. `centered_dedup` 在 τ=0.95 处退化成精确去重，说明"中心化 + 固定阈值"在本数据上
   基本不起作用 —— 阈值必须移到 0.80–0.90 才有动作，这为自适应阈值提供了区间依据，
   但也提醒：**不要把"没删东西"误读成"方法无效"**。

---

## 8. 本轮产出文件

代码（新增，未提交）：

```
Clustering & Few-shot/text_selection/{__init__,config,similarity,selectors}.py
Clustering & Few-shot/tools/{analyze_text_basis,run_selection_eval}.py
Clustering & Few-shot/tests/test_text_selection.py
research/{DESIGN,EXPERIMENTS,PROGRESS}.md
```

实验输出（新增，未提交，位于仓库内但不在本轮交付清单中）：

```
experiment_results/improvement/analysis/text_basis_stats.{csv,json}
experiment_results/improvement/analysis/threshold_sweep.csv
experiment_results/improvement/eval/off_cluster20_{runs,summary,selection}.csv/json
experiment_results/improvement/eval/off_fewshot20_*
experiment_results/improvement/eval/smoke_off_*
experiment_results/improvement/eval/smoke_dedup_*
experiment_results/improvement/eval/smoke_tau095_*
experiment_results/improvement/eval/smoke_k84_*
experiment_results/improvement/eval/smoke_off_all_*
experiment_results/improvement/eval/smoke_invalid_*
experiment_results/improvement/eval/smoke_ratio_*
experiment_results/improvement/eval/smoke_centered_*
```

> `.gitignore` 只忽略 `*.log`（并放行 `experiment_results/baseline/**/*.log`）；
> CSV/JSON 不受影响。这些输出目前是未跟踪文件，是否入库由后续评审决定。

---
---

# V1.1：框架修正与探索性实验

> 本段所有实验都在**同一环境**：Python 3.13.9 / numpy 2.3.5 / scipy 1.16.3 / sklearn 1.7.2 /
> torch 2.15.0+cpu / CPU / `OMP_NUM_THREADS=8`。
> 评测种子 0/1/2，筛选择子 0–4（仅 `random`）。
> **探索性实验，不作为任何"改进有效"的依据。**

## 9. 框架修正

### 9.1 数值对齐：numpy float32 → torch float32

改动：`build_representation` / `normalize_for_clustering` / `normalize_for_fewshot`
全部改为 torch 实现，保留 `torch.std` 的 `unbiased=True` 默认值；origin 参考线仍不做归一化。

同一缓存、同一台机器上的逐层差异（`artifacts/diff_torch_numpy.py`）：

| 条件 | R 最大绝对误差 | 聚类归一化 | Few-shot 归一化 | argmax 一致率 |
|---|---:|---:|---:|---:|
| color | **0.0** | 1.49e-08 | 1.91e-06 | 100% |
| shape | **0.0** | 2.24e-08 | 4.29e-06 | 100% |
| texture | **0.0** | 2.98e-08 | 4.77e-07 | 100% |
| count | **0.0** | 2.98e-08 | 9.54e-07 | 100% |

本机的 catmatmul 在 torch 与 numpy 之间逐位相同；差异只来自归一化的归约顺序。
（审查提到的 2e-7 量级差异在本机未复现，说明它与 BLAS/CPU 实现有关，但量级一致。）

**修正前后的 20-seed 评测结果**（同一缓存、同一评测种子）：

| 条件 | 指标 | numpy（V1.0） | torch（V1.1） | 差异 |
|---|---|---:|---:|---:|
| color | NMI | 88.1819 | 88.1550 | −0.027 |
| color | ACC | 87.4134 | 87.6840 | +0.271 |
| color | ARI | 81.2673 | 81.3254 | +0.058 |
| shape | NMI / ACC / ARI | 78.5848 / 82.4271 / 71.9575 | 78.5848 / 82.4271 / 71.9575 | 0 |
| texture | NMI / ACC / ARI | 10.7888 / 25.3437 / 6.3475 | 10.7888 / 25.3437 / 6.3475 | 0 |
| count | NMI / ACC / ARI | 25.7476 / 26.4168 / 12.6591 | 25.7476 / 26.4168 / 12.6591 | 0 |
| color | 1/5/10-shot | 65.7148 / 89.1313 / 93.2164 | 65.7114 / 89.1289 / 93.2173 | ≤0.003 |

只有 color 的聚类因为 KMeans 局部最优翻转发生了变化（3 个评测种子中的 1 个换了划分），
其余条件逐位不变。**结论：对齐没有引入回归，且四个条件中三个完全不受影响。**

### 9.2 texture 偏差的对照诊断（不能直接归因 sklearn）

现象：同环境 texture CRL 聚类 NMI = 10.7888，`docs/reproduction.md` 记录 10.62，差 0.17。

做了三项对照：

**(a) 与基线日志逐种子对照**（`experiment_results/baseline/clustering/texture_clustering_baseline.log`）

20 个种子里 **16 个逐位一致**（例如 seed0 11.65/26.06/7.39、seed1 10.26/25.82/6.30），
只有 seed 6/11/14/15 不同：

| seed | 基线日志 NMI | 本机 NMI |
|---|---:|---:|
| 6 | 10.17 | 11.39 |
| 11 | 10.07 | 10.71 |
| 14 | 9.63 | 10.58 |
| 15 | 9.81 | 10.35 |

**(b) 线程数对照**（`v1_1/baseline/thread_sensitivity/`）

| 配置 | 均值 NMI | 说明 |
|---|---:|---|
| OMP=8 | 10.7888 | 默认 |
| OMP=1（MKL 也 1） | 10.7305 | 仍不是 10.62；且 seed 7 从 12.44 变成 11.27 |

线程数会改变个别种子的局部最优，但**不能解释**0.17 的均值差。

**(c) 扰动敏感性**（`artifacts/perturbation_diag.py`，对归一化后的 R 乘 `(1+ε·N(0,1))`）

| ε | 均值 NMI | 相对无扰动翻转的种子数 |
|---|---:|---:|
| 0 | 10.7888 | 0/20 |
| 1e-8 | 10.7888 | 0/20 |
| **1e-7** | **10.6845** | **4/20**（seed 0,7,10,14） |
| 1e-6 | 10.7852 | 12/20 |

`1e-7` 的相对扰动就能让 4 个种子换划分，并把均值拉到 10.68 —— 与"基线在 CUDA 上做 matmul、
本机在 CPU 上做"产生的数值差异是同一量级。

**结论**：0.17 的差距**不是流程写错**，16/20 逐位一致已经排除了逻辑差异；
在 1e-7 量级上它完全可由数值路径差异解释。但 sklearn 1.5.2 没有 Python 3.13 的 wheel，
本机无法直接复核，因此**"sklearn 版本"这一项仍标记为未排除，不做确定性归因**。
正式对照一律使用本机重算的 20-seed 基线（§10）。

### 9.3 参数与输出修正

| 问题 | 修正 | 对应测试 |
|---|---|---|
| `summary()` 被 `params` 覆盖 `keep_ratio` | 派生量最后写入，优先 | `test_summary_keep_ratio_not_overridden_by_params` |
| threshold 未限幅 | 限制在 [-1,1] | `test_threshold_range_limited_to_cosine_domain` |
| `selection_seed` 被 `int()` 截断 | 必须是 `int`/`np.integer` 且 ≥0 | `test_selection_seed_must_be_non_negative_int` |
| 未记录实际相似度口径 | `effective_similarity_mode` 写入 params 与 diagnostics | `test_effective_similarity_mode_recorded` |
| CSV 缺配置字段 | 增加 experiment_id / threshold / similarity_mode / selection_seed / keep_count / keep_ratio / compress_ratio | 由落盘文件人工核对 |
| 失败状态一刀切 | ok / invalid_norm_config / invalid_params / algorithm_error | 由运行日志核对 |
| 聚类退化无记录 | `cluster_n_found` + warning（实测 A/B 全部 10/10，无退化） | 由 CSV 核对 |
| 输出可能被覆盖 | 默认拒绝覆盖，需 `--overwrite` | 由 batch 脚本首次运行核对 |

测试：**51/51 通过**（原 38 项 + 新增 13 项，覆盖上述修正与 torch 对齐）。

---

## 10. 同环境 20-seed 基线（直接对照线）

```powershell
cd "E:\WorkProjects\人工智能\SBO-CRL\Clustering & Few-shot"
$env:OMP_NUM_THREADS="8"
D:\anaconda3\python.exe tools\run_selection_eval.py \
  --criteria color shape texture count --methods off \
  --tasks cluster fewshot --num-seeds 20 --shots 1 5 10 --with-origin \
  --out-dir ..\experiment_results\improvement\v1_1\baseline --tag baseline20
```

耗时 102.6 s。结果（`baseline20_summary.csv`）：

| 条件 | 方法 | NMI | ACC | ARI | 1-shot | 5-shot | 10-shot | 文档值（聚类） |
|---|---|---:|---:|---:|---:|---:|---:|---|
| color | CLIP 原始 | 0.687 | 12.135 | 0.213 | 26.853 | 57.326 | 69.993 | 0.69 / 12.14 / 0.21 |
| color | CLIP+CRL | 88.155 | 87.684 | 81.325 | 65.711 | 89.129 | 93.217 | 88.18 / 87.41 / 81.27 |
| shape | CLIP 原始 | 74.604 | 74.367 | 65.204 | 58.168 | 83.173 | 89.476 | 74.59 / 74.35 / 65.18 |
| shape | CLIP+CRL | 78.585 | 82.427 | 71.958 | 58.728 | 86.612 | 92.292 | 78.58 / 82.43 / 71.96 |
| texture | CLIP 原始 | 1.142 | 13.150 | 0.433 | 17.451 | 29.395 | 36.311 | 1.14 / 13.15 / 0.43 |
| texture | CLIP+CRL | 10.789 | 25.344 | 6.348 | 18.754 | 35.536 | 45.525 | **10.62 / 25.14 / 6.29** |
| count | CLIP 原始 | 9.411 | 18.897 | 5.673 | 17.501 | 23.428 | 25.454 | 9.42 / 18.90 / 5.68 |
| count | CLIP+CRL | 25.748 | 26.417 | 12.659 | 23.374 | 29.585 | 32.410 | 25.75 / 26.42 / 12.66 |

除 texture 聚类（§9.2 已诊断）外，其余全部与文档一致到 0.01。
**这条线就是后续一切对照的基准，不再引用文档数字。**

---

## 11. 实验 A：基线与基础方法（3 seed）

```powershell
D:\anaconda3\python.exe tools\run_v1_1_experiments.py --stage a
```

输出：`experiment_results/improvement/v1_1/exploratory/A_{runs,summary,summary_pooled}.csv`
（672 行，全部 `status=ok`，没有退化聚类）。

| 条件 | 方法 | k | 压缩比 | NMI | ACC | ARI | 1/5/10-shot |
|---|---|---:|---:|---:|---:|---:|---|
| color | off | 108 | 1.000 | 88.72 | 89.09 | 82.69 | 62.93 / 88.14 / 92.96 |
| color | exact_dedup | 102 | 0.944 | 87.62 | 85.13 | 79.63 | 62.67 / 87.98 / 92.86 |
| color | cosine_dedup τ=0.95 | 84 | 0.778 | 87.32 | 84.59 | 79.30 | 61.27 / 87.80 / 92.68 |
| color | random 对照 (k=84) | 84 | 0.778 | **87.71** | **86.12** | **80.08** | 62.67 / 88.21 / 92.93 |
| color | centered_dedup τ=0.95 | 102 | 0.944 | 87.62 | 85.13 | 79.63 | 62.67 / 87.98 / 92.86 |
| color | random 对照 (k=102) | 102 | 0.944 | **87.55** | **86.46** | **80.11** | 62.96 / 87.98 / 92.81 |
| shape | off | 318 | 1.000 | 79.54 | 86.41 | 74.58 | 56.05 / 85.81 / 91.72 |
| shape | exact_dedup | 295 | 0.928 | 78.36 | 82.89 | 72.44 | 55.63 / 85.68 / 91.78 |
| shape | cosine_dedup τ=0.95 | 210 | 0.660 | 76.71 | 80.18 | 69.18 | 55.42 / 85.65 / 92.07 |
| shape | random 对照 (k=210) | 210 | 0.660 | **77.77** | **81.18** | **70.49** | 55.61 / 85.54 / 91.51 |
| shape | centered_dedup τ=0.95 | 294 | 0.925 | 77.99 | 79.06 | 70.23 | 55.63 / 85.67 / 91.76 |
| shape | random 对照 (k=294) | 294 | 0.925 | **78.35** | **82.83** | **72.04** | 55.81 / 85.67 / 91.66 |
| texture | off | 80 | 1.000 | 11.02 | 25.86 | 6.72 | 19.71 / 36.76 / 46.36 |
| texture | exact_dedup | 79 | 0.988 | 10.72 | 24.76 | 6.16 | 19.72 / 36.69 / 46.39 |
| texture | cosine_dedup τ=0.95 | 54 | 0.675 | 8.55 | 22.92 | 4.84 | 20.20 / 36.37 / 45.18 |
| texture | random 对照 (k=54) | 54 | 0.675 | **10.90** | **25.00** | **6.45** | 19.49 / 35.71 / 44.91 |
| texture | centered_dedup τ=0.95 | 79 | 0.988 | 10.72 | 24.76 | 6.16 | 19.72 / 36.69 / 46.39 |
| texture | random 对照 (k=79) | 79 | 0.988 | **10.81** | **25.03** | **6.41** | 19.76 / 36.80 / 46.42 |
| count | off | 60 | 1.000 | 25.35 | 26.69 | 12.61 | 21.31 / 28.67 / 31.97 |
| count | exact_dedup | 60 | 1.000 | 25.35 | 26.69 | 12.61 | 21.31 / 28.67 / 31.97 |
| count | cosine_dedup τ=0.95 | 11 | 0.183 | 19.67 | 22.51 | 8.86 | 20.44 / 26.30 / 29.13 |
| count | random 对照 (k=11) | 11 | 0.183 | **22.74** | **25.84** | **11.21** | 20.63 / 28.70 / 30.97 |
| count | centered_dedup τ=0.95 | 60 | 1.000 | 25.35 | 26.69 | 12.61 | 21.31 / 28.67 / 31.97 |
| count | random 对照 (k=60) | 60 | 1.000 | **25.35** | **26.69** | **12.61** | 21.31 / 28.67 / 31.97 |

三层一致性校验（都成立，说明流程没串味）：

1. `count` 的 `exact_dedup` / `centered_dedup` / `random(k=60)` 与 `off` **四项指标完全相同** ——
   该条件没有重复向量，τ=0.95 也删不掉任何东西，随机抽满 60 条就是全集。
2. `texture` 的 `centered_dedup` 与 `exact_dedup` 相同 —— 中心化后最大余弦 < 0.95，只删掉 1 条重复。
3. `shape` 的 `centered_dedup`（294）与 `exact_dedup`（295）差 1 条，因为 τ=0.95 在中心化空间多删了 1 条。

**观察（3 seed，不作为结论）**：四种条件下，**没有一个去冗余方法在匹配 k 的随机对照之上**。
color 上 `exact_dedup` 与随机几乎打平（87.62 vs 87.55 NMI，85.13 vs 86.46 ACC，随机反而更高）；
texture 上 `cosine_dedup` 明显低于随机（8.55 vs 10.90）；count 上 `cosine_dedup` 低于随机（19.67 vs 22.74）；
shape 上 `cosine_dedup` 低于随机（76.71 vs 77.77）。
这说明此前看到的"去冗余后指标变化"主要是**压缩本身**带来的，而不是"删掉了正确的冗余"。

> **V2.0 复核后的更正（2026-12-10）**：上面初稿曾写"shape 上 exact_dedup 与随机打平（78.36 vs 78.35）"，
> 这是**错配**。78.35 来自 `random(k=294)`，而 `exact_dedup` 保留的是 **295** 条；
> 294 是 `centered_dedup(τ=0.95)` 的保留数（它在中心化空间多删了索引 273）。
> V1.1 的 A 阶段只跑了 `random@294`，没有 `random@295`，因此两者不构成同维度对照。
> V2.0 补跑了 `random@295`（5 个筛选择子，见 `v2_0/diagnostics/shape_matched_random.csv`）：
> 正确配对后，`exact_dedup(295)` 为 NMI 78.36 / ACC 82.89 / ARI 72.44，
> `random@295` 为 NMI 78.84 / ACC 84.40 / ARI 73.10（15 次运行），
> 10-shot 为 91.78 vs 91.67。也就是说**随机对照在聚类上反而更好**，
> 原先"打平"的说法不成立，但"去冗余没有优于同维度随机"这个结论方向不变。
> 原始 CSV 未修改，此条仅作更正说明。

---

## 12. 实验 B：同维度代表性筛选（3 seed，5 个筛选择子）

```powershell
D:\anaconda3\python.exe tools\run_v1_1_experiments.py --stage b
```

输出：`B_{runs,summary,summary_pooled}.csv`（1008 行，全部 `status=ok`）。
同一条件、同一比例下，`random` / `semantic_repr(raw)` / `semantic_repr(centered)` 的
`keep_count` **完全一致**（由 `ratio_to_count` 统一生成）：

| 比例 | color | shape | texture | count |
|---|---:|---:|---:|---:|
| 25% | 27 | 80 | 20 | 15 |
| 50% | 54 | 159 | 40 | 30 |
| 75% | 81 | 239 | 60 | 45 |

聚类 NMI（random 为 5 个筛选择子的均值 ± 标准差；semantic 为单次筛选、3 个评测种子的波动）：

| 条件 | 比例 | random | semantic(raw) | semantic(centered) |
|---|---:|---:|---:|---:|
| color | 25% | 84.73 ± 1.56 | 82.12 ± 1.55 | **86.52 ± 2.99** |
| color | 50% | 86.81 ± 1.37 | **86.83 ± 1.97** | 84.87 ± 2.29 |
| color | 75% | **87.90 ± 1.83** | 86.94 ± 1.44 | 87.68 ± 1.63 |
| shape | 25% | 76.29 ± 2.44 | **77.80 ± 0.28** | 77.33 ± 0.92 |
| shape | 50% | **78.56 ± 1.74** | 78.30 ± 0.26 | 76.80 ± 1.86 |
| shape | 75% | 78.53 ± 1.63 | 77.29 ± 2.28 | **78.53 ± 0.62** |
| texture | 25% | 10.44 ± 1.15 | **13.18 ± 0.34** | 10.90 ± 0.46 |
| texture | 50% | 10.87 ± 2.14 | 8.93 ± 0.46 | **11.87 ± 0.12** |
| texture | 75% | 10.21 ± 0.88 | 9.32 ± 0.30 | **11.22 ± 0.61** |
| count | 25% | **23.32 ± 0.45** | 20.53 ± 0.83 | 22.53 ± 0.37 |
| count | 50% | 23.67 ± 0.98 | 23.64 ± 0.45 | **25.36 ± 0.07** |
| count | 75% | 24.84 ± 0.90 | 23.99 ± 0.16 | **25.96 ± 0.58** |

few-shot（10-shot ACC，其余 shot 见 CSV）：

| 条件 | 比例 | random | semantic(raw) | semantic(centered) |
|---|---:|---:|---:|---:|
| color | 25/50/75% | 91.13 / 92.03 / 92.81 | 91.13 / 92.05 / 92.59 | 91.75 / 92.75 / 92.58 |
| shape | 25/50/75% | 90.73 / 91.20 / 91.56 | 90.34 / 91.81 / 91.94 | 89.71 / 91.75 / 92.01 |
| texture | 25/50/75% | 36.57 / 42.08 / 44.88 | 37.61 / 42.96 / 45.80 | 37.86 / 43.27 / 45.77 |
| count | 25/50/75% | 30.67 / 31.67 / 31.71 | 30.46 / 31.90 / 31.35 | 29.85 / 32.50 / 32.26 |

**观察（探索性，不是结论）**：

1. `semantic_repr` 相对 `random` 的差值**符号会随比例翻转**：color 25% 是 +1.8（centered 更好），
   50% 变成 −1.9；shape 25% 是 +1.5（raw 更好），50% 变成 −1.8；
   texture 25% 是 +2.7（raw 更好），50% 变成 −1.9。同一个条件、同一方法，换一个保留比例就反号，
   这是"没有稳定效应"的典型特征。
2. 表格里的 ± 不能直接比较：`random` 的 std 同时包含"筛选择子 0–4 的方差"和"评测种子的方差"
   （15 次运行），`semantic_repr` 只有一个确定性的筛选结果（3 次运行）。所以
   `random ± 2.44` vs `semantic ± 0.28` **不代表 semantic 更稳**。
3. 在 texture/count 这两个最弱的条件上，centered 口径在 50% / 75% 处略高于 random（+1.0 ~ +1.7 NMI），
   但这两个条件的 NMI 绝对值只有 10–26，且只有 3 个评测种子，无法区分"效应"与"种子运气"。
4. 10-shot 几乎不随筛选变化（跨方法差 ≤ 1.5 个百分点，color 全部 ≥ 91），
   再次说明 10-shot 对文本基筛选不敏感，观察窗口应放在 1-shot / 5-shot 与低质量条件。

---

## 13. 实验 C：阈值与筛选强度（纯统计，不跑下游）

```powershell
D:\anaconda3\python.exe tools\run_v1_1_experiments.py --stage c
```

输出：`experiment_results/improvement/v1_1/similarity_analysis/C_threshold_stats.csv`

保留数量（原始余弦）：

| 条件 | n | τ=0.80 | τ=0.85 | τ=0.90 | τ=0.95 | τ=0.98 |
|---|---:|---:|---:|---:|---:|---:|
| color | 108 | 4 | 14 | 37 | 84 | 102 |
| shape | 318 | 6 | 27 | 98 | 210 | 270 |
| texture | 80 | 1 | 2 | 13 | 54 | 73 |
| count | 60 | 1 | 1 | 1 | 11 | 44 |

保留数量（中心化余弦）：

| 条件 | n | τ=0.10 | τ=0.20 | τ=0.30 | τ=0.50 | τ=0.70 | τ=0.90 | τ=0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| color | 108 | 12 | 18 | 34 | 64 | 91 | 102 | 102 |
| shape | 318 | 18 | 59 | 110 | 196 | 245 | 286 | 294 |
| texture | 80 | 12 | 23 | 45 | 63 | 73 | 79 | 79 |
| count | 60 | 8 | 13 | 23 | 33 | 50 | 58 | 60 |

覆盖统计（每个向量到保留集合的最大相似度；`coverage_min` 反映"最差被覆盖者"）：

| 条件 | 口径 | τ | 保留 | coverage_mean | coverage_min |
|---|---|---:|---:|---:|---:|
| color | raw | 0.95 | 84 | 0.9938 | 0.9545 |
| color | centered | 0.50 | 64 | 0.8660 | 0.5021 |
| shape | raw | 0.95 | 210 | 0.9912 | 0.9501 |
| shape | centered | 0.50 | 196 | 0.9028 | 0.5014 |
| texture | raw | 0.95 | 54 | 0.9883 | 0.9502 |
| texture | centered | 0.50 | 63 | 0.9326 | 0.5170 |
| count | raw | 0.95 | 11 | 0.9763 | 0.9521 |
| count | centered | 0.50 | 33 | 0.8479 | 0.5001 |

**观察**：

1. 原始余弦的 τ 在 0.90–0.98 之间才"有区分度"，但同等 τ 下不同条件的压缩量差别巨大：
   τ=0.90 时 color 保留 37/108（34%）、shape 98/318（31%）、texture 13/80（16%）、
   **count 1/60（1.7%）**。固定阈值在 count 上等于清空。
2. 中心化余弦的敏感区间在 **0.10–0.70**，τ ≥ 0.90 时基本只删精确重复（color 102、shape 286、texture 79、count 58）。
   两套口径的 τ 不在同一量纲，**不能拿同一个数值比效果**。
3. `count` 的原始余弦在 τ ∈ {0.80, 0.85, 0.90} 下**实测**都只保留 1 条。
   注意这是"当前缓存 + 当前贪心顺序"下的实测结果，**不能由 p5 = 0.9037 直接推出**：
   该条件确实有 67/1770 对余弦低于 0.90（最小 0.8687），是贪心顺序（先保留第 0 条，
   其余与它的相似度全部 ≥ 0.90）导致后续全部被删。同样的分布换一个排列顺序，结果可能不同。
4. 在本轮统计中，保留量越少则 coverage_min 越低（这是实测相关，不是逻辑必然）；
   真正的问题是"损失的是不是判别性信息"，本轮无法回答。

---

## 14. 时间与压缩比

单次运行耗时（同一台机器、CPU、`OMP_NUM_THREADS=8`，A 阶段 `cluster` 行）：

| 条件 | 方法 | 筛选耗时 | 表征耗时 | 单次 KMeans |
|---|---|---:|---:|---:|
| color | off | 0.80 ms | 31.97 ms | 205.70 ms |
| color | exact_dedup | 8.01 ms | 11.48 ms | 108.28 ms |
| shape | off | 1.26 ms | 23.29 ms | 436.26 ms |
| shape | cosine_dedup | 13.47 ms | 20.75 ms | 250.42 ms |
| texture | off | 0.17 ms | 6.08 ms | 110.64 ms |
| count | off | 0.15 ms | 5.89 ms | 105.86 ms |

A/B 全部运行的中位数：筛选 0.65 / 0.78 ms（最大 95.8 ms，出现在 shape 的 `semantic_repr`），
表征 7.4 / 4.8 ms（最大 33.1 ms），下游单次 68 / 50 ms（最大 436 ms）。
**筛选本身的成本可以忽略，真正的成本在 KMeans 与 LogReg。**

压缩比（τ=0.95 的阈值方法）：color 0.778、shape 0.660、texture 0.675、count 0.183。
固定容量方法按 25/50/75% 分别为 0.25/0.50/0.75。

> CPU 时间只能用于同环境相对比较，不能外推 GPU 加速比。

---

## 15. 观察与失败记录

### 15.1 观察（全部为探索性，**不构成结论**）

1. **去冗余没有超过同维度随机对照**（实验 A）。四种条件下 `exact_dedup` 与 `random(同 k)` 打平或略低，
   `cosine_dedup` 在 shape / texture / count 上低于随机。唯一大差距（count 19.67 vs 22.74）
   的方向仍然是"随机更好"。
2. **`centered_dedup` 在 τ=0.95 基本退化为精确去重**（color/shape/texture/count 分别少删 0/1/0/0 条）。
   要在中心化空间真正筛，τ 必须降到 0.3–0.7（实验 C）。
3. **代表性与随机筛选的差值随保留比例反号**（实验 B），没有呈现一致方向。
4. **Color 与 Shape 的 10-shot 已饱和**（≥ 91%）；texture/count 只有 36–46% 且跨方法差 ≤ 1.5。
   若要观察文本基筛选的作用，1-shot / 5-shot 与 texture/count 更合适。
5. **压缩本身有代价**：从 100% 降到 25% 时，color NMI 88.72→84.73、shape 79.54→76.29、
   texture 11.02→10.44、count 25.35→23.32（均为 random 均值）。低质量条件对压缩更敏感。

### 15.2 失败与异常

| 事件 | 处理 |
|---|---|
| 第一次跑 origin 参考线（V1.0）时误用 CRL 归一化，10-shot 86.12 vs 文档 69.99 | V1.0 已修；V1.1 保持 `normalize=False`，复现 69.99 |
| texture 与文档差 0.17 NMI | 三项对照后判定为 1e-7 量级数值路径差异，sklearn 版本未排除（§9.2） |
| 汇总脚本第一版把聚类 ACC 与 few-shot ACC 混在一起平均，color off 的聚类 ACC 显示为 83.28 | 发现后按 `task=cluster` 过滤重算，正确值 89.09；原始 CSV 未受影响 |
| 实验 A/B 中 `n_selected < 2` 的无效归一化配置 | **本轮没有触发**（最小 k=11）；V1.0 已用 count τ=0.90 验证过该分支会标记 `invalid_norm_config` |
| 聚类退化（实际簇数 < 10） | 本轮 1680 行全部 `cluster_n_found=10`，无 warning |

---

## 16. V1.1 输出文件

```
experiment_results/improvement/v1_1/
├── protocol_v1_1.json
├── baseline/
│   ├── baseline20_{runs,summary,config}.csv/json
│   ├── baseline20.log
│   └── thread_sensitivity/t1_*
├── exploratory/
│   ├── A_{runs,summary,summary_pooled}.csv
│   ├── B_{runs,summary,summary_pooled}.csv
│   └── run_all.log
└── similarity_analysis/
    └── C_threshold_stats.csv
```

---
---

# V2.0：ARRS（自适应冗余约束代表性筛选）

> 环境与 V1.1 完全相同（Python 3.13.9 / numpy 2.3.5 / sklearn 1.7.2 / torch 2.15.0+cpu）。
> 评测种子 0/1/2，筛选择子 0–4（仅 random）。
> **3 个评测种子，探索性，不做显著性宣称。**

## 17. 开发前核对与两处更正

### 17.1 shape 的 295 / 294 问题（确认是错配）

实测索引关系（`v2_0/diagnostics/shape_dedup_check.json`）：

| 条件 | n | exact_dedup | centered_dedup τ=0.95 | cosine_dedup τ=0.95 |
|---|---:|---:|---:|---:|
| color | 108 | 102 | 102（与 exact 相同） | 84 |
| shape | 318 | **295** | **294** | 210 |
| texture | 80 | 79 | 79（相同） | 54 |
| count | 60 | 60 | 60（相同） | 11 |

shape 的 `centered_dedup` 是 `exact_dedup` 去掉**索引 273** 后的子集（不是反过来）。
V1.1 的 A 阶段只跑了 `random@294`（配对给 centered），**没有 `random@295`**，
所以"exact_dedup(295) vs random@294"不是同维度对照 —— 已在 §11 就地更正。

补跑 `random@295`（5 个筛选择子）后的正确配对：

| 方法 | k | NMI | ACC | ARI | 10-shot |
|---|---:|---:|---:|---:|---:|
| exact_dedup | 295 | 78.36 | 82.89 | 72.44 | 91.78 |
| random@295（15 次运行） | 295 | 78.84 | 84.40 | 73.10 | 91.67 |

结论方向不变：**同维度随机反而略好**。

### 17.2 count 的相似度描述（更正逻辑推导）

V1.1 §13 曾写"count 的 p5 = 0.9037，连最不相似的一对都高于 0.90"——**这句是错的**：
p5 = 0.9037 表示有 5% 的向量对低于该值。实测 min = 0.8687，1770 对中有 67 对 < 0.90。
`τ ≤ 0.90 只保留 1 条`是**当前缓存 + 当前贪心顺序**下的实测结果
（第 0 条与其余全部 ≥ 0.90，导致后续依次被删），不能由分位数直接推出。已在 §13 更正。

---

## 18. 实验 D：自适应阈值的压缩稳定性（不跑下游）

```powershell
D:\anaconda3\python.exe tools\run_v2_0_experiments.py --stage d
```

输出：`v2_0/similarity_analysis/D_adaptive_stats.csv`（40 行）、`D_quantile_stability.csv`。

| 条件 | n | q | raw τ | raw 保留 | raw 比例 | centered τ | centered 保留 | centered 比例 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| color | 108 | 0.80 | 0.8711 | 26 | 0.241 | 0.0728 | 10 | 0.093 |
| color | 108 | 0.90 | 0.8872 | 30 | 0.278 | 0.1878 | 17 | 0.157 |
| color | 108 | 0.98 | 0.9262 | 68 | 0.630 | 0.5089 | 66 | 0.611 |
| shape | 318 | 0.80 | 0.8963 | 91 | 0.286 | 0.0816 | 15 | 0.047 |
| shape | 318 | 0.90 | 0.9113 | 114 | 0.358 | 0.1462 | 34 | 0.107 |
| shape | 318 | 0.98 | 0.9345 | 176 | 0.553 | 0.2993 | 106 | 0.333 |
| texture | 80 | 0.80 | 0.9228 | 26 | 0.325 | 0.0794 | 13 | 0.163 |
| texture | 80 | 0.90 | 0.9334 | 39 | 0.488 | 0.1482 | 18 | 0.225 |
| texture | 80 | 0.98 | 0.9519 | 57 | 0.713 | 0.3314 | 46 | 0.575 |
| count | 60 | 0.80 | 0.9586 | 15 | 0.250 | 0.1660 | 12 | 0.200 |
| count | 60 | 0.90 | 0.9673 | 25 | 0.417 | 0.2805 | 20 | 0.333 |
| count | 60 | 0.98 | 0.9798 | 44 | 0.733 | 0.5439 | 38 | 0.633 |

跨条件稳定性（同一 mode + q 下四个条件的保留比例）：

| 口径 | q | 平均保留比例 | 标准差 | 极差 |
|---|---:|---:|---:|---:|
| adaptive raw | 0.80 | 0.275 | **0.033** | **0.084** |
| adaptive raw | 0.85 | 0.334 | 0.054 | 0.141 |
| adaptive raw | 0.90 | 0.385 | 0.077 | 0.210 |
| adaptive raw | 0.95 | 0.485 | 0.092 | 0.236 |
| adaptive raw | 0.98 | 0.657 | 0.071 | 0.180 |
| adaptive centered | 0.80 | 0.126 | 0.059 | 0.153 |
| adaptive centered | 0.90 | 0.206 | 0.085 | 0.226 |
| adaptive centered | 0.95 | 0.349 | 0.098 | 0.272 |
| adaptive centered | 0.98 | 0.538 | 0.120 | 0.300 |
| fixed 0.90（V1.1） | — | 0.207 | 0.129 | 0.326 |
| fixed 0.95（V1.1） | — | 0.574 | 0.230 | 0.594 |
| fixed centered 0.30（V1.1） | — | 0.402 | 0.096 | 0.248 |
| fixed centered 0.50（V1.1） | — | 0.637 | 0.090 | 0.237 |

**读法（重要）**：不能只比标准差，必须同时看平均保留比例。可比的对照是
`fixed raw 0.90`（平均 0.207，std 0.129，range 0.326）vs `adaptive raw 0.80`
（平均 0.275，std **0.033**，range **0.084**）—— 平均压缩更轻、离散度却小一个量级。
同理 `fixed raw 0.95`（0.574 / 0.230 / 0.594）vs `adaptive raw 0.90`（0.385 / 0.077 / 0.210）。

**结论（限定）**：在 4 个条件上，分位数阈值确实把跨条件压缩比例的离散度压低了一个量级；
但它同时意味着**更强的压缩**（q=0.90 时平均只留 38.5%）。
"更稳"和"更狠"是同一个机制的两面，不能只说前者。

---

## 19. 实验 E：同维度对照（3 seed × 5 筛选择子）

```powershell
D:\anaconda3\python.exe tools\run_v2_0_experiments.py --stage e
```

1632 行，全部 `status=ok`，`cluster_n_found` 全为 10。
配置：比例 25/50/75% → 27/80/20/15、54/159/40/30、81/239/60/45；
`fixed_rcs` raw τ=0.95 / centered τ=0.50；`arrs` q=0.90；`off` 作性能参考线。

### 19.1 聚类 NMI（random 为 5 个筛选择子的均值 ± 标准差）

| 条件 | 比例 | 模式 | random | semantic_repr | fixed_rcs | arrs | off |
|---|---:|---|---:|---:|---:|---:|---:|
| color | 25% | raw | 84.73 ± 1.56 | 82.12 | 82.12 | **86.31** | 88.72 |
| color | 25% | centered | 84.73 | 86.52 | **86.71** | 83.50 | 88.72 |
| color | 50% | raw | 86.81 | **86.83** | **86.83** | 86.82 | 88.72 |
| color | 50% | centered | 86.81 | 84.87 | 86.08 | 85.98 | 88.72 |
| color | 75% | raw | 87.90 | 86.94 | 86.94 | **88.03** | 88.72 |
| color | 75% | centered | 87.90 | 87.68 | 87.63 | 86.68 | 88.72 |
| shape | 25% | raw | 76.29 ± 2.44 | **77.80** | 77.23 | 76.84 | 79.54 |
| shape | 25% | centered | 76.29 | 77.33 | **78.09** | 77.14 | 79.54 |
| shape | 50% | raw | 78.56 | 78.30 | 78.50 | 78.46 | 79.54 |
| shape | 50% | centered | 78.56 | 76.80 | **78.91** | 75.24 | 79.54 |
| shape | 75% | raw | 78.53 | 77.29 | 77.75 | **78.87** | 79.54 |
| shape | 75% | centered | **78.53** | **78.53** | 77.27 | 78.50 | 79.54 |
| texture | 25% | raw | 10.44 ± 1.15 | **13.18** | 10.12 | 9.68 | 11.02 |
| texture | 25% | centered | 10.44 | 10.90 | **11.32** | 9.90 | 11.02 |
| texture | 50% | raw | 10.87 ± 2.14 | 8.93 | 9.89 | 7.94 | 11.02 |
| texture | 50% | centered | 10.87 | **11.87** | 11.46 | 9.70 | 11.02 |
| texture | 75% | raw | 10.21 ± 0.88 | 9.32 | 9.08 | 8.89 | 11.02 |
| texture | 75% | centered | 10.21 | **11.22** | 10.04 | 8.91 | 11.02 |
| count | 25% | raw | 23.32 ± 0.45 | 20.53 | **24.76** | 22.60 | 25.35 |
| count | 25% | centered | 23.32 | 22.53 | 22.41 | **24.33** | 25.35 |
| count | 50% | raw | 23.67 ± 0.98 | 23.64 | **25.59** | 24.05 | 25.35 |
| count | 50% | centered | 23.67 | 25.36 | 24.72 | **25.79** | 25.35 |
| count | 75% | raw | 24.84 ± 0.90 | 23.99 | **25.12** | 23.76 | 25.35 |
| count | 75% | centered | 24.84 | **25.97** | 24.93 | 25.74 | 25.35 |

### 19.2 Few-shot（格式：1-shot / 5-shot / 10-shot，括号内为 random 均值）

| 条件 | 比例 | 模式 | random | semantic_repr | fixed_rcs | arrs |
|---|---:|---|---|---|---|---|
| color | 25% | raw | 60.1/86.1/91.1 | 58.5/84.8/91.1 | 58.5/84.8/91.1 | 58.9/83.9/90.5 |
| color | 25% | centered | 60.1/86.1/91.1 | 59.4/85.3/91.8 | 57.6/85.0/91.4 | 53.8/81.7/88.9 |
| color | 50% | raw | 61.0/87.0/92.0 | 60.8/87.2/92.1 | 60.8/87.2/92.1 | 60.2/86.3/91.8 |
| color | 50% | centered | 61.0/87.0/92.0 | 61.4/88.0/92.8 | 61.1/88.0/92.7 | 59.7/87.1/92.1 |
| color | 75% | raw | 62.7/87.7/92.8 | 61.4/87.7/92.6 | 61.4/87.7/92.6 | 61.2/87.6/92.5 |
| color | 75% | centered | 62.7/87.7/92.8 | 61.3/87.7/92.6 | 61.3/87.6/92.4 | 61.1/87.6/92.4 |
| shape | 25% | raw | 53.1/84.3/90.7 | 56.8/84.4/90.3 | 56.5/84.3/90.3 | 54.0/84.4/91.2 |
| shape | 25% | centered | 53.1/84.3/90.7 | 54.9/84.1/89.7 | 54.8/84.3/90.0 | 52.7/83.0/90.7 |
| shape | 50% | raw | 55.9/85.3/91.2 | 54.9/85.3/91.8 | 54.7/85.4/91.8 | 55.2/85.4/92.0 |
| shape | 50% | centered | 55.9/85.3/91.2 | 54.6/85.3/91.8 | 54.5/85.2/91.8 | 53.0/84.6/91.6 |
| shape | 75% | raw | 55.8/85.5/91.6 | 55.8/85.8/91.9 | 55.6/85.7/92.0 | 55.2/85.6/92.0 |
| shape | 75% | centered | 55.8/85.5/91.6 | 54.8/85.7/92.0 | 54.6/85.6/92.1 | 54.9/85.7/91.9 |
| texture | 25% | raw | 17.7/30.5/36.6 | 18.8/32.5/37.6 | 18.3/30.9/36.0 | 19.4/32.7/38.2 |
| texture | 25% | centered | 17.7/30.5/36.6 | 19.1/31.4/37.9 | 19.0/31.2/37.6 | 19.0/30.6/38.1 |
| texture | 50% | raw | 19.4/34.4/42.1 | 18.9/34.7/43.0 | 19.3/34.9/42.8 | 19.9/36.0/44.0 |
| texture | 50% | centered | 19.4/34.4/42.1 | 19.1/35.2/43.3 | 19.1/34.9/43.1 | 19.4/35.9/44.3 |
| texture | 75% | raw | 19.5/36.0/44.9 | 20.1/37.0/45.8 | 20.0/36.8/46.0 | 19.9/36.9/45.9 |
| texture | 75% | centered | 19.5/36.0/44.9 | 19.3/36.2/45.8 | 19.3/36.1/45.6 | 19.2/35.8/45.6 |
| count | 25% | raw | 20.9/28.2/30.7 | 19.6/27.4/30.5 | 21.7/28.7/31.6 | 20.9/27.9/31.4 |
| count | 25% | centered | 20.9/28.2/30.7 | 19.7/27.4/29.9 | 19.4/27.3/29.5 | 21.0/28.3/31.3 |
| count | 50% | raw | 20.9/28.6/31.7 | 21.4/29.2/31.9 | 21.4/29.0/32.1 | 21.5/29.2/32.1 |
| count | 50% | centered | 20.9/28.6/31.7 | 21.1/29.2/32.5 | 21.3/28.9/32.1 | 21.4/29.4/32.2 |
| count | 75% | raw | 21.4/28.5/31.7 | 21.0/28.1/31.4 | 21.5/29.0/31.9 | 21.5/28.9/31.9 |
| count | 75% | centered | 21.4/28.5/31.7 | 21.5/29.2/32.3 | 21.5/29.2/32.1 | 21.5/29.3/32.1 |

### 19.3 配对差值（`Delta(e) = Method(e) − RandomMean(e)`，聚类 NMI）

做法：对每个评测种子 e，先对 5 个筛选择子取 random 均值，再做差；
表中是 3 个种子的 `均值 ± 标准差`，**不是 15 个独立样本**。

| 条件 | 比例 | 模式 | semantic | fixed_rcs | arrs |
|---|---:|---|---:|---:|---:|
| color | 25% | raw | −2.61 ± 1.90 | −2.61 ± 1.90 | **+1.58 ± 1.43** |
| color | 25% | centered | +1.79 ± 2.93 | +1.98 ± 0.62 | −1.23 ± 2.46 |
| color | 50% | raw | +0.02 ± 1.88 | +0.02 ± 1.88 | +0.01 ± 1.27 |
| color | 50% | centered | −1.94 ± 2.24 | −0.74 ± 2.12 | −0.83 ± 1.62 |
| color | 75% | raw | −0.96 ± 1.48 | −0.96 ± 1.48 | +0.13 ± 0.26 |
| color | 75% | centered | −0.22 ± 2.19 | −0.26 ± 1.85 | −1.22 ± 1.98 |
| shape | 25% | raw | +1.51 ± 0.51 | +0.94 ± 1.20 | +0.55 ± 2.51 |
| shape | 25% | centered | +1.04 ± 0.70 | +1.80 ± 2.17 | +0.85 ± 0.60 |
| shape | 50% | raw | −0.26 ± 0.48 | −0.07 ± 0.74 | −0.10 ± 0.75 |
| shape | 50% | centered | −1.76 ± 1.92 | +0.35 ± 1.17 | **−3.32 ± 2.64** |
| shape | 75% | raw | −1.23 ± 2.28 | −0.78 ± 1.72 | +0.34 ± 0.10 |
| shape | 75% | centered | +0.01 ± 0.53 | −1.25 ± 2.46 | −0.03 ± 0.54 |
| texture | 25% | raw | +2.74 ± 0.09 | −0.32 ± 0.67 | −0.75 ± 0.42 |
| texture | 25% | centered | +0.47 ± 0.53 | +0.88 ± 0.28 | −0.53 ± 0.17 |
| texture | 50% | raw | −1.95 ± 0.17 | −0.98 ± 0.34 | −2.93 ± 0.43 |
| texture | 50% | centered | +0.99 ± 0.40 | +0.59 ± 0.28 | −1.18 ± 1.42 |
| texture | 75% | raw | −0.89 ± 0.44 | −1.13 ± 0.67 | −1.32 ± 0.77 |
| texture | 75% | centered | +1.01 ± 0.99 | −0.18 ± 1.07 | −1.31 ± 0.60 |
| count | 25% | raw | −2.79 ± 0.77 | +1.43 ± 0.26 | −0.72 ± 0.16 |
| count | 25% | centered | −0.79 ± 0.31 | −0.92 ± 0.05 | +1.00 ± 0.27 |
| count | 50% | raw | −0.03 ± 0.43 | +1.93 ± 0.42 | +0.38 ± 0.70 |
| count | 50% | centered | +1.69 ± 0.13 | +1.06 ± 0.74 | **+2.12 ± 0.17** |
| count | 75% | raw | −0.84 ± 0.31 | +0.28 ± 0.16 | −1.08 ± 0.10 |
| count | 75% | centered | +1.13 ± 0.63 | +0.10 ± 0.51 | +0.90 ± 0.17 |

**方向统计**（24 个配置，`E_paired.csv` 的 `delta_mean`）：`arrs` 正 10 / 负 14，均值 −0.36；
`fixed_rcs` 正 12 / 负 12，均值 +0.05；`semantic_repr` 正 11 / 负 13，均值 −0.16。
**没有任何方法呈现一致方向**；`fixed_rcs` 的正负各半最典型地说明"约束有没有用"取决于配置。

---

## 20. fallback 与冗余约束诊断

`v2_0/diagnostics/E_fallback_summary.csv`；表中为 `fallback_ratio`（越大越说明结果由容量兜底决定）。

| 条件 | 模式 | 方法 | 25% | 50% | 75% |
|---|---|---|---:|---:|---:|
| color | raw | fixed_rcs | 0.00 | 0.00 | 0.00 |
| color | raw | arrs | 0.00 | 0.43 | 0.62 |
| color | centered | fixed_rcs | 0.00 | 0.00 | 0.30 |
| color | centered | arrs | 0.33 | 0.67 | 0.78 |
| shape | raw | fixed_rcs | 0.00 | 0.00 | 0.13 |
| shape | raw | arrs | 0.00 | 0.32 | 0.55 |
| shape | centered | fixed_rcs | 0.00 | 0.00 | 0.21 |
| shape | centered | arrs | 0.60 | 0.80 | **0.87** |
| texture | raw | fixed_rcs | 0.00 | 0.00 | 0.15 |
| texture | raw | arrs | 0.00 | 0.25 | 0.50 |
| texture | centered | fixed_rcs | 0.00 | 0.00 | 0.00 |
| texture | centered | arrs | 0.20 | 0.60 | 0.73 |
| count | raw | fixed_rcs | 0.40 | 0.70 | 0.80 |
| count | raw | arrs | 0.00 | 0.20 | 0.47 |
| count | centered | fixed_rcs | 0.00 | 0.00 | 0.27 |
| count | centered | arrs | 0.00 | 0.43 | 0.62 |

配套的 `n_pairs_over_threshold` 也同步升高（例如 shape-centered-75% 的 ARRS
最终集合里有 2645 对 ≥ τ，shape-centered-50% 有 1088 对），
即**高保留比例下最终集合大量违反冗余约束**。

两条直接推论：

1. **ARRS 在 75% 保留时不能被称为"满足冗余约束的筛选"**：fallback 占 0.55–0.87，
   行为主要由容量兜底决定。任何性能变化都不能归因于"自适应冗余约束"。
2. **`fixed_rcs` 在 raw τ=0.95 时对 color 完全退化为 `semantic_repr`**（约束从未生效，
   两者索引完全相同，差值也完全相同：−0.96 ± 1.48）。只有 count（τ=0.95 太松）
   和 shape/texture 的 75% 才真正触发约束。这说明**τ 的选点直接决定这个消融是否成立**。

---

## 21. 时间

| 方法 | 中位筛选耗时 | 最大 | 备注 |
|---|---:|---:|---|
| random | 0.49 ms | 1.66 ms | |
| semantic_repr | 3.98 ms | 85.16 ms | shape k 大时 |
| fixed_rcs | 6.01 ms | 88.61 ms | |
| arrs | 8.13 ms | 99.02 ms | 含 O(k·n²) 贪心 |

表征生成中位 5.09 ms（最大 18.52 ms）；下游单次评测中位 42.2 ms（最大 272.9 ms）。
A/B 全部 1632 行、96.1 s 跑完（4 条件 × 3 比例 × 11 配置）。

---

## 22. 观察、失败与异常

### 22.1 观察（探索性，**不是结论**）

1. **自适应阈值确实压低了跨条件压缩离散度**（§18）：同为 raw 口径，
   `adaptive q=0.80` 的 range 0.084 vs `fixed τ=0.90` 的 0.326。代价是更强的压缩。
2. **高保留比例下 ARRS 退化为容量兜底**（§20），fallback 0.55–0.87。
3. **`fixed_rcs` 的消融在 color 上不成立**：τ=0.95 时约束从不生效，等价于 `semantic_repr`。
4. **配对差值没有一致方向**（§19.3）：24 个配置里正负各半。
5. 少数配置方向一致且跨评测种子稳定，例如 `count + centered + arrs`
   （25/50/75% 分别为 +1.00 ± 0.27、+2.12 ± 0.17、+0.90 ± 0.17），
   以及 `texture + raw + arrs` 三个比例全为负（−0.75/−2.93/−1.32）。
   这**可能是真实的条件依赖效应，也可能只是 3 个种子的相关性**，需要 20 seed 复核。
6. `arrs` 在 10-shot 上多数略低于或接近其他方法；但 Color/Shape 的 10-shot 本身已饱和（≥ 90），
   该指标只在 texture/count 上有区分度。

### 22.2 失败与异常

| 事件 | 处理 |
|---|---|
| V1.1 的 shape 295 vs 294 错配 | 已在 §11 更正并补跑 `random@295`；结论方向不变 |
| V1.1 对 count 的"p5 > 0.90 ⇒ 只留 1 条"的错误推导 | 已在 §13 更正为"实测结果" |
| 汇总脚本第一版 `selection_params_for` 未扩展，`fixed_rcs`/`arrs` 会缺参数 | 已改为按 THRESHOLD/QUANTILE/CAPACITY 三组分别注入，单元测试固化 |
| 批量脚本第一版 `run_config` 漏写 `criterion` 字段，汇总时 KeyError | 冒烟阶段发现并修复，正式数据未受影响 |
| 配对差值第一版把 random 的 mode 键写成方法自己的 mode（random 无 mode） | 冒烟阶段发现并修复，改为 `mode=""` 匹配 |
| 本轮 `n_selected < 2` 的无效归一化配置 | 未触发（最小 k=15） |

---

## 23. V2.0 输出文件

```
experiment_results/improvement/v2_0/
├── protocol_v2_0.json
├── run_all.log
├── diagnostics/
│   ├── shape_dedup_check.json
│   ├── shape_matched_random.csv
│   ├── E_fallback_summary.csv
│   └── regress/            (回归冒烟：旧方法 off / exact_dedup 在 1 个评测种子下的结果)
├── similarity_analysis/
│   ├── D_adaptive_stats.csv
│   └── D_quantile_stability.csv
└── exploratory/
    ├── E_runs.csv            (1632 行，含逐种子结果与筛选诊断)
    ├── E_summary.csv         (逐筛选择子)
    ├── E_summary_pooled.csv  (合并 5 个筛选择子)
    └── E_paired.csv          (配对差值，逐配置 × 指标)
```



---
---

# V2.1：假设验证与方案收束

> 环境与 V2.0 相同（Python 3.13.9 / numpy 2.3.5 / sklearn 1.7.2 / torch 2.15.0+cpu / CPU / OMP=8）。
> 评测种子 0–19，筛选择子 0–4。**本轮不做显著性宣称**；
> 文中 CI 只反映当前固定数据集与协议下的种子随机性。

## 24. 开发前验收与修正

### 24.1 环境与缓存

`v2_1/validation/{env.json, cache_hashes.json}`。缓存 SHA256（64 位，表中为前 16 位）：

| 文件 | size | sha256[:16] |
|---|---:|---|
| color_common_texts.npy | 110720 | 0FA082AE516E57A7 |
| shape_common_texts.npy | 325760 | A5B52BAD6565CA6D |
| texture_common_texts.npy | 82048 | 556C110B45C02344 |
| count_common_texts.npy | 61568 | 66FCA46DD65E5C51 |
| *_image_embedding.npy（四条件相同） | 10783872 | E971B186BCE3A148 |
| *_labels.txt | 273806 | 9BCE20D9 / 937B30CA / 47A1C3D9 / 8CAE82F4 |

四个条件的图像特征文件哈希相同（同一批图像、同一 CLIP），只有标签不同。

### 24.2 修正清单

| 问题 | 处理 |
|---|---|
| `compress_ratio` 实际是 `k/M` | 活代码改为 `compression_ratio = 1 - k/M`；历史 5 个 CSV 未改动，另存修正版到 `v2_1/diagnostics/compression_fix/`，README 记录旧字段含义 |
| `experiment_id` 覆盖不全 | 新增 `make_selection_id`（数据集/条件/方法/口径/τ/q/k/筛选择子）与 `make_run_id`（+任务/shot/评测种子）；旧 `make_experiment_id` 保留以追溯历史 |
| 诊断字段不全 | 统一 `_diag_payload`：保留索引、删除索引、选择顺序、逐轮增益、累计覆盖、fallback、集合相似度、不适用字段显式 null 并列入 `not_applicable` |
| 配对差值只有汇总 | 输出逐评测种子的 `*_paired_rows.csv` 与汇总 `*_paired_summary.csv`；随机方法保留全部筛选择子原始行 |
| 回归测试 | 新增 8 项，总数 **80/80 通过** |

### 24.3 基线复用

V1.1 的 20-seed 同环境基线（`v1_1/baseline/baseline20_*`）与本轮缓存哈希、环境版本、
数值路径（torch float32）、评测种子完全一致，因此 **`off` 部分直接复核后复用**：
本轮 G 里重跑的 `off` 与 `baseline20` 逐种子逐指标完全一致（320 行 × 多指标，最大绝对差 0.0）。G/H 的其余结果全部重新计算，未复用 V2.0 的 3-seed 结果。

---

## 25. 实验 F：匹配平均保留比例后的稳定性

```powershell
D:\anaconda3\python.exe tools\run_v2_1_experiments.py --stage f
```

输出：`v2_1/threshold_matching/{F_matched.csv, F_stability.csv}`。
网格：raw 0.655–1.0（345 点）、centered −0.563–1.0（1564 点），步长 0.001，必要时局部细化到 0.0001。

| 口径 | q | 固定 τ | 自适应 mean / std / range | 固定 mean / std / range | 匹配误差 |
|---|---:|---:|---|---|---:|
| raw | 0.80 | 0.9141 | 0.2755 / **0.0333** / **0.0843** | 0.2751 / 0.1778 / 0.4648 | 0.0003 |
| raw | 0.90 | 0.9274 | 0.3851 / **0.0770** / **0.2097** | 0.3850 / 0.2278 / 0.6130 | 0.0001 |
| raw | 0.98 | 0.9604 | 0.6572 / **0.0714** / **0.1799** | 0.6559 / 0.2272 / 0.5574 | 0.0014 |
| centered | 0.80 | 0.1127 | 0.1256 / 0.0595 / 0.1528 | 0.1268 / **0.0377** / **0.1058** | 0.0012 |
| centered | 0.90 | 0.1837 | 0.2057 / 0.0848 / 0.2264 | 0.2055 / **0.0529** / **0.1301** | 0.0002 |
| centered | 0.98 | 0.4217 | 0.5382 / 0.1201 / 0.3000 | 0.5382 / **0.0850** / **0.2213** | 0.0000 |

逐条件（raw，q=0.80）：自适应 color 0.241 / shape 0.286 / texture 0.325 / count 0.250；
固定 τ=0.9141 → color 0.481 / shape 0.390 / texture 0.213 / **count 0.017（只剩 1 条）**。
q=0.90 同理（固定 τ=0.9274，count 仍是 1 条）。

**判定**：

1. raw 口径下，平均压缩量对齐后自适应阈值的跨条件极差从 0.46–0.61 降到 0.08–0.21，
   std 从 0.18–0.23 降到 0.03–0.08 —— **稳定性优势成立**。
2. centered 口径下结论反转：固定阈值的 std/极差更小（0.038–0.085 / 0.106–0.221）。
   **“自适应更稳”不是普适性质，只在 raw 空间成立。**
3. 固定阈值为了对齐平均值，必须把 count 压到 1 条 —— 这是全局 τ 无法适配异构分布的直接证据。
4. 匹配是在这四个条件上做的（in-sample），**不能外推**到未见条件。

---

## 26. 实验 G：adaptive_dedup 的 20-seed 下游验证（raw）

```powershell
D:\anaconda3\python.exe tools\run_v2_1_experiments.py --stage g
```

`G_runs.csv` 12962 行（12920 ok，42 行为无效归一化配置）。

### 26.1 聚类 NMI（20 个评测种子；random 为 5 个筛选择子 × 20）

| 条件 | q | off | adaptive | fixed τ | random@k_a | semantic@k_a | k_a | k_f |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| color | 0.80 | 88.15 | 84.07 | **86.28** | 85.02 | 82.84 | 26 | 52 |
| color | 0.90 | 88.15 | 84.10 | **87.01** | 86.22 | 82.93 | 30 | 68 |
| color | 0.98 | 88.15 | 87.17 | **88.36** | 86.92 | 86.93 | 68 | 89 |
| shape | 0.80 | 78.58 | 76.41 | 75.77 | 76.05 | **77.10** | 91 | 124 |
| shape | 0.90 | 78.58 | 75.22 | **77.49** | 76.64 | 76.75 | 114 | 157 |
| shape | 0.98 | 78.58 | 77.57 | 77.56 | 78.01 | 77.86 | 176 | 233 |
| texture | 0.80 | 10.79 | 9.82 | 8.04 | 9.98 | 9.81 | 26 | 17 |
| texture | 0.90 | 10.79 | 8.91 | **8.85** | 10.13 | 8.78 | 39 | 32 |
| texture | 0.98 | 10.79 | 8.82 | 9.41 | 9.81 | 9.71 | 57 | 64 |
| count | 0.80 | 25.75 | 21.69 | **0.00 †** | 23.18 | 20.82 | 15 | 1 |
| count | 0.90 | 25.75 | 23.98 | **0.00 †** | 24.06 | 24.24 | 25 | 1 |
| count | 0.98 | 25.75 | 24.88 | 22.23 | 25.13 | 23.81 | 44 | 16 |

† k=1：KMeans 只有 1 个非空簇（`cluster_n_found=1`），NMI=0 是退化产物，不是性能。

### 26.2 Few-shot（off / adaptive / fixed / random@k_a / semantic@k_a）

| 条件 | q | 1-shot | 5-shot | 10-shot |
|---|---|---|---|---|
| color | 0.80 | 65.7/60.8/62.5/62.6/59.9 | 89.1/86.2/87.1/86.9/86.0 | 93.2/90.7/92.0/91.4/90.9 |
| color | 0.90 | 65.7/60.3/63.2/62.9/59.9 | 89.1/87.0/87.9/87.3/85.8 | 93.2/91.8/92.4/91.6/91.1 |
| color | 0.98 | 65.7/63.5/64.5/65.0/62.7 | 89.1/88.2/88.7/88.7/87.8 | 93.2/92.6/93.0/92.8/92.3 |
| shape | 0.80 | 58.7/56.9/55.9/56.7/57.6 | 86.6/85.1/85.0/84.3/84.5 | 92.3/91.6/91.7/90.8/90.9 |
| shape | 0.90 | 58.7/56.2/57.4/57.4/56.8 | 86.6/84.8/86.1/85.3/85.1 | 92.3/91.5/92.2/91.4/91.5 |
| shape | 0.98 | 58.7/57.9/58.0/58.1/58.3 | 86.6/86.4/86.5/85.9/86.5 | 92.3/92.4/92.5/91.9/92.3 |
| texture | 0.80 | 18.8/18.0/17.2/17.6/17.9 | 35.5/31.8/28.4/31.3/32.3 | 45.5/40.3/35.2/39.2/40.0 |
| texture | 0.90 | 18.8/18.6/18.0/17.7/18.1 | 35.5/34.1/33.0/32.3/33.0 | 45.5/43.8/42.1/40.9/42.3 |
| texture | 0.98 | 18.8/18.8/18.8/18.3/18.8 | 35.5/34.9/35.0/34.2/35.1 | 45.5/44.9/45.1/43.8/45.0 |
| count | 0.80 | 23.4/22.3/NA/22.6/21.7 | 29.6/27.8/NA/28.8/28.2 | 32.4/30.3/NA/31.3/30.8 |
| count | 0.90 | 23.4/23.1/NA/23.0/22.9 | 29.6/29.2/NA/29.0/29.2 | 32.4/31.9/NA/31.8/31.9 |
| count | 0.98 | 23.4/23.4/22.7/23.1/23.0 | 29.6/29.3/28.0/29.5/29.1 | 32.4/32.1/30.4/32.4/31.9 |

### 26.3 配对差值（20 个评测种子，`G_paired_summary.csv`）

adaptive_dedup 相对三条参照线的 NMI 差值（均值 ± std，CI 为 95%）：

| 条件 | q | vs off | vs 同 k 随机 | vs 同 k 代表性 |
|---|---:|---:|---:|---:|
| color | 0.80 | −4.09 ± 2.53 | −0.96 ± 1.99 [−1.89,−0.02] | +1.23 ± 2.61 |
| color | 0.90 | −4.05 ± 2.49 | −2.12 ± 2.10 [−3.10,−1.14] | +1.17 ± 2.51 |
| color | 0.98 | −0.98 ± 2.36 | +0.25 ± 2.36 [−0.85,+1.36] | +0.24 ± 1.96 |
| shape | 0.80 | −2.17 ± 2.27 | +0.36 ± 1.49 | −0.69 ± 2.11 |
| shape | 0.90 | −3.36 ± 2.36 | −1.41 ± 1.88 | −1.53 ± 2.19 |
| shape | 0.98 | −1.01 ± 2.03 | −0.44 ± 1.72 | −0.29 ± 1.97 |
| texture | 0.80 | −0.97 ± 1.02 | −0.17 ± 0.62 | +0.01 ± 0.68 |
| texture | 0.90 | −1.88 ± 1.02 | −1.22 ± 0.65 | +0.13 ± 0.53 |
| texture | 0.98 | −1.97 ± 1.16 | −1.00 ± 0.75 | −0.89 ± 0.79 |
| count | 0.80 | −4.05 ± 0.77 | −1.49 ± 0.53 | +0.87 ± 0.81 |
| count | 0.90 | −1.77 ± 0.59 | −0.09 ± 0.44 | −0.26 ± 0.56 |
| count | 0.98 | −0.86 ± 0.76 | −0.25 ± 0.52 | +1.07 ± 0.63 |

方向统计：vs off **12/12 为负**；vs 同 k 随机 **10/12 为负**（均值约 −0.71 个百分点 NMI）；
vs 同 k 代表性 **7 正 5 负**（均值约 +0.09）。

few-shot 相对同 k 随机（只列有代表性的）：

| 条件 | q | 1-shot | 5-shot | 10-shot |
|---|---:|---:|---:|---:|
| color | 0.80 | −1.89 | −0.70 | −0.63 |
| color | 0.90 | −2.61 | −0.31 | +0.21 |
| color | 0.98 | −1.54 | −0.54 | −0.27 |
| shape | 0.80 | +0.22 | +0.82 | +0.76 |
| shape | 0.90 | −1.16 | −0.46 | +0.19 |
| shape | 0.98 | −0.21 | +0.43 | +0.53 |
| texture | 0.80 | +0.34 | +0.50 | +1.12 |
| texture | 0.90 | +0.92 | +1.84 | **+2.87** |
| texture | 0.98 | +0.45 | +0.73 | +1.10 |
| count | 0.80 | −0.30 | −1.03 | −1.01 |
| count | 0.90 | +0.12 | +0.17 | +0.07 |
| count | 0.98 | +0.30 | −0.20 | −0.29 |

**判定**：不存在“自适应筛选整体更优”。聚类上多数为负，few-shot 上 texture 明显为正、
color/count 多为负。**这是任务与条件的交互，不是方法的一致优势。**

---

## 27. 压缩-性能权衡

`v2_1/summaries/tradeoff.csv`。adaptive_dedup（raw）在三个压缩档位上的表现：

| 条件 | q=0.80（k / keep） | NMI | q=0.90 | NMI | q=0.98 | NMI |
|---|---|---|---:|---|---:|---|---:|
| color | 26 / 0.241 | 84.07 | 30 / 0.278 | 84.10 | 68 / 0.630 | 87.17 |
| shape | 91 / 0.286 | 76.41 | 114 / 0.358 | 75.22 | 176 / 0.553 | 77.57 |
| texture | 26 / 0.325 | 9.82 | 39 / 0.487 | 8.91 | 57 / 0.713 | 8.82 |
| count | 15 / 0.250 | 21.69 | 25 / 0.417 | 23.98 | 44 / 0.733 | 24.88 |

- 维度收益明确：color 从 108 降到 26（−76%），shape 从 318 降到 91（−71%）。
- 代价不均：color 掉 4.1 NMI（−4.6%），shape 掉 2.2，count 掉 4.1，texture 掉 1.0。
- **q 不是“越大越好”**：shape 在 q=0.90（k=114）比 q=0.80（k=91）更差（75.22 vs 76.41），
  texture 在 q=0.98 比 q=0.80 更差 —— 说明“多留一些文本”并不保证更好，
  贪心去冗余删掉的列可能正是判别性所在。这一点在正式报告里必须如实写出。

---

## 28. 实验 H：ARRS 条件依赖现象的 20-seed 复核

```powershell
D:\anaconda3\python.exe tools\run_v2_1_experiments.py --stage h
```

`H_runs.csv` 4000 行，全部 ok。参数沿用 V2.0（ARRS q=0.90；fixed_rcs raw τ=0.95 / centered τ=0.50），
**未按 V2.0 结果重新挑阈值**。

| 条件/模式 | 比例 | k | random | semantic | fixed_rcs | arrs | ARRS−random（NMI） |
|---|---|---:|---:|---:|---:|---:|---:|
| count/centered | 25% | 15 | 23.18 | 22.85 | 22.48 | **24.63** | **+1.45** [+1.27,+1.62] |
| count/centered | 50% | 30 | 23.55 | 25.55 | 25.48 | **25.94** | **+2.39** [+2.21,+2.58] |
| count/centered | 75% | 45 | 24.81 | 25.76 | 25.18 | **25.81** | **+1.01** [+0.60,+1.41] |
| texture/raw | 25% | 20 | 10.28 | 12.59 | 10.08 | 9.52 | −0.76 [−0.96,−0.55] |
| texture/raw | 50% | 40 | 10.75 | 8.73 | 9.94 | 7.85 | **−2.91** [−3.23,−2.58] |
| texture/raw | 75% | 60 | 10.72 | 9.83 | 9.02 | 8.89 | −1.83 [−2.17,−1.50] |

**两个 V2.0 现象在 20 seed 下都复现**，方向与幅度基本一致。
fallback（来自 `H_diagnostics.json`）：

| 配置 | 25% | 50% | 75% |
|---|---:|---:|---:|
| count/centered ARRS | **0.000** | 0.433 | 0.622 |
| texture/raw ARRS | **0.000** | 0.250 | 0.500 |
| count/centered fixed_rcs | 0.000 | 0.000 | 0.267 |
| texture/raw fixed_rcs | 0.000 | 0.000 | 0.150 |

- count/centered/25% 是**唯一一格既有稳定正收益、又完全没有 fallback** 的配置
  （+1.45，CI [1.27,1.62]，且优于同 k 的 semantic_repr 22.85 与 fixed_rcs 22.48）。
  texture/raw/25% 同样没有 fallback，但方向为负（−0.76）。
- 50%/75% 的收益伴随 0.25–0.62 的 fallback 比例，**不能归因于冗余约束**。

---

## 29. 运行时间

| 阶段 | 筛选中位 / 最大 | 表征中位 | 下游单次中位 / 最大 |
|---|---|---|---|
| G（12962 行） | 0.85 ms / 71.5 ms | 5.61 ms | 42.8 ms / 256.3 ms |
| H（4000 行） | 0.62 ms / 9.5 ms | 4.64 ms | 50.9 ms / 127.6 ms |

- 筛选是一次性成本：一次选中索引后，条件表征只需重算一次 matmul（5–6 ms），
  下游每次评测与筛选无关。
- 维度下降（color 512→108→26）不等于运行时间同比例下降：
  KMeans 的时间主要花在 10531 个样本上，特征维度的影响是次要的。
  实测 color（108 维）与 count（60 维）的单次 KMeans 都在 0.1 s 量级。
- 本轮总耗时约 14 分钟（856.9 s），其中 F 约 40 s、G 约 11 分钟、H 约 4 分钟。

---

## 30. 失败、无效与退化配置

| 配置 | 现象 | 处理 |
|---|---|---|
| count + fixed τ=0.9141（q=0.80） | 只保留 1 条文本 → KMeans 只有 1 簇、few-shot 归一化无定义 | 聚类记 `cluster_n_found=1` + warning；few-shot 3 行 `invalid_norm_config`；**不填任何虚构指标** |
| count + fixed τ=0.9274（q=0.90） | 同上 | 同上 |
| count + random@k=1 / semantic@k=1 | 同上（对照也被连带退化） | 同上，共 42 行非 ok |
| 其余配置 | 全部 `ok`，无退化 | — |

42 行非 ok 全部来自 count 的两个退化 fixed 配置及其同 k 对照，
没有出现算法异常（`algorithm_error`）或参数错误（`invalid_params`）。

---

## 31. 方案建议与依据

**建议：A —— 以 adaptive_dedup 为主要改进方法，ARRS 作为扩展与局限性分析对象。**

依据（全部来自本轮数据）：

1. adaptive_dedup 是唯一有**可复现机制性优势**的方法：raw 口径下，在平均保留比例对齐
   （误差 ≤ 0.0014）时，跨条件 keep_ratio 的 std 从 0.178–0.228 降到 0.033–0.077，
   极差从 0.46–0.61 降到 0.08–0.21。
2. 它修好了一个具体失败模式：全局固定阈值在匹配平均值后会把 count 压到 1 条，
   而自适应阈值在 count 上保留 15–44 条。
3. 但**不能宣称精度提升**：相对 off 12/12 为负；相对同 k 随机 10/12 为负（均值 −0.71 个百分点 NMI）；
   相对同 k 代表性筛选正负各半。论文口径必须是"受控压缩"，不是"更准"。
4. ARRS 不作为主方法：收益只在 count/centered 出现，且 50%/75% 由 fallback 主导；
   texture/raw 三个比例全负。它的价值是"条件依赖现象 + 约束失效分析"。

**为什么不是 B**：ARRS 的正向证据只有一格（count/centered/25%，+1.45），
且同条件的另外两档依赖 fallback；没有独立于 fallback 的稳定证据支撑它作为主方法。

**为什么不是 C**：adaptive_dedup 的稳定性优势与退化修复是可复现的事实，
把它降级成"系统性实验"会浪费唯一的正面结果；
但如果评审要求"下游指标必须提升"，则现有数据*不支持*任何方法，
届时应改为 C 并把重心放在"文本基筛选的失效机制"上。**这一点需要评审决策，我不替你定。**

**必须写进报告的负面结果**：去冗余/代表性/自适应三类方法在同维度下都没有稳定超过随机；
Color/Shape 的 10-shot 已饱和；q 与性能不单调；centered 口径下固定阈值反而更稳。

## 32. V2.1 输出文件

```
experiment_results/improvement/v2_1/
├── validation/{env.json, cache_hashes.json}
├── threshold_matching/{F_matched.csv, F_stability.csv}
├── adaptive_evaluation/
│   ├── G_runs.csv            (12962 行，逐种子)
│   ├── G_summary.csv
│   ├── G_paired_rows.csv     (逐评测种子配对)
│   ├── G_paired_summary.csv
│   ├── G_diagnostics.json    (全部筛选索引/顺序/fallback/覆盖)
│   └── G_matched_thresholds.json
├── arrs_recheck/
│   ├── H_runs.csv, H_summary.csv, H_paired_rows.csv, H_paired_summary.csv
│   └── H_diagnostics.json
├── diagnostics/
│   ├── compression_fix/      (5 个历史 CSV 的修正版 + README + fix_index.json)
│   └── ...
├── summaries/{G_key_table.csv, tradeoff.csv, H_recheck.csv}
└── run_all.log
```

---
---

# V3.0：锁版与交付验收

> 本轮不跑新实验，只做审计、修正、复用验证与文档定稿。
> 所有数字仍来自 `v2_1` 原始 CSV；历史文件未改动。

## 33. 审查问题的处理与验收

### 33.1 重复 run_id（618 组）

`G_runs.csv` 12962 行里有 12344 个唯一 `run_id`，618 组重复、共 618 条额外记录。
审计（`tools/audit_v3_0.py`）确认：**这些不是重复运行，而是多个配置引用同一次评测**。

| 重复来源 | 组数 | 说明 |
|---|---:|---|
| `rand_k68_q0.98` 与 `rand_k68_fixed_tau0.9274` | 400 | adaptive q=0.98 的 k=68 恰好等于 fixed q=0.90 的 k=68，随机选择与 k 相同 → 同一次 run |
| `rand_k1_fixed_tau0.9141` 与 `rand_k1_fixed_tau0.9274` | 115 | count 的两个 fixed 阈值都退化为 k=1 |
| `sem_k68_q0.98` 与 `sem_k68_fixed_tau0.9274` | 80 | 同上（semantic 对照） |
| `sem_k1_*` 两个 | 23 | 同上 |

- 618 组的四项指标**全部逐位一致**（不一致 0 组），确认是引用而非重跑。
- 规范化处理：`v3_0/validation/run_registry.csv` 给出 run_id → 配置的映射；
  `G_runs_canonical.csv` 是 run_id 去重后的规范记录（12344 行）。
  **跨配置汇总一律按 run_id 去重**，每个配置的明细仍保留在 `G_runs.csv` 里。
- 新增 `config_id`（配置级）与 `run_id`（评测级）两个字段，后续实验不会再混淆。

### 33.2 有效性与退化实验

| 类别 | G 行数 | 说明 |
|---|---:|---|
| `ok` | 12640 | 正常 |
| `degenerate_single_cluster` | **280** | 聚类可执行但只有 1 个非空簇（count 的 k=1 配置及对照） |
| `invalid_norm_config` | **42** | few-shot 行 std 无定义（同一批 k=1 配置的 3 个 shot × 14 行） |
| `invalid_params` / `algorithm_error` | 0 | — |

- H 的 4000 行全部 `ok`。
- 42 行无效记录**指标留空**，没有填任何虚构值。
- 280 行退化记录保留原始指标但必须标注；`G_runs_canonical.csv` 增加 `validity` 列。

### 33.3 覆盖保护

`run_v2_1_experiments.py` 之前解析了 `--overwrite` 却未使用。已加 `guard_outputs()`：
F/G/H 任一输出文件已存在且未传 `--overwrite` 时直接退出。实测第二次运行被拒绝（列出已有文件），
单元测试 `test_guard_outputs_blocks_existing` 固化该行为。

### 33.4 已保存索引复用（210 个配置）

新增 `tools/reuse_selection_indices.py`，两种模式：

| 模式 | 行为 | 用途 |
|---|---|---|
| `reuse` | 直接读 `keep_indices`，不跑筛选 | 逐位复现既有实验 |
| `recompute` | 按记录参数重跑并与保存索引比对 | 验证算法在新环境是否一致 |

校验项：索引范围、唯一性、长度 = `n_selected`、候选池长度、缓存哈希（`--cache-hashes`）。
本机复算结果：**210/210 配置索引完全一致**，`reuse` 复现的 NMI 与 `G_runs.csv` 同种子一致。
独立复测出现的 12/210 差异（主要是 `semantic_repr` / `arrs`）属于跨环境浮点并列差异，
按约定**不修改算法规则**；需要逐位复现时使用 `reuse` 模式。

### 33.5 数值与表述修订

| 项 | 修订 |
|---|---|
| 样本数 | 10531（原文若有 10569 为笔误） |
| adaptive vs 同 k 随机的 12 组 NMI 平均差 | **−0.71 个百分点**（原 −0.84 为笔误；两种算法口径都复算为 −0.7109） |
| vs 同 k 代表性筛选 | +0.09 个百分点（7 正 5 负） |
| keep_ratio / compression_ratio | 严格互补，CSV 与文档统一 |
| “压缩必然降低性能” | 删除；改为“本轮 12 个配置均为负，不能外推” |

### 33.6 验收执行结果

| 检查 | 结果 |
|---|---|
| 全部单元测试 | **85/85 通过**（80 + 5 项 V3.0 新增） |
| 索引复用测试 | 210/210 一致；`reuse` 模式复现成功 |
| 真实缓存冒烟 | 单方法（1/5/10-shot）与多方法对比命令均跑通 |
| 历史一致性 | 本轮 `off` 与 `v1_1/baseline20` 逐种子逐指标**完全一致**（最大差 0.0） |
| 覆盖保护 | 第二次运行被拒绝；单测覆盖 |
| 标识唯一性 | G 160 + H 50 = 210 个 selection_id，无碰撞 |
| 结果审计 | 618 / 280 / 42 与审查数字一致 |

### 33.7 结论数值复核

`v3_0/validation/conclusions.json`：

| 指标 | 复核值 |
|---|---|
| raw q=0.80/0.90/0.98 的 std 降幅 | 81.30% / 66.20% / 68.58% |
| q=0.98 四条件等权平均压缩率 | 34.28% |
| q=0.98 四条件等权平均 NMI 损失 | 1.2075 个百分点 |
| adaptive vs 同 k 随机（12 组） | −0.7109 个百分点，2 正 10 负 |
| adaptive vs off（12 组） | −2.2654，0 正 12 负 |
| ARRS count/centered | +1.4455 / +2.3912 / +1.0075 |
| ARRS texture/raw | −0.7571 / −2.9052 / −1.8317 |

## 34. V3.0 输出文件

```
experiment_results/improvement/v3_0/
├── validation/
│   ├── audit_summary.json     重复与有效性计数（618/280/42）
│   ├── run_registry.csv       run_id → 配置映射（618 组）
│   ├── G_runs_canonical.csv   run_id 去重后的规范记录（含 validity/config_id）
│   ├── validity_counts.csv
│   └── conclusions.json       结论数值复核
└── reuse/
    ├── all_G_recompute_{runs.csv,meta.json}   G 的 160 个配置复算
    ├── all_H_recompute_{runs.csv,meta.json}   H 的 50 个配置复算
    └── reuse_test_* / recompute_test_*        两种模式的最小示例
```
