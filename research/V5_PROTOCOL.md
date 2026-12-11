# V5.0 实验协议与复现说明

> 适用：`Clustering & Few-shot/tools/run_v5_0_experiments.py`
> 目的：把 V4.2 锁定的内部验证协议工程化，并明确区分三种**不可混用**的评测协议。

---

## 1. 三种协议必须分开

| 协议 | 筛选/权重所用图像 | 校准集 | 可比较性 |
|---|---|---|---|
| `fullpool_transductive`（V3.0.1 与 V4.0） | 全部图像（含评测池） | 无 | **不能**与下面两种直接比较；会高估 |
| `calibration20_holdout80`（V4.2 锁定，V5 默认） | 仅校准集 20% | 2106 张 | 本项目的正式协议 |
| 官方 CRL 基线 | 不使用图像筛选 | — | 只能作为性能参考线，不能算"算法收益" |

**禁止**把不同协议的准确率相减当成算法收益；跨协议对比只能定性描述。

---

## 2. 锁定协议参数

| 项 | 值 |
|---|---|
| 数据 | Clevr4-10k，10531 张，10 类；四条件 color/shape/texture/count |
| 语义基数 M | 108 / 318 / 80 / 60 |
| 保留比例 | 0.50 → k = 54 / 159 / 40 / 30（`ratio_to_count`） |
| 校准划分 | `default_rng(20261210).permutation(N)`，前 ⌊0.2N⌋ = 2106 张为校准，其余 8425 为评测池 |
| 评测种子 | 0–19（KMeans 初始化、Few-shot 抽样） |
| 随机筛选种子 | 101、102、103 |
| 筛选/补偿输入 | 仅校准图像的响应、文本相似度与方差 |
| Few-shot | 训练/测试都来自评测池；校准集不进入训练或测试 |
| 聚类 | 评测池上 KMeans，类别数已知（基准假设），原始 L2 |
| 全局均值 | 仅用校准集拟合 |
| 行标准差 | 只用当前样本自身 |
| 锚点/参考 | 评测池内 `default_rng(20261211)`，128 锚点 + 1024 参考 |

---

## 3. 命令

```powershell
cd "E:\WorkProjects\人工智能\SBO-CRL\Clustering & Few-shot"
$env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"; $env:OPENBLAS_NUM_THREADS="1"

# 正式复现（reuse: 用 V4.2 保存的索引/权重；recompute: 重新计算；both: 默认，重算并对照）
python tools\run_v5_0_experiments.py --stage reproduce --mode both

# 只用保存的索引复现（逐位一致）
python tools\run_v5_0_experiments.py --stage reproduce --mode reuse --out-root ..\experiment_results\improvement\v5_0_reuse

# 只重算（用来验证跨环境一致性）
python tools\run_v5_0_experiments.py --stage reproduce --mode recompute

# NNLS 几何消融（可选扩展）
python tools\run_v5_0_experiments.py --stage nnls
```

可选参数：`--criteria color shape texture count`、`--eval-seeds 0 1 2`、`--shots 1 5`、
`--selection-seeds 101 102 103`、`--ratio 0.5`、`--dataset clevr4`、`--data-dir`、`--v4-dir`、
`--out-root`、`--overwrite`。

**输出保护**：目标目录已有同名结果且未传 `--overwrite` 时直接退出。

---

## 4. 配置与运行标识

```
config_id = sha256(canonical JSON of 配置)[:24]
run_id    = sha256(config_id | task | shots | eval_seed)[:28]
```

配置字段：`dataset, criterion, protocol, split_seed, calibration_fraction, selector,
assignment, weight, normalization, k, n_texts(M), selection_seed`（+ 派生 `ratio`）。
任务、shot、评测种子只出现在 `run_id` 里。这样：

- 不同分位数/阈值/容量/种子不会撞 ID；
- 同一配置的多次评测可追溯；
- V4.2 的 `v4_config_id` 另存一列，便于与历史结果对照（V4 的 ID 不含 normalization，
  V5 的 ID 更完整，两者**不是**同一个值）。

---

## 5. 输出结构

```
experiment_results/improvement/v5_0/
├── protocol.json                环境、种子、模式、V4 目录
├── run_reproduce.log
├── reproduction/
│   ├── runs.csv                 全部逐种子结果（含 config_id/run_id/status）
│   ├── geometry.csv             加权 vs 未加权的 L2/raw NRMSE 与 kNN
│   ├── {crit}_runs.csv / _geometry.csv
│   ├── {crit}_configs.json      索引、计数、权重、哈希、v4 一致性
│   ├── {crit}_split.json        校准/评测索引、缓存 SHA256、标签映射、Pearson 诊断
│   └── {crit}_failures.json
├── summaries/
│   ├── summary.csv              每配置每指标的 20 种子均值/标准差
│   ├── matched_comparison.csv   vs 同补偿 Random / off / 同选择器未加权
│   └── aggregate.csv            四条件等权平均
└── nnls/
    ├── runs.csv / geometry.csv / {crit}_*.csv|json
```

### 关键字段

| 字段 | 含义 |
|---|---|
| `selector` | off / text / response / random |
| `assignment` | none / text / response（分组依据） |
| `weight` | none / count / amplitude |
| `normalization` | vrn（Few-shot）/ none（幅度补偿只聚类） |
| `k` / `M` / `ratio` | 保留数 / 原始数 / k÷M |
| `indices_sha256` / `weights_sha256` | 索引与权重的完整性哈希 |
| `v4_config_id` | 对应的 V4.2 配置标识（无则空） |
| `v4_consistent` | 重算与 V4.2 保存值的对照（indices/counts/weights） |
| `status` | ok / degenerate / invalid_norm_config / algorithm_error |

---

## 6. 状态与退化处理

| 状态 | 触发 | 处理 |
|---|---|---|
| `ok` | 正常 | 参与汇总 |
| `degenerate` | 聚类实际簇数 < 类别数 | 保留行与指标，**不参与均值**，计入审计 |
| `invalid_norm_config` | VRN 的 M<2 或 σ=0 | 指标留空，不填虚构值 |
| `algorithm_error` | 其他异常 | 行保留并附异常，不参与汇总 |

V4.2 的 75 个配置在本轮复现中未出现退化；`count` 的 k=50% 配置若被强制压缩到 k<2，
会由 `VRNFailure` 显式拒绝，而不是静默产出 NaN。

---

## 7. reuse / recompute

| 模式 | 索引/权重来源 | 下游 | 用途 |
|---|---|---|---|
| `reuse` | V4.2 `*_configs.json`（校验 `indices_sha256`） | 重新评测 | 逐位复现历史数值 |
| `recompute` | 本模块重新计算 | 重新评测 | 验证算法在新的数值环境是否一致 |
| `both`（默认） | 重算 + 与保存值对照 | 重新评测 | 正式复现并记录差异 |

**跨环境差异记录**（本轮实测，color 冒烟）：

- 19 个配置的索引 **19/19 与 V4.2 一致**；
- 18/19 的组大小与权重一致；1 个 `random/response/count` 配置有 **1 个文本在两组之间换组**
  （2/1 ↔ 1/2），来自 Pearson 相关矩阵中两个代表近乎并列时的 `argmax` 取整差异；
- 这是数值库/BLAS 差异，按约定**不通过改代码或调参强行复现**，记录在 `v4_consistent` 与
  `research/V5_RESULTS.md`。

---

## 8. 标签处理

- 标签只用于下游评测；筛选、分组、权重、全局均值都不读标签（单元测试用标签置换验证）。
- 任意标签（非连续、非零起始、浮点整数文本）经 `map_labels` 映射为 `0..C-1`；
  原始标签、映射表、逆映射写入 `{crit}_split.json`。
- 聚类的 ACC 匹配逻辑（匈牙利）与 Few-shot `LogisticRegression` 都使用映射后的连续标签，
  不影响指标含义。

---

## 9. 复现检查清单

1. 缓存哈希与 `{crit}_split.json` 中记录一致；
2. `calibration ∩ evaluation = ∅`，且大小 2106/8425；
3. `indices_sha256` / `weights_sha256` 与配置一致；
4. `v4_consistent` 中记录的重算差异（如果有）；
5. `status` 计数与 `failures.json`；
6. 汇总口径：Random 先在筛选种子上平均，再对评测种子求均值/标准差；
7. 不与 `fullpool_transductive` 协议的结果直接相减。

---

## 10. V5.0.1 修订

### 10.1 指标提取（修正）

| 指标 | 来源 | 规则 |
|---|---|---|
| `nmi / acc / ari / fm` | 仅 `task == "cluster"` 的行 | Few-shot 行的 `acc` **不得**计入聚类 ACC |
| `1shot / 5shot / 10shot` | 仅 `task == "fewshot"` 且 `shots` 等于对应值 | 不同 shot 不混合 |

V5.0 的汇总把 Few-shot 的 `acc` 当成聚类 ACC（每配置 20 聚类 + 60 Few-shot），
已修正；NMI/ARI/FM/Few-shot 数值不受影响。

### 10.2 配对统计（修正）

Random 先在**同一评测种子**内对 3 个筛选种子取平均，再与目标方法的同一评测种子配对：

```
delta[e] = method[e] - mean_random[e]
delta    = mean(delta[e])
wins     = #{e : delta[e] > 0}
seed_std = std(delta[e])
```

仅作描述性统计，不视为独立样本显著性检验。

### 10.3 run_id 与失败记录

- 每一条评测记录（含 NNLS）都写入 `run_id = sha256(config_id|task|shots|eval_seed)[:28]`；
- 唯一性在 runner 与 summarize 两个阶段校验；重复即报错；
- `invalid_norm_config` / `algorithm_error` 会被捕获并写成对应 `status` 行（指标留空），
  `failures.json` 由这些行生成，不再是写死的空数组；
- 环境信息（python/numpy/scipy/sklearn/torch/threadpoolctl、OMP/MKL/OPENBLAS 线程数）
  写入 `protocol.json` 与 `summarize_meta.json`。

### 10.4 复现模式

| 模式 | 行为 |
|---|---|
| `reuse` | 必须找到全部 19 个历史配置；缺任何一个直接退出，**不退回 recompute**。校验 M、索引长度、k、counts/weights 长度、索引哈希、缓存哈希 |
| `recompute` | 从缓存重算；无历史配置时 `v4_consistent = null` |
| `both` | 用历史划分（若存在）+ 重算，并逐项对照 |

### 10.5 只用已有 CSV 重算汇总

```powershell
python tools\run_v5_0_experiments.py --stage summarize `
    --source-dir ..\experiment_results\improvement\v5_0 `
    --out-root  ..\experiment_results\improvement\v5_0_1
```

该命令不重跑实验，只做：补 run_id → 校验唯一性 → 复制 configs/splits/geometry →
生成 failures → 重算 summary/matched_comparison/aggregate → 写 `summarize_meta.json`。

### 10.6 外部文件依赖（完整历史复现）

| 文件 | 用途 | 缺省路径 |
|---|---|---|
| `IR-SBO_V4.2_validation_results/<crit>_configs.json` | reuse/both 的索引与权重 | `IR-SBO-research/extracted/V4.2_validation_results/` |
| `IR-SBO_V4.2_validation_results/<crit>_split.json` | 历史校准/评测划分与缓存哈希 | 同上 |
| `data/clevr4/<crit>_{image_embedding.npy,common_texts.npy,labels.txt}` | 真实缓存 | `Clustering & Few-shot/data/clevr4/` |
| `experiment_results/improvement/v5_0/reproduction/<crit>_configs.json` | NNLS 的基础配置（优先于 V4.2） | 本仓库 |

只跑 `recompute` 或 `nnls --v5-dir <v5 配置目录>` 时，不需要 V4.2 目录。
