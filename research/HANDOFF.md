# 交接文档（SBO-CRL · 成员3 → 成员4）

> 本文件面向接下来的开发者（人或 AI），目标是**不看历史对话也能独立跑通实验**。
> 所有命令都在本机（Windows + PowerShell）实际执行过。
> 工作目录约定：`E:\WorkProjects\人工智能\SBO-CRL`，分支 `improvement`。

---

## 1. 项目背景与研究目标

课程项目：在 NeurIPS 2025 论文《Conditional Representation Learning for Customized Tasks》
（CRL）的基础上做改进。CRL 的做法是：

```
R = I · Tᵀ        I: 图像嵌入 (10531×512)    T: LLM 生成的描述文本嵌入 (M×512)
```

下游直接拿 `R` 做聚类 / few-shot 分类。`T` 的每一行是一条文本，也就是 `R` 的一个语义基；
**筛选 `T` 的行就等于筛选 `R` 的列**。

本项目的改进方向是**文本基筛选**：在不用标签的前提下，选 `T` 的一部分列，
在保留性能的同时压缩 `R` 的维度。已实现九种方法（§5），研究结论见 `RESULTS.md`。

**当前方案（V3.0 定稿）**：主方法 `adaptive_dedup`（按条件自身相似度分布取分位数作阈值），
扩展研究 `arrs`（自适应阈值 + 冗余约束代表性筛选），其余七种作为对照与机制分析。

---

## 2. 代码目录结构

```
SBO-CRL/
├── Clustering & Few-shot/           # 本项目所有改动都在这里
│   ├── image_embedding.py           # 原始脚本：CLIP 图像特征（不改）
│   ├── text_embedding.py            # 原始脚本：CLIP 文本特征（不改）
│   ├── sim_embedding.py             # 原始脚本：聚类入口（不改）
│   ├── linear_probe.py              # 原始脚本：few-shot 入口（不改）
│   ├── utils/                       # 原始工具（不改）
│   ├── data/clevr4/                 # 缓存特征（gitignore，不入库）
│   ├── text_selection/              # ★ 九种筛选方法
│   │   ├── config.py                # 参数/结果结构、校验、比例换算
│   │   ├── similarity.py            # 归一化、中心化、余弦、统计、贪心去冗余
│   │   ├── selectors.py             # 九种方法 + 统一入口
│   │   └── __init__.py              # 对外接口
│   ├── tools/
│   │   ├── analyze_text_basis.py    # 文本基统计（不跑下游）
│   │   ├── run_selection_eval.py    # 单次/多方法评测入口
│   │   ├── run_v1_1_experiments.py  # 历史：A/B/C 实验
│   │   ├── run_v2_0_experiments.py  # 历史：D/E 实验
│   │   ├── run_v2_1_experiments.py  # F/G/H 实验（复现主结果用这个）
│   │   ├── reuse_selection_indices.py  # ★ 保存索引的复用/重算入口
│   │   └── audit_v3_0.py            # ★ 结果审计（重复/有效性/规范记录）
│   └── tests/test_text_selection.py # 85 项单元测试
├── research/                        # 设计与实验文档
│   ├── DESIGN.md  EXPERIMENTS.md  PROGRESS.md
│   ├── RESULTS.md                   # 结果摘要（给组长/报告负责人）
│   └── HANDOFF.md                   # 本文件
└── experiment_results/improvement/  # 实验结果（v2_1 是主结果）
```

---

## 3. 环境

| 项 | 值 |
|---|---|
| Python | 3.13.9（`D:\anaconda3\python.exe`） |
| numpy / scipy / sklearn | 2.3.5 / 1.16.3 / 1.7.2 |
| torch | 2.15.0+cpu（评测只用 float32 CPU 运算） |
| 设备 | CPU；`OMP_NUM_THREADS=8`（影响 KMeans 局部最优，改动会改变个别种子） |
| 是否用 GPU | 不用；也不需要 CLIP/数据集 |

安装：`D:\anaconda3\python.exe -m pip install numpy scipy scikit-learn torch`（CPU 版即可）。
**不要**在评测里加载 CLIP：`sim_embedding.py` / `linear_probe.py` 原脚本会加载，本项目的新入口不会。

---

## 4. 缓存特征

目录：`Clustering & Few-shot/data/clevr4/`（被 `.gitignore` 忽略，需从组内网盘获取）。

| 文件 | 形状 / 格式 | 说明 |
|---|---|---|
| `<crit>_image_embedding.npy` | (10531, 512) float16 | CLIP ViT-B/32 图像特征，行 L2 ≈1 |
| `<crit>_common_texts.npy` | (M, 512) float16 | 文本基；M = 108 / 318 / 80 / 60 |
| `<crit>_labels.txt` | (10531,) 文本浮点 | 0–9 类标签 |

`crit ∈ {color, shape, texture, count}`。四个条件的图像特征文件相同（同一批图像）。
V2.1 记录的 SHA256 前 16 位（完整值见 `experiment_results/improvement/v2_1/validation/cache_hashes.json`）：

| 文件 | sha256[:16] |
|---|---|
| color_common_texts.npy | 0FA082AE516E57A7 |
| shape_common_texts.npy | A5B52BAD6565CA6D |
| texture_common_texts.npy | 556C110B45C02344 |
| count_common_texts.npy | 66FCA46DD65E5C51 |
| *_image_embedding.npy（四条件同） | E971B186BCE3A148 |

校验：
```powershell
cd "E:\WorkProjects\人工智能\SBO-CRL\Clustering & Few-shot"
Get-FileHash data\clevr4\color_common_texts.npy -Algorithm SHA256
```

---

## 5. 九种方法：接口与参数

```python
from text_selection import select_text_basis, resolve_texts

res = select_text_basis(
    T,                        # (M, 512)
    method="adaptive_dedup",
    threshold=None,           # 仅 cosine_dedup / centered_dedup / fixed_rcs
    quantile=0.90,            # 仅 adaptive_dedup / arrs
    keep_count=None,          # 仅 random / semantic_repr / fixed_rcs / arrs
    keep_ratio=None,          # 同上，与 keep_count 互斥
    selection_seed=0,         # 仅 random
    similarity_mode="raw",    # semantic_repr / adaptive_dedup / fixed_rcs / arrs
)
texts = resolve_texts(T, res)          # off 时返回 T 本身
R = img.float() @ torch.from_numpy(texts).float().T
```

| 方法 | 需要 | 说明 | 典型保留量（color） |
|---|---|---|---|
| `off` | — | 不筛选，`indices=None` | 108 |
| `exact_dedup` | — | 去掉数值完全相同的行 | 102 |
| `random` | keep_count/ratio, seed | 不放回采样，排序后返回 | 任意 |
| `cosine_dedup` | threshold | raw 余弦阈值贪心去冗余 | τ=0.95 → 84 |
| `centered_dedup` | threshold | 中心化后余弦阈值贪心去冗余 | τ=0.95 → 102 |
| `semantic_repr` | keep_count/ratio | Facility Location 贪心 | 任意 |
| `adaptive_dedup` | quantile, mode | 阈值 = 上三角相似度的分位数 | q=0.90 → 30 |
| `fixed_rcs` | threshold, keep_count, mode | FL + 硬冗余约束 + fallback | 任意 |
| `arrs` | quantile, keep_count, mode | 同 fixed_rcs，阈值来自分位数 | 任意 |

参数严格校验：给 `off` 传 `quantile` 会直接报错，不做静默忽略。

---

## 6. 数学原理

### 6.1 adaptive_dedup（主方法）

```
P = { S_ij | i < j }            # 上三角，排除对角线、每对一次
τ = Quantile(P, q)              # numpy 线性插值，默认 q=0.90
按原始顺序贪心：与任一已选向量余弦 ≥ τ 则丢弃，否则保留
```

变体：`similarity_mode="centered"` 时先减公共均值再算余弦（只用于筛选，输出仍是原始向量）。

### 6.2 fixed_rcs / arrs（扩展）

```
C = max(0, S)，F(A) = Σ_i max_{j∈A} C_ij
每轮在 r(j|A) = max_{a∈A} S_ja < τ 的候选中选覆盖增益最大者
若全部候选违反约束且未选满 k：选 r 最小 → 增益最大 → 索引最小，标记 fallback
```

`arrs` 与 `fixed_rcs` 共用实现，只把 τ 换成 `Quantile(P, q)`；给定相同 τ 两者输出逐位相同。

---

## 7. 评测命令（单条件 / 多方法）

```powershell
cd "E:\WorkProjects\人工智能\SBO-CRL\Clustering & Few-shot"
$env:OMP_NUM_THREADS="8"

# 单方法、20 个评测种子、聚类 + 1/5/10-shot
python tools\run_selection_eval.py --criteria color --methods adaptive_dedup --quantile 0.90 `
    --tasks cluster fewshot --num-seeds 20 --shots 1 5 10 --tag demo_adaptive

# 多方法对比（去冗余用 --threshold，容量法用 --keep-count）
python tools\run_selection_eval.py --criteria color shape `
    --methods off exact_dedup cosine_dedup random `
    --threshold 0.95 --keep-count 84 --selection-seeds 0 1 2 3 4 `
    --tasks cluster fewshot --num-seeds 3 --tag demo_compare
```

输出：`<tag>_runs.csv`（逐种子）、`<tag>_summary.csv`、`<tag>_selection.json`（索引与诊断）、
`<tag>_config.json`（环境）。**默认拒绝覆盖**，需要重跑请加 `--overwrite`。
`--out-dir` 可指定目录（默认 `experiment_results/improvement/eval/`）。

---

## 8. 20-seed 主实验复现

```powershell
cd "E:\WorkProjects\人工智能\SBO-CRL\Clustering & Few-shot"
$env:OMP_NUM_THREADS="8"

# F/G/H 全流程（约 15 分钟）
python tools\run_v2_1_experiments.py --stage fix f g h `
    --out-root ..\experiment_results\improvement\v2_1_repro
```

- `f`：匹配平均保留比例的固定阈值（约 40 s）
- `g`：adaptive_dedup 的 20-seed 下游对照（约 11 分钟）
- `h`：ARRS 两条件复核（约 4 分钟）
- `fix`：历史 `compress_ratio` 的修正副本

只跑 F 或 H 也可以：`--stage f` / `--stage h`。**目标目录已存在时会拒绝运行**，请换名或加 `--overwrite`。
20-seed 基线（`off`）在 `experiment_results/improvement/v1_1/baseline/`，已与本轮环境核对一致，可直接引用。

---

## 9. 已保存筛选索引的复用

索引保存在 `v2_1/adaptive_evaluation/G_diagnostics.json` 与 `v2_1/arrs_recheck/H_diagnostics.json`
（每个配置含 `keep_indices` / `selection_order` / 逐轮增益 / fallback / 缓存哈希）。

```powershell
# 列出可复用配置（experiment_id / method / variant / k）
python tools\reuse_selection_indices.py `
    --details ..\experiment_results\improvement\v2_1\adaptive_evaluation\G_diagnostics.json --list

# 模式 1：直接使用保存的索引复现（不跑筛选算法）
python tools\reuse_selection_indices.py `
    --details ..\experiment_results\improvement\v2_1\adaptive_evaluation\G_diagnostics.json `
    --experiment-id <上面列出的 id> --mode reuse `
    --cache-hashes ..\experiment_results\improvement\v2_1\validation\cache_hashes.json `
    --tasks cluster fewshot --shots 1 5 10 --eval-seeds 0 1 2 --tag reuse_demo

# 模式 2：按记录参数重新筛选，并与保存索引逐位比对
python tools\reuse_selection_indices.py `
    --details <json> --variant q0.90_raw --mode recompute --check-only --tag check_demo
```

两种模式都会校验：索引范围、唯一性、长度 = `n_selected`、候选池长度、缓存哈希。
`recompute` 会输出 `indices_match`（本机 210/210 一致；跨环境可能有差异，见 §14）。

---

## 10. 随机对照与配对统计规则

- **评测种子** 决定 KMeans 初始化与 few-shot 抽样；**筛选种子** 只决定 `random` 抽哪几列。
  两者必须分开记录（CSV 里是 `eval_seed` 与 `selection_seed`）。
- 配对差值：先对每个评测种子 e 求 `RandomMean(e) = mean_s RandomMetric(e,s)`，
  再算 `Delta(e) = Method(e) − RandomMean(e)`，最后对 20 个 `Delta(e)` 求均值/标准差。
  **不要把 5×20 当成 100 个独立样本。**
- 同维度对照必须 `n_selected` 相同；不同 k 的两行不能直接比较。
- 显著性：本轮只报 95% CI（t 分布），它只反映种子随机性，不代表数据集泛化。

---

## 11. 结果目录与 CSV 字段

```
experiment_results/improvement/
├── v1_1/   历史基线 + A/B/C 探索（3 seed）
├── v2_0/   历史 D/E 探索（3 seed，ARRS 首版）
├── v2_1/   ★ 主结果：F/G/H（20 seed）
│   ├── threshold_matching/F_matched.csv, F_stability.csv
│   ├── adaptive_evaluation/G_runs.csv, G_summary.csv,
│   │   G_paired_rows.csv, G_paired_summary.csv, G_diagnostics.json
│   ├── arrs_recheck/H_*.csv, H_diagnostics.json
│   ├── validation/{env.json, cache_hashes.json}
│   └── summaries/{G_key_table.csv, tradeoff.csv, H_recheck.csv}
└── v3_0/   ★ 本轮验收：validation/（审计、规范化记录、结论数值）、reuse/（索引复用测试）
```

关键字段：

| 字段 | 含义 |
|---|---|
| `keep_ratio` | k / M |
| `compression_ratio` | 1 − k / M（**不是** keep_ratio） |
| `experiment_id` | 筛选级标识（数据集/条件/方法/口径/τ/q/k/筛选择子） |
| `config_id` | 配置级标识（同一 run 可被多个配置引用） |
| `run_id` | 一次实际评测（selection + task + shot + eval_seed），**汇总去重用它** |
| `status` | ok / invalid_norm_config / invalid_params / algorithm_error |
| `validity` | 由 audit 生成：ok / degenerate_single_cluster / invalid_norm_config |
| `fallback_count` / `fallback_ratio` | 固定容量方法中突破冗余约束的轮数 |

---

## 12. 无效与退化实验

| 类型 | 判定 | 处理 |
|---|---|---|
| `degenerate_single_cluster` | 聚类可执行但 `cluster_n_found < 10` | 保留指标但必须标注，不能当性能 |
| `invalid_norm_config` | `n_selected < 2` 或行 std=0，few-shot 归一化无定义 | 指标留空，**不填虚构值** |
| `invalid_params` | 参数冲突/越界 | 行保留，注明原因 |
| `algorithm_error` | 其他异常 | 行保留，附异常信息 |

V2.1 的 G 里共 42 行 `invalid_norm_config` + 280 行单簇退化，全部来自 `count` 的 k=1 配置及其对照。
核查（务必用独立输出目录，默认目录里已有历史结果，直接跑会因覆盖保护而退出）：
```powershell
python tools\audit_v3_0.py --out-dir ..\experiment_results\improvement\v3_0\audit_check
```

---

## 13. 推荐复现顺序与可选扩展

1. `tools\analyze_text_basis.py`（1 分钟）——先确认缓存与相似度分布。
2. `tools\run_selection_eval.py --methods off`（20 seed，~1 分钟）——确认与 `v1_1/baseline` 一致。
3. `tools\run_v2_1_experiments.py --stage f g h`（~15 分钟）——主结果。
4. `tools\reuse_selection_indices.py --mode recompute --check-only`（~1 分钟）——确认能复现索引。

可选扩展（都属于**新研究**，需先评审）：
- 列级消融：按删除顺序逐条恢复文本，画性能–维度曲线。
- 跨数据集 / 跨 VLM 泛化。
- centered 口径的下游评测（Adaptive Dedup 的 V2.1 主实验只做了 raw；centered 仅出现在
  V2.0 的 3-seed 探索与 V2.1 的统计实验中，不能据此判断 centered 的下游表现）。

---

## 14. 已知问题与局限

1. **跨环境索引差异**：独立复测中 210 个配置有 12 个（主要是 `semantic_repr` / `arrs`）
   索引不同，源于贪心并列时浮点比较的差异。本机复算 210/210 一致。
   **不要为此修改算法规则**；复现时优先用 `reuse` 模式。
2. `OMP_NUM_THREADS` 会改变 KMeans 的局部最优，进而改变个别种子的指标。
3. 固定阈值匹配是 in-sample（四个条件参与匹配），不能外推。
4. Color 与 Shape 的 10-shot 已饱和（≥ 91%）；texture/count 仍只有 36–46%。`q` 与性能不单调。
5. 词表顺序影响贪心去冗余；ARRS 的 FL 也受顺序影响（并列时用索引，影响较小）。
6. `.gitignore` 的 `*.log` 会忽略 `experiment_results/improvement/**/*.log`；
   若要把日志入库需显式 `git add -f` 或改规则（改动前请评审）。
7. Git 身份邮箱疑似笔误，**未修改**，等负责人确认（不在仓库文档中记录具体地址）。

---

## 15. 不允许修改的基线文件

以下文件属于原始 CRL 基线或公共配置，**不得修改**：

```
Clustering & Few-shot/sim_embedding.py
Clustering & Few-shot/linear_probe.py
Clustering & Few-shot/text_embedding.py
Clustering & Few-shot/image_embedding.py
Clustering & Few-shot/utils/parse.py
Clustering & Few-shot/utils/evaluation.py
Clustering & Few-shot/utils/more_data.py
Clustering & Few-shot/utils/clevr4.py
requirements-baseline.txt
.gitignore
experiment_results/baseline/**
experiment_results/improvement/v1_1/**   # 历史实验记录，只读
experiment_results/improvement/v2_0/**   # 同上
experiment_results/improvement/v2_1/**   # 主结果，只读（新实验请写新目录）
```

需要新增筛选方法时，只在 `text_selection/` 里扩展，并在 `config.py` 的 `METHODS` 注册；
不要改 `sim_embedding.py` / `linear_probe.py` 的归一化与评测逻辑。
