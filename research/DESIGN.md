# 语义基优化算法设计（第一阶段 V1.0）

> 状态：基础方法 + 可复现实验框架已实现，**未做任何有效性验证**。
> 本文档区分两类陈述：
> - **[事实]** 已由真实代码 / 真实缓存 / 真实运行确认；
> - **[假设]** 研究动机或待验证猜想，尚未被实验支持。

---

## 1. 背景与目标

原始 CRL（NeurIPS 2025）用 LLM 生成与条件相关的描述文本，取 VLM 的图像/文本嵌入，
构造条件表征：

```
R = I · Tᵀ          I ∈ ℝ^(N_img×d)，T ∈ ℝ^(N_text×d)，R ∈ ℝ^(N_img×N_text)
```

下游任务直接用 `R` 做聚类或 few-shot 分类。`T` 的每一列对应一条描述文本，
因此 **`T` 的行集合就是“语义基”**（一行文本 = `R` 的一列），`R` 的维度 = 文本条数。

本研究的目标：**在保留有效语义信息的前提下，筛掉潜在冗余的文本基列**，得到更紧凑的 `R`。

本阶段（V1.0）只做两件事：
1. 实现六种最小可用的筛选方法，统一接口、统一审计；
2. 建立与原始脚本等价的独立评测流程，把“能不能复现基线”这件事先钉死。

---

## 2. 动机证据（来自真实缓存，`tools/analyze_text_basis.py` 输出）

四个条件的文本基（缓存中的 `common_texts.npy`）全部满足 `‖t‖₂ ≈ 1`
（均值 1.0000，最大偏差 < 0.001，来自 float16 量化）。**[事实]**

### 2.1 各向异性：原始余弦相似度整体偏高

| 条件 | 文本数 | raw 余弦 均值 | std | p5 | p95 |
|---|---:|---:|---:|---:|---:|
| color | 108 | 0.8403 | 0.0391 | 0.7794 | 0.9032 |
| shape | 318 | 0.8636 | 0.0387 | 0.7961 | 0.9228 |
| texture | 80 | 0.9002 | 0.0278 | 0.8512 | 0.9414 |
| count | 60 | **0.9400** | 0.0216 | 0.9037 | 0.9741 |

去公共均值后：

| 条件 | centered 均值 | std | p5 | p95 |
|---|---:|---:|---:|---:|
| color | −0.0090 | 0.1650 | −0.1962 | 0.3385 |
| shape | −0.0023 | 0.1238 | −0.1679 | 0.2093 |
| texture | −0.0118 | 0.1400 | −0.1969 | 0.2272 |
| count | −0.0151 | 0.2322 | −0.3437 | 0.4143 |

**[事实]** 文本嵌入存在一个占据主导地位的公共方向：原始余弦的“基线水位”在 0.84–0.94，
条件越窄（count）水位越高。中心化后水位回到 0 附近，才有真正的区分度。

**[假设]** 这个公共方向会稀释条件信息，因此“去冗余”应该在中心化空间里判断，
而不是在原始空间。本阶段实现 `centered_dedup` 就是为了把这个假设变成可对照的选项，
**不代表它一定更好**。

### 2.2 同一阈值在不同条件下压缩程度差异巨大（`threshold_sweep.csv`）

原始空间、贪心去冗余、保留数量：

| 条件 | τ=0.90 | τ=0.92 | τ=0.95 | τ=0.97 | τ=0.99 |
|---|---:|---:|---:|---:|---:|
| color (108) | 37 | 61 | 84 | 100 | 102 |
| shape (318) | 98 | 134 | 210 | 248 | 287 |
| texture (80) | 13 | 24 | 54 | 71 | 79 |
| count (60) | **1** | **1** | 11 | 27 | 55 |

中心化空间：

| 条件 | τ=0.90 | τ=0.92 | τ=0.95 | τ=0.97 | τ=0.99 |
|---|---:|---:|---:|---:|---:|
| color (108) | 102 | 102 | 102 | 102 | 102 |
| shape (318) | 286 | 291 | 294 | 295 | 295 |
| texture (80) | 79 | 79 | 79 | 79 | 79 |
| count (60) | 58 | 60 | 60 | 60 | 60 |

**[事实]** 固定 τ 的原始余弦去冗余，在 count 上 τ=0.90 会把 60 条压到 1 条，
在 color 上只压到 37 条 —— 同一阈值在不同条件下的行为完全不是一个量级。

**[事实]** 中心化后，τ ∈ [0.90, 0.995] 几乎只删掉精确重复项（color 6 / shape 23 / texture 1 / count 0）。
换句话说，中心化把“阈值去冗余”的敏感区整体移到了 **0.80–0.90** 一带。
这为后续“自适应阈值”提供了明确的工作区间，但阈值该怎么定，本阶段不回答。

### 2.3 精确重复

| 条件 | 原始 | 去重后 | 重复组 |
|---|---:|---:|---:|
| color | 108 | 102 | 6（`red`/`pink`/`blue`/`green`/`yellow`/`ivory` 各 2 次） |
| shape | 318 | 295 | 20 组（`bucket`、`angular` 各 3 次，其余 2 次） |
| texture | 80 | 79 | 1（`slick`） |
| count | 60 | 60 | 0 |

**[事实]** 重复列在 `R` 中是完全相同的列，等于给该语义双倍权重；这是唯一一个
“删掉一定不损失信息”的筛选。所以 `exact_dedup` 被单独作为一个方法，而不是其他方法的预处理
（见 §5 控制变量）。

---

## 3. 六种方法

记文本矩阵 `T ∈ ℝ^(n×d)`，筛选结果为原始列索引集合 `A ⊆ {0..n-1}`，
最终使用的文本矩阵是 `T[A]`（**永远是原始向量，不做任何数值改写**）。

### 3.1 `off`

不筛选，`A` 用 `None` 表示。评测入口直接使用原始 `T` 对象，不重建索引数组。

> 实现约束：`resolve_texts()` 在 `indices is None` 时**原样返回输入对象**（`is` 判定为同一对象）。
> 不使用 `np.arange(n)` —— 索引会产生副本，BLAS 可能走不同内核，无法保证逐位相等。

### 3.2 `exact_dedup`

对 `T` 按行做**数值完全相等**判定（float64 逐元素相等，`±0` 先统一为 `+0`），
每组的首次出现位置进入 `A`，保持原始相对顺序。

```
uniq, first, inverse = unique(T, axis=0, return_index, return_inverse)
A = sort(first)
removed = {0..n-1} \ A
```

记录：`n_original`、`n_unique_vectors`、`n_duplicate_groups`、`kept_indices`、
`removed_indices`、每个重复索引对应的代表索引（`duplicate_pairs`）。

不使用任何浮点近似阈值 —— 近似判定属于 `cosine_dedup` 的职责。

### 3.3 `random`

从 `n` 条中等概率、**不放回**抽取 `k` 条：

```
rng = numpy.random.default_rng(selection_seed)
A = sort(rng.choice(n, size=k, replace=False))
```

用途：给所有“保留 k 条”的方法提供**同维度、同候选池**的公平对照。
`k == n` 时结果就是全部索引（打乱后再排序）。非法 `k`（非整数、`k<1`、`k>n`）直接抛 `ValueError`，
不做静默裁剪。

### 3.4 `cosine_dedup`

```
Ť_i = T_i / ‖T_i‖₂                     （零范数行 → 全零向量）
S_ij = ⟨Ť_i, Ť_j⟩ ∈ [−1, 1]
A = []
for i in 0..n-1:
    if A 非空 且 max_{j∈A} S_ij ≥ τ:  丢弃 i
    else:                            A.append(i)
```

按原始顺序贪心，**顺序依赖**是它的固有性质（诊断里显式记录 `greedy_order`）。
它只是一个基础去冗余基线，不声称最优。

### 3.5 `centered_dedup`

```
μ = mean(T, axis=0)
T̃ = T − μ
Ť = T̃ / ‖T̃‖₂                          （零范数行 → 全零向量）
S 与贪心规则同 cosine_dedup
```

关键约束：**`μ`/中心化/归一化只用于计算筛选依据**，输出索引仍指向原始 `T`，
最终参与 `R = I·T[A]ᵀ` 的是原始向量。**不对条件表征做任何额外 z-score 或其他归一化**。

零范数处理（[事实] 已测试）：
- 若某行 `‖T̃_i‖₂ ≤ 1e-12`（例如所有文本向量完全相同），归一化结果定义为全零向量；
- 该行与其他任何行的余弦相似度为 **0**，因此永远不会被判定为“冗余”；
- 全程无 NaN / Inf。

### 3.6 `semantic_repr`（Facility Location 贪心）

Facility Location 是经典的子模最大化目标（Krause & Golovin 等），
本方法只是把它用在 CRL 的文本基上，**不是原创基础算法**。

```
C_ij = max(0, S_ij)                    S 取 raw 或 centered
F(A) = Σ_i max_{j∈A} C_ij              空集时 F(∅) = 0
A = ∅
repeat k 次:
    Δ_j = Σ_i max(0, C_ij − 已覆盖_i)   （对所有 j ∉ A）
    j* = argmax Δ_j                     并列时取最小原始索引
    A ← A ∪ {j*}，更新覆盖 cover_i = max(cover_i, C_ij*)
```

- 目标函数单调非减、子模，贪心给出 `(1 − 1/e)` 近似保证；
- 记录每轮 `round_gains`、`cumulative_coverage`、最终 `final_coverage`、`selection_order`；
- 增益计算完全向量化：`Δ = max(C − cover[:,None], 0).sum(axis=0)`；
- 复杂度 `O(k·n·d + k·n²)`，`n ≤ 318` 时可忽略（实测四个条件全跑完 < 1 s）。

> 注意：`C_ii = 1`（归一化后自相似），所以选中 `j` 后它对自身的增益归零，
> 不会出现“同一向量反复提供增益”的情况。

---

## 4. 统一接口

```python
from text_selection import select_text_basis, resolve_texts

result = select_text_basis(
    text_embeddings,          # (n, d) array-like
    method,                   # off / exact_dedup / random / cosine_dedup / centered_dedup / semantic_repr
    threshold=None,           # 仅 cosine_dedup / centered_dedup
    keep_count=None,          # 仅 random / semantic_repr（与 keep_ratio 互斥）
    keep_ratio=None,          # 仅 random / semantic_repr
    selection_seed=0,         # 仅 random 使用；其他方法忽略
    similarity_mode="raw",    # 仅 semantic_repr 使用：raw / centered
)
texts_used = resolve_texts(text_embeddings, result)   # off 时返回原对象本身
R = img_features @ texts_used.T
```

`SelectionResult` 字段：

| 字段 | 含义 |
|---|---|
| `method` | 方法名 |
| `indices` | `np.int64` 数组；`off` 时为 `None` |
| `n_original` / `n_selected` | 原始 / 最终向量数 |
| `keep_ratio` | `n_selected / n_original` |
| `params` | 实际生效参数（含 `keep_ratio` → `keep_count` 的换算结果与规则名） |
| `diagnostics` | 方法专属诊断（删除索引、逐轮增益、阈值、零范数行数等） |

参数严格校验：方法不认识的多余参数（例如给 `off` 传 `threshold`）直接抛 `ValueError`，
避免“以为在筛选其实没生效”。

### 保留比例换算规则

`keep_ratio → keep_count`：`k = floor(r · n + 0.5)`，再裁剪到 `[1, n]`（规则名 `round_half_up_then_clip_1_n`）。
保证 `0 < r ≤ 1` 时至少保留 1 条、绝不超过原始数量，且结果可复现。

---

## 5. 控制变量原则

所有方法共同遵守：

1. **不看标签**：筛选只读 `T`，接口里根本没有图像特征或标签的参数。
2. **不看下游指标**：筛选在评测之前完成，选择过程与 KMeans / LogReg 完全解耦。
3. **不改图像特征**：`I` 全程只读。
4. **不改文本数值**：只输出列索引，`T[A]` 的每一行都是原始向量。
5. **不隐式去重**：除 `exact_dedup` 外，其余方法都在**原始候选池**上工作。
   若将来要做“去重 + 筛选”组合，必须用显式参数，并且随机对照组使用同一个池。
6. **随机对照同池同维度**：`random` 的 `k` 由被测方法实际保留数决定，
   保证对照组的候选池与维度完全一致。

---

## 6. 与原始脚本的接线方式（下一阶段执行，本轮不改）

原始两个入口各只有一处矩阵乘法，且都在归一化之前：

| 文件 | 位置 | 现状 |
|---|---|---|
| `sim_embedding.py` | L82 `img_features @ common_texts.T` | 聚类分支 |
| `linear_probe.py` | L92 `img_features @ common_texts.T` | Few-shot 分支 |

接入方式（各加 2–3 行，不改归一化）：

```python
from text_selection import select_text_basis, resolve_texts

result = select_text_basis(common_texts, method=args.text_select, ...)
texts_used = resolve_texts(common_texts, result)      # off 时就是原 tensor/数组
sim_features = img_features @ torch.from_numpy(texts_used).float().T
```

`off` 不变式（已在测试中固化）：
- `indices is None`；
- `resolve_texts` 返回输入对象本身；
- 原始归一化 / KMeans / 抽样 / 评价代码一行不改；
- 回归判据：`off` 的 20-seed 指标必须与 `experiment_results/baseline/` 一致（见 `EXPERIMENTS.md` §5）。

---

## 7. 已知局限

1. **顺序依赖**：`cosine_dedup` / `centered_dedup` 的结果依赖文本排列顺序，
   词表顺序来自 `more_data.py`，本身带有人工编排的语义分组倾向。
2. **阈值语义不一致**：raw 与 centered 的 τ 不在同一量纲上（工作区间分别是 0.90–0.99 与 0.80–0.90），
   跨方法比较时不能共用一个 τ 就宣布谁更好。
3. **`semantic_repr` 的目标不含任务信息**：Facility Location 只最大化“文本互相覆盖”，
   它选出的可能是“语义中心”而非“对下游最有判别力”的文本。这是设计选择，也是待验证假设。
4. **`T` 已归一化**：本阶段的余弦计算对缓存中“已 L2 归一化”的向量成立；
   若输入未归一化，代码仍会先做行归一化，行为一致。
5. **单一 VLM / 单一数据集**：所有结论只对 CLIP ViT-B/32 + Clevr4-10k 的缓存成立。
6. **不覆盖 few-shot 的尺度问题**：筛掉文本会改变 `linear_probe.py` 里“全局均值 + 行 std”
   归一化的分母，保留数 `k` 不同则特征尺度不同，跨 `k` 比较不能直接做（见 `EXPERIMENTS.md` §7）。

---

## 8. 事实与假设清单（V1.0）

**[事实]**
- 四种文本基的行范数均 ≈ 1；精确重复分别为 6 / 23 / 1 / 0 条。
- 原始余弦均值 0.8403 / 0.8636 / 0.9002 / 0.9400，中心化后 ≈ 0。
- 固定 τ=0.95 的原始余弦去冗余保留数为 84 / 210 / 54 / 11；中心化为 102 / 294 / 79 / 60。
- `off` 模式在 20 seed 下能复现基线（texture 聚类除外，见 `EXPERIMENTS.md`）。
- 六种方法、38 个单元测试全部通过；`n_selected < 2` 时 few-shot 被判为无效配置。

**[假设]**
- 去冗余 / 中心化能提升下游指标 —— **未被本阶段任何实验支持**，本阶段不宣称。
- 语义代表性筛选（Facility Location）比随机保留同样数量的文本更好 —— 仅有一个 3-seed 冒烟点，
  标准误远大于差异，**不能下结论**。
- 固定阈值不合适，需要按条件自适应 —— 动机证据充分，但自适应算法本阶段未实现。

---

## 9. V1.1 修正记录

### 9.1 评测入口改为原版 PyTorch 运算

V1.0 的 `run_selection_eval.py` 用 NumPy float32 做矩阵乘法与归一化，而原版
`sim_embedding.py` / `linear_probe.py` 用 PyTorch float32。V1.1 起，以下四步全部走 torch：

| 步骤 | 实现 | 对应原码 |
|---|---|---|
| 条件表征 | `img.float() @ text.float().T` | `sim_embedding.py:82`、`linear_probe.py:92` |
| 聚类归一化 | `x / torch.norm(x, p=2, dim=1, keepdim=True)` | `sim_embedding.py:85` |
| Few-shot 去均值 | `x - torch.mean(x)`（全局标量） | `linear_probe.py:93` |
| Few-shot 标准差 | `x / torch.std(x, dim=1, keepdim=True)`（默认 `unbiased=True`） | `linear_probe.py:94` |

保留的检查：聚类零范数行 → `InvalidNormConfig`；`n_selected < 2` 或常量行导致 std 为 0 →
`InvalidNormConfig`（标记为无效配置，不改归一化规则）。

原始 CLIP 参考线仍走原始脚本逻辑：raw 特征、**不做任何归一化**。

缓存 dtype 处理与原始脚本一致：缓存是 `float16`，原脚本
`torch.from_numpy(arr).type(torch.float32)` 是精确加宽；本实现
`arr.astype(np.float32)` → `torch.from_numpy` 得到同值张量，不引入额外预处理。

### 9.2 参数与输出修正

| 问题 | 修正 |
|---|---|
| `SelectionResult.summary()` 会被 `params` 覆盖 `keep_ratio` | 先写 params，再写派生量（`n_selected`/`keep_ratio`），派生量优先；阈值方法的 `keep_ratio` 不再是 `None` |
| threshold 未限幅 | 余弦域内限制 `-1 ≤ τ ≤ 1`，越界抛 `ValueError` |
| `selection_seed` 被 `int()` 静默截断 | 必须是 `int`/`np.integer` 且 `≥ 0`；`1.0`、`2.5`、`True`、`"3"` 全部报错 |
| 实际生效的相似度口径没记录 | `effective_similarity_mode`：`cosine_dedup→raw`、`centered_dedup→centered`、`semantic_repr→传入值`、其余为 `None`；写进 `params` 与 `diagnostics` |
| CSV 缺少实验配置字段 | 增加 `experiment_id`、`threshold`、`similarity_mode`、`selection_seed`、`keep_count`、`keep_ratio`、`compress_ratio`、`cluster_n_found` |
| 失败状态一刀切 | 区分 `ok` / `invalid_norm_config` / `invalid_params` / `algorithm_error` |
| 聚类退化无记录 | KMeans 后统计 `len(unique(labels))`，小于目标类别数时写 `warning` 与 `cluster_n_found` |
| 结果可能被覆盖 | 输出文件默认拒绝覆盖，需显式 `--overwrite` |

### 9.3 数值对齐实测

同一缓存、同一台机器：`R` 的 torch 与 numpy float32 matmul **逐位相同**（最大绝对误差 0.0），
差异只出现在归一化的归约顺序：聚类归一化最大 `3.0e-8`，few-shot 归一化最大 `4.8e-6`。
`argmax`（把条件表征当分类器用）在 10531 行上 100% 一致。

这也解释了下文 texture 的偏差：**不是运算路径写错，而是 1e-7 量级数值差异被 KMeans
放大成不同局部最优**（见 `EXPERIMENTS.md` §6.5）。

---

## 10. 实验协议（V1.1 正式确定）

### 10.1 同环境基线

所有对照必须与基线在同一 Python / PyTorch / NumPy / SciPy / sklearn / 线程配置下运行。
组长文档中的 baseline 数字只作为"复现参考"，不作为对照线。
本阶段已重算 20-seed 同环境基线（`experiment_results/improvement/v1_1/baseline/`）。

### 10.2 评测种子与筛选种子的区别

| 概念 | 作用 | 本阶段取值 |
|---|---|---|
| 评测种子（eval seed） | 决定 KMeans 初始化、few-shot 每类抽哪些样本 | **0, 1, 2** |
| 筛选种子（selection seed） | 只决定 `random` 抽哪几列 | **0, 1, 2, 3, 4** |

两者必须分开记录。`random` 的方差同时来自"抽到哪些列"和"下游怎么分"，只报一个数会低估方差。
其他方法对筛选种子不敏感（`selection_seed` 只影响 `random`）。

### 10.3 保留数量控制

- 候选池统一用完整缓存文本基（不隐式去重）。
- 固定容量实验一律用 `keep_count`，比例由 §4 换算规则生成：`floor(r·n + 0.5)` 再裁剪到 `[1, n]`。
  - 25%：color 27、shape 80、texture 20、count 15
  - 50%：color 54、shape 159、texture 40、count 30
  - 75%：color 81、shape 239、texture 60、count 45
- 100% 保留由 `off` 代表。
- 阈值方法保留数由数据决定，必须额外配**同 `keep_count`、同候选池**的随机对照，
  否则"阈值筛选效果好"可能只是"保留得少"。

### 10.4 原始归一化流程（不得改动）

```
聚类:     R = I·Tᵀ  →  row-L2 归一化                                    → KMeans
Few-shot: R = I·Tᵀ  →  R − mean(R)（全局标量） →  R / std(R, dim=1, unbiased)  → LogReg
```

两条分支口径不同，**不能互相套用**：V1.0 曾把 few-shot 的归一化误用于原始 CLIP 参考线，
导致 10-shot 从 70 变成 86，详见 `EXPERIMENTS.md` §6.1。
筛选改变 `k` 会改变 few-shot 的分母（行 std 与全局均值），因此**跨 `k` 比较必须固定归一化流程**。

### 10.5 探索性实验与正式实验

| | 探索性（本阶段） | 正式（后续） |
|---|---|---|
| 评测种子 | 0,1,2 | 0–19 |
| 筛选种子 | 0–4 | 0–4（随机方法） |
| 用途 | 发现现象、筛掉明显无效的配置 | 支撑论文结论 |
| 可否下结论 | **不可以** | 可以（配合均值、标准差、配对检验） |

### 10.6 测试集泄漏风险

- 所有筛选方法**只读文本特征**，不读标签、不读下游指标，接口层面就无法泄漏。
- 但**参数选择**（τ、k、similarity_mode）如果在下游指标上反复调，等于拿测试集选超参。
  本轮所有阈值/比例都是协议先定、或来自纯统计实验（实验 C 不跑下游），因此不构成泄漏；
  后续若要搜索参数，必须固定搜索集，或在报告中披露搜索空间。
- 文本基来自 LLM 词表，不依赖 Clevr4 标签；但词表顺序是人工编排的，
  dedup 结果依赖顺序（见 §7 局限 1），报告中必须说明。

---

## 11. V1.1 事实清单

**[事实]**
- torch 与 numpy 的 `R` 逐位相同；归一化差异 ≤ 4.8e-6。
- 同环境 20-seed 基线与文档：3 个条件逐位一致，texture 聚类差 0.17 NMI。
- texture 的 20 个种子里 16 个与基线日志逐位一致；1e-7 相对扰动会让其中 4 个种子翻转。
- 修正后共 51 个单元测试全部通过。

**[假设 / 待验证]**
- 探索性实验中任何方法间差异是否稳定 —— 3 个评测种子不足以判断。

---

## 12. V2.0：自适应冗余约束代表性筛选（ARRS）

> 名称：Adaptive Redundancy-Constrained Representative Selection。
> 这是课程研究中的**创新候选方案**，尚未完成学术首创性核查，也没有被证明有效。
> 本文档只描述它的数学定义与工程约束，不宣称任何性能收益。

### 12.1 为什么是"自适应阈值"（V1.1 的证据）

V1.1 的三条实测结果构成了本方法的动机：

1. 固定 τ=0.95 的压缩程度在四条件之间相差 4 倍（保留比例 0.78 / 0.66 / 0.68 / 0.18）。
2. `count` 的文本相似度整体更高（p5 = 0.9037），固定 τ ≤ 0.90 时实测只保留 1 条。
3. 同维度随机对照没有被任何去冗余方法稳定超过；代表性筛选的差值随保留比例反号。

**[假设]** 问题不一定在"要不要筛选"，而可能在"阈值是外生常量"：
一个在 color 上温和的 τ，在 count 上就是灾难。于是把 τ 定义成该条件自身相似度分布的
分位数，让压缩强度随分布一起移动。

这个假设只解释"为什么这么设计"，**不代表方法有效**。

### 12.2 `adaptive_dedup`：分位数阈值 + 贪心去冗余

给定文本矩阵 `T ∈ ℝ^(n×d)`，相似度口径 `mode ∈ {raw, centered}`：

```
S = cosine matrix(T, mode)        # raw: T 行归一化后点积；centered: 先减公共均值
P = { S_ij | i < j }              # 严格上三角：不含对角线，每对只取一次
τ = Quantile(P, q)                # numpy 线性插值（method="linear"）
A = []
for i in 0..n-1:
    if A 非空 且 max_{j∈A} S_ij ≥ τ:  丢弃 i
    else:                            A.append(i)
```

- `0 < q < 1`，默认 0.90。
- 单向量输入没有可用的向量对：直接保留该向量，`adaptive_threshold = None`，
  并在诊断里写明"quantile undefined"。
- 零范数/近零范数行沿用 V1.0 规则（归一化为零向量，与他人相似度记 0）。
- **不隐式执行精确去重**，不读标签、图像特征、下游指标。

**不能宣称**"同一 q 一定得到相同保留比例"——实验 D 显示 raw 口径下 q=0.90 的保留比例
在 0.278–0.488 之间，只有部分稳定性。

### 12.3 `fixed_rcs`：固定阈值 + 冗余约束的代表性筛选

代表性目标沿用 Facility Location：

```
C_ij = max(0, S_ij)
F(A) = Σ_i max_{j∈A} C_ij          F(∅) = 0
Δ(j|A) = F(A ∪ {j}) − F(A)
```

冗余度与约束：

```
r(j|A) = max_{a∈A} S_ja
候选 j 正常参与选择 ⟺  r(j|A) < τ      （A = ∅ 时全部候选合法）
```

每轮在合法候选中取 `Δ` 最大者；并列时取原始索引最小者。

**容量保障（fallback）**：若所有剩余候选都被约束挡住、但还没选满 k，
则依次按
1. 最大冗余度 `r(j|A)` 最小；
2. 覆盖增益 `Δ(j|A)` 最大；
3. 原始索引最小
选一个，并标记该轮为 fallback。

因此**最终集合不保证严格满足冗余约束**：fallback 会突破 τ。诊断里记录
`fallback_count / fallback_ratio / round_max_redundancy / fallback_flags`，
以及最终集合中 `S_ij ≥ τ` 的向量对数量 `n_pairs_over_threshold` 与比例。

输出索引按原始顺序排序；选择顺序另存于 `selection_order`。

### 12.4 `arrs`：把两者拼起来

```
τ = Quantile(P, q)                  # 与 adaptive_dedup 完全相同的阈值
A = fixed_rcs(T, k, τ, mode)        # 与 fixed_rcs 完全相同的选择逻辑（同一函数）
```

实现上 `arrs` 与 `fixed_rcs` 共用 `_representative_rcs(sim, k, tau)`，
只有 τ 的来源不同。**不变式**（已被单元测试固化）：
若把 `arrs` 实际算出的 τ 手动传给 `fixed_rcs`，两者输出必须逐位相同。

### 12.5 三者（与六种旧方法）的关系

|  | 阈值来源：固定 τ | 阈值来源：分位数 q | 无阈值（τ = ∞） |
|---|---|---|---|
| 贪心去冗余（无容量） | `cosine_dedup` / `centered_dedup` | **`adaptive_dedup`** | — |
| 代表性 + 容量 | **`fixed_rcs`** | **`arrs`** | `semantic_repr` |

关系可以概括成一句话：

- `adaptive_dedup` = `cosine_dedup` 的阈值换成该条件自己的分位数；
- `fixed_rcs` = `semantic_repr` 加一条硬冗余约束 + 容量兜底；
- `arrs` = `fixed_rcs` 的阈值换成该条件自己的分位数。

三者的消融意义：
- `fixed_rcs` vs `semantic_repr`：冗余约束本身有没有用；
- `arrs` vs `fixed_rcs`：自适应阈值有没有额外价值；
- `adaptive_dedup` vs `cosine_dedup`：自适应阈值在"不控容量"的场景下能否缓解跨条件压缩差异。

### 12.6 与已有算法的区别（不宣称首创）

- **Facility Location / 子模最大化**：经典问题，贪心给出 `(1−1/e)` 近似。
  本文只把它当作代表性目标，没有任何算法层面的改进。
- **MMR（Maximal Marginal Relevance）**：用 `λ·相关 − (1−λ)·冗余` 做加权折中，需要调 λ；
  本文用**硬约束 + 容量兜底**，不做加权融合，因此不存在 λ 这一超参，
  但换来了"约束被违反时需要解释 fallback"的代价。
- **DPP / 聚类中心 / 贪心去冗余**：都会惩罚相似度；本文的区别只在于
  **阈值来自当前条件的分位数**，而不是固定常数或全局超参。
- **与 CRL 的适配点**：文本基是 LLM 生成的词表，无标签；`R = I·Tᵀ` 是线性投影，
  筛掉一列等于去掉一个语义方向。方法只输出列索引，不动图像特征与文本数值。

结论：这是把"分位数自适应阈值 + 硬冗余约束 + FL 贪心 + 容量兜底"组合到 CRL 文本基筛选上的
工程方案，创新性需要靠消融实验和文献核查来支撑，而不是靠命名。

### 12.7 参数说明

| 参数 | 适用方法 | 含义 |
|---|---|---|
| `similarity_mode` | semantic_repr / adaptive_dedup / fixed_rcs / arrs | `raw` 或 `centered` |
| `quantile` | adaptive_dedup / arrs | 分位数 q ∈ (0,1)，默认 0.90 |
| `threshold` | cosine_dedup / centered_dedup / fixed_rcs | 余弦阈值 τ ∈ [-1,1] |
| `keep_count` / `keep_ratio` | random / semantic_repr / fixed_rcs / arrs | 目标容量（互斥） |
| `selection_seed` | random | 采样种子 |

参数冲突一律报错（例如给 `arrs` 传 `threshold`、给 `off` 传 `quantile`），不做静默忽略。

### 12.8 已知局限与待验证假设

**局限**

1. **fallback 可能主导行为**：实验 E 中 75% 保留时 ARRS 的 fallback 比例为 0.55–0.87，
   此时结果主要由"容量兜底"决定，**不能把性能差异归因于自适应冗余约束**。
2. 阈值仍是"分布的一个统计量"，不是"任务需要多少信息"；q 与保留比例没有解析关系。
3. 贪心选择与词表顺序相关（与 V1.0 的 dedup 同源问题）。
4. 只有 4 个条件、1 个数据集、1 个 VLM、3 个评测种子；不构成统计证据。
5. 词表来自 LLM，不同 prompt 下分位数阈值会整体平移。

**待验证假设**

- H1：分位数阈值能显著降低跨条件的压缩比例离散度（实验 D 支持方向，但只有 4 个点）。
- H2：冗余约束能提升同维度下的聚类/低样本性能（实验 E 未显示稳定方向）。
- H3：自适应阈值比固定阈值带来额外收益（需要 `arrs` vs `fixed_rcs` 的正式对照）。
- H4：fallback 比例低的配置才是有意义的配置（本阶段只是提出，未验证）。

---

## 13. V2.1：假设验证与方案收束

V2.1 不再新增算法。任务是把 V2.0 留下的两个假设拆开验证：
**(i) 分位数阈值能否在“平均压缩量相同”的前提下降低跨条件离散度；**
**(ii) 自适应筛选在下游是否优于同维度随机/代表性筛选。**

### 13.1 指标定义统一

```
keep_ratio        = k / M
compression_ratio = 1 - k / M
```

V1.0–V2.0 的 `compress_ratio` 字段实际写的是 `k/M`（等于 keep_ratio），已在
`v2_1/diagnostics/compression_fix/` 生成修正版，原文件未改动。

### 13.2 匹配平均保留比例的固定阈值（实验 F）

把“全局固定阈值”定义为一个在四个条件上**共享**的 τ：
在合法余弦范围内按 0.001 网格扫描（误差 > 0.001 时在 ±0.003 内以 0.0001 细化），
取使四条件**等权平均**保留比例与 adaptive_dedup 最接近的 τ（并列取较小 τ）。
匹配只使用文本特征与保留数量，不使用标签或下游指标。

这一步的意义：只有平均压缩量对齐，"自适应 vs 固定"才是公平对照。
但它是在**同一批四个条件**上匹配出来的，属于数据集内描述性比较，
**不能证明对未见条件的泛化能力**。

### 13.3 结论的判定标准（预先声明）

| 问题 | 判定依据 |
|---|---|
| 稳定性 | 四条件 keep_ratio 的 std(ddof=0) 与极差，同时报告平均保留比例 |
| 性能保持 | 相对 `off` 的配对差值 |
| 选择是否有效 | 相对**同 k 随机**的配对差值（20 个评测种子） |
| 自适应是否额外有价值 | `arrs`/`adaptive` 相对**同 k 代表性筛选（fixed_rcs/semantic）** |

**不允许**只用标准差或只用某个条件的最优值下结论；不允许拿不同 k 的两行对比。

### 13.4 本轮得到的判定

1. **raw 口径下，自适应阈值确实更稳**（std 0.033/0.077/0.071 vs 固定 0.178/0.228/0.227）；
   但 **centered 口径下反过来**（自适应 0.059/0.085/0.120 vs 固定 0.038/0.053/0.085）。
   “自适应更稳”是 raw 空间的性质，不是普适性质。
2. 固定阈值在匹配平均保留比例时，会把 count 压到 **1 条**（q=0.80 / 0.90），
   下游直接失效（只有 1 个簇、few-shot 归一化无定义）。这是“全局 τ 无法适配异构分布”的
   直接证据，也是自适应阈值唯一被修好的**机制性**问题。
3. 下游：`adaptive_dedup` 相对 `off` 在**本轮 12 个配置上**全部为负（不能外推为"压缩必然降低性能"），
   相对同 k 随机在 12 个聚类配置中 10 个为负（均值约 −0.71 个百分点 NMI），
   相对同 k 代表性筛选正负各半（均值约 +0.09）。**不支持“自适应筛选更优”**。
4. ARRS 的两个条件依赖现象在 20 seed 下**复现**（count/centered 正、texture/raw 负），
   但仅 count/centered/25% 这一格 fallback=0，其余高保留比例配置仍由容量兜底主导。

### 13.5 由此确定的方法定位

`adaptive_dedup` 的定位从"更好的筛选"调整为**“可控压缩”工具**：
它保证不同条件下压缩强度接近，代价是下游指标不比同 k 随机保留更好。
这个定位决定了它可以作为实验/工程手段（维度受控、成本极低），
但不能作为"精度提升"的创新点。

候选方案 A / B / C 的取舍与依据见 `EXPERIMENTS.md` §31。




---

## 14. V3.0：定稿

本轮不新增算法。研究方案正式确定为：

- **主方法**：`adaptive_dedup`（raw 余弦 + 分位数阈值 + 贪心去冗余）。
  贡献定位是**跨条件受控压缩**与"修掉固定阈值的极端压缩失败"，**不是精度提升**。
- **扩展研究**：`arrs`（自适应阈值 + 硬冗余约束 + 容量兜底）。
  作为条件依赖现象与 fallback 失效机制的案例，不作为主贡献。
- 其余七种方法（含 `semantic_repr`、`fixed_rcs`）保留为对照与消融对象。

### 14.1 方法边界（写进论文时必须同时给出）

1. 稳定性优势只在 **raw 空间**成立；centered 空间下固定阈值反而更稳。
2. 下游相对同 k 随机平均 −0.71 个百分点 NMI（12 组配置，20 评测种子）。
3. `q` 与性能不单调（shape 在 q=0.90 比 q=0.80 更差）。
4. ARRS 的收益只在 count/centered 出现，且高保留比例由 fallback 主导。
5. 未做跨数据集 / 跨 VLM 泛化，未做学术首创性核查。

### 14.2 交付物

| 文件 | 用途 |
|---|---|
| `research/RESULTS.md` | 结果摘要（组长 / 报告负责人） |
| `research/HANDOFF.md` | 交接文档（成员4 / 后续开发者） |
| `research/EXPERIMENTS.md` §33 | 审计与验收记录 |
| `experiment_results/improvement/v3_0/` | 审计产物、索引复用验证、结论数值 |

### 14.3 交接约定

- 新增方法只扩展 `text_selection/`，不改原始四个脚本与 `utils/`。
- 复现既有实验优先用 `reuse_selection_indices.py --mode reuse`（索引逐位一致）。
- 跨配置汇总按 `run_id` 去重；`degenerate_single_cluster` 与 `invalid_norm_config`
  不得当作性能数据使用。
