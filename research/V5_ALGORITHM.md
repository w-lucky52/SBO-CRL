# 第二轮算法设计：Response-Count + VRN

> 模块：`Clustering & Few-shot/response_selection/`
> 研究者：成员 3 ｜ 集成版本：V5.0 ｜ 状态：工程集成完成，等独立审查
> 定位：**在 V3.0.1（文本相似度筛选）之上的第二轮创新**，不是对原 CRL 的替代。

---

## 1. 动机

第一轮（V3.0.1）表明：只按**文本**相似度筛选语义基，能压低跨条件压缩差异，但下游不优于同维度随机。
原因之一是筛选完全看不到图像——文本相近的语义基，在图像响应上未必冗余。

第二轮把筛选依据换成**图像响应相似度**（响应 = `I·Tᵀ` 的列），并引入两个补偿：
把"被代表掉的语义基"的数量与响应幅度信息折算进保留维度，再用 **VRN** 做与之一致的归一化。

主方法名：**Response-Count + Virtual Replication Normalization (VRN)**。

---

## 2. 符号

| 符号 | 含义 |
|---|---|
| `I` | 图像特征 (N×d) |
| `T` | 语义基文本特征 (M×d) |
| `R = I·Tᵀ` | 响应矩阵 (N×M)，一列对应一个语义基 |
| `cal` / `ev` | 校准图像索引 / 评测池索引（互不相交） |
| `idx` | 保留的语义基索引 (k,) |
| `m_j` | 第 j 个保留语义基所代表的原始语义基数（组大小） |
| `M` | Σ m_j = 原始语义基总数 |

---

## 3. 图像响应相似度

```
R_cal = I_cal · Tᵀ
Sr_ij = Pearson( R_cal[:, i], R_cal[:, j] )
```

实现：先对 `R_cal` 的每一列中心化，再在列之间做余弦（余弦 = 中心化后的相关系数）。

- **不使用绝对值**；负相关保持负号。
- 常量响应列 → 中心化后为零向量 → 与所有语义基（含自身）相关系数记 0；
  数量与索引写入诊断（`n_constant_columns` / `constant_indices`）。
- 只使用**无标签**校准图像；标签不进入筛选、分组、权重与全局均值。
- 与 V4.2 `run.py` 第 38 行 `Sr = cosine_similarity((Rc - Rc.mean(0)).T)` 逐项一致。

代码：`response_selection/response.py::response_matrix / centered_pearson`。

---

## 4. 代表性语义基筛选

复用 V3.0.1 的 Facility Location 贪心（`text_selection.selectors._facility_location`），
选择依据四选一：

| selector | 相似度 | 说明 |
|---|---|---|
| `off` | — | 保留全部 |
| `text` | 文本余弦 `similarity_matrix(T,"raw")` | 第一轮的做法 |
| `response` | 上面的 `Sr` | 第二轮主方法 |
| `random` | — | 固定种子，随机对照 |

保留数量 `k = ratio_to_count(ratio, M)`（四舍五入后裁剪到 `[1, M]`，锁定期 50%）。

代码：`response_selection/selectors.py::select_indices`。

---

## 5. 分组与数量补偿

把每个原始语义基分配给**相似度最高**的保留语义基：

```
a = argmax(S[:, idx], axis=1)      # S 为 text 或 response 相似度
a[idx] = arange(k)                 # 代表强制自归属
m_j = |{i : a_i = j}|
```

约束（全部由断言/异常保证）：`m_j ≥ 1`、`Σ m_j = M`、确定性（argmax 并列取最小列）。

权重：

```
w_j = sqrt(m_j)
```

保留全部语义基时 `m_j ≡ 1`，所有权重为 1（恒等性质，见 §8）。

代码：`response_selection/grouping.py::assign_groups / group_counts / count_weights`。

---

## 6. 响应幅度补偿（仅聚类）

```
v_i = Var(R_cal[:, i])                       # 每个语义基的响应方差（ddof=0）
w_j = sqrt( Σ_{i∈group j} v_i / v_{idx_j} )
```

- 代表列的方差必须 `> 1e-16`，否则抛 `ValueError`（不静默兜底）；
- 非有限值直接拒绝；
- 该方法**只用于聚类**；不自行引入未经验证的 Few-shot 归一化
  （配置校验会拒绝 `weight="amplitude"` 与 `normalization="vrn"` 的组合）。

代码：`response_selection/grouping.py::amplitude_weights`。

---

## 7. NNLS 几何优化（可选扩展，非默认）

V4.3 探索的方法，作为"几何保持"消融保留：

```
pairs            : 16384 个互不相同的无序校准索引对（seed 20261212）
X                = (R_cal[p0] − R_cal[p1])²          # (16384, M)
target           = X.sum(axis=1)                      # 原始平方距离
u                = argmin_{u≥0} ||X[:, idx]·u − target||    # 列先按范数归一化
w                = sqrt(u)，active = #{w > 1e-10}
```

同时提供 `scale_only` 对照（单一全局尺度）。只报告几何与聚类，不用于 Few-shot。
**不作为默认算法，也不宣称稳定下游收益**。

代码：`response_selection/nnls.py`。

---

## 8. VRN：虚拟复制归一化（严格复现 V4.2 `fewfeat`）

对每个保留语义基赋予其代表的原始维度数 `m_j`，`M = Σ m_j`：

```
μ   = Σ_a Σ_j m_j r_aj / (N_cal · M)          # 只用校准集拟合的全局标量均值
μ_i = Σ_j m_j r_ij / M                        # 当前样本的加权行均值
σ_i = sqrt( Σ_j m_j (r_ij − μ_i)² / (M − 1) )
z_ij = sqrt(m_j) · (r_ij − μ) / σ_i
```

- `μ` **只在校准集**上拟合；`σ_i` **只用当前样本自身**计算；
- 禁止"先乘 `sqrt(m_j)` 再用旧版 Few-shot 归一化"——那与虚拟复制不等价；
- `M < 2`、`σ_i = 0`、计数非整数、非有限值 → 抛 `VRNFailure`，不做兜底。

### 恒等性质（已被单元测试固化）

1. **显式复制等价**：把每个保留列重复 `m_j` 次后做普通 z-score，与 VRN 的 Gram 矩阵相同
   （`z zᵀ` 一致，误差 < 1e-4）；V4.2 自带的 2×2 例子也复现。
2. **完全重复特征的数量补偿等价**：若组内成员与代表完全相同，
   `sqrt(m_j)·v` 的内积/距离与显式复制 `m_j` 份完全一致。
3. **无压缩恒等**：`m_j ≡ 1` 且 `cal = x` 时，VRN 等于项目原有的
   `normalize_for_fewshot`（全局减均值 + 行 std，ddof=1）。

代码：`response_selection/vrn.py`。

---

## 9. 接口与命令

```python
from response_selection import (
    RunConfig, calibration_split, map_labels, cache_hashes,
    response_matrix, centered_pearson, response_variance,
    select_indices, text_similarity, build_groups,
    vrn_transform, vrn_diagnostics,
    calibration_pairs, amplitude_nnls, scale_only_weights, anchor_split, geometry,
)

cal, ev, split = calibration_split(N, seed=20261210, fraction=0.2)
y, label_map = map_labels(labels)
R = response_matrix(img, texts)
Sr, diag = centered_pearson(R[cal])
idx = select_indices("response", n_texts=M, keep_count=k, response_sim=Sr,
                     text_sim=text_similarity(texts))
cnt, w, gdiag = build_groups(Sr, idx, "count", response_var=response_variance(R[cal]))
z = vrn_transform(R[np.ix_(cal, idx)], R[np.ix_(ev, idx)], cnt)
```

完整复现：

```powershell
cd "E:\WorkProjects\人工智能\SBO-CRL\Clustering & Few-shot"
$env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"; $env:OPENBLAS_NUM_THREADS="1"
python tools\run_v5_0_experiments.py --stage reproduce --mode both
python tools\run_v5_0_experiments.py --stage nnls
```

---

## 10. 与 V4.2 / V4.3 定义的一致性

| 环节 | V4.2/V4.3 源码 | V5 实现 | 校验 |
|---|---|---|---|
| 响应矩阵 | `build_representation(I,T)` | `response_matrix` | 同 torch float32 再转 float64 |
| 响应相似度 | `cosine_similarity((Rc-Rc.mean(0)).T)` | `centered_pearson` | 测试 `pearson_matches_manual` |
| 筛选 | `_facility_location(St/Sr, k)` | `select_indices` | 复算 19/19 索引一致（color 冒烟） |
| 分组 | `argmax(S[:,idx]); a[idx]=arange` | `assign_groups` | 同规则；并列取最小列 |
| 数量权重 | `sqrt(bincount)` | `count_weights` | 同式 |
| 幅度权重 | `sqrt(bincount(weights=v)/v[idx])` | `amplitude_weights` | 同式，零方差抛错 |
| VRN | `fewfeat` | `vrn_transform` | 手算公式测试 + Gram 等价 |
| NNLS | `fit()` 列归一化 + `nnls` | `scaled_nnls` | 合成数据精确恢复测试 |
| 校准划分 | `default_rng(20261210)` 前 20% | `calibration_split` | 2106/8425、互斥 |
| 锚点 | `default_rng(20261211)` | `anchor_split` | 128 / 1024 |

V4.2 的 `fewfeat` 使用 `(x-rm)²` 而非 `((x-rm)²*cnt)`？——两者都乘了 `cnt`；
V5 与 V4.2 逐项一致（`((x-rm)**2 * cnt).sum`）。

---

## 11. 不使用什么

- 不使用标签做筛选、分组、权重、全局均值；
- 不使用相关系数绝对值；
- 不引入未验证的幅度补偿 Few-shot 归一化；
- 不把 NNLS 作为默认；
- 不宣称几何改善等于下游提升。
