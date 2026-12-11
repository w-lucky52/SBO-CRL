# V5.1 算法说明：Residual Response Selection

> 阶段：H1 第一阶段（固定 r=1 的最小实现）。
> 代码：`response_selection/response.py::residual_similarity`、
> `response_selection/selectors.py`（selector `response_residual`）。
> 本轮不实现 H2/H3，不改补偿与 VRN 的数学定义。

---

## 1. 定义

输入：校准集响应矩阵 `R_cal ∈ R^{N_cal×M}`（`R = I·Tᵀ`），保留数 `k`。

1. 对 `R_cal` 的**每一列**中心化：

   ```
   X = R_cal − mean(R_cal, axis=0)
   ```

2. 对 `X` 做 SVD：

   ```
   X = U S Vᵀ,   v1 = Vᵀ 的第一行（长度 M）
   ```

3. 构造残差响应矩阵（去掉第一主方向）：

   ```
   X_res = X − (X v1) v1ᵀ
   ```

4. 计算 `X_res` 各列之间的 Pearson 相关系数：

   ```
   S_res[i, j] = corr(X_res[:, i], X_res[:, j])
   ```

   `X_res` 的列均值仍为 0（中心化在移除投影后保持不变），因此相关系数等于列向量的余弦；
   不做绝对值。

5. 用原有 Facility Location 贪心（`text_selection.selectors._facility_location`）
   在 `S_res` 上选 `k` 个代表语义基：

   ```
   idx = FL(S_res, k)
   ```

固定 `r = 1`，不搜索、不白化、不按条件调整。

---

## 2. 与下游的隔离

**残差只决定"选哪些列"**，其余环节一律保持原样：

| 环节 | 使用什么 |
|---|---|
| 筛选索引 | 残差响应相关 `S_res` |
| 下游表征 | **原始**响应矩阵 `R`（不投影、不去方向） |
| 分组（assignment=response） | **原始**响应 Pearson `S` |
| 数量/幅度补偿 | 原公式（`sqrt(m_j)` / 方差比） |
| Few-shot 归一化 | 原 VRN，未改 |
| 评测 | 原协议（校准 20% / 评测池 80%） |

这样 H1 的收益/损失只能来自"换了一个筛选目标"，不会与补偿或归一化混淆。

---

## 3. 接口

```python
from response_selection import residual_similarity, select_indices

S_res, diag = residual_similarity(R_cal, rank=1)
idx = select_indices("response_residual", n_texts=M, keep_count=k,
                     response_residual_sim=S_res)
```

诊断字段：`rank`、`removed_variance_ratio`、`top_singular_values`、
`residual_norm_ratio`、`n_constant_columns_after`，以及
`definition` / `abs_used: false` / `labels_used: false`。

---

## 4. 实验 ID

`RunConfig` 新增 `residual_rank`（默认 0）：

- 仅当 `selector == "response_residual"` 时写入 `as_dict()` 并参与 `config_id`；
- 因此 `residual_rank=1` 与 `residual_rank=2`、以及 raw response 的 ID 都不会冲突；
- 其余配置的 `config_id` 与 V5.0 保持一致（不因新增字段而改变历史 ID）。

---

## 5. 约束

- 不使用标签：残差、相关系数、筛选全程只用校准集图像与文本；
- 不按条件调参：四个条件共用 `r=1`；
- 不改补偿/VRN：保持 V5.0.1 的定义；
- 不以正收益为目标：判据预先固定，未达标即记录否定结果。
