# Cards 实验交接说明（成员4）

> 用途：把第二轮方法（Response-Count + VRN）扩展到 Cards 数据集。
> 本轮只做了**兼容性冒烟**（合成缓存），未使用真实 Cards 数据，也未产出正式结果。
> 正式实验由成员4执行。

---

## 1. 为什么 Cards 需要单独处理

| 差异 | Clevr4-10k | Cards |
|---|---|---|
| 条件 | color / shape / texture / count | **number / suits** |
| 图像来源 | 单一 pictures 目录 | 按 number/suits 分目录 |
| 类别数 | 10 | number=13、suits=4 |
| 标签 | 0–9 连续 | **非连续**（原始标签未必从 0 开始） |
| 文本基规模 | 108/318/80/60 | 由 `utils/more_data.py` 的词表决定 |

关键点：**标签只用于下游评测**。Cards 的非连续标签经 `map_labels` 映射为 0..C−1，
原始标签与映射关系完整保存；筛选、分组、权重、全局均值都不读标签。

---

## 2. 缓存放置

与 Clevr4 相同的命名约定，放到 `Clustering & Few-shot/data/cards/`：

```
data/cards/
├── number_image_embedding.npy   (N, 512) float16/float32
├── number_common_texts.npy      (M_number, 512)
├── number_labels.txt            (N,)  任意整数（可非连续）
├── suits_image_embedding.npy
├── suits_common_texts.npy
└── suits_labels.txt
```

生成方式（原始脚本，不改动）：

```powershell
cd "E:\WorkProjects\人工智能\SBO-CRL\Clustering & Few-shot"
python image_embedding.py --gpu 0 --data_path "<Cards 根目录>" --dataset cards --criterion number
python text_embedding.py  --gpu 0 --data_path "<Cards 根目录>" --dataset cards --criterion number
# suits 同理；注意脚本把结果写到 ./data/<dataset>/ 下，需要自行移动到 data/cards
```

如果已经有 `cards` 缓存，直接按上面的目录放入即可，无需重新提取 CLIP 特征。

---

## 3. 运行命令

```powershell
cd "E:\WorkProjects\人工智能\SBO-CRL\Clustering & Few-shot"
$env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"; $env:OPENBLAS_NUM_THREADS="1"

# Cards 没有 V4.2 历史配置，必须用 recompute 模式
python tools\run_v5_0_experiments.py --stage reproduce --mode recompute `
    --dataset cards --criteria number suits `
    --data-dir data\cards `
    --eval-seeds 0 1 2 --shots 1 5 10 `
    --out-root ..\experiment_results\improvement\v5_0_cards
```

说明：

- `--mode recompute` 不读取 V4.2 配置；`reuse`/`both` 需要 `--v4-dir` 且只适用于 Clevr4。
- 校准划分仍是 `default_rng(20261210)`、前 20%；条件级 M 与 k 自动计算（k = round-half-up(0.5M)）。
- 小数据集上几何诊断的锚点会自动按比例缩小（Clevr4 固定 128/1024）。

---

## 4. 本轮已做的兼容性冒烟

用**合成缓存**（N=60，dim=8；number 5 类、标签 [3,7,9,11,13]；suits 4 类、标签 [1,2,5,8]）
跑通整条链路：

- `load_dataset` 正确读取 `number_*` / `suits_*`；
- `map_labels` 把非连续标签映射为 0..C−1，`n_classes` = 5 / 4；
- 校准/评测划分互斥（48 评测样本）；
- response 筛选、分组、数量补偿、VRN、聚类与 1-shot 全部可运行；
- 输出 `{crit}_runs.csv / _configs.json / _split.json / _failures.json`。

冒烟不产生研究结论；真实 Cards 数据上的结果需要成员4重新跑。

---

## 5. 验收标准（建议）

1. 两个条件都跑完 19 个配置、无 `algorithm_error`；
2. `status` 中 `degenerate` 的比例（簇数 < 类别数）单独统计，不混进均值；
3. 每个条件的 `M`、`k`、类别数写入 `{crit}_split.json`；
4. 报告 Random（101/102/103）与 Response-Count 的配对差值；
5. 若某个条件下 `k < 2`（文本基很少），VRN 会显式报 `invalid_norm_config`，
   这是预期行为，不要伪造指标。

---

## 6. 注意

- Cards 的词表来自 `more_data.py`，`number` 的条件文本是 "objects with the count of …" 一类，
  与 Clevr4 的 count 不同；跨数据集不要直接比较数值。
- Cards 图像数量与 Clevr4 不同，20 个评测种子仍然共享同一批图像，不能当 20 个独立数据集。
- 不要修改 `response_selection/` 的算法逻辑；如需要新协议，请在 `tools/` 新加脚本。

---

## 7. 指标口径提醒（V5.0.1）

- 报告里的「ACC」默认指**聚类 ACC**（仅 `task=cluster` 的行）；Few-shot 的准确率必须写成
  `1-shot / 5-shot / 10-shot ACC`，两者数值尺度不同（聚类约 25–90，Few-shot 约 30–95），不能混用。
- 每条记录带 `run_id`；`failures.json` 只收 `invalid_norm_config` / `algorithm_error`，
  `degenerate` 行保留在 `runs.csv` 但不进均值。
