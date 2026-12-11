# 历史实验追溯索引（非 V8.0 主实验）

此目录保留原始研究 ZIP 字节不变，manifest.json 列出 SHA-256、逐种子 runs.csv 路径及 Python 脚本路径。档案包含原始记录、脚本、协议和元数据，不包含原始缓存。不要将历史数据与 V8.0 主实验混合。独立复现必须使用相同缓存和依赖。

| 结论 | 对应档案 | 原始记录 / 脚本 |
|---|---|---|
| CLEVR4 V7.8 同维 Random 与随机正交投影 | v7_adaptive_compression.zip | results/<criterion>/runs.csv、run.py、analyze.py、protocol.json（528条） |
| Cards V7.8 同维 Random 与随机正交投影 | cards_v78_adaptive_validation.zip | cards_v78_validation/results/<criterion>/runs.csv、run.py、analyze.py（440条、5种子） |
| 完整白化和单独合成贡献 | v79_ablation.zip | v79_ablation/results/<criterion>/runs.csv、run.py、analyze.py（1008条） |
| 等预算、三划分、严格 PCA | v710_budget_repeat.zip | v710_budget/results/<split>/<criterion>/runs.csv、prepare.py、run.py、analyze.py（648条） |
| 归一化感知失败路径 | v711_normalization_aware.zip | v711_normaware/results/...、run.py、analyze.py |
| 能量阈值敏感性 | v8_preflight_audit.zip | results/sensitivity/<criterion>/runs.csv、sensitivity.py |
| 前序基线依赖 | v6_expanded_controls.zip、v7_mean_anchored_distillation.zip、cards_v7_frozen_validation.zip | 各自 README、原始运行和分析脚本 |

## 展开与重跑说明
将 ZIP 解压到独立工作目录（不覆盖仓库原始记录）。各档案 README 给出原始命令。`v7_adaptive_compression.zip` 无顶层目录，单独解压到 `v7_adaptive/`；`v8_preflight_audit.zip` 与 `v8_selection_and_efficiency.zip` 也单独解压到命名目录。其他档案保留内部顶层目录。V7.8 CLEVR4 的 analyze.py 接收 `v7_distill` 目录；Cards 的 analyze.py 接收 `cards_v7_validation` 目录；V7.9 分析脚本中 `/mnt/data/v7_adaptive`、`/mnt/data/cards_v78_validation` 需在**工作副本**替换为解压路径；V7.10 的分析依赖同级 `v79_ablation`。原始研究脚本仍是历史版本，路径修改不应改动算法、数据、协议或历史结果。以新输出路径重跑，勿复用不同输入的 checkpoint。各档案按历史研究口径保留，不声称已重新运行所有档案。

最终主结果：v8_0/results、summary.csv、by_dataset.csv；新增 main_by_criterion.csv 和 main_by_dataset.csv 是同一432条记录的只读汇总，不是新实验。V8.0 主表只使用 matched_full；历史 Random 不能冒充三种子 V8 主表对照。
