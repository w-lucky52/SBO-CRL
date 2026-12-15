# V8.0 补充实验与结果章节（成员4）

本目录是 V8.0 验收后成员4 负责部分的全部产出：补充对照、谱校准消融、效率核验、十张表、六张图、中英文结果与分析章节。

## 目录

| 路径 | 内容 |
|---|---|
| `v8_ablation/` | 六臂谱校准消融，6 条件 × 72 条 = 432 条逐种子记录 |
| `v8_controls/` | 同维度随机对照两组（random_text / random_orth × 无校准 / 白化），各 5 个选择种子；另加 `anchor`（V8.0）与 `pca`（严格未中心化 PCA）两个确定性参考臂，四个臂同脚本、同进程、同划分、同 k、同归一化、同谱校准。6 条件 × 264 条 = 1584 条，每行带 `n_calibrations`（0/1） |
| `v8_controls_legacy/` | 最早一版对照记录（1584 条）与旧 `t05`、旧 `fig6`。三处缺陷见报告第 5 节：基础转换自带一次校准、`random_orth` 少样本各池自用均值、参考臂重复行归一化。只作追溯，不得引用。第二次修订只动 `random_orth` 的聚类归一化顺序：投影 → 行 L2 → 谱校准 → 行 L2（第二次仅白化组），与 `synthesis.py` 冻结路径一致；被替换的中间版本记录不再保存，可在 git 历史里查 |
| `v8_efficiency/` | 单线程 CPU 计时 1134 条（`timings.csv`）与分项拆解 1260 条（`components.csv`），含两个 `meta.json` |
| `v8_summary/` | 十张最终表 `t01`–`t10` 与 `t10_environment.json`（表 9 的分项数据在 `v8_efficiency/components.csv`） |
| `v8_figures/` | 六张新图 `fig4`–`fig9`（PNG，英文标注，300 dpi） |
| `figures/`、`figures_en/` | 第一轮探索三图，中文标注版与英文标注版各一套（200 dpi） |
| `v8_report/` | 中英文结果与分析章节 |
| `v8_scripts/` | 汇总与绘图脚本 |

脚本文件：

- `Clustering & Few-shot/tools/run_v8_spectral_ablation.py` —— 六臂消融
- `Clustering & Few-shot/tools/run_v8_controls.py` —— 同维度随机对照 + 同进程 `anchor` / `pca` 参考臂
- `experiment_results/experiments/v8_scripts/summarize.py` —— 生成 t01–t10
- `experiment_results/experiments/v8_scripts/benchmark_components.py` —— 生成 `components.csv`（效率分项）
- `experiment_results/experiments/v8_scripts/figures_v8.py` —— 生成 fig4–fig9
- `experiment_results/experiments/scripts/figures.py` —— 生成第一轮三图（中文标注）
- `experiment_results/experiments/scripts/figures_en.py` —— 同一份数据出英文标注版，写入 `figures_en/`

两个评测脚本是新增文件，不改冻结代码：六臂与对照组都走现有 `SynthesisCandidate` / `ResponseCandidate` / `SpectralCalibration`；α = 0 臂用 `SpectralCalibration.fit(z, alpha=0)` 重建算子（冻结接口只暴露 `spectral=True/False`，没有 α 参数）。

`run_v8_controls.py` 的聚类归一化按冻结顺序走：投影 → 行 L2 归一化 → 谱校准 → 行 L2 归一化，第二次归一化只在白化组执行，无校准组停在第一步之后；谱算子拟合在已完成行归一化的校准集上，与 `synthesis.py` 一致。

## 复现

工作分支：`v8-exp`，从 `experiments`（`df3191f`）切出，已 cherry-pick `b79f02c`（V8.0 算法）与 `ab03134`（文档与主实验记录）。

```bat
cd "Clustering & Few-shot"
set OMP_NUM_THREADS=8
set MKL_NUM_THREADS=8
rem 指向你自己的 Python 3.10 环境
set PY=<你的虚拟环境>\Scripts\python.exe

rem 0. 测试与缓存校验
%PY% -m pytest tests -q

rem 1. 六臂消融（CLEVR4 用 data\clevr4，Cards 用 data\cards）
for %c in (color shape texture count) do %PY% tools\run_v8_spectral_ablation.py --criterion %c --data-dir data\clevr4 --out ..\experiment_results\experiments\v8_ablation
for %c in (number suits) do %PY% tools\run_v8_spectral_ablation.py --criterion %c --data-dir data\cards --out ..\experiment_results\experiments\v8_ablation

rem 2. 同维度对照（默认 5 个选择种子）
for %c in (color shape texture count) do %PY% tools\run_v8_controls.py --criterion %c --data-dir data\clevr4 --out ..\experiment_results\experiments\v8_controls
for %c in (number suits) do %PY% tools\run_v8_controls.py --criterion %c --data-dir data\cards --out ..\experiment_results\experiments\v8_controls

rem 3. 效率（单线程）
set OMP_NUM_THREADS=1
%PY% tools\benchmark_v8.py --repo .. --clevr data\clevr4 --cards data\cards --out ..\experiment_results\experiments\v8_efficiency

rem 4. 表格与图
cd ..\experiment_results\experiments\v8_scripts
%PY% summarize.py
%PY% figures_v8.py
```

评测脚本的输出目录必须事先不存在（`exist_ok=False`，防误覆盖）；`benchmark_v8.py` 允许已存在，重跑会覆盖 `timings.csv`。以上是 cmd 交互写法，存成 `.bat` 时把 `%c` 写成 `%%c`；不能用 PowerShell 跑（`for %c in (...)` 是 cmd 语法）。

重跑对照前若要保留旧数，先把 `v8_controls/` 改名存档；本轮修正版与旧版的差异见报告第 5 节"修正说明"。

`t01_reproduction.csv` 直接读 `experiment_results/baseline/baseline_summary.csv`（官方 20 种子、完整数据集），不再从 `runs/T1_*.csv` 混算；V8.0 匹配协议的行取自 `improvement/v8_0/`，两套协议在 `protocol` 列分开。

## 三条必须带上的口径

1. **主实验不重跑。** 主表只用 `v8_0/results/` 的 432 条原始记录，本轮只新增补充对照、消融、效率与图表。
2. **V7.8 历史数据不能与 V8.0 主实验混用。** 历史消融与随机对照单独报告，出自 `v8_0/v79_ablation/`、`v710_budget/`。
3. **效率数字必须连设备与版本报。** 本机 i7-14650HX / 15.7 GB / Windows 10（10.0.26300），Python 3.10.11 / NumPy 1.26.4 / PyTorch 2.14.1 / scikit-learn 1.5.2；与成员3 的 Linux 结果不同，原因见报告第 10 节。

## 表与文件

| 编号 | 内容 | 文件 |
|---|---|---|
| 表 1 | 复现（官方 20 种子 + V8.0 匹配） | `v8_summary/t01_reproduction.csv` |
| 表 2 | 主结果 | `t03_v8_main.csv` |
| 表 3 | 同维度对照 | `t05_controls_same_budget.csv` |
| 表 4、5 | 谱校准消融 | `t06_ablation.csv` |
| 表 6 | 分 shot | `t08_shots.csv` |
| 表 7 | 阈值敏感性 | `t09_sensitivity.csv` |
| 表 8 | 计算效率 | `t10_efficiency.csv`、`t10_environment.json` |
| 表 9 | 聚类路径分项耗时 | `v8_efficiency/components.csv` |
| — | 第一轮探索 | `t02_round1_exploration.csv` |
| — | 维度压缩 | `t04_compression.csv` |
| — | 等预算对照 | `t07_budget_control.csv` |

## 与既有材料的关系

- 方法章节、图 1–3、PPT 由成员3 提供，位于 `research/v8_materials/`。
- 图 1–3 的编号与最终排版由成员5 统一；图 4 与成员3 的图 2 内容相近，整合时择一即可。
- 第一轮探索实验（73 份 runs、3 张图）保留在本目录的 `runs/`、`figures/`、`summary/` 下，作为研究动机，不与本章主表混排。
