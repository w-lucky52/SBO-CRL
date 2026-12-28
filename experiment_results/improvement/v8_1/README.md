# V8.1 正式实验与表图复现

六个条件各有 4,060 条有效记录，合计 24,360 条。每个条件的 `runs.csv` 保存逐种子记录，`meta.json` 保存协议、版本和摘要。五张图及十张表分别位于 `figures/` 和 `summary/`。详见[实验分析](../../../docs/member4/results_zh.md)与[图注](../../../docs/member4/figure_notes.md)。

## 从现有记录重建表图

两个脚本均按脚本文件的父目录定位实验根目录。直接运行仓库内的脚本会向正式结果目录写入。以下命令在仓库根目录的 Windows CMD 执行，将记录和脚本复制到新的外部目录，保留仓库原件。请先确认目标目录不存在。需要 Python、NumPy 和 Matplotlib。

```cmd
set "V81_SRC=experiment_results\improvement\v8_1"
set "V81_REPLAY=%USERPROFILE%\SBO_V81_tables_01"
python -c "from pathlib import Path; import os,shutil; src=Path(os.environ['V81_SRC']); dst=Path(os.environ['V81_REPLAY']); dst.mkdir(parents=True,exist_ok=False); [shutil.copytree(src/n,dst/n) for n in ('clevr4','cards','scripts')]"
```

复制成功后执行以下命令。若目录已存在，请更换目标名称并重新复制。

```cmd
python "%V81_REPLAY%\scripts\summarize_v81.py" && python "%V81_REPLAY%\scripts\figures_v81.py"
python -c "from pathlib import Path; import os,csv; a=Path(os.environ['V81_SRC'])/'summary'; b=Path(os.environ['V81_REPLAY'])/'summary'; read=lambda p:list(csv.reader(p.open(encoding='utf-8-sig',newline=''))); files=sorted(a.glob('t*.csv')); diff=[p.name for p in files if read(p)!=read(b/p.name)]; print('Tables:',len(files),'Differences:',diff); raise SystemExit(len(files)!=10 or bool(diff))"
```

预期打印 `Tables: 10 Differences: []`。字体和绘图库版本可能影响 PNG 渲染。此过程只复核统计和绘图，不重新拟合模型。

## 从特征重跑全套实验

按[复现指南](../../../docs/reproduction.md)准备缓存和环境，执行[协议第 3 节](../../../research/V8_1_PROTOCOL.md)的 `--suite all` 命令。保留同一 CMD 窗口的 `RUN_ROOT` 变量，在六个条件全部完成后返回仓库根目录。以下命令将两个脚本复制到新结果旁边，再生成表图。

```cmd
python -c "import os,shutil; from pathlib import Path; dst=Path(os.environ['RUN_ROOT'])/'formal'; shutil.copytree('experiment_results/improvement/v8_1/scripts',dst/'scripts')"
python "%RUN_ROOT%\formal\scripts\summarize_v81.py" && python "%RUN_ROOT%\formal\scripts\figures_v81.py"
```

汇总脚本需要全套实验臂。三种主方法的[独立复现记录](../../leader_acceptance/v8_1_acceptance/README.md)单独保存。正式评测入口将 PyTorch 与数值线程池各限制为一个线程。V8.0 的计时实验对应[历史协议](../../experiments/v8_report/README.md)，不能用于推断 V8.1 的端到端加速。

## 汇总口径

按 `research/V8_1_PROTOCOL.md` 第 4 节：种子级均值与样本标准差；配对差值同种子；随机对照的 5 个选择种子先在评测种子内平均；三个 shot 分开报告后再等权平均；传导式与归纳式分别报告；失败行保留、不补零。t05 的 `k_cluster` 列为全池聚类的合成维度，归纳式少样本的实际维度随 shot 与种子变化，见 t08。

## 已知异常

Cards number 的少样本记录中 26 条 `lbfgs failed to converge`（random_text_none 22、synth_none 2、synth_center 2），全部为 1-shot，已按原样保留并在报告中披露（见 `summary/t09_quality.csv`）。

绘图口径：fig2 的点与误差棒都取自 `summary/t10_dataset_summary.csv`，即先按种子对条件取平均、再对 20 个种子算均值与样本标准差。
