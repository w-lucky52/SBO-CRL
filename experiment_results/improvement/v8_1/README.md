# V8.1 正式结果目录

本目录存放 V8.1 统一评测协议的正式实验结果、汇总表与图。V8.0 结果在 `../experiments/` 归档，未被覆盖。

## 目录

```
v8_1/
├── clevr4/{color,shape,texture,count}/{runs.csv,meta.json}
├── cards/{number,suits}/{runs.csv,meta.json}
├── scripts/summarize_v81.py     10 张汇总表
├── scripts/figures_v81.py       5 张图（300 dpi，英文标注）
├── summary/                     汇总表输出（t01–t10）
├── figures/                     图输出
└── *.log                        各条件运行日志
```

每条件 4,060 条记录（29 臂 × 20 种子 × 7 条任务），六条件合计 24,360 条，`meta.json` 中 `complete=true`。

## 复现

环境：`D:\ai-class\venvs\crl\Scripts\python.exe`（Python 3.10、numpy 1.26、scikit-learn 1.5.2，支持 `n_init='auto'`）。

```powershell
cd "D:\ai-class\SBO-CRL\Clustering & Few-shot"
$py = "D:\ai-class\venvs\crl\Scripts\python.exe"
$out = "D:\ai-class\SBO-CRL\experiment_results\improvement\v8_1"

& $py -u tools/run_v81_protocol.py --dataset clevr4 --criterion color   --data-dir data/clevr4 --out $out --suite all
& $py -u tools/run_v81_protocol.py --dataset clevr4 --criterion shape   --data-dir data/clevr4 --out $out --suite all
& $py -u tools/run_v81_protocol.py --dataset clevr4 --criterion texture --data-dir data/clevr4 --out $out --suite all
& $py -u tools/run_v81_protocol.py --dataset clevr4 --criterion count   --data-dir data/clevr4 --out $out --suite all
& $py -u tools/run_v81_protocol.py --dataset cards  --criterion number  --data-dir data/cards  --out $out --suite all
& $py -u tools/run_v81_protocol.py --dataset cards  --criterion suits   --data-dir data/cards  --out $out --suite all
```

汇总与绘图（在 `v8_1` 目录下）：

```powershell
cd "D:\ai-class\SBO-CRL\experiment_results\improvement\v8_1"
& $py scripts\summarize_v81.py
& $py scripts\figures_v81.py
```

`run_v81_protocol.py` 拒绝写入已存在的条件目录，重跑前需另起输出根目录或移走旧目录。正式日志与记录保留在本地，用于追溯。

## 运行耗时（本机，6 条件串行）

color 约 2 分钟、shape 约 4 分钟、texture 约 2 分钟、count 约 2.5 分钟、number 约 2.5 分钟、suits 约 2.5 分钟，六条件合计约 16 分钟（8 线程）。

## 汇总口径

按 `research/V8_1_PROTOCOL.md` 第 4 节：种子级均值与样本标准差；配对差值同种子；随机对照的 5 个选择种子先在评测种子内平均；三个 shot 分开报告后再等权平均；传导式与归纳式分别报告；失败行保留、不补零。t05 的 `k_cluster` 列为全池聚类的合成维度，归纳式少样本的实际维度随 shot 与种子变化，见 t08。

## 已知异常

Cards number 的少样本记录中 26 条 `lbfgs failed to converge`（random_text_none 22、synth_none 2、synth_center 2），全部为 1-shot，已按原样保留并在报告中披露（见 `summary/t09_quality.csv`）。

绘图口径：fig2 的点与误差棒都取自 `summary/t10_dataset_summary.csv`，即先按种子对条件取平均、再对 20 个种子算均值与样本标准差。