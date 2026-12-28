# SBO-CRL V8.1 统一评测协议

冻结算法沿用 `v8.0.0`（`730d404`），评测入口来自 `65ebaeb`。本轮未按评测结果重选算法或超参数。[正式实验](../experiment_results/improvement/v8_1/README.md)和[独立复现](../experiment_results/leader_acceptance/v8_1_acceptance/README.md)均已完成。

## 1. 新旧协议

| 项目 | V8.0 matched protocol（保留） | V8.1 |
|---|---|---|
| 主对照 | matched_full | 同模式 CRL，归纳式采用训练集均值 |
| 样本池 | 20% 无标签校准、80% 评测 | 完整缓存数据集，原始缓存行序 |
| 聚类 | KMeans, 3 seeds, n_init=10 | KMeans, seeds 0–19, n_init='auto'，完整样本 |
| SBO-CRL 聚类表征拟合 | 20% 校准特征 | 完整样本无标签特征 |
| 少样本划分 | 80% 内按类抽样 | 固定 seeds 0–19，每类 1/5/10 个训练样本，其余全部测试 |
| 少样本无标签适配 | 独立校准集 | 同时报告 full-pool transductive / training-only inductive |
| 分类器 | LogisticRegression(max_iter=1000) | 不变 |
| 合成参数 | 97% residual-energy prefix, alpha=.25, ridge ratio=.1 | 不变；每个拟合集重新确定实际 rank |

协议的官方代码依据为冻结仓库中的 `Clustering & Few-shot/sim_embedding.py` 和 `linear_probe.py`：两者分别使用 20 次 KMeans 和每类随机抽样 + 20 次逻辑回归；原始 CRL 聚类逐行 L2，Few-shot 使用全池标量均值和逐行样本标准差。新 runner 复用既有 `run_selection_eval.py` 中与原始脚本等价的指标和划分实现，保留 CLIP 聚类的 float32 路径、CLIP Few-shot 的原始缓存 dtype。原始基线的对应设置见[原论文与代码核查](../docs/member2/09-原论文实验协议核查-V8.1.md)。归纳式评测与 SBO-CRL 为本组扩展。

在 scikit-learn 1.5.2 中，默认 k-means++ 配合 `n_init="auto"` 每个种子初始化一次。逻辑回归使用 `max_iter=1000` 和默认 `C=1.0`，分类前未额外应用 StandardScaler。CRL 少样本路径在 `crl_features()` 内减去对应拟合池的全局标量均值，再除以各样本自身的样本标准差。

- **Full-pool clustering**：CLIP 原始图像特征；CRL 全宽响应逐行 L2；SBO-CRL 使用全池无标签图像特征拟合合成基与谱校准。标签仅用于确定已知簇数及评测指标。
- **Transductive few-shot**：CLIP 不适配；CRL 使用包括测试样本在内的全池无标签响应求标量均值（原始评测路径）；SBO-CRL 使用完整图像特征池拟合合成基及谱校准。每个 seed/shot 用相同训练/测试索引。适配阶段不读取标签。
- **Inductive few-shot**：每个 seed/shot 的 CRL 均值、SBO-CRL rank、合成基、归一化统计和谱校准只由当次训练样本特征拟合。CRL 此处是 training-only 适配版本，不应称为等同于原论文的全池 CRL；CLIP 两种模式相同。全宽点积与逐行独立变换可对所有行计算，不属于跨样本拟合。本模式不允许借用传导式 rank、均值或算子。

Few-shot 严格复用原脚本按排序类别逐类进行 MT19937 shuffle 的行为（非 default_rng），保持缓存行顺序；无标签拟合接口不接受标签。若某类少于指定 shot，或没有剩余测试样本，则记录 split_error、不改 shot、不跳过失败记录。若某类恰好只有 shot 个样本而其他类仍有测试数据，则按官方切分执行并记录 warning。

## 2. 方法与对照

`--suite main` 含三种主比较方法：`clip`、`crl`、`sbo_crl`。`--suite all` 同进程额外包含：

| method | 验证目的 |
|---|---|
| matched_full | V8.0 matched full-width normalization, no spectral calibration |
| matched_center | Full-width, centering only (alpha=0) |
| matched_white | Full-width, frozen partial whitening (alpha=.25) |
| synth_none | Frozen synthesis, no spectral calibration |
| synth_center | Frozen synthesis, centering only |
| sbo_crl | Frozen synthesis + partial whitening，亦为合成消融的 white 臂 |
| pca | Same-rank **uncentered response-space** PCA + partial whitening |
| random_text_none / random_text_white | 同 rank 的随机文本选择 + VRN，分别不校准 / 校准一次 |
| random_orth_none / random_orth_white | 同 rank 随机正交投影，分别不校准 / 校准一次 |

随机对照保留原 corrected V8.0 variation：selection_seed=0..4；random_orth 的生成种子是 1000+selection_seed。随机文本和随机正交实现复用 `run_v8_controls.py` 中冻结的 normalization helpers。所有同维度对照借用**同一拟合范围**的 anchor 实际 rank（不是 V8.0 归档 rank）。确定性方法 selection_seed=-1。半白化指数 .25、ridge ratio .1、能量阈值 .97 不调整。

原始 CRL 与 matched_full 是不同的参考线，不能混用。消融的 full_none/center/white 对应 matched_full/center/white，synth_none/center/white 对应 synth_none/synth_center/sbo_crl。

## 3. 复现命令（Windows Anaconda Prompt / CMD）

按[复现指南](../docs/reproduction.md)核对 18 个缓存文件。进入 `Clustering & Few-shot`，激活已验证的环境；需要 torch、numpy、scipy、scikit-learn（本次为 1.5.2）、threadpoolctl。运行前先进行回归测试：

```cmd
python -m pytest tests -q
```

选择全新外部目录，不要写回任何历史目录。先跑单项主比较用于接口核查（真实实验仍须完整 20 seeds）：

```cmd
set "RUN_ROOT=C:\AI_Projects\SBO-CRL_v81_run_01"
python -u tools/run_v81_protocol.py --dataset clevr4 --criterion color --data-dir data/clevr4 --out "%RUN_ROOT%\main_check" --suite main
```

独立复现三种主方法时运行以下两条循环。先执行上面的 `set` 命令，单条件检查可跳过。

```cmd
for %c in (color shape texture count) do python -u tools/run_v81_protocol.py --dataset clevr4 --criterion %c --data-dir data/clevr4 --out "%RUN_ROOT%\main" --suite main
for %c in (number suits) do python -u tools/run_v81_protocol.py --dataset cards --criterion %c --data-dir data/cards --out "%RUN_ROOT%\main" --suite main
```

全套实验使用另一输出目录。`all` 已包含三种主方法，无需把 `main_check` 结果重复计入正式统计：

```cmd
for %c in (color shape texture count) do python -u tools/run_v81_protocol.py --dataset clevr4 --criterion %c --data-dir data/clevr4 --out "%RUN_ROOT%\formal" --suite all
for %c in (number suits) do python -u tools/run_v81_protocol.py --dataset cards --criterion %c --data-dir data/cards --out "%RUN_ROOT%\formal" --suite all
```

在 .bat 文件中改用 %%c。如果缓存位于另一路径，分别传入 CLEVR4 / Cards 的缓存目录。Linux/macOS 使用等价 shell 循环。脚本拒绝覆盖已存在的 dataset/criterion 路径；意外中断后保留不完整目录，换一个新根目录重跑。若确需仓库内部结果目录，仅允许 `experiment_results/improvement/v8_1/` 下新的子目录。

## 4. 输出契约

每个 criterion：`<out>/<dataset>/<criterion>/runs.csv` 与 `meta.json`。main 预期每 criterion **420** 条（3 methods × 20 seeds × [1 clustering + 2 modes × 3 shots]）；all 预期 **4060** 条（29 arms × 20 × 7）。六个 criterion 的 all 合计 24,360 条。任何 fit/downstream/split 错误都保留预期行和错误信息；中断或全局输入不合法不算完整运行。校验 meta.complete、预期/实际行数、status_counts、缓存哈希与运行源文件哈希。

- 唯一配对键：dataset, criterion, task, mode, shots, eval_seed, method, selection_seed；按同条件、scope、shot、eval_seed 做配对。train_hash/test_hash 必须跨方法一致。CLIP/CRL 聚类不拟合统计量，其 n_fit=0；CLIP Few-shot 同理。其余 n_fit 与 fit_hash 记录实际传入/尝试传入适配接口的索引。
- k：实际特征维度（拟合前失败时为空）；M：原始语义基宽度，CLIP 的 k 是原始图像特征宽度，不能用 k/M 计算 CLIP 压缩率。energy 是冻结合成模型的能量值，非所有方法都有。
- n_calibrations：应用的谱校准次数（仅中心化也算一次；失败行不用于推断成功校准）。n_found：非空簇数。
- 所有指标 ×100；聚类 NMI/ARI/FM/Hungarian ACC，Few-shot ACC。status=ok 才有可用指标；warning 保留即使分数有效（如迭代未收敛、非空簇不足）。错误行不补零、不中途重新调参、也不静默删除。
- 汇总时按 20 个 eval_seed 计算均值、标准差及逐种子配对差值；同时报告实际有效样本数与异常。随机对照的 5 个 selection_seed 应先单独报告或在每个 eval_seed 内聚合后配对，而非当作 100 个独立评测种子。若存在失败，不把仅成功子集的均值称为完整实验。
- 传导式与归纳式结果分别报告。三个 shot 分开报告后方可计算等权平均。保留正、负差值及实际 rank 的分布；不强制历史 20% 校准时的 rank。
- V8.0 所有既有表格、结果与脚本仍用于旧协议复现；不要用旧汇总程序覆盖归档结果，也不要直接减去 V8.0 与 V8.1 指标充当算法收益。

## 5. 验证与局限

新回归测试位于 `tests/test_v81_protocol.py`，覆盖官方 split 与 native baseline 算术、测试特征扰动后训练表示不变、同 rank 控制、20-seed 完整行数、异常行和不覆盖、冻结模型等价性。测试使用合成特征，**不代表真实数据集准确率**。协议提交的本地测试记录为 213 项测试、8 项子测试通过，另有一条预期警告。真实缓存未随仓库分发。六条件主实验的 2,520 条记录与全套实验的对应记录逐字段一致。补充对照未在独立复现中重跑。

完整性检查同时查看 `meta.json` 的 `complete`、`n_rows`、`status_counts` 和 CSV 的 `status`、`warning`。使用 CSV 解析器读取带换行的警告。每条记录的 `n_fit`、`fit_hash` 和 `M` 位于 `runs.csv`。

即使协议一致，既往 V8.0 算法与参数曾利用下游反馈选择，V8.1 同一数据集的补充实验也不能被解释为独立外部泛化测试。两种适配条件和历史实验选择偏差应在新报告中明确。
