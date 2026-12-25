# 图注与使用说明

论文图号由成员5统一编排，本文件按 `figures/` 内文件名排序。全部图片由 `experiment_results/improvement/v8_1/scripts/figures_v81.py` 从 `tables/` 的 CSV 生成，300 dpi，坐标轴与图例均为英文，可直接用于英文稿；中文稿可用同一文件，图注见下。

**图 1（fig1_v81_main_cluster.png）**：完整数据集协议下的聚类结果，20 个评测种子的均值，误差棒为 ±1 个样本标准差。上图为 NMI，下图为 ACC。CLIP 不做跨样本拟合，压缩率不适用于 CLIP（其 k 为原始特征宽度 512）。CLEVR4 的 color 与 texture 两条件对三个方法都偏低，属数据本身的可分性差异，不是方法问题。

**Figure 1.** Full-pool clustering over 20 evaluation seeds; bars are means, error bars ±1 sample SD. NMI on top, ACC at the bottom. CLIP performs no cross-sample fitting, so compression does not apply and its k equals the raw feature width (512). color and texture are low-separability criteria for all three methods.

**图 2（fig2_v81_main_fewshot.png）**：少样本准确率，横轴为每类训练样本数（1/5/10，对数刻度）。实线为传导式（全池无标签适配），虚线为归纳式（仅训练集拟合）。CLIP 两种模式相同，故只画一条。左右面板分别为 CLEVR4 与 Cards 的四个/两个条件等权平均，误差棒由各条件标准差合成。CRL 两条曲线几乎重合，因为 CRL 只做逐行归一化、没有跨样本拟合。

**Figure 2.** Few-shot accuracy against the number of training samples per class (1/5/10, log scale). Solid lines: transductive (full-pool unlabeled adaptation); dashed: inductive (training-set-only fitting). CLIP is identical in both modes and drawn once. Panels average the four CLEVR4 and two Cards criteria with equal weight; error bars combine the per-criterion SDs. The two CRL curves nearly coincide because CRL fits no cross-sample parameters.

**图 3（fig3_v81_ablation.png）**：相对同宽度、无校准基线（matched_full）的消融增量。每个点为该数据集各条件增量的平均值，细竖线为条件间的分布范围而非置信区间；上图为聚类 NMI，下图为传导式少样本 ACC。合成臂的 k 与完整 SBO-CRL 相同。条件级数值见 `tables/t06_ablation_increment.csv`。

**Figure 3.** Ablation increments over the same-width, uncalibrated baseline (matched_full). Dots are dataset means across criteria; thin vertical bars show the spread over criteria, not confidence intervals. Top: clustering NMI; bottom: transductive few-shot ACC. Synthesis arms use the same k as the full SBO-CRL. Per-criterion values are in `tables/t06_ablation_increment.csv`.

**图 4（fig4_v81_controls.png）**：同维度随机对照。柱高为 SBO-CRL 减去对照的聚类 NMI 差值（百分点），5 个选择种子先在每个评测种子内平均，再对 20 个评测种子取均值。PCA 对照使用与合成相同的 rank。纹理（texture）上随机文本基 + 白化高于本方法，属负结果，正文已披露。

**Figure 4.** Same-rank random controls. Bars show SBO-CRL minus control in clustering NMI (percentage points); the five selection seeds are averaged inside each evaluation seed before averaging over the 20 seeds. The PCA control uses the same rank as the synthesis. On texture, the random-text basis with whitening exceeds the method; this negative result is reported in the text.

**图 5（fig5_v81_dimensions.png）**：完整数据集拟合下的实际合成维度。条形长度为保留宽度占文本基宽度 M 的比例，标注为 M→k 与压缩率。rank 由文本基 97% 累计能量确定，与样本划分无关，因此与 V8.0 一致；协议改动只影响算子拟合所用样本。

**Figure 5.** Actual synthesis rank under full-pool fitting. Bar length is the retained share of the text-basis width M; labels give M→k and the compression rate. The rank follows from 97% cumulative energy of the text basis and is independent of the sample split, hence identical to V8.0; the protocol change only affects which samples fit the operator.

补充：归纳式 rank 随 shot 变化（如 Cards suits 1-shot 4–5、5-shot 10–13、10-shot 12–14），未单独作图，数值见 `tables/t08_dimensions.csv`。V8.0 的旧图与旧数值已归档，不与本组图混用。