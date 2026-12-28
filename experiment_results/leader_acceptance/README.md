# Leader Independent Reproduction and Acceptance

## V8.1 独立复现

[复现记录与核验范围](v8_1_acceptance/README.md) · [运行命令](../../research/V8_1_PROTOCOL.md) · [正式统计](../improvement/v8_1/README.md)

六条件主实验共 2,520 条记录，逐条匹配正式实验中的三种主方法。独立复现使用同一缓存和抽样方案，不参与汇总平均。V8.1 测试日志位于 `v8_1_acceptance/test_logs/`。

下文第 1–8 节保留 V3 与 V8.0 的历史验收说明。20% 校准、80% 评测及三种子命令仅适用于 V8.0。

## 1. Purpose

本目录保存项目组长（Member 1）对 SBO-CRL 改进算法开展的独立复现、回归测试及技术验收记录，用于验证算法实现的正确性、实验协议的一致性及研究结果的可复现性。

本目录与算法开发端（improvement）及补充实验端（experiments）的实验结果独立保存，不参与最终主实验数据的混合统计。

## 2. Directory Structure

| Directory | Description |
|---|---|
| v3_acceptance/ | 第一轮 V3.0 系列算法独立实验，包括12组实验的配置、原始记录、选择记录及汇总结果，共48份文件 |
| v8_acceptance/ | V8.0六条件独立复现，包括432条原始实验记录、元数据、36组汇总结果及Color运行日志 |
| test_logs/ | V8.0历史单元测试日志 |

## 3. Experimental Environment

- OS: Windows 11

- CPU: Intel Core i9-14900HX, 24 cores / 32 threads

- RAM: 15.63 GiB

- GPU: NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB VRAM

- Python: 3.10.22

- PyTorch: 2.14.1+cu126

- Torchvision: 0.29.1+cu126

- CUDA runtime: 12.6

- NumPy: 1.26.4

- SciPy: 1.13.1

- Scikit-learn: 1.5.2

- Pre-trained model: CLIP ViT-B/32

V8.0独立验证基于已缓存的图像与文本特征开展，聚类及少样本分类采用CPU评测。

## 4. V3.0 Independent Verification

第一轮独立验证覆盖固定阈值去重、自适应分位数去重、ARRS语义代表性筛选及同维度随机对照。

主要验证结果：

- V3.0.1版本通过95项单元测试。

- 原论文基线的48项对照指标在两位小数精度下保持一致。

- 自适应去重能够改善不同条件之间的维度保留比例平衡。

- 文本筛选方案未能稳定超过同维度随机对照。

因此，第一轮实验主要作为后续响应空间语义基合成方法的研究动机及历史实验依据，而非最终算法的主要性能结论。

## 5. V8.0 Independent Verification

### 5.1 Accepted Versions

- Algorithm freeze: b79f02c

- Algorithm documentation and reproducibility handoff: ab03134

- Final supplementary experiments: a17e7f7

### 5.2 Evaluation Protocol

- Datasets: CLEVR4-10k and Cards

- Criteria: color, shape, texture, count, number, suits

- Calibration / evaluation split: 20% / 80%

- Split seed: 20261210

- Evaluation seeds: 0, 1, 2

- Few-shot settings: 1, 5, 10 shots

- Retained residual energy threshold: 0.97

- Partial whitening exponent: 0.25

每个条件包含72条原始实验记录，六个条件共432条记录，并汇总为36组实验配置。

独立验证使用与算法开发端相同的缓存特征、数据划分及实验协议。

### 5.3 Reproduction Results

与算法开发端比较，36组汇总实验配置全部一致，六条件缓存哈希、校准集哈希、评测集哈希、合成维度及聚类类别数量一致。

| Metric | Mean Absolute Difference (pp) | Maximum Absolute Difference (pp) |
|---|---:|---:|
| NMI | 0.018310 | 0.338572 |
| Few-shot ACC | 0.003083 | 0.018635 |
| 1-shot ACC | 0.005824 | 0.025997 |
| 5-shot ACC | 0.004473 | 0.015920 |
| 10-shot ACC | 0.005753 | 0.040040 |

独立复现的整体研究结论与算法开发端一致。少量数值偏差可能与软件环境、浮点计算及聚类优化过程有关，具体原因未进行独立隔离验证。

最终论文主实验统一采用算法开发端冻结版本的正式汇总数据，不混合平均独立复现与开发端实验结果。

## 6. Regression Tests

V8.0最终算法交付版本 ab03134：

- 205 passed

- 8 subtests passed

- 1 expected warning

最终整合基础版本 a17e7f7 的本地回归测试：

- 205 passed

- 8 subtests passed

- 1 expected warning

- Elapsed time: 16.88 s

唯一警告来自 test_vrn_failure_recorded 故障模拟测试中的聚类数量不足场景。

该警告与历史测试结果一致，不构成新的回归失败。

## 7. Reproduction Commands

在已配置的 crl 环境中，进入 Clustering \& Few-shot 目录。

运行单元测试：

```cmd

python -m pytest tests -q

```

以color条件为例，运行独立验证：

```cmd

python -u tools/run_v8_synthesis.py --criterion color --data-dir data/clevr4 --out ../leader_reproduction

```

CLEVR4其余条件为shape、texture及count；Cards条件为number及suits，数据目录使用data/cards。

完成六条件后生成汇总结果：

```cmd

python tools/summarize_v8_synthesis.py --results ../leader_reproduction --out ../leader_reproduction/leader_v8_summary.csv

```

请使用新的输出目录，避免覆盖已归档的正式实验记录。

## 8. Acceptance Conclusions and Limitations

V8.0核心算法通过独立复现及回归测试。成员4最终实验版本a17e7f7的主要补充对照、消融、效率统计及整改成果已经完成验收。

本项目确认了SBO-CRL在当前数据及协议下的维度压缩能力，以及相对于匹配基线的平均性能改善。

需要保留以下研究限制：

- 均值锚定尚未证明具有超越同预算PCA的稳定独立优势。

- 实际运行效率受到任务、批量大小及软硬件环境影响。

- 独立复现使用相同特征缓存及数据划分，不等同于独立外部数据集验证。

- 历史算法及超参数选择曾参考下游实验结果。

- 原论文20种子完整数据集协议与V8.0三种子匹配协议不可混合统计。

本目录中的原始实验记录用于研究追溯及独立复现验证，不替代最终主实验数据。
