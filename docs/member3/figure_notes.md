# 图注与论文整合说明

**图 A（fig1_workflow）**：原始 CRL 与冻结 SBO-CRL 算法流程对比。无标签拟合响应用于求取均值锚定方向和自适应维度，合成紧凑文本基并分别拟合任务相关谱变换；推理时直接投影到低维空间。V8.1 使用同一冻结算法，拟合池由图 B 所示协议决定。图为算法示意，不是性能测量。

**Figure A.** Workflow comparison between original CRL and the frozen SBO-CRL algorithm. Unlabeled fitting responses determine the mean-anchored basis and adaptive rank; compact text bases and task-specific spectral operators are fitted before direct reduced-dimensional projection. V8.1 retains the algorithm and defines its fitting scope in Figure B.

**图 B（fig2_v81_protocol）**：V8.1 评测的信息使用范围。绿色为跨样本表征拟合范围；少样本两种模式共享完全相同的训练/测试划分，只在拟合可访问的无标签特征范围上不同。CLIP 无跨样本表征拟合，CRL 聚类仅逐行归一化；绿色模块表示适用需要拟合的表征操作，SBO-CRL 包括实际 rank、语义基和谱校准。 Few-shot 按类划分使用标签，分类器仅使用训练标签；除按类抽样外，测试标签仅用于最终指标；聚类标签用于已知簇数和指标。此图是协议示意，不包含实验数据。

**Figure B.** Information scopes of V8.1. Green indicates the scope of cross-sample representation fitting where applicable; CLIP does not fit representation parameters and original CRL clustering uses only row-wise normalization. Transductive and inductive few-shot modes share identical train/test indices, differing only in their unlabeled fitting scope. The class-wise split uses labels, and the classifier sees only training labels; apart from stratification, test labels are used for evaluation. This is a protocol diagram, not a quantitative result.

V8.0 历史维度及 NMI/Few-shot 差值图仅在 [历史目录](historical_v8_0/README.md) 中提供，供追踪旧实验；V8.1 的新性能图和实际 rank 图等待成员4完成真实数据重跑后制作。
