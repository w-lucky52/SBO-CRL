# 图注 / Figure captions

**图 A（fig1_workflow）**：原始 CRL 与冻结版 SBO-CRL 的算法流程。SBO-CRL 根据原始文本基数量 M 构造固定均值锚，利用无标签拟合响应确定残差方向与自适应维度，合成紧凑文本基并拟合任务相关的谱算子。推理时直接进行低维投影、归一化与谱变换，聚类时再逐行进行 L2 归一化。V8.1 的评测协议规定各任务的拟合范围。

**Figure A.** Original CRL and frozen SBO-CRL workflows. SBO-CRL constructs a fixed mean anchor from the number M of text vectors and uses unlabeled fitting responses to determine the residual directions and adaptive rank. It then synthesizes a compact text basis and fits task-specific spectral operators. Inference applies direct low-dimensional projection, normalization and spectral calibration, followed by row-wise L2 normalization for clustering. The V8.1 protocol defines the fitting pool.

**图 B（fig2_v81_protocol）**：V8.1 三种评测设置的信息使用范围。绿色表示适用的跨样本拟合：CLIP 和 CRL 聚类无需此操作；CRL 少样本拟合标量均值，SBO-CRL 拟合维度、合成基、归一化统计与谱算子。两种少样本模式共享训练/测试索引，仅改变无标签拟合范围；标签仅参与按类划分、训练分类器（训练标签）和最终评测，聚类标签用于簇数与指标。该图为协议示意。

**Figure B.** V8.1 information scopes. Green denotes cross-sample fitting: none for CLIP or CRL clustering; scalar mean for CRL few-shot; rank, basis, normalization statistics and spectral operators for SBO-CRL. Few-shot modes share train/test indices and differ only in unlabeled fitting scope. Labels define class-wise splits and train classifiers (training labels only), plus evaluation; clustering labels specify cluster count and metrics. This is a protocol diagram.

历史 V8.0 图表仅适用于旧协议，见 [历史材料](historical_v8_0/README.md)。V8.1 性能和实际维度图见 [实验章节](https://github.com/w-lucky52/SBO-CRL/tree/feature/v8.1-member4-experiments/docs/member4)。
