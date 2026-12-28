# SBO-CRL V8.1 方法与评测协议

V8.1 保留 V8.0 冻结核心算法与超参数，使用统一的全池聚类及传导式、归纳式少样本评测。正式实验已完成并通过复核；方法章节与实验分析分开呈现。

## 当前方法材料

- [中文方法章节 Word](method_zh.docx) / [Markdown](method_zh.md)：公式、算法伪代码、复杂度、统一评测协议与局限。
- [English method section Word](method_en.docx) / [Markdown](method_en.md)：与中文稿对应。
- [中英文图注](figure_notes.md)。
- [算法流程图 PNG](figures/fig1_workflow.png) / [SVG](figures/fig1_workflow.svg)：冻结算法，适用于 V8.1。
- [V8.1 评测信息范围图 PNG](figures/fig2_v81_protocol.png) / [SVG](figures/fig2_v81_protocol.svg) / [Graphviz 源文件](figures/fig2_v81_protocol.dot)：完整聚类、传导式少样本和归纳式少样本的拟合范围。
- [V8.1 实验章节与结果图表](../member4/README.md)：正式统计和实验分析。

## 实现与证据边界

冻结算法：`v8.0.0`；统一评测实现：[run_v81_protocol.py](../../Clustering%20%26%20Few-shot/tools/run_v81_protocol.py)（`65ebaeb`）。

**自适应维度。** 设 $M$ 为原始文本基数量。固定均值锚 $a=\mathbf{1}_M/\sqrt{M}$ 只由 $M$ 决定。算法在锚方向的正交补空间中，按拟合响应的未中心化二阶矩确定残差方向及顺序。沿该顺序取最少的 $r$ 个方向，使其累计能量达到当前拟合池双中心化响应残差总能量的 97% 或以上。最终维度 $k=r+1$，额外的一维为固定均值锚。

**归一化与谱校准。** 少样本 CRL 的全局标量均值按拟合范围估计；谱校准为按任务拟合的中心化加部分白化（指数 0.25，正则比例 0.1），聚类变换后再次行 L2。

[历史 V8.0 方法、图表与绘图源数据](historical_v8_0/README.md) 完整保留。历史结果对应 20% 校准/80% 评测、3 个评测种子，不应与 V8.1 结果直接相减；旧协议的耗时也不作为 V8.1 实测加速证据。
