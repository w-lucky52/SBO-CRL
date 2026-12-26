# SBO-CRL V8.1 方法与评测协议

V8.1 保留 V8.0 冻结核心算法与超参数，使用统一的全池聚类及传导式、归纳式少样本评测。正式实验已完成并通过复核；方法章节与实验分析分开呈现。

## 当前方法材料

- [中文方法章节 Word](method_zh.docx) / [Markdown](method_zh.md)：公式、算法伪代码、复杂度、统一评测协议与局限。
- [English method section Word](method_en.docx) / [Markdown](method_en.md)：与中文稿对应。
- [中英文图注](figure_notes.md)。
- [算法流程图 PNG](figures/fig1_workflow.png) / [SVG](figures/fig1_workflow.svg)：冻结算法，适用于 V8.1。
- [V8.1 评测信息范围图 PNG](figures/fig2_v81_protocol.png) / [SVG](figures/fig2_v81_protocol.svg) / [Graphviz 源文件](figures/fig2_v81_protocol.dot)：完整聚类、传导式少样本和归纳式少样本的拟合范围。
- [V8.1 实验章节与结果图表](https://github.com/w-lucky52/SBO-CRL/tree/feature/v8.1-member4-experiments/docs/member4)：正式统计和实验分析。

## 实现与证据边界

冻结算法：`v8.0.0`；统一评测实现：`feature/v8.1-eval-protocol` 的 `Clustering & Few-shot/tools/run_v81_protocol.py`。自适应维度由当前拟合池双中心化响应的残差能量前缀达到 97% 确定（含均值锚）；少样本 CRL 的全局标量均值按拟合范围估计；谱校准为按任务拟合的中心化加部分白化（指数 0.25，正则比例 0.1），聚类变换后再次行 L2。

[历史 V8.0 方法、图表与绘图源数据](historical_v8_0/README.md) 完整保留。历史结果对应 20% 校准/80% 评测、3 个评测种子，不应与 V8.1 结果直接相减；旧协议的耗时也不作为 V8.1 实测加速证据。
