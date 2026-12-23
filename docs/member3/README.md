# 成员3：SBO-CRL 方法与论文图表

本目录供小组论文整合使用。V8.0 的核心响应驱动语义基合成及部分白化算法已经冻结；V8.1 调整评测协议，不改变算法参数。V8.1 真实缓存实验尚待成员4重跑。

## 当前论文方法与协议（V8.1）

- [中文方法章节 Word](method_zh.docx) / [Markdown](method_zh.md)：可直接整合至方法章节，含公式、伪代码、复杂度、补充评测协议和局限。
- [English method section Word](method_en.docx) / [Markdown](method_en.md)：与中文稿对应。
- [图注与使用说明](figure_notes.md)：论文图编号由成员5统一。
- [冻结算法流程图 PNG](figures/fig1_workflow.png) / [SVG](figures/fig1_workflow.svg)：V8.0 冻结算法，仍适用于 V8.1。
- [V8.1 评测协议信息范围图 PNG](figures/fig2_v81_protocol.png) / [SVG](figures/fig2_v81_protocol.svg) / [可编辑 Graphviz 源文件](figures/fig2_v81_protocol.dot)：展示完整聚类、传导式少样本和归纳式少样本的拟合范围。

**注意：** 新稿不含尚未验证的 V8.1 准确率或维度数值。V8.1 结果和统计由成员4补充；成员2核查原论文协议。最终论文不可直接把旧协议的 V8.0 数值当作新协议主结果。

## 历史归档

[历史 V8.0 方法 Word/Markdown、论文图表及绘图源数据](historical_v8_0/README.md) 已完整保留。原历史材料属于 20% 校准/80% 评测、3 个评测种子的匹配基线实验。旧图表仅适用于该协议，不应直接和原论文全池数据比较。

算法基线：`v8.0.0`；评测改动：独立分支 `feature/v8.1-eval-protocol`。本目录仅为成员3负责的论文材料，不覆盖其他成员的研究或报告。
