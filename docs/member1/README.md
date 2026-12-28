# SBO-CRL V8.1 实验环境与复现过程

| 语言 | 在线阅读 | 可编辑文档 |
| --- | --- | --- |
| 中文 | [实验环境与复现过程](reproduction_zh.md) | [Word](reproduction_zh.docx) |
| English | [Experimental Setup and Reproduction](reproduction_en.md) | [Word](reproduction_en.docx) |

## 复现依据

V8.1 沿用 V8.0 冻结算法，采用全池聚类和 20 个评测种子。少样本分类分别报告传导式与归纳式结果。主对照为同一评测模式下的原始 CRL。

- [评测协议与运行说明](../../research/V8_1_PROTOCOL.md)
- [方法与评测流程](../member3/README.md)
- [实验结果与统计分析](../member4/README.md)
- [全套实验记录](../../experiment_results/improvement/v8_1/)覆盖 29 个配置，共 24,360 条记录。
- [独立复现记录](../../experiment_results/leader_acceptance/v8_1_acceptance/)覆盖 CLIP、CRL 和 SBO-CRL，共 2,520 条记录，单独用于核验，不并入正式统计。
