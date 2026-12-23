# 历史 V8.0 论文与图表备份

此处文件为此前成员3验收版本的原始材料，其内容未针对 V8.1 重写。保留历史记录不等于沿用旧实验为整改后的正式结果。

- [中文方法 Word](method_zh.docx) / [Markdown](method_zh.md)
- [English method Word](method_en.docx) / [Markdown](method_en.md)
- [算法流程图](figures/fig1_workflow.png)
- [旧协议实际维度图](figures/fig2_dimensions.png)
- [旧协议性能差值图](figures/fig3_performance.png)
- `figures/` 中同时保留 SVG、历史数据 CSV 和绘图脚本。
- [旧版图注、汇报备注](图注与汇报备注.md)

旧性能图以 matched_full 为参考，使用 20% 无标签校准和 80% 评测池、3 个评测种子、KMeans n_init=10；Few-shot 对 1/5/10-shot 等权平均。旧维度也由当时独立校准池决定，不能当作 V8.1 实际 rank。比较的是旧协议内的配对设置，不应直接减去原论文全池指标。组长已验收冻结算法，但 V8.1 性能数值仍待重新评测。

原始材料来源：标签 `v8.0.0` 的 `research/v8_materials/`，旧实验结果来源为 `experiment_results/improvement/v8_0/`。当前论文整合稿请返回 [成员3目录](../README.md)。
