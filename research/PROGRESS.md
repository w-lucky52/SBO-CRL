# 开发进度（V3.0 · 锁版）

更新：2026-12-10 ｜ 分支：`improvement` ｜ HEAD：`6f946be`（已暂存，未 commit）
本轮未 commit / push / merge；其他分支、原始 CRL 脚本、依赖清单、`.gitignore`、Git 邮箱均未改动。

---

## 1. 一句话状态

V3.0 代码锁版完成：修复了审查发现的 4 类问题（重复记录、有效性分类、覆盖保护、数值与表述），
新增索引复用入口与结果审计脚本，85 项单元测试全部通过，交接文档与结果摘要已就绪。
**等待用户审查后再 commit。**

---

## 2. 本轮完成

| 项 | 位置 | 状态 |
|---|---|---|
| 重复 run_id 审计与规范化记录 | `tools/audit_v3_0.py` + `v3_0/validation/` | 完成（618 组，指标全一致） |
| 有效性四分类 | 同上（`validity` 列 + 计数） | 完成（280 退化 / 42 无效） |
| 输出覆盖保护 | `run_v2_1_experiments.py` 的 `guard_outputs()` | 完成，含单测 |
| `config_id` / `run_id` 两级标识 | `run_selection_eval.py`、`run_v2_1_experiments.py` | 完成 |
| 缓存哈希与索引哈希留痕 | 诊断 JSON 新增 `cache_sha256` / `indices_sha256` | 完成（对后续运行生效） |
| 索引复用入口（reuse / recompute） | `tools/reuse_selection_indices.py` | 完成，210/210 一致 |
| 结论数值复核 | `v3_0/validation/conclusions.json` | 完成 |
| 结果摘要 | `research/RESULTS.md` | 完成 |
| 交接文档 | `research/HANDOFF.md` | 完成 |
| 文档修订 | DESIGN §14、EXPERIMENTS §33–§34、PROGRESS | 完成 |
| 单元测试 | `tests/test_text_selection.py` | **85/85 通过**（+5） |

---

## 3. 关键事实（复核后）

1. G 的 12962 行 = 12344 个唯一 run + 618 条多配置引用；引用组的四项指标逐位一致。
2. 有效性：ok 12640 / 单簇退化 280 / few-shot 无效 42；无参数错误与算法异常。
3. adaptive vs 同 k 随机（12 组 cluster NMI）：**−0.71 个百分点**，2 正 10 负。
4. adaptive vs off：−2.27 个百分点，12/12 为负（限于本轮配置）。
5. raw 口径稳定性降幅：81.30% / 66.20% / 68.58%（q=0.80/0.90/0.98）。
6. q=0.98：平均压缩率 34.28%，平均 NMI 损失 1.21 个百分点。
7. ARRS：count/centered +1.45/+2.39/+1.01；texture/raw −0.76/−2.91/−1.83。
8. 索引复算：本机 210/210 一致；跨环境 198/210（12 个为代表性/联合方法的浮点并列差异）。
9. 历史基线：本轮 `off` 与 `v1_1/baseline20` 逐种子逐指标完全一致（最大差 0.0）。

---

## 4. 未完成 / 明确不做

- commit / push / merge：按要求不做。
- 新算法、新研究方向（逐行中心化、公共响应抑制、软性加权）：不做。
- 跨数据集 / 跨 VLM 验证：不做。
- 20-seed 全量重跑：不做（复用已核对一致的基线）。

---

## 5. 已知问题

1. **跨环境索引差异**：12/210 个配置在独立环境复算结果不同（贪心并列的浮点比较）。
   不要改算法规则；复现用 `reuse` 模式。
2. **Git 身份邮箱**疑似笔误，**未修改**，等负责人确认（文档中不记录具体地址）。
3. **`.gitignore` 的 `*.log`** 会忽略 `experiment_results/improvement/**/*.log`；
   本轮日志未入库（CSV/JSON 已覆盖全部结果）。
4. **缓存特征不入库**（`data/` 被忽略），成员4 需从组内网盘获取并按 `HANDOFF.md` 校验哈希。
5. 结果目录约 10 MB（CSV/JSON），已按"必要结果"筛选；`G_runs_canonical.csv` 与
   `run_registry.csv` 是本轮新增的规范化视图，历史 `G_runs.csv` 原样保留。

---

## 6. 下一步（用户审查后）

1. 确认 Git 邮箱后 commit（建议 message 见最终报告）。
2. 按 `HANDOFF.md` §13 的顺序做一次全流程复现验证（约 20 分钟）。
3. 报告负责人按 `RESULTS.md` 的"汇报口径"撰写，避免把受控压缩写成精度提升。

---

## 7. 历史（V1.0 – V2.1，供追溯）

- V1.0：六种筛选方法 + 统一接口 + 38 项测试 + 分析工具 + 独立评测入口。
- V1.1：torch 对齐、参数与输出修正、同环境 20-seed 基线、A/B/C 探索（1680 行）。
- V2.0：adaptive_dedup / fixed_rcs / arrs + 72 项测试 + D/E 探索（1632 行）。
- V2.1：压缩率修正、标识与诊断完善、80 项测试、F/G/H（12962 + 4000 行）。
- 详见 `EXPERIMENTS.md` §1–§34、`DESIGN.md` §1–§14。
