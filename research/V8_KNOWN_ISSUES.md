# SBO-CRL V8.0 — 已知工程问题与处理范围

本次依照组长要求采用“明确记录”方式，不修改冻结算法、历史评测入口或原始结果。下列限制适用于重新运行历史或当前评测时；不表示已完成的432条主实验失效。

| 入口 | 当前限制 | 使用建议 |
|---|---|---|
| `tools/run_v5_0_experiments.py` | `_add_run_ids` 对已有非空 run_id 直接跳过，仅验证集合唯一性，不重新验证 ID 与配置/任务/shot/seed 一致；`evaluate_config` 聚类异常写入一条无 seed 的记录，非每 seed 一条；`_failures` 只收 invalid_norm_config / algorithm_error，退化和警告留在 runs 表。 | 复核时按完整配置字段与状态检查，不以失败 JSON 代替逐种子 CSV；不把失败行当成正常指标，不重写历史记录。 |
| `tools/run_v7_candidate.py` / `tools/run_v8_synthesis.py` | 使用 method/task/seed/shot 等组合键，无独立 run_id；捕获 warnings 但未对所有运行异常持久化逐条失败记录。V8 每条件先建目录，异常中断可留下不完整目录，不能直接断点恢复。 | 新目录重跑失败条件，保留终端日志；用汇总脚本检查完整性，不将缺失记录当成成功。 |
| `tools/summarize_v8_synthesis.py` | 检查组合键完整、警告、簇数和主指标有限性；不是所有辅助指标或全部元数据的通用验证器。 | 独立复核 cache/split hashes、软件版本和其他聚类指标。补充主表工具只读原始 CSV。 |
| 历史独立实验脚本 | 部分 analyze.py 和 launch.sh 含旧工作环境绝对路径；部分逐方法 JSON checkpoint 未提供跨输入复用验证。 | 原档案保持不变，参考 history/INDEX.md，在副本替换路径，使用全新输出目录；不能跨缓存、参数或环境复用旧 checkpoint。 |

本次没有尝试修复这些历史入口；按组长允许的方式记录，避免工程收尾改变冻结版本行为。205 项原测试不要求这些历史限制已经消失。
