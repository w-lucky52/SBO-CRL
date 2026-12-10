# compress_ratio 历史字段修正

V1.0–V2.0 的 `compress_ratio` 字段实际保存的是 `k / M`（即 keep_ratio），
与本轮统一定义 `compression_ratio = 1 - k/M` 相反。原文件未改动；
本目录给出逐文件的修正版（新增列 `compression_ratio_corrected`）。

- `v2_0/similarity_analysis/D_adaptive_stats.csv` 的 `compress_ratio`：correct (already 1 - k/M)
- `experiment_results/improvement/v1_1/exploratory/A_runs.csv`：672 行，旧字段 `compress_ratio`，修正版 `v2_1/diagnostics/compression_fix/v1_1__exploratory__A_runs.csv`
- `experiment_results/improvement/v1_1/exploratory/B_runs.csv`：1008 行，旧字段 `compress_ratio`，修正版 `v2_1/diagnostics/compression_fix/v1_1__exploratory__B_runs.csv`
- `experiment_results/improvement/v1_1/baseline/baseline20_runs.csv`：640 行，旧字段 `compress_ratio`，修正版 `v2_1/diagnostics/compression_fix/v1_1__baseline__baseline20_runs.csv`
- `experiment_results/improvement/v1_1/similarity_analysis/C_threshold_stats.csv`：48 行，旧字段 `compress_ratio`，修正版 `v2_1/diagnostics/compression_fix/v1_1__similarity_analysis__C_threshold_stats.csv`
- `experiment_results/improvement/v2_0/exploratory/E_runs.csv`：1632 行，旧字段 `compress_ratio`，修正版 `v2_1/diagnostics/compression_fix/v2_0__exploratory__E_runs.csv`
