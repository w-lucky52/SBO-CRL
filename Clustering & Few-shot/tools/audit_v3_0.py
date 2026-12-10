"""V3.0 结果审计：重复 run_id、有效性分类、汇总口径。

产出（不修改任何历史文件）：
    experiment_results/improvement/v3_0/validation/
        audit_summary.json       计数与结论
        run_registry.csv         每个 run_id 被哪些配置引用（对应关系）
        G_runs_canonical.csv     run_id 去重后的规范记录（含 validity / config_id）
        validity_counts.csv      四类有效性计数

用法：
    python tools/audit_v3_0.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_selection_eval import make_config_id  # noqa: E402

G_RUNS = os.path.join(ROOT, "..", "experiment_results", "improvement", "v2_1",
                      "adaptive_evaluation", "G_runs.csv")
H_RUNS = os.path.join(ROOT, "..", "experiment_results", "improvement", "v2_1",
                      "arrs_recheck", "H_runs.csv")
OUT_DIR = os.path.join(ROOT, "..", "experiment_results", "improvement", "v3_0", "validation")

EXPECTED = {"duplicate_groups": 618, "degenerate_single_cluster": 280, "invalid_norm": 42}


def load(path: str) -> List[Dict]:
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def validity_of(row: Dict) -> str:
    if row.get("status") not in ("", "ok", None):
        return row["status"]
    if row.get("task") == "cluster" and str(row.get("cluster_n_found", "")) not in ("", "10"):
        return "degenerate_single_cluster"
    return "ok"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="V3.0 result audit")
    parser.add_argument("--g-runs", default=G_RUNS)
    parser.add_argument("--h-runs", default=H_RUNS)
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    targets = [os.path.join(args.out_dir, n) for n in (
        "audit_summary.json", "run_registry.csv", "G_runs_canonical.csv",
        "validity_counts.csv")]
    existing = [p for p in targets if os.path.exists(p)]
    if existing and not args.overwrite:
        raise SystemExit("refusing to overwrite existing validation files (pass --overwrite):\n  "
                         + "\n  ".join(existing))

    rows = load(args.g_runs)
    hrows = load(args.h_runs)

    # ---- 重复 run_id ----
    by_run: Dict[str, List[Dict]] = defaultdict(list)
    for r in rows:
        if r.get("run_id"):
            by_run[r["run_id"]].append(r)
    groups = {k: v for k, v in by_run.items() if len(v) > 1}
    inconsistent = []
    for rid, rs in groups.items():
        for key in ("nmi", "acc", "ari", "fm", "n_selected", "criterion", "task", "shots", "eval_seed"):
            if len({str(r.get(key)) for r in rs}) != 1:
                inconsistent.append({"run_id": rid, "field": key})
                break

    registry = []
    for rid, rs in sorted(groups.items()):
        registry.append({
            "run_id": rid,
            "n_references": len(rs),
            "criterion": rs[0]["criterion"],
            "task": rs[0]["task"],
            "shots": rs[0].get("shots", ""),
            "eval_seed": rs[0].get("eval_seed", ""),
            "n_selected": rs[0]["n_selected"],
            "variants": ";".join(sorted({r["variant"] for r in rs})),
            "metrics_identical": all(
                len({str(r.get(k)) for r in rs}) == 1
                for k in ("nmi", "acc", "ari", "fm")),
        })
    with open(os.path.join(args.out_dir, "run_registry.csv"), "w", newline="",
              encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(registry[0].keys()))
        writer.writeheader()
        writer.writerows(registry)

    # 规范记录：每个 run_id 取首次出现
    seen = set()
    canonical, with_validity = [], []
    for r in rows:
        rid = r.get("run_id", "")
        v = validity_of(r)
        enriched = {**r, "validity": v,
                    "config_id": r.get("config_id") or make_config_id(
                        r.get("experiment_id", ""), r.get("variant", ""))}
        with_validity.append(enriched)
        if rid and rid not in seen:
            seen.add(rid)
            canonical.append(enriched)
    with open(os.path.join(args.out_dir, "G_runs_canonical.csv"), "w", newline="",
              encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(with_validity[0].keys()))
        writer.writeheader()
        writer.writerows(canonical)
    # ---- 有效性分类 ----
    counts = Counter()
    for r in rows:
        counts[validity_of(r)] += 1
    h_counts = Counter()
    for r in hrows:
        h_counts[validity_of(r)] += 1
    with open(os.path.join(args.out_dir, "validity_counts.csv"), "w", newline="",
              encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["dataset", "validity", "rows"])
        for k, v in sorted(counts.items()):
            writer.writerow(["G", k, v])
        for k, v in sorted(h_counts.items()):
            writer.writerow(["H", k, v])

    summary = {
        "G": {
            "rows": len(rows),
            "unique_run_id": len(by_run),
            "duplicate_groups": len(groups),
            "extra_rows": sum(len(v) - 1 for v in groups.values()),
            "duplicate_metrics_inconsistent": len(inconsistent),
            "duplicate_cause": "同一选择被两个配置引用：k 相等的 fixed 与 adaptive/semantic 对照，"
                               "或 k=1 时两个 fixed 阈值同时退化",
            "validity": dict(counts),
        },
        "H": {"rows": len(hrows), "validity": dict(h_counts)},
        "expected": EXPECTED,
        "rule": {
            "pooling": "跨配置汇总时按 run_id 去重；每个配置的明细仍保留在 G_runs.csv",
            "validity": "ok / degenerate_single_cluster（可执行但表征失效）/ "
                        "invalid_norm_config（归一化无定义）/ invalid_params / algorithm_error",
            "no_fake_metrics": "invalid_norm_config 行不填任何指标",
        },
    }
    with open(os.path.join(args.out_dir, "audit_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    ok = (len(groups) == EXPECTED["duplicate_groups"]
          and counts.get("degenerate_single_cluster", 0) == EXPECTED["degenerate_single_cluster"]
          and counts.get("invalid_norm_config", 0) == EXPECTED["invalid_norm"]
          and not inconsistent)
    if not ok:
        print("AUDIT MISMATCH against expected counts", file=sys.stderr)
        return 1
    print("audit ok: duplicates and validity counts match expected values")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
