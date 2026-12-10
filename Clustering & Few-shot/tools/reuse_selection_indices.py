"""已保存筛选索引的复用入口（V3.0.1）。

两种运行模式（由 --mode 明确区分）：

    reuse     直接使用诊断 JSON 里保存的 keep_indices，重建文本基并评测。
              不再运行任何筛选算法，用于“逐位复现既有实验”。
    recompute 按诊断 JSON 里记录的参数重新调用 select_text_basis，
              并使用**重新生成的索引**做下游评测；同时与保存索引逐位比对。

缓存校验（V3.0.1 起）
----------------------
- 对 `--data-dir` 里**实际存在的文件**计算 SHA256，与 `--cache-hashes` 提供的可信清单
  （`v2_1/validation/cache_hashes.json`）比较。
- 历史 G/H diagnostics 没有 `cache_sha256` 字段，因此**不能**用 payload 里两份历史记录互相比对；
  一律以“实际文件 vs 独立清单”为准。
- 哈希不一致 → 直接拒绝评测；未提供清单 → 明确标记为“未完成校验”，不声称已校验。

索引校验
--------
整型 dtype（拒绝 float/bool）、一维、非空、范围、唯一性、长度 = n_selected、候选池长度。

用法（在 Clustering & Few-shot 目录下）：
    # 列出可复用配置
    python tools/reuse_selection_indices.py \
        --details ../experiment_results/improvement/v2_1/adaptive_evaluation/G_diagnostics.json --list

    # 模式 1：用保存的索引复现
    python tools/reuse_selection_indices.py --details <json> --experiment-id <id> \
        --cache-hashes ../experiment_results/improvement/v2_1/validation/cache_hashes.json \
        --tasks cluster fewshot --shots 1 5 10 --eval-seeds 0 1 2 --mode reuse --tag reuse_demo

    # 模式 2：重新筛选 + 用新索引评测 + 比对
    python tools/reuse_selection_indices.py --details <json> --variant q0.90_raw \
        --mode recompute --tasks cluster --eval-seeds 0 --tag recompute_demo
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(ROOT, "tools")
for p in (ROOT, TOOLS):
    if p not in sys.path:
        sys.path.insert(0, p)

from text_selection import (  # noqa: E402
    CAPACITY_METHODS,
    QUANTILE_METHODS,
    THRESHOLD_METHODS,
    select_text_basis,
)
from run_selection_eval import (  # noqa: E402
    STATUS_ALGO_ERROR,
    STATUS_INVALID_NORM,
    STATUS_OK,
    InvalidNormConfig,
    build_representation,
    eval_clustering,
    eval_fewshot,
    load_cache,
)

MODES = ("reuse", "recompute")
CACHE_SUFFIXES = ("_image_embedding.npy", "_common_texts.npy", "_labels.txt")


# ---------------------------------------------------------------------------
# 哈希与校验
# ---------------------------------------------------------------------------
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_indices(idx: np.ndarray) -> str:
    arr = np.ascontiguousarray(np.asarray(idx, dtype=np.int64))
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _manifest_sha(manifest: Dict, name: str) -> Optional[str]:
    entry = manifest.get(name)
    if isinstance(entry, dict):
        return entry.get("sha256")
    if isinstance(entry, str):
        return entry
    return None


def verify_cache_hashes(data_dir: str, criteria: Sequence[str],
                        manifest: Optional[Dict]) -> Dict:
    """用实际缓存文件 vs 可信清单做校验。

    返回 dict：
        manifest_provided : 是否提供了清单
        actual            : {文件名: 实际 sha256}
        checked           : 已比对的文件
        mismatch          : [{file, expected, actual}]
        missing_expected  : 清单里缺少的必需文件
        verified          : 是否**完整**通过校验（缺清单/缺条目都算 False）
    """
    actual: Dict[str, str] = {}
    names = [f"{c}{s}" for c in criteria for s in CACHE_SUFFIXES]
    for name in names:
        path = os.path.join(data_dir, name)
        if not os.path.exists(path):
            raise SystemExit(f"[reuse] missing cache file: {path}")
        actual[name] = sha256_file(path)

    result = {
        "manifest_provided": bool(manifest),
        "actual": actual,
        "checked": [],
        "mismatch": [],
        "missing_expected": [],
        "verified": False,
    }
    if not manifest:
        return result

    for name, actual_sha in actual.items():
        expected = _manifest_sha(manifest, name)
        if expected is None:
            result["missing_expected"].append(name)
            continue
        result["checked"].append(name)
        if expected != actual_sha:
            result["mismatch"].append(
                {"file": name, "expected": expected, "actual": actual_sha})
    result["verified"] = (
        not result["mismatch"]
        and not result["missing_expected"]
        and len(result["checked"]) == len(actual)
    )
    return result


# ---------------------------------------------------------------------------
# 数据与索引
# ---------------------------------------------------------------------------
def load_details(path: str) -> Dict:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else {}


def filter_payloads(details: Dict, variant: Optional[str],
                    ids: Sequence[str]) -> List[Dict]:
    out = []
    for sid, payload in details.items():
        if not isinstance(payload, dict) or "keep_indices" not in payload:
            continue
        if ids and sid not in ids:
            continue
        if variant and payload.get("variant") != variant:
            continue
        p = dict(payload)
        p["experiment_id"] = sid
        out.append(p)
    return sorted(out, key=lambda p: (p.get("criterion", ""), p.get("variant", "")))


def validate_indices(payload: Dict, n_original: int) -> np.ndarray:
    """严格校验保存的索引：整型、一维、非空、范围、唯一、长度、候选池。"""
    raw = payload.get("keep_indices")
    if raw is None:
        raise ValueError("payload has no keep_indices")
    arr = np.asarray(raw)
    if arr.ndim != 1:
        raise ValueError(f"keep_indices must be 1-D, got shape {arr.shape}")
    if arr.dtype.kind not in ("i", "u"):
        raise ValueError(
            f"keep_indices must be integers, got dtype {arr.dtype} "
            "(float indices are rejected, not truncated)")
    arr = arr.astype(np.int64, copy=False)
    if arr.size == 0:
        raise ValueError("saved indices are empty")
    if int(payload.get("n_original", n_original)) != int(n_original):
        raise ValueError(
            f"candidate pool mismatch: saved n_original={payload.get('n_original')} "
            f"vs cache n={n_original}")
    if arr.size != int(payload["n_selected"]):
        raise ValueError(
            f"saved indices length {arr.size} != n_selected {payload['n_selected']}")
    if np.any(arr < 0) or np.any(arr >= n_original):
        raise ValueError(f"saved indices out of range [0,{n_original})")
    if np.unique(arr).size != arr.size:
        raise ValueError("saved indices contain duplicates")
    return arr


def kwargs_from_payload(payload: Dict) -> Dict:
    """按保存的参数重建 select_text_basis 的调用参数。"""
    method = payload["method"]
    params = payload.get("params") or {}
    kwargs: Dict = {
        "method": method,
        "selection_seed": int(params.get("selection_seed", 0)),
        "similarity_mode": params.get("similarity_mode", "raw"),
    }
    if method in THRESHOLD_METHODS:
        tau = params.get("threshold", payload.get("threshold"))
        if tau is None:
            raise ValueError(f"{method} requires threshold but saved payload has none")
        kwargs["threshold"] = float(tau)
    if method in CAPACITY_METHODS:
        kwargs["keep_count"] = int(payload["n_selected"])
    if method in QUANTILE_METHODS:
        q = params.get("quantile", payload.get("quantile"))
        if q is None:
            raise ValueError(f"{method} requires quantile but saved payload has none")
        kwargs["quantile"] = float(q)
    return kwargs


# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="reuse / recompute saved text-basis indices")
    parser.add_argument("--details", required=True, help="G/H diagnostics JSON")
    parser.add_argument("--list", action="store_true", help="只列出可复用配置")
    parser.add_argument("--experiment-id", nargs="+", default=None)
    parser.add_argument("--variant", default=None, help="按 variant 过滤（如 q0.90_raw）")
    parser.add_argument("--data-dir", default=os.path.join(ROOT, "data", "clevr4"))
    parser.add_argument("--mode", default="reuse", choices=list(MODES))
    parser.add_argument("--cache-hashes", default=None, help="可信清单 cache_hashes.json")
    parser.add_argument("--check-only", action="store_true", help="只校验索引/哈希，不跑下游")
    parser.add_argument("--tasks", nargs="+", default=["cluster", "fewshot"],
                        choices=["cluster", "fewshot"])
    parser.add_argument("--shots", nargs="+", type=int, default=[1, 5, 10])
    parser.add_argument("--eval-seeds", nargs="+", type=int, default=None)
    parser.add_argument("--out-dir", default=os.path.join(ROOT, "..", "experiment_results",
                                                          "improvement", "v3_0", "reuse"))
    parser.add_argument("--tag", default="reuse")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    details = load_details(args.details)
    payloads = filter_payloads(details, args.variant, args.experiment_id or [])
    if not payloads:
        raise SystemExit("no matching payloads in the details JSON")
    if args.list:
        print(f"{'experiment_id':18s} {'criterion':8s} {'method':14s} {'variant':28s} k/n")
        for p in payloads:
            print(f"{p['experiment_id']:18s} {p.get('criterion',''):8s} "
                  f"{p.get('method',''):14s} {p.get('variant',''):28s} "
                  f"{p['n_selected']}/{p['n_original']}")
        return 0

    manifest = None
    if args.cache_hashes:
        with open(args.cache_hashes, encoding="utf-8") as fh:
            manifest = json.load(fh)

    criteria = sorted({p["criterion"] for p in payloads})
    cache_check = verify_cache_hashes(args.data_dir, criteria, manifest)
    if cache_check["mismatch"]:
        for item in cache_check["mismatch"]:
            print(f"[reuse] CACHE HASH MISMATCH: {item['file']} "
                  f"expected={item['expected'][:16]}... actual={item['actual'][:16]}...",
                  file=sys.stderr)
        raise SystemExit(
            "cache hash mismatch against the trusted manifest; refusing to evaluate")
    if not cache_check["manifest_provided"]:
        print("[reuse] WARNING: no --cache-hashes manifest provided; "
              "cache verification NOT performed (results are unverified)",
              file=sys.stderr)
    elif not cache_check["verified"]:
        print(f"[reuse] WARNING: partial verification; "
              f"missing expected entries: {cache_check['missing_expected']}",
              file=sys.stderr)
    else:
        print(f"[reuse] cache sha256 verified against manifest: "
              f"{len(cache_check['checked'])} files", flush=True)

    eval_seeds = args.eval_seeds if args.eval_seeds is not None else list(range(20))
    pools: Dict[str, Tuple] = {}
    rows: List[Dict] = []
    started = time.perf_counter()
    want_fewshot = "fewshot" in args.tasks

    for payload in payloads:
        crit = payload["criterion"]
        if crit not in pools:
            pools[crit] = load_cache(args.data_dir, crit)
        img, txt, labels, _ = pools[crit]
        n_original = int(txt.shape[0])

        row_base = {
            "experiment_id": payload["experiment_id"],
            "criterion": crit,
            "method": payload.get("method", ""),
            "variant": payload.get("variant", ""),
            "mode": args.mode,
            "n_original": n_original,
            "n_selected": payload.get("n_selected", ""),
            "cache_verified": cache_check["verified"],
            "cache_manifest_provided": cache_check["manifest_provided"],
        }
        try:
            saved_idx = validate_indices(payload, n_original)
        except ValueError as exc:
            rows.append({**row_base, "status": "invalid_indices", "note": str(exc)})
            print(f"[{crit}] {payload.get('variant')}: INVALID INDICES: {exc}", flush=True)
            continue

        match = None
        sel_ms = 0.0
        if args.mode == "recompute":
            kwargs = kwargs_from_payload(payload)
            t0 = time.perf_counter()
            rerun = select_text_basis(txt, **kwargs)
            sel_ms = (time.perf_counter() - t0) * 1000
            used_idx = (np.arange(n_original, dtype=np.int64) if rerun.indices is None
                        else np.asarray(rerun.indices, dtype=np.int64))
            match = bool(np.array_equal(saved_idx, used_idx))
            row_base["indices_match"] = match
            row_base["recomputed_n_selected"] = int(used_idx.size)
            if not match:
                only_saved = sorted(set(saved_idx.tolist()) - set(used_idx.tolist()))
                only_new = sorted(set(used_idx.tolist()) - set(saved_idx.tolist()))
                row_base["note"] = f"differ: saved_only={only_saved[:8]} new_only={only_new[:8]}"
                print(f"[{crit}] {payload.get('variant')}: INDICES DIFFER "
                      f"(saved {saved_idx.size}, recomputed {used_idx.size})", flush=True)
        else:
            used_idx = saved_idx
            row_base["indices_match"] = ""
            row_base["recomputed_n_selected"] = ""

        row_base["indices_used"] = args.mode  # saved -> "reuse"，重算 -> "recompute"
        row_base["indices_sha256_used"] = sha256_indices(used_idx)

        if args.check_only:
            rows.append({**row_base, "task": "", "shots": "", "eval_seed": "",
                         "status": STATUS_OK, "selection_ms": round(sel_ms, 3)})
            continue

        texts = txt[used_idx]
        rep = build_representation(img, texts)
        if "cluster" in args.tasks:
            t = time.perf_counter()
            try:
                crows, warn = eval_clustering(rep, labels, eval_seeds, normalize=True)
                status = STATUS_OK
            except InvalidNormConfig as exc:
                crows, warn, status = [], str(exc), STATUS_INVALID_NORM
            except Exception as exc:  # noqa: BLE001
                crows, warn, status = [], f"{type(exc).__name__}: {exc}", STATUS_ALGO_ERROR
            dur = (time.perf_counter() - t) * 1000
            for r in crows or [{"eval_seed": "", "cluster_n_found": ""}]:
                rows.append({**row_base, "task": "cluster", "shots": "", "status": status,
                             "warning": warn or "", "selection_ms": round(sel_ms, 3),
                             "downstream_ms": round(dur / max(len(crows), 1), 3), **r})
        if want_fewshot:
            for shot in args.shots:
                t = time.perf_counter()
                try:
                    frows = eval_fewshot(rep, labels, eval_seeds, shot, normalize=True)
                    fstatus, fwarn = STATUS_OK, ""
                except InvalidNormConfig as exc:
                    frows, fstatus, fwarn = [], STATUS_INVALID_NORM, str(exc)
                except Exception as exc:  # noqa: BLE001
                    frows, fstatus, fwarn = [], STATUS_ALGO_ERROR, f"{type(exc).__name__}: {exc}"
                dur = (time.perf_counter() - t) * 1000
                for r in frows or [{"eval_seed": ""}]:
                    rows.append({**row_base, "task": "fewshot", "shots": shot,
                                 "status": fstatus, "warning": fwarn,
                                 "selection_ms": round(sel_ms, 3),
                                 "downstream_ms": round(dur / max(len(frows), 1), 3), **r})

        print(f"[{crit}] {payload.get('variant')}: mode={args.mode} "
              f"k={used_idx.size} match={match} cache_verified={cache_check['verified']}",
              flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    out_csv = os.path.join(args.out_dir, f"{args.tag}_runs.csv")
    out_meta = os.path.join(args.out_dir, f"{args.tag}_meta.json")
    existing = [p for p in (out_csv, out_meta) if os.path.exists(p)]
    if existing and not args.overwrite:
        raise SystemExit("refusing to overwrite existing outputs (pass --overwrite):\n  "
                         + "\n  ".join(existing))

    fieldnames = ["experiment_id", "criterion", "method", "variant", "mode",
                  "indices_used", "indices_sha256_used", "indices_match",
                  "recomputed_n_selected", "n_original", "n_selected",
                  "cache_verified", "cache_manifest_provided",
                  "task", "shots", "eval_seed", "status", "warning",
                  "cluster_n_found", "nmi", "acc", "ari", "fm", "selection_ms",
                  "downstream_ms", "note"]
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    with open(out_meta, "w", encoding="utf-8") as fh:
        json.dump({
            "details_file": os.path.abspath(args.details),
            "mode": args.mode,
            "data_dir": os.path.abspath(args.data_dir),
            "cache_hashes_manifest": (os.path.abspath(args.cache_hashes)
                                      if args.cache_hashes else None),
            "cache_verification": {
                "manifest_provided": cache_check["manifest_provided"],
                "verified": cache_check["verified"],
                "checked": cache_check["checked"],
                "mismatch": cache_check["mismatch"],
                "missing_expected": cache_check["missing_expected"],
            },
            "eval_seeds": list(map(int, eval_seeds)),
            "tasks": list(args.tasks),
            "shots": list(args.shots),
            "n_configs": len(payloads),
            "indices_match_all": all(r.get("indices_match") in ("", True) for r in rows),
            "elapsed_s": round(time.perf_counter() - started, 2),
            "note": "reuse 用保存索引；recompute 用重新生成的索引做评测，并记录是否与保存索引一致",
        }, fh, ensure_ascii=False, indent=2)
    print(f"wrote {out_csv}")
    print(f"wrote {out_meta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
