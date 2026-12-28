"""V8.1 summary tables from the full-pool protocol records.

Reads only <root>/<dataset>/<criterion>/runs.csv (+meta.json); writes one CSV per
table into ../summary. Nothing is hard-coded except dataset membership.

Aggregation rules follow research/V8_1_PROTOCOL.md section 4:
  - per (method, task, mode, shots, criterion) over the 20 evaluation seeds:
    mean and sample SD over seeds;
  - paired differences use the same eval_seed (and the same split) on both sides;
  - the five selection seeds of a random control are averaged inside each
    eval_seed first, so a control is compared on 20 paired values, not 100;
  - the three shots are reported separately, and only then averaged equally;
  - dataset means are formed per seed across criteria, then summarised, so the
    pairing survives aggregation;
  - failed rows are counted, never zero-filled or dropped silently.
"""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]                      # experiment_results/improvement/v8_1
OUT = ROOT / "summary"
OUT.mkdir(exist_ok=True)

CRIT = ["color", "shape", "texture", "count", "number", "suits"]
DATASET = {"color": "CLEVR4", "shape": "CLEVR4", "texture": "CLEVR4",
           "count": "CLEVR4", "number": "Cards", "suits": "Cards"}
MAIN = ["clip", "crl", "sbo_crl"]
ABLATION = ["matched_full", "matched_center", "matched_white",
            "synth_none", "synth_center", "sbo_crl", "pca"]
CONTROLS = ["random_text_none", "random_text_white",
            "random_orth_none", "random_orth_white"]
SHOTS = [1, 5, 10]
MODES = ["transductive", "inductive"]
T975_19 = 2.093024054408263


def rows(p):
    with open(p, encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def write(name, header, data):
    with (OUT / name).open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(header)
        w.writerows(data)
    print("wrote", name, len(data), "rows")


def mean(v):
    return sum(v) / len(v)


def sd(v):
    if len(v) < 2:
        return float("nan")
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def f4(x):
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else round(x, 4)


# ------------------------------------------------------------------ load
recs = []
meta = {}
quality = []
for c in CRIT:
    ds = DATASET[c]
    d = ROOT / ds.lower() / c
    m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    meta[c] = m
    rs = rows(d / "runs.csv")
    assert len(rs) == m["expected_rows"] == 4060, (c, len(rs), m["expected_rows"])
    assert m["complete"] is True
    recs.extend(rs)
    cnt = Counter(r["status"] for r in rs)
    quality.append([ds, c, len(rs), cnt.get("ok", 0), cnt.get("split_error", 0),
                    cnt.get("representation_error", 0), cnt.get("downstream_error", 0),
                    sum(1 for r in rs if r["warning"]),
                    m["feature_dtype"], m["text_dtype"]])

print("records", len(recs))

# ------------------------------------------------------- index by key
# key -> per-seed mean over selection seeds (controls) or single value
by_crit = defaultdict(list)
for r in recs:
    by_crit[r["criterion"]].append(r)


def cell(r, task):
    col = "nmi" if task == "cluster" else "acc"
    v = r.get(col, "")
    return float(v) if v not in ("", None) else None


def seed_values(criterion, method, task, mode="", shots=""):
    """Return {eval_seed: value}; controls averaged over selection seeds inside a seed."""
    acc = defaultdict(list)
    for r in by_crit[criterion]:
        if r["method"] != method or r["task"] != task:
            continue
        if task == "fewshot" and (r["mode"] != mode or str(r["shots"]) != str(shots)):
            continue
        if r["status"] != "ok":
            continue
        v = cell(r, task)
        if v is None:
            continue
        acc[int(r["eval_seed"])].append(v)
    return {s: mean(v) for s, v in acc.items() if v}


def summarise(vals):
    xs = list(vals.values())
    return mean(xs), sd(xs), len(xs)


# ------------------------------------------------------------ t01 cluster
t1 = []
for c in CRIT:
    for meth in MAIN:
        vals = seed_values(c, meth, "cluster")
        m, s, n = summarise(vals)
        dims = {r["k"] for r in by_crit[c] if r["method"] == meth and r["task"] == "cluster"}
        M = {r["M"] for r in by_crit[c] if r["task"] == "cluster"}
        nf = Counter(r["n_found"] for r in by_crit[c]
                     if r["method"] == meth and r["task"] == "cluster")
        for metric, col in (("NMI", "nmi"), ("ARI", "ari"), ("FM", "fm"), ("ACC", "acc")):
            xs2 = defaultdict(list)
            for r in by_crit[c]:
                if r["method"] == meth and r["task"] == "cluster" and r["status"] == "ok" and r[col]:
                    xs2[int(r["eval_seed"])].append(float(r[col]))
            mm, ss, nn = summarise({k: mean(v) for k, v in xs2.items()})
            t1.append([DATASET[c], c, meth, metric, f4(mm), f4(ss), nn,
                       "/".join(sorted(dims)), "/".join(sorted(M)),
                       ";".join(f"{k}:{v}" for k, v in sorted(nf.items()))])
write("t01_main_cluster.csv",
      ["dataset", "criterion", "method", "metric", "mean", "sd", "n", "k", "M", "n_found"],
      t1)

# ---------------------------------------------------------- t02 few-shot
t2 = []
for c in CRIT:
    for meth in MAIN:
        for mode in MODES:
            for sh in SHOTS:
                vals = seed_values(c, meth, "fewshot", mode, sh)
                m, s, n = summarise(vals)
                t2.append([DATASET[c], c, meth, mode, sh, f4(m), f4(s), n])
write("t02_main_fewshot.csv",
      ["dataset", "criterion", "method", "mode", "shots", "acc_mean", "acc_sd", "n"], t2)

# --------------------------------------------------------- t03 paired cluster
t3 = []
for c in CRIT:
    base = {b: seed_values(c, b, "cluster") for b in ("clip", "crl")}
    sbo = seed_values(c, "sbo_crl", "cluster")
    for b, bv in base.items():
        for metric in ("nmi", "acc"):
            if metric == "nmi":
                x = {r["eval_seed"]: float(r["nmi"]) for r in by_crit[c]
                     if r["method"] == "sbo_crl" and r["task"] == "cluster" and r["status"] == "ok"}
                y = {r["eval_seed"]: float(r["nmi"]) for r in by_crit[c]
                     if r["method"] == b and r["task"] == "cluster" and r["status"] == "ok"}
            else:
                x = {r["eval_seed"]: float(r["acc"]) for r in by_crit[c]
                     if r["method"] == "sbo_crl" and r["task"] == "cluster" and r["status"] == "ok"}
                y = {r["eval_seed"]: float(r["acc"]) for r in by_crit[c]
                     if r["method"] == b and r["task"] == "cluster" and r["status"] == "ok"}
            seeds = sorted(set(x) & set(y))
            d = [x[s] - y[s] for s in seeds]
            m, s_ = mean(d), sd(d)
            half = T975_19 * s_ / math.sqrt(len(d))
            t3.append([DATASET[c], c, f"sbo_crl-{b}", metric, f4(m), f4(s_),
                       f4(m - half), f4(m + half), sum(1 for v in d if v > 0), len(d)])
write("t03_paired_cluster.csv",
      ["dataset", "criterion", "comparison", "metric", "mean_diff", "sd_diff",
       "ci95_low", "ci95_high", "n_positive", "n"], t3)

# -------------------------------------------------------- t04 paired fewshot
t4 = []
for c in CRIT:
    for mode in MODES:
        for sh in SHOTS:
            for b in ("clip", "crl"):
                x = seed_values(c, "sbo_crl", "fewshot", mode, sh)
                y = seed_values(c, b, "fewshot", mode, sh)
                seeds = sorted(set(x) & set(y))
                d = [x[s] - y[s] for s in seeds]
                m, s_ = mean(d), sd(d)
                half = T975_19 * s_ / math.sqrt(len(d))
                t4.append([DATASET[c], c, f"sbo_crl-{b}", mode, sh, f4(m), f4(s_),
                           f4(m - half), f4(m + half), sum(1 for v in d if v > 0), len(d)])
write("t04_paired_fewshot.csv",
      ["dataset", "criterion", "comparison", "mode", "shots", "mean_diff", "sd_diff",
       "ci95_low", "ci95_high", "n_positive", "n"], t4)

# ------------------------------------------------------------- t05 ablation
t5 = []
for c in CRIT:
    for arm in ABLATION:
        vals = seed_values(c, arm, "cluster")
        m, s, n = summarise(vals)
        for mode in MODES:
            fs = defaultdict(list)
            for sh in SHOTS:
                v = seed_values(c, arm, "fewshot", mode, sh)
                for k2, val in v.items():
                    fs[k2].append(val)
            fm, fsd, fn = summarise({k: mean(v) for k, v in fs.items()})
            dims = {r["k"] for r in by_crit[c] if r["method"] == arm and r["task"] == "cluster"}
            t5.append([DATASET[c], c, arm, f4(m), f4(s), n, mode, f4(fm), f4(fsd), fn,
                       "/".join(sorted(dims))])
write("t05_ablation.csv",
      ["dataset", "criterion", "arm", "cluster_nmi", "cluster_sd", "n_cluster",
       "mode", "fewshot_mean", "fewshot_sd", "n_fewshot", "k_cluster"], t5)

# ------------------------------------------ t05b ablation increments vs matched_full
t5b = []
for c in CRIT:
    base_cl = seed_values(c, "matched_full", "cluster")
    for arm in ("matched_center", "matched_white", "synth_none", "synth_center", "sbo_crl", "pca"):
        cl = seed_values(c, arm, "cluster")
        seeds = sorted(set(cl) & set(base_cl))
        d = [cl[s] - base_cl[s] for s in seeds]
        t5b.append([DATASET[c], c, arm, "cluster", "nmi", f4(mean(d)), f4(sd(d)),
                    sum(1 for v in d if v > 0), len(d)])
        for mode in MODES:
            x, y = {}, {}
            for sh in SHOTS:
                for s, val in seed_values(c, arm, "fewshot", mode, sh).items():
                    x.setdefault(s, []).append(val)
                for s, val in seed_values(c, "matched_full", "fewshot", mode, sh).items():
                    y.setdefault(s, []).append(val)
            seeds = sorted(set(x) & set(y))
            d = [mean(x[s]) - mean(y[s]) for s in seeds]
            t5b.append([DATASET[c], c, arm, mode, "acc", f4(mean(d)), f4(sd(d)),
                        sum(1 for v in d if v > 0), len(d)])
write("t06_ablation_increment.csv",
      ["dataset", "criterion", "arm", "mode", "metric", "mean_diff", "sd_diff",
       "n_positive", "n"], t5b)

# ------------------------------------------------------------- t06 controls
t6 = []
for c in CRIT:
    ref = seed_values(c, "sbo_crl", "cluster")
    for ctl in CONTROLS:
        val = seed_values(c, ctl, "cluster")
        seeds = sorted(set(val) & set(ref))
        d = [ref[s] - val[s] for s in seeds]
        t6.append([DATASET[c], c, ctl, "cluster", "nmi", f4(mean(val.values())),
                   f4(sd(val.values())), f4(mean(d)), f4(sd(d)),
                   sum(1 for v in d if v > 0), len(d)])
    ref_pca = seed_values(c, "pca", "cluster")
    seeds = sorted(set(ref) & set(ref_pca))
    d = [ref[s] - ref_pca[s] for s in seeds]
    t6.append([DATASET[c], c, "pca", "cluster", "nmi", f4(mean(ref_pca.values())),
               f4(sd(ref_pca.values())), f4(mean(d)), f4(sd(d)),
               sum(1 for v in d if v > 0), len(d)])
    for ctl in CONTROLS + ["pca"]:
        for mode in MODES:
            x = {s: mean([seed_values(c, "sbo_crl", "fewshot", mode, sh)[s] for sh in SHOTS
                          if s in seed_values(c, "sbo_crl", "fewshot", mode, sh)])
                 for s in range(20)}
            y = {s: mean([seed_values(c, ctl, "fewshot", mode, sh)[s] for sh in SHOTS
                          if s in seed_values(c, ctl, "fewshot", mode, sh)])
                 for s in range(20)}
            seeds = sorted(set(x) & set(y))
            d = [x[s] - y[s] for s in seeds]
            t6.append([DATASET[c], c, ctl, mode, "acc",
                       f4(mean([y[s] for s in seeds])), f4(sd([y[s] for s in seeds])),
                       f4(mean(d)), f4(sd(d)), sum(1 for v in d if v > 0), len(d)])
write("t07_controls.csv",
      ["dataset", "criterion", "control", "mode", "metric", "control_mean", "control_sd",
       "v81_minus_control", "sd_diff", "n_positive", "n"], t6)

# ---------------------------------------------------------- t07 dimensions
t7 = []
for c in CRIT:
    cl = [r for r in by_crit[c] if r["task"] == "cluster" and r["method"] == "sbo_crl"]
    M = int(cl[0]["M"])
    k = int(cl[0]["k"])
    e = cl[0]["energy"]
    t7.append([DATASET[c], c, M, k, f4(100 * (1 - k / M)), f4(float(e)) if e else "",
               "cluster(full pool)"])
    for sh in SHOTS:
        ks = sorted({int(r["k"]) for r in by_crit[c]
                     if r["method"] == "sbo_crl" and r["task"] == "fewshot"
                     and r["mode"] == "inductive" and str(r["shots"]) == str(sh) and r["k"]})
        for kk in ks:
            n = sum(1 for r in by_crit[c] if r["method"] == "sbo_crl" and r["task"] == "fewshot"
                    and r["mode"] == "inductive" and str(r["shots"]) == str(sh) and int(r["k"]) == kk)
            t7.append([DATASET[c], c, M, kk, f4(100 * (1 - kk / M)), "",
                       f"inductive {sh}-shot ({n}/20 seeds)"])
write("t08_dimensions.csv",
      ["dataset", "criterion", "M", "k", "compression_pct", "energy", "scope"], t7)

# --------------------------------------------------------------- t08 quality
write("t09_quality.csv",
      ["dataset", "criterion", "rows", "ok", "split_error", "representation_error",
       "downstream_error", "rows_with_warning", "feature_dtype", "text_dtype"], quality)

warn_detail = Counter()
for r in recs:
    if r["warning"]:
        for part in r["warning"].split("; "):
            if part:
                warn_detail[(r["criterion"], r["method"], part[:70])] += 1
print("warning kinds", len(warn_detail))
for k2, v in warn_detail.most_common(8):
    print("  ", k2, v)

# ------------------------------------------------------- t09 dataset summary
t9 = []
for ds in ("CLEVR4", "Cards"):
    crits = [c for c in CRIT if DATASET[c] == ds]
    for scope in (("cluster", "", ""),) + tuple(("fewshot", m, str(s)) for m in MODES for s in SHOTS):
        task, mode, sh = scope
        for meth in MAIN + ["pca"]:
            per_seed = {}
            for c in crits:
                v = seed_values(c, meth, task, mode, sh)
                for s, val in v.items():
                    per_seed.setdefault(s, []).append(val)
            vals = {s: mean(v) for s, v in per_seed.items() if len(v) == len(crits)}
            m, s_, n = summarise(vals)
            t9.append([ds, task, mode, sh, meth, f4(m), f4(s_), n])
write("t10_dataset_summary.csv",
      ["dataset", "task", "mode", "shots", "method", "mean", "sd", "n"], t9)

print("done")