# SBO-CRL V8.0 — final reproduction guide

Accepted algorithm baseline: `b79f02c` on `improvement`; subsequent documentation-only closeout retains identical frozen algorithm. The group leader independently reproduced 432 records and accepted the core algorithm. Use a Git checkout of the final improvement branch; no historical overlay installation is required. Do not overwrite existing experiment results.

## Environment and cached data
Reference environment: Python 3.13.5, NumPy 2.3.5, PyTorch 2.10.0+cpu, scikit-learn 1.8.0; use existing repository dependencies (including scipy, threadpoolctl and pytest). Windows member environment: conda `PythonProject`. Each criterion requires `<criterion>_image_embedding.npy`, `<criterion>_common_texts.npy`, `<criterion>_labels.txt`. CLEVR4: `data/clevr4`; Cards: a separate local directory containing number and suits caches supplied by member4. Check SHA-256 against `experiment_results/improvement/v8_0/results/<criterion>/meta.json`; caches are not committed by this closeout. Exact CLIP source commit and correspondence to raw image ordering are not independently established by these caches.

## Frozen protocol
20% calibration, 80% evaluation, split seed 20261210, eval seeds 0,1,2, KMeans n_init=10 with known cluster count, 1/5/10-shot per class, existing logistic regression probe. Default `anchor`, tau=.97, alpha=.25, ridge ratio=.1; covariance fitted separately on task-normalized calibration responses; no labels in fit. `pca` same anchor-derived rank and reconstructed-coordinate normalization. Optional fixed rank and no spectral calibration available via `SynthesisCandidate.fit` API, not extra arms in the frozen CLI. Six methods per criterion: anchor, pca, matched_full, matched_white, native_evalmean, native_fitmean. Only anchor vs matched_full forms the main results; other comparisons are supplementary. Native eval-pool centering is transductive, distinct from calibration mean.

## Commands (Windows CMD)
From repository root, substitute actual Cards cache path. Use fresh output paths; each criterion directory must not exist. Tests first:

```bat
cd "Clustering & Few-shot"
conda run -n PythonProject python -m pytest tests -q
for %c in (color shape texture count) do conda run -n PythonProject python tools/run_v8_synthesis.py --criterion %c --data-dir data/clevr4 --out ../v8_repro_new
for %c in (number suits) do conda run -n PythonProject python tools/run_v8_synthesis.py --criterion %c --data-dir "D:\path\to\cards" --out ../v8_repro_new
conda run -n PythonProject python tools/summarize_v8_synthesis.py --results ../v8_repro_new --out ../v8_repro_summary.csv
conda run -n PythonProject python tools/report_v8_main.py --results ../v8_repro_new --out ../v8_main_new
```
Use `%%c` in a .bat script. For Unix, run equivalent commands with `python` in the configured environment and shell `for` loops. Optional `--split 20261211` or `20261212` is a separate overlapping split, not the final main protocol. The report script rejects non-main split seeds. Output: each criterion has runs.csv (72 records) and meta.json; summary has 36 criterion/method rows; report_v8_main.py writes main_by_criterion.csv and main_by_dataset.csv. Final main records: 432 total; 108 clustering runs. 205 tests and 8 subtests passed on member Windows and independent leader review. Expected legacy failure simulation emits one warning.

## Timing (separate from main metrics)
From `Clustering & Few-shot`:
```bat
conda run -n PythonProject python tools/benchmark_v8.py --repo .. --clevr data/clevr4 --cards "D:\path\to\cards" --out ../v8_timing_new
```
Use a fresh output directory. Outputs timings.csv and meta.json; final archived summary under v8_0/efficiency. Single-thread CPU, batch sizes 1/256/all, 3 warmups, 7 repeats, median. Excludes encoder, fitting, I/O, downstream training. Timing baseline native_fitmean differs from main matched_full. Single-sample inference is slower. No GPU/system-wide memory or significance claim.

## History and known issues
See `experiment_results/improvement/v8_0/history/INDEX.md` for historical scripts, protocols, raw rows and dependency paths. Do not mix these with final main scores. Historical runner limitations are documented in `V8_KNOWN_ISSUES.md`; frozen algorithms and original records are unchanged.
