# Experimental Results and Analysis (V8.0)

Every number below can be recomputed from the ten tables in `v8_summary/`; per-seed records are in `v8_ablation/`, `v8_controls/`, `v8_efficiency/` and `improvement/v8_0/`.

## 1 Protocol

| Item | Setting |
|---|---|
| Data | CLEVR4 (color / shape / texture / count), Cards (number / suits), cached features |
| Split | 20% calibration, 80% evaluation pool, split seed 20261210 |
| Evaluation seeds | 0, 1, 2 |
| Clustering | K-means, known cluster count, n_init = 10 |
| Few-shot | 1 / 5 / 10 per class, logistic-regression probe |
| Synthesis | tau = 0.97, alpha = 0.25, ridge ratio 0.1 |
| Aggregation | criteria equally weighted; few-shot equally weighted over 1/5/10-shot |
| Official reproduction | 20 seeds on the full dataset, used only in Table 2 and never pooled with the matched protocol above |

Three conventions bind the text:

1. Selection seeds and evaluation seeds are recorded separately and never cross-counted.
2. Three evaluation seeds plus several selection seeds are not independent samples; only the mean and standard deviation across selection seeds are reported.
3. Descriptive reporting only: no p-values, no use of "significant".

The main table compares `anchor` with one baseline, `matched_full` (full width, unwhitened, matched normalisation).

## 2 Reproduction checks

**Unit tests.** 205 passed, 8 subtests passed; the single warning is the intended clustering-failure simulation.

**Cache hashes.** All 18 files (three per condition) match the SHA-256 values in `v8_0/results/<criterion>/meta.json`; k = 25 / 43 / 33 / 21 / 14 / 17.

**Table 1. CLIP and CLIP+CRL reproduction (each cell: NMI / 1-shot / 10-shot)**

| Condition | Official width M→k | Official CLIP | Official CLIP+CRL | V8.0 (matched protocol) | matched_full (matched protocol) |
|---|---|---|---|---|---|
| color | 512→108 | 0.69 / 26.85 / 69.99 | 88.18 / 65.71 / 93.21 | 90.19 / 72.96 / 92.89 | 88.34 / 67.76 / 93.85 |
| shape | 512→318 | 74.59 / 58.17 / 89.48 | 78.58 / 58.73 / 92.29 | 86.66 / 60.34 / 92.84 | 79.72 / 58.04 / 92.44 |
| texture | 512→80 | 1.14 / 17.45 / 36.31 | 10.62 / 18.75 / 45.53 | 13.34 / 22.05 / 46.00 | 10.59 / 19.45 / 45.77 |
| count | 512→60 | 9.42 / 17.50 / 25.45 | 25.75 / 23.38 / 32.42 | 25.29 / 24.51 / 33.30 | 25.48 / 24.65 / 33.77 |
| number | 512→27 | 16.34 / 20.63 / 41.85 | 24.76 / 17.67 / 51.10 | 35.95 / 21.54 / 48.61 | 24.25 / 17.53 / 50.03 |
| suits | 512→46 | 16.44 / 37.64 / 65.99 | 38.65 / 37.12 / 72.65 | 37.62 / 44.78 / 67.82 | 34.27 / 36.10 / 68.92 |

The two official columns come from `baseline_summary.csv`: 20 seeds on the full dataset. The last two come from `improvement/v8_0/`: a single 20/80 split, three evaluation seeds, matched normalisation. **Absolute values of the two protocols must not be subtracted**; the table only confirms direction and order of magnitude, and V8.0's gains hold within the matched protocol only.

The first version of T01 read `T1_clevr4_e1_origin_runs.csv` without filtering on `method`, averaging `clip_origin` together with `off`; color's CLIP NMI was inflated to 44.84 (0.96 from `clip_origin` alone, 0.69 with the official 20 seeds). Cards few-shot was nan because the referenced smoke file covers clustering only. Both are replaced by the official summary table.

**Main table.** Re-aggregating the 432 raw records gives +2.835 NMI and +1.022 few-shot on CLEVR4, +7.520 / +1.342 on Cards, matching the unified protocol.

**Table 2. V8.0 minus matched_full (percentage points)**

| Condition | M→k | Clustering NMI | Clustering ACC | Few-shot ACC |
|---|---|---|---|---|
| color | 108→25 | +1.851 | +1.954 | +1.315 |
| shape | 318→43 | +6.935 | +6.591 | +1.337 |
| texture | 80→33 | +2.744 | +2.437 | +1.461 |
| count | 60→21 | **−0.192** | +4.985 | **−0.026** |
| number | 27→14 | +11.694 | +12.541 | +0.570 |
| suits | 46→17 | +3.346 | +4.582 | +2.114 |
| **CLEVR4** | — | **+2.835** | +3.992 | **+1.022** |
| **Cards** | — | **+7.520** | +8.562 | **+1.342** |

count gains 4.985 ACC while NMI barely moves (−0.192). ACC depends on the optimal cluster-to-class matching; NMI measures overall partition agreement. Under class imbalance, getting the large clusters right inflates ACC while NMI stays insensitive, so this ACC gain is not evidence of better partitions.

## 3 Main result

V8.0 removes 71.77% of the width on CLEVR4 and 55.60% on Cards on average. Per-condition rates vary widely (shape 318→43, 86.5%; number 27→14, 48.1%), set by how the 97% double-centred residual-energy threshold meets each condition's spectrum, not by hand (Figure 4).

Both metrics rise on both datasets, five conditions are positive on both, and count is slightly negative on NMI and few-shot.

**Limitation:** this is a single 20/80 split with three evaluation seeds, a controlled protocol rather than the official full-data one; absolute values must not be compared with the paper's tables.

## 4 What compression costs

Comparing `full_white` (full width + centring + whitening) with `synth_white` (V8.0), more than width differs: the synthesised basis projects the M-wide response onto k reconstructed coordinates, and normalisation also runs on those coordinates. The table below is the cost of the whole compression path, not a pure width effect:

| Dataset | Metric | Full | Synthesised | Difference |
|---|---|---|---|---|
| CLEVR4 | Clustering NMI | 54.446 | 53.883 | −0.563 |
| CLEVR4 | Few-shot | 57.165 | 57.099 | −0.066 |
| Cards | Clustering NMI | 37.309 | 36.783 | −0.526 |
| Cards | Few-shot | 48.758 | 47.830 | −0.928 |

Under an identical calibration pipeline, removing 71.77% / 55.60% of the width costs about half a point of clustering NMI and 0.07 / 0.93 of few-shot accuracy.

The +2.835 / +7.520 in the main table therefore come from spectral calibration; compression itself is a near-zero net loss.

## 5 Same-budget controls

Three controls use V8.0's rank k and follow the same normalisation and calibration protocol:

- `random_text`: draw k of the M text bases at random and project through the frozen VRN compensation; the base transform carries no calibration (`spectral=False`, `calibrated=False`), so "no cal." means zero calibrations and "whitened" exactly one;
- `random_orth`: apply a random orthonormal k-frame to the full response, row-L2 normalise for clustering in the frozen order (a second normalisation follows the calibration on the whitened level only), and for few-shot use the frozen calibration mean mu with reconstructed-coordinate normalisation, the same formula as the `pca` branch, mu fitted on the calibration split only;
- every record carries `n_calibrations` (0 or 1), so the count is verifiable from the data.

Five selection seeds each; means over selection seeds (Table 3, Figure 6).

Neither the V8.0 reference nor the PCA baseline is read from elsewhere: both are fitted inside the control script, in the same process (`run_v8_controls.py`, arms `anchor` and `pca`), on the same split, at the same k, with the same normalisation and the same `SpectralCalibration(alpha=.25)`; deterministic, no selection seed. All five columns of Table 3 come from one run, so no difference crosses a process or an implementation.

`pca` calls the frozen `choose_basis(method='pca')`: `eigh(f.T@f/len(f))` without subtracting the mean, i.e. strict uncentred PCA, keeping the top k directions at the same k as `anchor` (`run_v8_synthesis.py` asserts `models['anchor'].rank == models['pca'].rank`). It is PCA of the response matrix, not of raw CLIP features, and its few-shot normaliser is the `pca` branch (a different formula from the `anchor` branch), as frozen.

Five of the six conditions match the frozen records exactly (difference 0.000). Texture is the exception (`anchor` +0.058, `pca` +0.339). The gap appears only in the degenerate spectrum; the most plausible source is that the two NumPy versions pick different eigenvectors for near-zero eigenvalues, but this was not re-run version by version, so it is not asserted as the only cause. The texture row therefore uses in-process values only.

The reference arms no longer re-apply `row_unit` after the frozen `transform`, which already row-normalises the clustering output. Apart from count's `pca` clustering value moving by +0.03 (KMeans input back on the float32 path), the other eleven reference values are unchanged.

The random orthogonal arm now follows the frozen order for clustering: projection, row L2 normalisation, spectral calibration, row L2 normalisation, with the second normalisation only on the whitened level; the uncalibrated level stops after the first step. The spectral operator is therefore fitted on already normalised representations, matching `synthesis.py` and the `calibrated=False` representation used by the six-arm ablation. The affected cells are the two `random_orth` whitened columns, whose clustering NMI gaps move from 13.17 / 17.14 / 3.22 / 3.26 / 17.84 / 21.06 back to 3.79 / 5.67 / 3.73 / 1.65 / 4.24 / 1.69; every other cell moves by 0.01 at most, because this version takes the row norm in float64 and casts to float32 as `_normalize` does, while the previous one normalised in float32, which flips the KMeans assignment of a few boundary points.

**Correction.** The first version of the script had three defects: the base transform already applied one spectral calibration, so "no cal." was calibrated once and "whitened" twice; `random_orth` few-shot normalised each pool with its own mean; and the reference arms double-normalised rows. Old records, table and figure are kept in `v8_controls_legacy/` for traceability only. After the fix the "no cal." column drops systematically, so the gaps to V8.0 widen; the direction is unchanged.

**Table 3. V8.0 minus same-budget control, NMI (percentage points)**

| Condition | random_text, no cal. | random_text, whitened | random_orth, no cal. | random_orth, whitened | Same-budget PCA |
|---|---|---|---|---|---|
| color | +3.94 | +2.45 | +5.95 | +3.79 | −0.15 |
| shape | +13.25 | +5.46 | +12.03 | +5.67 | +0.07 |
| texture | +0.94 | **−0.23** | +3.26 | +3.73 | +1.35 |
| count | **−0.15** | +0.94 | +0.53 | +1.65 | −0.06 |
| number | +13.92 | +7.56 | +12.69 | +4.24 | −0.17 |
| suits | +7.19 | +5.34 | +3.42 | +1.69 | −0.04 |
| **CLEVR4** | +4.49 | +2.16 | +5.44 | +3.71 | +0.30 |
| **Cards** | +10.55 | +6.45 | +8.06 | +2.97 | −0.11 |

1. Against random orthogonal projection all 24 cells (6 conditions x 2 calibration settings x 2 metrics) are positive: NMI +0.53 to +12.69, few-shot +0.29 to +19.53, without exception.
2. Against a same-budget random text basis, 10 of 12 NMI cells are positive; the two negatives are texture whitened (−0.23) and count uncalibrated (−0.15), both inside the seed spread (2.21 / 0.85). All 12 few-shot cells are positive.
3. Against the same-budget PCA it is essentially tied: CLEVR4 +0.30 NMI and +0.14 few-shot, Cards −0.11 and +0.00; four of the six conditions are negative and only texture is clearly positive (+1.35 NMI, +0.39 few-shot).
4. Seed-to-seed spread is not negligible (clustering NMI): up to 3.58 for random orthogonal projection, 0.72–2.35 for random text bases. A single draw would not support any conclusion.

Conclusion: V8.0's advantage is that it clearly beats random subspaces, not that it beats same-budget PCA. This agrees with Section 9, where mean anchoring failed the 0.5 gate; the two pieces of evidence point to the same judgement.

Method difference: `random_text` runs entirely through the frozen pipeline (including VRN text-group compensation) and is the more comparable control; `random_orth` has no text bases to define its axes, so its normalisation follows the frozen calibration-mean protocol but still differs from the VRN path, as recorded in `v8_controls/*/meta.json`.

## 6 Spectral-calibration ablation

Six arms, same split and evaluation seeds:

- width: full M / synthesised k
- calibration: none / centring only (alpha = 0) / centring + partial whitening (alpha = 0.25)

At alpha = 0 the whitening operator reduces to the identity, so "centring only" subtracts the mean without rescaling. Clustering applies row L2 normalisation after the spectral step in all arms; few-shot does not.

No frozen code is modified: all six arms call the existing `SynthesisCandidate`, `ResponseCandidate` and `SpectralCalibration`, and the alpha = 0 arm only rebuilds the operator with `SpectralCalibration.fit(z, alpha=0)`, because the frozen interface exposes `spectral=True/False` and no alpha.

**Self-check.** `synth_white` matches `anchor` bit-for-bit on 17 of the 18 clustering rows, the exception being texture's seed 1 (0.175: 14.661 vs 14.486). `full_none` matches `matched_full` on 14 rows, the other four differing by −0.103 to +0.022 (number seed 0 −0.103, count seed 1 +0.022, shape seed 2 −0.015, suits seed 0 −0.008). The most likely explanation for the residuals is a different floating-point evaluation order between the two code paths, with eigenvector choice in degenerate subspaces as a further possible contributor (neither was verified item by item); all are below 0.2, none changes the ordering of any condition, and none affects the six-arm comparison (one script, one process, one split) or the main table (frozen records only). The only visible effect on Table 4 is texture sitting 0.06 above Table 2's v8 column, or 0.014 aggregated into the CLEVR4 mean.

**Table 4. Ablation results (criteria equally weighted)**

| Arm | CLEVR4 NMI | CLEVR4 few-shot | Cards NMI | Cards few-shot |
|---|---|---|---|---|
| full / none | 51.034 | 56.081 | 29.244 | 46.487 |
| full / centring | 51.263 | 56.076 | 34.589 | 46.474 |
| full / centring+whitening | 54.446 | 57.165 | 37.309 | 48.758 |
| synth / none | 50.940 | 55.873 | 29.132 | 45.800 |
| synth / centring | 51.351 | 55.867 | 33.447 | 45.799 |
| synth / centring+whitening | 53.883 | 57.099 | 36.783 | 47.830 |

**Table 5. Contribution of the two sub-steps (percentage points)**

| Dataset | Metric | Centring | Whitening |
|---|---|---|---|
| CLEVR4 | Clustering NMI | +0.229 / +0.411 | **+3.183 / +2.532** |
| CLEVR4 | Few-shot | −0.005 / −0.006 | **+1.089 / +1.232** |
| Cards | Clustering NMI | **+5.345 / +4.315** | +2.720 / +3.336 |
| Cards | Few-shot | −0.014 / −0.001 | **+2.285 / +2.031** |

(Left of each pair: full width; right: synthesised.)

1. The few-shot gain comes mainly from whitening. The centring increment stays within ±0.014 in all four pairs; whitening contributes +1.09 to +2.29.
2. For clustering the ordering reverses by dataset: CLEVR4 centring +0.23 and whitening +3.18; Cards centring +5.35 and whitening a further +2.72.
3. So "the gain mainly comes from whitening" holds for CLEVR4 clustering and for few-shot on both datasets, but not for Cards clustering.
4. Most synthesis-versus-full-width gaps stay within one point (no cal. −0.09 / −0.11, whitened −0.56 / −0.53); Cards with centring only is −1.14, just outside one point. Consistent with Section 4.

Environment note: `full_white` (eigendecomposition of a 108-dimensional covariance) differs from the frozen record by 0.053 on color's seed 0. The gap sits in the degenerate part of the spectrum; one explanation consistent with the data is that NumPy 1.26.4 and member 3's 2.3.5 return different eigenvectors for near-zero eigenvalues and alpha = 0.25 < 1 amplifies those directions. This was not re-run version by version, so it is not asserted as the only cause. It appears only in a control arm; `anchor` and `matched_full` reproduce exactly, and all six arms come from one process.

## 7 Few-shot by shot count

**Table 6. V8.0 minus matched_full on few-shot accuracy (percentage points)**

| Dataset | 1-shot | 5-shot | 10-shot |
|---|---|---|---|
| CLEVR4 | +2.493 | +0.771 | −0.198 |
| Cards | +6.345 | −1.062 | −1.258 |

The gain concentrates in 1-shot: CLEVR4's 1-shot improvement is 3.2 times its 5-shot one, which is still positive at +0.77, and only 10-shot turns negative; Cards is negative at both 5 and 10 shots. With fewer samples the probe must rely on the geometry of the features themselves, which is what calibration improves; with more samples it can fit scale differences on its own and the marginal benefit disappears.

Wording must therefore be limited to the 1-shot setting, not "few-shot performance improves".

**Non-converged records.** The `random_text` uncalibrated arm for number has 45 few-shot records, 5 of which hit the lbfgs iteration limit (four 1-shot, selection seeds 0/2/3/4; one 10-shot, selection seed 3). The records are kept as they are: none deleted, none replaced. Raising the iteration limit would change the fitting protocol, which was not done here; if it is added, it must run over all 45 records of that arm, not only the ones that warned.

## 8 Sensitivity to the threshold

**Table 7. tau sweep**

| Dataset | tau = 0.95 | tau = 0.97 | tau = 0.99 | Retained share, 0.95→0.99 |
|---|---|---|---|---|
| CLEVR4 | 53.485 | 53.868 | 54.408 | 0.22 → 0.43 |
| Cards | 36.254 | 36.783 | 37.088 | 0.36 → 0.55 |

The retained share nearly doubles while NMI rises only 0.92 / 0.83. In this range tau mainly controls the budget and barely affects accuracy, so tau = 0.95 is the better choice on efficiency grounds; 0.97 was frozen during exploration and was not tuned on Cards results.

Because tau is tightly coupled to the budget, this analysis cannot replace the equal-budget control in Section 9.

## 9 Adaptive allocation and equal budget

From member 3's V7.10 three-split experiment; verified here, not rerun (`t07_budget_control.csv`).

| Comparison | NMI diff. (pp) | Few-shot diff. (pp) | Gate 0.5 / 0.5 |
|---|---|---|---|
| Adaptive vs fixed allocation, equal total width | +0.324 | +0.750 | not met |
| Mean anchoring vs strict uncentred PCA | +0.337 | +0.023 | not met |

Neither reaches the gate fixed before the runs, so we claim neither that adaptive allocation beats fixed allocation nor that mean anchoring beats classical PCA. Mean anchoring remains a frozen reference implementation, not a demonstrated novelty. The second row and the PCA column of Table 3 come from different run batches (V7.10 three splits vs the V8.0 frozen records); same order of magnitude, same direction.

The three splits are overlapping splits of the same samples, not three independent datasets and not replicate confidence intervals.

## 10 Computational efficiency

Single-threaded CPU, batch 1 / 256 / full, 3 warm-ups and 7 repeats, median. Device: Intel i7-14650HX (16C/24T), 15.7 GB, Windows 10 (10.0.26300); Python 3.10.11 / NumPy 1.26.4 / PyTorch 2.14.1 / scikit-learn 1.5.2; full record in `t10_environment.json`.

Baseline `native_fitmean` (calibration mean, native width) differs from V8.0 in two steps: no compression and no spectral calibration. Table 8 therefore times the whole V8.0 representation build against the full-width build, not the saving from compression alone; the compression-only part is the projection rows of Table 9. Timings exclude encoder inference, file I/O, calibration fitting and downstream training. The "full batch" rows in `t10_efficiency.csv` carry the actual sample count (8425 for CLEVR4, 6424 for Cards).

**Table 8. Measured speed-up at full batch (> 1 means V8.0 is faster)**

| Condition | Pure projection | Clustering representation | Few-shot representation |
|---|---|---|---|
| color | 2.11 | 1.02 | 2.59 |
| shape | 3.92 | **1.69** | **4.26** |
| texture | 1.22 | **0.58** | 1.51 |
| count | 1.31 | **0.70** | 1.73 |
| number | **0.80** | **0.60** | 1.51 |
| suits | 0.99 | **0.78** | 1.94 |

1. Pure projection speeds up four conditions (1.22–3.92), against a theoretical 1 − k/M reduction of 59%–86%. number (0.80) and suits (0.99) are the exceptions: their original widths are only 27 and 46, so even with reductions of 48% / 63% the absolute multiply-add saving does not cover the fixed overhead.
2. The few-shot representation is faster on all six conditions (1.51–4.26); the saving covers not only the projection but also element-wise normalisation over the full width.
3. The clustering representation is clearly faster only on shape (1.69), flat or slower elsewhere. That path adds a k×k spectral transform plus row L2 normalisation after the projection, and at small k (33 / 21 / 14 / 17) this fixed cost exceeds the projection saving.
4. Single-sample inference is slower in all 18 combinations (0.13–0.47), since every call pays the fixed spectral transform and normalisation.

Whether clustering pays off comes down to the projection saving minus the fixed per-call cost, so a single speed-up cannot explain a cross-machine disagreement. A second run decomposes it (`components.csv`, same cache, split and operators, single thread, 2 warm-ups, 7 repeats, full-batch medians):

**Table 9. Clustering path, time per stage (full batch, ms)**

| Condition | Native baseline | Full-width projection | k-width projection | After normalisation | Spectral calibration | Shipped path | Projection gain | Net speed-up |
|---|---|---|---|---|---|---|---|---|
| color | 16.9 | 15.8 | 4.4 | 10.9 | 3.4 | 15.8 | 3.56 | 1.07 |
| shape | 45.3 | 41.9 | 6.7 | 15.9 | 6.7 | 24.0 | 6.23 | 1.89 |
| texture | 12.5 | 12.0 | 5.6 | 14.4 | 4.6 | 19.9 | 2.12 | 0.63 |
| count | 9.7 | 9.6 | 3.5 | 9.9 | 2.7 | 13.1 | 2.75 | 0.74 |
| number | 3.4 | 3.3 | 1.6 | 4.1 | 0.5 | 5.2 | 2.04 | 0.66 |
| suits | 4.9 | 4.6 | 2.4 | 5.1 | 0.6 | 6.2 | 1.93 | 0.79 |

The projection itself does get faster (1.93–6.23×, following 1 − k/M), but `api_nocal` still costs 2.1–2.8× the k-width matmul, because that stage is float64 round-trips plus row normalisation, whose cost scales with k and not with M; calibration adds another 0.5–6.7 ms. Net speed-up is projection gain divided by (1 + normalisation/projection + calibration/projection), and only shape (6.23× projection gain) and color (3.56×) keep a positive margin.

The disagreement with member 3's Linux run (five clustering conditions faster there) has a plausible explanation from this decomposition: the projection gains are of the same order on both machines, while the ratio of normalisation cost to the k-width matmul differs (2.1–2.8 here, lower there), so the same frozen code lands above 1. That is one explanation consistent with the data; the same decomposition was not run on both machines, and compiler, thread library and NumPy version may also contribute, so the gap is not attributed to a single cause. What can be said is that neither number is wrong: the fixed overhead simply weighs differently, which is why efficiency must be reported with device, versions and implementation path.

The 1.51–4.26 few-shot range is not all projection either: the native baseline takes a row standard deviation over the full width (cost proportional to M) while V8.0 takes it over k, so that term shrinks with M/k as well.

Three layers must stay apart: theoretical compute (1 − k/M, definite); measured representation-construction time (the table, sensitive to the absolute size of k and to implementation overhead); end-to-end time (not measured, excludes the encoder, cannot be extrapolated). The same applies to memory: the synthesised basis and two spectral matrices add O(kd) + O(k²), so a reduced projection cost does not imply a proportional reduction in whole-system memory.

## 11 The seven research questions

**(1) Why could round-1 text filtering not reliably beat random?**
At a 50% budget no method reliably beat random across the four CLEVR4 conditions: semantic representativeness led only on color (+0.71), trailed by 0.06 on shape and 1.93 on texture, and on count random itself was worst. A single small lead is not a pattern; high cosine similarity between text bases does not imply redundant responses. Fixed-threshold deduplication failed separately: under the raw convention the retained share ran from 1.3% to 94% (texture kept 1 of 80 at tau = 0.8; color kept 102 of 108 at tau = 0.98), and count's 60 bases collapsed to 1 at tau ≤ 0.9, which is why the protocol moved to a fixed budget. These negative results motivated the shift to the response space.

**(2) Can it compress heavily while maintaining or improving performance?**
Yes, but keep the two apart: compression costs 0.56 / 0.53 NMI and 0.07 / 0.93 few-shot, while both metrics rise against the uncalibrated full-width baseline (+2.835 / +1.022, +7.520 / +1.342). The gain comes from spectral calibration.

**(3) What does each component do?**
Calibration delivers performance, synthesis delivers compression, and their relative weights depend on dataset and task. Whitening contributes +1.09 to +2.29 on few-shot and +3.18 on CLEVR4 clustering; centring contributes +5.35 on Cards clustering, +0.23 on CLEVR4 clustering and nothing on few-shot; synthesis costs 0.07–0.93 against full width. Synthesis is also not arbitrary compression: all 24 cells beat random orthogonal projection and 10 of 12 NMI cells beat a random text basis (the negatives sit inside seed spread), but it ties with same-budget PCA (+0.30 / −0.11). At a given budget it clearly beats random subspaces and sits at the PCA level; a stable independent accuracy advantage is not demonstrated.

**(4) Why is the gain concentrated in 1-shot?**
With fewer samples the probe cannot compensate for scale and anisotropy, so the geometry improved by calibration acts directly on the boundary; at 5–10 shots it can fit scale differences and the marginal benefit vanishes or turns negative (Cards −1.06 / −1.26). Cards' few-shot mean stays positive because +6.35 at 1-shot covers the losses at the other two settings.

**(5) Do adaptive allocation and mean anchoring add anything?**
Neither reaches the gate (+0.324 / +0.750 and +0.337 / +0.023 against 0.5 / 0.5), so no advantage and no significance is claimed. Mean anchoring stays as a frozen reference, without a claim of superiority over classical PCA.

**(6) Where does it actually speed up?**
In batched settings, pure projection (four of six conditions, 1.22–3.92) and few-shot representation (all six, 1.51–4.26); clustering representation only clearly on shape (1.69), 0.58–1.02 elsewhere (color 1.02, essentially flat), most plausibly because fixed per-call cost eats the projection gain (Table 9); single-sample inference slower everywhere (0.13–0.47); end-to-end not measured. The applicable regime is batched, with a few-shot downstream task.

**(7) Limitations**
1. The performance gain comes mainly from spectral calibration, a classical technique, not a new representation-learning mechanism; the split between centring and partial whitening depends on dataset and task (CLEVR4 clustering relies on whitening, Cards clustering on centring). Same-budget PCA ties with V8.0 (+0.30 / −0.11), and an independent contribution from mean anchoring does not appear under this protocol either.
2. Compression is a net loss (0.07–0.93) with a clear direction; "compression improves accuracy" cannot be claimed.
3. count is negative on both NMI and few-shot; against the random text basis there are two slight negatives (texture whitened −0.23, count uncalibrated −0.14), both inside seed spread.
4. The few-shot gain is concentrated in 1-shot; Cards is negative at 5 and 10 shots.
5. Efficiency is environment-dependent: the clustering pay-off is set by projection gain against the fixed per-call cost (ratio 2.1–2.8 here, hence most conditions slower), single-sample inference never speeds up, and end-to-end time was not measured.
6. Only descriptive statements are supported: three evaluation seeds, no significance test, a single 20/80 split rather than the official protocol, and a strong tau–budget coupling that makes sensitivity analysis and equal-budget control non-interchangeable.

## 12 Index

| Item | Content | File |
|---|---|---|
| Table 1 | Reproduction check | `v8_summary/t01_reproduction.csv` |
| Table 2 | Main results | `v8_summary/t03_v8_main.csv` |
| Table 3 | Same-budget controls | `t05_controls_same_budget.csv` |
| Tables 4–5 | Spectral ablation | `t06_ablation.csv` |
| Table 6 | Per-shot | `t08_shots.csv` |
| Table 7 | Threshold sensitivity | `t09_sensitivity.csv` |
| Table 8 | Efficiency | `t10_efficiency.csv`, `t10_environment.json` |
| Table 9 | Clustering path by stage | `v8_efficiency/components.csv` |
| — | Round-1 exploration | `t02_round1_exploration.csv` |
| — | Compression | `t04_compression.csv` |
| — | Equal-budget control | `t07_budget_control.csv` |
| Figure 4 | Dimensionality allocation | `v8_figures/fig4_compression.png` |
| Figure 5 | Six-arm ablation | `fig5_ablation.png` |
| Figure 6 | Same-budget controls | `fig6_controls.png` |
| Figure 7 | Per-shot | `fig7_shots.png` |
| Figure 8 | Threshold sensitivity | `fig8_sensitivity.png` |
| Figure 9 | Efficiency | `fig9_efficiency.png` |

Figures 1–3 (workflow, dimensionality schematic, performance deltas) come from the method chapter and are numbered by member 5. Figure 4 overlaps Figure 2 in content; keep one when integrating. The three round-1 figures (`figures/`) illustrate the motivation and are not mixed into this chapter; English-labelled versions of the same three are in `figures_en/`.
