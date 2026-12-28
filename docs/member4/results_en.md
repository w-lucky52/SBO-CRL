# Results and Analysis (V8.1 Unified Evaluation Protocol)

All V8.1 results come from the 24,360 records under `experiment_results/improvement/v8_1/`, aggregated by `scripts/summarize_v81.py` without manual adjustment. V8.0 results (20% calibration / 80% evaluation) are archived and must not be subtracted from these numbers.

## 1 Protocol and statistics

- Data: CLEVR4 full pool, 10,531 samples (color / shape / texture / count, text-basis width M = 108 / 318 / 80 / 60); Cards full pool, 8,029 samples (number / suits, M = 27 / 46). Features and text bases are float16.
- Clustering: fitted on all unlabeled samples, 20 evaluation seeds, `n_init='auto'`, number of clusters fixed to the true class count (CLEVR4 10; Cards number 13, suits 4).
- Few-shot: 1/5/10 training samples per class, all remaining samples used for testing, 20 repetitions; transductive (full-pool unlabeled adaptation) and inductive (training-set-only fitting) modes share identical splits.
- Adaptive rank: k is set by the double-centered image-text response residual energy of the current fitting pool (threshold 0.97), and includes one fixed mean-anchor direction built from M plus the residual directions. k therefore depends on the fitting pool: full-pool clustering fitting gives one fixed value per criterion, while inductive mode refits it per shot and seed.
- Normalization: CRL clustering applies row-wise L2 normalization only and learns no cross-sample statistic; CRL few-shot additionally subtracts a global scalar mean and divides by the per-row sample SD, with the mean taken over the full pool in transductive mode and over the training set in inductive mode. Spectral calibration applies centering plus partial whitening with whitening exponent 0.25 and ridge ratio 0.1.
- Scale: 29 arms × 20 seeds × 7 tasks per condition = 4,060 records per condition, 24,360 in total, all with `status=ok`.
- Statistics: mean and sample SD over the 20 seeds; paired differences use the same evaluation seed on both sides; the five selection seeds of a random control are averaged inside each evaluation seed first, giving 20 paired values (not 100 independent seeds); 95% CIs use t(19) = 2.093.
- Not done: no algorithm parameter was retuned on the new results; this round contains no timing experiment.

## 2 Full-pool clustering

**Table E1. Full-pool clustering, 20 seeds (mean ± sample SD, %)**

| Criterion | CLIP NMI | CRL NMI | SBO-CRL NMI | CLIP ACC | CRL ACC | SBO-CRL ACC |
|---|---|---|---|---|---|---|
| color | 0.69 ± 0.68 | 88.18 ± 1.19 | 88.22 ± 2.05 | 12.14 ± 0.61 | 87.41 ± 3.98 | 86.81 ± 5.36 |
| shape | 74.59 ± 2.06 | 78.58 ± 1.49 | 83.29 ± 2.38 | 74.35 ± 4.61 | 82.43 ± 5.10 | 84.24 ± 6.76 |
| texture | 1.14 ± 0.33 | 10.56 ± 0.81 | 11.75 ± 2.01 | 13.15 ± 0.41 | 25.12 ± 1.11 | 25.29 ± 2.27 |
| count | 9.42 ± 0.58 | 25.75 ± 0.55 | 25.18 ± 0.32 | 18.90 ± 0.52 | 26.42 ± 0.79 | 30.47 ± 0.50 |
| number | 16.34 ± 1.28 | 24.76 ± 0.59 | 36.37 ± 0.29 | 18.64 ± 1.11 | 28.45 ± 0.73 | 41.60 ± 0.54 |
| suits | 16.44 ± 2.94 | 38.65 ± 3.46 | 37.85 ± 0.01 | 43.63 ± 2.17 | 64.57 ± 8.70 | 59.72 ± 0.02 |

**Table E2. Paired difference SBO-CRL − CRL, clustering (20 paired seeds)**

| Criterion | ΔNMI | 95% CI | seeds > 0 | ΔACC | 95% CI | seeds > 0 |
|---|---|---|---|---|---|---|
| color | +0.04 | [−1.1129, +1.1850] | 11/20 | −0.60 | [−4.04, +2.83] | 9/20 |
| shape | +4.70 | [+3.46, +5.94] | 19/20 | +1.81 | [−1.49, +5.11] | 12/20 |
| texture | +1.19 | [+0.19, +2.18] | 15/20 | +0.17 | [−1.05, +1.38] | 10/20 |
| count | −0.56 | [−0.85, −0.28] | 3/20 | +4.05 | [+3.63, +4.47] | 20/20 |
| number | +11.60 | [+11.34, +11.87] | 20/20 | +13.15 | [+12.71, +13.59] | 20/20 |
| suits | −0.80 | [−2.42, +0.82] | 10/20 | −4.85 | [−8.92, −0.77] | 10/20 |

Against CLIP, SBO-CRL gains +8.69 (shape) to +87.53 (color, where CLIP is close to chance) NMI, and all six CIs exclude zero.

Against CRL, shape (+4.70) and number (+11.60) have positive NMI differences on 19/20 and 20/20 seeds, respectively; texture is weakly positive (+1.19, CI lower bound +0.19); color is a tie (+0.04); count has slightly lower NMI (−0.56) but clearly higher ACC (+4.05); suits is negative on both NMI and ACC (−0.80 / −4.85), with the ACC CI excluding zero. At dataset level, CLEVR4 moves from 21.46 (CLIP) / 50.77 (CRL) to 52.11, and Cards from 16.39 / 31.71 to 37.11.

This differs from V8.0 (+2.835 / +7.520), but the gap cannot be attributed to the data split alone. The V8.0 main table used matched_full (full dimensionality, no spectral calibration) as its baseline, whereas V8.1 uses the original CRL; original CRL clustering applies row-wise L2 normalization and needs no cross-sample fitting, but a change in evaluation samples can still affect the clustering result, and this factor was not isolated in this round. The two protocols also differ in evaluation scope (80% subset vs full pool), number of evaluation seeds (3 vs 20) and KMeans initialization (`n_init=10` vs `n_init='auto'`), and these factors together with the baseline definition determine the numeric gap. Under the full-pool protocol the advantage over CRL is criterion-dependent and cannot be stated as an overall improvement.

## 3 Few-shot classification

**Table E3. Paired few-shot difference SBO-CRL − CRL (percentage points)**

| Criterion | shots | ΔACC transductive [95% CI] | ΔACC inductive [95% CI] |
|---|---|---|---|
| color | 1 | +5.33 [+4.12, +6.55] | +2.08 [+1.19, +2.98] |
| color | 5 | −0.33 [−0.70, +0.04] | −0.56 [−1.03, −0.10] |
| color | 10 | −0.78 [−0.99, −0.57] | −0.76 [−1.01, −0.50] |
| shape | 1 | +3.36 [+1.87, +4.86] | +1.79 [+0.75, +2.84] |
| shape | 5 | +1.59 [+1.10, +2.08] | +0.68 [+0.22, +1.15] |
| shape | 10 | +0.65 [+0.49, +0.81] | +0.25 [+0.0029, +0.4918] |
| texture | 1 | +2.18 [+1.54, +2.81] | +0.40 [−0.17, +0.96] |
| texture | 5 | +1.59 [+1.27, +1.91] | +0.17 [−0.18, +0.52] |
| texture | 10 | +0.51 [+0.28, +0.74] | −0.51 [−0.93, −0.10] |
| count | 1 | +0.39 [−0.27, +1.05] | −0.04 [−0.44, +0.36] |
| count | 5 | +0.18 [−0.08, +0.43] | +0.21 [−0.05, +0.46] |
| count | 10 | −0.10 [−0.30, +0.10] | −0.10 [−0.29, +0.09] |
| number | 1 | +4.25 [+3.68, +4.81] | +2.81 [+2.21, +3.41] |
| number | 5 | −0.80 [−1.02, −0.58] | −1.80 [−2.35, −1.25] |
| number | 10 | −1.33 [−1.62, −1.03] | −1.93 [−2.30, −1.56] |
| suits | 1 | +6.71 [+4.64, +8.78] | +3.83 [+2.13, +5.54] |
| suits | 5 | −0.52 [−0.96, −0.07] | −0.92 [−1.58, −0.25] |
| suits | 10 | −0.65 [−0.96, −0.34] | −1.15 [−1.80, −0.49] |

Transductive accuracy exceeds CLIP on every criterion at every shot count. Relative to CRL in the same mode, transductive 1-shot gains range from 0.39 to 6.71 pp. Unadjusted paired 95% intervals lie above zero for all criteria except count. Inductive 1-shot means improve except on count (−0.04). At 5 shots, three criteria improve in each mode. At 10 shots, only shape and texture improve in transductive mode and only shape improves in inductive mode.

The drop is clearest on Cards: number gives −0.80 / −1.33 (transductive) and −1.80 / −1.93 (inductive) at 5 and 10 shots, suits gives −0.52 / −0.65 and −0.92 / −1.15, and the upper bound of the 95% CI is below zero in all eight comparisons. Texture behaves differently in the two modes: transductive is +2.18 / +1.59 / +0.51 and stays positive as shots grow, whereas inductive is +0.40 / +0.17 / −0.51, with both 1- and 5-shot CIs covering zero and 10 shots significantly negative. We did not isolate the effect of fitting-set size.

Transductive and inductive modes differ mainly for SBO-CRL: CRL clustering applies row-wise L2 normalization and, for few-shot, subtracts a global scalar mean whose effect is small (the largest gap is 0.14 pp, on suits at 1 shot). For SBO-CRL the gap comes from the fitting scope of the rank, semantic basis and spectral transform and peaks at 1 shot (color 71.04 vs 67.72, Cards number 21.92 vs 20.44, suits 43.82 vs 41.08). The largest absolute gap over criteria falls with more shots but stays on the order of 1 pp at 10 shots: 3.32 pp (color) at 1 shot, 1.41 pp (texture) at 5 shots and 1.02 pp (texture) at 10 shots.

Dataset means weight criteria equally. Values are accuracies (%) at 1/5/10 shots, with CRL first and SBO-CRL second. On CLEVR4, transductive means are 41.64 / 60.21 / 65.86 versus 44.46 / 60.97 / 65.93. Inductive means are 41.63 / 60.21 / 65.86 versus 42.69 / 60.33 / 65.58. On Cards, transductive means are 27.39 / 55.85 / 61.87 versus 32.87 / 55.19 / 60.88. Inductive means are 27.44 / 55.89 / 61.86 versus 30.76 / 54.53 / 60.32. Using unrounded means, Cards accuracy falls by 0.66 / 0.99 pp at 5/10 shots in transductive mode and by 1.36 / 1.54 pp in inductive mode.

## 4 Calibration and synthesis ablation

**Table E4. Ablation increments over the full-width, uncalibrated matched baseline (matched_full), dataset mean over criteria, pp. Accuracy averages the three shot counts equally**

| Arm | CLEVR4 ΔNMI | CLEVR4 ΔACC (trans.) | Cards ΔNMI | Cards ΔACC (trans.) |
|---|---|---|---|---|
| full width + centering | −0.06 | 0.00 | +2.23 | +0.01 |
| full width + centering + partial whitening | +2.28 | +1.46 | +6.04 | +2.12 |
| synthesis at k, no calibration | −0.16 | −0.24 | +0.69 | −0.70 |
| synthesis at k + centering | −0.01 | −0.24 | +2.21 | −0.69 |
| synthesis at k + centering + partial whitening (SBO-CRL) | +1.31 | +1.22 | +5.41 | +1.28 |
| PCA at the same k | +1.44 | +1.10 | +5.35 | +1.31 |

Per-criterion increments are in `tables/t06_ablation_increment.csv`. Relative to matched_full, the combined NMI change from centering and partial whitening at full width is +7.58 (shape), +12.45 (number), +1.37 (texture) and +0.81 (color), while count (−0.66) and suits (−0.37) are flat or slightly negative. Centering is strongly criterion-dependent: +6.40 on number, +1.77 on color, between −1.94 and −0.15 elsewhere, negative on suits and count.

The two factors can be separated: the sequential increment of centering is the "full width + centering" arm, and that of additional whitening is "full width + centering + whitening" minus "full width + centering". For number, +12.45 therefore splits into +6.40 from centering and +6.05 from additional whitening; shape is −0.15 plus +7.73, color +1.77 plus −0.96, texture −0.67 plus +2.04, count −1.20 plus +0.54, and suits −1.94 plus +1.57. Whitening thus contributes positively on shape, texture, count, suits and number and offsets part of the centering gain on color, while centering is positive only on color and number.

Relative to matched_full, synthesis alone raises clustering NMI by 1.56 pp on Suits. Differences on the other five criteria range from −0.27 to 0.00 pp. Averaged equally across the three shot counts, few-shot accuracy changes are negative for all six criteria in both modes (−1.52 to −0.07 pp). With synthesis and centering, NMI differences are positive on Color (+2.48) and Number (+6.33) and negative on the other four criteria. The complete SBO-CRL reaches +1.31 (CLEVR4) and +5.41 (Cards) NMI over the matched_full baseline, and +1.22 / +1.28 pp in transductive and +0.30 / +0.14 pp in inductive few-shot accuracy.

Synthesis primarily reduces width. The incremental effects of centering and additional whitening vary across criteria and tasks.

## 5 Same-rank controls

**Table E5. SBO-CRL minus control (dataset mean, pp, transductive accuracy. All few-shot contrasts in this section average 1, 5 and 10 shots equally before comparing criteria)**

| Control | CLEVR4 ΔNMI | CLEVR4 ΔACC | Cards ΔNMI | Cards ΔACC |
|---|---|---|---|---|
| random text basis, no calibration | +3.22 | +3.80 | +10.50 | +6.49 |
| random text basis + whitening | +1.56 | +2.25 | +5.69 | +4.94 |
| random orthogonal basis, no calibration | +4.32 | +4.30 | +8.62 | +15.22 |
| random orthogonal basis + whitening | +2.82 | +0.83 | +3.16 | +4.20 |
| PCA at the same k | −0.13 | +0.12 | +0.06 | −0.04 |

Per-criterion values are in `tables/t07_controls.csv`. Against a random orthogonal basis with the same calibration, SBO-CRL is positive on the clustering NMI of all six criteria (+1.81 to +4.49); few-shot is −0.14 (count) to +7.62 pp in transductive mode and +0.66 to +6.36 pp in inductive mode. This comparison covers only the sampled random orthogonal bases.

Against a random text basis, clustering is positive except texture (−1.39) once whitening is applied (+1.07 to +7.56), while without calibration count (−0.04) and texture (−0.35) are near zero or slightly negative; few-shot is positive under both calibration settings (ranges pooled over the two settings: +0.63 to +7.12 transductive, +1.04 to +12.35 inductive). The relative margins against the two random controls vary across criteria and tasks.

Against PCA at the same rank, the clustering difference lies between −0.46 and +0.17, the few-shot difference between −0.07 and +0.20 in transductive mode and between −0.31 and +0.14 in inductive mode — overall the differences are small (at most 0.5 pp), with no consistent lead observed in either direction. The paper should state that the two behave similarly at this rank rather than claim statistical equivalence. The value of the semantic basis is that the rank follows from the residual energy of the fitting pool without labels or search, not a markedly better representation at equal width.

## 6 Actual dimensions

**Table E6. Actual synthesis rank, full-pool fitting**

| Criterion | M | k | compression | energy |
|---|---|---|---|---|
| color | 108 | 25 | 76.85% | 0.9705 |
| shape | 318 | 43 | 86.48% | 0.9701 |
| texture | 80 | 33 | 58.75% | 0.9715 |
| count | 60 | 21 | 65.00% | 0.9723 |
| number | 27 | 14 | 48.15% | 0.9766 |
| suits | 46 | 17 | 63.04% | 0.9739 |

CLEVR4 averages 71.77% compression and Cards 55.60%. The rank is set by the double-centered image-text response residual energy of the fitting pool: the projection is first centered across samples for each text direction, then across each row, the residual directions are accumulated until 97% of the energy is covered, and one fixed mean-anchor direction built from M is added. The rank therefore depends on the fitting pool and varies with the sample split; the six full-pool values here (25 / 43 / 33 / 21 / 14 / 17) coincide with those reported in V8.0 because both fitting pools reach the threshold with the same number of residual directions, which is not guaranteed by construction. The energy column in the table is measured on the k-dimensional projection including the anchor, while the 0.97 threshold applies to the residual directions only. Texture is the least compressed CLEVR4 criterion (58.75%), while the least compressed criterion overall is Cards number (48.15%).

Inductive rank varies with the shot count and, within one shot count, across seeds: Cards suits 4–5 at 1 shot, 10–13 at 5 shots, 12–14 at 10 shots; CLEVR4 shape 10 at 1 shot, 25–26 at 5 shots, 31–34 at 10 shots. Report the distribution rather than a single constant.

## 7 Data quality and anomalies

- All 24,360 records have `status=ok`; `split_error`, `representation_error` and `downstream_error` are zero; every `meta.json` reports `complete=true` with the expected row count.
- 26 few-shot records on Cards number carry `ConvergenceWarning: lbfgs failed to converge` (random_text_none 22, synth_none 2, synth_center 2), all at 1 shot. They are kept as recorded and included in the statistics, not replaced or zero-filled. Any follow-up check must re-run with a single higher iteration cap, never a selective replacement.
- All features and text bases are float16; whitening exponent 0.25 and ridge ratio 0.1 in spectral calibration, and the rank threshold on residual energy is 0.97.

## 8 Relation to V8.0

V8.0 fitted on a 20% calibration split, evaluated on 80%, and used 3 seeds; V8.1 uses the complete dataset and 20 seeds. The two sets of numbers are not subtractable, and the V8.0 main table must not be quoted as a new-protocol result. Timing was not repeated, so the V8.0 per-component timing discussion applies to the old protocol only.

## 9 Conclusions

1. Under the unified full-pool protocol, SBO-CRL beats CLIP consistently and by a wide margin: +8.69 to +87.53 NMI in clustering; few-shot is positive at 1/5/10 shots in transductive mode, and inductive mode has a single exception (Cards number at 1 shot, −0.19).
2. Against original CRL the advantage is criterion-dependent: robustly positive on shape (+4.70 NMI) and number (+11.60 NMI / +13.15 ACC), weakly positive on texture, a tie on color, slightly lower NMI but higher ACC on count, and negative mean differences on both metrics for Suits, with the paired 95% interval for NMI spanning zero.
3. The few-shot advantage is concentrated at 1 shot (+0.39 to +6.71 pp in transductive mode); at 5 and 10 shots it is on par with CRL and turns negative on Cards (number −0.80 / −1.33 transductive and −1.80 / −1.93 inductive, suits in the same direction). The transductive–inductive gap is largest at 1 shot, and the largest absolute criterion-level gap is 3.32 / 1.41 / 1.02 pp at 1 / 5 / 10 shots.
4. At full width, adding partial whitening after centering raises NMI on five criteria and lowers it by 0.96 pp on Color. On Number, the combined gain of 12.45 pp comprises 6.40 pp from centering and 6.05 pp from additional whitening. Synthesis primarily reduces width and shows no consistent gain on its own.
5. Few-shot differences average the three shot counts equally. At matched rank, against the random orthogonal basis with whitening, clustering is positive on all six criteria (+1.81 to +4.49) and few-shot ranges from −0.14 to +7.62 pp (transductive) and +0.66 to +6.36 pp (inductive); against the random text basis with whitening, clustering is positive except texture (−1.39) (+1.07 to +7.56) and few-shot ranges from +0.63 to +6.39 pp (transductive) and +1.04 to +11.15 pp (inductive), so the result cannot be summarised as uniformly positive against every random basis. Against PCA at the same rank, clustering spans −0.46 to +0.17 and few-shot spans −0.07 to +0.20 (transductive) and −0.31 to +0.14 (inductive): the differences are small overall with no consistent lead observed. The paper should not claim that the semantic basis is a better representation than a linear subspace; the claim is a compact basis whose rank needs no labels or search, combined with centering and partial whitening.
6. Preserved negative results: clustering on count and suits, Cards at 5/10 shots, texture against the random-text control, and the 26 non-converged records on number.

## 10 Limitations

- Two datasets, six criteria, only two criteria on Cards; criterion-level conclusions extrapolate poorly.
- The 20 evaluation seeds vary clustering initialization and few-shot training sets within a fixed image pool. Paired intervals do not quantify variation across independent datasets.
- SBO-CRL 1-shot accuracy SDs vary widely across criteria (2.1 to 8.1 pp), so single-criterion differences must be read together with the paired CI.
- No multiple-comparison correction; testing six criteria at once requires a stricter threshold.
- The PCA control uses exactly the synthesis rank and its optimal rank was not searched, so "small overall difference, no consistent lead" holds at that rank only.