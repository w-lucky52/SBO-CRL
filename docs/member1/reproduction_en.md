# 4  Experimental Setup and Reproduction

We reproduce the clustering and few-shot classification experiments of Conditional Representation Learning (CRL) [1] on CLEVR4-10k and Cards. We compare CLIP, original CRL and SBO-CRL on the same samples and evaluation seeds. We hold the encoders and descriptor lists fixed to isolate the effects of constructing and calibrating conditional responses.

## 4.1  Experimental environment

We extract image and text features on the GPU using frozen CLIP ViT-B/32 encoders [2]. Representation fitting, K-means and logistic regression run on the CPU using cached features. The evaluator limits PyTorch and the underlying numerical thread pools to one thread each.

**Table 1. Independent reproduction environment. Hardware refers to the replication workstation.**

|Component|Configuration|
|---|---|
|System and CPU|Windows 11 · Intel Core i9-14900HX (24 cores, 32 threads)|
|Memory and GPU|15.63 GiB RAM · NVIDIA GeForce RTX 4060 Laptop GPU (8 GB)|
|Runtime|Python 3.10.22 · PyTorch 2.14.1+cu126 · CUDA 12.6|
|Libraries|torchvision 0.29.1+cu126 · NumPy 1.26.4 · SciPy 1.13.1 · scikit-learn 1.5.2|

The full suite used Python 3.10.11. Both runs recorded identical PyTorch, NumPy, SciPy and scikit-learn versions.

## 4.2  Datasets and feature construction

CLEVR4-10k contains 10,531 images. Each criterion (Color, Shape, Texture or Count) defines ten classes. Cards contains 8,029 images with 13 rank classes (Number) and four suit classes (Suits). Each criterion assigns task-specific labels to the same image collection. We count each image once per dataset.

We use the descriptor lists and prompt templates distributed with the implementation. Images retain their loader order in batches of 100, including the final partial batch. We encode each prompted descriptor, apply row-wise L2 normalization to both modalities and cache the vectors in float16 alongside the image labels. The image matrix I and text matrix T have shapes N × 512 and M × 512, where N counts images and M counts descriptors. We compute the response R = ITᵀ in float32.

We generate text embeddings locally from the supplied lists. Appendix A.2 of [1] gives an example prompt. The available records do not establish the model revision, temperature or sampling count for each list. We use SHA-256 digests to verify that both evaluations consume identical caches.

We use the algorithm frozen at v8.0.0 (730d404) and the V8.1 evaluator (65ebaeb). The reference scripts sim_embedding.py and linear_probe.py specify preprocessing for clustering and few-shot classification. The unified runner run_v81_protocol.py preserves cache order across methods and records split digests, dimensions and scores for each evaluation.

For each criterion we run --suite all for the full study and --suite main for the independent rerun. Each invocation writes per-run records to runs.csv and configuration metadata to meta.json.

## 4.3  Evaluation protocol and information access

The paper [1] reports 20 draws per shot count and 20 clustering runs. V8.1 uses the full pool, sampling order and seeds 0–19 from the reference scripts, retaining the V8.0 algorithm and hyperparameters. V8.0 used a 20% calibration and 80% evaluation split, three seeds, ten K-means initializations and a full-width, uncalibrated reference (matched_full). V8.1 compares against CRL in the corresponding evaluation mode. We compute all gains within V8.1.

### Full-pool clustering

We cluster all images for each criterion. CLIP uses float32 image features, CRL normalizes each row of R to unit L2 norm, and SBO-CRL fits its compact representation on the full unlabeled pool. The number of distinct labels sets the cluster count. Individual labels are used only for scoring. In scikit-learn 1.5.2, n_init='auto' with the default k-means++ initializer gives one initialization per seed.

### Few-shot classification

For each split we seed NumPy’s MT19937 generator once and shuffle indices within each class in ascending class order. The first h images per class form the training set and all remaining images form the test set, with h ∈ {1, 5, 10}. Training sets are nested across shot counts for a given criterion and seed. All methods and both modes share each split. We fit logistic regression on training labels only (lbfgs, C = 1.0, at most 1,000 iterations), with no additional StandardScaler.

**Table 2. Training and test counts per few-shot split (train / test).**

|Dataset and criterion|1-shot|5-shot|10-shot|
|---|---|---|---|
|CLEVR4 · each criterion|10 / 10,521|50 / 10,481|100 / 10,431|
|Cards · Number|13 / 8,016|65 / 7,964|130 / 7,899|
|Cards · Suits|4 / 8,025|20 / 8,009|40 / 7,989|

Following the CRL implementation, the transductive setting uses the full pool, including unlabeled test images, to estimate the CRL mean and fit the SBO-CRL representation. In the additional inductive setting, we estimate all cross-sample statistics on the current training set and freeze them for testing. CLIP uses cached features directly. CRL subtracts the scalar mean of all fitting-pool responses and divides each row by its sample standard deviation (M − 1 degrees of freedom). Test labels serve only for stratified splitting and scoring.

### Adaptive rank and spectral calibration

SBO-CRL fixes the anchor to the unit vector with all entries 1/√M. We order directions orthogonal to the anchor by decreasing eigenvalue of the uncentered second moment in that subspace. We retain the shortest prefix capturing at least 97% of the double-centered residual response energy. Rank k includes the anchor. Clustering applies row-wise L2 normalization before and after calibration. For few-shot classification, we subtract the fitted anchor mean from the anchor coordinate and divide the row by the L2 norm of its non-anchor coordinates scaled by 1/√(M − 1). We fit task-specific centering and partial whitening (exponent 0.25, ridge ratio 0.1). Each inductive split refits k, the basis, normalization statistics and spectral operators.

For Cards Suits, clustering and transductive classification retain 17 directions. With four training images in inductive 1-shot classification, the model retained four directions in two splits and five in the other 18. Full-pool compression rates therefore do not describe the inductive setting.

## 4.4  Statistical analysis and replication

We use normalized mutual information (NMI) for clustering and also record optimally matched accuracy, adjusted Rand and Fowlkes–Mallows scores. Few-shot accuracy is measured on the test set. Summary tables give means and sample standard deviations over 20 seeds on a 0–100 scale. Random controls average five selection seeds within each evaluation seed. Dataset means weight criteria equally within each seed, including Count for CLEVR4. The upper panel of Table 2 in [1] averages multiple metrics across three criteria, so we compare NMI by criterion.

**Table 3. Full-pool clustering. Published NMI is from CLIP+CRL in Table 2 of [1].**

|Criterion|M → k|Published|CRL rerun|SBO-CRL|Δ|95% CI|
|---|---|---|---|---|---|---|
|Color|108 → 25|88.67|88.18|88.22|+0.04|[−1.1129, 1.1850]|
|Shape|318 → 43|78.69|78.58|83.29|+4.70|[3.463, 5.9376]|
|Texture|80 → 33|10.74|10.56|11.75|+1.19|[0.1917, 2.1835]|
|Count|60 → 21|25.57|25.75|25.18|−0.56|[−0.8453, -0.2836]|
|Number|27 → 14|24.79|24.76|36.37|+11.60|[11.3421, 11.8661]|
|Suits|46 → 17|39.71|38.65|37.85|−0.80|[−2.4206, 0.8178]|

Δ is the mean paired difference in percentage points (SBO-CRL minus local CRL), computed before rounding. Unadjusted 95% paired t intervals (19 df) describe seed variation on these fixed data.

Across six criteria, the largest absolute CRL clustering discrepancy from [1] is 1.06 NMI points (Suits). Across the 18 few-shot entries in Table 1 of [1], the largest absolute gap from transductive CRL is 0.43 points (Color, 1-shot).

Mean NMI rises from 50.77 to 52.11 on CLEVR4 and from 31.71 to 37.11 on Cards, driven primarily by Shape and Number. Mean full-pool compression, averaged over criteria as 1 − k/M, is 71.77% and 55.60%, respectively. Transductive 1-shot accuracy rises from 41.64 to 44.46 and from 27.39 to 32.87. On Cards, transductive 5- and 10-shot accuracy falls by 0.66 and 0.99 points. Inductive 1-shot accuracy rises from 41.63 to 42.69 on CLEVR4 and from 27.44 to 30.76 on Cards.

## 4.5  Independent rerun and traceability

The full suite produced 24,360 valid records across six criteria, 29 configurations, 20 seeds and seven evaluations (clustering and three shot counts in each mode). We included all 26 Cards Number 1-shot control runs with solver convergence warnings. A separate run of the three main methods yielded 2,520 records. We checked 18 cache digests and 360 splits. After matching by criterion, method, task, mode, shot and seed, all split and fit indices (by digest), ranks and scores agreed.

Only run_v8_controls.py differed in source digest, fully explained by line endings. The rerun shares inputs and splits and contributes no additional observations to the estimates. Earlier development used downstream feedback on these datasets. V8.1 involved no retuning. This check establishes computational reproducibility on fixed inputs. External generalization requires independent data.

## References

[1] Liu, H., Sun, C., Hu, P., Li, Y., & Peng, X. Conditional Representation Learning for Customized Tasks. NeurIPS, 2025.

[2] Radford, A., et al. Learning Transferable Visual Models From Natural Language Supervision. ICML, 2021.
