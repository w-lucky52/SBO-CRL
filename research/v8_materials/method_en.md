# SBO-CRL: Response-Driven Adaptive Semantic Basis Synthesis with Partial Whitening

## Motivation and problem formulation

Conditional Representation Learning (CRL) constructs criterion-specific representations by generating descriptive texts for a user-defined criterion, encoding images and texts with a vision-language model, and computing their dot products. Let $I\in\mathbb R^{n\times d}$ denote the image features and $T\in\mathbb R^{M\times d}$ the text semantic bases. The original conditional representation is $R=IT^\top\in\mathbb R^{n\times M}$, where $n$, $d$, and $M$ denote the number of images, the encoder feature dimension, and the number of original semantic bases, respectively.

Our early experiments show that text-similarity-based deduplication reduces the number of bases but does not consistently outperform dimension-matched random selection on CLEVR4. Text similarity alone does not fully capture the response structure of real images. We therefore learn compact linear combinations from unlabeled calibration responses and apply task-specific partial whitening, without changing the image or text encoder. The objective is to reduce the projection dimension while preserving or improving clustering and few-shot classification performance. This approach adapts classical linear dimensionality reduction and spectral calibration to CRL; it does not introduce a new theory of PCA or whitening.

## Response-driven semantic basis synthesis

Let $F=I_cT^\top$ be the response matrix of an unlabeled calibration set containing $n_c$ images. To preserve the original mean direction, define the unit vector $a=\mathbf 1_M/\sqrt M$ and an orthogonal complement $Q\in\mathbb R^{M\times(M-1)}$ such that $Q^\top Q=I_{M-1}$ and $Q^\top a=0$. We perform eigendecomposition of the uncentered second moment in the residual subspace:

$$\frac{(FQ)^\top(FQ)}{n_c}=U\Lambda U^\top.$$

The columns of $U$ are ordered by descending eigenvalues, yielding the orthogonal matrix $P=[a,QU]$. Explicitly preserving $a$ provides compatibility with the original few-shot normalization, although its independent empirical benefit must be assessed against a strictly matched PCA control.

To avoid rank selection being dominated by common means, define $H_j=I_j-\mathbf 1_j\mathbf 1_j^\top/j$ and the double-centered response $G=H_{n_c}FH_M$. Let $p_j$ denote column $j$ of $P$ and $e_j=\|Gp_j\|_2^2$ for $j=2,\ldots,M$. We retain the smallest prefix satisfying

$$k=\min\left\{r\in\{2,\ldots,M\}:\frac{\sum_{j=2}^{r}e_j}{\sum_{j=2}^{M}e_j}\ge\tau\right\},\quad\tau=0.97.$$

The ordering is determined by the uncentered second moment, whereas energy is measured on the double-centered responses. This is not the cumulative eigenvalue rule of ordinary centered PCA. The 97% threshold was fixed after exploratory work on CLEVR4; neither ground-truth labels nor Cards scores are used to adjust it. The resulting rank $k$ can vary across criteria according to their response spectra.

Using the first $k$ columns $P_k$ of $P$, we synthesize new text bases and project directly:

$$T'=P_k^\top T,\qquad Y=IT'^\top=RP_k.$$

The synthesized text vectors are not renormalized, preserving the linear identity above. Inference computes only the $k$ synthesized responses, rather than constructing the full $M$-dimensional response first. A synthesized direction is a linear combination of original text bases and need not correspond to an individual interpretable sentence.

## Task-specific normalization and partial whitening

The original clustering task uses row-wise L2 normalization, whereas few-shot classification subtracts a global scalar mean and divides by each row's sample standard deviation. Let $y=(y_1,\ldots,y_k)$ denote a synthesized response, $\bar y_{c,1}$ the mean of its first coordinate over the calibration set, and $\mathcal N(v)=v/\|v\|_2$. We use

$$z_c=\mathcal N(y),\qquad z_f=\frac{y-\bar y_{c,1}\,\mathbf e_1^\top}{\sqrt{\sum_{j=2}^{k}y_j^2/(M-1)}}.$$

Here $\mathbf e_1$ is the first coordinate unit vector. The denominator retains the original width term $M-1$. At full rank, this normalization is equivalent to calibration-mean normalization after reconstruction in the original coordinates; at reduced rank, the retained residual energy approximates the original sample standard deviation. The implementation rejects zero-norm or zero-variance inputs.

For each task separately, estimate the mean $\mu$ and covariance $C=(Z-\mu)^\top(Z-\mu)/n_c=V\operatorname{diag}(\lambda_i)V^\top$ from its normalized calibration response $Z$. Set $\epsilon=0.1\bar\lambda$, where $\bar\lambda$ is the mean eigenvalue, and apply fixed partial whitening:

$$A=V\operatorname{diag}((\lambda_i+\epsilon)^{-0.25})V^\top,\qquad \widetilde Z=(Z-\mu)A.$$

For clustering, another row-wise L2 normalization is applied after the spectral transform; for few-shot classification, no additional row-wise L2 normalization is applied. Partial whitening reduces the relative influence of high-variance directions, while the regularization term limits amplification near zero eigenvalues. Improved class separability is not guaranteed and must be assessed empirically.

## Algorithm workflow and complexity

Calibration takes $I_c,T$ as input, computes $F$, constructs $P_k$, synthesizes $T'$, and fits the normalization parameters and spectral operator for each task. Inference computes only $Y=IT'^\top$, applies the task-specific normalization and spectral transform, and uses the existing K-means or few-shot logistic regression classifier. Fitting requires no class labels. Clustering evaluation uses the known number of classes; few-shot classifier training uses 1, 5, or 10 labeled examples per class.

The original projection requires $O(ndM)$ operations, while the compact projection requires $O(ndk)$, reducing theoretical multiply-accumulate operations by $1-k/M$. Calibration additionally computes full responses, second moments, eigendecompositions, and basis synthesis, with dominant cost $O(n_cdM+n_cM^2+M^3+Mdk+n_cdk+n_ck^2+k^3)$. Inference also requires $O(nk^2)$ for a dense spectral transform and $O(nk)$ for normalization. The compact text basis and task-specific spectral matrices require $O(kd)$ and $O(k^2)$ storage, respectively. A reduction in projection operations therefore does not imply an equal reduction in end-to-end latency or total system memory.

### Algorithm 1: SBO-CRL (frozen V8.0)

```text
Input: unlabeled calibration Ic, text bases T, query features I
Parameters: tau=.97, alpha=.25, rho=.1
1  F <- Ic T^T; construct mean anchor a and complement Q
2  U <- eig_desc((F Q)^T (F Q) / nc); P <- [a, Q U]
3  G <- double-center F; e_j <- ||G p_j||^2, j=2..M
4  k <- shortest residual prefix reaching tau, plus one
5  T' <- P_k^T T; Yc <- Ic T'^T (no renormalization)
6  m <- mean of first coordinate of Yc
7  For each task in {cluster, fewshot}, normalize Yc
8      Fit calibration mean mu_t and partial whitening A_t
9  Y <- I T'^T; z <- task_normalize(Y, m, M)
10 h <- (z-mu_t) A_t; row L2 again if clustering
Output: compact representation h for existing evaluator
```

## Experimental evidence and contribution boundaries (for the results section)

The final V8.0 protocol uses a 20% unlabeled calibration set and an 80% evaluation pool (split seed 20261210), three evaluation seeds, and K-means with n_init=10. Criteria are weighted equally within each dataset, and few-shot scores are averaged equally over 1/5/10-shot settings. The main results compare anchor with matched_full (the complete unwhitened representation with matched normalization), not the historical five-seed experiments or supplementary original-formula controls. This is not the official full-dataset evaluation protocol.

| Dataset | Mean compression | NMI (%) | Few-shot accuracy (%) |
|---|---:|---:|---:|
| CLEVR4 | 71.77% | 51.033 → 53.868 | 56.078 → 57.100 |
| Cards | 55.60% | 29.263 → 36.783 | 46.485 → 47.827 |

The main NMI / few-shot gains are +2.835 / +1.022 pp on CLEVR4 and +7.520 / +1.342 pp on Cards. The Cards 1/5/10-shot changes are +6.345 / −1.062 / −1.258 pp. The group leader independently reproduced and accepted the core algorithm. Historical ablations and random controls are reported separately.

Ablations (V7.9; six equally weighted criteria) show that adding partial whitening to the complete basis improves NMI and few-shot accuracy by 4.950 and 1.482 percentage points relative to the matched unwhitened baseline. Synthesis alone decreases them by 0.016 and 0.367 points, respectively. Thus, spectral calibration accounts for most of the performance gains, while synthesis primarily provides compression. Across three overlapping splits in V7.10, adaptive allocation improves NMI and few-shot accuracy by 0.324 and 0.750 points over fixed allocation at equal total rank. Mean anchoring improves them by only 0.337 and 0.023 points over strictly matched uncentered PCA. Neither comparison meets the predefined joint 0.5-point criterion. We therefore claim neither superiority of anchoring over classical PCA nor statistical significance. Under the final unified protocol, Count shows small losses on both metrics, and classification gains are concentrated in 1-shot. Final CPU measurements show full-batch clustering representation speedups in five criteria, with Number slightly slower. All six criteria show full-batch few-shot representation speedups, while single-sample processing is slower in every criterion. Timings exclude encoder inference, file loading, calibration fitting, and downstream training.

### Sources for integration and verification

- Original CRL project README: Conditional Representation Learning for Customized Tasks, NeurIPS 2025, arXiv:2510.04564 (https://arxiv.org/abs/2510.04564).
- Group repository SBO-CRL, improvement branch, b79f02c: `response_selection/synthesis.py`, `spectral.py`, `tools/run_v8_synthesis.py`, `research/V8_FINAL_REPORT.md`, and `experiment_results/improvement/v8_0/`.
- Member 4's experiments branch, df3191f: early text-basis selection results. Its evaluation protocol differs from the unified protocol above; absolute scores must not be directly compared.
