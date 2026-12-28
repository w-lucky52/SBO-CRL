# SBO-CRL: Response-Driven Adaptive Semantic Basis Synthesis with Partial Whitening

## Motivation and problem formulation

Conditional Representation Learning (CRL) constructs criterion-specific representations by generating descriptive texts for a user-defined criterion, encoding images and texts with a vision-language model, and computing their dot products. Let $I\in\mathbb R^{n\times d}$ denote the image features and $T\in\mathbb R^{M\times d}$ the text semantic bases. The original conditional representation is $R=IT^\top\in\mathbb R^{n\times M}$, where $n$, $d$, and $M$ denote the number of images, the encoder feature dimension, and the number of original semantic bases, respectively.

Our early experiments show that text-similarity-based deduplication reduces the number of bases but does not consistently outperform dimension-matched random selection on CLEVR4. Text similarity alone does not fully capture the response structure of real images. We therefore learn compact linear combinations from unlabeled calibration responses and apply task-specific partial whitening, without changing the image or text encoder. The objective is to reduce the projection dimension while preserving or improving clustering and few-shot classification performance. This approach adapts classical linear dimensionality reduction and spectral calibration to CRL; it does not introduce a new theory of PCA or whitening.

## Response-driven semantic basis synthesis

Let $F=I_cT^\top$ be the response matrix of an unlabeled fitting pool containing $n_c$ images (hereafter called the calibration pool). To preserve the original mean direction, define the unit vector $a=\mathbf 1_M/\sqrt M$ and an orthogonal complement $Q\in\mathbb R^{M\times(M-1)}$ such that $Q^\top Q=I_{M-1}$ and $Q^\top a=0$. We perform eigendecomposition of the uncentered second moment in the residual subspace:

$$\frac{(FQ)^\top(FQ)}{n_c}=U\Lambda U^\top.$$

The columns of $U$ are ordered by descending eigenvalues, yielding the orthogonal matrix $P=[a,QU]$. Explicitly preserving $a$ provides compatibility with the original few-shot normalization; the same-rank PCA control evaluates the overall scheme, without isolating the anchor effect.

To avoid rank selection being dominated by common means, define $H_j=I_j-\mathbf 1_j\mathbf 1_j^\top/j$ and the double-centered response $G=H_{n_c}FH_M$. Let $p_j$ denote column $j$ of $P$ and $e_j=\|Gp_j\|_2^2$ for $j=2,\ldots,M$. We retain the smallest prefix satisfying

$$k=\min\left\{r\in\{2,\ldots,M\}:\frac{\sum_{j=2}^{r}e_j}{\sum_{j=2}^{M}e_j}\ge\tau\right\},\quad\tau=0.97.$$

The ordering comes from the uncentered second moment, whereas energy is measured on the double-centered image-conditioned responses in the fitting pool, not on text embeddings alone or by the cumulative eigenvalues of ordinary centered PCA. The 97% threshold is frozen without tuning on V8.1 test feedback. Rank $k$ includes the mean anchor and is determined from the current unlabeled fitting responses; clustering and transductive few-shot share the rank for the same full pool, whereas inductive rank is recomputed on the training set for each seed/shot. Fitting rejects non-positive or nonfinite total residual energy.

Using the first $k$ columns $P_k$ of $P$, we synthesize new text bases and project directly:

$$T'=P_k^\top T,\qquad Y=IT'^\top=RP_k.$$

The synthesized text vectors are not renormalized, preserving the linear identity above. Inference computes only the $k$ synthesized responses, rather than constructing the full $M$-dimensional response first. A synthesized direction is a linear combination of original text bases and need not correspond to an individual interpretable sentence.

## Task-specific normalization and partial whitening

Original CRL clustering applies row-wise L2 normalization to a full-width response row $r$. Few-shot classification uses $z=(r-m_c\mathbf 1_M^\top)/s(r)$, where $m_c=\sum_{i=1}^{n_c}\sum_{j=1}^{M}F_{ij}/(n_cM)$ is the global scalar mean of the fitting pool, and $s(r)$ is the row's sample standard deviation (denominator $M-1$), which requires no cross-sample estimation. Transductive evaluation uses the full-pool mean; inductive evaluation uses the current training-set mean. Let $y=(y_1,\ldots,y_k)$ denote a synthesized response, $\bar y_{c,1}$ its first-coordinate mean over the fitting pool, and $\mathcal N(v)=v/\|v\|_2$. SBO-CRL uses

$$z_c=\mathcal N(y),\qquad z_f=\frac{y-\bar y_{c,1}\,\mathbf e_1^\top}{\sqrt{\sum_{j=2}^{k}y_j^2/(M-1)}}.$$

Here $\mathbf e_1$ is the first coordinate unit vector, and $\bar y_{c,1}=\sqrt M\,m_c$ in exact arithmetic. The denominator retains the original width term $M-1$. At full rank, few-shot normalization is equivalent to original CRL after orthogonal reconstruction; at reduced rank, retained residual energy approximates the original row-wise sample standard deviation. The implementation rejects zero-norm or zero-variance inputs.

For each task separately, estimate the feature mean $\mu$ and covariance $C=(Z-\mu)^\top(Z-\mu)/n_c=V\operatorname{diag}(\lambda_i)V^\top$ from the normalized fitting response $Z$ (broadcast the mean across rows; the implementation clips negative eigenvalues to zero). Set $\epsilon=0.1\bar\lambda$, where $\bar\lambda$ is the mean nonnegative eigenvalue, and apply fixed partial whitening; fitting rejects a non-positive or nonfinite ridge:

$$A=V\operatorname{diag}((\lambda_i+\epsilon)^{-0.25})V^\top,\qquad \widetilde Z=(Z-\mu)A.$$

For clustering, another row-wise L2 normalization is applied after the spectral transform; for few-shot classification, no additional row-wise L2 normalization is applied. Partial whitening reduces the relative influence of high-variance directions, while the regularization term limits amplification near zero eigenvalues. Improved class separability is not guaranteed and must be assessed empirically.

## Algorithm workflow and complexity

Calibration takes $I_c,T$ as input, computes $F$, constructs $P_k$, synthesizes $T'$, and fits the normalization parameters and spectral operator for each task. Inference computes only $Y=IT'^\top$, applies the task-specific normalization and spectral transform, and uses the existing K-means or few-shot logistic regression classifier. Fitting requires no class labels. Clustering evaluation uses the known number of classes; few-shot classifier training uses 1, 5, or 10 labeled examples per class.

The original projection requires $O(ndM)$ operations, while the compact projection requires $O(ndk)$, reducing theoretical multiply-accumulate operations by $1-k/M$. Calibration additionally computes full responses, second moments, eigendecompositions, and basis synthesis, with dominant cost $O(n_cdM+n_cM^2+M^3+Mdk+n_cdk+n_ck^2+k^3)$. Inference also requires $O(nk^2)$ for a dense spectral transform and $O(nk)$ for normalization. The compact text basis and task-specific spectral matrices require $O(kd)$ and $O(k^2)$ storage, respectively. A reduction in projection operations therefore does not imply an equal reduction in end-to-end latency or total system memory.

### Algorithm 1: SBO-CRL (frozen V8.0 algorithm, applicable to V8.1 evaluation)

```text
Input: unlabeled fitting features Ic, text bases T, query features I, task t
Parameters: tau=.97, alpha=.25, rho=.1
1  F <- Ic T^T; construct mean anchor a and complement Q
2  U <- eig_desc((F Q)^T (F Q) / nc); P <- [a, Q U]
3  G <- double-center F; e_j <- ||G p_j||^2, j=2..M
4  k <- shortest residual-energy prefix reaching tau, plus one
5  T' <- P_k^T T; Yc <- Ic T'^T (no renormalization)
6  m <- mean of first coordinate of Yc
7  For each task in {cluster, fewshot}, normalize Yc
8      Fit mu_t and A_t (alpha, rho)
9  Y <- I T'^T; z <- task_normalize(Y, t, m, M)
10 h <- (z-mu_t) A_t; row L2 again if clustering
Output: compact representation h for task t
```

## Unified evaluation protocol (V8.1)

V8.1 retains the algorithm above, the residual-energy threshold of 0.97, the partial-whitening exponent of 0.25, and the ridge ratio of 0.1. Only the fitting scope and downstream evaluation protocol are revised. Calibration refers to unlabeled feature fitting; $I_c$ no longer necessarily denotes a separate 20% calibration subset. The applicable task and evaluation mode determine the fitting pool.

![Frozen V8.0 algorithm workflow](figures/fig1_workflow.png)

**Caption:** Original CRL and frozen SBO-CRL workflows. SBO-CRL constructs a fixed mean anchor from the number M of text vectors and uses unlabeled fitting responses to determine the residual directions and adaptive rank. It then synthesizes a compact text basis and fits task-specific spectral operators. Inference applies direct low-dimensional projection, normalization and spectral calibration, followed by row-wise L2 normalization for clustering. The V8.1 protocol defines the fitting pool.

For clustering, all methods are evaluated on the complete dataset. CLIP uses the original image features; CRL computes full-width conditional responses and applies row-wise L2 normalization; SBO-CRL and fitted controls estimate their bases, normalization statistics and spectral operators from the full unlabeled feature pool. K-means uses the known number of classes, random seeds 0–19, and `n_init='auto'`. We report NMI, ARI, FM and clustering accuracy. Labels are used only to determine the number of clusters and calculate evaluation metrics, not as input to representation fitting.

For few-shot classification, for each seed we sample 1, 5 or 10 labeled training examples per class following the ordering and shuffling of the original script. All remaining samples are test examples, and all methods share these splits. Logistic regression uses max_iter=1000, with 20 repetitions per shot setting. We distinguish two modes according to the unlabeled feature scope available for representation adaptation. Transductive evaluation allows the entire feature pool, including unlabeled test features, for CRL's global scalar mean and SBO-CRL's synthesized basis and spectral parameters. Inductive evaluation restricts all cross-sample fitting to the training examples for the current seed and shot, including the CRL mean, SBO-CRL rank, text basis, normalization statistics and spectral parameters. CLIP uses raw image features with no cross-sample representation fitting. In both modes, labels define the per-class split, and only training labels are used to train the classifier. Apart from stratified sampling, test labels are used exclusively for final evaluation, not for representation fitting or classifier training.

![V8.1 fitting and evaluation scopes](figures/fig2_v81_protocol.png)

**Caption:** V8.1 information scopes. Green denotes cross-sample fitting: none for CLIP or CRL clustering; scalar mean for CRL few-shot; rank, basis, normalization statistics and spectral operators for SBO-CRL. Few-shot modes share train/test indices and differ only in unlabeled fitting scope. Labels define class-wise splits and train classifiers (training labels only), plus evaluation; clustering labels specify cluster count and metrics. This is a protocol diagram.

We compare CLIP, original CRL and SBO-CRL. At matched full and synthesized widths, ablations compare no calibration, centering (exponent 0), and centering plus partial whitening (exponent 0.25, ridge ratio 0.1). Matched full width and original CRL are distinct references. Same-rank controls use the current fitting pool’s synthesis rank: uncentered response-space PCA with partial whitening, random text selection and random orthogonal projection. Report means, sample SDs and paired differences across 20 evaluation seeds, averaging five selection seeds within each evaluation seed for random controls (not 100 independent seeds). Report rank distributions, valid counts, anomalies and negative results.

## Contributions and limitations

The contribution is a compact semantic basis selected without labels or supervised rank search, combined with task-specific centering and partial whitening in conditional response space. Compression, performance and module contributions appear in the V8.1 experiments. We claim neither superiority over same-rank PCA nor universal gains; reduced projection cost is not measured speedup. Parameters were not retuned on V8.1 results; historical algorithm selection used feedback from the same datasets, so this is not an independent external generalization test.

V8.0 used 20% calibration, 80% evaluation and three evaluation seeds; V8.1 uses the unified full-pool protocol and 20 evaluation seeds. Results under these protocols cannot be directly subtracted; performance and timing measurements from the older protocol are not V8.1 conclusions.

## References and implementation

- Original CRL: *Conditional Representation Learning for Customized Tasks*, NeurIPS 2025, [arXiv:2510.04564](https://arxiv.org/abs/2510.04564).
- Frozen implementation: `Clustering & Few-shot/response_selection/synthesis.py` and `spectral.py` at tag v8.0.0.
- V8.1 evaluator and reproduction instructions: `Clustering & Few-shot/tools/run_v81_protocol.py` and `research/V8_1_PROTOCOL.md` on branch `feature/v8.1-eval-protocol`. The frozen core algorithm remains unchanged.
