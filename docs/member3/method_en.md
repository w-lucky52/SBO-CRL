# SBO-CRL: Response-Driven Adaptive Semantic Basis Synthesis with Partial Whitening

## Motivation and problem formulation

Conditional Representation Learning (CRL) constructs criterion-specific representations by generating descriptive texts for a user-defined criterion, encoding images and texts with a vision-language model, and computing their dot products. Let $I\in\mathbb R^{n\times d}$ denote the image features and $T\in\mathbb R^{M\times d}$ the text semantic bases. The original conditional representation is $R=IT^\top\in\mathbb R^{n\times M}$, where $n$, $d$, and $M$ denote the number of images, the encoder feature dimension, and the number of original semantic bases, respectively.

Our early experiments show that text-similarity-based deduplication reduces the number of bases but does not consistently outperform dimension-matched random selection on CLEVR4. Text similarity alone does not fully capture the response structure of real images. We therefore learn compact linear combinations from unlabeled calibration responses and apply task-specific partial whitening, without changing the image or text encoder. The objective is to reduce the projection dimension while preserving or improving clustering and few-shot classification performance. This approach adapts classical linear dimensionality reduction and spectral calibration to CRL; it does not introduce a new theory of PCA or whitening.

## Response-driven semantic basis synthesis

Let $F=I_cT^\top$ be the response matrix of an unlabeled fitting pool containing $n_c$ images (hereafter called the calibration pool). To preserve the original mean direction, define the unit vector $a=\mathbf 1_M/\sqrt M$ and an orthogonal complement $Q\in\mathbb R^{M\times(M-1)}$ such that $Q^\top Q=I_{M-1}$ and $Q^\top a=0$. We perform eigendecomposition of the uncentered second moment in the residual subspace:

$$\frac{(FQ)^\top(FQ)}{n_c}=U\Lambda U^\top.$$

The columns of $U$ are ordered by descending eigenvalues, yielding the orthogonal matrix $P=[a,QU]$. Explicitly preserving $a$ provides compatibility with the original few-shot normalization, although its independent empirical benefit must be assessed against a strictly matched PCA control.

To avoid rank selection being dominated by common means, define $H_j=I_j-\mathbf 1_j\mathbf 1_j^\top/j$ and the double-centered response $G=H_{n_c}FH_M$. Let $p_j$ denote column $j$ of $P$ and $e_j=\|Gp_j\|_2^2$ for $j=2,\ldots,M$. We retain the smallest prefix satisfying

$$k=\min\left\{r\in\{2,\ldots,M\}:\frac{\sum_{j=2}^{r}e_j}{\sum_{j=2}^{M}e_j}\ge\tau\right\},\quad\tau=0.97.$$

The ordering is determined by the uncentered second moment, whereas energy is measured on the double-centered responses. This is not the cumulative eigenvalue rule of ordinary centered PCA. The 97% threshold was frozen after historical exploratory work. It is not adjusted using new V8.1 test results. The resulting rank $k$ is determined by the response spectrum of the current fitting pool and may vary by criterion and, for inductive evaluation, by seed and shot.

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

### Algorithm 1: SBO-CRL (frozen V8.0 algorithm, applicable to V8.1 evaluation)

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

## Unified evaluation protocol (V8.1)

V8.1 retains the algorithm above, the residual-energy threshold of 0.97, the partial-whitening exponent of 0.25, and the ridge ratio of 0.1. Only the fitting scope and downstream evaluation protocol are revised. Calibration refers to unlabeled feature fitting; $I_c$ no longer necessarily denotes a separate 20% calibration subset. The applicable task and evaluation mode determine the fitting pool.

![Frozen V8.0 algorithm workflow](figures/fig1_workflow.png)

**Caption:** Workflow comparison between original CRL and the frozen SBO-CRL algorithm. SBO-CRL learns compact text bases, then applies task-specific normalization and spectral calibration. V8.1 retains this algorithm and specifies the fitting pool through the revised evaluation protocol.

For clustering, all methods are evaluated on the complete dataset. CLIP uses the original image features; CRL computes full-width conditional responses and applies row-wise L2 normalization; SBO-CRL and fitted controls estimate their bases, normalization statistics and spectral operators from the full unlabeled feature pool. K-means uses the known number of classes, random seeds 0–19, and `n_init='auto'`. We report NMI, ARI, FM and clustering accuracy. Labels are used only to determine the number of clusters and calculate evaluation metrics, not as input to representation fitting.

For few-shot classification, for each seed we sample 1, 5 or 10 labeled training examples per class following the ordering and shuffling of the original script. All remaining samples are test examples, and all methods share these splits. Logistic regression uses max_iter=1000, with 20 repetitions per shot setting. We distinguish two modes according to the unlabeled feature scope available for representation adaptation. Transductive evaluation allows the entire feature pool, including unlabeled test features, for CRL's global scalar mean and SBO-CRL's synthesized basis and spectral parameters. Inductive evaluation restricts all cross-sample fitting to the training examples for the current seed and shot, including the CRL mean, SBO-CRL rank, text basis, normalization statistics and spectral parameters. CLIP uses raw image features with no cross-sample representation fitting. In both modes, labels define the per-class split, and only training labels are used to train the classifier. Apart from stratified sampling, test labels are used exclusively for final evaluation, not for representation fitting or classifier training.

![V8.1 fitting and evaluation scopes](figures/fig2_v81_protocol.png)

**Caption:** Information scopes for V8.1. The transductive and inductive few-shot modes share exactly the same training/test indices; they differ in which unlabeled image features may be used to fit the representation. Algorithm hyperparameters remain fixed.

Under the unified protocol, we compare CLIP, original CRL and SBO-CRL, and perform ablations of the full-width representation, synthesis and spectral calibration within the same fitting scope. Same-rank uncentered response-space PCA, random text selection and random orthogonal projections serve as controls. We report means, standard deviations and paired differences across the 20 evaluation seeds; for random controls, the five selection seeds remain distinct from evaluation seeds. We also record the actual synthesized rank, anomalies, the number of valid evaluations and negative results. The settings follow the group's revision protocol and the original evaluation scripts; Member 2 will independently verify the full publication protocol.

## Contributions and evidence boundaries (integration note)

The method adapts classical linear dimensionality reduction and spectral calibration to criterion-conditioned response spaces, with the aim of reducing projection width while preserving or improving downstream performance. Performance changes, the contribution of individual modules and actual ranks remain empirical questions to be assessed under V8.1. We neither tune parameters using the new test results nor assume positive improvements. Historical algorithm development used downstream feedback from the same datasets; this supplementary evaluation is not an independent external generalization test.

The V8.0 results, dimensionality figure and performance figure are retained in the [historical materials](historical_v8_0/README.md), and apply only to their original protocol. Genuine V8.1 benchmark reruns remain pending; no new performance values are asserted here. Member 4 is responsible for the new statistics and result figures.

## References and implementation

- Original CRL: *Conditional Representation Learning for Customized Tasks*, NeurIPS 2025, [arXiv:2510.04564](https://arxiv.org/abs/2510.04564).
- Frozen implementation: `Clustering & Few-shot/response_selection/synthesis.py` and `spectral.py` at tag v8.0.0.
- V8.1 evaluator and reproduction instructions: `Clustering & Few-shot/tools/run_v81_protocol.py` and `research/V8_1_PROTOCOL.md` on branch `feature/v8.1-eval-protocol`. The frozen core algorithm remains unchanged.
