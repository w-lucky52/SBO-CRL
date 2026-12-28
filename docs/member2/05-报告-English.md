# Conditional Representation Learning (CRL): Report

> Scope: Introduction, Related Work, and the Original Method
> Paper: Liu H., Sun C., Hu P., Li Y., Peng X. *Conditional Representation Learning for Customized Tasks*. NeurIPS 2025. arXiv:2510.04564.
> Citations follow the author-year format; full entries are listed at the end.

---

## 1 Introduction

### 1.1 Background

Representation learning aims to convert raw images into features that are useful for downstream tasks such as classification and retrieval. The field has moved from autoencoders (Hinton & Salakhutdinov, 2006; Kingma & Welling, 2014) and self-supervised contrastive learning (Chen et al., 2020; He et al., 2020) to vision-language pre-training (Radford et al., 2021). CLIP-style models align images and texts in a shared semantic space and have become a general backbone for many tasks.

Such models are usually described as learning a *universal* representation: a task-agnostic feature that transfers to many downstream scenarios. The paper argues that this "universality" is conditional in an important sense.

### 1.2 The implicit criterion of universal representations

Every representation learning method implicitly optimizes for a *criterion*, i.e., the kind of semantics it is encouraged to distinguish. Vaze et al. (2023) show that existing representations are strongly biased toward one dominant aspect, typically shape or category, because these cues are the most discriminative in many datasets. As a result, other informative attributes—color, texture, count, scene—are compressed or discarded.

This bias is harmless for standard category classification, which shares the same criterion. It becomes a problem when the downstream task cares about a different criterion. The paper's motivating example is animal habitat analysis: researchers want to organize images by scene (grassland, forest, water) and count, whereas a universal embedding mainly encodes "this is an elephant." Category semantics are of little help for habitat analysis, and the useful scene/count cues are largely absent from the representation.

### 1.3 Limitations of existing solutions

The most direct remedy is supervised fine-tuning on data labeled according to the target criterion (Geng et al., 2024; Liu et al., 2024). It works, but it requires substantial annotation, must be repeated for every new criterion, and may overfit to that criterion.

Another option is to query a visual question answering (VQA) model for every image (Singh et al., 2019; Yu et al., 2019; Li et al., 2020). This is annotation-free but expensive at inference time, and the generated texts still need a second representation-learning step before they can be used for clustering or retrieval.

There is also work on conditioned representations, such as FiLM (Perez et al., 2018), Taskonomy (Zamir et al., 2018), and Task2Vec (Achille et al., 2019). These methods condition on a task or a goal state, but they do not study how a representation should depend on a semantic criterion specified in natural language.

The open problem is therefore: *can a representation for a user-specified criterion be constructed from a frozen image encoder without target-task labels or additional encoder training?*

### 1.4 Idea and contributions

Conditional Representation Learning (CRL) answers this question with a simple observation:

> Choosing semantic directions changes which information a representation emphasizes. Directions form a strict mathematical basis of the target subspace when they are linearly independent and span it. CRL's text directions may be linearly dependent and redundant, so $\mathbf{R}$ consists of inner-product responses rather than necessarily unique basis coordinates.

Given a criterion $C$ (e.g., "color"), CRL asks an LLM to generate descriptive words (red, green, blue, ...), encodes them with a VLM into a textual basis $\mathbf{T}$, encodes images into $\mathbf{I}$, and obtains the conditional representation by one matrix multiplication:

$$
\mathbf{R}=\mathbf{I}\mathbf{T}^{\top}.
$$

Each dimension of $\mathbf{R}$ corresponds to one descriptive word, which makes the representation both criterion-aligned and interpretable.

The contributions are threefold:

1. **A new problem formulation**: the paper distinguishes universal representation from conditional representation and argues that the former covers only a single dominant semantics.
2. **A simple method**: conditional representation construction is formulated as a linear mapping along text-semantic directions, implemented with an LLM and a VLM. With frozen encoders, representation construction requires neither additional encoder training nor target-task labels. Downstream few-shot classification still fits a supervised classifier, clustering still fits k-means, and retrieval may employ fine-tuning as specified in the paper. The responses remain interpretable.
3. **Empirical validation**: four downstream tasks (few-shot classification, clustering, conditional similarity retrieval, fashion retrieval), multiple datasets, and multiple VLM backbones.

### 1.5 Organization

Section 2 reviews representation learning, conditional similarity, and customized clustering. Section 3 presents the problem definition, core formulas, algorithm, and task adaptation of CRL.

---

## 2 Related Work

### 2.1 Representation learning

Early work focused on reconstruction. Autoencoders learn compact codes (Hinton & Salakhutdinov, 2006); denoising autoencoders (Vincent et al., 2008) and variational autoencoders (Kingma & Welling, 2014) improve robustness and introduce probabilistic structure.

The mainstream then shifted to self-supervision. SimCLR (Chen et al., 2020) uses instance discrimination, MoCo (He et al., 2020) maintains a momentum queue of negatives, BYOL (Grill et al., 2020) and Barlow Twins (Zbontar et al., 2021) remove the need for negatives, and MAE (He et al., 2022) scales masked reconstruction to ViTs. These methods learn highly discriminative features, but their objective still produces a single "universal" space without explicit control over which semantics is emphasized.

With LLMs and VLMs, a line of work uses language to make representations interpretable. GPT (Brown et al., 2020) demonstrated large-scale few-shot language modeling, and CLIP (Radford et al., 2021) established a shared image-text space. On top of CLIP, CoOp (Zhou et al., 2022) and CLIP-Adapter (Gao et al., 2024) perform lightweight prompt/adapter tuning; CuPL (Pratt et al., 2023), VCD (Menon & Vondrick, 2023), LaBo (Yang et al., 2023), and LM4CV (Yan et al., 2023) use LLM-generated descriptions or concept bottlenecks; Text-Span (Gandelsman et al., 2024) decomposes CLIP's image representation along text directions for interpretability.

These works show that language can describe visual semantics, but most of them remain *category-centric*: descriptions are attributes of classes and serve classification. CRL differs by treating descriptions as a *basis* and transforming the image representation itself, so the resulting features also serve clustering and retrieval without class labels.

### 2.2 Conditional similarity and customized retrieval

Conditional similarity was formalized by CSN (Veit et al., 2017): the similarity of two images depends on the condition (e.g., color or material of a garment), so a separate subspace should be learned per condition. ASEN (Ma et al., 2020), ASEN++ (Dong et al., 2021), and RPF (Dong et al., 2023) improved attribute-specific embeddings for fashion retrieval on DeepFashion.

For retrieval benchmarks, GeneCIS (Vaze et al., 2023) defines the task of retrieving an image that satisfies a condition object given a query image, with Focus and Change settings. Pic2Word (Saito et al., 2023), SEARLE (Baldrati et al., 2023), LinCIR (Gu et al., 2024), and CIG (Wang et al., 2025) propose zero-shot composed image retrieval methods.

All of these methods are *task-specific*: CSN-style models need condition labels to train subspaces, and composed retrieval methods require dedicated training data or projection modules. CRL's representation construction trains nothing; the criterion is given in natural language, so the same representation transfers across tasks. The paper also reports a fine-tuned variant for fashion retrieval.

### 2.3 Customized clustering

Customized clustering emerged more recently. IC|TC (Kwon et al., 2024) feeds a text criterion together with images to VLMs/LLMs and directly obtains clusters. It is effective but requires a query per image and is therefore costly. Multi-Map (Yao et al., 2024) injects customized semantics from VLMs and LLMs into the clustering process at a lower cost, but still requires training.

Classical clustering methods such as CC (Li et al., 2021) and SCAN (Van Gansbeke et al., 2020) are strong on standard benchmarks, but they optimize the dominant category semantics and cannot cluster by an arbitrary criterion. CRL fills this gap: no training for representation construction, no per-image query, and one matrix multiplication to obtain conditional features.

### 2.4 Conditioned representation learning

FiLM (Perez et al., 2018) applies feature-wise affine conditioning and is a classic conditional layer. Taskonomy (Zamir et al., 2018) studies transferability among tasks, and Task2Vec (Achille et al., 2019) embeds a task into a vector for meta-learning.

These works share the idea of making a representation depend on a condition, but the condition differs: FiLM conditions on a task input, Taskonomy/Task2Vec on a task identity, while CRL conditions on a *natural-language semantic criterion*. The latter is more flexible and closer to real usage.

### 2.5 Summary

| Direction | Representatives | Training/annotation | Task-specific | Condition source |
| --- | --- | --- | --- | --- |
| Universal representation | SimCLR, MoCo, CLIP | Pre-training | No | None (implicit category/shape) |
| Prompt/adapter | CoOp, CLIP-Adapter | Light training | Mostly classification | Class text |
| Conditional similarity | CSN, ASEN, RPF | Condition labels | Retrieval | Predefined attributes |
| Customized clustering | IC\|TC, Multi-Map | IC\|TC training-free but per-image queries; Multi-Map trained | Clustering | Text criterion |
| Conditioned representation | FiLM, Taskonomy, Task2Vec | Task data | Task-level | Task/goal |
| **Original CRL (Liu et al., 2025)** | Liu et al. | **Frozen-encoder construction: no additional training or target-task labels; downstream fitting/fine-tuning as required** | **Classification, clustering, retrieval** | **Natural-language criterion** |

At the feature level, universal representation learning encodes generic semantics in a fixed space, whereas CRL rebuilds the space for each criterion. Text participates only in training or prompting for the former, while CRL uses an LLM-generated text basis to define dimensions directly. Universal dimensions are hard to interpret, while each CRL dimension corresponds to one descriptive word.

### 2.6 Semantic purification and spectral methods

Wang et al. (2026) address sensitivity to text-basis quality and interference between criterion subspaces. The paper is titled *Semantic Purification for Conditional Representation Learning* in arXiv v2 and uses the name SP-CRL; its v1 is titled *Refine and Purify: Orthogonal Basis Optimization with Null-Space Denoising for Conditional Representation Learning* and uses the name OD-CRL. The two versions share the same core, but one module was renamed: basis refinement is called **CSBR** (Criterion-Specific Basis Refinement) in v2 and **AOBO** in v1; it decomposes the original text basis and applies curvature-based adaptive truncation to build a purer conditional subspace. **NSDP** (Null-Space Denoising Projection) keeps its name in both versions and projects image embeddings onto the null space of non-target subspaces to suppress irrelevant semantic interference. Compared with original CRL, this line of work explicitly refines the basis and handles cross-subspace interference. Compared with SBO-CRL, it follows a basis-refinement plus null-space denoising route, whereas SBO-CRL uses mean-anchored basis synthesis, adaptive dimension selection, task-related normalization, and regularized spectral calibration.

PCA, SVD, and whitening are foundational tools used throughout this report: PCA performs orthogonal dimensionality reduction with principal components (Jolliffe, 2002), SVD gives the optimal low-rank approximation of a matrix (Golub & Van Loan, 2013), and whitening transforms a covariance matrix into the identity (Kessy et al., 2018). These tools are not original to this group; our contribution is to combine them with CRL's text-basis structure and task-specific normalization, and to validate the combination systematically.

| Method | Semantic basis | Dimension selection | Redundancy handling | Spectral adjustment |
| --- | --- | --- | --- | --- |
| Original CRL | LLM words encoded directly | n determined by the criterion vocabulary | Redundancy allowed, not handled | None |
| SP-CRL (v1: OD-CRL) | Text-basis decomposition + curvature-adaptive truncation (CSBR; AOBO in v1) | Curvature-adaptive truncation | Basis refinement + null-space denoising (NSDP) | Subspace purification |
| SBO-CRL (ours) | Mean-anchored semantic basis synthesis | Adaptive selection | Task-related normalization | Regularized spectral calibration (whitening exponent 0.25 + ridge) |

This table is conceptual only. SBO-CRL and SP-CRL/OD-CRL have not been compared under a unified protocol, so no claim about which is better can be made.

---

## 3 Original Method: Conditional Representation Learning

### 3.1 Problem definition and notation

Given a set of images $\mathbf{X}=\{x_1,\dots,x_N\}$ and a user-specified criterion $C$ in natural language (e.g., "color", "shape", "texture", "count"), the goal is to construct, without target-task labels or additional encoder training during representation construction, a mapping

$$
f_C:\ x_i \mapsto \mathbf{r}_i \in \mathbb{R}^{n}
$$

such that images semantically close under $C$ obtain close conditional representations.

| Symbol | Meaning | Dimension |
| --- | --- | --- |
| $C$ | user-specified criterion | — |
| $P_1$ | LLM prompt template | — |
| $P_2$ | VLM text prompt template | — |
| $\mathbf{W}$ | descriptive texts generated by the LLM | $n$ texts |
| $\mathbf{T}$ | textual basis, one description per row | $n\times d$ |
| $\mathbf{I}$ | image representations, one image per row | $N\times d$ |
| $\mathbf{R}$ | conditional representations | $N\times n$ |
| $d$ | VLM embedding dimension | — |
| $n$ | number of descriptions, i.e., condition dimension | — |

### 3.2 Key insight: semantic directions guide representational emphasis

A basis fixes the coordinate system of a space. In 3D, $(1,0,0)$, $(0,1,0)$, $(0,0,1)$ define the $x$, $y$, $z$ axes; in color theory, red, green, and blue represent colors within the chosen RGB gamut. **Choosing different semantic directions changes the information emphasized by a representation; an invertible change of basis within the same space does not itself create new semantic information.**

Extending this to high-dimensional semantic spaces: if a set of descriptive words covers the main semantics of a criterion, it can approximate a basis for that criterion's feature space. For example:

- "color" → red, green, blue, yellow, ...
- "shape" → round, square, triangular, ...
- "texture" → smooth, rough, striped, ...

CRL therefore reads the image representation along these text-semantic directions and uses the resulting responses as criterion-specific features. "Textual basis" is the paper's intuitive term; because text vectors may be correlated, the output is not necessarily a unique coordinate vector under a strict mathematical basis.

### 3.3 Constructing the textual basis

**Step 1: LLM generates descriptions.**

$$
\mathbf{W}=\mathrm{LLM}(P_1,C) \tag{1}
$$

The general prompt used in the paper is:

```text
Generate common expressions to describe the {C}, as many as possible.
```

For $C=\text{"color"}$, the LLM may output "red, green, blue, yellow, ..."; for $C=\text{"shape"}$, "round, square, ...". The appendix adds instructions on formatting, coverage, and avoiding duplicates.

**Step 2: the VLM text encoder builds the basis.**

$$
\mathbf{T}=\mathrm{VLM}_{\text{text}}(P_2,C,\mathbf{W}) \tag{2}
$$

The VLM prompt template is:

```text
Objects with the {C} of {W}.
```

Each description is filled in (e.g., "Objects with the color of red.") and encoded into a $d$-dimensional vector. The $n$ vectors are stacked row-wise:

$$
\mathbf{T}=\begin{bmatrix}\mathbf{t}_1^{\top}\\ \vdots\\ \mathbf{t}_n^{\top}\end{bmatrix}\in\mathbb{R}^{n\times d}.
$$

Every text vector is L2-normalized. The paper explicitly relaxes the linear-independence requirement and **allows redundancy** in the basis, because LLM-generated words inevitably overlap (e.g., "red" and "crimson").

### 3.4 Representation transformation

**Step 3: encode images.**

$$
\mathbf{I}=\mathrm{VLM}_{\text{image}}(\mathbf{X}) \tag{3}
$$

Rows are L2-normalized, giving $\mathbf{I}\in\mathbb{R}^{N\times d}$.

**Step 4: project onto the textual basis.**

$$
\mathbf{R}=\mathbf{I}\mathbf{T}^{\top} \tag{4}
$$

The dimension changes from $(N\times d)\cdot(d\times n)$ to $N\times n$.

For a "color" criterion with three descriptions:

$$
\mathbf{T}=\begin{bmatrix}\mathbf{t}_{\text{red}}^{\top}\\ \mathbf{t}_{\text{green}}^{\top}\\ \mathbf{t}_{\text{blue}}^{\top}\end{bmatrix},
\qquad
\mathbf{r}_k=\mathbf{i}_k\mathbf{T}^{\top}
=[\mathbf{i}_k\cdot\mathbf{t}_{\text{red}},\ \mathbf{i}_k\cdot\mathbf{t}_{\text{green}},\ \mathbf{i}_k\cdot\mathbf{t}_{\text{blue}}].
$$

The three entries are cosine similarities between the image vector and the red/green/blue text directions; they measure closeness to the corresponding color semantics, not RGB channel values or color proportions. They can be high at the same time (a purple image may be similar to both red and blue), and they do not sum to one. A 512-dimensional image vector dominated by shape becomes a 3-dimensional color-response vector, which is much better suited to color-based clustering.

### 3.5 Geometric interpretation and properties

**(1) Inner products are cosine similarities.**
Since both $\mathbf{I}$ and $\mathbf{T}$ are L2-normalized,

$$
R_{ij}=\mathbf{i}_i\cdot\mathbf{t}_j=\cos(\mathbf{i}_i,\mathbf{t}_j).
$$

**(2) $\mathbf{R}$ is neither a coordinate vector nor a projection vector.**
This section uses a single convention: one image is a column vector $\mathbf{i}\in\mathbb{R}^{d}$, the text basis is $\mathbf{T}\in\mathbb{R}^{n\times d}$, and $\mathbf{r}=\mathbf{T}\mathbf{i}\in\mathbb{R}^{n}$; the row-wise form $\mathbf{r}_k=\mathbf{i}_k\mathbf{T}^{\top}$ used earlier is only its transpose. Let $\mathbf{A}=\mathbf{T}\mathbf{T}^{\top}\in\mathbb{R}^{n\times n}$ and $S=\mathrm{span}\{\mathbf{t}_1,\dots,\mathbf{t}_n\}$. Three objects must be distinguished:

| Object | Expression | Meaning |
| --- | --- | --- |
| Analysis coefficients (what CRL computes) | $\mathbf{r}=\mathbf{T}\mathbf{i}$ | cosine similarity to each basis vector |
| Basis coordinates (of the projection) | $\mathbf{a}=\mathbf{A}^{-1}\mathbf{T}\mathbf{i}=\mathbf{A}^{-1}\mathbf{r}$ | coordinates of $\mathbf{P}_{S}\mathbf{i}$; coordinates of $\mathbf{i}$ itself only when $\mathbf{i}\in S$ |
| Orthogonal projection | $\mathbf{P}_{S}\mathbf{i}=\mathbf{T}^{\top}\mathbf{A}^{+}\mathbf{r}$ | the projection vector onto the description subspace |

Note that an arbitrary image $\mathbf{i}$ need not lie in $S=\mathrm{span}\{\mathbf{t}_1,\dots,\mathbf{t}_n\}$. In that case $\mathbf{a}=\mathbf{A}^{-1}\mathbf{T}\mathbf{i}$ gives the coordinates of $\mathbf{P}_{S}\mathbf{i}$, not an exact linear combination of $\mathbf{i}$; only when $\mathbf{i}\in S$ do we have $\mathbf{i}=\mathbf{T}^{\top}\mathbf{a}$.

When $\mathbf{A}$ is invertible, $\mathbf{a}=\mathbf{A}^{-1}\mathbf{r}$. When $\mathbf{A}$ is singular or the text vectors are linearly dependent, the minimum-norm solution is $\mathbf{a}_{\min}=\mathbf{A}^{+}\mathbf{r}$, and the general solution is $\mathbf{a}=\mathbf{a}_{\min}+\mathbf{v}$ with $\mathbf{v}\in\ker(\mathbf{T}^{\top})=\ker(\mathbf{A})$. $\mathbf{a}_{\min}$ gives the minimum-norm coordinates of the projection $\mathbf{P}_{S}\mathbf{i}$; $\mathbf{v}$ represents redundancy among text directions and does not change the projection. If $\mathbf{i}\notin S$, $\mathbf{T}^{\top}\mathbf{a}=\mathbf{i}$ has no exact solution, and $\mathbf{A}^{+}\mathbf{r}$ is the least-squares minimum-norm solution.

When $\mathbf{A}=\mathbf{I}$ (i.e., $\mathbf{T}$ has orthonormal rows), $\mathbf{r}=\mathbf{a}$. The projection equals the identity, $\mathbf{P}_{S}=\mathbf{I}_{d}$, iff $\mathrm{rank}(\mathbf{T})=d$. The case $\mathbf{A}=\mathbf{I}$ and $n=d$ (so $\mathbf{T}$ is a square orthogonal matrix) is only one special case; when $n>d$ and $\mathbf{T}$ has full column rank, $\mathbf{A}$ is singular but $\mathbf{P}_{S}$ is still $\mathbf{I}_{d}$. CRL's basis is LLM-generated, neither orthogonal nor guaranteed to be linearly independent, so $\mathbf{R}$ is strictly a set of **analysis coefficients** (frame coefficients), not coordinates and not a projection vector. The paper's use of "projection" is a loose term. The coordinate formula above assumes $n\le d$ and full row rank of $\mathbf{T}$; the projection formula uses $\mathbf{A}^{+}$ and remains valid when $n>d$.

**(3) $\mathbf{R}$ and the coordinates differ by an invertible linear map.**
When $n\le d$ and $\mathbf{T}$ has full row rank, $\mathbf{A}$ is positive definite and invertible, and $\mathbf{r}=\mathbf{A}\mathbf{a}$. This determines whether downstream tasks are affected:

- **Linear separability and the expressive power of linear classifiers are preserved.** For any weight $\mathbf{w}$, $\mathbf{w}^{\top}\mathbf{r}=(\mathbf{A}^{\top}\mathbf{w})^{\top}\mathbf{a}$. Since $\mathbf{A}$ is invertible, $\mathbf{w}\mapsto\mathbf{A}^{\top}\mathbf{w}$ is a bijection, so linear separability in $\mathbf{r}$ and in $\mathbf{a}$ is equivalent, and the two feature sets represent the same class of linear functions. This is an equivalence of expressive power, not pointwise prediction: with L2 regularization and finite samples, the solutions differ and generalization can change.
- **k-means is affected, but $\mathbf{A}=c\mathbf{I}$ is only a sufficient condition.** k-means relies on Euclidean distances:

$$
\|\mathbf{r}_p-\mathbf{r}_q\|^{2}=(\mathbf{a}_p-\mathbf{a}_q)^{\top}\mathbf{A}^{2}(\mathbf{a}_p-\mathbf{a}_q).
$$

With unit-normalized text vectors, $\mathbf{A}_{ii}=\|\mathbf{t}_i\|^2=1$, so $\mathbf{A}=c\mathbf{I}$ forces $c=1$, i.e., $\mathbf{A}=\mathbf{I}$. The condition should therefore be written as $\mathbf{A}\approx\mathbf{I}$ (only for unnormalized text is it $\mathbf{A}\approx c\mathbf{I}$). $\mathbf{A}=c\mathbf{I}$ guarantees that all pairwise Euclidean distances are scaled equally for **any** dataset, which is a sufficient condition for an unchanged k-means partition, but not a necessary condition for a particular fixed dataset—a fixed dataset may happen to keep the same partition even when $\mathbf{A}\neq c\mathbf{I}$, but this cannot be relied on. Whenever $\mathbf{A}\neq c\mathbf{I}$, the distance structure can change: off-diagonal entries couple directions, and unequal diagonal entries scale different directions differently. For example, $\mathbf{A}=\mathrm{diag}(2,1)$ has no off-diagonal entries but is still anisotropic. The more redundant the descriptions, the farther $\mathbf{A}$ deviates from $c\mathbf{I}$; the row-wise L2 normalization used before k-means removes the global scale but not this anisotropy.

**(4) Information is discarded in the null space.**
View the transform as a linear map $\mathbf{T}:\mathbb{R}^{d}\to\mathbb{R}^{n}$ with null space

$$
\ker\mathbf{T}=\{\mathbf{v}\in\mathbb{R}^{d}\mid\mathbf{T}\mathbf{v}=0\}.
$$

Directions orthogonal to every description are discarded, which is the mathematical meaning of criterion-specific compression. When $n<d$, $\mathrm{rank}(\mathbf{T})\le n<d$ and the null space is non-trivial; when $n\ge d$ and $\mathbf{T}$ (an $n\times d$ matrix) has full column rank, $\mathbf{T}$ is injective and $\mathbf{i}=\mathbf{T}^{+}\mathbf{r}$ can be reconstructed exactly, but $\mathbf{R}$ carries redundant dimensions and $\mathbf{A}$ may be singular or ill-conditioned. Hence $n$ too small loses information while $n$ too large adds redundancy, matching the ablation that performance drops for few descriptions and saturates for many.

**(5) A stricter alternative: whitening (with conditions).**
To make $\mathbf{R}$ a genuine orthonormal coordinate, whiten the basis:

$$
\tilde{\mathbf{T}}=\mathbf{A}^{-1/2}\mathbf{T},\qquad
\tilde{\mathbf{R}}=\mathbf{I}\tilde{\mathbf{T}}^{\top}=\mathbf{R}\mathbf{A}^{-1/2}.
$$

This holds only when $\mathbf{A}=\mathbf{T}\mathbf{T}^{\top}$ is invertible, i.e., $\mathbf{T}$ has full row rank, which requires $n\le d$ and linearly independent text vectors. Then $\tilde{\mathbf{T}}\tilde{\mathbf{T}}^{\top}=\mathbf{I}_n$ and $\tilde{\mathbf{R}}$ are orthonormal coordinates of the projection $\mathbf{P}_{S}\mathbf{i}$; only when $\mathbf{i}\in S$ are they coordinates of $\mathbf{i}$ itself.

When $n>d$ (or the rows are dependent), $\mathbf{A}$ is singular and $n$ directions cannot be pairwise orthogonal in a $d$-dimensional space. Using the pseudo-inverse square root gives

$$
\tilde{\mathbf{T}}\tilde{\mathbf{T}}^{\top}
=\mathbf{A}^{+1/2}\mathbf{A}\mathbf{A}^{+1/2}
=\mathbf{P}_{\mathrm{range}(\mathbf{A})},
$$

a projection of rank $\mathrm{rank}(\mathbf{T})$, not $\mathbf{I}_n$. Whitening therefore cannot remove the redundancy when $n>d$; it only maps each row of $\mathbf{R}$ into the range of $\mathbf{A}$ (the effective subspace of the $n$-dimensional description-word space) and zeros out the null-space directions. The row space of $\mathbf{T}$ lies in $\mathbb{R}^{d}$ and is a different space. It remains a useful ablation—compare $\mathbf{R}$, row-normalized $\mathbf{R}$, and whitened $\tilde{\mathbf{R}}$—but report $n\le d$ and $n>d$ separately.

A distinction is necessary between **theoretical whitening** and the **spectral calibration actually used in SBO-CRL V8.0**: the formula above fully whitens the text Gram matrix $\mathbf{A}$, whereas V8.0 applies spectral calibration to the response covariance with a whitening exponent of 0.25 and ridge regularization, not a direct $\mathbf{A}^{-1/2}$. Theoretical whitening is therefore a reference and an ablation idea here, not a description of the SBO-CRL implementation.

**(6) Limits.**
The linear transform cannot model nonlinear relations between a criterion and image semantics. If the underlying VLM is insensitive to an attribute (e.g., counting), a perfect basis cannot compensate. Correlated descriptions also introduce redundancy.

![Geometric interpretation of the conditional representation](07-Geometry-EN.svg)

Figure 1. Geometric interpretation: each coordinate is the cosine similarity between the image and one descriptive word.

### 3.6 Why the two modules must work together

The two modules are not independent stages but two factors of a single conditional map. Let $\mathbf{W}_C=\mathrm{LLM}(P_1,C)$ and

$$
\mathbf{T}_C=\phi_{\text{text}}\big(\mathrm{concat}(P_2,\mathbf{W}_C)\big),
\qquad
f_C(x)=\mathbf{T}_C\phi_{\text{img}}(x),
$$

Here $\phi_{\text{img}}(x)\in\mathbb{R}^{d}$ and $f_C(x)\in\mathbb{R}^{n}$ are column vectors; the equivalent batched row-wise form is $\mathbf{R}=\mathbf{I}\mathbf{T}^{\top}$. The image and text encoders should come from the same aligned VLM.

**(1) Division of labor.**
Module 1 turns an abstract criterion into a set of semantic directions and answers *what to look at*; Module 2 projects each image onto these directions and answers *how strongly each direction responds*. Without Module 1, $\mathbf{I}$ remains a universal representation with no criterion; without Module 2, $\mathbf{T}$ is only a set of word vectors that cannot judge any image.

**(2) The shared embedding space is a hard constraint.**
The only connection between the modules is the dot product, which is meaningful only if $\mathbf{I}$ and $\mathbf{T}$ live in the same $d$-dimensional, image-text-aligned space. This is why the paper uses the two encoders of one VLM. If texts and images came from different models, $\mathbf{I}\mathbf{T}^{\top}$ would multiply numbers from unrelated spaces and carry no semantics.

**(3) Errors multiply (an analytical framework of this report): coverage × alignment.**
We use an interpretive framework: the quality of $\mathbf{R}$ is approximately the product of two factors—whether $\mathbf{W}$ covers the criterion's main semantics (Module 1), and whether the VLM actually encodes that attribute (Module 2). Within the strong models and prompts tested in the paper, results are stable across LLMs and prompts, indicating that description generation is reasonably robust; this does not rule out effects of vocabulary coverage on other criteria. One point needs correction: Cards "number" improves by **+5.69 on average** (32.07→37.76), not a negative transfer; its 1-shot score drops by 2.97 (20.63→17.66), while 5-shot and 10-shot improve by 10.79 and 9.25. It is therefore "unstable with one shot, then clearly better with more shots". Cards "suits" behaves the same way on average (+5.64, 53.33→58.97) but also drops at 1-shot (-0.55, 37.65→37.10) and only gains +10.80/+6.66 at 5/10 shots, so neither Cards criterion yields a 1-shot gain. Fashion "style" is the criterion that is essentially flat (4.48→4.42). Note that the "multiply" relation is an analytical framework of this report, not a formula given or quantitatively validated by the paper. It serves as a diagnostic rule: when $\mathbf{R}$ fails, ask whether the words are insufficient or the VLM is blind to the attribute.

**(4) $n$ is a joint hyperparameter.**
$n$ is chosen in Module 1 but also fixes the output dimension of Module 2 and the conditioning of $\mathbf{A}$. Too small: the subspace is underdetermined and information is lost. Too large: redundancy, ill-conditioning, and distorted k-means distances. Thus $n$ is not merely "how many words the LLM generates".

**(5) Counterfactual test.**
With only Module 1 we obtain $\mathbf{T}$ but no per-image response; with only Module 2 we obtain criterion-agnostic $\mathbf{I}$; with mismatched spaces $\mathbf{R}$ has no meaning; with a missing dimension in $\mathbf{W}$, Module 2 can only read $\mathrm{span}(\mathbf{T})$ and cannot recover it. The modules therefore define each other and are jointly necessary.

**(6) Engineering benefits and costs.**
Because the coupling lies on the text side, $\mathbf{I}$ can be cached and reused: changing the criterion only recomputes $\mathbf{T}$. The price is that Module 1 can only approximate the basis (no guarantee of orthogonality or coverage), while Module 2 depends entirely on the VLM's alignment quality. The dependence on the VLM is the limitation acknowledged in the paper; the approximate nature of the basis is a theoretical cost the paper leaves implicit.

**(7) Why the combination works.**
At the representation level, the inner-product readout maps universal features to responses along text directions; components in the null space cannot be read out. However, orthogonality to those directions is not synonymous with semantic irrelevance, and an invertible change of basis within the same subspace does not create new semantic information. At the semantic level, the LLM provides an open vocabulary to approximate a natural-language criterion. At the alignment level, VLM image–text alignment quality determines how well those directions read out the relevant visual attributes. Empirically, the overall metrics of all three downstream settings improve in the paper's experiments, which makes it unlikely that the gain comes only from a complex classifier. However, few-shot linear classification still involves fitting, and not every criterion improves: style is essentially flat, and both number (-2.97) and suits (-0.55) drop at 1-shot but improve clearly at 5/10-shot. The gain therefore comes mainly from the conditional representation, but cannot be attributed to it alone.

### 3.7 Algorithm and complexity

```text
Algorithm 1  Conditional Representation Learning (CRL)
Input: criterion C; LLM prompt P1; VLM prompt P2; images X
Output: conditional representation R

1: W ← LLM(P1, C)                // generate descriptive texts
2: T ← VLM_text(P2, C, W)        // build and normalize the textual basis
3: I ← VLM_image(X)              // encode and normalize images
4: R ← I · T^T                   // conditional representation
5: return R
```

![CRL pipeline](03-Algorithm-Flowchart-EN.svg)

Figure 2. The CRL pipeline (① LLM generates descriptions; ② text basis encoding; ③ image encoding; ④ semantic-direction mapping).

Complexity:

- image encoding: processes $N$ images; the cost depends on the VLM image encoder;
- text encoding: processes $n$ descriptions; the cost depends on the VLM text encoder;
- matrix multiplication: $O(Nnd)$;
- one LLM call per criterion.

An important engineering property is that **$\mathbf{I}$ is criterion-independent and can be computed once**. Switching criteria only requires a new textual basis and one matrix multiplication; images need not be re-encoded. This makes CRL much cheaper than per-image VQA and enables multi-criterion analysis.

### 3.8 Adapting to downstream tasks

**(1) Few-shot classification.**
$\mathbf{R}$ is used as the feature for logistic regression with 1/5/10 shots on Clevr4-10k and Cards; each setting is repeated 20 times and averaged. Because the conditional representation reorganizes criterion-relevant semantics and makes them more prominent (rather than amplifying visual information), a few samples suffice.

**(2) Clustering.**
k-means is run directly on $\mathbf{R}$ with the ground-truth number of clusters, repeated 20 times, evaluated by NMI, ACC, and ARI. No supervised training and no training labels are involved, but the number of clusters is set from the ground-truth class count and the metrics are computed with ground-truth labels, so "no label information at all" would be inaccurate; "no training labels" is the right statement.

**(3) Conditional similarity retrieval.**
GeneCIS samples contain a query image and a condition object. The LLM is asked for common scenes; conditional representations of query and candidates are computed under the scene criterion, and object similarity and scene similarity are summed:

$$
S=S_1+\alpha S_2,\qquad \alpha=10.
$$

The two similarities solve different problems:

- $S_1$ matches text to candidate images and specifies *what object or attribute to find*. In the Change setting the target object is absent from the query, so only text can specify it.
- $S_2$ compares the query and a candidate in the scene conditional space and enforces *scene consistency*, which is hard to describe fully with a few words.

For example, let the query be a red car on a street. In Focus, the target is the same street with the red car: candidate A (same street, red car) has high $S_1$ and high $S_2$; B (different street, red car) has high $S_1$ but low $S_2$; C (same street, blue car) has high $S_2$ but low $S_1$, so A wins. In Change, the target is the same street with a blue car: C wins, and "blue" can only come from the text. The weight $\alpha=10$ makes the scene term dominant and the object term a tie-breaker among scene-consistent candidates.

Metrics are R@1, R@2, and R@3.

**(4) Fashion retrieval.**
DeepFashion provides five criteria (texture, fabric, shape, part, style). CRL is first evaluated training-free, then a two-layer MLP is appended to $\mathbf{R}$ and trained with the backbone, following prior work. The metric is MAP.

### 3.9 Implementation details (reproduction repository)

| Paper step | File | Description |
| --- | --- | --- |
| Eq. (3) | `Clustering & Few-shot/image_embedding.py` | CLIP ViT-B/32 image encoding, L2 normalization, saved as `.npy` |
| Eq. (1)(2) | `Clustering & Few-shot/text_embedding.py` | reads the LLM word list and encodes `prompt + word` with the CLIP text encoder |
| Eq. (4) and clustering | `Clustering & Few-shot/sim_embedding.py` | `img_features @ common_texts.T`; for clustering, row-wise L2 normalization, then k-means repeated 20 times |
| Few-shot | `Clustering & Few-shot/linear_probe.py` | subtract the global mean, divide each row by its standard deviation; logistic regression, 1/5/10-shot |
| LLM word lists | `Clustering & Few-shot/utils/more_data.py`, `other_llm.py`, `llm_prompt.py` | prompts, responses, and ablations in the appendix |
| Retrieval | `Similarity Retrieval/`, `Fashion Retrieval/` | GeneCIS and DeepFashion adaptations |

Two reproduction notes:

1. Preprocessing differs across tasks and must not be described as one universal L2 step: clustering applies row-wise L2 normalization to $\mathbf{R}$ before k-means; few-shot in `linear_probe.py` subtracts a global mean and divides each row by its standard deviation, which is not per-feature StandardScaler. Appendix A.3 is more general; the report should follow the code.
2. `common_texts.npy` is saved by `text_embedding.py` from the LLM word list (`gpt_label` in `utils/more_data.py`); the `_gpt_texts.npy` path is commented out in both scripts. `true_testing` is not called in the main block of `sim_embedding.py`; it is an oracle helper using ground-truth text prototypes.

These are code-level observations for the baseline branch only; they are not necessarily paper-level conclusions.

### 3.10 From CRL to SBO-CRL: research motivation

Original CRL leaves four natural directions for improvement:

1. **Basis redundancy and coupling.** LLM-generated text directions may be linearly dependent. Off-diagonal entries of $\mathbf{A}$ reflect correlations between directions that may affect response-space geometry. Our group uses mean anchoring and spectral calibration; this is distinct from the cross-criterion null-space denoising of SP-CRL/OD-CRL.
2. **Dimension determined by the initial vocabulary.** Original CRL may use different values of $n$ for different criteria, but it does not automatically compress dimensions according to image-response structure. SBO-CRL introduces adaptive dimension selection.
3. **Opportunity to improve task-related preprocessing.** The baseline branch of our reproduction repository (see §3.9; not a direct claim about the implementation details in the original paper's appendix) applies different normalization operations for clustering and few-shot classification, but this implementation does not explicitly calibrate the response-space spectrum. SBO-CRL further optimizes task-related normalization and introduces regularized spectral calibration.
4. **Spectral anisotropy.** $\mathbf{A}\neq c\mathbf{I}$ distorts k-means distances; SBO-CRL uses regularized spectral calibration (whitening exponent 0.25 + ridge), not full whitening of the text Gram matrix.

**V8.0 (commit 730d404, tag v8.0.0) is the group's frozen core algorithm version**, while **V8.1 is the final evaluation protocol** (full-dataset evaluation, 20 random seeds, `n_init='auto'`, with transductive and inductive settings reported separately; the results and analysis are delivered separately by Member 4 in `docs/member4/` and are not repeated here). The V8.0 three-seed matched-protocol results below (20% unlabeled calibration pool, 80% evaluation pool, split seed 20261210, evaluation seeds 0/1/2; comparison with the full-dimensional matched_full CRL baseline, with equal weighting across criteria) are retained as historical research evidence:

| Dataset | Mean dimension compression | NMI gain | Few-shot ACC gain |
| --- | --- | --- | --- |
| CLEVR4 | 71.77% | +2.835 pp | +1.022 pp |
| Cards | 55.60% | +7.520 pp | +1.342 pp |

Three kinds of numbers must be kept separate:

- the original paper's CLIP+CRL results in Tables 1–4;
- our 20-seed baseline reproduction, used to check variance and comparability;
- the table above, which is a historical result under the V8.0 three-seed matched protocol and the gain of our method over our own baseline. It is neither the original paper's number nor a claim that "we surpass the original paper".

Innovation boundary: we do not claim to be the first to optimize semantic bases; PCA, SVD, and whitening are existing tools; we do not claim to surpass SP-CRL/OD-CRL, since no unified comparison has been run. The group's contribution is the combination of mean-anchored semantic basis synthesis, adaptive dimension selection, task-related normalization, regularized spectral calibration, and systematic experimental validation for CRL.

Aligned with Members 3 and 4 on the mechanism-level conclusions, the gains in the V8.0 historical results should be decomposed as follows:

- **semantic basis synthesis mainly delivers dimension compression** (CLEVR4 71.77%, Cards 55.60%), while **the metric gains (NMI, few-shot ACC) come mainly from spectral calibration**;
- **mean anchoring has not been shown to beat PCA under the same budget**; it is our design choice, not an established result;
- **few-shot gains are concentrated in the 1-shot setting**. Relative to matched_full, the mean 1/5/10-shot ACC changes are +2.493, +0.771, and −0.198 pp on CLEVR4, and +6.345, −1.062, and −1.258 pp on Cards. Negative results at higher shot counts must be retained; these are observed mean differences, not evidence of statistical significance or proof that the decreases are caused by seed variation;
- **efficiency does not improve across the board**: what shrinks is the representation dimension and part of the downstream cost, while spectral calibration itself adds computation.

These four points should stay consistent in Member 5's report and slides, and must not be summarized as an all-round improvement.

---

## References

ACHILLE A, LAM M, TEWARI A, et al. Task2Vec: task embedding for meta-learning[C]//Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV). 2019: 6430-6439.

BALDRATI A, AGNOLUCCI L, BERTINI M, et al. Zero-shot composed image retrieval with textual inversion[C]//Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV). 2023: 15338-15347.

BROWN T, MANN B, RYDER N, et al. Language models are few-shot learners[C]//Advances in Neural Information Processing Systems (NeurIPS). 2020, 33: 1877-1901.

CHEN T, KORNBLITH S, NOROUZI M, et al. A simple framework for contrastive learning of visual representations[C]//Proceedings of the 38th International Conference on Machine Learning (ICML). 2020: 1597-1607.

DONG J, MA Z, MAO X, et al. Fine-grained fashion similarity prediction by attribute-specific embedding learning[J]. IEEE Transactions on Image Processing, 2021, 30: 8410-8425.

DONG J, PENG X, MA Z, et al. From region to patch: attribute-aware foreground-background contrastive learning for fine-grained fashion retrieval[C]//Proceedings of the 46th International ACM SIGIR Conference. 2023: 1273-1282.

GANDELSMAN Y, EFROS A A, STEINHARDT J. Interpreting CLIP's image representation via text-based decomposition[C]//International Conference on Learning Representations (ICLR). 2024.

GAO P, GENG S, ZHANG R, et al. CLIP-adapter: better vision-language models with feature adapters[J]. International Journal of Computer Vision, 2024, 132(2): 581-595.

GENG X, ZHAO S, YU Y, et al. Personalized clustering via targeted representation learning[J]. arXiv preprint arXiv:2412.13690, 2024.

GOLUB G H, VAN LOAN C F. Matrix computations[M]. 4th ed. Baltimore: Johns Hopkins University Press, 2013.

GRILL J B, STRUB F, ALTCHE F, et al. Bootstrap your own latent: a new approach to self-supervised learning[C]//Advances in Neural Information Processing Systems (NeurIPS). 2020, 33: 21271-21284.

GU G, CHUN S, KIM W, et al. Language-only training of zero-shot composed image retrieval[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 2024: 13225-13234.

HE K, FAN H, WU Y, et al. Momentum contrast for unsupervised visual representation learning[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 2020: 9729-9738.

HE K, CHEN X, XIE S, et al. Masked autoencoders are scalable vision learners[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 2022: 16000-16009.

HINTON G E, SALAKHUTDINOV R R. Reducing the dimensionality of data with neural networks[J]. Science, 2006, 313(5786): 504-507.

JOLLIFFE I T. Principal component analysis[M]. 2nd ed. New York: Springer, 2002.

KESSY A, LEWIN A, STRIMMER K. Optimal whitening and decorrelation[J]. The American Statistician, 2018, 72(4): 309-314.

KINGMA D P, WELLING M. Auto-encoding variational Bayes[C]//International Conference on Learning Representations (ICLR). 2014.

KWON S, PARK J, KIM M, et al. Image clustering conditioned on text criteria[C]//International Conference on Learning Representations (ICLR). 2024.

LI Y, HU P, LIU Z, et al. Contrastive clustering[C]//Proceedings of the AAAI Conference on Artificial Intelligence. 2021, 35: 8547-8555.

LI X, YIN X, LI C, et al. Oscar: object-semantics aligned pre-training for vision-language tasks[C]//European Conference on Computer Vision (ECCV). 2020: 121-137.

LIU H, HU P, ZHANG C, et al. Interactive deep clustering via value mining[C]//Advances in Neural Information Processing Systems (NeurIPS). 2024, 37: 42369-42387.

MA Z, DONG J, LONG Z, et al. Fine-grained fashion similarity learning by attribute-specific embedding network[C]//Proceedings of the AAAI Conference on Artificial Intelligence. 2020, 34: 11741-11748.

MENON S, VONDRICK C. Visual classification via description from large language models[C]//International Conference on Learning Representations (ICLR). 2023.

PEREZ E, STRUB F, DE VRIES H, et al. FiLM: visual reasoning with a general conditioning layer[C]//Proceedings of the AAAI Conference on Artificial Intelligence. 2018, 32.

PRATT S, COVERT I, LIU R, et al. What does a platypus look like? Generating customized prompts for zero-shot image classification[C]//Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV). 2023: 15691-15701.

RADFORD A, KIM J W, HALLACY C, et al. Learning transferable visual models from natural language supervision[C]//Proceedings of the 38th International Conference on Machine Learning (ICML). 2021: 8748-8763.

SAITO K, SOHN K, ZHANG X, et al. Pic2Word: mapping pictures to words for zero-shot composed image retrieval[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 2023: 19305-19314.

SINGH A, NATARAJAN V, SHAH M, et al. Towards VQA models that can read[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 2019: 8317-8326.

VAN GANSBEKE W, VANDENHENDE S, GEORGOULIS S, et al. SCAN: learning to classify images without labels[C]//European Conference on Computer Vision (ECCV). 2020: 268-285.

VAZE S, CARION N, MISRA I. GeneCIS: a benchmark for general conditional image similarity[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 2023: 6862-6872.

VAZE S, VEDALDI A, ZISSERMAN A. No representation rules them all in category discovery[C]//Advances in Neural Information Processing Systems (NeurIPS). 2023, 36.

VEIT A, BELONGIE S, KARALETSOS T. Conditional similarity networks[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2017: 830-838.

VINCENT P, LAROCHELLE H, BENGIO Y, et al. Extracting and composing robust features with denoising autoencoders[C]//Proceedings of the 25th International Conference on Machine Learning (ICML). 2008: 1096-1103.

WANG J, LYU Y, LI C, et al. Semantic purification for conditional representation learning[J]. arXiv preprint arXiv:2602.05464v2, 2026. (v1: *Refine and Purify: Orthogonal Basis Optimization with Null-Space Denoising for Conditional Representation Learning*, method name OD-CRL)

WANG L, AO W, BODDETI V N, LIM S N. Generative zero-shot composed image retrieval[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 2025: 29690-29700. DOI: 10.1109/CVPR52734.2025.02764.

YANG Y, PANAGOPOULOU A, ZHOU S, et al. Language in a bottle: language model guided concept bottlenecks for interpretable image classification[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 2023: 19187-19197.

YAN A, WANG Y, ZHONG Y, et al. Learning concise and descriptive attributes for visual recognition[C]//Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV). 2023: 3090-3100.

YAO J, QIAN Q, HU J. Multi-modal proxy learning towards personalized visual multiple clustering[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 2024: 14066-14075.

YU Z, YU J, CUI Y, et al. Deep modular co-attention networks for visual question answering[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 2019: 6281-6290.

ZAMIR A R, SAX A, SHEN W, et al. Taskonomy: disentangling task transfer learning[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2018: 3712-3722.

ZHOU K, YANG J, LOY C C, et al. Learning to prompt for vision-language models[J]. International Journal of Computer Vision, 2022, 130(9): 2337-2348.

ZBONTAR J, JING L, MISRA I, et al. Barlow twins: self-supervised learning via redundancy reduction[C]//Proceedings of the 38th International Conference on Machine Learning (ICML). 2021: 12310-12320.

LIU H, SUN C, HU P, et al. Conditional representation learning for customized tasks[C]//Advances in Neural Information Processing Systems (NeurIPS). 2025.
