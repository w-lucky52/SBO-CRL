# SBO-CRL: Semantic Basis Optimization for Conditional Representation Learning

**基于语义基优化的条件表征学习方法研究**

SBO-CRL is a course research extension of the [official CRL implementation](https://github.com/XLearning-SCU/2025-NeurIPS-CRL) for *Conditional Representation Learning for Customized Tasks* (NeurIPS 2025). **V8.1 evaluates the frozen V8.0 algorithm on the full sample pool over 20 seeds.** We reproduce clustering and few-shot classification with CLIP ViT-B/32. Retrieval and other backbones are outside this study.

[中文复现指南](docs/reproduction.md) · [Evaluation protocol](research/V8_1_PROTOCOL.md) · [Results](docs/member4/results_en.md) · [Raw records](experiment_results/improvement/v8_1/) · [Independent rerun](experiment_results/leader_acceptance/v8_1_acceptance/)

[Original paper (NeurIPS 2025)](https://proceedings.neurips.cc/paper_files/paper/2025/hash/2db9fbe4f34340cb928c653a6333084b-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2510.04564)

## 1. Method and evaluation

CRL computes criterion-specific responses $R=IT^\top$ from image and text embeddings. SBO-CRL synthesizes a compact text matrix $T'=P_k^\top T$, so that $I(T')^\top=RP_k$. The rank includes a fixed mean direction. We retain the smallest residual prefix reaching 97% of the double-centered response energy in the current fit pool. Task-specific spectral calibration uses partial whitening with exponent 0.25 and ridge ratio 0.1.

![Fitting and evaluation scopes for clustering and few-shot classification](docs/member3/figures/fig2_v81_protocol.png)

- **Clustering** uses all images and the known class count. SBO-CRL fits on unlabeled features. K-means uses seeds 0–19 and `n_init="auto"` (one k-means++ initialization per seed in the recorded scikit-learn 1.5.2 environment).
- **Few-shot classification** samples 1, 5 or 10 examples per class and tests on all remaining images. Methods and modes share each split. Logistic regression uses the training labels, `max_iter=1000`, default `C=1.0` and no additional StandardScaler.
- **Transductive** use of the entire unlabeled pool includes query features. CRL estimates a scalar mean and SBO-CRL fits its representation on that pool. **Inductive** evaluation refits all cross-sample statistics, including the SBO-CRL rank, on each training subset. This training-only evaluation is a project extension.

## 2. Results under V8.1

Clustering NMI is scaled by 100. We average criteria equally within each seed, then report the mean over 20 seeds. Compression averages the criterion-level reductions in response width relative to CRL.

| Dataset | Images | CLIP | CRL | SBO-CRL | Δ vs CRL (pp) | Compression |
|---|---:|---:|---:|---:|---:|---:|
| CLEVR4 | 10,531 | 21.46 | 50.77 | 52.11 | +1.34 | 71.77% |
| Cards | 8,029 | 16.39 | 31.71 | 37.11 | +5.40 | 55.60% |

Full-pool dimensions are Color 108→25, Shape 318→43, Texture 80→33, Count 60→21, Number 27→14 and Suits 46→17. Inductive ranks vary with the training subset. Shape (+4.70) and Number (+11.60) contribute the largest NMI gains. Count (−0.56) and Suits (−0.80) decline.

**Few-shot accuracy change in percentage points**, SBO-CRL minus CRL in the same mode. Differences are computed before rounding to two decimals.

| Dataset | Mode | 1-shot | 5-shot | 10-shot |
|---|---|---:|---:|---:|
| CLEVR4 | transductive | +2.81 | +0.75 | +0.07 |
| CLEVR4 | inductive | +1.06 | +0.12 | -0.28 |
| Cards | transductive | +5.48 | -0.66 | -0.99 |
| Cards | inductive | +3.32 | -1.36 | -1.54 |

The largest gains occur at 1-shot. Cards declines at 5 and 10 shots in both modes. Synthesis primarily reduces dimension. Centering and partial whitening contribute differently across criteria. The experiments show no consistent quality advantage over same-rank uncentered response-space PCA. Historical method selection used downstream feedback. The rerun measures reproducibility on shared caches, with no independent external test.

[Dataset means and standard deviations](experiment_results/improvement/v8_1/summary/t10_dataset_summary.csv) · [Rank distributions](experiment_results/improvement/v8_1/summary/t08_dimensions.csv) · [Controls](experiment_results/improvement/v8_1/summary/t07_controls.csv)

## 3. Reproduce the results

Use a checkout containing `Clustering & Few-shot/tools/run_v81_protocol.py`. Record the commit with `git rev-parse HEAD`. For Windows CMD, start at the repository root with the [environment and caches](docs/reproduction.md) prepared. A single-condition check runs all 20 seeds.

```cmd
conda activate crl
cd "Clustering & Few-shot"
python -m pytest tests -q
python -u tools/run_v81_protocol.py --dataset clevr4 --criterion color --data-dir data/clevr4 --out "%USERPROFILE%\SBO_V81_check_01" --suite main
```

Choose a new output root on each rerun. Existing condition directories are refused. Follow the [six-condition commands](research/V8_1_PROTOCOL.md) for the main or full suite and the [table and figure instructions](experiment_results/improvement/v8_1/README.md) to regenerate the analysis.

- **Full suite** (`all`) includes the main methods. All 24,360 rows have valid scores. The 26 convergence warnings are confined to Cards Number 1-shot controls and remain in the analysis.
- **Independent rerun** (`main`) reproduced all 2,520 corresponding CLIP, CRL and SBO-CRL records. The team checked 18 cache digests and 360 splits. These rows are kept separate from the full suite.
- **Inputs** consist of image embeddings, text embeddings and labels per criterion. Raw data, model weights and large feature caches are excluded from Git. The archived results support analysis without re-encoding images.

## 4. Documentation and previous experiments

| Topic | Source |
|---|---|
| Environment and replication | [中文](docs/member1/reproduction_zh.md) · [English](docs/member1/reproduction_en.md) · [Word files](docs/member1/README.md) |
| Original paper and implementation audit | [Paper analysis](docs/member2/README.md) |
| Algorithm and protocol diagrams | [Methods](docs/member3/README.md) |
| Results, captions and tables | [Experiment index](docs/member4/README.md) |
| Original local CRL reproduction | [Baseline summary](experiment_results/baseline/baseline_summary.csv) · [Suits diagnostic](experiment_results/diagnostics/suits_diagnostic.log) |
| Historical work | [V8.0 report](research/V8_FINAL_REPORT.md) · [Supplementary analysis](experiment_results/experiments/v8_report/README.md) · [Verification archive](experiment_results/leader_acceptance/README.md) |

The historical `v8.0.0` release used 20% calibration, 80% evaluation, three seeds, ten K-means initializations and a `matched_full` reference. V8.1 compares against CRL within each mode. Direct subtraction across versions cannot isolate the effect of the sample split. Historical timings apply only to the earlier setup.

## 5. Acknowledgments and citation

We thank the authors of the original CRL paper and the maintainers of OpenAI CLIP and the datasets. The original implementation is [XLearning-SCU/2025-NeurIPS-CRL](https://github.com/XLearning-SCU/2025-NeurIPS-CRL). The upstream README and retrieval descriptions can be viewed there. The original citation is retained below. Respect the upstream code, model and dataset terms. This README does not grant additional licenses for third-party material.

```bibtex
@article{liu2025conditional,
  title={Conditional Representation Learning for Customized Tasks},
  author={Liu, Honglin and Sun, Chao and Hu, Peng and Li, Yunfan and Peng, Xi},
  journal={arXiv preprint arXiv:2510.04564},
  year={2025}
}
```

When referencing this course extension, identify the SBO-CRL repository and the exact commit or published release used, in addition to citing the original CRL paper.
