# SBO-CRL: Semantic Basis Optimization for Conditional Representation Learning

**基于语义基优化的条件表征学习方法研究**
**Research on Conditional Representation Learning Based on Semantic Basis Optimization**

SBO-CRL is a course research project that reproduces and extends *Conditional Representation Learning for Customized Tasks* (CRL, NeurIPS 2025). This repository is a fork of the [official CRL implementation](https://github.com/XLearning-SCU/2025-NeurIPS-CRL). The proposed extension, **SBO-CRL V8.0**, combines response-driven semantic basis synthesis with task-dependent spectral calibration. It is a course-project contribution, not a separately published NeurIPS paper.

[Original paper (arXiv)](https://arxiv.org/abs/2510.04564) · [Original paper (NeurIPS)](https://proceedings.neurips.cc/paper_files/paper/2025/hash/2db9fbe4f34340cb928c653a6333084b-Abstract-Conference.html) · [Reproduction guide](docs/reproduction.md) · [V8.0 method and results](research/V8_FINAL_REPORT.md) · [Supplementary experiments](experiment_results/experiments/v8_report/README.md)

## 1. Scope and method

The original CRL constructs a criterion-specific response matrix $R=IT^\top$ from image embeddings $I$ and descriptive text embeddings $T$ of a frozen vision-language model. The initial experiments in this project explored text selection and redundancy reduction. Because selection did not consistently outperform random selection at equal dimensionality, V8.0 instead constructs a compact basis from image responses.

![SBO-CRL V8.0 workflow](research/v8_materials/figures/fig1_workflow.png)

V8.0 uses an explicit mean direction and an orthogonal complement. The uncentered second moment of calibration responses determines the ordering of residual directions; double-centered residual energy selects the smallest prefix meeting a 97% threshold. This is a prefix-selection criterion, not a claim of globally optimal rank selection. For a basis $P_k$, the synthesized text matrix is $T'=P_k^\top T$, enabling direct projection $I(T')^\top=RP_k$ without materializing full-width responses at inference. Synthesized text vectors are not renormalized. Task-specific normalization and regularized partial whitening are fitted on the calibration set; the whitening exponent is 0.25 and the ridge ratio is 0.1.

The experiments use CLIP ViT-B/32 (512-dimensional embeddings), two datasets and six criteria:

| Dataset | Images in local reproduction | Criteria | Original CRL dimensions → V8.0 dimensions |
|---|---:|---|---|
| CLEVR4-10k | 10,531 | color, shape, texture, count | 108→25, 318→43, 80→33, 60→21 |
| Cards | 8,029 | number, suits | 27→14, 46→17 |

We evaluate clustering and 1/5/10-shot classification. Other vision-language models, similarity retrieval and fashion retrieval are outside the reproduced/extended scope. The upstream retrieval implementation is not claimed to have been validated by this project.

## 2. Main results

The following results use the **frozen V8.0 matched protocol**, with `anchor` (SBO-CRL) compared against `matched_full` (full-width, matched normalization, without spectral calibration). Metrics are on a 0–100 scale; Δ is in percentage points (pp). Dataset-level values are equal-weight averages over criteria. Few-shot ACC additionally averages the three shot settings with equal weight.

| Dataset | Mean dimension reduction | NMI: matched full → SBO-CRL | Δ NMI (pp) | Few-shot ACC: matched full → SBO-CRL | Δ ACC (pp) |
|---|---:|---:|---:|---:|---:|
| CLEVR4 | 71.77% | 51.033 → 53.868 | +2.835 | 56.078 → 57.100 | +1.022 |
| Cards | 55.60% | 29.263 → 36.783 | +7.520 | 46.485 → 47.827 | +1.342 |

![Criterion-level performance differences](research/v8_materials/figures/fig3_performance.png)

These results are taken from the [frozen dataset-level summary](experiment_results/improvement/v8_0/main_by_dataset.csv), not from averages of developer and leader reruns. The [criterion-level summary](experiment_results/improvement/v8_0/main_by_criterion.csv) and [raw records](experiment_results/improvement/v8_0/results/) are also available.

The final supplementary experiments support the following observations:

- With the same dimensionality budget, V8.0 has higher mean metrics in 24/24 comparisons against random orthogonal projections (six criteria × two calibration settings × two metrics), and 22/24 against random text selection. These are comparisons of means, not independent significance tests. In particular, the calibrated orthogonal controls yield V8.0 NMI gains of approximately 1.65–5.67 pp. Comparisons against uncalibrated controls reflect the combined method rather than an isolated basis effect.
- Performance is close to same-budget **uncentered response-space PCA**. A stable independent advantage of mean anchoring over PCA has not been established.
- Semantic basis synthesis primarily reduces dimensionality. Spectral calibration contributes most of the observed performance gains. In the six-arm ablation, partial whitening contributes more to mean clustering NMI on CLEVR4, while centering contributes more on Cards. Mean Few-shot gains mainly arise from further partial whitening.
- Few-shot improvements are concentrated in 1-shot. CLEVR4 also improves at 5-shot; some other shot settings degrade.
- Reducing projection arithmetic does not guarantee lower full-API latency. On the two tested CPU environments, full-batch Few-shot representation construction is faster, but clustering results depend on criterion and environment. Single-sample inference is slower. These are cached-feature timings, not end-to-end encoder/training speedups.

The final supplementary control data are from `a17e7f7`. Superseded controls and historical versions are retained for traceability only; see [T05](experiment_results/experiments/v8_summary/t05_controls_same_budget.csv), [T06](experiment_results/experiments/v8_summary/t06_ablation.csv) and the [experiment index](experiment_results/experiments/v8_report/README.md).

## 3. Experimental protocols

| Setting | Original CRL reproduction | Frozen V8.0 evaluation |
|---|---|---|
| Purpose | Reproduce the paper's baseline | Evaluate the proposed extension |
| Data usage | Full dataset pool; per-class train/test split for few-shot | 20% unlabeled calibration, remaining 80% evaluation pool |
| Evaluation seeds | 0–19 | 0, 1, 2 |
| Calibration split seed | Not applicable | 20261210 |
| Clustering | KMeans, `n_init='auto'` | KMeans, `n_init=10`, known cluster count |
| Few-shot | 1/5/10 labeled examples per class, logistic regression | Same shot counts, sampled only from evaluation pool; logistic regression |
| Primary comparison | CLIP vs. CLIP+CRL | `matched_full` vs. `anchor` |

The complete baseline reproduction covers 72 reported metric values (six criteria × two methods × six metrics). The V8.0 runner evaluates six methods: `anchor`, `pca`, `matched_full`, `matched_white`, `native_evalmean`, `native_fitmean`. Only the first and third form the main comparison. `native_evalmean` uses the evaluation-pool mean and is a separate transductive reference, not the inductive matched baseline. The known cluster count and downstream few-shot labels are used in evaluation, not to fit the semantic basis or spectral operators.

**Do not subtract the original 20-seed full-pool results from the V8.0 3-seed matched results to report improvement.** Historical V3/V7 results and independent reruns are also separate from the frozen main table.

## 4. Installation and environment

### Recorded environments

| Component | Independent leader reproduction | Algorithm reference environment |
|---|---|---|
| OS | Windows 11 | See archived run metadata |
| CPU / memory | Intel Core i9-14900HX, 24C/32T; 15.63 GiB RAM | See archived run metadata |
| GPU | RTX 4060 Laptop GPU, 8 GB VRAM | CPU for cached-feature evaluation |
| Python | 3.10.22 | 3.13.5 |
| PyTorch | 2.14.1+cu126 | 2.10.0+cpu |
| torchvision | 0.29.1+cu126 | Not specified in reference guide |
| NumPy | 1.26.4 | 2.3.5 |
| scikit-learn | 1.5.2 | 1.8.0 |
| SciPy | 1.13.1 | See dependency records |

The leader used a Conda environment named `crl`. GPU acceleration is useful for image/text encoding; the frozen cached-feature evaluation and timing use CPU. Supplementary experiment environment details are recorded in [t10_environment.json](experiment_results/experiments/v8_summary/t10_environment.json) and the original timing metadata.

### Set up the repository

The examples below use **Windows Anaconda Prompt (CMD)**. In a `.bat` script, replace loop variables such as `%c` with `%%c`. On other systems use equivalent shell commands. If the verified environment is already available, activate it rather than reinstalling packages.

```cmd
git clone https://github.com/w-lucky52/SBO-CRL.git
cd SBO-CRL
```

For the final experiment sources, `a17e7f7` is the accepted supplementary experiment checkpoint; it already contains the frozen V8.0 algorithm. The integrated checkpoint `b4045ae` additionally contains the leader's diagnostic and independent verification records. During integration, use the accepted local `integration/final` checkout. A final release tag is not assumed to exist until it is published. If a fresh clone does not yet contain the final integration commits, the final integrated checkout or release archive must be obtained from the maintainer.

For a new environment (from the repository root):

```cmd
conda create -n crl python=3.10 -y
conda activate crl
```

Install a compatible PyTorch/torchvision pair using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). The leader's recorded CUDA 12.6 combination is listed above; the historical guide's exact wheel installation command is **not guaranteed to be available** on the current package index. CPU PyTorch is sufficient for evaluation with existing caches. Then install the remaining dependencies:

```cmd
python -m pip install -r requirements-baseline.txt
python -m pip install threadpoolctl pytest pytest-subtests matplotlib
python -m pip install git+https://github.com/openai/CLIP.git
python -m pip check
```

CLIP is required for feature extraction and for the original `linear_probe.py`, which loads the pretrained model. The V8.0 cached-feature runner does not need to encode images or texts. If the CLIP Git install fails, the original reproduction guide describes installing from an extracted official source ZIP. Exact CLIP source revision was not recorded. First model load may download weights.

These are installation instructions based on successful existing environments, not a newly verified clean-room dependency lock. If dependency resolution differs, record the actual installed versions rather than silently changing the experiment protocol. See [the original reproduction guide](docs/reproduction.md) for more detail.

Run a smoke check:

```cmd
python -c "import torch,numpy,sklearn,scipy,threadpoolctl; print(torch.__version__,torch.version.cuda,torch.cuda.is_available()); print(numpy.__version__,sklearn.__version__,scipy.__version__)"
cd "Clustering & Few-shot"
python -m pytest tests -q
```

The accepted integrated-base checkpoint `a17e7f7` passed 205 tests and 8 subtests on the leader's machine, with one expected warning from `test_vrn_failure_recorded` (a failure-simulation test). This is a recorded result, not a claim of a new clean-environment test.

## 5. Data and feature caches

Get CLEVR4-10k from the [dataset page](https://www.robots.ox.ac.uk/~vgg/data/clevr4/). Obtain Cards using the original CRL project's data instructions or the project team's local data source. Raw data, model weights and large feature caches are not distributed as part of the Git repository. Example external data layout:

```text
CRL_Datasets/
  clevr_4_10k_v1/
    clevr_4_annots.json
    images/
  cards/
    instance/        # not used in this project
    number/
    suits/
```

Use `--data_path` to point at the parent directory `CRL_Datasets`, not the dataset subdirectory. For feature-cache evaluation, organize the 18 required files under the experiment module:

```text
Clustering & Few-shot/
  data/
    clevr4/          # color, shape, texture, count: 12 files
    cards/           # number, suits: 6 files
```

Each criterion requires `<criterion>_image_embedding.npy`, `<criterion>_common_texts.npy`, and `<criterion>_labels.txt`. The cache directories can be changed using `--data-dir` in the V8.0 runners. Use the matching triplet from one extraction; never reorder features or labels independently. Compare SHA-256 hashes with the `cache_hashes` entries in [the archived metadata](experiment_results/improvement/v8_0/results/). The caches alone do not independently establish the exact CLIP source revision or original raw-image ordering.

### Optional: regenerate caches

From `Clustering & Few-shot`, with CLIP installed and the data path adapted to your machine:

```cmd
set "DATA_ROOT=C:\AI_Projects\CRL_Datasets"
for %c in (color shape texture count) do python image_embedding.py --gpu 0 --data_path "%DATA_ROOT%" --dataset clevr4 --criterion %c
for %c in (color shape texture count) do python text_embedding.py --gpu 0 --data_path "%DATA_ROOT%" --dataset clevr4 --criterion %c
for %c in (number suits) do python image_embedding.py --gpu 0 --data_path "%DATA_ROOT%" --dataset cards --criterion %c
for %c in (number suits) do python text_embedding.py --gpu 0 --data_path "%DATA_ROOT%" --dataset cards --criterion %c
```

Skip this step if verified caches are already available. Regeneration can replace cache files; use an independent checkout or back up existing caches first. The original text extraction uses the criterion descriptions provided by the upstream code, not a newly generated set of LLM prompts.

## 6. Reproduce the original CRL baseline

The original baseline checkpoint is `98253d2`. The documented compatibility fix comments out the unused import `replace_with_iterative_removal` in `linear_probe.py`. The original CRL evaluation is kept separate from the improved method.

From `Clustering & Few-shot`, define a **new output directory outside the repository** (change it for every rerun):

```cmd
set "DATA_ROOT=C:\AI_Projects\CRL_Datasets"
set "RUN_ROOT=C:\AI_Projects\SBO-CRL_rerun_01"
mkdir "%RUN_ROOT%\baseline"
```

With complete caches present, run both datasets:

```cmd
for %c in (color shape texture count) do python -u sim_embedding.py --gpu 0 --dataset clevr4 --criterion %c > "%RUN_ROOT%\baseline\%c_clustering_baseline.log" 2>&1
for %c in (number suits) do python -u sim_embedding.py --gpu 0 --dataset cards --criterion %c > "%RUN_ROOT%\baseline\%c_clustering_baseline.log" 2>&1
for %c in (color shape texture count) do for %s in (1 5 10) do python -u linear_probe.py --gpu 0 --data_path "%DATA_ROOT%" --dataset clevr4 --criterion %c --shots %s > "%RUN_ROOT%\baseline\%c_fewshot%s_baseline.log" 2>&1
for %c in (number suits) do for %s in (1 5 10) do python -u linear_probe.py --gpu 0 --data_path "%DATA_ROOT%" --dataset cards --criterion %c --shots %s > "%RUN_ROOT%\baseline\%c_fewshot%s_baseline.log" 2>&1
```

Check the logs for successful completion. The archived [baseline summary](experiment_results/baseline/baseline_summary.csv) and [baseline logs](experiment_results/baseline/) are the formal local reproduction results. The Cards Suits CRL clustering ACC differs from the paper (64.57% vs. 67.15%); [the diagnostic script](Clustering%20%26%20Few-shot/suits_diagnostic.py) and [its original log](experiment_results/diagnostics/suits_diagnostic.log) record an initialization sensitivity study, not a definitive causal explanation.

## 7. Reproduce SBO-CRL V8.0

From `Clustering & Few-shot` in the activated environment, with the `RUN_ROOT` variable defined above (or a different unused external directory):

```cmd
for %c in (color shape texture count) do python -u tools/run_v8_synthesis.py --criterion %c --data-dir data/clevr4 --out "%RUN_ROOT%\v8_main"
for %c in (number suits) do python -u tools/run_v8_synthesis.py --criterion %c --data-dir data/cards --out "%RUN_ROOT%\v8_main"
python tools/summarize_v8_synthesis.py --results "%RUN_ROOT%\v8_main" --out "%RUN_ROOT%\v8_summary.csv"
python tools/report_v8_main.py --results "%RUN_ROOT%\v8_main" --out "%RUN_ROOT%\v8_main_tables"
```

Expected artifacts: six criterion subdirectories containing `runs.csv` (72 records each) and `meta.json`, totaling 432 records and 36 summary rows. `report_v8_main.py` writes `main_by_criterion.csv` and `main_by_dataset.csv` for the frozen split. Check warnings and metadata before interpreting results. Runners reject existing criterion output directories; use fresh output paths. Independent reruns may differ slightly numerically from the archived developer results.

The detailed [V8.0 reproduction guide](research/V8_REPRODUCTION.md) describes the frozen protocol and historical split options. Its original branch/environment names refer to the development handoff; use the integrated checkout and your active environment here instead. Alternate split seeds are overlapping splits, not independent external tests, and must not replace the frozen main results.

## 8. Supplementary experiments and timing

The final control and ablation runners use the frozen algorithm through its public interfaces. Each control criterion produces 264 records (1,584 total); the six-arm calibration ablation produces 72 per criterion (432 total). Run in new output directories, not the archived result directories:

```cmd
for %c in (color shape texture count) do python tools/run_v8_controls.py --criterion %c --data-dir data/clevr4 --out "%RUN_ROOT%\v8_controls"
for %c in (number suits) do python tools/run_v8_controls.py --criterion %c --data-dir data/cards --out "%RUN_ROOT%\v8_controls"
for %c in (color shape texture count) do python tools/run_v8_spectral_ablation.py --criterion %c --data-dir data/clevr4 --out "%RUN_ROOT%\v8_ablation"
for %c in (number suits) do python tools/run_v8_spectral_ablation.py --criterion %c --data-dir data/cards --out "%RUN_ROOT%\v8_ablation"
```

For cached-feature CPU timing and component timing (batch sizes 1, 256 and full evaluation pool, seven timed repeats):

```cmd
python tools/benchmark_v8.py --repo .. --clevr data/clevr4 --cards data/cards --out "%RUN_ROOT%\v8_efficiency"
python "../experiment_results/experiments/v8_scripts/benchmark_components.py" --repo .. --clevr data/clevr4 --cards data/cards --out "%RUN_ROOT%\v8_efficiency"
```

The timing scripts can overwrite their output files, so use a fresh run directory. The archived timing dataset contains 1,134 ordinary timings and 1,260 component timings. Timings exclude encoder inference, calibration fitting, disk I/O and downstream model fitting. Report hardware, software and batch size with every speed ratio; the full-width timing reference `native_fitmean` is not the main accuracy reference `matched_full`. Projection API timing and pure matrix multiplication timing are different measurements. Independent component medians are not an exact additive runtime decomposition.

The [supplementary experiment index](experiment_results/experiments/v8_report/README.md) documents the table and figure scripts. `summarize.py` and `figures_v8.py` read/write repository-relative archived paths rather than `RUN_ROOT`; run them only in a disposable copy of the repository if regenerating tables and figures. Do not execute the historical in-place reproduction commands against the accepted archive. A clean regeneration of the final summary tables from new runs would require deliberately mapping those runs into a separate copy's expected input paths.

## 9. Repository structure and verification records

```text
Clustering & Few-shot/                 Original baseline and V8.0 experiment module
  response_selection/                 Response-space synthesis and calibration
  text_selection/                     Historical text-selection methods
  tools/                              Evaluation, reporting and benchmark scripts
  tests/                              Unit and regression tests
  suits_diagnostic.py                 Cards Suits reproduction diagnostic
  data/                               Local feature caches (not distributed)
docs/reproduction.md                   Original CRL reproduction guide
research/                             V8.0 method, selection, reports and materials
experiment_results/
  baseline/                           Original 20-seed reproduction
  diagnostics/                        Cards Suits diagnostic
  improvement/v8_0/                   Frozen main records and historical studies
  experiments/                        Final supplementary controls and analyses
  leader_acceptance/                  Independent V3 and V8 verification records
requirements-baseline.txt              Baseline dependency list
```

Key documents:

- [Algorithm method (Chinese)](research/V8_METHOD_ZH.md) and [method (English)](research/V8_METHOD_EN.md)
- [Final algorithm report](research/V8_FINAL_REPORT.md), [selection history](research/V8_SELECTION.md), [known issues](research/V8_KNOWN_ISSUES.md)
- [Historical experiment archive index](experiment_results/improvement/v8_0/history/INDEX.md)
- [Supplementary experiment report and table index](experiment_results/experiments/v8_report/README.md)
- [Independent verification archive](experiment_results/leader_acceptance/README.md)

Accepted checkpoints:

| Commit | Role |
|---|---|
| `98253d2` | Original baseline reproduction |
| `b79f02c` | Frozen V8.0 algorithm |
| `ab03134` | Algorithm handoff and documentation |
| `a17e7f7` | Corrected final supplementary controls and analysis |
| `b93f556` | Diagnostic study integrated into the final branch |
| `b4045ae` | Independent verification records integrated into the final branch |

The leader's independent V8.0 evaluation covers 432 records and 36 summary configurations. The same cache and split hashes, dimensions and cluster counts were checked against the developer run. The archive also preserves 48 historical V3 verification files. These are reproducibility evidence, not extra observations to pool into the main metrics.

## 10. Limitations and research integrity

- The evaluation is limited to two datasets, six criteria and one CLIP backbone. The independent rerun uses the same caches and split; it is not an external dataset test.
- Calibration fits do not use class labels, but historical algorithm and hyperparameter selection did use downstream feedback. Overlapping splits cannot remove this selection bias.
- Performance gains are means under the reported protocol, not proof of statistical significance or equivalence. Five random-text uncalibrated Cards Number few-shot runs reached the logistic regression iteration limit (four 1-shot and one 10-shot); their original results and warnings are retained.
- The anchored basis has not established a stable independent advantage over same-budget uncentered PCA. Classical projection and whitening are adapted to CRL here, not claimed as newly invented mathematical operations.
- Results from the superseded `cf594b0` and `bf7bfd6` control versions are historical only. Use the corrected `a17e7f7` tables; see the archive and Git history for previous protocols.
- Environment-specific speedups are not guarantees of latency, memory reduction or end-to-end performance on other hardware. Clean-environment installation and full external reproducibility remain to be validated.

## 11. Acknowledgments and citation

We thank the authors of the original CRL paper and the maintainers of OpenAI CLIP and the datasets. The original implementation is [XLearning-SCU/2025-NeurIPS-CRL](https://github.com/XLearning-SCU/2025-NeurIPS-CRL); the upstream README and retrieval descriptions can be viewed there. The original citation is retained below. Respect the upstream code, model and dataset terms; this README does not grant additional licenses for third-party material.

```bibtex
@article{liu2025conditional,
  title={Conditional Representation Learning for Customized Tasks},
  author={Liu, Honglin and Sun, Chao and Hu, Peng and Li, Yunfan and Peng, Xi},
  journal={arXiv preprint arXiv:2510.04564},
  year={2025}
}
```

When referencing this course extension, identify the SBO-CRL repository and the exact commit or published release used, in addition to citing the original CRL paper.
