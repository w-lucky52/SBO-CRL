# SBO-CRL V8.1 复现指南

## 选择复现范围

| 目标 | 入口 | 核验对象 |
|---|---|---|
| 从逐种子记录生成表图 | [正式结果目录](../experiment_results/improvement/v8_1/README.md) | 10 张表、5 张图，无需特征缓存 |
| 独立复跑三种主方法 | [统一评测入口](../research/V8_1_PROTOCOL.md) 的 `--suite main` | 六条件合计 2,520 条记录 |
| 重跑含消融和随机对照的全套实验 | 同一入口的 `--suite all` | 六条件合计 24,360 条记录，已含主方法 |
| 核查原始 CLIP 和 CRL 基线 | 本页后半部分的历史脚本与日志 | [本地基线汇总](../experiment_results/baseline/baseline_summary.csv) |

V8.1 复用 V8.0 冻结算法。聚类使用完整样本池，少样本每类取 1、5 或 10 个训练样本，其余全部测试。传导式允许使用全池无标签特征，归纳式只在当前训练集上拟合跨样本统计量。两种模式共用抽样索引，分别报告。官方实现的对应设置见[协议核查](member2/09-原论文实验协议核查-V8.1.md)。原作者逐样本索引未提供。

## 从缓存运行 V8.1

从包含 V8.1 入口的仓库根目录开始，使用 Windows Anaconda Prompt。已有 crl 环境可直接激活。新环境先安装 Python 3.10 和兼容的 PyTorch，详见下方环境记录。测试与绘图需要额外依赖。`requirements-baseline.txt` 是历史基线的部分依赖清单，不能单独还原完整环境。

```cmd
conda activate crl
git rev-parse HEAD
python -m pip install numpy==1.26.4 scipy==1.13.1 scikit-learn==1.5.2 threadpoolctl pytest pytest-subtests matplotlib
python -m pip check
python -c "import sys,torch,numpy,scipy,sklearn; print(sys.version,torch.__version__,numpy.__version__,scipy.__version__,sklearn.__version__)"
cd "Clustering & Few-shot"
python -m pytest tests -q
```

正式评测与独立复现分别使用 Python 3.10.11、3.10.22。两者均记录 PyTorch 2.14.1+cu126、NumPy 1.26.4、SciPy 1.13.1 和 scikit-learn 1.5.2。特征提取使用 GPU，缓存评测在 CPU 上运行。详见[实验环境与复现过程](member1/README.md)。

在 `data/clevr4/` 下准备 color、shape、texture、count，在 `data/cards/` 下准备 number、suits。每个条件需同一次提取的 `<criterion>_image_embedding.npy`、`<criterion>_common_texts.npy`、`<criterion>_labels.txt`。图像特征与标签行序必须一致。可以在当前模块目录运行以下命令比对正式记录中的 18 个摘要。

```cmd
python -c "from pathlib import Path; import json; from response_selection import cache_hashes; root=Path('../experiment_results/improvement/v8_1'); keys=[(d,c) for d,cs in [('clevr4','color shape texture count'),('cards','number suits')] for c in cs.split()]; bad=[(d,c) for d,c in keys if cache_hashes(Path('data')/d,c)!=json.loads((root/d/c/'meta.json').read_text(encoding='utf-8-sig'))['cache_hashes']]; print('Mismatches:',bad); raise SystemExit(bool(bad))"
```

预期为 `Mismatches: []`。若摘要不同，先核查样本顺序、标签换行及编码环境。新提取的缓存应单独记录来源和摘要。文本基由本组依据官方描述词列表和提示模板，通过 `text_embedding.py` 与 CLIP 文本编码器生成。原始描述词生成阶段的 LLM 参数无法完整追溯。

接下来按[评测协议第 3 节](../research/V8_1_PROTOCOL.md)运行。使用已有缓存无需再次提取特征。缺少缓存时，可按下方历史指南生成，确认输出目录不会覆盖已有缓存。历史基线与 V8.1 同协议主对照分别归档，论文中的改进量以 V8.1 同模式配对差值为准。

---

# 原始 CRL 基线复现档案


## 1. 项目信息与复现范围

- 论文：Conditional Representation Learning for Customized Tasks（NeurIPS 2025）
- 官方仓库：https://github.com/XLearning-SCU/2025-NeurIPS-CRL
- 小组仓库：https://github.com/w-lucky52/SBO-CRL
- 复现分支：`baseline`
- 已完成：Clevr4-10k 四个条件（color、shape、texture、count）下 CLIP 与 CLIP+CRL 的聚类和 1/5/10-shot 分类实验，以及 Cards 的 Number 与 Suits 两个条件。
- 暂未复现：其他视觉语言模型及图像检索实验。

## 2. 已验证的本地实验环境

| 配置 | 实际版本或型号 |
|---|---|
| 操作系统 | Windows 11 |
| GPU | NVIDIA RTX 4060 Laptop GPU（8 GB） |
| Python | 3.10.22 |
| PyTorch | 2.14.1+cu126 |
| torchvision | 0.29.1+cu126 |
| PyTorch CUDA Runtime | 12.6 |
| CLIP | OpenAI CLIP ViT-B/32 |
| NumPy | 1.26.4 |
| scikit-learn | 1.5.2 |
| SciPy | 1.13.1 |
| 数据集 | Clevr4-10k（10531 个样本） |

以上为本地成功运行时记录的版本。尚未在其他电脑的全新环境中验证完整安装过程。

## 3. 环境安装

以下命令仅用于另建历史基线副本。已在 V8.1 工作区的读者请跳过克隆和检出步骤。

```cmd
git clone https://github.com/w-lucky52/SBO-CRL.git
cd SBO-CRL
git checkout --detach 98253d2
conda create -n crl python=3.10 -y
conda activate crl
```

### 3.1 安装 PyTorch 和 torchvision

对于兼容 CUDA 12.6 的 NVIDIA GPU，可尝试安装本地复现所使用的版本：

```cmd
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
```

上述版本的在线安装包可用性尚未重新核验。如果安装失败，请参考 https://pytorch.org/get-started/locally/ 选择与自己的 Python、显卡和驱动兼容的 PyTorch/torchvision 组合，并记录实际版本。仅使用缓存进行聚类与分类也可以采用 CPU 版本。

```cmd
python -c "import torch, torchvision; print(torch.__version__); print(torchvision.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

### 3.2 安装其余 Python 依赖

在仓库根目录执行：

```cmd
python -m pip install -r requirements-baseline.txt
```

该清单保留了本地环境的普通依赖版本，移除了本地路径形式的 CLIP 以及单独安装的 PyTorch、torchvision 和无关的 torchaudio。不同平台如遇到安装冲突，应记录调整后的版本。

### 3.3 安装 OpenAI CLIP

```cmd
python -m pip install git+https://github.com/openai/CLIP.git
```

如果 Git 克隆失败，可从 https://github.com/openai/CLIP/archive/refs/heads/main.zip 下载官方源码，解压后进入包含 `setup.py` 的目录，执行 `python -m pip install .`，然后返回小组仓库目录。本次复现使用了这一源码安装方式；未记录 CLIP 源码的精确提交哈希。

### 3.4 验证环境

```cmd
python -m pip check
python -c "import torch, torchvision, clip, numpy, sklearn, scipy, PIL, tqdm, munkres; print('All imports successful')"
python -c "import torch, clip; model, _ = clip.load('ViT-B/32', device='cuda:0' if torch.cuda.is_available() else 'cpu'); print('CLIP loaded')"
```

首次加载模型会下载权重。`torch.jit.load` 的 FutureWarning 在本次实验中没有阻止运行。

## 4. 数据集准备

数据集主页：https://www.robots.ox.ac.uk/~vgg/data/clevr4/

下载 Clevr4-10k 并解压到仓库外的目录。例如：

```text
C:\AI_Projects\CRL_Datasets\
  clevr_4_10k_v1\
    clevr_4_annots.json
    images\
```

`--data_path` 应指向 `clevr_4_10k_v1` 的上一级目录。以下示例使用 `C:\AI_Projects\CRL_Datasets`，其他成员需要替换为自己的路径。

## 5. 特征提取与实验运行

从仓库根目录进入实验模块：

```cmd
cd "Clustering & Few-shot"
```

### 5.1 图像及文本特征提取

以 color 为例：

```cmd
python image_embedding.py --gpu 0 --data_path "C:\AI_Projects\CRL_Datasets" --dataset clevr4 --criterion color
python text_embedding.py --gpu 0 --data_path "C:\AI_Projects\CRL_Datasets" --dataset clevr4 --criterion color
```

将 `--criterion` 分别替换为 `shape`、`texture`、`count` 即可生成其他条件的特征。单 GPU 环境使用 `--gpu 0`。生成文件位于 `data/clevr4/`。

### 5.2 聚类实验

```cmd
python -u sim_embedding.py --gpu 0 --dataset clevr4 --criterion color > color_clustering_baseline.log 2>&1
```

对四个条件分别运行；脚本对随机种子 0 至 19 计算结果并输出平均 NMI、ACC、ARI。

### 5.3 Few-shot 分类实验

```cmd
python -u linear_probe.py --gpu 0 --data_path "C:\AI_Projects\CRL_Datasets" --dataset clevr4 --criterion color --shots 10 > color_fewshot10_baseline.log 2>&1
```

也可在 Anaconda Prompt 中一次执行四条件、三种 shot 设置（交互式 CMD 使用单个 `%`）：

```cmd
for %c in (color shape texture count) do for %s in (1 5 10) do python -u linear_probe.py --gpu 0 --data_path "C:\AI_Projects\CRL_Datasets" --dataset clevr4 --criterion %c --shots %s > %c_fewshot%s_baseline.log 2>&1
findstr /C:"Origin Accuracy:" /C:"Sim Accuracy:" *fewshot*_baseline.log
```

每种设置使用 20 个随机种子，按类别抽取相应数量的训练样本，比较原始 CLIP 和 CRL 特征的逻辑回归分类准确率。重复运行可能覆盖同名日志。

## 6. 官方源码兼容性修复

原始 `linear_probe.py` 中有一个未定义且未使用的函数导入，基线复现时注释了该语句：

```python
# from sim_embedding import replace_with_iterative_removal
```

此修复没有改变原始 CRL 的特征计算、分类器或实验评价流程。

## 7. 本地复现结果

以下为本次实际运行的 20 次实验平均指标，单位为百分数（特征维度除外）。

| 条件 | 方法 | 维度 | NMI | 聚类 ACC | ARI | 1-shot | 5-shot | 10-shot |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Color | CLIP | 512 | 0.69 | 12.14 | 0.21 | 26.85 | 57.33 | 69.99 |
| Color | CLIP+CRL | 108 | 88.18 | 87.41 | 81.27 | 65.71 | 89.13 | 93.21 |
| Shape | CLIP | 512 | 74.59 | 74.35 | 65.18 | 58.17 | 83.17 | 89.48 |
| Shape | CLIP+CRL | 318 | 78.58 | 82.43 | 71.96 | 58.73 | 86.61 | 92.29 |
| Texture | CLIP | 512 | 1.14 | 13.15 | 0.43 | 17.45 | 29.40 | 36.31 |
| Texture | CLIP+CRL | 80 | 10.62 | 25.14 | 6.29 | 18.75 | 35.54 | 45.53 |
| Count | CLIP | 512 | 9.42 | 18.90 | 5.68 | 17.50 | 23.43 | 25.45 |
| Count | CLIP+CRL | 60 | 25.75 | 26.42 | 12.66 | 23.38 | 29.58 | 32.42 |

正式日志归档于 `experiment_results/baseline/clustering/` 和 `experiment_results/baseline/fewshot/`，结果汇总文件为 `experiment_results/baseline/baseline_summary.csv`。

## 8. 缓存特征与组内协作

每个条件对应三份缓存文件：`<criterion>_image_embedding.npy`、`<criterion>_common_texts.npy`、`<criterion>_labels.txt`。四个条件共 12 份文件，建议通过组内网盘共享，并放入实验模块的 `data/clevr4/` 下。

取得缓存后可以跳过图像和文本特征提取，直接运行聚类与分类实验。当前 `linear_probe.py` 仍会加载 CLIP 模型，因此运行原脚本进行分类时仍需安装 CLIP 并具备相应模型权重；独立实现的缓存评价程序可不加载模型。数据集、模型权重及大型特征缓存不直接提交 GitHub。

V8.1 评测记录独立保存。

## Cards 数据集补充复现

### 1. 数据集信息

- 数据集：Cards
- 图片数量：8029
- Number：13个类别
- Suits：4个类别
- 模型：CLIP ViT-B/32
- 实验随机种子：0～19

### 2. 数据集目录结构

```text
CRL_Datasets/
└── cards/
    ├── instance/
    ├── number/
    └── suits/
```

本实验仅使用 number 和 suits 目录。

### 3. 图像及文本特征提取

在 Clustering & Few-shot 目录下执行：

```cmd
for %c in (number suits) do python image_embedding.py --gpu 0 --data_path "C:\AI_Projects\CRL_Datasets" --dataset cards --criterion %c

for %c in (number suits) do python text_embedding.py --gpu 0 --data_path "C:\AI_Projects\CRL_Datasets" --dataset cards --criterion %c
```

数据集路径需要根据实际环境调整。

### 4. 聚类实验

```cmd
for %c in (number suits) do python -u sim_embedding.py --gpu 0 --dataset cards --criterion %c > %c_clustering_baseline.log 2>&1
```

### 5. Few-shot 分类实验

```cmd
for %c in (number suits) do for %s in (1 5 10) do python -u linear_probe.py --gpu 0 --data_path "C:\AI_Projects\CRL_Datasets" --dataset cards --criterion %c --shots %s > %c_fewshot%s_baseline.log 2>&1
```

### 6. 聚类实验结果

| Criterion | Method | Dimension | NMI (%) | ACC (%) | ARI (%) |
|---|---|---:|---:|---:|---:|
| Number | CLIP | 512 | 16.34 | 18.65 | 8.31 |
| Number | CLIP+CRL | 27 | 24.76 | 28.45 | 12.19 |
| Suits | CLIP | 512 | 16.44 | 43.63 | 12.87 |
| Suits | CLIP+CRL | 46 | 38.65 | 64.57 | 35.95 |

### 7. Few-shot 分类实验结果

| Criterion | Method | 1-shot (%) | 5-shot (%) | 10-shot (%) |
|---|---|---:|---:|---:|
| Number | CLIP | 20.63 | 33.75 | 41.85 |
| Number | CLIP+CRL | 17.67 | 44.52 | 51.10 |
| Suits | CLIP | 37.64 | 56.35 | 65.99 |
| Suits | CLIP+CRL | 37.12 | 67.18 | 72.65 |

### 8. 复现结论

已完成 Clevr4-10k 和 Cards 两个数据集、六个条件下
CLIP 与 CLIP+CRL 的聚类及 Few-shot 分类实验。

Cards 分类结果与原论文高度一致。
Suits 条件下的 CRL 聚类结果存在一定数值偏差，
具体原因尚未确定。

全部实验结果保存在 experiment_results/baseline/ 目录中，
包括24份原始日志和72项实验指标。

其他视觉语言模型及图像检索实验暂未复现。
