# DifferScaler

<p align="center">
  <img src="./readme_imgs/paper_fig3_architecture.png" alt="DifferScaler architecture" width="100%">
</p>

## Table of contents

- [1 Introduction](#1-introduction)
- [2 How to get started](#2-how-to-get-started)
  - [2.1 Setup](#21-setup)
  - [2.2 Usage](#22-usage)
- [3 Supported models and datasets in different applications](#3-supported-models-and-datasets-in-different-applications)
  - [3.1 Image classification](#31-image-classification)
  - [3.2 Object detection](#32-object-detection)
  - [3.3 Semantic segmentation](#33-semantic-segmentation)
  - [3.4 Text classification](#34-text-classification)
  - [3.5 Visual question answering](#35-visual-question-answering)
- [4 Supported inference-oriented schedulers](#4-supported-inference-oriented-schedulers)
  - [4.1 Method introduction](#41-method-introduction)
  - [4.2 Method usage](#42-method-usage)
- [5 Supported retraining-oriented schedulers](#5-supported-retraining-oriented-schedulers)
  - [5.1 Method introduction](#51-method-introduction)
  - [5.2 Method usage](#52-method-usage)
- [6 Experiments](#6-experiments)
  - [6.1 Continuous domain adaptation (Figure 7)](#61-continuous-domain-adaptation-figure-7)
  - [6.2 Memory footprint (Figure 8)](#62-memory-footprint-figure-8)
  - [6.3 Accuracy predictor (Figure 9)](#63-accuracy-predictor-figure-9)
  - [6.4 Knowledge transfer granularity (Figure 10)](#64-knowledge-transfer-granularity-figure-10)
  - [6.5 Ablations and runtime overhead (Figure 11)](#65-ablations-and-runtime-overhead-figure-11)
  - [6.6 Tied versus independent densities (Figure 12)](#66-tied-versus-independent-densities-figure-12)
  - [6.7 Energy consumption](#67-energy-consumption)
- [7 Citation](#7-citation)

## 1 Introduction

DifferScaler is a lightweight, block-grained model scaling system for mixed inference and retraining jobs under continuous domain adaptation at the edge. It constructs different network architectures for an application's inference and retraining models, transfers the knowledge learned during retraining back to the inference model through per-block neuron indexes, predicts accuracy under block-density and retraining-iteration configurations, and schedules co-running jobs to maximize accuracy under latency, memory, and GPU constraints. It improves accuracy by up to 24.4%, reduces memory footprint by 23.5%, and reduces energy consumption by 26.7%.

Supported applications and models:

**Image classification**

- [ResNet-18](https://arxiv.org/abs/1512.03385): an 18-layer residual network. Its residual connections alleviate the degradation problem of deep networks, and batch normalization stabilizes training; its small size makes it a common backbone for edge vision. DifferScaler uses it as the image-classification workload in the mixed scenarios.
- [ViT](https://arxiv.org/abs/2010.11929): the Vision Transformer splits an image into patches and processes them as a token sequence with self-attention. It captures global spatial dependencies and serves as the image-classification workload in DifferScaler's single-shift scenarios.

**Object detection**

- [YOLOS](https://arxiv.org/abs/2106.00666): a Vision Transformer adapted to object detection. It treats detection as a sequence-prediction problem with a ViT backbone and object-detection heads, and serves as the detection workload in DifferScaler's mixed scenario.

**Semantic segmentation**

- [DeepLabV3](https://arxiv.org/abs/1706.05587): a semantic segmentation network that uses atrous (dilated) convolutions and atrous spatial pyramid pooling (ASPP) to capture multi-scale context. It serves as the segmentation workload in DifferScaler's mixed scenario.

**Text classification**

- [RoBERTa](https://arxiv.org/abs/1907.11692): a robustly optimized BERT-style Transformer encoder. It is pre-trained on large text corpora and fine-tuned for sentiment classification, and serves as the NLP workload in DifferScaler's single-shift and mixed scenarios.

**Visual question answering**

- [ViLT](https://arxiv.org/abs/2102.03334): a vision-and-language Transformer that jointly encodes image patches and question tokens without convolution or region supervision. It predicts an answer class from the fused representation and serves as the multimodal workload in DifferScaler's single-shift and mixed scenarios.

## 2 How to get started

### 2.1 Setup

Create and activate a conda environment:

```bash
conda create -n DiffScaler python=3.8 -y
conda activate DiffScaler
```

Install PyTorch 1.9+ following the official instructions at [pytorch.org](https://pytorch.org/get-started/locally/):

<p align="center">
  <img src="./readme_imgs/pytorch_install.png" alt="PyTorch installation" width="80%">
</p>

Clone the repository and install the remaining dependencies:

```bash
git clone https://github.com/LINC-BIT/LegoScaler.git
cd LegoScaler
export PYTHONPATH=$PWD:$PYTHONPATH
pip install -r requirements.txt
```

Place the datasets under `EdgeScheduler/datasets/`, and set the `root` path in `EdgeScheduler/examples/experiments/data.py` and `EdgeScheduler/examples/experiments/app_impl.py` to the repository location.

### 2.2 Usage

Run a drift scenario with a selected scheduler:

```bash
python EdgeScheduler/examples/experiments/drift/sudden.py --scheduler ours
```

The five drift scenarios are `sudden.py`, `gradual.py`, `incremental.py`, `recurring.py`, and `mixed.py`.

| Parameter | Meaning |
|---|---|
| `--scheduler` | Scheduler to use; `ours` (DifferScaler) by default |
| `--window-size` | Scheduling window in seconds; default `10` |
| `DRIFT_PHASE_LEN` | Duration of one drift phase in seconds; the paper uses `600` |
| `DRIFT_N_DOMAINS` | Number of domains; `2` for A→B, `3` for A→B→C |
| `DRIFT_SEVERITY` | Fraction of target-domain samples |
| `DRIFT_K` | Number of cumulative steps in the incremental scenario |
| `DRIFT_W` | Transition window of the gradual scenario |
| `DRIFT_PHASES` | Number of phases in the gradual/recurring scenarios |

`DRIFT_*` values are set by the `configure(...)` call at the top of each scenario driver.

## 3 Supported models and datasets in different applications

### 3.1 Image classification

| Model Name | Data drift | Script |
|---|---|---|
| [ViT (ICLR'2021)](https://arxiv.org/abs/2010.11929) | [Caltech-256](https://data.caltech.edu/records/nyy15-4j048) → [DomainNet](http://ai.bu.edu/M3SDA/) → [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) | [vit.py](EdgeScheduler/examples/experiments/image_classification/vit.py) |
| [ResNet-18 (CVPR'2016)](https://arxiv.org/abs/1512.03385) | [Caltech-256](https://data.caltech.edu/records/nyy15-4j048) → [DomainNet](http://ai.bu.edu/M3SDA/) → [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) | [resnet18.py](EdgeScheduler/examples/experiments/image_classification/resnet18.py) |

### 3.2 Object detection

| Model Name | Data drift | Script |
|---|---|---|
| [YOLOS (NeurIPS'2021)](https://arxiv.org/abs/2106.00666) | [PASCAL VOC 2012](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/) → [COCO2014](https://cocodataset.org/) | [yolos.py](EdgeScheduler/examples/experiments/object_detection/yolos.py) |

### 3.3 Semantic segmentation

| Model Name | Data drift | Script |
|---|---|---|
| [DeepLabV3 (arXiv'2017)](https://arxiv.org/abs/1706.05587) | [PASCAL VOC 2012](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/) → [Cityscapes](https://www.cityscapes-dataset.com/) → [GTA5](https://download.visinf.tu-darmstadt.de/data/from_games/) → [BaiduPerson](https://github.com/search?q=BaiduPerson&type=repositories) | [deeplabv3.py](EdgeScheduler/examples/experiments/semantic_segmentation/deeplabv3.py) |

### 3.4 Text classification

| Model Name | Data drift | Script |
|---|---|---|
| [RoBERTa (arXiv'2019)](https://arxiv.org/abs/1907.11692) | [IMDB](https://huggingface.co/datasets/stanfordnlp/imdb) → [SST-2](https://huggingface.co/datasets/glue/viewer/sst2) → [Yelp](https://www.yelp.com/dataset) | [roberta.py](EdgeScheduler/examples/experiments/text_classification/roberta.py) |

### 3.5 Visual question answering

| Model Name | Data drift | Script |
|---|---|---|
| [ViLT (ICML'2021)](https://arxiv.org/abs/2102.03334) | [VQAv2](https://visualqa.org/) (1k / C / 2k) | [vilt.py](EdgeScheduler/examples/experiments/visual_question_answering/vilt.py) |

## 4 Supported inference-oriented schedulers

### 4.1 Method introduction

| Scheduler | Description | Paper |
|---|---|---|
| AdaInf | Splits GPU time between incremental inference and retraining to meet SLOs. | [SIGCOMM'23](https://doi.org/10.1145/3603269.3604830) |
| FlexNN | Plans tensor slicing, loading, and computing to fit inference jobs into a memory budget. | [MobiCom'24](https://doi.org/10.1145/3636534.3649391) |
| Pantheon | Enables fine-grained preemption among inference jobs. | [MobiSys'24](https://doi.org/10.1145/3643832.3661878) |
| ACBatch | Combines temporal adaptive batching with spatial task steering. | [INFOCOM'25](https://doi.org/10.1109/INFOCOM55648.2025.11044583) |
| MMSL | Schedules inference jobs in multi-tier edge networks through model partitioning. | [INFOCOM'25](https://ieeexplore.ieee.org/document/11044698) |
| PSA | Minimizes energy for accuracy-aware cooperative inference by selecting branches. | [INFOCOM WS'25](https://doi.org/10.1109/INFOCOMWKSHPS65812.2025.11152853) |
| ORRIC | Allocates resources online across co-located inference and retraining jobs. | [INFOCOM'24](https://arxiv.org/abs/2405.16029) |
| LegoDNN | Prepares blocks of different sizes offline and assembles them at runtime. | [MobiCom'21](https://doi.org/10.1145/3447993.3483249) |
| NestDNN | Builds nested models for multi-tenant inference. | [MobiCom'18](https://dl.acm.org/action/doSearch?AllField=NestDNN) |
| OFA | Trains one once-for-all network and specializes subnetworks for deployment constraints. | [ICLR'20](https://arxiv.org/abs/1908.09791) |
| Slimmable | Pre-trains a network with switchable widths for runtime accuracy-efficiency tradeoffs. | [ICLR'19](https://arxiv.org/abs/1812.08928) |

### 4.2 Method usage

```bash
python EdgeScheduler/examples/experiments/drift/sudden.py --scheduler adainf
python EdgeScheduler/examples/experiments/drift/sudden.py --scheduler flexnn
python EdgeScheduler/examples/experiments/drift/sudden.py --scheduler pantheon
python EdgeScheduler/examples/experiments/drift/sudden.py --scheduler acbatch
python EdgeScheduler/examples/experiments/drift/sudden.py --scheduler mmsl
python EdgeScheduler/examples/experiments/drift/sudden.py --scheduler psa
python EdgeScheduler/examples/experiments/drift/sudden.py --scheduler orric
python EdgeScheduler/examples/experiments/drift/sudden.py --scheduler legodnn
python EdgeScheduler/examples/experiments/drift/sudden.py --scheduler nestdnn
python EdgeScheduler/examples/experiments/drift/sudden.py --scheduler ofa
python EdgeScheduler/examples/experiments/drift/sudden.py --scheduler slimmable
```

## 5 Supported retraining-oriented schedulers

### 5.1 Method introduction

| Scheduler | Description | Paper |
|---|---|---|
| AdaEvo | Schedules asynchronous retraining jobs across mobile devices to maximize QoE. | [TMC'25](https://arxiv.org/abs/2309.15500) |
| EdgeTA | Performs neuron-grained scaling and scheduling for foundation-model retraining. | [TMC'25](https://doi.org/10.1109/TMC.2024.3504859) |
| SRS | Embeds retraining tasks into a DAG and schedules them for accuracy-time tradeoffs. | [INFOCOM'25](https://doi.org/10.1109/INFOCOM55648.2025.11044490) |
| Ekya | Uses a micro-profiler to prioritize which models to retrain. | [NSDI'22](https://www.usenix.org/conference/nsdi22/presentation/bhardwaj) |
| ElasticTrainer | Elastically selects trainable tensors at runtime to speed up on-device training. | [MobiSys'23](https://dl.acm.org/action/doSearch?AllField=ElasticTrainer) |

### 5.2 Method usage

```bash
python EdgeScheduler/examples/experiments/drift/sudden.py --scheduler adaevo
python EdgeScheduler/examples/experiments/drift/sudden.py --scheduler edge_ta
python EdgeScheduler/examples/experiments/drift/sudden.py --scheduler srs
python EdgeScheduler/examples/experiments/drift/sudden.py --scheduler ekya
python EdgeScheduler/examples/experiments/drift/sudden.py --scheduler elastictrainer
```

## 6 Experiments

### 6.1 Continuous domain adaptation (Figure 7)

Run the five drift scenarios:

```bash
python EdgeScheduler/examples/experiments/drift/sudden.py --scheduler ours
python EdgeScheduler/examples/experiments/drift/gradual.py --scheduler ours
python EdgeScheduler/examples/experiments/drift/incremental.py --scheduler ours
python EdgeScheduler/examples/experiments/drift/recurring.py --scheduler ours
python EdgeScheduler/examples/experiments/drift/mixed.py --scheduler ours
```

Use `--scheduler <name>` to repeat each scenario under a baseline. Plot the 2×3 overview:

```bash
python EdgeScheduler/examples/experiments/draw_pics/combine_all_drift_full.py
```

<p align="center">
  <img src="./readme_imgs/paper_fig7_drift.png" alt="Continuous domain adaptation" width="100%">
</p>

DifferScaler improves average accuracy by 24.4% across the six scenarios.

### 6.2 Memory footprint (Figure 8)

Run the online scheduling for ViT, RoBERTa, and ViLT, aggregate the memory records, and plot:

```bash
python EdgeScheduler/examples/experiments/image_classification/vit.py --scheduler ours
python EdgeScheduler/examples/experiments/text_classification/roberta.py --scheduler ours
python EdgeScheduler/examples/experiments/visual_question_answering/vilt.py --scheduler ours

python EdgeScheduler/examples/experiments/draw_pics/memory_from_logs.py --model vit
python EdgeScheduler/examples/experiments/draw_pics/memory_from_logs.py --model roberta
python EdgeScheduler/examples/experiments/draw_pics/memory_from_logs.py --model vilt
python EdgeScheduler/examples/experiments/draw_pics/combine_memory_three_models.py
```

Repeat the three demos with each baseline scheduler to obtain the comparison. The result is shown in the following figure.

<p align="center">
  <img src="./readme_imgs/paper_fig8_memory.png" alt="Memory footprint" width="100%">
</p>

DifferScaler reduces memory footprint by 23.5% on average.

### 6.3 Accuracy predictor (Figure 9)

Generate the scaling-law data points, train the predictor, and compose the figure:

```bash
python EdgeScheduler/schedulers/predictor/scaling_law/cnn/gen_scaling_law_data_points.py

cd EdgeScheduler/schedulers/predictor/scaling_law/scaling_law_trial
python two_branch.py
cd -

python make_merged_2x3.py
```

<p align="center">
  <img src="./readme_imgs/paper_fig9_predictor.png" alt="Accuracy predictor" width="100%">
</p>

The predictor reduces the mean absolute error by 56.97% compared with a cloud-pretrained scaling law.

### 6.4 Knowledge transfer granularity (Figure 10)

Generate the granularity data and plot the figure:

```bash
python EdgeScheduler/examples/experiments/draw_pics/5_evaluation/make_kt_granularity_fig.py
```

<p align="center">
  <img src="./readme_imgs/paper_fig10_kt_granularity.png" alt="Knowledge transfer granularity" width="100%">
</p>

Block-grained transfer provides the best accuracy-resource tradeoff.

### 6.5 Ablations and runtime overhead (Figure 11)

Run the λ ablation, the GA analysis, and the runtime breakdown:

```bash
python EdgeScheduler/examples/experiments/draw_pics/5_evaluation/plot_ablation.py
python EdgeScheduler/examples/experiments/ga_analysis/run_convergence.py
python EdgeScheduler/examples/experiments/ga_analysis/run_optimality_gap.py
python EdgeScheduler/examples/experiments/ga_analysis/plot_ga_analysis.py
python EdgeScheduler/examples/experiments/execution_time.py
```

<p align="center">
  <img src="./readme_imgs/paper_fig11_ablation.png" alt="Ablations and runtime overhead" width="100%">
</p>

### 6.6 Tied versus independent densities (Figure 12)

Set `TIED_DENSITIES = True` in `EdgeScheduler/schedulers/retraining/ours.py` for the tied run and `False` for the independent run. Then plot the comparison:

```bash
python EdgeScheduler/examples/experiments/ga_analysis/tied_vs_independent.py
python EdgeScheduler/examples/experiments/ga_analysis/plot_tied_vs_independent_5models.py
```

<p align="center">
  <img src="./readme_imgs/paper_fig12_tied.png" alt="Tied versus independent densities" width="90%">
</p>

Independent block densities improve accuracy by 10.9% on average.

### 6.7 Energy consumption

Run the drift scenarios under each scheduler. Energy consumption is recorded alongside the 600 s run and is obtained when the scenario finishes. Table V reports a 26.7% average reduction.



## 7 Citation

The citations of the baseline methods are listed below.

```bibtex
@inproceedings{shubha2023adainf,
  author    = {Shubha, Sudipta Saha and Shen, Haiying},
  title     = {{AdaInf}: Data Drift Adaptive Scheduling for Accurate and {SLO}-Guaranteed Multiple-Model Inference Serving at Edge Servers},
  booktitle = {Proceedings of the ACM SIGCOMM 2023 Conference},
  pages     = {473--485},
  year      = {2023},
  doi       = {10.1145/3603269.3604830}
}

@inproceedings{li2024flexnn,
  author    = {Li, Xiangyu and Li, Yuanchun and Li, Yuanzhe and Cao, Ting and Liu, Yunxin},
  title     = {{FlexNN}: Efficient and Adaptive {DNN} Inference on Memory-Constrained Edge Devices},
  booktitle = {Proceedings of the 30th Annual International Conference on Mobile Computing and Networking},
  pages     = {709--723},
  year      = {2024},
  doi       = {10.1145/3636534.3649391}
}

@inproceedings{han2024pantheon,
  author    = {Han, Lixiang and Zhou, Zimu and Li, Zhenjiang},
  title     = {{Pantheon}: Preemptible Multi-{DNN} Inference on Mobile Edge {GPU}s},
  booktitle = {Proceedings of the 22nd Annual International Conference on Mobile Systems, Applications and Services},
  pages     = {465--478},
  year      = {2024},
  doi       = {10.1145/3643832.3661878}
}

@inproceedings{yang2025acbatch,
  author    = {Yang, Ziming and Zheng, Zichuan and Deng, Liyou and Zhang, Shan and Wang, Zhiyuan and Luo, Hongbin},
  title     = {{ACBatch}: Adaptive and Cooperative Batching for Edge Inference},
  booktitle = {IEEE INFOCOM 2025 - IEEE Conference on Computer Communications},
  pages     = {1--10},
  year      = {2025},
  doi       = {10.1109/INFOCOM55648.2025.11044583}
}

@inproceedings{ma2025mmsl,
  author    = {Ma, M. and Gong, C. and Zeng, L. and Yang, Y.},
  title     = {Multi-Tier Multi-Node Scheduling of {LLM} for Collaborative {AI} Computing},
  booktitle = {IEEE INFOCOM 2025 - IEEE Conference on Computer Communications},
  pages     = {1--10},
  year      = {2025}
}

@inproceedings{jiang2025psa,
  author    = {Jiang, W. and Han, H. and Wang, Q. and Qian, L. and Wei, F. and Feng, G.},
  title     = {Energy-Efficient Resource Allocation for Accuracy-Aware Cooperative {DNN} Inference in {IoT}},
  booktitle = {IEEE INFOCOM 2025 - IEEE Conference on Computer Communications Workshops (INFOCOM WKSHPS)},
  pages     = {1--6},
  year      = {2025},
  doi       = {10.1109/INFOCOMWKSHPS65812.2025.11152853}
}

@inproceedings{cai2024orric,
  author    = {Cai, H. and Zhou, Z. and Huang, Q.},
  title     = {Online Resource Allocation for Edge Intelligence with Colocated Model Retraining and Inference},
  booktitle = {IEEE INFOCOM 2024 - IEEE Conference on Computer Communications},
  pages     = {1900--1909},
  year      = {2024}
}

@inproceedings{han2021legodnn,
  author    = {Han, Rui and Zhang, Qinglong and Liu, Chi Harold and Wang, Guoren and Tang, Jian and Chen, Lydia Y.},
  title     = {{LegoDNN}: Block-Grained Scaling of Deep Neural Networks for Mobile Vision},
  booktitle = {Proceedings of the 27th Annual International Conference on Mobile Computing and Networking},
  pages     = {406--419},
  year      = {2021},
  doi       = {10.1145/3447993.3483249}
}

@inproceedings{fang2018nestdnn,
  author    = {Fang, Biyi and Zeng, Xiao and Zhang, Mi},
  title     = {{NestDNN}: Resource-Aware Multi-Tenant On-Device Deep Learning for Continuous Mobile Vision},
  booktitle = {Proceedings of the 24th Annual International Conference on Mobile Computing and Networking},
  pages     = {115--127},
  year      = {2018}
}

@inproceedings{cai2020ofa,
  author    = {Cai, Han and Gan, Chuang and Wang, Tianzhe and Zhang, Zhekai and Han, Song},
  title     = {Once-for-All: Train One Network and Specialize It for Efficient Deployment},
  booktitle = {International Conference on Learning Representations},
  year      = {2020}
}

@inproceedings{yu2019slimmable,
  author    = {Yu, Jiahui and Yang, Linjie and Xu, Ning and Yang, Jianchao and Huang, Thomas},
  title     = {Slimmable Neural Networks},
  booktitle = {International Conference on Learning Representations},
  year      = {2019}
}

@article{wang2023adaevo,
  author    = {Wang, L. and Yu, Z. and Yu, H. and Liu, S. and Xie, Y. and Guo, B. and Liu, Y.},
  title     = {{AdaEvo}: Edge-Assisted Continuous and Timely {DNN} Model Evolution for Mobile Devices},
  journal   = {IEEE Transactions on Mobile Computing},
  volume    = {24},
  number    = {4},
  pages     = {2485--2503},
  year      = {2023}
}

@article{zhang2024edgeta,
  author    = {Zhang, Qinglong and Han, Rui and Liu, Chi Harold and Wang, Guoren and Guo, Song and Chen, Lydia Y.},
  title     = {{EdgeTA}: Neuron-Grained Scaling of Foundation Models in Edge-Side Retraining},
  journal   = {IEEE Transactions on Mobile Computing},
  volume    = {24},
  number    = {4},
  pages     = {2690--2707},
  year      = {2024},
  doi       = {10.1109/TMC.2024.3504859}
}

@inproceedings{zeng2025srs,
  author    = {Zeng, Yifan and Zhou, Ruiting and Jiao, Lei and Zhang, Renli},
  title     = {Online Scheduling of Edge Multiple-Model Inference with {DAG} Structure and Retraining},
  booktitle = {IEEE INFOCOM 2025 - IEEE Conference on Computer Communications},
  pages     = {1--10},
  year      = {2025},
  doi       = {10.1109/INFOCOM55648.2025.11044490}
}

@inproceedings{bhardwaj2022ekya,
  author    = {Bhardwaj, R. and Xia, Z. and Ananthanarayanan, G. and Jiang, J. and Shu, Y. and Karianakis, N. and Hsieh, K. and Bahl, P. and Stoica, I.},
  title     = {{Ekya}: Continuous Learning of Video Analytics Models on Edge Compute Servers},
  booktitle = {19th USENIX Symposium on Networked Systems Design and Implementation (NSDI 22)},
  pages     = {119--135},
  year      = {2022}
}

@inproceedings{huang2023elastictrainer,
  author    = {Huang, Kexin and Yang, Bo and Gao, Wei},
  title     = {{ElasticTrainer}: Speeding Up On-Device Training with Runtime Elastic Tensor Selection},
  booktitle = {Proceedings of the 21st Annual International Conference on Mobile Systems, Applications and Services},
  pages     = {56--69},
  year      = {2023}
}
```
