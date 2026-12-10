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
  - [3.6 Action recognition](#36-action-recognition)
- [4 Supported inference-oriented schedulers](#4-supported-inference-oriented-schedulers)
  - [4.1 Method introduction](#41-method-introduction)
  - [4.2 Method usage](#42-method-usage)
- [5 Supported retraining-oriented schedulers](#5-supported-retraining-oriented-schedulers)
  - [5.1 Method introduction](#51-method-introduction)
  - [5.2 Method usage](#52-method-usage)
- [6 Other supported schedulers](#6-other-supported-schedulers)
  - [6.1 Method introduction](#61-method-introduction)
  - [6.2 Method usage](#62-method-usage)
- [7 Experiments](#7-experiments)
  - [7.1 Continuous domain adaptation (Figure 7)](#71-continuous-domain-adaptation-figure-7)
  - [7.2 Memory footprint (Figure 8)](#72-memory-footprint-figure-8)
  - [7.3 Accuracy predictor (Figure 9)](#73-accuracy-predictor-figure-9)
  - [7.4 Knowledge transfer granularity (Figure 10)](#74-knowledge-transfer-granularity-figure-10)
  - [7.5 Ablations and runtime overhead (Figure 11)](#75-ablations-and-runtime-overhead-figure-11)
  - [7.6 Tied versus independent densities (Figure 12)](#76-tied-versus-independent-densities-figure-12)
  - [7.7 Energy consumption](#77-energy-consumption)
- [8 Citation](#8-citation)

## 1 Introduction

DifferScaler is a lightweight, block-grained model scaling system for mixed inference and retraining jobs under continuous domain adaptation at the edge. It constructs different network architectures for an application's inference and retraining models, transfers the knowledge learned during retraining back to the inference model through per-block neuron indexes, predicts accuracy under block-density and retraining-iteration configurations, and schedules co-running jobs to maximize accuracy under latency, memory, and GPU constraints. It improves accuracy by up to 24.4%, reduces memory footprint by 23.5%, and reduces energy consumption by 26.7%.

Supported applications and models:

**Image classification**

- [ResNet-18](https://arxiv.org/abs/1512.03385) **(paper)**: an 18-layer residual network. Its residual connections alleviate the degradation problem of deep networks, and batch normalization stabilizes training; its small size makes it a common backbone for edge vision. DifferScaler uses it as the image-classification workload in the mixed scenarios.
- [ViT](https://arxiv.org/abs/2010.11929) **(paper)**: the Vision Transformer splits an image into patches and processes them as a token sequence with self-attention. It captures global spatial dependencies and serves as the image-classification workload in DifferScaler's single-shift scenarios.
- [MobileNetV2](https://arxiv.org/abs/1801.04381): a lightweight convolutional network built on depthwise separable convolutions and inverted residual blocks. It trades a small amount of accuracy for low latency and memory, making it suitable for edge deployment.
- [VGG-16](https://arxiv.org/abs/1409.1556): a 16-layer convolutional network composed of stacked 3×3 convolutions and pooling layers. It provides a simple, widely used deep CNN baseline.
- [ConvNeXt-B](https://arxiv.org/abs/2201.03545): a pure convolutional network modernized with Transformer-inspired design choices. It offers competitive accuracy and efficiency without self-attention.
- [InternImage-T](https://arxiv.org/abs/2211.05778): a vision backbone built on deformable convolutions, giving it a large effective receptive field. It serves as a general image-classification backbone.
- [DINOv2-S](https://arxiv.org/abs/2304.07193): a self-supervised Vision Transformer that learns general-purpose visual features without labels. Its features transfer well to downstream classification tasks.
- [CLIP ViT-B/32](https://arxiv.org/abs/2103.00020): a vision encoder pre-trained with contrastive image-text supervision. It provides strong zero-shot and transferable visual representations.

**Object detection**

- [YOLOS](https://arxiv.org/abs/2106.00666) **(paper)**: a Vision Transformer adapted to object detection. It treats detection as a sequence-prediction problem with a ViT backbone and object-detection heads, and serves as the detection workload in DifferScaler's mixed scenario.
- [Faster R-CNN](https://arxiv.org/abs/1506.01497): a two-stage detector that first generates region proposals with a Region Proposal Network and then classifies and refines them.
- [DETR](https://arxiv.org/abs/2005.12872): an end-to-end transformer detector that predicts a set of objects with bipartite matching, removing hand-designed components such as non-maximum suppression.

**Semantic segmentation**

- [DeepLabV3](https://arxiv.org/abs/1706.05587) **(paper)**: a semantic segmentation network that uses atrous (dilated) convolutions and atrous spatial pyramid pooling (ASPP) to capture multi-scale context. It serves as the segmentation workload in DifferScaler's mixed scenario.
- [FCN](https://arxiv.org/abs/1411.4038): a fully convolutional network that replaces fully connected layers with convolutions to produce dense per-pixel predictions.

**Text classification**

- [RoBERTa](https://arxiv.org/abs/1907.11692) **(paper)**: a robustly optimized BERT-style Transformer encoder. It is pre-trained on large text corpora and fine-tuned for sentiment classification, and serves as the NLP workload in DifferScaler's single-shift and mixed scenarios.
- [LSTM](https://www.bioinf.jku.at/publications/older/2604.pdf): a recurrent network with input, forget, and output gates. The gates let it retain long-range dependencies in text sequences.
- [RNN](https://arxiv.org/abs/1409.2329): a basic recurrent network that processes a text sequence one token at a time while maintaining a hidden state.
- [BERT](https://arxiv.org/abs/1810.04805): a bidirectional Transformer encoder pre-trained with masked-language modeling and next-sentence prediction.
- [GPT-2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf): an autoregressive Transformer language model. It is used here as a text encoder for classification.
- [SmolLM2-135M](https://arxiv.org/abs/2502.02737): a compact language model designed for efficient on-device and edge deployment.
- [Qwen2.5-0.5B](https://arxiv.org/abs/2412.15115): a small multilingual language model from the Qwen2.5 family.

**Visual question answering**

- [ViLT](https://arxiv.org/abs/2102.03334) **(paper)**: a vision-and-language Transformer that jointly encodes image patches and question tokens without convolution or region supervision. It predicts an answer class from the fused representation and serves as the multimodal workload in DifferScaler's single-shift and mixed scenarios.

**Action recognition**

- [TSN](https://arxiv.org/abs/1608.00859): a temporal segment network that samples sparse frames from a video and aggregates their predictions.
- [TRN](https://arxiv.org/abs/1711.08496): a temporal relational network that models pairwise and higher-order relations between frames for action recognition.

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

`&#9745;` means the model is evaluated in the paper; `—` means it is a repository extension. The `Data drift` column lists the source→target sequence for paper models and the online domains used by repository-extension models.

### 3.1 Image classification

| In paper | Model Name                                                  | Data drift | Script |
|---|-------------------------------------------------------------|---|---|
| &#9745; | [ViT (ICLR'2021)](https://arxiv.org/abs/2010.11929)         | [Caltech-256](https://data.caltech.edu/records/nyy15-4j048) → [DomainNet](http://ai.bu.edu/M3SDA/) → [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) | [vit.py](EdgeScheduler/examples/experiments/image_classification/vit.py) |
| &#9745; | [ResNet-18 (CVPR'2016)](https://arxiv.org/abs/1512.03385)   | [Caltech-256](https://data.caltech.edu/records/nyy15-4j048) → [DomainNet](http://ai.bu.edu/M3SDA/) → [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) | [resnet18.py](EdgeScheduler/examples/experiments/image_classification/resnet18.py) |
| — | [MobileNetV2 (CVPR'2018)](https://arxiv.org/abs/1801.04381) | [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) → [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html), [STL-10](https://cs.stanford.edu/~acoates/stl10/), [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), [Imagenette](https://github.com/fastai/imagenette) | [mobilenetv2.py](EdgeScheduler/examples/experiments/image_classification/mobilenetv2.py) |
| — | [VGG-16 (ICLR'2015)](https://arxiv.org/abs/1409.1556)       | [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) → [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), [Cityscapes](https://www.cityscapes-dataset.com/), [Imagenette](https://github.com/fastai/imagenette), [COCO2017](https://cocodataset.org/), [STL-10](https://cs.stanford.edu/~acoates/stl10/), [GTA5](https://download.visinf.tu-darmstadt.de/data/from_games/) | [vgg16.py](EdgeScheduler/examples/experiments/image_classification/vgg16.py) |
| — | [ConvNeXt (CVPR'2022)](https://arxiv.org/abs/2201.03545)    | [Caltech-256](https://data.caltech.edu/records/nyy15-4j048) → [DomainNet](http://ai.bu.edu/M3SDA/) → [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) | [convnext.py](EdgeScheduler/examples/experiments/image_classification/convnext.py) |
| — | [InternImage (CVPR'2023)](https://arxiv.org/abs/2211.05778) | [STL-10](https://cs.stanford.edu/~acoates/stl10/), [Cityscapes](https://www.cityscapes-dataset.com/), [COCO2017](https://cocodataset.org/), [GTA5](https://download.visinf.tu-darmstadt.de/data/from_games/), [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html), [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), [Imagenette](https://github.com/fastai/imagenette), [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) | [internimage.py](EdgeScheduler/examples/experiments/image_classification/internimage.py) |
| — | [DINOv2 (TMLR'2024)](https://arxiv.org/abs/2304.07193)      | [Caltech-256](https://data.caltech.edu/records/nyy15-4j048) → [DomainNet](http://ai.bu.edu/M3SDA/) → [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) | [dinov2.py](EdgeScheduler/examples/experiments/image_classification/dinov2.py) |
| — | [CLIP-ViT (ICML'2021)](https://arxiv.org/abs/2103.00020)    | [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) → [Cityscapes](https://www.cityscapes-dataset.com/), [GTA5](https://download.visinf.tu-darmstadt.de/data/from_games/), [STL-10](https://cs.stanford.edu/~acoates/stl10/), [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), [Imagenette](https://github.com/fastai/imagenette), [COCO2017](https://cocodataset.org/), [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) | [clip.py](EdgeScheduler/examples/experiments/image_classification/clip.py) |

### 3.2 Object detection

| In paper | Model Name | Data drift | Script |
|---|---|---|---|
| &#9745; | [YOLOS (NeurIPS'2021)](https://arxiv.org/abs/2106.00666) | [PASCAL VOC 2012](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/) → [COCO2014](https://cocodataset.org/) | [yolos.py](EdgeScheduler/examples/experiments/object_detection/yolos.py) |
| — | [Faster R-CNN (NIPS'2015)](https://arxiv.org/abs/1506.01497) | [PASCAL VOC 2012](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/) → [COCO2014](https://cocodataset.org/) | [faster_rcnn.py](EdgeScheduler/examples/experiments/object_detection/faster_rcnn.py) |
| — | [DETR (ECCV'2020)](https://arxiv.org/abs/2005.12872) | [COCO2014](https://cocodataset.org/) | [app_impl.py](EdgeScheduler/examples/experiments/app_impl.py) (DemoApplication_DETR) |

### 3.3 Semantic segmentation

| In paper | Model Name | Data drift | Script |
|---|---|---|---|
| &#9745; | [DeepLabV3 (arXiv'2017)](https://arxiv.org/abs/1706.05587) | [PASCAL VOC 2012](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/) → [Cityscapes](https://www.cityscapes-dataset.com/) → [GTA5](https://download.visinf.tu-darmstadt.de/data/from_games/) → [BaiduPerson](https://github.com/search?q=BaiduPerson&type=repositories) | [deeplabv3.py](EdgeScheduler/examples/experiments/semantic_segmentation/deeplabv3.py) |
| — | [FCN (CVPR'2015)](https://arxiv.org/abs/1411.4038) | [PASCAL VOC 2012](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/) → [GTA5](https://download.visinf.tu-darmstadt.de/data/from_games/) → [Cityscapes](https://www.cityscapes-dataset.com/) → [BaiduPerson](https://github.com/search?q=BaiduPerson&type=repositories) | [fcn.py](EdgeScheduler/examples/experiments/semantic_segmentation/fcn.py) |

### 3.4 Text classification

| In paper | Model Name | Data drift | Script |
|---|---|---|---|
| &#9745; | [RoBERTa (arXiv'2019)](https://arxiv.org/abs/1907.11692) | [IMDB](https://huggingface.co/datasets/stanfordnlp/imdb) → [SST-2](https://huggingface.co/datasets/glue/viewer/sst2) → [Yelp](https://www.yelp.com/dataset) | [roberta.py](EdgeScheduler/examples/experiments/text_classification/roberta.py) |
| — | [LSTM](https://www.bioinf.jku.at/publications/older/2604.pdf) | [IMDB](https://huggingface.co/datasets/stanfordnlp/imdb) → [SST-2](https://huggingface.co/datasets/glue/viewer/sst2) → [AGNews](https://huggingface.co/datasets/fancyzhx/ag_news) | [lstm.py](EdgeScheduler/examples/experiments/text_classification/lstm.py) |
| — | [RNN](https://arxiv.org/abs/1409.2329) | [IMDB](https://huggingface.co/datasets/stanfordnlp/imdb) → [SST-2](https://huggingface.co/datasets/glue/viewer/sst2) → [AGNews](https://huggingface.co/datasets/fancyzhx/ag_news) | [rnn.py](EdgeScheduler/examples/experiments/text_classification/rnn.py) |
| — | [BERT (NAACL'2019)](https://arxiv.org/abs/1810.04805) | [IMDB](https://huggingface.co/datasets/stanfordnlp/imdb) → [SST-2](https://huggingface.co/datasets/glue/viewer/sst2) → [AGNews](https://huggingface.co/datasets/fancyzhx/ag_news) | [bert.py](EdgeScheduler/examples/experiments/text_classification/bert.py) |
| — | [GPT-2 (OpenAI'2019)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) | [AGNews](https://huggingface.co/datasets/fancyzhx/ag_news) → [IMDB](https://huggingface.co/datasets/stanfordnlp/imdb) → [SST-2](https://huggingface.co/datasets/glue/viewer/sst2) | [gpt2.py](EdgeScheduler/examples/experiments/text_classification/gpt2.py) |
| — | [SmolLM2-135M (arXiv'2025)](https://arxiv.org/abs/2502.02737) | [IMDB](https://huggingface.co/datasets/stanfordnlp/imdb) → [SST-2](https://huggingface.co/datasets/glue/viewer/sst2) → [Yelp](https://www.yelp.com/dataset) | [smollm2.py](EdgeScheduler/examples/experiments/text_classification/smollm2.py) |
| — | [Qwen2.5-0.5B (arXiv'2024)](https://arxiv.org/abs/2412.15115) | [SST-2](https://huggingface.co/datasets/glue/viewer/sst2) → [IMDB](https://huggingface.co/datasets/stanfordnlp/imdb) → [Yelp](https://www.yelp.com/dataset) | [qwen25.py](EdgeScheduler/examples/experiments/text_classification/qwen25.py) |

### 3.5 Visual question answering

| In paper | Model Name | Data drift | Script |
|---|---|---|---|
| &#9745; | [ViLT (ICML'2021)](https://arxiv.org/abs/2102.03334) | [VQAv2](https://visualqa.org/) (1k / C / 2k) | [vilt.py](EdgeScheduler/examples/experiments/visual_question_answering/vilt.py) |

### 3.6 Action recognition

| In paper | Model Name | Data drift | Script |
|---|---|---|---|
| — | [TSN (ECCV'2016)](https://arxiv.org/abs/1608.00859) | [HMDB51](https://serre.lab.brown.edu/hmdb51.html) → [UCF101](https://www.crcv.ucf.edu/data/UCF101.php) → [IXMAS](https://www.epfl.ch/labs/cvlab/research/research-imaging/ixmas/) | [tsn.py](EdgeScheduler/examples/experiments/action_recognition/tsn.py) |
| — | [TRN (ECCV'2018)](https://arxiv.org/abs/1711.08496) | [HMDB51](https://serre.lab.brown.edu/hmdb51.html) → [UCF101](https://www.crcv.ucf.edu/data/UCF101.php) → [IXMAS](https://www.epfl.ch/labs/cvlab/research/research-imaging/ixmas/) | [trn.py](EdgeScheduler/examples/experiments/action_recognition/trn.py) |

## 4 Supported inference-oriented schedulers

### 4.1 Method introduction

| In paper | Scheduler | Description | Paper |
|---|---|---|---|
| &#9745; | AdaInf | Splits GPU time between incremental inference and retraining to meet SLOs. | [SIGCOMM'23](https://doi.org/10.1145/3603269.3604830) |
| &#9745; | FlexNN | Plans tensor slicing, loading, and computing to fit inference jobs into a memory budget. | [MobiCom'24](https://doi.org/10.1145/3636534.3649391) |
| &#9745; | Pantheon | Enables fine-grained preemption among inference jobs. | [MobiSys'24](https://doi.org/10.1145/3643832.3661878) |
| &#9745; | ACBatch | Combines temporal adaptive batching with spatial task steering. | [INFOCOM'25](https://doi.org/10.1109/INFOCOM55648.2025.11044583) |
| &#9745; | MMSL | Schedules inference jobs in multi-tier edge networks through model partitioning. | [INFOCOM'25](https://ieeexplore.ieee.org/document/11044698) |
| &#9745; | PSA | Minimizes energy for accuracy-aware cooperative inference by selecting branches. | [INFOCOM WS'25](https://doi.org/10.1109/INFOCOMWKSHPS65812.2025.11152853) |
| &#9745; | ORRIC | Allocates resources online across co-located inference and retraining jobs. | [INFOCOM'24](https://arxiv.org/abs/2405.16029) |
| &#9745; | LegoDNN | Prepares blocks of different sizes offline and assembles them at runtime. | [MobiCom'21](https://doi.org/10.1145/3447993.3483249) |
| &#9745; | NestDNN | Builds nested models for multi-tenant inference. | [MobiCom'18](https://doi.org/10.1145/3241539.3241559) |
| &#9745; | OFA | Trains one once-for-all network and specializes subnetworks for deployment constraints. | [ICLR'20](https://arxiv.org/abs/1908.09791) |
| &#9745; | Slimmable | Pre-trains a network with switchable widths for runtime accuracy-efficiency tradeoffs. | [ICLR'19](https://arxiv.org/abs/1812.08928) |

### 4.2 Method usage

```bash
python EdgeScheduler/examples/experiments/drift/sudden.py --scheduler adainf
python EdgeScheduler/examples/experiments/drift/sudden.py --scheduler legodnn
python EdgeScheduler/examples/experiments/drift/sudden.py --scheduler slimmable
```

Use `--scheduler <name>` with any scheduler name from the table above.

## 5 Supported retraining-oriented schedulers

### 5.1 Method introduction

| In paper | Scheduler | Description | Paper |
|---|---|---|---|
| &#9745; | AdaEvo | Schedules asynchronous retraining jobs across mobile devices to maximize QoE. | [TMC'25](https://arxiv.org/abs/2309.15500) |
| &#9745; | EdgeTA | Performs neuron-grained scaling and scheduling for foundation-model retraining. | [TMC'25](https://doi.org/10.1109/TMC.2024.3504859) |
| &#9745; | SRS | Embeds retraining tasks into a DAG and schedules them for accuracy-time tradeoffs. | [INFOCOM'25](https://doi.org/10.1109/INFOCOM55648.2025.11044490) |
| &#9745; | Ekya | Uses a micro-profiler to prioritize which models to retrain. | [NSDI'22](https://www.usenix.org/conference/nsdi22/presentation/bhardwaj) |
| &#9745; | ElasticTrainer | Elastically selects trainable tensors at runtime to speed up on-device training. | [MobiSys'23](https://doi.org/10.1145/3581791.3596852) |

### 5.2 Method usage

```bash
python EdgeScheduler/examples/experiments/drift/sudden.py --scheduler adaevo
python EdgeScheduler/examples/experiments/drift/sudden.py --scheduler ekya
python EdgeScheduler/examples/experiments/drift/sudden.py --scheduler elastictrainer
```

Use `--scheduler <name>` with any scheduler name from the table above.

## 6 Other supported schedulers

The repository also implements the following schedulers. They are not evaluated in the paper.

### 6.1 Method introduction

| In paper | Scheduler | Description | Paper |
|---|---|---|---|
| — | Uniform | Distributes GPU time evenly across running jobs. | — |
| — | Band | Chooses block densities and window shares under an inference SLO. | [MobiSys'22](https://doi.org/10.1145/3498361.3538948) |
| — | CoDL | Runs CPU-GPU cooperative inference by offloading part of the model to the CPU. | [MobiSys'22](https://doi.org/10.1145/3498361.3538932) |
| — | Corun | Runs inference and continuous training concurrently. | [Sensors'24](https://doi.org/10.3390/s24165262) |
| — | EdgeNN | Schedules edge DNN inference with resource-aware allocation. | [ICDE'23](https://ieeexplore.ieee.org/document/10184528) |
| — | EdgeOL | Supports in-situ online learning on edge devices. | [arXiv'24](https://arxiv.org/abs/2401.16694) |
| — | EOMU | Uses a teacher model and low-confidence sample selection during retraining. | [MM'23](https://arxiv.org/abs/2308.16413) |
| — | GCAPS | Performs priority-based real-time GPU scheduling with response-time analysis. | [ECRTS'24](https://doi.org/10.4230/LIPIcs.ECRTS.2024.11) |
| — | MDDS | Jointly optimizes model partitioning and scheduling through fixed-point iteration. | [IoT J'25](https://doi.org/10.1109/JIOT.2025.3591531) |
| — | OctoPinf | Uses SLO-aware adaptive batching and GPU share allocation. | [PerCom'25](https://ieeexplore.ieee.org/abstract/document/11018743) |
| — | Octopus | Schedules multi-video streaming inference with accuracy awareness. | [Computer Networks'26](https://doi.org/10.1016/j.comnet.2025.111887) |
| — | OINC | Reserves resources for inference and schedules training with deadline awareness. | [IWQoS'24](https://doi.org/10.1109/IWQoS61813.2024.10682835) |
| — | OmniBoost | Estimates CNN throughput and uses MCTS to map jobs to devices. | [DAC'23](https://doi.org/10.1109/DAC56929.2023.10247989) |
| — | PipeSD | Adapts density with dual thresholds and tunes them via Bayesian optimization. | [ICML'26](https://arxiv.org/abs/2605.13319) |
| — | ReCL | Supports continuous learning and retraining on edge resources. | [NSDI'23](https://www.usenix.org/conference/nsdi23/presentation/khani) |
| — | SwiftSNNI | Overlaps preprocessing and online inference for secure neural network inference. | [ACM'25](https://dl.acm.org/doi/abs/10.1145/3777884.3797005) |
| — | TS-MITO | Schedules multi-DNN inference with latency-oriented resource allocation. | [INFOCOM'25](https://doi.org/10.1109/INFOCOM55648.2025.11044689) |

### 6.2 Method usage

```bash
python EdgeScheduler/examples/experiments/drift/sudden.py --scheduler uniform
python EdgeScheduler/examples/experiments/drift/sudden.py --scheduler band
python EdgeScheduler/examples/experiments/drift/sudden.py --scheduler gcaps
```

Use `--scheduler <name>` with any scheduler name from the table above.

## 7 Experiments

**Platforms**

| Platform | Configuration | Used for |
|---|---|---|
| Quadro RTX 8000 | 48 GB GPU memory | Offline training and the mixed 5-application scenario |
| Jetson AGX Xavier | 32 GB | Four single-shift scenarios, ablations, and energy measurement |
| Jetson Xavier NX | 16 GB | Mixed 2-application scenario |

**Metrics**

| Workload | Metric |
|---|---|
| Image classification | Top-1 accuracy |
| Object detection | mAP@0.5 |
| Semantic segmentation | mIoU |
| Text classification | Top-1 accuracy |
| Visual question answering | VQA score |

### 7.1 Continuous domain adaptation (Figure 7)

Each phase lasts 10 minutes. The paper considers five drift patterns:

- **Sudden**: the domain switches at phase boundaries, forming an A→B or A→B→C stream.
- **Gradual**: the target-domain severity rises linearly from 0 to `s` over four phases.
- **Incremental**: the target domain enters in four cumulative steps with ratios `s/4`, `s/2`, `3s/4`, and `s`.
- **Recurring**: the severity rises from 0 to `s` and falls back to 0, forming an A→B→A cycle.
- **Mixed**: a 90-minute run concatenates the four patterns, shortening each transition while keeping its severity and reversibility.

`OursScheduler` reads the per-model latency table `EdgeScheduler/examples/experiments/FBS_nets/latency_results.json`. If the file is missing, generate it with:

```bash
python EdgeScheduler/examples/experiments/FBS_nets/measure_latency.py --device cuda:0
```

Run the five drift scenarios:

```bash
python EdgeScheduler/examples/experiments/drift/sudden.py --scheduler ours
python EdgeScheduler/examples/experiments/drift/gradual.py --scheduler ours
python EdgeScheduler/examples/experiments/drift/incremental.py --scheduler ours
python EdgeScheduler/examples/experiments/drift/recurring.py --scheduler ours
python EdgeScheduler/examples/experiments/drift/mixed.py --scheduler ours
```

Use `--scheduler <name>` to repeat each scenario under a baseline. Plot the overview:

```bash
python EdgeScheduler/examples/experiments/draw_pics/combine_all_drift_full.py
```

<p align="center">
  <img src="./readme_imgs/paper_fig7_drift.png" alt="Continuous domain adaptation" width="100%">
</p>

DifferScaler improves average accuracy by 24.4% across the six scenarios.

### 7.2 Memory footprint (Figure 8)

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

### 7.3 Accuracy predictor (Figure 9)

The predictor is built offline in three steps.

**Step 1: Insert FBS and fine-tune.** DifferScaler inserts a [Feature Boosting and Suppression (FBS)](https://arxiv.org/abs/1810.05331) module into each compressible layer of the pre-trained model. FBS estimates per-channel importance from the layer input and applies a top-k mask; the model and the FBS predictors are then jointly fine-tuned on the source data.

```python
converter = FBSModelConverter(density=1.0, model_type='vit')
fbs_model = converter.convert_model(model)

trainer = FBSJointTrainer(model=fbs_model, train_loader=train_loader,
                          val_loader=val_loader, device='cuda',
                          num_classes=1000, model_type='vit', num_epochs=20)
trainer.train(epochs=20, save_dir='results/vit_fbs')
```

**Step 2: Generate scaling-law data points.** For each target domain, sample block densities and retraining iterations, extract the corresponding sub-model from the FBS model, retrain it, and record the accuracy.

```python
for densitys in sampled_densities:
    submodel = extractor.extract_submodel(fbs_model, sample, densitys, device, model_type='vit')
    retrain(submodel, num_iters=q)
    acc = evaluate(submodel, target_loader)
    data_points.append((densitys, q, acc))
```

**Step 3: Train the predictor.** The data points are split 80/20 by configuration. The predictor takes the densities, retraining iterations, feature statistics, and source-target distance, and regresses the coefficients of the unified scaling law.

```python
predictor = EdgeScalingLaw(feature_dim, model_type).to(device)
pred = predictor(densitys, iters, num_samples, dist, sm, sv, tm, tv)
loss = F.mse_loss(pred, target_coefficients)
loss.backward(); optimizer.step()
```

Run the pipeline and compose the figure:

```bash
python EdgeScheduler/schedulers/predictor/scaling_law/cnn/gen_scaling_law_data_points.py

pushd EdgeScheduler/schedulers/predictor/scaling_law/scaling_law_trial
python two_branch.py
popd

python make_merged_2x3.py
```

<p align="center">
  <img src="./readme_imgs/paper_fig9_predictor.png" alt="Accuracy predictor" width="100%">
</p>

The predictor reduces the mean absolute error by 56.97% compared with a cloud-pretrained scaling law.

### 7.4 Knowledge transfer granularity (Figure 10)

Generate the granularity data and plot the figure:

```bash
python EdgeScheduler/examples/experiments/draw_pics/5_evaluation/generate_kt_granularity_data.py
python EdgeScheduler/examples/experiments/draw_pics/5_evaluation/make_kt_granularity_fig.py
```

The figure reads `kt_granularity_data.jsonl`; `--data <path>` selects another JSONL file.

<p align="center">
  <img src="./readme_imgs/paper_fig10_kt_granularity.png" alt="Knowledge transfer granularity" width="100%">
</p>

Block-grained transfer provides the best accuracy-resource tradeoff.

### 7.5 Ablations and runtime overhead (Figure 11)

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

The combined `λ=0.5` improves accuracy by 9.6%; the GA stays within 3.32% of the exhaustive optimum with a 5× speedup; the other three steps take 3.2–5.1% of the runtime.

### 7.6 Tied versus independent densities (Figure 12)

Set `TIED_DENSITIES = True` in `EdgeScheduler/schedulers/retraining/ours.py` for the tied run and `False` for the independent run. Then plot the comparison:

```bash
python EdgeScheduler/examples/experiments/ga_analysis/tied_vs_independent.py
python EdgeScheduler/examples/experiments/ga_analysis/plot_tied_vs_independent_5models.py
```

<p align="center">
  <img src="./readme_imgs/paper_fig12_tied.png" alt="Tied versus independent densities" width="60%">
</p>

Independent block densities improve accuracy by 10.9% on average.

### 7.7 Energy consumption

Run the drift scenarios under each scheduler. The drift runner records the GPU energy with NVML and writes `results/<scheduler>/<timestamp>/energy.json` when the scenario finishes. Set `ENERGY_GPU_INDICES=0,1` to restrict sampling to specific GPUs. Table V reports a 26.7% average reduction.

## 8 Citation

This section contains only the citations of the 16 baselines evaluated in the paper. Repository-only schedulers are not included.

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
  year      = {2018},
  doi       = {10.1145/3241539.3241559}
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
  year      = {2023},
  doi       = {10.1145/3581791.3596852}
}
```
