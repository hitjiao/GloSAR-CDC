# GloSAR-CDC: A Global-Scale Benchmark for Bi-Temporal SAR Change Detection and Captioning

**Jinqi Zhang et al.**[![arXiv](https://img.shields.io/badge/arXiv-2612.11056-b31b1b.svg)](https://arxiv.org/abs/2612.11056) [![Dataset](https://img.shields.io/badge/Dataset-Available-brightgreen.svg)](https://github.com/hitjiao/GloSAR-CDC/releases/download/GloSARCDCData/GloSAR-CDC.zip) [![HuggingFace](https://img.shields.io/badge/HuggingFace-Dataset-yellow.svg)](https://huggingface.co/datasets/jq1207/GloSAR-CDC)

</div>

If you find this repository useful for your research, please consider giving it a **⭐ Star**!

## Table of Contents

- [GloSAR-CDC Dataset](#glosar-cdc-dataset)
- [Model Architecture](#model-architecture)
- [Getting Started](#getting-started)
- [Citation](#citation)
---

## GloSAR-CDC Dataset

**Download:** [GloSAR-CDC Dataset (.zip)](https://github.com/hitjiao/GloSAR-CDC/releases/download/GloSARCDCData/GloSAR-CDC.zip) (**Available Now!**)

We also host the GloSAR-CDC dataset on Hugging Face Datasets for easy loading:
[https://huggingface.co/datasets/jq1207/GloSAR-CDC](https://huggingface.co/datasets/jq1207/GloSAR-CDC)

Existing SAR change detection (CD) datasets generally lack semantic descriptions, while most existing change captioning (CC) benchmarks are built upon optical imagery. To bridge this gap, we introduce **GloSAR-CDC**, a global-scale benchmark for bi-temporal SAR change detection and change captioning.

GloSAR-CDC comprises:

- **10,898** pairs of bi-temporal Sentinel-1 SAR images.
- **54,490** English change captions.
- Corresponding pixel-level change masks for change detection.
- Coverage across approximately **78 countries**, **329 change scenarios**, and **6 change categories**.

By integrating pixel-level change annotations with natural-language descriptions, GloSAR-CDC provides a comprehensive benchmark for investigating the interaction between visual change understanding and semantic change interpretation in SAR imagery.

<p align="center">
  <img src="https://github.com/user-attachments/assets/04440cb0-3b73-4765-9e21-2827909153ad" width="100%" alt="GloSAR-CDC dataset statistics"/>
</p>

**Dataset statistics and comparison with existing change captioning benchmarks.** (a) Distribution of the six change categories. (b) Number of change scenarios across the 15 most frequently represented countries and regions. (c) Relationship between change area and bounding-box area (square-root scale; color indicates sample density). (d) Word cloud of the change captions. (e) Caption-length distribution, with the red dashed line indicating the mean length (23.83 words). (f) Comparison of image pairs, captions, total words, average caption length, and vocabulary size.

<p align="center">
  <img src="https://github.com/user-attachments/assets/bd8b3e15-4338-484e-bb93-ee09ad049406" width="100%" alt="Representative examples of GloSAR-CDC"/>
</p>

**Representative samples from GloSAR-CDC**, including bi-temporal SAR images (T1 and T2), pixel-level change masks, and their corresponding natural-language captions.

---

## Model Architecture

Our model jointly addresses two complementary tasks:

- **Change Detection (CD):** 
- **Change Captioning (CC):** 

To facilitate effective cross-task collaboration, we introduce **BSSI (Bidirectional Semantic-Semantic Interaction)**, a module that enables bidirectional information exchange between the change detection and change captioning branches.

<p align="center">
  <img src="https://github.com/user-attachments/assets/ddf7b144-af1e-4ba1-8a64-e2ba6dc5ba44" width="100%" alt="Overview of the proposed model"/>
</p>


## Getting Started

### Environment Setup

**Step 1. Create and activate a Conda environment.**

```bash
conda create -n GloSAR_env python=3.9
conda activate GloSAR_env
```

**Step 2. Clone the repository.**

```bash
git clone https://github.com/hitjiao/GloSAR-CDC.git
cd GloSAR-CDC
```

**Step 3. Install PyTorch.**

Install the CUDA-enabled PyTorch build separately to ensure compatibility with your GPU environment.

```bash
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
```

**Step 4. Install the remaining dependencies.**

```bash
pip install -r requirements.txt
```

**Step 5. Download the pretrained backbone weights.**

Download [mit_b1.pth](https://github.com/hitjiao/GloSAR-CDC/releases/download/pretrained/mit_b1.pth)
from the [pretrained release](https://github.com/hitjiao/GloSAR-CDC/releases/tag/pretrained)
and place it under `model/pretrained/`:

model/pretrained/mit_b1.pth

This file is the ImageNet-pretrained MiT-B1 backbone used by `--network segformer-mit_b1`, and is required before training or evaluation.


### Dataset Preparation

**Step 1. Download the dataset.**

Download [GloSAR-CDC.zip](https://github.com/hitjiao/GloSAR-CDC/releases/download/GloSARCDCData/GloSAR-CDC.zip) and extract it to your desired data directory.

The dataset is organized as follows:

```text
/DATA_PATH_ROOT/GloSAR/
├── GloSAR_captions.json
├── train/
│   ├── T1/
│   ├── T2/
│   └── Mask/
├── val/
│   ├── T1/
│   ├── T2/
│   └── Mask/
└── test/
    ├── T1/
    ├── T2/
    └── Mask/
```

where:

- `T1/` contains the pre-event SAR images.
- `T2/` contains the post-event SAR images.
- `Mask/` contains the corresponding pixel-level change masks.
- `GloSAR_captions.json` contains the image-pair caption annotations.

**Step 2. Prepare the caption text files.**

Run the following command to generate the vocabulary, data split lists, and tokenized captions:

```bash
python preprocess_data.py
```

The generated files will be saved under `./data/GloSAR/`:

```text
./data/GloSAR/
├── vocab.json          # Word vocabulary
├── train.txt           # Training sample list
├── val.txt             # Validation sample list
├── test.txt            # Test sample list
└── tokens/             # Tokenized captions, one .txt file per sample
```

### Training

After completing the environment and dataset preparation, start model training with:

```bash
python train_SAR.py \
    --data_folder /DATA_PATH_ROOT/GloSAR \
    --list_path ./data/GloSAR/ \
    --savepath ./models_GLOSAR/
```

Three types of checkpoints are maintained during training:

```text
./models_GLOSAR/baseline_<timestamp>_train_goal_2_<epoch>/
├── best_detection/       # Best IoU_Change
├── best_caption/         # Best BLEU-4
├── best_comprehensive/   # Best combined IoU_Change and BLEU-4
└── baseline_....log      # Training log
```
> **Note on METEOR.** If you run into any METEOR-related error during evaluation,
> download [paraphrase-en.gz](https://github.com/hitjiao/GloSAR-CDC/releases/download/meteor/paraphrase-en.gz)
> from the [meteor release](https://github.com/hitjiao/GloSAR-CDC/releases/tag/meteor)
> and place it under `eval_func/meteor/data/`:
>
>     eval_func/meteor/data/paraphrase-en.gz

### Evaluation

**Evaluate a single checkpoint on the test set:**

```bash
python test_single.py \
    --data_folder /DATA_PATH_ROOT/GloSAR \
    --list_path ./data/GloSAR/ \
    --checkpoint {checkpoint_PATH}
```

**Evaluate all three checkpoint groups from a training run:**

```bash
python test_batch.py \
    --data_folder /DATA_PATH_ROOT/GloSAR \
    --list_path ./data/GloSAR/ \
    --model_root {model_root_PATH}
```

### Inference

To perform inference on a single bi-temporal SAR image pair and save the predicted change mask, run:

```bash
python test_single.py \
    --data_folder /DATA_PATH_ROOT/GloSAR \
    --list_path ./data/GloSAR/ \
    --checkpoint {checkpoint_PATH} \
    --save_mask 1 \
    --save_inputs 1
```


## Citation

If you find GloSAR-CDC useful in your research, please cite our paper:

```bibtex
@misc{zhang2026glosarcdcglobalscalebenchmarkbitemporal,
      title={GloSAR-CDC: A Global-Scale Benchmark for Bi-Temporal SAR Change Detection and Change Captioning},
      author={Jinqi Zhang and Di Zhuang and Shengren Wang and Lamei Zhang and Bin Zou},
      year={2026},
      eprint={2612.11056},
      archivePrefix={arXiv},
      primaryClass={eess.IV},
      url={https://arxiv.org/abs/2612.11056}
}
```

## Acknowledgements

We sincerely thank the authors of [Change-Agent](https://github.com/Chen-Yang-Liu/Change-Agent) for making their work publicly available. Their contributions have been valuable to our research.

## License

This repository is distributed under the [MIT License](https://github.com/hitjiao/GloSAR-CDC/blob/main/LICENSE).
