
<div align="center">

<h1><a href="https://github.com/hitjiao/GloSAR-CDC">GloSAR-CDC: A Global-Scale Benchmark for Bi-Temporal SAR Change Detection and Captioning</a></h1>

**Jinqi Zhang et al.**
https://arxiv.org/abs/2612.11056
</div>

## Share us a :star: if you're interested in this repo


## Table of Contents

- [GloSAR-CDC dataset](#glosar-cdc-dataset)
- [Training of the model](#training-of-the-model)
- [Citation](#citation)

## GloSAR-CDC dataset

- Download the GloSAR-CDC dataset: [GloSAR-CDC.zip](https://github.com/hitjiao/GloSAR-CDC/releases/download/GloSARCDCData/GloSAR-CDC.zip) (**Available Now!**).

> SAR change detection (CD) datasets lack semantic descriptions, while current change captioning (CC)
benchmarks predominantly rely on optical imagery. To fill this gap, we construct GloSAR-CDC, a
global SAR CD and CC benchmark comprising 10,898 pairs of bi-temporal Sentinel-1 images, 54,490
English change captions, and corresponding pixel-level change masks, covering approximately 78
countries, 329 change scenarios, and six change categories.

<img width="5000" height="2637" alt="tongji" src="https://github.com/user-attachments/assets/04440cb0-3b73-4765-9e21-2827909153ad" />
Statistics of GloSAR-CDC and comparison with existing CC datasets. (a) Distribution of the six change categories. (b) Number of scenarios in the 15 most frequent countries and regions. (c) Relation between the change area and its bounding-box area (square-root scale; color denotes density). (d) Caption word cloud. (e) Caption-length distribution; the red dashed line marks the mean (23.83 words). (f) Comparison in image pairs, captions, total words, average caption length, and vocabulary size.

<img width="740" height="175" alt="example" src="https://github.com/user-attachments/assets/bd8b3e15-4338-484e-bb93-ee09ad049406" />
Representative examples of GloSAR-CDC, including bitemporal SAR images (T1 and T2), change masks, and corresponding captions.

## Training of the model

The overview of the model:

<img width="3000" height="1514" alt="overall" src="https://github.com/user-attachments/assets/ddf7b144-af1e-4ba1-8a64-e2ba6dc5ba44" />

The model jointly solves change detection (pixel-level) and change captioning (semantic-level), and lets the two tasks interact bidirectionally through the **BSSI** (Bidirectional Semantic-Semantic Interaction) module.

| Module | File | Role |
|---|---|---|
| `DABAM` | `model/DABAM.py` | Dual-direction frequency-domain difference enhancement on the bi-temporal features |
| `SemanticPrototypeBuilder` | `model/BSSI.py` | Extracts K semantic prototypes from caption decoder hidden states |
| `SemanticReferenceBuilder` | `model/BSSI.py` | Matches CD pixel features against the prototypes to build a semantic reference map |
| `SemanticGateFusion` | `model/BSSI.py` | Gated fusion of the semantic reference into the CD feature before mask prediction |
| `ChangeTokenGenerator` | `model/BSSI.py` | Multi-scale change tokens (global + region) fed back to the caption decoder |

### Preparation

- **Environment Installation**:
    <details open>

    **Step 1**: Create a virtual environment named `GloSAR_env` and activate it.
    ```python
    conda create -n GloSAR_env python=3.9
    conda activate GloSAR_env
    ```

    **Step 2**: Download or clone the repository.
    ```python
    git clone https://github.com/hitjiao/GloSAR-CDC.git
    cd ./GloSAR-CDC
    ```

    **Step 3**: Install PyTorch (must be installed separately to get the CUDA build).
    ```python
    pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
    ```

    **Step 4**: Install the remaining dependencies.
    ```python
    pip install -r requirements.txt
    ```
    </details>

- **Download Dataset**:
  <details open>

  Link: [GloSAR-CDC](https://github.com/hitjiao/GloSAR-CDC/releases/download/GloSARCDCData/GloSAR-CDC.zip). The data structure of GloSAR-CDC is organized as follows:

    ```
    ├─/DATA_PATH_ROOT/GloSAR/
            ├─GloSAR_captions.json
            ├─train
            │  ├─T1
            │  ├─T2
            │  ├─Mask
            ├─val
            │  ├─T1
            │  ├─T2
            │  ├─Mask
            ├─test
            │  ├─T1
            │  ├─T2
            │  ├─Mask
    ```
    where folder ``T1`` contains pre-phase SAR images, folder ``T2`` contains post-phase SAR images, and folder ``Mask`` contains the change detection masks.
    </details>

- **Extract text files for the descriptions of each image pair in GloSAR-CDC**:

    ```
    python preprocess_data.py
    ```
    Before running, set `input_captions_json` in `preprocess_data.py` to the path of your `GloSAR_captions.json`. After that, you can find the generated files in `./data/GloSAR/`:

    ```
    ├─./data/GloSAR/
            ├─vocab.json          # word vocabulary
            ├─train.txt           # training sample list
            ├─val.txt             # validation sample list
            ├─test.txt            # test sample list
            ├─tokens/             # tokenized captions, one .txt per sample
    ```

    > Note: these files are already included in this repository, so you can skip this step if you use the released lists directly.

### Train

Make sure you performed the data preparation above. Then, start training as follows:

```python
python train_SAR.py --data_folder /DATA_PATH_ROOT/GloSAR --list_path ./data/GloSAR/ --savepath ./models_GLOSAR/
```

Checkpoints are saved under `./models_GLOSAR/<run_name>/` in three directories:

```
├─./models_GLOSAR/baseline_<timestamp>_train_goal_2_<epoch>/
        ├─best_detection/        # best IoU_Change
        ├─best_caption/          # best BLEU-4
        ├─best_comprehensive/    # best IoU_Change + BLEU-4
        ├─baseline_....log       # training log
```

### Evaluate

Evaluate one checkpoint on the test split:

```python
python test_single.py --data_folder /DATA_PATH_ROOT/GloSAR --list_path ./data/GloSAR/ --checkpoint {checkpoint_PATH}
```

Evaluate all three checkpoint groups of a training run at once:

```python
python test_batch.py --data_folder /DATA_PATH_ROOT/GloSAR --list_path ./data/GloSAR/ --model_root {model_root_PATH}
```

### Inference

Run inference on a single image pair and save the predicted change mask:

```python
python test_single.py --data_folder /DATA_PATH_ROOT/GloSAR --list_path ./data/GloSAR/ --checkpoint {checkpoint_PATH} --save_mask 1 --save_inputs 1
```

You can also download our pretrained model and put it in `./models_GLOSAR/`, then pass its path to `--checkpoint`.


| File | Content |
|---|---|
| `captions.txt` | predicted vs. reference captions per sample |
| `per_sample_metrics.txt` | per-sample IoU / caption scores |
| `summary.json` | overall metrics of the split |
| `<name>_pred.png` / `<name>_gt.png` | predicted / ground-truth masks (`--save_mask 1`) |
| `<name>_A.png` / `<name>_B.png` | input SAR pair (`--save_inputs 1`) |

**Outputs** of `test_batch_BSSI.py` (in `--result_root`, default `./test_result/`):

| File | Content |
|---|---|
| `summary.csv` / `summary.json` | metrics table across all checkpoint groups |
| `<group>/<weight>/metrics.json` | metrics of a single checkpoint |
| `<group>/<weight>/<name>_mask.png` / `_gt.png` | masks (`--save_mask`) |
| `<group>/<weight>/<name>_cap.txt` | predicted / reference captions (`--save_caption`) |

## Citation

If you find this paper useful in your research, please consider citing:

@misc{zhang2026glosarcdcglobalscalebenchmarkbitemporal,
      title={GloSAR-CDC: A Global-Scale Benchmark for Bi-Temporal SAR Change Detection and Change Captioning}, 
      author={Jinqi Zhang and Di Zhuang and Shengren Wang and Lamei Zhang and Bin Zou},
      year={2026},
      eprint={2612.11056},
      archivePrefix={arXiv},
      primaryClass={eess.IV},
      url={https://arxiv.org/abs/2612.11056}, 
}

## Acknowledgement

Thanks to the following repository:

[Change-Agent](https://github.com/Chen-Yang-Liu/Change-Agent)

## License

This repo is distributed under [MIT License](https://github.com/hitjiao/GloSAR-CDC/blob/main/LICENSE). The code can be used for academic purposes only.

