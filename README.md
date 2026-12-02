<h1 align="center">Zero-OVCD</h1>

<h3 align="center">
Bridging Training-Free Foundation Models and Pseudo-Label Learning for Open-Vocabulary Change Detection
</h3>

<p align="center">
  <a href="https://doi.org/10.1109/TGRS.2026.3753971">Paper</a> |
  <a href="https://arxiv.org/abs/2608.11663">arXiv</a>
</p>

## Overview

**Zero-OVCD** is a two-stage framework for open-vocabulary change detection (OVCD) in remote sensing imagery that requires **no manual annotations throughout the complete pipeline**. It bridges training-free vision foundation model inference with noise-aware pseudo-label learning, enabling category-specific change detection from natural-language prompts.

Existing training-free OVCD pipelines are susceptible to errors caused by inaccurate candidate masks, ambiguous semantic assignments, and error accumulation across sequential inference stages. Zero-OVCD addresses these limitations by progressively refining the intermediate predictions rather than directly treating staged inference results as final change masks.

![Overview of the Zero-OVCD framework](assets/Question.png)

## Framework Overview

Zero-OVCD consists of two stages: **training-free change pseudo-label generation** and **noise-aware pseudo-label learning**.

In **Stage I**, frozen vision foundation models are used to generate high-quality category-specific change pseudo-labels. The pipeline progressively reduces different types of inference errors through three complementary modules:

- **Mask Refinement Module (MRM):** refines multi-source candidate masks by exploiting the complementarity between automatic and text-guided semantic masks.
- **Similarity-Based Multiscale Fusion Module (SMFM):** performs multiscale semantic verification and background-aware margin filtering to improve the reliability of category assignments.
- **Mask Correction and Completion Module (MCCM):** removes residual false-positive proposals and recovers potentially missed change regions using cross-temporal target-category responses.

In **Stage II**, the Stage I pseudo-labels are used to train a category-specific change detector. A two-phase noise-aware learning strategy performs checkpoint-based pseudo-label updating and high-agreement sample selection to mitigate residual pseudo-label noise. Final predictions are obtained by voting over selected checkpoint predictions together with the corresponding Stage I pseudo-labels.

![Overview of the Zero-OVCD framework](assets/Zero-OVCD.png)

## Datasets

We evaluate Zero-OVCD on four representative remote sensing change detection benchmarks. Please download the datasets from the following links:

| **Dataset** | **Evaluation Setting** | **Download** |
|:-----------:|:----------------------:|:------------:|
| LEVIR-CD | Building Change Detection | [Link](https://drive.google.com/file/d/1yRAjetmKfWCImCRV-97wzgA8ym_1g1hV/view?usp=drive_link) |
| WHU-CD | Building Change Detection | [Link](https://drive.google.com/file/d/1SnGTGmZO72bAa4O4cBjGPjUbXASp2ZnW/view?usp=drive_link) |
| S2Looking | Building Change Detection | [Link](https://huggingface.co/datasets/PENGYUANKE/S2Looking/resolve/main/S2Looking.zip) |
| SECOND | Category-wise OVCD (6 classes) | [Link](https://drive.google.com/file/d/1w-4HQdKqaD0fpWboeVt2WSEM49pcPldc/view?usp=drive_link) |

### Usage Convention

The released datasets contain bitemporal images and ground-truth change annotations. The ground-truth annotations are used only for quantitative evaluation and are not used as supervision or inference inputs in Zero-OVCD.

In **Stage I**, the spatially aligned bitemporal images together with the target-category text prompts are used to generate category-specific change pseudo-labels.

In **Stage II**, the bitemporal images and the pseudo-labels generated in Stage I are used for noise-aware pseudo-label learning, and the final output is the predicted category-specific change mask.

## Frozen Vision Foundation Models

Zero-OVCD employs three frozen vision foundation models in Stage I. Note that **SegEarth-OV3 shares the same `sam3.pt` checkpoint with SAM3**, so only two unique pretrained checkpoints are required.

| **Model** | **Backbone / Variant** | **Checkpoint Used in Zero-OVCD** | **Official Model Page** |
|:---------:|:----------------------:|:--------------------------------:|:-----------------------:|
| SAM3 | PE-L+/14 | `sam3.pt` | [Link](https://huggingface.co/facebook/sam3/tree/main) |
| DINOv3 | ViT-L/16 (SAT-493M) | `dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth` | [Link](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m) |
| SegEarth-OV3 | SAM3-based PE-L+/14 | `sam3.pt` (shared with SAM3) | Same as SAM3 |

## Stage I

The key preprocessing and mask-generation settings used in Stage I are provided below to facilitate reproducibility.

### Preprocessing

- **Input loading:** Bitemporal images are read directly using `skimage.io.imread`, without additional grayscale conversion, histogram matching, or data augmentation.

- **SAM3:** Each input image is resized to `1008×1008` by the SAM3 processor, converted to `float32`, and normalized using mean `[0.5, 0.5, 0.5]` and standard deviation `[0.5, 0.5, 0.5]`. The predicted masks are bilinearly interpolated back to the original image resolution.

- **DINOv3:** The input image is converted to a tensor and normalized using mean `[0.430, 0.411, 0.296]` and standard deviation `[0.213, 0.156, 0.143]`. No additional resizing is applied in the preprocessing transform, and the extracted feature maps are interpolated to the original image resolution for spatial alignment.

- **SegEarth-OV3:** The input image is resized to scales `{0.8, 1.0, 1.2}`. When either spatial dimension exceeds `512` pixels, inference is performed using `512×512` sliding windows with a stride of `512`. Each inference view follows the SAM3-based preprocessing described above. The semantic response maps are bilinearly interpolated back to the original image resolution and averaged across the three scales.

### Automatic Mask Generation

Automatic instance masks are generated using the mask-generation configuration adopted in DynamicEarth. For reproducibility, we provide the corresponding batch-generation script and the parameter values used for automatic mask generation.

**Generation script:** [`stage1/utils/generate_sam3_auto_masks.py`](stage1/utils/generate_sam3_auto_masks.py)

| **Parameter** | **Value** |
|:--------------|:---------:|
| `points_per_side` | `32` |
| `points_per_batch` | `64` |
| `pred_iou_thresh` | `0.5` |
| `stability_score_thresh` | `0.95` |
| `stability_score_offset` | `0.9` |
| `box_nms_thresh` | `0.7` |
| `min_mask_region_area` | `0` |
| `match_hist` | `False` |
| `area_thresh` | `0.8` |

The script saves the class-agnostic automatic instance masks for each image as JSON files using lossless run-length encoding (RLE). Each JSON file records the image filename, height, width, and encoded instance masks (`rles`). An empty `rles` list indicates that no automatic mask was generated for that image.

To run the script, update `local_sam3_dir`, `input_dir`, and `save_dir` to match your environment. Run it for the corresponding `A` (T1) and `B` (T2) image directories of each dataset and split.

**Alternatively, you can directly use our pre-generated automatic mask JSON files**, avoiding the need to run the time-consuming SAM3 automatic mask-generation step. The files are organized by dataset and can be downloaded separately:

| **Dataset** | **Pre-generated Automatic Mask JSON Files** |
|:-----------:|:------------------------------------------:|
| LEVIR-CD | [Download](https://drive.google.com/file/d/1HkZjGXZCRu7SGTyZ5FatPOBn96f7udk6/view?usp=drive_link) |
| WHU-CD | [Download](https://drive.google.com/file/d/1h77kC3UyGJOUynH1MXyGpoPXj8ytUo2r/view?usp=drive_link) |
| S2Looking | [Download](https://drive.google.com/file/d/14MrMQm_ZDvxsF3txLliHCgKoKbxXURy9/view?usp=drive_link) |
| SECOND | [Download](https://drive.google.com/file/d/1n97rj_kwW4QBQG5fp1VFwlbbt-56p55F/view?usp=drive_link) |

Please use the JSON files matching the input dataset, image split, and temporal directory (`A`/`B`). These files contain **class-agnostic automatic mask proposals**, **not** the final Stage I change pseudo-labels or ground-truth annotations. Text-guided semantic masks are generated separately using the default SAM3 text-prompt inference settings and are not included in these JSON files.

### Stage I Inference Demo

We provide a **runnable Stage I inference demo** based on the optimized implementation, together with three sample pairs of bitemporal images and their corresponding pre-generated SAM3 automatic mask JSON files. The demo performs Stage I change pseudo-label generation without training or ground-truth inputs.

**Inference script:** [`stage1/demo_stage1.py`](stage1/demo_stage1.py)  
**Sample inputs:** [`stage1/examples/`](stage1/examples/)

The example directory is organized as follows:

```text
stage1/examples/
├── A/              # T1 images: img1.png, img2.png, img3.png
├── B/              # T2 images: img1.png, img2.png, img3.png
└── JSON/
    ├── A/         # Pre-generated automatic masks for T1
    └── B/         # Pre-generated automatic masks for T2
```

**Run the example:** Install the required Python dependencies and prepare the SAM3 and DINOv3 checkpoints and the local DINOv3 repository. Then, from the repository root, run the following command (replace the placeholder paths with your own):

```bash
python stage1/demo_stage1.py \
  --input_image_1 stage1/examples/A \
  --input_image_2 stage1/examples/B \
  --auto_mask_dir_a stage1/examples/JSON/A \
  --auto_mask_dir_b stage1/examples/JSON/B \
  --sam3_checkpoint /path/to/sam3.pt \
  --sam3_bpe_path stage1/sam3/assets/bpe_simple_vocab_16e6.txt.gz \
  --dinov3_repo /path/to/dinov3 \
  --dinov3_checkpoint /path/to/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth \
  --output_dir stage1/outputs/demo_results
```

The predicted binary change masks are saved in `stage1/outputs/demo_results/` with the same filenames as the input images. The supplied JSON files are intermediate **automatic mask proposals**, not ground-truth labels or final predictions; SAM3 text-guided masks are generated during inference.

Users can adapt the Stage I inference demo to different types of remote sensing images and target categories by adjusting the relevant configurations.

## Stage II

### Initialization

ChangerEx uses a ResNet-18 V1c backbone initialized from the pretrained `resnet18_v1c.pth` weights. Both Stage II training phases use the same pretrained initialization, while high-agreement sample training is independently initialized rather than resumed from a warm-up checkpoint.

The pretrained ResNet-18 V1c weights (`resnet18_v1c.pth`, 44.7 MB) can be downloaded from [Google Drive](https://drive.google.com/file/d/16aVDA0B1CBx9Pk8tzBA8b--RzL5VVGpR/view?usp=drive_link). The demo's default path is:

```text
stage2/checkpoint/resnet18_v1c.pth
```

### Stage II Training and Inference Demo

We provide a **runnable Stage II training and inference demo** for Zero-OVCD, covering pseudo-label learning and prediction fusion.

**Demo script:** [`stage2/demo_stage2.py`](stage2/demo_stage2.py)

The bundled example uses ChangerEx and provides a LEVIR-CD configuration. Prepare the bitemporal images and Stage I pseudo-labels as follows:

```text
LEVIRCD/
├── train/
│   ├── A/
│   ├── B/
│   └── pseudolabel/
├── val/
│   ├── A/
│   ├── B/
│   └── pseudolabel/
└── test/
    ├── A/
    ├── B/
    └── pseudolabel/
```

The images and pseudo-labels must be `.png` files with matching filenames within each split. The `pseudolabel` directories contain **Stage I predictions, not ground-truth annotations**; the demo also accepts `label` as an alternative pseudo-label directory name. Filenames must also be unique across the training and validation splits because those splits are merged for checkpoint prediction.

**Run the example:** Install the required Open-CD/OpenMMLab dependencies and prepare the pretrained backbone weights. Set the dataset, output, pretrained-weight, training-configuration, and checkpoint paths in `parse_arguments()` of `stage2/demo_stage2.py` to match your environment. The default Windows paths are examples and must be updated as needed. From the repository root, execute these steps in order:

```bash
# 1. Warm-up training
python stage2/demo_stage2.py --step train-warmup

# 2. Predict train and val using the selected warm-up checkpoints
python stage2/demo_stage2.py --step predict-warmup

# 3. Update pseudo-labels and prepare high-agreement training/validation data
python stage2/demo_stage2.py --step postprocess

# 4. Independently initialized high-agreement sample training
python stage2/demo_stage2.py --step train-high

# 5. Predict test using the selected high-agreement checkpoints
python stage2/demo_stage2.py --step predict-final

# 6. Fuse test predictions with the Stage I test pseudo-labels
python stage2/demo_stage2.py --step vote-final
```

After each training phase, enter the **three selected record-improving checkpoint paths** in `warmup_checkpoints` or `high_checkpoints` before the corresponding prediction step. These are **two different checkpoint groups**; the filenames in the script are placeholders. The shared checkpoint count is controlled by `num_checkpoints` (default: `3`). Keep `work_dir` unchanged between steps.

The bundled training configuration uses AdamW with learning rate `0.001`, weight decay `0.05`, and batch size `16`. The warm-up phase is configured for `20,000` iterations, and high-agreement sample training has a maximum of `60,000` iterations, with validation every `500` iterations. The original RE training loop retains conditional early stopping in the high-agreement phase, so the maximum is not necessarily reached.

During `predict-warmup`, the demo automatically merges the training and validation images and their Stage I pseudo-labels under `<work_dir>/all/` and exports predictions to `all1/`, `all2/`, and `all3/`. The `postprocess` step creates `allre/` (updated pseudo-labels), `clean/`, `noisy/`, `train_label/`, and `val_label/`, and prepares the high-agreement training dataset under `<work_dir>/data/high/`. **None of these intermediate directory paths needs to be configured separately.** The final binary change masks are saved in `<work_dir>/final/prediction/`.

### Reusable Stage II Post-processing Scripts

The three main post-processing operations are also provided as **independently runnable utilities**. All three reuse the same functions in [`stage2/postprocess.py`](stage2/postprocess.py) as the complete demo:

- **Pseudo-label updating:** [`stage2/utils/update_pseudo_labels.py`](stage2/utils/update_pseudo_labels.py) — applies pixel-wise voting to the selected checkpoint predictions and the Stage I pseudo-labels.
- **High-agreement sample selection:** [`stage2/utils/select_high_agreement.py`](stage2/utils/select_high_agreement.py) — scores checkpoint predictions against the original pseudo-labels and identifies high-agreement samples.
- **Training/validation split:** [`stage2/utils/split_train_val.py`](stage2/utils/split_train_val.py) — divides the selected samples into updated training and validation label sets.

Run the utilities in this order once the required prediction masks are available:

```bash
python stage2/utils/update_pseudo_labels.py
python stage2/utils/select_high_agreement.py
python stage2/utils/split_train_val.py
```

By default, the utilities read and write the corresponding folders under `<work_dir>/all/`. Set their `work_dir` to your workspace, or supply the optional input/output directory arguments when using a different layout. These standalone utilities operate on aligned binary change-mask PNG files; the complete six-step demo additionally assembles the second-phase training dataset.

**ChangerEx is the reference change detector in the runnable demo, not a required architecture for Stage II.** The pseudo-label updating and high-agreement sample selection procedures can be used with predictions from other change detection models, provided that their outputs have matching filenames and spatial dimensions. Using another detector in the complete workflow requires adapting its training and inference configuration accordingly.

Users can adapt the Stage II training and inference demo to different types of remote sensing images and target categories by adjusting the relevant configurations.

## Citation

If you find Zero-OVCD useful in your research, please consider citing our paper:

```bibtex
@article{peng2026zero,
  title={Zero-OVCD: Bridging Training-Free Foundation Models and Pseudo-Label Learning for Open-Vocabulary Change Detection},
  author={Peng, Daifeng and Peng, Yuanke and Guan, Haiyan},
  journal={IEEE Transactions on Geoscience and Remote Sensing},
  year={2026},
  publisher={IEEE},
  doi={10.1109/TGRS.2026.3753971}
}
```
