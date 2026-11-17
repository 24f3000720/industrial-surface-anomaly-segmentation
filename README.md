# Industrial Surface Anomaly Segmentation

## Key Details

- **Student:** Aritra Neogi (`24F3000720`)
- **Competition:** https://www.kaggle.com/competitions/industrial-surface-defect-detection
- **GitHub:** https://github.com/24f3000720/industrial-surface-anomaly-segmentation
- **W&B Project:** `24f3000720-t32026`
- **Deployment (HuggingFace):** https://huggingface.co/spaces/24f3000720/industrial-surface-anomaly-segmentation
- **Project Report:** [24f3000720_DG_T32026.pdf](reports/24f3000720_DG_T32026.pdf) · [project_report.docx](reports/project_report.docx)

---

## Repository Structure & Setup

```text
industrial-surface-anomaly-segmentation/
├── data/                                   # Competition dataset (gitignored)
├── models/                                 # Training, inference, and post-processing modules
├── notebooks/
│   ├── dense.ipynb                         # Compact Kaggle training & submission notebook
│   └── surface-anomaly-segmentation.ipynb  # Camera-ready end-to-end notebook
├── reports/
│   ├── 24f3000720_DG_T32026.pdf            # Final project report (PDF)
│   ├── project_report.docx                 # Final project report (DOCX)
│   └── *.json                              # Experiment & benchmark logs
├── scripts/
│   ├── preprocess.py                       # RLE codec, 5-fold stratified split, Dataset
│   ├── train.py                            # 3 architectures, BCEDiceLoss, W&B training & tuning
│   └── infer.py                            # TTA inference, area filtering, RLE submission
├── wandb/                                  # Weights & Biases run metadata
├── requirements.txt                        # Reproducible Python dependencies
└── .gitignore
```

```bash
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip && pip install -r requirements.txt
python -m scripts.preprocess --train-csv data/train.csv
python -m scripts.train --data-dir data --tune --epochs 15
python -m scripts.infer --model advanced_fpn --checkpoint checkpoints/advanced_fpn_best.pth --output submission.csv
```

---

## 1. Abstract / Executive Summary

### 1.1. Overview
An automated pixel-level segmentation pipeline was built to locate four surface defect classes (`defect_a`, `defect_b`, `defect_c`, and `defect_d`) on flat-rolled steel strip images measuring `800 × 128` pixels. Because `84.2%` of image-class slices contain no defects and the official Macro Dice metric drops an empty slice from `1.0` to `0.0` on any false-positive pixel, the workflow centers on native aspect-ratio preservation, balanced training, and minimum-area noise filtering.

### 1.2. Core Pipeline
Exploratory analysis across `11,393` training images (`45,572` annotation rows) confirmed identical grayscale intensities across RGB channels, zero pixel overlap on multi-defect strips, and defect areas spanning over three orders of magnitude. A 5-fold multi-label stratified split was constructed, and three segmentation architectures were trained in Weights & Biases (`ScratchUNet` at `7.76M` params, `PretrainedUNet` with `resnet34` at `24.44M` params, and `AdvancedFPN` with `efficientnet-b0` at `5.76M` params), followed by calibrated minimum-area post-processing, horizontal-flip TTA, two-model blending, error analysis, Kaggle RLE export, and Hugging Face Space deployment.

---

## 2. Introduction

### 2.1. Problem Statement
Automated optical inspection of flat-rolled steel sheets requires both accurate detection on clean surfaces and tight boundary localization across diverse flaw patterns. Manual inspection of long steel coils is slow and inconsistent, particularly for rare or small defects.

### 2.2. Target & Evaluation Metric
Each `800 × 128` strip image is paired with four binary masks (`defect_a`–`defect_d`) encoded as 1-indexed, column-major Run-Length Encoded (RLE) strings in `mask_rle` (blank when absent). Quality is measured by **Mean Macro Dice** across all `(image_id, defect_type)` pairs:
* Empty ground truth & empty prediction: **`1.0`**
* Empty ground truth & non-empty prediction (or vice versa): **`0.0`**
* Both non-empty: **`2 × |Y ∩ Ŷ| / (|Y| + |Ŷ|)`**

---

## 3. Dataset & Preprocessing

### 3.1. Exploratory Findings
Inspection of `train.csv` (`45,572` rows, `11,393` strips) and `sample_submission.csv` (`12,000` rows, `3,000` test strips) confirmed zero missing metadata and uniform `800 × 128` dimensions (`6.25:1` aspect ratio, divisible by `32`). Sample images showed `max RGB diff = 0` (grayscale replicated across 3 channels). Across `11,393` strips, `5,516` are clean, `4,679` contain 1 defect, `1,072` contain 2 defects, and `126` contain 3 defects (`38,371 / 45,572 = 84.2%` empty slices), with `0` overlapping defect pixels across all `1,198` multi-defect strips.

| Class | Positives | FG / BG Mean | Min px | p5 / p10 px | Median px | Max px | `MIN_AREAS` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `defect_a` | 1,081 | 92.4 / 79.9 | 40 | 128 / 160 | 472 | 7,827 | 200 px |
| `defect_b` | 313 | 96.8 / 50.8 | 93 | 207 / 261 | 620 | 2,992 | 200 px |
| `defect_c` | 4,100 | 109.9 / 92.8 | 32 | 378 / 571 | 2,313 | 89,138 | 400 px |
| `defect_d` | 1,707 | 91.2 / 94.5 | 70 | 791 / 1,248 | 5,143 | 50,138 | 400 px |

### 3.2. Multi-Label Stratified Split & Augmentations
A 5-fold `StratifiedKFold(shuffle=True, random_state=42)` split on the 4-class binary `signature` (`a_b_c_d`) partitioned `11,393` strips into Fold 0 (`9,114` train / `2,279` val) while preserving rare `defect_b` (`~2.75%`) across all folds. Training samples received joint horizontal flips (`p=0.5`), vertical flips (`p=0.5`), and brightness scaling (`0.85–1.15`, `p=0.5`), followed by ImageNet normalization (`batch_size=8`).

| Fold | Images | `defect_a` | `defect_b` | `defect_c` | `defect_d` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Fold 0 (Val) | 2,279 | 0.0948 | 0.0272 | 0.3602 | 0.1496 |
| Fold 1 | 2,279 | 0.0952 | 0.0281 | 0.3594 | 0.1496 |
| Fold 2 | 2,279 | 0.0952 | 0.0276 | 0.3598 | 0.1496 |
| Fold 3 | 2,278 | 0.0948 | 0.0272 | 0.3600 | 0.1501 |
| Fold 4 | 2,278 | 0.0944 | 0.0272 | 0.3600 | 0.1501 |

---

## 4. Data Representation & Target Encoding

### 4.1. RLE Serialization & Tensor Layout
Each RLE string was decoded into a `(128, 800)` binary mask using 1-indexed `Fortran` (column-major) order and re-encoded with boundary zero-padding (`20/20` exact round-trip matches). Inputs were transposed to `(3, 128, 800)` and targets to `(4, 128, 800)` using four independent **multi-label sigmoid** output heads (motivated by zero spatial overlap).

### 4.2. Loss Design & Binarization
Training used `SegmentationLoss` (`bce`, `dice`, and `0.5 * BCE + 0.5 * Dice`, `smooth=1e-6`). Predicted probabilities were binarized at `PROB_THRESH = 0.50` and filtered by `MIN_AREAS = [200, 200, 400, 400]` before computing Macro Dice and pixel accuracy.

---

## 5. Modeling & Experimentation

### 5.1. Model 1: Custom U-Net From Scratch (`ScratchUNet` — `7.76M` params)
A 4-stage symmetric encoder-decoder built without pretrained weights using `DoubleConv` (`3×3` Conv2d `bias=False` + `BatchNorm2d` + `ReLU` ×2), `MaxPool2d(2, 2)` down to an `8 × 50` bottleneck (`32 → 64 → 128 → 256 → 512`), `ConvTranspose2d(2, 2)` upsampling with skip concatenations, and a `1×1` head.

### 5.2. Model 2: Pretrained ResNet-34 U-Net (`PretrainedUNet` — `24.44M` params)
An ImageNet-pretrained `resnet34` encoder paired with a U-Net decoder (`smp.Unet`) to transfer edge and texture filters and reduce overfitting on scarce `defect_b` masks.

### 5.3. Model 3: Pretrained EfficientNet-B0 FPN (`AdvancedFPN` — `5.76M` params)
A compound-scaled `efficientnet-b0` backbone coupled with a top-down Feature Pyramid Network (`smp.FPN`), fusing multi-resolution features across tiny pits (`40 px`) and broad scale regions (`89,138 px`) with the smallest parameter footprint.

### 5.4. Hyperparameter Tuning & W&B Tracking
Five 3-epoch trials on a stratified `1,500 / 500` Fold 0 subset screened `lr ∈ {1e-4, 5e-4, 1e-3}` and `loss_mode ∈ {bce_dice, bce, dice}` on `advanced_fpn` (`save_ckpt=False`). Full Fold 0 training (`9,114 / 2,279`) then ran all three architectures for up to `15` epochs using `Adam`, `CosineAnnealingLR`, and early stopping (`patience=5`), logging losses, Macro Dice, pixel accuracy, per-class Dice, and training time to W&B.

---

## 6. Performance, Post-Processing & Error Analysis

### 6.1. Architecture Comparison
| Model | Init / Backbone | Params (M) | Time (s) | Macro Dice (F1) | Pixel Acc | Per-Class Dice (`a`–`d`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `ScratchUNet` | Random / Custom 4-Stage | 7.76M | [W&B log] | [W&B log] | [W&B log] | [W&B log] |
| `PretrainedUNet` | ImageNet / ResNet-34 | 24.44M | [W&B log] | [W&B log] | [W&B log] | [W&B log] |
| `AdvancedFPN` | ImageNet / EfficientNet-B0 | 5.76M | [W&B log] | [W&B log] | [W&B log] | [W&B log] |

`AdvancedFPN` uses `5.76M` parameters (`25.8%` fewer than `ScratchUNet` and `76.4%` fewer than `PretrainedUNet`), trading lower memory overhead for multi-scale pyramid fusion.

### 6.2. Post-Processing, Ensembling & Error Analysis
Validation probabilities from the top checkpoint and `PretrainedUNet` are evaluated across threshold sweeps (`0.40–0.60`), area presets (`Raw`, `Calibrated`, `Aggressive`), horizontal-flip TTA (`0.50` average), a `0.65 / 0.35` two-model blend, and a three-way per-class error breakdown (`clean_ok`, `false_pos`, `detected` with boundary Dice, `missed_fn`) with qualitative failure plots.

### 6.3. Kaggle Inference & Hugging Face Deployment
Test inference predicts across all `3,000` test strips, applies calibrated binarization and RLE encoding (`12,000` rows, `csv.QUOTE_ALL`), verifies zero nulls, and deploys the saved checkpoint via the [Hugging Face Space](https://huggingface.co/spaces/24f3000720/industrial-surface-anomaly-segmentation).

---

## 7. Conclusion & Future Work

* **Key Learnings:** Native `128 × 800` processing preserves the `6.25:1` strip ratio and `32x` alignment; pretrained multi-scale encoders outperform unpretrained baselines; calibrated `MIN_AREAS` suppresses empty-slice noise without discarding valid small flaws.
* **Challenges Faced:** Severe imbalance (`84.2%` empty slices, `2.75%` `defect_b`) creates a sharp precision-recall tradeoff; a single false-positive pixel drops an empty slice from `1.0` to `0.0`; `32x` downsampling compresses the `128 px` height to `4` vertical bottleneck cells.
* **Areas for Improvement:** Adding an auxiliary image-level presence classifier to gate clean strips, upsampling vertical input height to `256 × 800` for thin scratches, and ensembling across all five stratified folds.

---

## 8. References

1. Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI.
2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. CVPR.
3. Lin, T.-Y., Dollár, P., Girshick, R., He, K., Hariharan, B., & Belongie, S. (2017). *Feature Pyramid Networks for Object Detection*. CVPR.
4. Tan, M., & Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML.
5. Software Libraries: PyTorch, Segmentation Models PyTorch (`smp`), Weights & Biases (`wandb`), OpenCV, NumPy, Pandas, scikit-learn, Matplotlib, and Hugging Face Spaces.
