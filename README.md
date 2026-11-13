# Industrial Surface Anomaly Segmentation

**Student:** Aritra Neogi · **ID:** `24F3000720`  
**Task:** Pixel-level detection and localization of four steel surface defect categories (`defect_a`, `defect_b`, `defect_c`, `defect_d`) on native `128 × 800` industrial strip images.

---

## Repository Structure

```text
industrial-surface-anomaly-segmentation/
├── data/                                   # Competition dataset (gitignored)
├── notebooks/
│   ├── dense.ipynb                         # Compact Kaggle training & submission notebook
│   └── surface-anomaly-segmentation.ipynb  # Camera-ready end-to-end notebook
├── scripts/
│   ├── __init__.py
│   ├── preprocess.py                       # RLE codec, 5-fold stratified split, Dataset
│   ├── train.py                            # 3 architectures, BCEDiceLoss, W&B training & tuning
│   ├── infer.py                            # TTA test inference, area filtering, RLE submission
│   ├── baseline_model.py                   # Early baseline script
│   ├── photometric_sample.py               # Early photometric exploration script
│   └── transfer-learning_segmentation_models_benchmark.py
├── reports/                                # Technical report & experiment outputs
├── requirements.txt                        # Reproducible Python dependencies
└── .gitignore
```

---

## Setup & Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Place the competition dataset inside `data/` (`train.csv`, `sample_submission.csv`, `train/`, `test/`).

---

## How to Run (Modular Pipeline)

1. **Verify Preprocessing & Stratified Folds:**
   ```bash
   python -m scripts.preprocess --train-csv data/train.csv
   ```

2. **Train All 3 Architectures with W&B Tracking (Optional Subset Tuning):**
   ```bash
   wandb login
   python -m scripts.train --data-dir data --tune --epochs 15
   ```
   Trains and benchmarks:
   - `scratch_unet`: 4-stage U-Net built from scratch (`DoubleConv` + skip connections)
   - `pretrained_unet`: U-Net with ImageNet-pretrained `resnet34` encoder
   - `advanced_fpn`: Feature Pyramid Network (`FPN`) with ImageNet-pretrained `efficientnet-b0` encoder

3. **Run Inference & Generate Kaggle Submission:**
   ```bash
   python -m scripts.infer --model advanced_fpn --checkpoint checkpoints/advanced_fpn_best.pth --output submission.csv
   ```

Alternatively, open and run the self-contained camera-ready notebook at [notebooks/surface-anomaly-segmentation.ipynb](notebooks/surface-anomaly-segmentation.ipynb).

---

## Key Modeling & Data Notes

- **Native Aspect Ratio (`128 × 800`):** Preserved without square resizing (`6.25:1`, exact multiples of `32`) so thin scratches and small pitting defects are not distorted.
- **Stratified Multi-Label Split:** 5-fold `StratifiedKFold` on each image's 4-class defect signature preserves rare `defect_b` (`~2.75%`) across folds.
- **Metric & Post-Processing:** Because `~84.2%` of `(image, class)` slices are empty, minimum-area filtering (`[200, 200, 400, 400]`) removes small false-positive specks on clean surfaces before 1-indexed column-major RLE encoding (`csv.QUOTE_ALL`).
- **Deployment:** Trained weights can be exported to ONNX and served via a static browser UI using `onnxruntime-web` on Hugging Face Spaces.
