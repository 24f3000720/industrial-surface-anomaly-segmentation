# Final model candidate and deployment guide

## What is implemented

The primary candidate is an SMP U-Net with an ImageNet-pretrained EfficientNet-B0 encoder, adapted to one grayscale input channel and four independent sigmoid output channels (`defect_a` through `defect_d`). Inputs remain at the native 128×800 line-scan resolution. Independent channels match the competition's four class-specific masks and allow future data with overlapping labels. The selected compound objective is 0.5 BCE-with-logits plus 0.5 global smoothed soft-Dice loss.

The benchmark already recorded for this repository gives the pretrained EfficientNet-B0 U-Net its best recorded validation score of **0.6061** at epoch 5, versus **0.5557** for pretrained ResNet-34 and **0.4575** for scratch ResNet-34. This supports it as the primary candidate; it does not prove the project cutoff of 0.65 has been achieved. The benchmark trained on 9,115/2,278 images with a fixed 0.5 threshold. Do not claim a qualifying Kaggle result until a trained checkpoint produces a score at or above 0.65.

## Milestone and grading alignment

- RLE decode/encode uses 1-indexed, column-major (Fortran) traversal and clips decode spans to the 102,400-pixel canvas.
- Data stays grayscale, normalized to [0,1], and at 128×800; no square resize distorts the strip.
- The held-out split stratifies image-level defect combinations; combinations with fewer than two images are grouped as `rare_other`. If that combined stratum is still a singleton, scikit-learn cannot stratify it, so the code assigns that one image to training and stratifies the remaining records. With `--limit-images 1200`, this keeps the required 960/240 split and starts from the first 1,200 sorted IDs.
- The training objective combines BCE and soft Dice. Evaluation logs foreground Dice, false-positive score, empty-image accuracy, and the official weighted score (0.70/0.20/0.10).
- AdamW, AMP on CUDA, cosine decay, early stopping, and best-validation-score checkpoint rollback address Milestone 4. Mild horizontal-flip and brightness/contrast augmentation are enabled in training.
- Threshold defaults to 0.5, matching the benchmark and Milestone 4 common setup. Sweep thresholds and any connected-component area filter using validation only; freeze these before test inference. Do not choose a threshold from the Kaggle test set.
- W&B logging is enabled unless `--no-wandb` is passed. The formal guideline requires **three distinct models**, valid W&B runs for all, and a comparison with common metrics. This implementation is the pretrained model; keep the existing scratch ResNet-34 and train/log a third distinct candidate (for example pretrained ResNet-34) before claiming that requirement is complete.
- The +5 deployment bonus is optional and requires a stable, usable hosted app. `app.py` provides a Gradio review interface; local availability alone is not a submitted deployment.

## Environment setup

Run commands from `industrial-surface-anomaly-segmentation/`:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r models/requirements-deploy.txt
```

The pinned PyTorch/torchvision versions in the project requirements must match the machine's accelerator build. For CUDA, install the matching PyTorch wheel from the official PyTorch selector first if the default pip wheel is CPU-only. MPS (Apple Silicon) and CPU are also supported, but AMP is enabled only on CUDA. Pretrained encoder initialization needs internet access on the first training run.

## Train and select the model

First reproduce the bounded Milestone 4 protocol on the 1,200-image subset:

```bash
wandb login
python -m models.train --limit-images 1200 --epochs 6 --run-name m4-efficientnet-b0
```

Run the longer selection experiment with early stopping and W&B tracking:

```bash
python -m models.train --limit-images 1200 --epochs 30 --patience 6 --run-name efficientnet-b0-selection
```

The default checkpoint is `models/checkpoints/final_efficientnet_b0.pt`; a JSON sidecar records the epoch, split hash, image counts, and training history. Checkpoints are deliberately not committed by default: they can be large and should be stored as a W&B artifact or Kaggle model asset. The actual validation score is printed and logged. Inspect the full validation table before choosing a probability threshold or any minimum-area filtering. A higher score on this held-out validation split is evidence for selection, but only a trained-model Kaggle submission establishes the leaderboard cutoff.

For a larger confirmation run, use `--limit-images 0` to evaluate across all sorted image IDs with the same stratified 80/20 protocol. Do not use a final full-data fit to report the held-out validation score because it has no untouched validation set. If you later refit on all labels for inference, preserve the selected split run/checkpoint and its run ID for the report and viva; record the full-data refit separately.

## Generate a Kaggle submission

Place the selected trained checkpoint at the default path, or pass another path:

```bash
python -m models.predict \
  --checkpoint models/checkpoints/final_efficientnet_b0.pt \
  --sample-submission data/sample_submission.csv \
  --test-dir data/test \
  --output submission.csv
```

The script retains sample-submission row order and IDs, predicts all four masks per image, and writes the required `ID,image_id,defect_type,mask_rle` columns. It uses the checkpoint threshold unless `--threshold` is supplied. Review row count, empty-mask representation, and Kaggle notebook runtime/memory before submitting. Kaggle inference must load the trained weights as an input asset; the ImageNet initialization alone is not a trained project model.

## Run the Gradio app locally

After training a checkpoint:

```bash
MODEL_CHECKPOINT=models/checkpoints/final_efficientnet_b0.pt python -m models.app
```

Open the local URL printed by Gradio. The app accepts a native strip, exposes the threshold, and shows four overlays and probability maps. Validate a few known clean and defective validation examples before publishing.

## Hugging Face Spaces bonus deployment

1. Create a Gradio Space and keep its repository private if the data/model terms require that.
2. In the Space repository, place `app.py` and `final_model.py` at the root (copy from this folder), add a `models/checkpoints/final_efficientnet_b0.pt` checkpoint, and use the deployment requirements below. Keep the checkpoint out of Git if size or policy requires; use a Space secret or downloaded private artifact instead.
3. Set Space `README.md` front matter to `sdk: gradio` and `app_file: app.py`. Set `MODEL_CHECKPOINT` to the checkpoint path if it differs from the default.
4. Confirm the Space builds, loads weights, accepts an 800×128 image, returns all four overlays, and remains available after restart. Submit the public or authorized Space URL through the project deployment form by its deadline.

```text
torch==2.8.0
torchvision==0.23.0
segmentation-models-pytorch==0.5.0
numpy>=2.0
Pillow>=10.0
gradio>=5.0
```

Install dependencies compatible with the Space hardware. A hosted demo is a bonus and does not replace the separate Kaggle inference notebook/submission or the three-model/W&B requirements.

## Remaining work for full rubric compliance

This folder contains a model definition and reproducible training/inference/deployment code, not trained weights. The documented reports show a 0.6061 validation result, below the 0.65 cutoff. Still required: execute and retain the training run, implement/log comparisons for three distinct models, run threshold/post-processing selection on validation, produce a qualifying trained-model Kaggle score, prepare the 5–6 page technical report, and publish/submit the deployment URL if pursuing the +5 bonus. Keep regular Git commits spanning more than three weeks as the guideline requires.
