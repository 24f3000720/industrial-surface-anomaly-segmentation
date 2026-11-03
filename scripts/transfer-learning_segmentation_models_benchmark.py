"""Milestone 3 Q8/Q9 benchmark: scratch, pretrained ResNet-34, EfficientNet-B0.

The protocol follows the official Milestone 3 starter settings: seed 42,
native grayscale 128x800 inputs, batch size 16, AdamW, compound BCE + global
Soft Dice loss, five epochs, and whole-partition evaluation after each epoch.

Run from the project root with the project environment active:
    python scripts/milestone3_benchmark.py
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import segmentation_models_pytorch as smp
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset


PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data"
REPORTS = PROJECT / "reports"
MODELS = PROJECT / "models"
CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
HEIGHT, WIDTH = 128, 800
SEED = 42
BATCH_SIZE = 16
EPOCHS = 5
LR = 3e-4
WEIGHT_DECAY = 1e-2


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def decode_rle(value: str) -> np.ndarray:
    flat = np.zeros(HEIGHT * WIDTH, dtype=np.float32)
    if value and value.strip():
        tokens = list(map(int, value.split()))
        for start, length in zip(tokens[::2], tokens[1::2]):
            flat[start - 1:start - 1 + length] = 1.0
    return flat.reshape((HEIGHT, WIDTH), order="F")


def load_records():
    df = pd.read_csv(DATA / "train.csv", keep_default_na=False)
    df["positive"] = df["mask_rle"].str.strip().ne("")
    records = []
    for image_id, group in df.groupby("image_id", sort=True):
        active = []
        rles = []
        for defect_type in CLASSES:
            row = group[group["defect_type"] == defect_type].iloc[0]
            rle = row["mask_rle"]
            rles.append(rle)
            if rle.strip():
                active.append(defect_type)
        records.append({
            "image_id": image_id,
            "rles": rles,
            "combination": "+".join(active) if active else "clean",
        })
    return records


def make_split(records):
    rng = random.Random(SEED)
    strata = {}
    for record in records:
        strata.setdefault(record["combination"], []).append(record)
    train, val = [], []
    for combination in sorted(strata):
        items = list(strata[combination])
        rng.shuffle(items)
        n_val = round(0.20 * len(items))
        val.extend(items[:n_val])
        train.extend(items[n_val:])
    rng.shuffle(train)
    rng.shuffle(val)
    manifest = "\n".join(
        f"{partition},{r['image_id']}"
        for partition, rows in (("train", train), ("val", val))
        for r in rows
    )
    split_hash = hashlib.sha256(manifest.encode()).hexdigest()
    return train, val, split_hash


class SurfaceDataset(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image = np.asarray(
            Image.open(DATA / "train" / f"{record['image_id']}.jpg").convert("L"),
            dtype=np.float32,
        ) / 255.0
        masks = np.stack([decode_rle(rle) for rle in record["rles"]]).astype(np.float32)
        return torch.from_numpy(image[None]), torch.from_numpy(masks)


class SoftDiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probabilities = torch.sigmoid(logits).reshape(-1)
        targets = targets.reshape(-1)
        intersection = (probabilities * targets).sum()
        dice = (2.0 * intersection + self.smooth) / (
            probabilities.sum() + targets.sum() + self.smooth
        )
        return 1.0 - dice


class CompoundLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = SoftDiceLoss(1.0)

    def forward(self, logits, targets):
        return 0.5 * self.bce(logits, targets) + 0.5 * self.dice(logits, targets)


def make_model(backbone, pretrained):
    return smp.Unet(
        encoder_name=backbone,
        encoder_weights="imagenet" if pretrained else None,
        in_channels=1,
        classes=4,
        encoder_depth=5,
        decoder_channels=(256, 128, 64, 32, 16),
        decoder_use_norm="batchnorm",
        decoder_interpolation="nearest",
        activation=None,
    )


def official_metrics(model, loader, device):
    model.eval()
    foreground_dice = []
    empty_fp_fraction = []
    empty_correct = []
    with torch.inference_mode():
        for images, targets in loader:
            predictions = torch.sigmoid(model(images.to(device))) >= 0.5
            predictions = predictions.cpu().numpy()
            targets = targets.numpy().astype(bool)
            for prediction_image, target_image in zip(predictions, targets):
                for prediction, target in zip(prediction_image, target_image):
                    pred_count = int(prediction.sum())
                    true_count = int(target.sum())
                    if true_count:
                        intersection = int(np.logical_and(prediction, target).sum())
                        foreground_dice.append(2.0 * intersection / (pred_count + true_count))
                    else:
                        empty_fp_fraction.append(pred_count / (HEIGHT * WIDTH))
                        empty_correct.append(float(pred_count == 0))
    foreground = float(np.mean(foreground_dice)) if foreground_dice else None
    fp_score = 1.0 - float(np.mean(empty_fp_fraction)) if empty_fp_fraction else None
    empty_accuracy = float(np.mean(empty_correct)) if empty_correct else None
    score = (
        0.70 * foreground + 0.20 * fp_score + 0.10 * empty_accuracy
        if None not in (foreground, fp_score, empty_accuracy) else None
    )
    return {
        "foreground_dice": foreground,
        "false_positive_score": fp_score,
        "empty_accuracy": empty_accuracy,
        "official_score": score,
    }


def eval_loss(model, loader, criterion, device):
    model.eval()
    total = 0.0
    count = 0
    with torch.inference_mode():
        for images, targets in loader:
            batch_size = images.shape[0]
            total += float(criterion(model(images.to(device)), targets.to(device))) * batch_size
            count += batch_size
    return total / count


def run(name, backbone, pretrained, train_records, val_records, split_hash, device, shared_decoder_state=None, compile_model=False):
    seed_everything(SEED)
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        SurfaceDataset(train_records), batch_size=BATCH_SIZE, shuffle=True,
        generator=generator, num_workers=0, drop_last=False,
    )
    train_eval_loader = DataLoader(
        SurfaceDataset(train_records), batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0, drop_last=False,
    )
    val_loader = DataLoader(
        SurfaceDataset(val_records), batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0, drop_last=False,
    )
    model = make_model(backbone, pretrained).to(device)
    if shared_decoder_state is not None:
        model.decoder.load_state_dict(shared_decoder_state[0])
        model.segmentation_head.load_state_dict(shared_decoder_state[1])
    if compile_model:
        try:
            model = torch.compile(model, mode="reduce-overhead")
            print(f"{name}: torch.compile enabled", flush=True)
        except Exception as exc:
            print(f"{name}: torch.compile unavailable ({exc}); using eager mode", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = CompoundLoss().to(device)
    logs = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        count = 0
        for images, targets in train_loader:
            batch_size = images.shape[0]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images.to(device)), targets.to(device))
            loss.backward()
            optimizer.step()
            total += float(loss.detach().cpu()) * batch_size
            count += batch_size
        train_online = total / count
        train_eval = eval_loss(model, train_eval_loader, criterion, device)
        val_eval = eval_loss(model, val_loader, criterion, device)
        metrics = official_metrics(model, val_loader, device)
        row = {
            "epoch": epoch, "train_online_loss": train_online,
            "train_eval_loss": train_eval, "val_eval_loss": val_eval,
            "generalization_gap": abs(val_eval - train_eval), **metrics,
        }
        logs.append(row)
        print(f"{name} epoch {epoch}: {json.dumps(row)}", flush=True)
    return {"name": name, "backbone": backbone, "pretrained": pretrained, "epochs": logs}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(min(16, os.cpu_count() or 1))
    seed_everything(SEED)
    records = load_records()
    train_records, val_records, split_hash = make_split(records)
    if args.device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but torch.backends.mps.is_available() is False")
        device = torch.device("mps")
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metadata = {
        "seed": SEED, "split_hash": split_hash, "train_images": len(train_records),
        "validation_images": len(val_records), "device": str(device),
        "python": sys.version, "torch": torch.__version__,
        "smp": smp.__version__, "platform": platform.platform(),
        "batch_size": BATCH_SIZE, "epochs": EPOCHS, "lr": LR,
        "weight_decay": WEIGHT_DECAY, "input": "grayscale float32 [0,1] 128x800",
        "compile_requested": args.compile,
    }
    results = {"metadata": metadata, "runs": []}

    # Q8: same architecture, only encoder initialization changes.
    scratch = make_model("resnet34", False)
    shared_decoder_state = (
        {k: v.detach().clone() for k, v in scratch.decoder.state_dict().items()},
        {k: v.detach().clone() for k, v in scratch.segmentation_head.state_dict().items()},
    )
    results["runs"].append(run("resnet34_scratch", "resnet34", False, train_records, val_records, split_hash, device, shared_decoder_state, args.compile))
    results["runs"].append(run("resnet34_pretrained", "resnet34", True, train_records, val_records, split_hash, device, shared_decoder_state, args.compile))
    # Q9: pretrained architecture comparison.
    results["runs"].append(run("efficientnet_b0_pretrained", "efficientnet-b0", True, train_records, val_records, split_hash, device, compile_model=args.compile))

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "milestone3_benchmark.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
